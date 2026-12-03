"""team/workspace.py: snapshots from a temporary index and diffs; nothing of the checkout moves."""
from __future__ import annotations

import os
import subprocess
import threading
import time

import pytest

from miniswarm.team import workspace
from miniswarm.team.runner import run_swarm
from miniswarm.team.workspace import Aborted, Repo, Volume, run_git
from tests.helpers import SUBMIT, git_repo, run_config


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def test_a_snapshot_has_uncommitted_and_untracked_files_but_not_ignored_ones_and_moves_nothing(tmp_path):
    repo = git_repo(tmp_path / "r", {"a.txt": "one\n", ".gitignore": "build/\n"})
    (repo / "a.txt").write_text("one\nedited\n")
    (repo / "new.txt").write_text("new\n")
    (repo / "build").mkdir()
    (repo / "build" / "out.o").write_text("binary\n")
    _git(repo, "add", "a.txt")   # a staged change must stay staged, nothing else gets staged
    before = (_git(repo, "status", "--porcelain"), _git(repo, "rev-parse", "HEAD"), _git(repo, "for-each-ref"))
    r = Repo.find(repo)
    snap = r.snapshot()
    assert (_git(repo, "status", "--porcelain"), _git(repo, "rev-parse", "HEAD"), _git(repo, "for-each-ref")) == before
    files = _git(repo, f"--git-dir={r._store()}", "ls-tree", "-r", "--name-only", snap).split()
    assert sorted(files) == [".gitignore", "a.txt", "new.txt"]
    assert _git(repo, f"--git-dir={r._store()}", "rev-parse", f"{snap}^") == before[1]


def test_the_diff_between_two_snapshots(tmp_path):
    repo = git_repo(tmp_path / "r")
    r = Repo.find(repo)
    start = r.snapshot()
    (repo / "a.txt").write_text("one\nTWO\nthree\n")
    (repo / "b.txt").write_text("b\n")
    diff = r.diff(start, r.snapshot()).decode()
    assert "+TWO" in diff and "diff --git a/b.txt b/b.txt" in diff and "new file mode" in diff
    assert r.diff(start, r.snapshot()) == r.diff(start, r.snapshot())   # deterministic


def test_a_subdirectory_task_and_a_run_dir_inside_the_repo(tmp_path):
    repo = git_repo(tmp_path / "r", {"pkg/a.py": "x = 1\n", "other.txt": "o\n"})
    r = Repo.find(repo / "pkg", exclude=[repo / "pkg" / "runs"])
    start = r.snapshot()
    (repo / "pkg" / "a.py").write_text("x = 2\n")
    (repo / "other.txt").write_text("changed outside the task dir\n")
    (repo / "pkg" / "runs").mkdir()
    (repo / "pkg" / "runs" / "log").write_text("run output\n")
    diff = r.diff(start, r.snapshot()).decode()
    assert "a/pkg/a.py" in diff and "other.txt" not in diff and "runs/log" not in diff


def test_not_a_repo_and_a_repo_without_commits(tmp_path):
    assert Repo.find(tmp_path) is None
    (tmp_path / "r").mkdir()
    _git(tmp_path / "r", "init", "-q")
    (tmp_path / "r" / "f").write_text("f\n")
    r = Repo.find(tmp_path / "r")
    snap = r.snapshot()
    assert _git(tmp_path / "r", f"--git-dir={r._store()}", "ls-tree", "-r", "--name-only", snap).split() == ["f"]


def test_the_users_git_config_does_not_change_the_diff_format(tmp_path, monkeypatch):
    """M6: diff.noprefix, color.ui=always and diff.relative in your config would break submission.diff."""
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[diff]\n\tnoprefix = true\n\tmnemonicPrefix = true\n\trelative = true\n"
                   "[color]\n\tui = always\n\tdiff = always\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    repo = git_repo(tmp_path / "r", {"pkg/a.txt": "one\ntwo\n", "b.txt": "b\n"})
    r = Repo.find(repo / "pkg")
    start = r.snapshot()
    (repo / "pkg" / "a.txt").write_text("one\nTWO  \n")
    diff = r.diff(start, r.snapshot())
    assert b"\x1b[" not in diff and diff.startswith(b"diff --git a/pkg/a.txt b/pkg/a.txt\n")
    assert b"--- a/pkg/a.txt\n+++ b/pkg/a.txt\n" in diff


def test_a_star_in_the_task_directory_name_is_no_glob(tmp_path):
    repo = git_repo(tmp_path / "r", {"a*/x": "1\n", "ab/y": "1\n"})
    r = Repo.find(repo / "a*")
    start = r.snapshot()
    (repo / "a*" / "x").write_text("2\n")
    (repo / "ab" / "y").write_text("2\n")
    diff = r.diff(start, r.snapshot()).decode()
    assert "a*/x" in diff and "ab/y" not in diff


def test_the_fill_needs_git_and_leaves_files_every_user_can_write(tmp_path):
    """No git in the image was found only by the diff container, after the run; and agents running as another user
    (`--user`) could not write the files the fill left them."""
    import os
    import shutil
    (tmp_path / "src" / "d").mkdir(parents=True)
    (tmp_path / "src" / "d" / "f").write_text("x\n")
    subprocess.run(["tar", "-c", "-f", str(tmp_path / "t.tar"), "-C", str(tmp_path / "src"), "d"], check=True)
    (tmp_path / "bin").mkdir()
    for tool in ("sh", "tar", "chmod"):
        os.symlink(shutil.which(tool), tmp_path / "bin" / tool)
    fill = lambda path: subprocess.run([shutil.which("sh"), "-c", workspace.FILL_SCRIPT, tmp_path / "t.tar",  # noqa: E731
                                        tmp_path / "v"], env={"PATH": path}, capture_output=True, text=True)
    (tmp_path / "v").mkdir()
    p = fill(str(tmp_path / "bin"))
    assert p.returncode == 1 and "the image has no git" in p.stderr and not any((tmp_path / "v").iterdir())
    os.symlink(shutil.which("git"), tmp_path / "bin" / "git")
    assert fill(str(tmp_path / "bin")).returncode == 0
    assert (tmp_path / "v" / "d" / "f").stat().st_mode & 0o777 == 0o666
    assert (tmp_path / "v" / "d").stat().st_mode & 0o777 == 0o777


def test_volume_create_errors_say_why_and_a_hung_engine_neither_leaks_nor_escapes(tmp_path, monkeypatch):
    exe = tmp_path / "podman"
    exe.write_text('#!/bin/sh\necho "$@" >> "$0.log"\n[ "$2" = create ] && { echo "daemon is down" >&2; exit 1; }\n'
                   '[ "$1" = run ] && exec sleep 30\nexit 0\n')
    exe.chmod(0o755)
    v = Volume(str(exe), "img", tmp_path)
    with pytest.raises(RuntimeError, match="volume create failed: daemon is down"):
        v.create()
    assert v.remove() == "" and f"volume rm -f {v.name}" in (tmp_path / "podman.log").read_text()   # maybe made
    real = subprocess.run

    def hung(cmd, **kw):   # `rm -f` of a killed helper container times out
        if cmd[1] == "rm":
            raise subprocess.TimeoutExpired(cmd, 120)
        return real(cmd, **kw)

    monkeypatch.setattr(workspace, "TIMEOUT", 1)
    monkeypatch.setattr(workspace.subprocess, "run", hung)
    with pytest.raises(RuntimeError, match="no answer in 1s"):
        Volume(str(exe), "img", tmp_path).diff(["."])


def test_a_real_linked_worktree_and_a_subdirectory_are_found(tmp_path):
    repo = git_repo(tmp_path / "r", {"pkg/a.txt": "a\n"})
    _git(repo, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
    r = Repo.find(tmp_path / "wt" / "pkg")
    assert r.top == tmp_path / "wt" and r.objects == repo / ".git" / "objects"
    assert r.git_dir.parent == repo / ".git" / "worktrees"
    assert Repo.find(repo / "pkg").top == repo


def test_the_start_snapshot_stays_out_of_the_repository_store(tmp_path):
    repo = git_repo(tmp_path / "repo")
    (repo / "untracked.txt").write_text("only in the work tree 12345\n")
    blob = _git(repo, "hash-object", "untracked.txt").strip()
    run_swarm(run_config("t", repo, [SUBMIT]), tmp_path / "out")
    assert subprocess.run(["git", "-C", str(repo), "cat-file", "-e", blob]).returncode != 0


def test_no_filter_driver_of_your_config_runs_on_the_agents_gitattributes(tmp_path, monkeypatch):
    """git-lfs (or any filter in your global config) ran on files the agents' .gitattributes picked: content became a
    pointer, and lfs could reach a URL of theirs. Global, system and environment config are not read now."""
    mark = tmp_path / "MARK"
    evil = tmp_path / "evil"
    evil.write_text(f'#!/bin/sh\necho "$0 $*" >> {mark}\nexec cat\n')
    evil.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(f"[filter \"x\"]\n\tclean = {evil}\n\tsmudge = {evil}\n\trequired = true\n"
                                     "[diff]\n\tcontext = 0\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "filter.y.clean")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(evil))
    repo = git_repo(tmp_path / "repo", {"a.txt": "1\n2\n3\n4\n5\n6\n7\n", ".gitattributes": "*.dat filter=x\n"})
    out = tmp_path / "out"
    edit = "echo REAL > model_$AGENT_ID.dat; echo '*.txt filter=y' >> .gitattributes; sed -i s/4/four-$AGENT_ID/ a.txt"
    res = run_swarm(run_config("t", repo, [edit, SUBMIT], n_agents=2), out)
    assert not mark.exists(), mark.read_text()
    patch = (out / "submission.diff").read_text()
    assert "+REAL" in patch and "@@ -1,7 +1,7 @@" in patch   # the content, with 3 lines of context
    assert res["submission"] == "submission.diff"


def test_a_symlinked_global_ignore_file_is_read(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)
    (tmp_path / "dotfiles").mkdir()
    (tmp_path / "dotfiles" / "ignore").write_text("*.secret-pattern\n")
    (home / ".config" / "git" / "ignore").symlink_to(tmp_path / "dotfiles" / "ignore")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    assert b"*.secret-pattern" in workspace._global_excludes()


def test_abort_kills_a_git_that_hangs_and_raises(tmp_path):
    """The second signal did nothing while the run was collected: a git blocked for its 15-minute limit."""
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    abort = threading.Event()
    threading.Timer(0.5, abort.set).start()
    t = time.monotonic()
    with pytest.raises(Aborted):
        run_git(["hash-object", str(fifo)], tmp_path, abort=abort)
    assert time.monotonic() - t < 5
