"""Regression tests for the work queue's security review (the finding ids name its findings).

Threat model: <run>/queue is mounted read-write into every agent's container and the agents' commands are untrusted,
so an agent can write any bytes, symlinks or FIFOs there at any time. The harness must never run what an agent put
there, never write through what an agent planted, and never lose the run (result.json, the diff) to a damaged queue.
Each test plays one attack (named by its finding id) and passes only with the fix.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from miniswarm.queue import units_sh as us
from miniswarm.team.runner import run_swarm
from tests.helpers import FAKE_PODMAN, SUBMIT, events, git_repo, run_config


def _team(tmp_path, commands, **swarm):
    """One agent of a team (the queue on) in a scratch repo running `commands` (`$U` is its units CLI), then
    submitting; returns (result, out). The agent also writes a file, so the run has a diff to keep."""
    out = tmp_path / "out"
    units = out / "queue" / "bin" / "units"
    reply = f"U={units}; echo kept > kept.txt; " + commands
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), [reply, SUBMIT], n_agents=1, queue=True, **swarm),
                    out)
    return res, out


def _kept(res, out):
    """The run's results survived: result.json as returned, and the agent's change in submission.diff."""
    assert json.loads((out / "result.json").read_text()) == json.loads(json.dumps(res, default=str))
    assert "kept.txt" in (out / "submission.diff").read_text()
    assert res["agents"]["a0"]["exit_status"] == "Submitted"


# --- H1: the agents' CLI is read-only in containers ------------------------------------------------------------------


def test_h1_the_cli_is_mounted_read_only_in_containers(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PODMAN_LOG", str(tmp_path / "podman.log"))
    repo, out = git_repo(tmp_path / "repo"), tmp_path / "out"
    cfg = run_config("t", repo, [SUBMIT], n_agents=2, mount_options=":z")
    cfg["environment"] |= {"environment_class": "docker", "image": "img", "executable": str(FAKE_PODMAN),
                           "interpreter": ["bash", "-c"]}
    run_swarm(cfg, out)
    run = next(shlex.split(ln) for ln in (tmp_path / "podman.log").read_text().splitlines() if ln.startswith("run -d "))
    root = out / "queue"
    assert f"{root}:{root}:z" in run and f"{root / 'bin'}:{root / 'bin'}:ro,z" in run
    assert run.index(f"{root / 'bin'}:{root / 'bin'}:ro,z") > run.index(f"{root}:{root}:z")


# --- H6: a reused output directory ---------------------------------------------------------------------------------


def test_h6_a_symlinked_queue_dir_in_a_reused_output_dir_is_refused_not_followed(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "bin").mkdir(parents=True)
    (elsewhere / "bin" / "units").write_text("keep\n")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "queue").symlink_to(elsewhere)
    with pytest.raises(ValueError, match="holds an earlier run"):
        _team(tmp_path, "$U add new")
    assert (elsewhere / "bin" / "units").read_text() == "keep\n" and (tmp_path / "out" / "queue").is_symlink()


def test_h6_install_refuses_a_directory_with_a_queue_in_it(tmp_path):
    (tmp_path / "a" / "bin").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        us.install(tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "units").symlink_to(tmp_path / "victim")
    with pytest.raises(FileExistsError):
        us.install(tmp_path / "b")
    assert not (tmp_path / "victim").exists()


# --- P1: a damaged queue never costs the run ------------------------------------------------------------------------


def test_p1_a_damaged_queue_is_logged_and_the_results_are_kept(tmp_path):
    damage = "rm $UNITS_DIR/open.txt; mkfifo $UNITS_DIR/open.txt"   # not a regular file: OSError in fold
    res, out = _team(tmp_path, f"$U add x; $U claim u1; {damage}")
    errors = events(out, "queue_error")
    assert {e.get("op") for e in errors} >= {"release", "counts"} and res["queue"] is None
    _kept(res, out)


def test_m14_ids_units_sh_ignores_are_skipped_by_the_harness_too(tmp_path):
    """M14: "u²" (a non-ASCII digit) and a 5000-digit id made int() raise in fold and apply, so every release failed;
    units.sh skips them (the long one used to make its loops endless), and so does the harness now."""
    junk = "printf 'u\\302\\262\\tx\\t\\n' >> $UNITS_DIR/open.txt; printf 'u%s\\ty\\t\\n' $(printf '9%.0s' $(seq 5000)) >> $UNITS_DIR/open.txt"
    res, out = _team(tmp_path, f"$U add x; $U claim u1; {junk}; timeout 20 $U ls > ls.txt")
    assert not events(out, "queue_error")
    assert res["queue"] == {"total": 1, "open": 1, "claimed": 0, "done": 0}   # u1 released, the junk skipped
    assert (tmp_path / "repo" / "ls.txt").read_text() == "open 0  claimed 1  done 0  yours: u1\n"   # junk skipped, at once
    _kept(res, out)


# --- stage 2: host-side file access (H2, H4, H5, P2, P3; A1: the agents' CLI) ------------------------------
# Every file the harness opens under <run>/queue is opened through a directory fd as a regular file, never through
# a symlink, never blocking on a FIFO; rewrites go through new O_EXCL temporary files; reads are bounded.


def _agent_env(q, agent, **extra):
    return {"AGENT_ID": agent, "UNITS_DIR": str(q), "PATH": os.environ["PATH"], **extra}


def _script_queue(tmp_path, *cmds):
    """A queue where agent a0 ran `cmds` (argument lists) with units.sh."""
    q = us.install(tmp_path / "run")
    for args in cmds:
        r = subprocess.run([str(q.parent / "bin" / "units"), *args], env=_agent_env(q, "a0"), capture_output=True)
        assert r.returncode == 0, r
    return q


def _victim(tmp_path, name="victim"):
    v = tmp_path / name
    v.write_text("# mine\n")
    return v


def _plant(path, target):
    path.unlink(missing_ok=True)
    path.symlink_to(target)


@pytest.mark.parametrize("name", ["open.txt", "events.log"])
def test_h2_the_harness_release_never_appends_through_a_planted_symlink(tmp_path, name):
    """H2: the harness release appended `u1\\ttitle\\tnote` to
    open.txt and an event line to events.log, following a symlink an agent put there (~/.bashrc)."""
    q = _script_queue(tmp_path, ["add", "$(touch pwned)"], ["claim", "u1"])
    victim = _victim(tmp_path)
    _plant(q / name, victim)
    with pytest.raises(OSError):
        us.apply(q, "harness", "release", id="u1", why="a0 finished")
    assert victim.read_text() == "# mine\n"


def test_h2_a_queue_dir_replaced_by_a_symlink_is_not_followed(tmp_path):
    """The agent replaces <run>/queue/units (in its read-write mount) with a symlink to a directory of the host."""
    q = _script_queue(tmp_path, ["add", "x"], ["claim", "u1"])
    elsewhere = tmp_path / "home"
    q.rename(elsewhere)
    q.symlink_to(elsewhere)
    before = {p.name: p.read_bytes() for p in elsewhere.iterdir() if p.is_file()}
    with pytest.raises(OSError):
        us.apply(q, "harness", "release", id="u1")
    with pytest.raises(OSError):
        us.fold(q)
    assert {p.name: p.read_bytes() for p in elsewhere.iterdir() if p.is_file()} == before


def test_h4_the_harness_drop_never_writes_through_a_planted_temporary_name(tmp_path):
    q = _script_queue(tmp_path, ["add", "x"], ["claim", "u1"])
    victim = _victim(tmp_path)
    (q / ("claimed.txt.%d.tmp" % os.getpid())).symlink_to(victim)
    assert us.apply(q, "harness", "release", id="u1") == (True, "released u1")
    assert victim.read_text() == "# mine\n" and us.fold(q)["u1"]["status"] == "open"


def test_h5_a_planted_lock_symlink_creates_nothing(tmp_path):
    """H5: the harness opened the lock file with O_CREAT through a symlink: an empty file at any host path."""
    target = tmp_path / "created-by-harness"
    q = _script_queue(tmp_path, ["add", "x"], ["claim", "u1"])
    _plant(q / "lock", target)
    with pytest.raises(OSError):
        us.apply(q, "harness", "release", id="u1")
    assert not target.exists()


_FOLD_IN_CHILD = """
import sys
from miniswarm.queue import units_sh as us
try:
    print(us.fold(sys.argv[1]))
except (OSError, ValueError) as e:
    print("refused", type(e).__name__)
"""


def _child(code, *args, timeout=30):
    """Run `code` in a fresh python on this checkout's miniswarm (an attack that hangs or kills it cannot take the
    test run with it)."""
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True,
                          timeout=timeout, env={**os.environ, "PYTHONPATH": str(Path(us.__file__).parents[2])})


def _fold_in_child(q):
    r = _child(_FOLD_IN_CHILD, q)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_p2_a_fifo_in_place_of_a_queue_file_does_not_hang_the_harness(tmp_path):
    """P2: open() of a FIFO blocks until a writer comes, so the harness hung in fold forever."""
    q = us.install(tmp_path / "run")
    (q / "open.txt").unlink()
    os.mkfifo(q / "open.txt")
    assert _fold_in_child(q).startswith("refused OSError")


def test_p3_a_fold_reads_at_most_max_read_bytes(tmp_path, monkeypatch):
    q = _script_queue(tmp_path, ["add", "x" * 150], ["add", "y" * 150])
    monkeypatch.setattr(us, "MAX_READ", 200)
    with pytest.raises(ValueError, match="over 200 bytes"):
        us.fold(q)


def test_p3_a_fold_reads_at_most_max_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "MAX_LINES", 50)
    q = us.install(tmp_path / "s")
    with open(q / "open.txt", "a") as f:
        f.writelines(f"u{i}\tt\t\n" for i in range(1, 100))
    with pytest.raises(ValueError, match="lines"):
        us.fold(q)


def test_a1_units_sh_never_writes_through_a_planted_temporary_name(tmp_path):
    """A1: agent B plants open.txt.tmp -> a path in agent A's container; A's next claim wrote B's lines there and
    left open.txt a symlink."""
    q = _script_queue(tmp_path, ["add", "x"], ["add", "y"])
    victim = _victim(tmp_path)
    (q / "open.txt.tmp").symlink_to(victim)
    (q / "seen" / "a1.tmp").symlink_to(victim)
    units = str(q.parent / "bin" / "units")
    r = subprocess.run([units, "claim", "u1"], env=_agent_env(q, "a1"), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.startswith("claimed u1 x")
    assert subprocess.run([units, "ls", "--new"], env=_agent_env(q, "a1"), capture_output=True).returncode == 0
    assert victim.read_text() == "# mine\n"
    assert not (q / "open.txt").is_symlink() and (q / "open.txt").read_text() == "u2\ty\t\n"
    assert (q / "seen" / "a1").read_text() == "3\n" and not (q / "seen" / "a1").is_symlink()


@pytest.mark.parametrize("name", ["open.txt", "events.log", "lock", "seen/a1"])
def test_a1_units_sh_refuses_a_symlinked_state_file(tmp_path, name):
    q = _script_queue(tmp_path, ["add", "x"])
    victim = _victim(tmp_path)
    _plant(q / name, victim)
    units = str(q.parent / "bin" / "units")
    args = ["ls", "--new"] if name.startswith("seen") else ["claim", "u1"]
    r = subprocess.run([units, *args], env=_agent_env(q, "a1"), capture_output=True, text=True)
    assert r.returncode == 2 and "is not a regular file (the queue is damaged)" in r.stderr
    assert victim.read_text() == "# mine\n"


def _sh(q, agent, *args, stdin=None):
    r = subprocess.run(["sh", str(us.SCRIPT), *args], env={"AGENT_ID": agent, "UNITS_DIR": str(q)},
                       input=stdin, capture_output=True)
    return r.returncode, r.stdout, r.stderr


def test_c5_a_huge_add_f_is_refused(tmp_path):
    """C5: `yes a | head -n 12000000 | units add -f -` (24 MB, one title): add -f takes at most 1 MB."""
    code, _, err = _sh(tmp_path / "q", "a0", "add", "-f", "-", stdin=b"a\n" * (1 << 20))
    assert code == 2 and b"add -f takes at most 1 MB of titles at a time" in err


def test_c8_titles_outcomes_notes_and_reasons_are_capped_in_bytes_too(tmp_path):
    """C8: the caps counted UTF-8 lead bytes only, so one character followed by any run of continuation bytes passed
    the 160-character title cap whole; notes and reasons had no cap. Now at most 4 bytes a character, notes 1000
    characters, reasons 240."""
    q = tmp_path / "q"
    code, _, err = _sh(q, "a0", "add", b"x" + b"\x80" * 5000, "n" * 1500)
    assert code == 0 and err == b"units: title cut to 160 characters\nunits: note cut to 1000 characters\n"
    for agent, *args in (("a0", "add", "plain", "é" * 999 + "ab"), ("a1", "claim", "u1"),
                         ("a1", "done", "u1", b"y" + b"\xbf" * 3000), ("a1", "claim", "u2")):
        assert _sh(q, agent, *args)[0] == 0, args
    assert _sh(q, "a1", "release", "u2", "w" * 241)[2] == b"units: reason cut to 240 characters\n"
    assert (q / "events.log").read_bytes().splitlines()[-1].endswith(b"\t" + b"w" * 240)
    u1 = (q / "done.txt").read_bytes().rstrip(b"\n").split(b"\t")   # u1, agent, title, outcome
    assert len(u1[2]) == 640 and len(u1[3]) == 960
    assert us.fold(q)["u2"]["note"] == "é" * 999 + "a"


# --- I1: AGENT_ID is a name, not lines; the harness decides nothing from events.log ----------------------------------

FORGED_IDS = [b"a1\t1700000000\ta0\tdone\tu1\tforged", b"a1\n1700000000\ta0\tclaim\tu1\tx", b"a1\r", b"\x1b[2Ja1",
              b"a1\x7f", b"a1\x1f"]


def test_i1_the_queue_refuses_an_agent_id_with_a_control_character(tmp_path):
    """A tab or newline in AGENT_ID wrote extra fields and whole forged lines into events.log (and ls output): units.sh
    refuses it with a usage error, before writing anything."""
    q = us.install(tmp_path / "run")
    cli, files = q.parent / "bin" / "units", [q / f for f in us.FILES]
    snap = lambda: {f: f.read_bytes() if f.exists() else None for f in files}   # noqa: E731
    before = snap()
    for aid in FORGED_IDS:
        for args in (["add", "x"], ["claim"], ["ls"]):
            r = subprocess.run([cli, *args], env=_agent_env(q, aid), capture_output=True, timeout=60)
            assert (r.returncode, r.stderr.splitlines()[0]) == (2, b"units: AGENT_ID has a control character"), aid
    assert snap() == before
    for aid in ("a0", "agent-é"):   # names are otherwise as before
        r = subprocess.run([cli, "add", aid], env=_agent_env(q, aid), capture_output=True, timeout=60)
        assert r.returncode == 0, r


def test_i1_lines_forged_into_events_log_decide_nothing_on_the_host(tmp_path):
    """Whatever an agent writes into events.log (forged claims and adds), the harness's fold, counts and releases
    come from the state files: a0's release frees only what it really holds."""
    q = us.install(tmp_path / "run")
    run = lambda aid, *a: subprocess.run([str(q.parent / "bin" / "units"), *a], env=_agent_env(q, aid),  # noqa: E731
                                         capture_output=True)
    assert run("a1", "add", "x").returncode == 0 and run("a1", "add", "y").returncode == 0
    assert run("a1", "claim", "u1").returncode == 0
    before = us.fold(q)
    with open(q / "events.log", "ab") as f:
        f.write(b"1700000000\ta0\tclaim\tu1\tx\n1700000000\ta0\tclaim\tu2\ty\n1700000000\ta0\tadd\tu9\tz\n")
    assert us.fold(q) == before and us.counts(us.fold(q)) == {"total": 2, "open": 1, "claimed": 1,
                                                             "done": 0}
    assert us.claims(us.fold(q), "a0") == []
