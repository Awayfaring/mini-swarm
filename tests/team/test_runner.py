"""team/runner.py: one task with one agent or a swarm (scripted replies, local bash or tests/fake_podman.sh)."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

import pytest

from miniswarm.team.runner import Run, SwarmConfig, run_swarm
from miniswarm.team.workspace import Repo, Volume
from tests.helpers import FAKE_PODMAN, SUBMIT, TEST_IMAGES, events, git_repo, podman, run_config


def _traj(out, aid="a0"):
    return json.loads((out / f"{aid}.traj.json").read_text())


# --- one agent ---------------------------------------------------------------------------------------------------


def test_one_agent_is_stock_mini_in_the_task_directory_and_the_final_diff_is_kept(tmp_path):
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    res = run_swarm(run_config("Make answer.txt say 42", repo, ["echo 42 > answer.txt; echo $AGENT_ID", SUBMIT]), out)
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and res["team"] is False
    assert (repo / "answer.txt").read_text() == "42\n"   # edited in place, as mini does
    assert "+42" in (out / "submission.diff").read_text() and res["submission"] == "submission.diff"
    assert not (out / "queue").exists()
    traj = _traj(out)
    assert "## Team" not in traj["messages"][1]["content"]
    assert json.loads(traj["messages"][3]["output"])["output"] == "\n"   # no AGENT_ID: nothing of the team
    assert (out / "config.yaml").exists() and json.loads((out / "result.json").read_text()) == res


def test_a_directory_outside_git_runs_without_a_diff(tmp_path):
    (tmp_path / "work").mkdir()
    res = run_swarm(run_config("t", tmp_path / "work", ["touch made", SUBMIT]), tmp_path / "out")
    assert res["git"] is False and res["submission"] is None and (tmp_path / "work" / "made").exists()


def test_an_output_directory_that_holds_a_run_is_refused(tmp_path):
    """M8: a second run in the same directory (the CLI's default name has one-second resolution) mixed in the first
    one's events, or deleted its live queue; it is refused before it writes anything."""
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    run_swarm(run_config("t", repo, ["touch made", SUBMIT]), out)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="holds an earlier run"):
        run_swarm(run_config("t", repo, ["touch other", SUBMIT]), out)
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before and not (repo / "other").exists()
    (tmp_path / "empty").mkdir()
    assert run_swarm(run_config("t", repo, [SUBMIT]), tmp_path / "empty")["agents"]["a0"]["exit_status"] == "Submitted"
    (tmp_path / "file").write_text("x")
    with pytest.raises(ValueError, match="is a file"):
        run_swarm(run_config("t", repo, [SUBMIT]), tmp_path / "file")


def test_a_context_limit_exit_gets_a_fresh_agent_with_the_same_first_message(tmp_path):
    repo = git_repo(tmp_path / "repo")
    big = "x" * 3000
    first = f"if [ -f marker ]; then {SUBMIT}; else touch marker; echo {big}; fi"   # each agent replays the script
    res = run_swarm(run_config("t", repo, [first], context_limit=2000, reserve_tokens=0), tmp_path / "out")
    assert res["agents"]["a0"]["exit_status"] == "ContextLimit"
    assert res["agents"]["a1"]["exit_status"] == "Submitted"
    out = tmp_path / "out"
    assert _traj(out, "a1")["messages"][1]["content"] == _traj(out, "a0")["messages"][1]["content"]   # no note added
    assert [e["event"] for e in events(tmp_path / "out", "refill")] == ["refill"]


@pytest.mark.parametrize("max_spawns,agents", [(3, ["a0", "a1", "a2"]), (0, ["a0"])])   # L31: 0 was the default
def test_refills_stop_at_max_spawns(tmp_path, max_spawns, agents):
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), [f"echo {'x' * 3000}"], context_limit=1500,
                               reserve_tokens=0, max_spawns=max_spawns), tmp_path / "out")
    assert sorted(res["agents"]) == agents
    assert {a["exit_status"] for a in res["agents"].values()} == {"ContextLimit"}


def test_a_team_without_an_instance_template_is_refused_as_one_agent_is(tmp_path):
    """L10: a team's first message became the team section alone, without the task."""
    cfg = run_config("t", git_repo(tmp_path / "repo"), [SUBMIT], n_agents=2)
    del cfg["agent"]["instance_template"]
    with pytest.raises(ValueError, match="instance_template"):
        run_swarm(cfg, tmp_path / "out")


@pytest.mark.parametrize("section,key,value,error", [
    ("model", "model_class", "nope.Nope", "Unknown model class"),
    ("agent", "agent_class", "nope.Nope", "Unknown agent type"),
    ("environment", "environment_class", "nope.Nope", "Unknown environment type"),
    ("environment", "environment_class", "singularity", "local or docker environment only")])


def test_an_unknown_or_unsupported_class_fails_before_anything_is_set_up(tmp_path, section, key, value, error):
    """mini's lookups (names and import paths); a swarm takes a local or docker environment only."""
    cfg = run_config("t", git_repo(tmp_path / "repo"), [SUBMIT], n_agents=2)
    cfg[section][key] = value
    with pytest.raises(ValueError, match=error):
        run_swarm(cfg, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_interactive_agent_class_works_with_one_agent_only(tmp_path):
    """Several agents' prompts on one terminal at once crash an agent."""
    cfg = run_config("t", git_repo(tmp_path / "repo"), [SUBMIT], n_agents=2)
    cfg["agent"] |= {"agent_class": "interactive", "mode": "yolo", "confirm_exit": False}
    with pytest.raises(ValueError, match="one agent"):
        run_swarm(cfg, tmp_path / "out")
    cfg["swarm"] |= {"n_agents": 1, "queue": True}
    assert run_swarm(cfg, tmp_path / "out")["agents"]["a0"]["exit_status"] == "Submitted"


# --- a team on one checkout -----------------------------------------------------------------------------------------


def test_a_team_shares_the_checkout_and_the_queue(tmp_path):
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    units = out / "queue" / "bin" / "units"
    replies = [f"{units} add found-$AGENT_ID; {units} claim; echo $AGENT_ID > by_$AGENT_ID.txt", SUBMIT]
    res = run_swarm(run_config("t", repo, replies, n_agents=2), out)
    assert res["team"] is True and sorted(res["agents"]) == ["a0", "a1"]
    assert {a["exit_status"] for a in res["agents"].values()} == {"Submitted"}
    assert (repo / "by_a0.txt").read_text() == "a0\n" and (repo / "by_a1.txt").read_text() == "a1\n"
    diff = (out / "submission.diff").read_text()
    assert "by_a0.txt" in diff and "by_a1.txt" in diff
    assert res["queue"]["total"] == 2 and res["queue"]["claimed"] == 0   # each finished agent's claim was released
    first = _traj(out, "a1")["messages"][1]["content"]
    assert "## Team\nYou share one checkout with 1 other agents" in first and f"{units} claim <id>" in first
    assert {e["agent"] for e in events(out, "units_released")} == {"a0", "a1"}


def test_no_queue_makes_independent_stock_agents(tmp_path):
    out = tmp_path / "out"
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), ["echo [$AGENT_ID]", SUBMIT], n_agents=2, queue=False),
                    out)
    assert res["team"] is False and not (out / "queue").exists()
    assert "## Team" not in _traj(out, "a1")["messages"][1]["content"]


def test_the_runs_cost_cap_is_for_all_agents_together(tmp_path):
    replies = [{"output": [{"type": "function_call", "call_id": "c", "name": "bash", "arguments": '{"command": "echo"}'}],
                "cost": 0.4}]
    cfg = run_config("t", git_repo(tmp_path / "repo"), replies, n_agents=2)
    cfg["agent"]["cost_limit"] = 1.0
    res = run_swarm(cfg, tmp_path / "out")
    assert {a["exit_status"] for a in res["agents"].values()} == {"LimitsExceeded"}
    assert 1.0 <= res["cost"] <= 1.0 + 2 * 0.4   # stopped at the first check after the cap, one call each at most


def test_a_team_refills_after_the_apis_context_error(tmp_path):
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), [{"error": "ContextWindowExceededError"}],
                               n_agents=2, max_spawns=3), tmp_path / "out")
    assert len(res["agents"]) == 3
    assert {a["exit_status"] for a in res["agents"].values()} == {"ContextWindowExceededError"}


# --- errors never cost the results (H2) -----------------------------------------------------------------------------


def test_an_agent_that_cannot_be_made_costs_only_its_slot(tmp_path, monkeypatch):
    from miniswarm.team import runner
    real, calls, lock = runner.get_model, [], threading.Lock()

    def get_model(**kw):
        with lock:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("no such model")
        return real(**kw)
    monkeypatch.setattr(runner, "get_model", get_model)
    out = tmp_path / "out"
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), ["echo hi > hi.txt", SUBMIT], n_agents=2), out)
    assert [a["exit_status"] for a in res["agents"].values()] == ["Submitted"]
    assert json.loads((out / "result.json").read_text())["submission"] == "submission.diff"
    assert events(out, "error")[0]["error"] == "RuntimeError('no such model')"


def test_when_no_agent_can_be_made_the_run_fails(tmp_path, monkeypatch):
    from miniswarm.team import runner
    monkeypatch.setattr(runner, "get_model", lambda **kw: (_ for _ in ()).throw(ValueError("bad model config")))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="bad model config"):
        run_swarm(run_config("t", git_repo(tmp_path / "repo"), [SUBMIT], n_agents=2), out)
    assert not (out / "result.json").exists()


def test_a_cleanup_that_fails_still_writes_the_results(tmp_path, monkeypatch):
    from minisweagent.environments.local import LocalEnvironment
    monkeypatch.setattr(LocalEnvironment, "cleanup", lambda self: (_ for _ in ()).throw(OSError("busy")), raising=False)
    out = tmp_path / "out"
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), ["echo hi > hi.txt", SUBMIT]), out)
    assert res["submission"] == "submission.diff" and (out / "result.json").exists()
    assert any(e["event"] == "error" and e.get("op") == "cleanup" for e in events(out))


def test_an_unwritable_event_log_costs_no_results(tmp_path, monkeypatch, capsys):
    from miniswarm.team import runner
    real = runner.append_jsonl
    monkeypatch.setattr(runner, "append_jsonl",
                        lambda path, rec: (_ for _ in ()).throw(OSError("full")) if rec["event"] == "end" else real(path, rec))
    out = tmp_path / "out"
    res = run_swarm(run_config("t", git_repo(tmp_path / "repo"), ["echo hi > hi.txt", SUBMIT], n_agents=2), out)
    assert {a["exit_status"] for a in res["agents"].values()} == {"Submitted"} and (out / "result.json").exists()
    assert "cannot write" in capsys.readouterr().err


def test_config_checks():
    with pytest.raises(ValueError, match="extra"):
        SwarmConfig(min_work_seconds=1800)   # unknown keys, also those of earlier versions, are refused
    assert SwarmConfig(n_agents=3).team and not SwarmConfig().team
    assert SwarmConfig(queue=True).team and not SwarmConfig(n_agents=2, queue=False).team
    with pytest.raises(ValueError, match=">= 0"):
        SwarmConfig(max_spawns=-1)


def test_a_failed_start_snapshot_costs_the_diff_not_the_run_and_shows(tmp_path, monkeypatch):
    """The start snapshot was unguarded (a traceback after config.yaml), and a failed diff showed as no changes."""
    repo = git_repo(tmp_path / "repo")
    monkeypatch.setattr(Repo, "snapshot", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broken")))
    out = tmp_path / "out"
    res = run_swarm(run_config("t", repo, ["echo hi > hi.txt", SUBMIT]), out)
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and res["submission"] is None
    assert "start snapshot" in res["submission_error"] and events(out, "git_error")


def test_an_output_directory_holding_the_task_directory_is_refused(tmp_path):
    """`:(exclude).` left everything out of the snapshots: an empty diff, no warning."""
    repo = git_repo(tmp_path / "repo")
    with pytest.raises(ValueError, match="holds the task directory"):
        Run(run_config("t", repo, [SUBMIT]), repo).run()


def test_an_empty_nested_repository_or_an_unreadable_file_costs_only_those_files(tmp_path):
    """`git add -A` failed on either, and the whole submission (every agent's work) became null."""
    if os.geteuid() == 0:
        pytest.skip("root reads a chmod 000 file")
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    cmd = "sed -i s/two/TWO/ a.txt; mkdir scratch && git -C scratch init -q; echo x > junk; chmod 000 junk"
    res = run_swarm(run_config("t", repo, [cmd, SUBMIT]), out)
    os.chmod(repo / "junk", 0o644)
    assert res["submission"] == "submission.diff" and "+TWO" in (out / "submission.diff").read_text()
    warning = " ".join(e["error"] for e in events(out, "git_warning"))
    assert "scratch" in warning and "junk" in warning


def test_forged_queue_claims_release_at_most_max_claims(tmp_path):
    """_release refolded and rewrote the queue once per claim: thousands of hand-written claims stalled the run."""
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    forge = "for i in $(seq 1 2000); do printf 'u%d\\ta0\\tu%d\\t\\n' $i $i; done >> $UNITS_DIR/claimed.txt"
    t = time.monotonic()
    run_swarm(run_config("t", repo, [forge, SUBMIT], queue=True), out)
    assert time.monotonic() - t < 60
    assert [len(e["units"]) for e in events(out, "units_released")] == [2]
    assert any("2000 claims" in e["error"] for e in events(out, "queue_error"))


def test_a_nested_repository_is_reported_not_silently_dropped(tmp_path):
    repo = git_repo(tmp_path / "repo")
    out = tmp_path / "out"
    cmd = ("mkdir -p vendor/lib && cd vendor/lib && git init -q && echo x > lib.py && git add lib.py && "
           "git -c user.name=t -c user.email=t@t commit -qm v")
    run_swarm(run_config("t", repo, [cmd, SUBMIT]), out)
    assert any("vendor/lib" in e["error"] for e in events(out, "git_warning"))


# --- in a container (tests/fake_podman.sh: commands run on the host, a volume is a directory) -----------------------


def _docker(cfg, log_path, monkeypatch):
    """A container swarm: the config's agents (one: with the queue, so it is a swarm) on mini's DockerEnvironment."""
    monkeypatch.setenv("FAKE_PODMAN_LOG", str(log_path))
    cfg["environment"] |= {"environment_class": "docker", "image": "python:3.12-slim", "executable": str(FAKE_PODMAN),
                           "interpreter": ["bash", "-c"]}
    if cfg["swarm"]["n_agents"] == 1 and cfg["swarm"]["queue"] is None:
        cfg["swarm"]["queue"] = True
    return cfg


def test_one_agent_without_the_queue_gets_minis_container_as_the_config_makes_it(tmp_path, monkeypatch):
    """No volume, no mounts, no diff: what stock mini runs (the image's files, the config's run_args)."""
    repo = git_repo(tmp_path / "repo")
    cfg = _docker(run_config("t", repo, ["touch /dev/null", SUBMIT]), tmp_path / "podman.log", monkeypatch)
    cfg["swarm"]["queue"] = None
    cfg["environment"]["run_args"] = ["--rm", "--network=none"]
    res = run_swarm(cfg, tmp_path / "out")
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and res["submission"] is None and res["git"] is False
    calls = _podman_log(tmp_path / "podman.log")
    assert not any(a[0] == "volume" for a in calls)
    [run] = [a for a in calls if a[:2] == ["run", "-d"]]
    assert run[4:] == ["-w", "/", "--rm", "--network=none", "python:3.12-slim", "sleep", "2h"]   # mini's defaults
    traj = _traj(tmp_path / "out")
    assert traj["info"]["config"]["environment_type"] == "minisweagent.environments.docker.DockerEnvironment"
    assert traj["info"]["config"]["environment"]["run_args"] == ["--rm", "--network=none"]


def _podman_log(path):
    return [shlex.split(ln) for ln in path.read_text().splitlines()]


def _files(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}


def test_a_team_in_a_container_gets_a_copy_of_the_checkout_and_the_queue(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "repo", {"a.txt": "one\ntwo\n", "gone.txt": "x\n", ".gitignore": ".env\n"})
    (repo / "a.txt").write_text("one\ntwo\nyours\n")   # uncommitted and untracked files are copied, ignored ones not
    (repo / "untracked.txt").write_text("u\n")
    (repo / ".env").write_text("SECRET=1\n")
    before = _files(repo)
    out = tmp_path / "out"
    units = out / "queue" / "bin" / "units"
    log = tmp_path / "podman.log"
    edit = (f"{units} add from-$AGENT_ID; ls -A > seen_$AGENT_ID.txt; echo $AGENT_ID >> a.txt; "
            "[ $AGENT_ID = a0 ] && rm gone.txt && printf '\\000\\001' > bin.dat || true")
    res = run_swarm(_docker(run_config("t", repo, [edit, SUBMIT], n_agents=2), log, monkeypatch), out)
    assert {a["exit_status"] for a in res["agents"].values()} == {"Submitted"} and res["queue"]["total"] == 2
    assert _files(repo) == before   # your checkout is never touched
    calls = _podman_log(log)
    volume = calls[0][2]
    assert calls[0][:2] == ["volume", "create"] and volume.startswith("mswarm-")
    fill, runs = calls[1], [a for a in calls if a[:2] == ["run", "-d"]]
    assert fill[fill.index("python:3.12-slim") - 2:] == ["--entrypoint", "", "python:3.12-slim", "sh", "-c", "<script>",
                                                          "/mswarm-start/tree.tar", "/mswarm"]   # not its entrypoint
    assert f"{volume}:/mswarm:nocopy" in fill
    assert len(runs) == 2   # a container per agent, all on the volume
    for run in runs:
        mounts = [run[k + 1] for k, a in enumerate(run) if a == "-v"]
        assert mounts == [f"{volume}:{repo}:nocopy", f"{out / 'queue'}:{out / 'queue'}",
                          f"{out / 'queue' / 'bin'}:{out / 'queue' / 'bin'}:ro"]   # nothing else of this machine
        assert "--init" in run and run[-3:] == ["python:3.12-slim", "sleep", "86400"]
    execs = [a for a in calls if a[0] == "exec"]
    assert all(a[2] == str(repo) for a in execs)   # -w the task dir
    diff_run = [a for a in calls if a[:4] == ["run", "--rm", "--name", f"{volume}-diff"]][0]
    assert {"--network", "none", "--memory"} <= set(diff_run) and diff_run[diff_run.index("--entrypoint") + 1] == ""
    removed = [i for i, a in enumerate(calls) if a == ["rm", "-f", "fakecid"]]
    assert len(removed) == 2 and calls.index(diff_run) > max(removed)   # after the agents' containers are gone
    assert calls[-1] == ["volume", "rm", "-f", volume] and not (tmp_path / "podman.log.d" / volume).exists()
    assert not (out / "start").exists()
    seen = (out / "submission.diff").read_text()
    for name in ("seen_a0.txt", "seen_a1.txt"):
        assert "+untracked.txt" in seen.split(f"+++ b/{name}\n")[1].split("diff --git")[0]   # what the agents saw
    assert "+.env" not in seen and "SECRET" not in seen
    assert "+a0" in seen and "+a1" in seen and "deleted file mode" in seen and "GIT binary patch" in seen
    subprocess.run(["git", "-C", str(repo), "apply", str(out / "submission.diff")], check=True)   # you apply it
    assert (repo / "bin.dat").read_bytes() == b"\0\1" and not (repo / "gone.txt").exists()


def test_a_container_run_needs_a_git_repository(tmp_path, monkeypatch):
    (tmp_path / "work").mkdir()
    with pytest.raises(ValueError, match="no git repository"):
        run_swarm(_docker(run_config("t", tmp_path / "work", [SUBMIT]), tmp_path / "podman.log", monkeypatch),
                  tmp_path / "out")
    assert not (tmp_path / "podman.log").exists()


def test_the_run_dir_inside_the_checkout_is_neither_copied_nor_in_the_diff(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "repo")
    out = repo / "runs" / "r1"
    run_swarm(_docker(run_config("t", repo, ["ls -R runs > listing.txt 2>&1; touch made runs/r1/x", SUBMIT]),
                      tmp_path / "podman.log", monkeypatch), out)
    diff = (out / "submission.diff").read_text()
    assert "made" in diff and "runs/" not in diff and "a0.traj.json" not in diff


def test_a_container_that_does_not_start_leaves_no_volume(tmp_path, monkeypatch):
    exe = tmp_path / "podman"
    exe.write_text(f'#!/bin/bash\n[ "$1 $2" = "run -d" ] && exit 1\nexec {FAKE_PODMAN} "$@"\n')
    exe.chmod(0o755)
    cfg = _docker(run_config("t", git_repo(tmp_path / "repo"), [SUBMIT], n_agents=2), tmp_path / "podman.log",
                  monkeypatch)
    cfg["environment"]["executable"] = str(exe)
    with pytest.raises(subprocess.CalledProcessError):
        run_swarm(cfg, tmp_path / "out")
    calls = _podman_log(tmp_path / "podman.log")
    assert calls[-1][:3] == ["volume", "rm", "-f"]
    assert not any((tmp_path / "podman.log.d").glob("mswarm-*")) and not (tmp_path / "out" / "start").exists()


def test_a_container_no_agent_got_is_removed_before_the_volume(tmp_path, monkeypatch):
    """One whose `run -d` timed out (or was killed) may run anyway; docker refuses to remove a volume in use."""
    exe = tmp_path / "podman"
    exe.write_text(f'#!/bin/bash\n[ "$1" = ps ] && echo leaked\nexec {FAKE_PODMAN} "$@"\n')
    exe.chmod(0o755)
    cfg = _docker(run_config("t", git_repo(tmp_path / "repo"), [SUBMIT]), tmp_path / "podman.log", monkeypatch)
    cfg["environment"]["executable"] = str(exe)
    run_swarm(cfg, tmp_path / "out")
    calls = _podman_log(tmp_path / "podman.log")
    volume = calls[-1][-1]
    assert calls[-3:] == [["ps", "-aq", "--filter", f"volume={volume}"], ["rm", "-f", "leaked"],
                          ["volume", "rm", "-f", volume]]


def test_an_abort_removes_the_containers_and_the_volume(tmp_path, monkeypatch):
    from miniswarm.team.runner import Aborted
    abort = threading.Event()
    cfg = _docker(run_config("t", git_repo(tmp_path / "repo"), ["touch started; sleep 5", SUBMIT]),
                  tmp_path / "podman.log", monkeypatch)
    cfg["environment"]["timeout"] = 60
    threading.Thread(target=lambda: (_wait_for(tmp_path / "podman.log.d", "started"), abort.set()),
                     daemon=True).start()
    with pytest.raises(Aborted):
        run_swarm(cfg, tmp_path / "out", abort_event=abort)
    calls = _podman_log(tmp_path / "podman.log")
    assert ["rm", "-f", "fakecid"] in calls and calls[-1][:3] == ["volume", "rm", "-f"]
    assert not any((tmp_path / "podman.log.d").glob("mswarm-*"))


def _wait_for(root, name, seconds=30):
    import time
    end = time.monotonic() + seconds
    while not any(root.glob(f"mswarm-*/{name}")):
        assert time.monotonic() < end
        time.sleep(0.05)


def test_a_volume_that_cannot_be_removed_is_logged(tmp_path, monkeypatch):
    from miniswarm.team.workspace import Volume
    real = Volume.remove
    monkeypatch.setattr(Volume, "remove", lambda self: real(self) or "volume is busy")
    out = tmp_path / "out"
    run_swarm(_docker(run_config("t", git_repo(tmp_path / "repo"), [SUBMIT]), tmp_path / "podman.log", monkeypatch),
              out)
    assert [e["error"] for e in events(out) if e.get("op") == "remove"] == ["volume is busy"]


def test_a_container_that_cannot_be_removed_is_logged_and_costs_the_diff(tmp_path, monkeypatch):
    """Its processes could still write the checkout while the diff was taken."""
    exe = tmp_path / "podman"
    exe.write_text(f'#!/bin/bash\n[ "$1" = rm ] && exit 1\nexec {FAKE_PODMAN} "$@"\n')
    exe.chmod(0o755)
    cfg = _docker(run_config("t", git_repo(tmp_path / "repo"), ["echo hi > hi.txt", SUBMIT]), tmp_path / "podman.log",
                  monkeypatch)
    cfg["environment"]["executable"] = str(exe)
    out = tmp_path / "out"
    res = run_swarm(cfg, out)
    assert res["submission"] is None and "could not be removed" in res["submission_error"]
    assert not (out / "submission.diff").exists() and len(events(out, "error")) == 1   # tried once


@pytest.mark.parametrize("failure", ["exit", "timeout", "output"])
def test_a_diff_container_that_fails_costs_the_diff_only(tmp_path, monkeypatch, failure):
    from miniswarm.team import workspace
    if failure == "exit":
        monkeypatch.setattr(workspace, "DIFF_SCRIPT", "echo broken >&2\nexit 3")
    elif failure == "timeout":
        monkeypatch.setattr(workspace, "DIFF_SCRIPT", "sleep 30\n")
        monkeypatch.setattr(workspace, "TIMEOUT", 2)
    else:
        monkeypatch.setattr(workspace, "MAX_OUTPUT_BYTES", 1 << 20)
    out = tmp_path / "out"
    res = run_swarm(_docker(run_config("t", git_repo(tmp_path / "repo"), ["seq 300000 > big.txt", SUBMIT]),
                            tmp_path / "podman.log", monkeypatch), out)
    error = {"exit": "broken", "timeout": "no answer in 2s", "output": "more than 1048576 bytes"}[failure]
    assert res["submission"] is None and error in res["submission_error"] and not (out / "submission.diff").exists()
    calls = _podman_log(tmp_path / "podman.log")
    volume = calls[0][2]
    assert (["rm", "-f", volume + "-diff"] in calls) == (failure != "exit")   # a killed one is removed
    # the volume holds the only copy of the agents' work: kept, and named
    assert not any(a[:2] == ["volume", "rm"] for a in calls) and (tmp_path / "podman.log.d" / volume / "big.txt").exists()
    assert f"kept in volume {volume}" in res["submission_error"] and "volume rm" in res["submission_error"]


def _run_with_volume(cfg, out):
    cfg["swarm"] |= {"n_agents": 2, "queue": False}
    r = Run(cfg, out)
    r.repo, r.queue_dir = Repo.find(Path(cfg["swarm"]["workdir"])), None
    r.volume = Volume(cfg["environment"]["executable"], "x", out)
    return r


def test_a_container_cwd_mounts_the_checkout_there_nocopy_with_the_mount_options(tmp_path, monkeypatch):
    """Without nocopy, with no files in the volume yet (an empty checkout), the engine copied the image's files at the
    mount path into it: the agents worked on them and all of them were in the diff."""
    repo = git_repo(tmp_path / "repo", {"pkg/a.py": "x\n"})
    cfg = _docker(run_config("t", repo / "pkg", [SUBMIT], mount_options=":z"), tmp_path / "podman.log", monkeypatch)
    cfg["environment"]["cwd"] = "/testbed"
    r = _run_with_volume(cfg, tmp_path / "out")
    env = r._open("a0")
    assert env.config.cwd == "/testbed/pkg" and f"{r.volume.name}:/testbed:nocopy,z" in env.config.run_args
    r._close(env)


def test_a_path_git_cannot_add_costs_that_file_only_and_is_logged(tmp_path, monkeypatch):
    out = tmp_path / "out"
    res = run_swarm(_docker(run_config("t", git_repo(tmp_path / "repo"), ["mkdir .GIT; echo z > .GIT/x; touch made",
                                                                         SUBMIT]), tmp_path / "podman.log", monkeypatch),
                    out)
    assert res["submission"] == "submission.diff" and "made" in (out / "submission.diff").read_text()
    assert any(".GIT/x" in e["error"] for e in events(out, "git_warning"))


def test_nested_repositories_reach_the_containers_empty_and_are_logged(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "repo")
    git_repo(repo / "vendor" / "lib", {"lib.c": "x\n"})
    subprocess.run(["git", "-C", str(repo), "add", "vendor/lib"], check=True, capture_output=True)
    out = tmp_path / "out"
    run_swarm(_docker(run_config("t", repo, [SUBMIT]), tmp_path / "podman.log", monkeypatch), out)
    assert [e["error"] for e in events(out, "git_warning")] == [
        "nested repositories and submodules, not copied into the containers (empty directories there): vendor/lib"]


def test_a_container_run_without_an_image_fails_before_the_output_directory_is_claimed(tmp_path, monkeypatch):
    cfg = _docker(run_config("t", git_repo(tmp_path / "repo"), [SUBMIT]), tmp_path / "podman.log", monkeypatch)
    del cfg["environment"]["image"]
    with pytest.raises(ValueError, match="environment.image is required"):
        run_swarm(cfg, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_containers_live_past_the_runs_time_limit(tmp_path, monkeypatch):
    """H5: mini's container_timeout (2h) ended every exec of a longer run; the swarm's lasts the time limit + 1 h, and
    one set in the config is kept; without a time limit it lives 24 h (it outlives a harness that dies uncleaned)."""
    repo = git_repo(tmp_path / "repo")
    for k, (env, sleep) in enumerate((({}, "86400"), ({"container_timeout": "90m"}, "90m"))):   # no limit: 24 h
        cfg = _docker(run_config("t", repo, [SUBMIT]), tmp_path / "podman.log", monkeypatch)
        cfg["environment"] |= env
        r = _run_with_volume(cfg, tmp_path / f"out{k}")
        e = r._open("a0")
        assert e.config.container_timeout == sleep
        r._close(e)
    cfg = _docker(run_config("t", repo, [SUBMIT]), tmp_path / "podman.log", monkeypatch)
    cfg["agent"]["wall_time_limit_seconds"] = 3 * 3600
    run_swarm(cfg, tmp_path / "out2")
    run = [a for a in _podman_log(tmp_path / "podman.log") if a[:2] == ["run", "-d"]][-1]
    assert run[-2:] == ["sleep", str(4 * 3600)]


# --- in real containers (MINISWARM_PODMAN_TESTS=1, MINISWARM_TEST_IMAGES: local images with bash, git, tar) -----------

def _volumes():
    return set(subprocess.run(["podman", "volume", "ls", "-q"], capture_output=True, text=True).stdout.split())


@podman
def test_in_real_containers_the_volume_holds_the_start_files_and_is_shared(tmp_path):
    from minisweagent.environments.docker import DockerEnvironment
    repo = git_repo(tmp_path / "repo", {"a.txt": "one\n", ".gitignore": ".env\nvenv/\n"})
    (repo / "untracked.txt").write_text("u\n")
    (repo / ".env").write_text("SECRET=1\n")
    (repo / "venv").mkdir()
    (repo / "venv" / "python").write_text("x\n")
    r = Repo.find(repo)
    (tmp_path / "start").mkdir()
    r.archive(r.snapshot(), tmp_path / "start" / "tree.tar")
    v = Volume("podman", TEST_IMAGES[0], tmp_path / "start")
    v.create()
    envs = [DockerEnvironment(image=TEST_IMAGES[0], executable="podman", cwd="/w", run_args=["--rm", "-v", f"{v.name}:/w"],
                              interpreter=["bash", "-c"]) for _ in range(2)]
    try:
        assert envs[0].execute({"command": "ls -A"})["output"].split() == [".gitignore", "a.txt", "untracked.txt"]
        envs[0].execute({"command": "echo from-0 > shared.txt"})
        assert envs[1].execute({"command": "cat shared.txt; echo from-1 >> shared.txt"})["output"] == "from-0\n"
        assert envs[0].execute({"command": "cat shared.txt"})["output"] == "from-0\nfrom-1\n"
    finally:
        for e in envs:
            e.cleanup()
        assert v.remove() == ""
    assert v.name not in _volumes()


@podman
def test_in_a_real_container_run_the_diff_is_the_agents_edits_and_your_checkout_is_untouched(tmp_path):
    """The agents' .git directories and FIFOs (a nested repository whose HEAD is a FIFO, a FIFO .gitignore) neither
    hang nor reach this machine, and are left out of the diff."""
    import time
    repo = git_repo(tmp_path / "repo", {"a.txt": "one\ntwo\n", "gone.txt": "x\n", ".gitignore": ".env\n"})
    (repo / ".env").write_text("SECRET=1\n")
    before, volumes = _files(repo), _volumes()
    cmd = ("ls -A; echo three >> a.txt; rm gone.txt; echo new > new.txt; printf '\\000\\001\\002' > bin.dat; "
           "mkdir -p sub/.git/objects sub/.git/refs && mkfifo sub/.git/HEAD sub/.gitignore pipe && echo s > sub/s.txt; "
           "git init -q && git config core.fsmonitor 'touch /tmp/pwned'")
    cfg = run_config("t", repo, [cmd, SUBMIT], queue=True)   # one agent with the queue: a container swarm
    cfg["environment"] |= {"environment_class": "docker", "image": TEST_IMAGES[0], "executable": "podman",
                           "interpreter": ["bash", "-c"]}
    out, t0 = tmp_path / "out", time.monotonic()
    res = run_swarm(cfg, out)
    assert time.monotonic() - t0 < 120 and res["agents"]["a0"]["exit_status"] == "Submitted"
    assert json.loads(_traj(out)["messages"][3]["output"])["output"].split() == [".gitignore", "a.txt", "gone.txt"]
    assert _files(repo) == before   # .git included
    diff = (out / "submission.diff").read_text()
    assert "+three" in diff and "deleted file mode" in diff and "+new" in diff and "GIT binary patch" in diff
    assert "sub/s.txt" in diff and ".git" not in diff.replace(".gitignore", "") and "pipe" not in diff
    subprocess.run(["git", "-C", str(repo), "apply", str(out / "submission.diff")], check=True)
    assert (repo / "a.txt").read_text() == "one\ntwo\nthree\n" and not (repo / "gone.txt").exists()
    assert (repo / "bin.dat").read_bytes() == b"\0\1\2" and (repo / "sub" / "s.txt").read_text() == "s\n"
    assert _volumes() <= volumes and not (out / "start").exists()


def _real_run(tmp_path, repo, cmd, **env):
    cfg = run_config("t", repo, [cmd, SUBMIT], queue=True)
    cfg["environment"] |= {"environment_class": "docker", "image": TEST_IMAGES[0], "executable": "podman",
                           "interpreter": ["bash", "-c"], **env}
    return run_swarm(cfg, tmp_path / "out"), tmp_path / "out"


@podman
def test_in_a_real_container_an_empty_checkout_gets_none_of_the_images_files(tmp_path):
    """Mounted without nocopy, the empty volume of an empty checkout took the image's files at the mount path: the agents
    worked on them and every one was in the diff."""
    workdir = subprocess.run(["podman", "image", "inspect", "--format", "{{.Config.WorkingDir}}", TEST_IMAGES[0]],
                             capture_output=True, text=True, check=True).stdout.strip()
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    res, out = _real_run(tmp_path, repo, "echo hello > new.txt; ls -A", cwd=workdir if workdir not in ("", "/") else "/w")
    assert json.loads(_traj(out)["messages"][3]["output"])["output"].split() == ["new.txt"]
    assert (out / "submission.diff").read_text().count("diff --git") == 1


@podman
def test_in_a_real_container_agents_running_as_another_user_can_change_the_checkout(tmp_path):
    """The fill ran as the image's user and left files `--user 1234:1234` agents could not write: an empty diff."""
    repo = git_repo(tmp_path / "repo", {"a.txt": "one\n", "d/gone.txt": "x\n"})
    res, out = _real_run(tmp_path, repo, "id -u; echo two >> a.txt && rm d/gone.txt && echo new > d/new.txt",
                         run_args=["--rm", "--user", "1234:1234"])
    output = json.loads(_traj(out)["messages"][3]["output"])
    assert (output["output"], output["returncode"]) == ("1234\n", 0)
    diff = (out / "submission.diff").read_text()
    assert "+two" in diff and "deleted file mode" in diff and "+new" in diff


@podman
def test_in_real_containers_a_container_no_agent_got_is_removed_with_the_volume(tmp_path):
    repo = git_repo(tmp_path / "repo")
    r = Repo.find(repo)
    (tmp_path / "start").mkdir()
    r.archive(r.snapshot(), tmp_path / "start" / "tree.tar")
    v = Volume("podman", TEST_IMAGES[0], tmp_path / "start")
    v.create()
    cid = subprocess.run(["podman", "run", "-d", "--rm", "-v", f"{v.name}:/w", TEST_IMAGES[0], "sleep", "300"],
                         capture_output=True, text=True, check=True).stdout.strip()
    listed = subprocess.run(["podman", "ps", "-aq", "--no-trunc", "--filter", f"volume={v.name}"], capture_output=True,
                            text=True).stdout.split()
    assert cid in listed and v.remove() == "" and v.name not in _volumes()
    assert subprocess.run(["podman", "container", "exists", cid]).returncode == 1


@podman
def test_in_real_containers_a_ctrl_c_lets_the_commands_finish_their_step(tmp_path):
    import signal
    import sys
    from tests.helpers import ROOT
    repo = git_repo(tmp_path / "repo")
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps(["echo up > /tmp/up; sleep 3; echo done > after", SUBMIT]))
    p = subprocess.Popen([sys.executable, "-m", "miniswarm", "-t", "x", "--scripted", str(replies), "-o",
                          str(tmp_path / "out"), "-n", "2", "-c", "mini.yaml", "-c", "environment.environment_class=docker",
                          "-c", f"environment.image={TEST_IMAGES[0]}", "-c", "environment.executable=podman",
                          "-c", 'environment.interpreter=["bash", "-c"]'], cwd=repo, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:   # the step line shows when the first command starts
            if "$ echo up" in line:
                break
        import time
        time.sleep(1)
        os.killpg(p.pid, signal.SIGINT)
        p.stdout.read()
        assert p.wait(timeout=120) == 0
    finally:
        p.kill()
    res = json.loads((tmp_path / "out" / "result.json").read_text())
    assert {a["exit_status"] for a in res["agents"].values()} == {"Stopped"}
    assert "+done" in (tmp_path / "out" / "submission.diff").read_text()
