"""The `swarm` command (run/swarm.py): mini's command line and config merging, the swarm flags, and scripted dry runs.
No API, no key; the container case runs on tests/fake_podman.sh."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import InterruptAgentFlow

from miniswarm.run.swarm import COMPACT_TOKENS
from miniswarm.team.workspace import Repo
from tests.helpers import FAKE_PODMAN, ROOT, SUBMIT, git_repo, swarm


def printed(*argv) -> dict:
    return swarm(*argv, "--print-config")


def test_the_default_config_is_mini_yaml_plus_the_swarm_section():
    cfg = printed("-t", "x")
    assert cfg["run"] == {"task": "x"}
    assert cfg["agent"]["system_template"] == "You are a helpful assistant that can interact with a computer.\n"
    assert cfg["agent"]["step_limit"] == 0 and cfg["agent"]["cost_limit"] == 3.0   # mini.yaml's
    assert cfg["environment"]["env"]["PAGER"] == "cat" and cfg["model"]["model_kwargs"] == {"drop_params": True}
    assert cfg["swarm"]["n_agents"] == 1 and cfg["swarm"]["queue"] is None and cfg["swarm"]["compact_at_tokens"] == 0


def test_minis_flags():
    cfg = printed("-m", "openai/gpt-5", "-t", "fix it", "-l", "2.5", "-y", "--exit-immediately",
                  "--model-class", "litellm_response", "--environment-class", "docker", "--agent-class", "interactive")
    assert cfg["model"]["model_name"] == "openai/gpt-5" and cfg["model"]["model_class"] == "litellm_response"
    assert cfg["agent"]["cost_limit"] == 2.5 and cfg["environment"]["environment_class"] == "docker"
    assert cfg["agent"]["agent_class"] == "interactive"   # mini's keys, as `mini` sets them
    assert cfg["agent"]["mode"] == "yolo" and cfg["agent"]["confirm_exit"] is False
    assert printed("-t", "x")["agent"]["mode"] == "confirm"   # mini.yaml's (mini's DefaultAgent does not read it)


def test_the_swarm_flags_set_swarm_keys():
    cfg = printed("-t", "x", "-n", "4", "--compact", "--time", "90")
    assert {"n_agents": 4, "compact_at_tokens": COMPACT_TOKENS}.items() <= cfg["swarm"].items()
    assert cfg["agent"]["wall_time_limit_seconds"] == 5400
    assert printed("-t", "x", "-c", "mini.yaml", "-c", "swarm.compact_at_tokens=5000")["swarm"]["compact_at_tokens"] == 5000
    assert printed("-t", "x", "-n", "2", "--no-queue")["swarm"]["queue"] is False


def test_c_replaces_the_default_file_unless_it_is_given_too_as_in_mini(tmp_path):
    alone = printed("-t", "x", "-c", "swarm.n_agents=2")
    assert {k: v for k, v in alone.items() if v} == {"swarm": {"n_agents": 2, "queue": None, "compact_at_tokens": 0},
                                                     "run": {"task": "x"}}
    both = printed("-t", "x", "-c", "mini.yaml", "-c", "swarm.n_agents=2", "-c", 'model.model_kwargs={"temperature": 0}')
    assert both["swarm"]["n_agents"] == 2 and both["swarm"]["compact_at_tokens"] == 0
    assert both["model"]["model_kwargs"] == {"drop_params": True, "temperature": 0}   # mappings merge, as in mini
    f = tmp_path / "mine.yaml"
    f.write_text(yaml.safe_dump({"model": {"model_name": "anthropic/claude-sonnet-4-5"}}))
    assert printed("-t", "x", "-c", "mini", "-c", str(f))["model"]["model_name"] == "anthropic/claude-sonnet-4-5"
    assert printed("-t", "x", "-c", "swarm.n_agents=3", "-c", "mini_textbased")["swarm"]["n_agents"] == 3   # mini's builtins


def test_a_missing_task():
    import typer
    with pytest.raises(typer.BadParameter):
        swarm("--scripted", "/dev/null")


# --- dry runs ------------------------------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = git_repo(tmp_path / "repo")
    monkeypatch.chdir(path)   # swarm works in the current directory, as mini does
    return path


def script(tmp_path, *replies) -> str:
    path = tmp_path / "replies.json"
    path.write_text(json.dumps(list(replies)))
    return str(path)


def test_dry_run_solo(tmp_path, repo, capsys):
    res = swarm("-t", "Make answer.txt say 42", "--scripted", script(tmp_path, "echo 42 > answer.txt", SUBMIT),
                "-o", str(tmp_path / "out"))
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and (repo / "answer.txt").read_text() == "42\n"
    assert "+42" in (tmp_path / "out" / "submission.diff").read_text()
    assert "Saved the run to" in capsys.readouterr().out


def test_dry_run_team_with_compaction(tmp_path, repo):
    out = tmp_path / "out"
    big = "y" * 30000
    replies = [f"echo {big} | head -c 25000", [{"type": "message", "role": "assistant",
                                               "content": [{"type": "output_text", "text": "notes"}]}],
               f"{out}/queue/bin/units add from-$AGENT_ID", SUBMIT]
    res = swarm("-t", "x", "-n", "2", "-c", "mini.yaml", "-c", "swarm.compact_at_tokens=6000", "--scripted", script(tmp_path, *replies), "-o", str(out))
    assert res["team"] and {a["exit_status"] for a in res["agents"].values()} == {"Submitted"}
    assert {a["compactions"] for a in res["agents"].values()} == {1} and res["queue"]["total"] == 2
    traj = json.loads((out / "a0.traj.json").read_text())
    assert traj["messages"][2]["content"].endswith("\nnotes") and traj["compaction_calls"][0]["dropped"]
    assert not list(out.glob("*.md"))


def test_scripted_replies_go_through_minis_response_model_and_the_last_one_repeats(tmp_path):
    from minisweagent.exceptions import FormatError
    from minisweagent.models.litellm_response_model import LitellmResponseModel

    from miniswarm.scripted import ScriptedResponseModel, msg
    model = ScriptedResponseModel(replies=script(tmp_path, "echo one", {"output": [msg("hm")], "cost": 0.5}))
    assert isinstance(model, LitellmResponseModel)
    assert model.query([{"role": "user", "content": "u"}])["extra"]["actions"][0]["command"] == "echo one"
    for _ in range(2):   # no tool call: mini's format error, billed; then the last reply again
        with pytest.raises(FormatError) as e:
            model.query([{"role": "user", "content": "u"}])
        assert e.value.messages[0]["extra"]["cost"] == 0.5
    assert len(model.inputs) == 3


def test_a_failed_diff_is_in_result_json_and_printed_without_control_characters(tmp_path, repo, monkeypatch, capsys):
    monkeypatch.setattr(Repo, "diff", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad \x1bc\x1bP name")))
    res = swarm("-t", "t", "--scripted", script(tmp_path, SUBMIT), "-o", str(tmp_path / "out"))
    assert res["submission"] is None and res["submission_error"] == "bad \x1bc\x1bP name"
    printed = capsys.readouterr().out
    assert "no final diff: bad ?c?P name" in printed and "\x1b" not in printed


def test_a_run_whose_every_agent_errs_exits_non_zero_as_mini(tmp_path, repo):
    replies = script(tmp_path, {"error": "AuthenticationError"})
    assert swarm("-t", "t", "--scripted", replies, "-o", str(tmp_path / "out")) == 1


class EndsOwnWay(DefaultAgent):   # a user's agent with an exit status of its own
    def execute_actions(self, message):
        raise InterruptAgentFlow({"role": "exit", "content": "", "extra": {"exit_status": "Handover", "submission": ""}})


def test_an_agents_own_exit_status_is_no_error_as_in_mini(tmp_path, repo):
    res = swarm("-t", "t", "--scripted", script(tmp_path, "echo hi"), "-o", str(tmp_path / "out"), "--agent-class",
                f"{__name__}.EndsOwnWay")
    assert res["agents"]["a0"]["exit_status"] == "Handover" and not res["agents"]["a0"]["error"]


# --- signals (M3) ------------------------------------------------------------------------------------------------


def _swarm_process(tmp_path, repo, *replies, args=(), session=False):
    """`swarm` with scripted replies; `session`: in a session of its own, so a test can signal its process group as the
    terminal's Ctrl-C does."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.Popen([sys.executable, "-m", "miniswarm", "-t", "x", "--scripted", script(tmp_path, *replies),
                             "-o", str(tmp_path / "out"), "-c", "mini.yaml", "-c", "environment.timeout=60", *args],
                            cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=session)


def _wait_for(path, seconds=60, content=True):
    end = time.monotonic() + seconds
    while not (path.exists() and (path.read_text().strip() or not content)):
        assert time.monotonic() < end, f"{path} never appeared"
        time.sleep(0.05)
    return path.read_text().strip()


def _gone(pid, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if open(f"/proc/{pid}/stat").read().split(") ")[1].startswith("Z"):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("mode", [[], ["-n", "2"]])
def test_a_second_signal_ends_the_run_at_once_and_kills_its_commands(tmp_path, repo, mode):
    """M3: the second SIGINT used to wait for every running command and model call, then exit without result.json."""
    p = _swarm_process(tmp_path, repo, "echo first", "echo $$ > pid_${AGENT_ID:-a0}; sleep 30; touch late", SUBMIT,
                       args=mode)
    try:
        pid = int(_wait_for(repo / "pid_a0"))
        p.send_signal(signal.SIGINT)
        time.sleep(0.3)
        t0 = time.monotonic()
        p.send_signal(signal.SIGINT)
        assert p.wait(timeout=15) == 128 + signal.SIGINT and time.monotonic() - t0 < 5
        assert _gone(pid)   # the command's process group was killed
    finally:
        p.kill()
    out = tmp_path / "out"
    assert "ended at once" in p.communicate(timeout=60)[0] and not (out / "result.json").exists()
    assert json.loads((out / "a0.traj.json").read_text())["messages"]   # a whole trajectory, never half of one


def test_one_signal_stops_the_agents_after_their_step_and_collects(tmp_path, repo):
    p = _swarm_process(tmp_path, repo, "echo $$ > pid_a0; sleep 2; echo done > after", SUBMIT)
    try:
        _wait_for(repo / "pid_a0")
        p.send_signal(signal.SIGINT)
        assert p.wait(timeout=30) == 0
    finally:
        p.kill()
    res = json.loads((tmp_path / "out" / "result.json").read_text())
    assert res["agents"]["a0"]["exit_status"] == "Stopped" and (repo / "after").read_text() == "done\n"
    assert "after" in (tmp_path / "out" / "submission.diff").read_text()


def test_a_ctrl_c_lets_a_container_swarms_commands_finish_their_step(tmp_path, repo, monkeypatch):
    """The terminal's Ctrl-C reaches its whole process group: it killed the docker/podman clients of the commands in
    flight."""
    monkeypatch.setenv("FAKE_PODMAN_LOG", str(tmp_path / "podman.log"))
    p = _swarm_process(tmp_path, repo, f"touch {tmp_path}/started; sleep 2; echo done > after", SUBMIT, session=True,
                       args=["-n", "2", "-c", "environment.environment_class=docker", "-c", "environment.image=x",
                             "-c", f"environment.executable={FAKE_PODMAN}", "-c", 'environment.interpreter=["bash", "-c"]'])
    try:
        _wait_for(tmp_path / "started", content=False)
        os.killpg(p.pid, signal.SIGINT)
        assert p.wait(timeout=60) == 0
    finally:
        p.kill()
    res = json.loads((tmp_path / "out" / "result.json").read_text())
    assert {a["exit_status"] for a in res["agents"].values()} == {"Stopped"}
    assert "+done" in (tmp_path / "out" / "submission.diff").read_text()


def test_an_ignored_sigint_stays_ignored():
    """`nohup swarm ... &`: a background job's SIGINT is ignored and stays so."""
    from miniswarm.run.swarm import _on_ctrl_c
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    previous = _on_ctrl_c(threading.Event(), threading.Event())
    try:
        assert signal.SIGINT not in previous and signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        signal.signal(signal.SIGINT, old)


def test_sigterm_is_handled_like_ctrl_c():
    from miniswarm.run.swarm import _on_ctrl_c
    stop, abort = threading.Event(), threading.Event()
    previous = _on_ctrl_c(stop, abort)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.1)
        assert stop.is_set() and not abort.is_set()
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.1)
        assert abort.is_set()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
