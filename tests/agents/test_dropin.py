"""mini-swarm is a drop-in for mini-swe-agent: with one agent and no swarm options the classes in use ARE mini's and the
trajectory is the one stock mini writes; a stock mini config file, mini's MSWEA_* variables and global config, a user's
DefaultAgent subclass and mini's default (chat completions) model class work unchanged, for one agent and a swarm;
compaction works with mini's model classes."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading

import litellm
import pytest
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.utils.serialize import recursive_merge

from miniswarm.agents.swarm import TriggersMixin
from miniswarm.team import runner
from tests.helpers import ROOT, SUBMIT, git_repo, swarm


def _strip(traj: dict) -> dict:
    """Without what differs run to run: timestamps and the trajectory's path."""
    t = copy.deepcopy(traj)
    t["info"]["config"]["agent"].pop("output_path")
    for m in t["messages"]:
        (m.get("extra") or {}).pop("timestamp", None)
    return t


def test_one_agent_runs_minis_classes_and_writes_the_trajectory_stock_mini_writes(tmp_path, monkeypatch):
    """The same mini config file (mini.yaml + mini's DeterministicModel) through stock mini's DefaultAgent and through
    `swarm -c mini.yaml -c FILE`: the same classes, messages and trajectory."""
    outputs = [make_output("look", [{"command": "echo hi; echo err >&2"}], cost=0.1),
               make_output("two", [{"command": "printf 'a\\r\\nb'"}, {"command": "exit 3"}], cost=0.1),
               make_output("done", [{"command": f"{SUBMIT}\necho patch"}], cost=0.1)]
    user = tmp_path / "user.yaml"   # a mini user's config file, as they pass it to `mini -c mini.yaml -c user.yaml`
    user.write_text(yaml.safe_dump({"model": {"model_class": "deterministic", "model_name": "deterministic",
                                              "outputs": outputs}}))
    (tmp_path / "stock").mkdir()
    monkeypatch.chdir(git_repo(tmp_path / "ours"))
    seen, collect = [], runner.Run._collect
    monkeypatch.setattr(runner.Run, "_collect", lambda self: seen.append(self.agents["a0"]) or collect(self))
    res = swarm("-t", "say hi", "-c", "mini.yaml", "-c", str(user), "-o", str(tmp_path / "out"))
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and res["submission"] == "submission.diff"
    [agent] = seen
    assert type(agent.model) is DeterministicModel and type(agent.env) is LocalEnvironment
    assert isinstance(agent, DefaultAgent) and type(agent).__mro__[1:3] == (TriggersMixin, DefaultAgent)

    cfg = recursive_merge(get_config_from_spec("mini.yaml"), get_config_from_spec(str(user)))   # as `mini` merges them
    monkeypatch.chdir(tmp_path / "stock")
    stock = DefaultAgent(get_model(config=cfg["model"]), get_environment(cfg["environment"], default_type="local"),
                         **cfg["agent"], output_path=tmp_path / "stock.traj.json")
    assert stock.run("say hi") == {"exit_status": "Submitted", "submission": "patch\n"}
    a = json.loads((tmp_path / "stock.traj.json").read_text())
    b = json.loads((tmp_path / "out" / "a0.traj.json").read_text())
    assert _strip(a) == _strip(b)
    assert list(a) == list(b) and list(a["info"]) == list(b["info"])   # the file's key order, as mini writes it
    assert b["info"]["config"]["agent_type"] == "minisweagent.agents.default.DefaultAgent"


def test_minis_variables_and_global_config_work_unchanged(tmp_path, monkeypatch):
    """MSWEA_GLOBAL_CONFIG_DIR/.env is loaded, MSWEA_MINI_CONFIG_PATH is the default config, MSWEA_MODEL_NAME the
    default model, and runs go under mini's global config dir."""
    (tmp_path / "global").mkdir()
    (tmp_path / "global" / ".env").write_text("MSWEA_TEST_KEY=from-mini-env\n")
    mine = tmp_path / "mine.yaml"
    mine.write_text(yaml.safe_dump({**get_config_from_spec("mini.yaml"), "agent": {"step_limit": 7}}))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MSWEA_GLOBAL_CONFIG_DIR": str(tmp_path / "global"),
           "MSWEA_MINI_CONFIG_PATH": str(mine), "MSWEA_SILENT_STARTUP": "1"}
    code = ("import os, yaml; from miniswarm.run import swarm; c = swarm.app(['-t', 'x', '--print-config'], "
            "standalone_mode=False); print(os.environ['MSWEA_TEST_KEY'], c['agent'], swarm.DEFAULT_OUTPUT_DIR)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[-1] == f"from-mini-env {{'step_limit': 7}} {tmp_path / 'global' / 'swarm_runs'}"
    monkeypatch.setenv("MSWEA_MODEL_NAME", "openai/from-env")
    cfg = get_config_from_spec("mini.yaml")
    cfg["run"], cfg["swarm"] = {"task": "x"}, {"workdir": str(tmp_path), "print_steps": False}
    r = runner.Run(cfg, tmp_path / "out")
    assert get_model(config=r.model_cfg).config.model_name == "openai/from-env"


class CountingAgent(DefaultAgent):
    """A user's own agent class, named in a config by its import path."""

    def step(self):
        self.extra_template_vars["steps_seen"] = self.extra_template_vars.get("steps_seen", 0) + 1
        return super().step()


# --- mini's default model class (chat completions through litellm) on a fake backend --------------------------------


def _reply(content, command=None, finish="tool_calls"):
    calls = [{"id": f"call_{abs(hash(command)) % 10**8}", "type": "function",
              "function": {"name": "bash", "arguments": json.dumps({"command": command})}}] if command else None
    return litellm.ModelResponse(id="chatcmpl-1", model="fake-model", choices=[
        {"index": 0, "finish_reason": finish if command else "stop",
         "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
        usage={"prompt_tokens": 5000, "completion_tokens": 10, "total_tokens": 5010})


@pytest.fixture
def chat(monkeypatch, tmp_path):
    """litellm.completion replaced: the first step writes a file, the second submits; the compaction notes request
    gets text. Every call's arguments are kept. Priced from a registry file."""
    calls, lock = [], threading.Lock()

    def completion(**kw):
        with lock:
            calls.append(kw)
        if kw["messages"][-1]["content"].startswith("The context is getting long"):
            return _reply("NOTES: wrote the file")
        steps = sum(m.get("role") in ("tool", "user") for m in kw["messages"][2:])
        command = "echo hi > made_${AGENT_ID:-a0}.txt" if steps == 0 else SUBMIT
        if "tools" not in kw:   # a text-based model: the command in mini's code block
            return _reply(f"```mswea_bash_command\n{command}\n```")
        return _reply("ok", command)
    monkeypatch.setattr(litellm, "completion", completion)
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"fake-model": {"litellm_provider": "openai", "mode": "chat",
                                                   "input_cost_per_token": 1e-5, "output_cost_per_token": 1e-5}}))
    return calls, registry


def _chat_config(repo, registry, **swarm):
    cfg = get_config_from_spec("mini.yaml")   # no model_class: mini's default, LitellmModel
    cfg["run"] = {"task": "t"}
    cfg["model"] |= {"model_name": "openai/fake-model", "litellm_model_registry": str(registry)}
    cfg["swarm"] = {"workdir": str(repo), "print_steps": False, **swarm}
    return cfg


@pytest.mark.parametrize("n", [1, 2])
def test_minis_default_chat_model_and_a_users_agent_class_work_for_one_agent_and_a_swarm(tmp_path, chat, n):
    calls, registry = chat
    cfg = _chat_config(git_repo(tmp_path / "repo"), registry, n_agents=n)
    cfg["agent"]["agent_class"] = f"{__name__}.CountingAgent"
    run = runner.Run(cfg, tmp_path / "out")
    res = run.run()
    assert {a["exit_status"] for a in res["agents"].values()} == {"Submitted"} and len(res["agents"]) == n
    for agent in run.agents.values():
        assert type(agent.model) is LitellmModel and isinstance(agent, CountingAgent)
        assert isinstance(agent, TriggersMixin)
        assert agent.extra_template_vars["steps_seen"] == 2 and agent.cost == pytest.approx(2 * 5010 * 1e-5)
    assert all(kw["tools"][0]["function"]["name"] == "bash" and kw["model"] == "openai/fake-model" for kw in calls)
    diff = (tmp_path / "out" / "submission.diff").read_text()
    assert all(f"made_a{k}.txt" in diff for k in range(n))
    traj = json.loads((tmp_path / "out" / "a0.traj.json").read_text())
    assert traj["info"]["config"]["agent_type"] == f"{__name__}.CountingAgent"
    assert traj["info"]["config"]["model_type"] == "minisweagent.models.litellm_model.LitellmModel"


@pytest.mark.parametrize("model_class", ["", "litellm_textbased"])
def test_compaction_with_minis_model_classes(tmp_path, chat, model_class):
    """The notes call goes through mini's model.query: tool calls forbidden (a text-based model has no tools), the
    reply's text kept from the FormatError mini raises for a reply without a command, and its cost billed."""
    calls, registry = chat
    cfg = _chat_config(git_repo(tmp_path / "repo"), registry, compact_at_tokens=3000)
    if model_class:   # mini's text-based config and class
        text = get_config_from_spec("mini_textbased.yaml")
        cfg |= {"agent": text["agent"], "environment": text["environment"],
                "model": text["model"] | {k: cfg["model"][k] for k in ("model_name", "litellm_model_registry")}
                | {"model_class": model_class}}
    run = runner.Run(cfg, tmp_path / "out")
    res = run.run()
    agent = run.agents["a0"]
    assert res["agents"]["a0"]["exit_status"] == "Submitted" and res["agents"]["a0"]["compactions"] == 1
    notes = [kw for kw in calls if kw["messages"][-1]["content"].startswith("The context is getting long")]
    assert len(notes) == 1 and ("tool_choice" in notes[0]) == (not model_class)
    assert agent.n_calls == 2 and agent.cost == pytest.approx(3 * 5010 * 1e-5)   # billed, not a step
    assert "NOTES: wrote the file" in agent.messages[2]["content"]
