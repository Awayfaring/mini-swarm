"""team/triggers.py: the run's stop (before a call, between a reply's commands), the context limit, step lines."""
from __future__ import annotations

import io
import json
import sys

import pytest
from minisweagent.environments.local import LocalEnvironment

from miniswarm.agents.compaction import Compaction
from miniswarm.team.triggers import Steps, Stop
from tests.helpers import SUBMIT, events, fc, make_agent, msg

BIG = "x" * 3000   # ~1000 tokens of output per step (the estimate is characters / 3)


@pytest.mark.parametrize("reason,status", [("signal", "Stopped"), ("cost", "LimitsExceeded"), ("time", "TimeExceeded")])
def test_the_runs_stop_reason_ends_the_agent_before_its_next_call(tmp_path, reason, status):
    calls = []
    agent = make_agent(tmp_path, ["echo hi"], stop=lambda: reason if len(calls) else "")
    agent.model._query = (lambda orig: lambda *a, **k: calls.append(1) or orig(*a, **k))(agent.model._query)
    assert agent.run("t")["exit_status"] == status and len(calls) == 1


def test_the_guard_keeps_the_environments_class(tmp_path):
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], stop=lambda: "")
    assert type(agent.env) is LocalEnvironment and "execute" in vars(agent.env)
    Stop(lambda: "").guard(agent.env)   # a fresh agent on the same environment: wrapped once, not twice
    assert agent.run("t")["exit_status"] == "Submitted"


def test_the_remaining_actions_of_a_reply_do_not_run_once_the_run_stops(tmp_path):
    """All tool calls of one reply ran back to back: N x the command timeout past a signal or the deadline."""
    agent = make_agent(tmp_path, [[fc("touch first"), fc("touch second")], SUBMIT],
                       stop=lambda: "signal" if (tmp_path / "first").exists() else "")
    agent.run("t")
    assert (tmp_path / "first").exists() and not (tmp_path / "second").exists()
    assert agent.messages[-1]["extra"]["exit_status"] == "Stopped"
    assert "not executed" in json.dumps(agent.messages[-3:])


def test_an_agent_at_its_own_limits_gets_no_compaction_and_no_context_limit(tmp_path):
    """No compaction (a billed call) for an agent already at its step limit, and mini's LimitsExceeded, not ContextLimit
    (which would start a fresh agent)."""
    agent = make_agent(tmp_path, [f"echo {BIG}", [msg("NOTES")], SUBMIT], swarm={"compact_at_tokens": 1500},
                       step_limit=1)
    assert agent.run("t")["exit_status"] == "LimitsExceeded"
    assert len(agent.model.inputs) == 1 and next(t for t in agent.triggers if isinstance(t, Compaction)).calls == []
    (tmp_path / "b").mkdir()
    agent = make_agent(tmp_path / "b", [f"echo {BIG}", f"echo {BIG}", SUBMIT],
                       swarm={"context_limit": 3000, "reserve_tokens": 0}, step_limit=2)
    assert agent.run("t")["exit_status"] == "LimitsExceeded"


def test_one_agent_runs_all_of_a_replys_commands_after_its_time_is_up_as_mini(tmp_path):
    agent = make_agent(tmp_path, [[fc("sleep 1.2"), fc("touch second")], SUBMIT], stop=lambda: "",
                       wall_time_limit_seconds=1)
    assert agent.run("t")["exit_status"] == "TimeExceeded" and (tmp_path / "second").exists()


def test_an_interactive_agent_can_raise_its_limits_at_its_prompt_as_in_mini(tmp_path, monkeypatch):
    from minisweagent.agents.interactive import InteractiveAgent
    from miniswarm.agents.swarm import swarm_agent_class
    from miniswarm.team.triggers import agent_triggers
    answers = iter(["5", "0"])
    monkeypatch.setattr(InteractiveAgent, "_stdin_is_interactive", staticmethod(lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], cls=swarm_agent_class("interactive"), mode="yolo",
                       confirm_exit=False, step_limit=1)
    agent.triggers = agent_triggers(agent.env, lambda: "", lambda kind, **kw: None, agent_id="a0",
                                    compact_at_tokens=100_000, context_tokens=200_000)
    assert agent.run("t")["exit_status"] == "Submitted" and agent.config.step_limit == 5


def test_the_context_limit_ends_the_agent_without_any_extra_call(tmp_path):
    script = [f"echo {BIG}", f"echo {BIG}", SUBMIT]
    agent = make_agent(tmp_path, script, swarm={"context_limit": 3000, "reserve_tokens": 0},
                       events_path=tmp_path / "events.jsonl")
    assert agent.run("t")["exit_status"] == "ContextLimit"
    assert all(k.get("tool_choice") != "none" for k in agent.model.kwargs)   # no notes call: the agent just ends
    assert [e["event"] for e in events(tmp_path)] == ["context_limit"]


def test_step_lines(tmp_path, capsys):
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], swarm={"print_steps": True, "color": False, "agent_id": "a3"})
    agent.run("t")
    agent.triggers[0](agent)   # the runner's call after the run: the last step and the exit
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("[a3] step 1 $0.00") and out[0].endswith("$ echo hi")
    assert out[1].startswith("[a3] -> ") and out[2].startswith("[a3] step 2") and out[-1] == "[a3] ended: Submitted"


def test_a_step_line_shows_before_its_commands_run(tmp_path, capsys, monkeypatch):
    printed, execute = [], LocalEnvironment.execute

    def recording(self, *args, **kwargs):   # what was printed when each command starts
        printed.append(capsys.readouterr().out)
        return execute(self, *args, **kwargs)
    monkeypatch.setattr(LocalEnvironment, "execute", recording)
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], swarm={"print_steps": True, "color": False})
    agent.run("t")
    assert printed[0].startswith("[a0] step 1") and printed[1].splitlines()[-1].startswith("[a0] step 2")


def test_step_lines_go_on_after_a_compaction(tmp_path, capsys):
    agent = make_agent(tmp_path, [f"echo {BIG}", [msg("NOTES")], "echo after", SUBMIT],
                       swarm={"print_steps": True, "color": False, "compact_at_tokens": 1500})
    agent.run("t")
    agent.triggers[0](agent)
    out = capsys.readouterr().out.splitlines()
    assert [ln.split(" $")[0] for ln in out if " step " in ln] == ["[a0] step 1", "[a0] step 2", "[a0] step 3"]
    assert sum(" -> " in ln for ln in out) == 2 and out[-1] == "[a0] ended: Submitted"


def test_step_lines_strip_control_characters(tmp_path, capsys):
    """L3: a model's command (or an output) with ESC/BEL/C1 drove the operator's terminal (OSC 52, ...)."""
    agent = make_agent(tmp_path, ["echo 'a\x1b]52;c;eA==\x07b\x9bc'", SUBMIT], swarm={"print_steps": True, "color": False})
    agent.run("t")
    out = capsys.readouterr().out
    assert not any(ch in out for ch in "\x1b\x07\x9b")
    assert out.splitlines()[0].endswith("$ echo 'a?]52;c;eA==?b?c'")
    assert isinstance(agent.triggers[0], Steps)


def test_a_hung_up_terminal_does_not_end_the_agent(tmp_path, monkeypatch):
    class Gone(io.StringIO):
        def write(self, s):
            raise OSError(5, "Input/output error")
    monkeypatch.setattr(sys, "stdout", Gone())
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], swarm={"print_steps": True})
    agent.run("t")
    assert agent.messages[-1]["extra"]["exit_status"] == "Submitted"
