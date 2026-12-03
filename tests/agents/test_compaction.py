"""agents/compaction.py: when the notes call fires, its backoff and billing, the history it replaces, and the record of
every notes call in the trajectory."""
from __future__ import annotations

import json

from miniswarm.agents.compaction import COMPACT_BACKOFF_TOKENS, COMPACT_REQUEST, Compaction, estimate_tokens
from tests.helpers import SUBMIT, events, fc, make_agent, msg

BIG = "x" * 3000   # ~1000 tokens of output per step (the estimate is characters / 3)


def _notes_calls(agent) -> list[int]:
    return [i for i, k in enumerate(agent.model.kwargs) if k.get("tool_choice") == "none"]


def _compaction(agent) -> Compaction:
    return next(t for t in agent.triggers if isinstance(t, Compaction))


def test_forced_compaction_replaces_the_history_and_keeps_the_record(tmp_path):
    script = [f"echo {BIG}", [msg("NOTES: fixed a.py")], "echo after", SUBMIT]   # the notes call comes before step 2
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500}, events_path=tmp_path / "events.jsonl")
    assert agent.run("t")["exit_status"] == "Submitted"
    assert _compaction(agent).count == 1
    [notes_call] = _notes_calls(agent)
    assert agent.model.inputs[notes_call][-1]["content"] == COMPACT_REQUEST
    after = agent.model.inputs[notes_call + 1]   # [system, instance, notes, the next steps...]
    assert after[0]["role"] == "system" and after[1]["role"] == "user"
    assert after[2]["content"] == "Your notes before the context was rewritten:\nNOTES: fixed a.py"
    assert all(BIG not in json.dumps(m) for m in after)
    assert agent.messages[2]["content"] == after[2]["content"] and BIG not in json.dumps(agent.messages)
    assert [e["event"] for e in events(tmp_path)] == ["compact"]
    assert agent.n_calls == 3   # the notes call is not a step
    assert not list(tmp_path.glob("*.md"))
    traj = json.loads((tmp_path / "a0.traj.json").read_text())   # nothing lost: the dropped messages and the call
    [call] = traj["compaction_calls"]
    assert call["request"]["content"] == COMPACT_REQUEST and call["reply"]["output"][0]["content"][0]["text"] == \
        "NOTES: fixed a.py"
    assert BIG in json.dumps(call["dropped"]) and call["dropped"][0]["object"] == "response"
    assert traj["messages"][2]["extra"] == {"compaction": 1} and traj["messages"][-1]["role"] == "exit"
    assert traj["info"]["miniswarm"] == {"compact_at_tokens": 1500, "compactions": 1}


def test_a_failed_compaction_changes_nothing_but_is_recorded(tmp_path):
    script = [f"echo {BIG}", [fc("ls")], "echo after", SUBMIT]   # the notes reply calls a tool
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500}, events_path=tmp_path / "events.jsonl")
    agent.run("t")
    assert _compaction(agent).count == 0 and [e["event"] for e in events(tmp_path)] == ["compact_failed"]
    [notes_call] = _notes_calls(agent)
    sent, then = agent.model.inputs[notes_call], agent.model.inputs[notes_call + 1]
    assert then[:len(sent) - 1] == sent[:-1]   # the history went on as before
    [call] = json.loads((tmp_path / "a0.traj.json").read_text())["compaction_calls"]
    assert call["dropped"] == [] and call["reply"]["output"][0]["type"] == "function_call"


def test_a_cut_off_compaction_reply_changes_nothing(tmp_path):
    """L4: notes cut off by max_output_tokens replaced the whole history."""
    script = [f"echo {BIG}", {"output": [msg("NOTES: half")], "status": "incomplete",
                              "incomplete_details": {"reason": "max_output_tokens"}}, SUBMIT]
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500}, events_path=tmp_path / "events.jsonl")
    assert agent.run("t")["exit_status"] == "Submitted"
    assert _compaction(agent).count == 0 and BIG in json.dumps(agent.messages)
    assert [(e["event"], "cut off" in e["error"]) for e in events(tmp_path)] == [("compact_failed", True)]


def test_after_a_failed_try_the_next_waits_for_the_backoff(tmp_path):
    def step(tokens):
        return {"output": [fc("echo hi")], "usage": {"input_tokens": tokens, "output_tokens": 0}}
    script = [step(2000), [fc("ls")], step(2000 + COMPACT_BACKOFF_TOKENS - 100), step(2000 + COMPACT_BACKOFF_TOKENS + 100),
              [msg("NOTES")], SUBMIT]
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500})
    agent.run("t")
    assert _notes_calls(agent) == [1, 4]   # not before step 3 (under the backoff), again before step 4
    assert _compaction(agent).count == 1


def test_a_first_message_over_the_threshold_does_not_compact_on_every_call(tmp_path):
    agent = make_agent(tmp_path, [[msg("NOTES")], "echo a", "echo b", SUBMIT],
                       swarm={"compact_at_tokens": 100}, instance_template="y" * 3000 + " {{task}}")
    assert agent.run("t")["exit_status"] == "Submitted"
    assert _notes_calls(agent) == [0]   # before the first call, and never again


def test_a_stop_during_the_compaction_call_ends_the_agent_before_another_call(tmp_path):
    """L1: a stop that came during the notes call (failed or not) was not checked again: one more billed call and one
    more command ran."""
    script = [f"echo {BIG}", {"error": "RateLimitError"}, "touch late", SUBMIT]
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500}, events_path=tmp_path / "events.jsonl",
                       stop=lambda: "signal" if len(agent.model.inputs) > 1 else "")
    assert agent.run("t")["exit_status"] == "Stopped"
    assert len(agent.model.inputs) == 2 and not (tmp_path / "late").exists()
    assert [e["event"] for e in events(tmp_path)] == ["compact_failed"]
    script = [f"echo {BIG}", [msg("NOTES")], "touch late", SUBMIT]   # the stop comes while the notes are written
    (tmp_path / "b").mkdir()
    agent = make_agent(tmp_path / "b", script, swarm={"compact_at_tokens": 1500},
                       stop=lambda: "signal" if len(agent.model.inputs) > 1 else "")
    assert agent.run("t")["exit_status"] == "Stopped"
    assert _compaction(agent).count == 1 and len(agent.model.inputs) == 2 and not (tmp_path / "b" / "late").exists()


def test_the_estimate(tmp_path):
    response = {"object": "response", "usage": {"input_tokens": 100, "output_tokens": 20}, "output": [],
                "extra": {"cost": 0}}
    later = {"role": "user", "content": "y" * 300, "extra": {"ignored": "z" * 999}}
    chars = lambda m: len(json.dumps({k: v for k, v in m.items() if k != "extra"}))  # noqa: E731
    assert estimate_tokens([{"role": "system", "content": "s"}, response, later]) == 120 + -(-chars(later) // 3)
    no_usage = {**response, "usage": {"output_tokens": 5}}   # M11: some local servers report no input tokens
    msgs = [{"role": "system", "content": "s"}, no_usage, later]
    assert estimate_tokens(msgs) == -(-sum(map(chars, msgs)) // 3)
    chat = {"role": "assistant", "content": "c", "extra": {"response": {"usage": {"prompt_tokens": 100,
                                                                                  "completion_tokens": 20}}}}
    assert estimate_tokens([{"role": "system", "content": "s"}, chat, later]) == 120 + -(-chars(later) // 3)


def test_a_second_run_starts_the_request_from_its_own_first_message(tmp_path):
    """L7: the compaction state of the first run cut the second run's requests down to [system, user]."""
    script = [f"echo {BIG}", [msg("NOTES")], SUBMIT, "echo two", SUBMIT]
    agent = make_agent(tmp_path, script, swarm={"compact_at_tokens": 1500})
    agent.run("t")
    assert _compaction(agent).count == 1
    agent.run("t2")
    last = agent.model.inputs[-1]
    assert len(last) == 4 and "two" in json.dumps(last[-1])   # system, user, the call, its output


def test_minis_global_limit_during_the_notes_call_ends_the_agent_as_in_mini(tmp_path, monkeypatch):
    """The error mini's model raises after billing a call past MSWEA_GLOBAL_CALL_LIMIT was taken for a failed
    compaction: one more paid call."""
    import pytest
    from minisweagent.models import GLOBAL_MODEL_STATS
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", GLOBAL_MODEL_STATS.n_calls + 2)   # the second call passes it
    agent = make_agent(tmp_path, [f"echo {BIG}", [msg("NOTES")], SUBMIT], swarm={"compact_at_tokens": 1500})
    with pytest.raises(RuntimeError, match="Global cost/call limit"):
        agent.run("t")
    assert len(agent.model.inputs) == 2 and agent.messages[-1]["extra"]["exit_status"] == "RuntimeError"


def test_a_model_that_picks_among_models_gets_no_tool_choice_when_one_is_text_based():
    from minisweagent.models.extra.roulette import RouletteModel
    from miniswarm.agents.compaction import _text_based
    text = {"model_name": "openai/gpt-5", "model_class": "litellm_textbased"}
    tools = {"model_name": "openai/gpt-5", "model_class": "litellm"}
    assert _text_based(RouletteModel(model_kwargs=[tools, text]))
    assert not _text_based(RouletteModel(model_kwargs=[tools, tools]))
