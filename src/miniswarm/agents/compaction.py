"""Forced compaction, a trigger of the swarm's agents (agents/swarm.py; `swarm.compact_at_tokens`): above the
threshold, one extra model call without tools asks for notes, and the agent's messages become [system message, first
user message, the notes]. Every notes call is saved in the trajectory under `compaction_calls` (docs/usage.md)."""

import json
import math
from typing import Callable

from minisweagent.exceptions import FormatError, InterruptAgentFlow

from miniswarm.agents.swarm import limits_reached

COMPACT_REQUEST = ("The context is getting long. Your history will be replaced by the first message and the notes you "
                   "write now, and your earlier reasoning is dropped; the files on disk (and the work queue, if there is "
                   "one) stay as they are. Write the notes you need to continue: what you changed (files and what), what "
                   "you were checking, open leads, how to build and run tests. No tool calls.")
COMPACT_NOTES = "Your notes before the context was rewritten:\n{notes}"
COMPACT_BACKOFF_TOKENS = 20_000


def estimate_tokens(messages: list[dict]) -> int:
    """The size of the next request: the last response's reported input + output tokens plus the characters added
    since, / 3; with no such response (none yet, or one that reports no input tokens): all the characters, / 3."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        response = m if m.get("object") == "response" else (m.get("extra") or {}).get("response")
        if isinstance(response, dict):   # a model reply (Responses API, or chat completions in extra.response)
            usage = response.get("usage") or {}
            inp = usage.get("input_tokens") or usage.get("prompt_tokens")
            if isinstance(inp, int) and inp > 0:
                out = usage.get("output_tokens") or usage.get("completion_tokens") or 0
                return inp + out + math.ceil(sum(map(_chars, messages[i + 1:])) / 3)
            break
    return math.ceil(sum(map(_chars, messages)) / 3)


def _chars(m: dict) -> int:
    return len(json.dumps({k: v for k, v in m.items() if k != "extra"}, default=str))


class Compaction:
    def __init__(self, at_tokens: int, event: Callable[..., None]):
        """`event(kind, **fields)` logs compact / compact_failed (the runner writes them to events.jsonl)."""
        self.at_tokens = self.above = at_tokens
        self.event = event
        self.count = 0
        self.calls: list[dict] = []   # every notes call: request, reply, cost, dropped (the messages it replaced)

    def __call__(self, agent) -> None:
        before = estimate_tokens(agent.messages)
        if before <= self.above or limits_reached(agent):
            return
        self.above = before + COMPACT_BACKOFF_TOKENS
        notes = self._notes(agent)
        if notes is None:
            return
        self.count += 1
        self.calls[-1]["dropped"] = agent.messages[2:]
        agent.messages = agent.messages[:2] + [agent.model.format_message(
            role="user", content=COMPACT_NOTES.format(notes=notes), extra={"compaction": self.count})]
        after = estimate_tokens(agent.messages)
        # a first message already over the threshold must not compact on every call
        self.above = after + COMPACT_BACKOFF_TOKENS if after > self.at_tokens else self.at_tokens
        self.event("compact", tokens_before=before, tokens_after=after, notes_chars=len(notes))

    def _notes(self, agent) -> str | None:
        """The notes call: the reply's text, or None if the call failed or the reply has a tool call, no text or was
        cut off."""
        model = agent.model
        request = model.format_message(role="user", content=COMPACT_REQUEST)
        try:
            reply = model.query(agent.messages + [request], **({} if _text_based(model) else {"tool_choice": "none"}))
        except FormatError as e:   # no tool call, as asked: mini's models keep the response and its cost in it
            reply = e.messages[0]
        except InterruptAgentFlow:
            raise
        except Exception as e:
            if isinstance(e, RuntimeError) and str(e).startswith("Global cost/call limit exceeded"):
                raise   # mini's global limit (raised after the call was billed): it ends the agent, as in mini
            self.event("compact_failed", error=repr(e)[:500])
            return None
        extra = reply.get("extra") or {}
        agent.cost += extra.get("cost", 0.0)
        response = extra.get("response", reply)   # the model's response (the reply itself for the Responses API)
        self.calls.append({"request": request, "reply": response, "cost": extra.get("cost", 0.0), "dropped": []})
        text, cut = _text(response)
        if not text.strip() or extra.get("actions"):
            self.event("compact_failed", error="tool call in the reply" if extra.get("actions") else "empty reply")
            return None
        if cut:   # e.g. max_output_tokens: partial notes would replace the history
            self.event("compact_failed", error="reply cut off")
            return None
        return text.strip()

    def serialize(self) -> dict:
        return {"info": {"miniswarm": {"compact_at_tokens": self.at_tokens, "compactions": self.count}},
                "compaction_calls": self.calls}


def _text_based(model) -> bool:
    """A text-based model (actions parsed from the text: no tools), or one that picks among models (RouletteModel,
    InterleavingModel) of which one is."""
    return hasattr(model.config, "action_regex") or any(map(_text_based, getattr(model, "models", [])))


def _text(response) -> tuple[str, bool]:
    """A model response's text and whether it was cut off: chat completions (`choices`), the Responses API (`output`),
    or a plain message (`content`)."""
    if not isinstance(response, dict):
        return "", False
    if response.get("choices"):
        choice = response["choices"][0]
        return (choice.get("message") or {}).get("content") or "", choice.get("finish_reason") == "length"
    if "output" in response:
        return "".join(part.get("text", "") for item in response.get("output") or [] if item.get("type") == "message"
                       for part in item.get("content") or []), response.get("status") == "incomplete"
    return (c if isinstance(c := response.get("content"), str) else ""), False
