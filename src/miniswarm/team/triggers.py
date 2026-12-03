"""The run's triggers for its agents (agents/swarm.py): Stop (the run's stop, cost cap and deadline), ContextCap
(ends an agent at the context limit, so its slot can be refilled) and Steps (step lines on stdout). agent_triggers()
puts them, and forced compaction, in order for one agent."""

import re
import time
from typing import Callable

from minisweagent.exceptions import InterruptAgentFlow, LimitsExceeded, TimeExceeded

from miniswarm.agents.compaction import Compaction, estimate_tokens
from miniswarm.agents.swarm import limits_reached


class ContextLimit(InterruptAgentFlow):
    """Raised when the agent's next request would pass the swarm's context limit (its slot may be refilled)."""


class Stopped(InterruptAgentFlow):
    """Raised when the run is stopped (a signal) while the agent works."""


def agent_triggers(env, reason: Callable[[], str], event: Callable[..., None], *, agent_id: str,
                   compact_at_tokens: int = 0, context_tokens: int = 0, print_steps: bool = False,
                   color: bool = True) -> list:
    """One agent's triggers in their order; `env` (mini's environment object) gets the guard (Stop.guard).
    `context_tokens`: context_limit - reserve_tokens."""
    stop, steps = Stop(reason), Steps(agent_id, color) if print_steps else None
    triggers = [steps] if steps else []   # first: before a compaction rewrites the messages
    triggers.append(stop)
    if compact_at_tokens:   # and the stop again after it: the notes call takes time and money
        triggers += [Compaction(compact_at_tokens, event), stop]
    if context_tokens:
        triggers.append(ContextCap(context_tokens, event))
    stop.guard(env, steps)
    return triggers


NOT_EXECUTED = {"output": "", "returncode": -1, "exception_info": "action was not executed"}   # as mini pads it


def _exit(status: str) -> dict:
    return {"role": "exit", "content": status, "extra": {"exit_status": status, "submission": ""}}


class Stop:
    def __init__(self, reason: Callable[[], str]):
        """`reason()`: "signal", "cost" or "time" once the run stops, else ""."""
        self.reason = reason
        self.agent = None   # the agent it guards (set at its first call)
        self.actions = 0    # commands run since the last model call

    def __call__(self, agent) -> None:
        """Before a model call (and again after a compaction, which takes time and money): the run's stop reasons."""
        self.agent, self.actions = agent, 0
        reason = self.reason()
        if reason == "signal":
            raise Stopped(_exit("Stopped"))
        if reason == "cost":
            raise LimitsExceeded(_exit("LimitsExceeded"))
        if reason == "time":
            raise TimeExceeded(_exit("TimeExceeded"))

    def guard(self, env, steps: "Steps | None" = None) -> None:
        """Wraps `env.execute` (on the object: its class stays mini's): once the run stops, the rest of a reply's
        commands are not run (their observations say so, as mini's for actions not executed) and the next model call
        ends the agent. `steps` prints the step line before its commands run."""
        run = type(env).execute.__get__(env)   # the class's: an environment reused by a fresh agent is wrapped once

        def execute(action: dict, *args, **kwargs) -> dict:
            if steps is not None and self.agent is not None:
                steps(self.agent)
            if self.actions and self.reason():
                return dict(NOT_EXECUTED)
            self.actions += 1
            return run(action, *args, **kwargs)
        env.execute = execute


class ContextCap:
    def __init__(self, max_tokens: int, event: Callable[..., None]):
        self.max_tokens, self.event = max_tokens, event

    def __call__(self, agent) -> None:
        if not limits_reached(agent) and (tokens := estimate_tokens(agent.messages)) > self.max_tokens:
            self.event("context_limit", tokens=tokens)
            raise ContextLimit(_exit("ContextLimit"))


class Steps:
    """Prints the messages added since its last call: one line per step, command output and exit. Put it first, before
    a compaction rewrites the messages. The environment (Stop.guard) calls it before a command too, so a step's line
    shows while its commands run; call it once more after the run for the last outputs and the exit."""

    def __init__(self, agent_id: str, color: bool = True):
        self.tag, self.c = f"[{agent_id}] ", _COLORS if color else _NO_COLORS
        self.last = None   # the last message seen

    def __call__(self, agent) -> None:
        msgs = agent.messages
        start = next((i + 1 for i in range(len(msgs) - 1, -1, -1) if msgs[i] is self.last), 0)   # 0: a new history
        for m in msgs[start:]:
            self._print(agent, m)
        self.last = msgs[-1] if msgs else None

    def _print(self, agent, m: dict) -> None:
        c, tag = self.c, self.tag
        extra = m.get("extra") or {}
        if "actions" in extra and m.get("role") != "user":   # a model reply (any of mini's formats)
            cmds = [a["command"] for a in extra["actions"]]
            more = f" (+{len(cmds) - 1} more)" if len(cmds) > 1 else ""
            mins, secs = divmod(int(extra.get("timestamp", time.time()) - agent._start_time), 60)
            line = (f"{c['red']}{tag}{c['bold']}step {agent.n_calls}{c['unbold']} ${agent.cost:.2f} {mins}:{secs:02d}"
                    f"{c['reset']} $ {oneline(cmds[0] if cmds else '', 300)}{more}")
        elif "raw_output" in extra:   # a command's observation
            line = f"{c['green']}{tag}->{c['reset']} {oneline(extra['raw_output'], 300)}"
        elif m.get("role") == "exit":
            line = f"{c['yellow']}{tag}ended: {extra.get('exit_status')}{c['reset']}"
        elif extra.get("interrupt_type") == "FormatError":
            line = f"{c['yellow']}{tag}(no valid tool call){c['reset']}"
        else:
            return
        try:
            print(line, flush=True)
        except OSError:   # a closed pipe, a hung-up terminal (EIO)
            pass


def oneline(text, limit: int) -> str:
    """`text` on one line for the operator's terminal: control characters (ESC, BEL, C1, ...) the model or a command
    printed become "?", so they cannot drive the terminal."""
    flat = " ⏎ ".join(" ".join(ln.split()) for ln in str(text).splitlines() if ln.strip())
    flat = _CONTROL.sub("?", flat)
    return flat if len(flat) <= limit else f"{flat[:limit]}… (+{len(flat) - limit} chars)"


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_COLORS = {"red": "\033[31m", "green": "\033[1;32m", "yellow": "\033[1;33m", "bold": "\033[1m", "unbold": "\033[22m",
           "reset": "\033[0m"}
_NO_COLORS = dict.fromkeys(_COLORS, "")
