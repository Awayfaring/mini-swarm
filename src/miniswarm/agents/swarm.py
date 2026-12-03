"""mini-swe-agent's agent plus triggers: swarm_agent_class() puts TriggersMixin on top of the config's agent class.
A trigger is a callable `trigger(agent)` run before every model call; it may change the agent or end it by raising
one of mini's InterruptAgentFlow exceptions, and a trigger's `serialize()` is added to the saved trajectory."""

import time
from pathlib import Path

from minisweagent.agents import get_agent_class


class TriggersMixin:
    def __init__(self, *args, triggers=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.triggers = list(triggers)

    def query(self) -> dict:
        for trigger in self.triggers:
            trigger(self)
        return super().query()

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """The agent class's save, plus what the triggers keep (e.g. the messages compaction dropped)."""
        kept = [t.serialize() for t in self.triggers if hasattr(t, "serialize")]
        return super().save(path, *kept, *extra_dicts)


def limits_reached(agent) -> bool:
    """The agent's own step, cost or time limit is reached: DefaultAgent.query raises LimitsExceeded / TimeExceeded
    next (a trigger that would spend a call or end the agent otherwise leaves it to mini)."""
    c = agent.config
    return (0 < c.step_limit <= agent.n_calls or 0 < c.cost_limit <= agent.cost
            or 0 < c.wall_time_limit_seconds <= int(time.time() - agent._start_time))

def swarm_agent_class(spec: str = "") -> type:
    """The agent class `spec` names (mini's names and import paths; "" = mini's DefaultAgent) with TriggersMixin on top,
    under the same name and module, so the trajectory's agent_type is the configured class, as stock mini writes it."""
    base = get_agent_class(spec or "default")
    if issubclass(base, TriggersMixin):
        return base
    names = {"__module__": base.__module__, "__qualname__": base.__qualname__}
    return type(base.__name__, (TriggersMixin, base), names)
