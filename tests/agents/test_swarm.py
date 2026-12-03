"""The swarm's agent (mini's DefaultAgent + TriggersMixin): unchanged with no triggers; triggers run before each model
call and may end the agent; what they serialize is saved in the trajectory; the mixin goes on any DefaultAgent
subclass a config names."""
from __future__ import annotations

import json

from minisweagent.agents.default import DefaultAgent

from miniswarm.agents.swarm import TriggersMixin, swarm_agent_class
from tests.helpers import SUBMIT, fc, make_agent, msg


def _strip(messages):
    """Without what differs run to run: timestamps and the response objects' ids and creation times."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in ("timestamp", "created_at")
                    and not (k == "id" and str(v).startswith("resp_"))}
        return [clean(v) for v in x] if isinstance(x, list) else x
    return clean(json.loads(json.dumps(messages, default=str)))


def test_with_no_triggers_it_is_the_default_agent(tmp_path):
    script = [[fc("echo hi")], [msg("no call")], [fc("echo a"), fc("echo b")], [fc(SUBMIT)]]   # fixed ids
    a = make_agent(tmp_path / "a", script, cls=DefaultAgent)
    b = make_agent(tmp_path / "b", script)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    assert b.triggers == []
    assert a.run("t") == b.run("t")
    assert _strip(a.messages) == _strip(b.messages)
    assert a.model.inputs == b.model.inputs   # the same requests
    ta, tb = (json.loads((tmp_path / d / "a0.traj.json").read_text()) for d in "ab")
    assert list(ta) == list(tb) and list(ta["info"]) == list(tb["info"])   # nothing added to the trajectory


def test_triggers_run_in_order_before_each_model_call(tmp_path):
    seen = []
    first = lambda agent: seen.append(("first", agent.n_calls, len(agent.model.inputs)))  # noqa: E731
    second = lambda agent: seen.append(("second", agent.n_calls, len(agent.model.inputs)))  # noqa: E731
    agent = make_agent(tmp_path, ["echo hi", SUBMIT], triggers=[first, second])
    assert agent.run("t")["exit_status"] == "Submitted"
    assert seen == [("first", 0, 0), ("second", 0, 0), ("first", 1, 1), ("second", 1, 1)]


class MyAgent(DefaultAgent):   # a user's subclass, named in a config by its import path
    def execute_actions(self, message):
        self.mine = True
        return super().execute_actions(message)


def test_the_mixin_goes_on_the_class_the_config_names(tmp_path):
    cls = swarm_agent_class(f"{__name__}.MyAgent")
    assert issubclass(cls, TriggersMixin) and issubclass(cls, MyAgent)
    assert (cls.__module__, cls.__name__) == (__name__, "MyAgent")   # the trajectory's agent_type is the user's class
    assert swarm_agent_class("") is not DefaultAgent and issubclass(swarm_agent_class(""), DefaultAgent)
    assert swarm_agent_class(f"{__name__}.MyAgent").__mro__[1] is TriggersMixin
    assert swarm_agent_class(f"{__name__}.Mixed") is Mixed   # one that has the mixin already
    calls = []
    agent = make_agent(tmp_path, [SUBMIT], cls=cls, triggers=[lambda a: calls.append(a.n_calls)])
    assert agent.run("t")["exit_status"] == "Submitted" and agent.mine and calls == [0]
    traj = json.loads((tmp_path / "a0.traj.json").read_text())
    assert traj["info"]["config"]["agent_type"] == f"{__name__}.MyAgent"


class Mixed(TriggersMixin, MyAgent):
    pass


class SavingAgent(DefaultAgent):   # a user's subclass with a save of its own
    def save(self, path, *extra_dicts):
        self.saved = getattr(self, "saved", 0) + 1
        return super().save(path, *extra_dicts, {"info": {"mine": True}})


class Keeper:   # a trigger that keeps something in the trajectory
    def __call__(self, agent):
        pass

    def serialize(self):
        return {"info": {"miniswarm": {"kept": 1}}, "kept_messages": [{"role": "user", "content": "old"}]}


def test_what_a_trigger_serializes_is_saved_also_by_a_user_classs_own_save(tmp_path):
    agent = make_agent(tmp_path, [SUBMIT], cls=swarm_agent_class(f"{__name__}.SavingAgent"), triggers=[Keeper()])
    agent.run("t")
    traj = json.loads((tmp_path / "a0.traj.json").read_text())
    assert agent.saved and traj["info"]["mine"] and traj["info"]["miniswarm"] == {"kept": 1}
    assert traj["kept_messages"][0]["content"] == "old" and traj["info"]["exit_status"] == "Submitted"
    assert traj["trajectory_format"] == "mini-swe-agent-1.1"
