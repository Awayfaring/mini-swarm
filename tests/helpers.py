"""Shared test helpers: the default config (mini's mini.yaml and the swarm section), scripted agents, a scratch git
repository."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment

from miniswarm.agents.swarm import swarm_agent_class
from miniswarm.run.swarm import SWARM_DEFAULTS, app
from miniswarm.scripted import ScriptedResponseModel, fc, msg  # noqa: F401  (re-exported)
from miniswarm.team.triggers import agent_triggers
from miniswarm.utils.files import append_jsonl

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
FAKE_PODMAN = ROOT / "tests" / "fake_podman.sh"
SwarmAgent = swarm_agent_class()   # mini's DefaultAgent with the triggers
# local images for the podman tests, with bash, git and tar (for the queue's: ideally dash and mawk, no python3)
TEST_IMAGES = [i for i in os.environ.get("MINISWARM_TEST_IMAGES", "").split(",") if i]
podman = pytest.mark.skipif(
    os.environ.get("MINISWARM_PODMAN_TESTS") != "1" or not TEST_IMAGES or not shutil.which("podman"),
    reason="set MINISWARM_PODMAN_TESTS=1 and MINISWARM_TEST_IMAGES")


def need_image(image: str) -> None:
    if subprocess.run(["podman", "image", "exists", image]).returncode:
        pytest.skip(f"{image} is not available")


def swarm(*argv):
    """`swarm ARGV` in-process; returns what main returned (the printed config or the result)."""
    return app(list(argv), standalone_mode=False)


def events(out: Path, kind: str | None = None) -> list[dict]:
    """The events.jsonl in `out` (those of `kind`); [] if there is none."""
    p = out / "events.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []
    return [e for e in rows if kind is None or e["event"] == kind]


def default_config() -> dict:
    """What `swarm` runs with no -c: mini's mini.yaml and the swarm section's defaults."""
    return {"swarm": dict(SWARM_DEFAULTS), **get_config_from_spec("mini.yaml")}


def make_agent(tmp_path, replies, cls=SwarmAgent, agent_id="a0", swarm: dict | None = None, stop=None,
               events_path=None, **kwargs):
    """An agent over a ScriptedResponseModel and mini's LocalEnvironment in tmp_path, with mini.yaml's templates; its
    trajectory goes to tmp_path/<agent_id>.traj.json. kwargs override the agent config. With `swarm` (keys of the
    swarm: section: compact_at_tokens, context_limit, reserve_tokens, print_steps, color, agent_id) or `stop` (the
    run's stop reason), a SwarmAgent gets the triggers a run gives it (team/triggers.py); events go to `events_path`."""
    cfg = default_config()
    agent_cfg = {**cfg["agent"], "output_path": tmp_path / f"{agent_id}.traj.json", **kwargs}
    model = ScriptedResponseModel(replies=replies, **{k: v for k, v in cfg["model"].items() if k != "model_kwargs"})
    env = LocalEnvironment(cwd=str(tmp_path), env=cfg["environment"]["env"], timeout=5)
    if cls is SwarmAgent and (swarm is not None or stop is not None):
        s = {"agent_id": agent_id, "print_steps": False, "color": True, "compact_at_tokens": 0, "context_limit": 0,
             "reserve_tokens": 2048, **(swarm or {})}
        aid = s["agent_id"]
        event = (lambda kind, **kw: append_jsonl(events_path, {"event": kind, "agent": aid, **kw})) if events_path \
            else (lambda kind, **kw: None)
        agent_cfg["triggers"] = agent_triggers(
            env, stop or (lambda: ""), event, agent_id=aid, compact_at_tokens=s["compact_at_tokens"],
            context_tokens=s["context_limit"] and s["context_limit"] - s["reserve_tokens"],
            print_steps=s["print_steps"], color=s["color"])
    return cls(model, env, **agent_cfg)


def git_repo(path: Path, files: dict[str, str] | None = None) -> Path:
    """A git repository at `path` with `files` committed."""
    path.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    for name, text in (files or {"a.txt": "one\ntwo\nthree\n"}).items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-qm", "init")
    return path


def run_config(task: str, workdir: Path, replies, **swarm) -> dict:
    """A run config like `swarm -t TASK --scripted ...` builds, in `workdir`."""
    cfg = default_config()
    cfg["run"] = {"task": task}
    cfg["model"] = {**cfg["model"], "model_class": "miniswarm.scripted.ScriptedResponseModel", "model_name": "scripted",
                    "replies": replies}
    cfg["swarm"] = {**cfg["swarm"], "workdir": str(workdir), "print_steps": False, **swarm}
    return cfg
