"""Run one task with one agent or a swarm of them: `run_swarm(config, output_dir)`, what `swarm` calls. `config` is a
merged mini-swe-agent config plus the `swarm:` section (SwarmConfig); limits, environments and the output files are
described in docs/usage.md and docs/config.md."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from minisweagent.agents.default import AgentConfig
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments import docker as mini_docker
from minisweagent.environments import get_environment_class
from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model, get_model_class, get_model_name

from miniswarm.agents.compaction import Compaction
from miniswarm.agents.swarm import swarm_agent_class
from miniswarm.queue import units_sh
from miniswarm.team.triggers import Steps, agent_triggers
from miniswarm.team.workspace import Aborted, Repo, Volume, mount_opts
from miniswarm.utils.files import append_jsonl, atomic_write

TEAM_TEMPLATE = """

## Team
You share one checkout with {{ n_agents - 1 }} other agents working in parallel on this task. The work queue is the \
shared to-do list:
  {{ units }} ls                      list the units (open, claimed, done)
  {{ units }} add <title>             add a bug or an area you found
  {{ units }} claim <id>              claim a unit before you work on it
  {{ units }} done <id> <outcome>     mark it done, with one line on what you did
List the queue first. Add the bugs and areas you find, claim a unit before you work on it, and mark it done when you are \
finished. Do not edit a file another agent has claimed unless you have to, and re-read a file before you edit it: the \
others may have changed it. When nothing more is worth fixing, submit the way this task describes."""
REFILL = {"ContextLimit"}                       # exits after which a slot gets a fresh agent
TEAM_REFILL = REFILL | {"ContextWindowExceededError"}
RUN_FILES = ("config.yaml", "result.json", "events.jsonl", "submission.diff", "queue", "start")
# what a run writes in its output directory: one that has any of them holds another run
NO_CONTAINER_TIMEOUT = 24 * 3600   # seconds a container lives in a run without a time limit (container_timeout)


class SwarmConfig(BaseModel):
    """The `swarm:` section of a config."""
    model_config = ConfigDict(extra="forbid")

    n_agents: int = 1
    """Agents at once, in one checkout."""
    queue: bool | None = None
    """The work queue and the team section; None: on for more than one agent."""
    workdir: str = ""
    """The task directory on this machine; "" = environment.cwd for a local environment, else the current directory."""
    compact_at_tokens: int = 0
    """Forced compaction above this request size (tokens); 0 = off."""
    context_limit: int = 0
    """An agent whose next request would pass this many tokens (minus reserve_tokens) ends and is replaced; 0 = off."""
    reserve_tokens: int = 2048
    max_spawns: int | None = None
    """Refills stop once this many agents have started (the first n_agents always start; 0: no refills); None = 10 x
    n_agents."""
    refill_min_seconds: float = 0
    """Start a fresh agent in a freed slot only while at least this much of the time limit is left."""
    max_claims: int = 2
    """Open queue claims per agent."""
    team_template: str = TEAM_TEMPLATE
    """Appended to the instance template of every agent of a team (jinja: units, n_agents, agent_id)."""
    mount_options: str = ""
    """Appended to every mount the swarm adds in a container, e.g. ":z" for SELinux."""
    print_steps: bool = True
    color: bool = True

    @model_validator(mode="after")
    def _check(self):
        if self.n_agents < 1:
            raise ValueError("n_agents must be >= 1")
        if self.context_limit and self.compact_at_tokens and \
                self.compact_at_tokens >= self.context_limit - self.reserve_tokens:
            raise ValueError("compact_at_tokens must be below context_limit - reserve_tokens")
        if min(self.compact_at_tokens, self.context_limit, self.refill_min_seconds, self.max_spawns or 0) < 0 \
                or self.max_claims < 1:
            raise ValueError("swarm limits must be >= 0 (claims >= 1)")
        return self

    @property
    def team(self) -> bool:
        return self.queue if self.queue is not None else self.n_agents > 1


class Run:
    def __init__(self, config: dict, output_dir: str | Path, stop_event: threading.Event | None = None,
                 abort_event: threading.Event | None = None):
        self.config = config
        self.task = (config.get("run") or {}).get("task")
        if not self.task:
            raise ValueError("no task: give it with -t or as run.task in a config")
        self.sc = SwarmConfig(**(config.get("swarm") or {}))
        self.agent_cfg = dict(config.get("agent") or {})
        self.agent_class = swarm_agent_class(self.agent_cfg.pop("agent_class", ""))   # an unknown class fails here
        if self.sc.n_agents > 1 and issubclass(self.agent_class, InteractiveAgent):   # their prompts would collide
            raise ValueError(f"agent class {self.agent_class.__name__} prompts on the terminal: use it with one agent")
        self.env_cfg = dict(config.get("environment") or {})
        self.model_cfg = dict(config.get("model") or {})
        get_model_class(get_model_name(None, self.model_cfg), self.model_cfg.get("model_class", ""))   # and here
        self.env_class = get_environment_class(self.env_cfg.pop("environment_class", "") or "local")
        self.shared = self.sc.n_agents > 1 or self.sc.team   # a swarm: an environment per agent
        self.local = issubclass(self.env_class, LocalEnvironment)
        self.docker = self.shared and issubclass(self.env_class, DockerEnvironment)
        if self.shared and not (self.local or self.docker):
            raise ValueError(f"environment class {self.env_class.__name__}: several agents (or the queue) work with a "
                             "local or docker environment only; use it with one agent (-n 1)")
        if self.docker and not self.env_cfg.get("image"):
            raise ValueError("environment.image is required for a container run")
        self.out = Path(output_dir).resolve()
        self.signal = stop_event or threading.Event()
        self.abort = abort_event or threading.Event()
        self.events = self.out / "events.jsonl"
        self.agents: dict = {}
        self.status: dict[str, str] = {}
        self._lock = threading.Lock()
        self._spawned = 0
        self.errors: list[Exception] = []   # what ended a slot (logged as `error` events)
        self.raised: set[str] = set()       # the agents that ended on an exception (mini's run re-raised it)
        self.envs: list = []                # the environments open (closed once each, _close)
        self.close_failed = False
        cwd = self.env_cfg.get("cwd", "") if self.local else ""
        self.workdir = Path(self.sc.workdir or cwd or os.getcwd()).resolve()
        if not self.workdir.is_dir():
            raise ValueError(f"task directory {self.workdir} does not exist")
        defaults = AgentConfig.model_fields
        self.cap = float(self.agent_cfg.get("cost_limit", defaults["cost_limit"].default))
        self.wall = int(self.agent_cfg.get("wall_time_limit_seconds", defaults["wall_time_limit_seconds"].default))
        self.max_spawns = self.sc.max_spawns if self.sc.max_spawns is not None else 10 * self.sc.n_agents
        self.t0, self.deadline = time.time(), None
        self.volume: Volume | None = None   # a container run's checkout

    # --- the run -------------------------------------------------------------------------------------------

    def run(self) -> dict:
        if self.workdir.is_relative_to(self.out):   # it would be left out of the snapshots: an empty diff
            raise ValueError(f"the output directory {self.out} holds the task directory: use another")
        # the task directory is diffed when the agents work in it (local) or in a copy of it (a container swarm)
        self.repo = Repo.find(self.workdir, exclude=[self.out], abort=self.abort) if self.local or self.docker else None
        if self.docker and self.repo is None:
            raise ValueError(f"{self.workdir} is in no git repository: a container run copies a checkout's files and "
                             "returns a diff (run `git init` there first)")
        self._claim_output_dir()
        self.start = self.submission_error = None
        if self.repo is not None:
            try:   # a broken checkout costs the diff, not the run (a container run: there is nothing to copy)
                self.start = self.repo.snapshot(log=self._git_warning)
            except (RuntimeError, OSError) as e:
                if self.docker:
                    raise
                self.submission_error = f"start snapshot: {str(e)[:2000]}"
                self._event("git_error", op="start", error=str(e)[:2000])
        self.queue_dir = units_sh.install(self.out / "queue") if self.sc.team else None
        result, keep = None, False
        try:
            if self.docker:
                mini_docker.subprocess = _OWN_SESSION   # mini's module looks it up at each call; restored at the end
                self._make_volume()
            self.env = None if self.shared else self._open()   # one agent's environment, kept for its refills
            self.t0 = time.time()   # the run's clock starts when the agents do (after the environment), as mini's
            self.deadline = self.t0 + self.wall if self.wall else None
            self._spawned = self.sc.n_agents   # a0 .. a{n-1}; refills continue from a{n}
            self._wait([(self._run_slot, k) for k in range(self.sc.n_agents)])
            if not self.agents and self.errors:
                raise self.errors[0]   # no agent could be made (e.g. a model config error): nothing ran
            # the containers go first: what the agents left running there stops writing (or no diff is taken)
            self._cleanup()
            if self.close_failed and self.docker:
                self.start, self.submission_error = None, "a container could not be removed: no diff collected"
            result = self._collect()
            if self.docker and result["submission"] is None:   # the volume holds the only copy of the agents' work
                keep, v = True, self.volume
                result["submission_error"] += (f"; the agents' files are kept in volume {v.name} (remove it with "
                                               f"`{v.exe} volume rm {v.name}`)")
        finally:
            self._cleanup()
            mini_docker.subprocess = subprocess
            if self.volume is not None and not keep and (error := self.volume.remove()):
                self._event("error", op="remove", volume=self.volume.name, error=error)
            if self.abort.is_set():   # ended at once: the commands in flight (local, or their docker/podman clients)
                kill_children()
            shutil.rmtree(self.out / "start", ignore_errors=True)
        atomic_write(self.out / "result.json", json.dumps(result, indent=2, default=str))
        return result

    def _cleanup(self) -> None:
        """Close the environments still open (a second call does nothing)."""
        for env in list(self.envs):
            self._close(env)

    def _open(self, aid: str = ""):
        """An environment of the config's class: one agent's as the config makes it (a local one in swarm.workdir if
        that is set), a swarm agent's in the task directory or the volume, with its queue variables."""
        cfg = dict(self.env_cfg)
        if self.local and (self.shared or self.sc.workdir):
            cfg["cwd"] = str(self.workdir)
        if self.sc.team:
            cfg["env"] = {**cfg.get("env", {}), "AGENT_ID": aid, "UNITS_MAX_CLAIMS": str(self.sc.max_claims),
                          "UNITS_DIR": str(self.queue_dir)}
        if self.docker:
            cfg = self._container(cfg)
        env = self.env_class(**cfg)
        with self._lock:
            self.envs.append(env)
        return env

    def _close(self, env) -> None:
        """Once per environment: a container swarm's container is removed at once (rm -f; mini's cleanup() stops it in
        the background, which is too late for the diff), any other environment gets its own cleanup(), if it has one.
        A failure is logged: it costs neither the other environments nor the results."""
        with self._lock:
            if env not in self.envs:
                return
            self.envs.remove(env)
        try:
            if self.docker:
                cid, env.container_id = env.container_id, None   # and mini's __del__ does nothing more
                if cid:
                    subprocess.run([env.config.executable, "rm", "-f", cid], capture_output=True, timeout=120,
                                   start_new_session=True, check=True)
            elif hasattr(env, "cleanup"):
                env.cleanup()
        except Exception as e:
            self.close_failed = True
            self._event("error", op="cleanup", error=repr(e)[:2000])

    def _claim_output_dir(self) -> None:
        """Create the output directory and its config.yaml, refusing one that holds an earlier or a concurrent run
        (its queue, git directory and events would be mixed into this one's, or this run's removed)."""
        if self.out.exists() and not self.out.is_dir():
            raise ValueError(f"{self.out} is a file: give an output directory")
        self.out.mkdir(parents=True, exist_ok=True)
        left = [n for n in RUN_FILES if os.path.lexists(self.out / n)] + [p.name for p in self.out.glob("*.traj.json")]
        try:
            if left:
                raise FileExistsError
            fd = os.open(self.out / "config.yaml", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        except FileExistsError:
            raise ValueError(f"{self.out} holds an earlier run ({', '.join(left or ['config.yaml'])}): use another "
                             "output directory") from None
        with os.fdopen(fd, "w") as f:
            f.write(yaml.safe_dump(self.config, sort_keys=False))

    def _wait(self, calls: list[tuple]) -> None:
        """Run each (function, *args) in a thread of its own and wait for all of them, or raise Aborted as soon as the
        abort event is set (the threads are left to the caller's exit: their commands are killed by the cleanup)."""
        pool = ThreadPoolExecutor(max_workers=len(calls))
        futures = [pool.submit(*c) for c in calls]
        try:
            while wait(futures, timeout=0.2).not_done:
                if self.abort.is_set():
                    raise Aborted("ended at once: nothing collected")
            for f in futures:
                f.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _run_slot(self, k: int) -> None:
        """One slot of a parallel run: its agent, then fresh ones while it ends at the context limit. An error here
        (a model that cannot be made, ...) ends this slot only."""
        aid = f"a{k}"
        cost_limit, wall = self.cap, self.wall   # the first agents get the run's limits as they are (mini's, for one)
        try:
            while True:
                agent = self._agent(aid, cost_limit=cost_limit, wall=wall)
                status = self._run_agent(agent, aid, k)
                if status not in (TEAM_REFILL if self.sc.team else REFILL) or self._stop_reason():
                    return
                if not (aid := self._reserve_refill()):
                    return
                cost_limit, wall = (self.cap - self.cost() if self.cap > 0 else 0), self._left_s()
                self._event("refill", aid, after=status, slot=k)
        except Exception as e:
            self._failed(aid, e)

    def _failed(self, aid: str, e: Exception) -> None:
        self.errors.append(e)
        self.raised.add(aid)
        self.status.setdefault(aid, "error")
        self._event("error", aid, error=repr(e)[:2000])

    def _agent(self, aid: str, *, cost_limit: float, wall: int):
        cfg = dict(self.agent_cfg)
        cfg.update(cost_limit=cost_limit, wall_time_limit_seconds=wall, output_path=self.out / f"{aid}.traj.json")
        if self.sc.team and "instance_template" in cfg:   # none: AgentConfig refuses it, as for one agent
            cfg["instance_template"] = cfg["instance_template"].rstrip("\n") + self.sc.team_template
        model = get_model(config=self.model_cfg)
        env = self._open(aid) if self.shared else self.env
        triggers = agent_triggers(
            env, self._stop_reason if self.sc.n_agents > 1 else (lambda: "signal" if self.signal.is_set() else ""),
            lambda kind, **kw: self._event(kind, aid, **kw), agent_id=aid, compact_at_tokens=self.sc.compact_at_tokens,
            context_tokens=self.sc.context_limit and self.sc.context_limit - self.sc.reserve_tokens,
            print_steps=self.sc.print_steps, color=self.sc.color and "NO_COLOR" not in os.environ)
        try:
            agent = self.agent_class(model, env, triggers=triggers, **cfg)
        except Exception:
            if self.shared:
                self._close(env)
            raise
        with self._lock:
            self.agents[aid] = agent
        return agent

    def _run_agent(self, agent, aid: str, slot: int) -> str:
        kwargs = {}
        if self.sc.team:
            kwargs |= {"units": str(self.queue_dir.parent / "bin" / "units"), "n_agents": self.sc.n_agents,
                       "agent_id": aid}
        self._event("start", aid, slot=slot)
        try:
            agent.run(self.task, **kwargs)
        except Exception as e:   # mini's run has saved the exit message (the exception's name) and re-raised
            self._failed(aid, e)
        finally:
            if self.shared:
                self._close(agent.env)
        for t in agent.triggers:
            if isinstance(t, Steps):
                t(agent)   # the last step and the exit
        last = agent.messages[-1] if agent.messages else {}
        status = (last.get("extra") or {}).get("exit_status", "") if last.get("role") == "exit" else "error"
        self.status[aid] = status or "error"
        self._event("end", aid, exit_status=self.status[aid], cost=agent.cost, n_calls=agent.n_calls)
        if self.sc.team:
            self._release(aid)
        return self.status[aid]

    # --- limits ----------------------------------------------------------------------------------------------

    def cost(self) -> float:
        with self._lock:
            return sum(a.cost for a in self.agents.values())

    def _left_s(self) -> int:
        return max(1, int(self.deadline - time.time())) if self.deadline else 0

    def _stop_reason(self) -> str:
        if self.signal.is_set():
            return "signal"
        if self.cap > 0 and self.cost() >= self.cap:
            return "cost"
        if self.deadline and time.time() >= self.deadline:
            return "time"
        return ""

    def _reserve_refill(self) -> str | None:
        """The id of a fresh agent for a freed slot, or None: no spawns, time or budget left."""
        if self.deadline and self.deadline - time.time() <= max(self.sc.refill_min_seconds, 1):
            return None
        if self.cap > 0 and self.cost() >= self.cap:
            return None
        with self._lock:   # check and count at once: slots refilling together never pass max_spawns
            if self._spawned >= self.max_spawns:
                return None
            self._spawned += 1
            return f"a{self._spawned - 1}"

    # --- workspaces, environments, queue -------------------------------------------------------------------

    def _container(self, cfg: dict) -> dict:
        """The config of a swarm agent's container: mini's DockerEnvironment keys, with the volume and the queue mounted
        (run_args) and the agents working in the task directory in the volume."""
        inside = cfg.get("cwd") or str(self.repo.top)   # the volume holds the checkout, the agents work in the task dir
        cfg["cwd"] = str(Path(inside) / self.workdir.relative_to(self.repo.top))
        o = self.sc.mount_options
        mounts = ["-v", f"{self.volume.name}:{inside}{mount_opts('nocopy', o)}"]   # not the image's files there
        if self.queue_dir is not None:
            root = self.queue_dir.parent
            mounts += ["-v", f"{root}:{root}{o}", "-v", f"{root / 'bin'}:{root / 'bin'}{mount_opts('ro', o)}"]
        # --init: `sleep` (PID 1) ignores SIGTERM, so without it every `podman rm -f` waits 10 s
        run_args = list(cfg.get("run_args", ["--rm"]))
        cfg["run_args"] = run_args + ([] if "--init" in run_args else ["--init"]) + mounts
        # the container (`--rm`) lives until its `sleep` ends: never before the run does (mini's 2h would end long runs)
        cfg.setdefault("container_timeout", str(self.wall + 3600 if self.wall else NO_CONTAINER_TIMEOUT))
        return cfg

    def _make_volume(self) -> None:
        """The volume of a container run, filled from the start snapshot (<out>/start: removed at the end)."""
        start = self.out / "start"
        start.mkdir()
        self.repo.archive(self.start, start / "tree.tar")
        (start / "exclude").write_bytes(self.repo.excludes)
        if links := self.repo.gitlinks(self.start):
            self._git_warning("nested repositories and submodules, not copied into the containers (empty directories "
                              "there): " + ", ".join(links[:20]))
        exe = self.env_cfg.get("executable") or DockerEnvironmentConfig.model_fields["executable"].default
        self.volume = Volume(exe, self.env_cfg["image"], start, self.sc.mount_options, self.abort)
        self.volume.create()

    def _release(self, aid: str) -> None:
        """A finished agent's open claims go back to the queue. A queue the agents damaged is logged (queue_error)
        and the run goes on."""
        released = []
        try:
            uids = units_sh.claims(units_sh.fold(self.queue_dir), aid)
            if len(uids) > self.sc.max_claims:   # more than the queue lets an agent hold: claims written by hand
                self._event("queue_error", aid, op="release", error=f"{len(uids)} claims, more than max_claims: "
                            f"only {self.sc.max_claims} released")
            for uid in uids[:self.sc.max_claims]:
                ok, text = units_sh.apply(self.queue_dir, "harness", "release", id=uid, why=f"{aid} finished")
                if ok:
                    released.append(uid)
                else:
                    self._event("queue_error", aid, op="release", unit=uid, error=text[:2000])
        except Exception as e:
            self._event("queue_error", aid, op="release", error=repr(e)[:2000])
        if released:
            self._event("units_released", aid, units=released)

    # --- results ---------------------------------------------------------------------------------------------

    def _collect(self) -> dict:
        result = {"task": self.task, "n_agents": self.sc.n_agents, "team": self.sc.team,
                  "workdir": str(self.workdir), "git": self.repo is not None, "cost": self.cost(),
                  "elapsed_s": round(time.time() - self.t0, 1), "submission": None,
                  "agents": {aid: {"exit_status": self.status.get(aid, "error"), "error": aid in self.raised,
                                   "cost": a.cost, "n_calls": a.n_calls, "trajectory": f"{aid}.traj.json",
                                   "compactions": sum(t.count for t in a.triggers if isinstance(t, Compaction))}
                             for aid, a in sorted(self.agents.items(), key=lambda kv: int(kv[0][1:]))}}
        if self.sc.team:
            try:
                result["queue"] = units_sh.counts(units_sh.fold(self.queue_dir))
            except Exception as e:
                result["queue"] = None
                self._event("queue_error", op="counts", error=repr(e)[:2000])
        if self.repo is not None and self.start and self._diff():
            result["submission"] = "submission.diff"
        if self.submission_error:
            result["submission_error"] = self.submission_error
        return result

    def _diff(self) -> bool:
        """The diff from the start to the tree now (of the volume, for a container run), written to submission.diff;
        False: the agents can break their checkout (a deleted .git fails git), which costs the diff only."""
        path = self.out / "submission.diff"
        try:
            if self.docker:
                diff, err = self.volume.diff(self.repo.pathspec())
                atomic_write(path, diff)
                if err.strip():   # files git could not add keep their start state
                    self._git_warning("left out of the diff: " + err.decode(errors="replace").strip()[-2000:])
                return True
            end = self.repo.snapshot(log=self._git_warning, base=self.start)
            atomic_write(path, self.repo.diff(self.start, end))
            if links := self.repo.new_gitlinks(self.start, end):
                self._git_warning("nested repositories, only their commit is in the diff (not their files): "
                                  + ", ".join(links[:20]))
            return True
        except (RuntimeError, OSError) as e:
            self.submission_error = str(e)[:2000]
            self._event("git_error", op="diff", error=str(e)[:2000])
            return False

    def _git_warning(self, text: str) -> None:
        self._event("git_warning", error=text[:2000])

    def _event(self, kind: str, aid: str | None = None, **kw) -> None:
        try:
            append_jsonl(self.events, {"ts": time.time(), "event": kind, "agent": aid, **kw})
        except OSError as e:   # a log line is never worth the results
            print(f"mini-swarm: cannot write {self.events}: {e}", file=sys.stderr)


class _OwnSession:
    """`subprocess` for mini's DockerEnvironment in a container swarm: its docker/podman clients (`run -d`, `exec`) run
    in a session of their own, as mini's local commands do, so the terminal's first Ctrl-C does not kill the commands
    in flight (the agents stop after their step); the second does (kill_children)."""

    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def run(*args, **kwargs):
        return subprocess.run(*args, start_new_session=True, **kwargs)


_OWN_SESSION = _OwnSession()


def kill_children() -> None:
    """Kill the process groups of this process's children: the local commands in flight and a container swarm's
    docker/podman clients (each runs in a session of its own, so the terminal's Ctrl-C does not reach them) when a run
    is ended at once."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1]) == os.getpid():
                os.killpg(int(proc.name), signal.SIGKILL)
        except (OSError, ValueError, IndexError):   # gone, not a group leader, not ours
            pass


def run_swarm(config: dict, output_dir: str | Path, stop_event: threading.Event | None = None,
              abort_event: threading.Event | None = None) -> dict:
    """Run the task `config` describes; returns result.json's content. `stop_event`: the agents stop before their next
    model call and the run is collected. `abort_event`: the run ends at once (Aborted; agent threads may still be in
    a model call, so exit the process after it, as the CLI does)."""
    return Run(config, output_dir, stop_event, abort_event).run()
