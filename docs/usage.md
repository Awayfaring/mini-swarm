# Using swarm

`swarm` runs one task (`-t`) in the current directory (or `swarm.workdir`) with mini-swe-agent's own classes. With one
agent and no swarm options it is mini (any agent, model and environment class your config names); as with `mini`, a
local agent edits the directory in place. A swarm (more than one agent, or the queue) runs locally or in containers
(on a copy of the checkout: see below).

```bash
swarm -m openai/gpt-5 -n 3 --time 60 -l 10 -t "..."      # 3 agents, 1 h and $10 for the whole run
```

## Teams
With `-n N` (N > 1) the agents work at the same time in the same checkout and share a work queue
([QUEUE.md](QUEUE.md)); each agent's first message names the queue command. `--no-queue` turns the queue off.

## Limits
- `agent.step_limit`: model calls per agent.
- `-l` (`agent.cost_limit`, default $3) and `--time MIN` (`agent.wall_time_limit_seconds`) cover the whole run, all
  agents together (for one agent they are mini's own), checked before every model call. A model call is not cut short:
  with mini's API retries (10 tries, `MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT`) a run can pass its time limit, or a first
  Ctrl-C, by their waits (about 4 min in all) plus the requests. mini's `MSWEA_GLOBAL_COST_LIMIT` and
  `MSWEA_GLOBAL_CALL_LIMIT` apply too.
- First Ctrl-C (or SIGTERM): the commands running finish, the rest of a reply's commands are skipped, the agents stop
  before their next model call (exit status `Stopped`) and the run is collected. A second one kills everything and exits
  without `result.json` or `submission.diff`. A local command that leaves a background process holding its output open
  (`cmd &` without redirecting it) blocks its agent until that process ends, past the time limit and the first Ctrl-C,
  as in mini.

## Context
- `--compact` sets `swarm.compact_at_tokens` to 100000 (another threshold: `-c mini.yaml -c
  swarm.compact_at_tokens=N`). Before a request larger than that, the agent is asked for notes (one billed call with
  tool calls forbidden, not a step). Its messages are then replaced by the system message, the task and the notes.
  Nothing is lost: the trajectory's `compaction_calls` keeps each notes call and the messages it dropped. A failed
  or cut-off reply changes nothing; the next try waits for 20000 more tokens.
- `swarm.context_limit`: an agent whose next request would pass `context_limit - reserve_tokens` ends with
  `ContextLimit`, and a fresh agent takes its slot (up to `swarm.max_spawns` agents).

## Output (`-o DIR`)
Default `~/.config/mini-swe-agent/swarm_runs/<time>-<pid>/`. A directory that already holds a run is refused.
`agent.output_path` is not used. `swarm` exits with 1 when every agent ended on an exception, as `mini` does, else
with 0 (also for an exit status of your own agent class).

| file | content |
|---|---|
| `<agent>.traj.json` | each agent's trajectory, in mini's format |
| `submission.diff` | the run's diff (local or container swarm, in a git repository; untracked files included, ignored ones not) |
| `result.json` | exit statuses (and `error`: the agent ended on an exception), costs, elapsed time, the queue's counts, `submission_error`; no grading |
| `events.jsonl` | refills, compactions, errors; `git_warning` for files the diff left out (unreadable, nested repositories) |
| `config.yaml` | the merged config |
| `queue/` | the team's queue |

## In a container
With one agent and no queue, `environment_class: docker` (or any other mini environment) runs exactly as in mini: a
container of the image, nothing of yours mounted, no diff. A swarm in containers:
```bash
swarm -m openai/gpt-5 -n 3 -t "..." -c mini.yaml -c environment.environment_class=docker \
      -c environment.image=python:3.12 -c environment.executable=podman
```
Your checkout is not mounted. The run copies it into a new volume as git sees it (the task directory with its
uncommitted and untracked files, and every other committed file of the repository; ignored files such as `.env`,
credentials or virtualenvs are not copied), and every agent gets a container of its own (mini's `DockerEnvironment`)
that mounts the volume at the checkout's path, or at `environment.cwd`; a team's queue is mounted too. At the end a
short-lived container of the same image (no network) diffs the volume against the copied files into
`submission.diff`, and the volume is removed. Your checkout is never changed: apply the diff yourself with
`git apply <run>/submission.diff`.

- The task directory must be in a git repository. The image needs `sh`, `tar`, `git`, `flock` and `awk` (and `bash`,
  mini's default interpreter).
- The copy has no `.git` (the agents can `git init` one), and nested repositories and submodules are empty
  directories in it (logged as a `git_warning`). The agents' `.git` directories, FIFOs and devices are not in the
  diff, nor are files your ignore rules cover.
- The volume hides what the image has at the mount path: point `environment.cwd` at a path the image does not need.
- When no diff could be taken (a diff over 1 GiB, a time-out, ...), the volume is kept and
  `submission_error` names it.
- The queue is a read-write bind mount of `<out>/queue`. With rootful docker the agents are root there and can leave
  root-owned, setuid or device files: add `--user` with your uid:gid to `run_args`, or use rootless podman (or
  `-c swarm.mount_options=:nosuid,nodev`).
- A command that runs out of `environment.timeout` keeps running in its container (as in mini: only the
  docker/podman client is killed) until the container is removed at the end.
- No resource limits by default: add e.g. `--pids-limit 512 --memory 8g --cpus 4` to `run_args`. A container lives
  until the time limit + 1 h, or 24 h without one (`environment.container_timeout`). For SELinux add
  `-c swarm.mount_options=:z`.

In local mode the agents run on your machine and edit your checkout, as mini's do; background processes they start
outlive the run.

## Models
Any mini model class (`model.model_class`; default mini's `LitellmModel`, chat completions through litellm) with its
own keys: `-m` takes a litellm model name, prices, `litellm_model_registry` and `cost_tracking` are mini's. API keys
come from the environment or mini's `~/.config/mini-swe-agent/.env` (`mini-extra config set KEY VALUE`).

## Dry runs
`--scripted FILE` replays a JSON list of bash commands instead of calling a model:
```bash
echo '["echo 42 > answer.txt", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]' > /tmp/replies.json
swarm -t "Make answer.txt say 42" --scripted /tmp/replies.json
```

## From python
`miniswarm.team.runner.run_swarm(config, output_dir)` runs a merged config the way `swarm` does;
`miniswarm.agents.swarm.swarm_agent_class(name)` is a mini agent class with the triggers.

## Development
```bash
pip install -e '.[dev]' && python -m pytest -q      # about 2 minutes
```
The agent (`agents/swarm.py`) is the config's mini agent class plus `triggers`, callables run before each model call:
compaction (`agents/compaction.py`) and the run's stop, context limit and step lines (`team/triggers.py`), which
`team/runner.py` gives every agent. `tests/agents/test_dropin.py` checks the drop-in promise against stock mini.
