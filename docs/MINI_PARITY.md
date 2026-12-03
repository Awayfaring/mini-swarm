# mini-swarm and mini-swe-agent

mini-swarm depends on mini-swe-agent (`>=2.4.6,<2.5`) and runs its classes: the agent class your config names
(`agent.agent_class`, default mini's `DefaultAgent`), mini's model classes (default: mini's default, `LitellmModel`)
and environment classes, mini's config loading and builtin configs (`mini.yaml`, ...), its global config
(`~/.config/mini-swe-agent/.env`) and its `MSWEA_*` variables, including the global cost and call limits. With one
agent and no swarm options the trajectory is the one stock mini writes for the same config
(`tests/agents/test_dropin.py` checks it).

What differs for you:

- **The command**: `swarm -t TASK`, not interactive. The default agent is mini's `DefaultAgent` (mini's batch agent;
  `mini` itself defaults to `InteractiveAgent`); `-y` and `--exit-immediately` set mini's keys for a config that
  names `interactive`, which works with one agent only. No first-time setup prompt: put keys in the environment or
  use `mini-extra config set`. The agents run in worker threads, even a single one, so agent code cannot call
  `signal.signal()`.
- **A run directory** (`-o`) instead of one trajectory file, and step lines on stdout; `agent.output_path` is not
  used ([Output](usage.md#output-o-dir)).
- **The agent class** gets a mixin that runs the triggers before each model call; it keeps the configured class's
  name, so the trajectory's `agent_type` is that class.
- **Limits and signals**: `-l` and `--time` cover the whole run, all agents together; the first Ctrl-C (or SIGTERM)
  stops the agents before their next model call (`Stopped`), the second exits at once ([Limits](usage.md#limits)).
- **Exit code**: 1 when every agent ended on an exception, else 0 ([Output](usage.md#output-o-dir)).
- **A swarm** (`-n` > 1, or the queue) takes a `local` or `docker` environment (any image and CLI: docker, podman),
  one per agent; in docker each agent's container mounts a volume with a copy of your checkout and gets `--init`
  ([In a container](usage.md#in-a-container)). Other environment classes work with one agent only.
- **With `--compact`** the trajectory also has `info.miniswarm` and `compaction_calls`.
