# Configuration

The config is mini-swe-agent's, read by mini's own code: `agent:`, `environment:` and `model:` take mini's keys and
classes ([mini's docs](https://mini-swe-agent.com/latest/usage/mini/)), and any mini config file
works. mini-swarm adds a `swarm:` section, which mini ignores. Each `-c` adds a file or a `key=value` pair, merged in
order over the swarm section's defaults; the default is mini's default config (`mini.yaml`, or
`$MSWEA_MINI_CONFIG_PATH`), and **passing `-c` replaces it, so start with `-c mini.yaml`**, as with `mini`:

```bash
swarm -c mini.yaml -c ~/my_mini_config.yaml -c swarm.max_claims=3 --print-config
```

Names are looked up as mini looks them up (as given, in `$MSWEA_CONFIG_DIR`, then mini's builtin configs).

## What the swarm reads from mini's sections
| key | meaning in a swarm run |
|---|---|
| `agent.agent_class` | mini's agent class names or an import path (your own `DefaultAgent` subclass); default mini's `DefaultAgent` |
| `agent.cost_limit` | USD for the whole run, all agents together (0 = none); `-l` |
| `agent.wall_time_limit_seconds` | wall-clock limit of the whole run; `--time MIN` |
| `agent.step_limit` | model calls per agent |
| `agent.instance_template` | a team's first message also has `units`, `n_agents`, `agent_id` |
| `environment.environment_class` | any mini class for one agent; `local` or `docker` for a swarm |
| `environment.cwd` | local: the task directory; docker swarm: where the copy of the checkout is mounted |
| `environment.container_timeout` | docker swarm: default the time limit + 1 h, else 24 h |
| `model.model_class`, `model.model_name` | mini's (default `LitellmModel`; `-m`, `--model-class`, `$MSWEA_MODEL_NAME`) |

## swarm
| key | default | flag | meaning |
|---|---|---|---|
| `n_agents` | 1 | `-n` | agents at once, in one checkout |
| `queue` | null | `--no-queue` | the work queue; null = on for more than one agent |
| `workdir` | "" | | the task directory ("" = `environment.cwd` for a local run, else the current directory) |
| `compact_at_tokens` | 0 | `--compact` (100000) | compaction above this request size |
| `context_limit`, `reserve_tokens` | 0, 2048 | | end and replace an agent before a request over `context_limit - reserve_tokens` |
| `max_spawns` | 10 x n_agents | | refills stop once this many agents have started |
| `refill_min_seconds` | 0 | | no refill with less time than this left |
| `max_claims` | 2 | | open queue claims per agent |
| `team_template` | runner.py's | | appended to each team agent's first message (jinja: `units`, `n_agents`, `agent_id`) |
| `mount_options` | "" | | appended to the container mounts, e.g. `:z` |
| `print_steps`, `color` | true, true | | step lines on stdout; colors |

Unknown `swarm:` keys are an error.
