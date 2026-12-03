#!/usr/bin/env python3

"""Run mini-swarm in your local environment: one agent (stock mini-swe-agent) or a swarm. This is the executable `swarm`.

    swarm -m openai/gpt-5 -t "Make the failing test in tests/test_io.py pass"     # one agent, as `mini -y -t`
    swarm -m openai/gpt-5 -n 3 -t "Find and fix the bugs in src/parser/"         # three agents, one checkout, a queue
    swarm -c mini.yaml -c environment.environment_class=docker -c environment.image=python:3.12 -n 2 -t "..."

The config is built as mini builds it: the -c specs (default: mini's default config, mini.yaml; giving -c replaces it,
so pass `-c mini.yaml` too), each a file or a key=value pair, merged in order over the swarm section's defaults, then
the flags on top.
"""

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.markup import escape

if "--print-config" in sys.argv:   # the YAML alone on stdout: no startup banner from mini's import
    os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

from minisweagent import global_config_dir  # noqa: E402
from minisweagent.config import builtin_config_dir, get_config_from_spec  # noqa: E402
from minisweagent.utils.serialize import UNSET, recursive_merge  # noqa: E402

DEFAULT_CONFIG_FILE = Path(os.getenv("MSWEA_MINI_CONFIG_PATH", builtin_config_dir / "mini.yaml"))   # as `mini`'s
DEFAULT_OUTPUT_DIR = global_config_dir / "swarm_runs"
SWARM_DEFAULTS = {"n_agents": 1, "queue": None, "compact_at_tokens": 0}   # the swarm section's main keys (-n, ...)
COMPACT_TOKENS = 100_000

_HELP_TEXT = """Run mini-swarm: one mini-swe-agent, or a swarm of them on one task.

[not dim]
More information about the usage: [bold green]https://awayfaring.github.io/mini-swarm/usage/[/bold green]
[/not dim]
"""

_CONFIG_SPEC_HELP_TEXT = """Path to config files, filenames, or key-value pairs.

[bold red]IMPORTANT:[/bold red] [red]If you set this option, the default config file will not be used.[/red]
So you need to explicitly set it e.g., with [bold green]-c mini.yaml <other options>[/bold green]

Multiple configs will be recursively merged.

Examples:

[bold green]-c mini.yaml -c model.model_kwargs.temperature=0.5[/bold green]

[bold green]-c mini.yaml -c swarm.compact_at_tokens=50000[/bold green]
"""

console = Console(highlight=False)
app = typer.Typer(rich_markup_mode="rich", add_completion=False)


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    model_name: str | None = typer.Option(None, "-m", "--model", help="Model to use",),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use (e.g., 'litellm' or 'minisweagent.models.litellm_model.LitellmModel')", rich_help_panel="Advanced"),
    agent_class: str | None = typer.Option(None, "--agent-class", help="Agent class to use (default: mini's DefaultAgent)", rich_help_panel="Advanced"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment class to use (e.g., 'local' or 'minisweagent.environments.local.LocalEnvironment')", rich_help_panel="Advanced"),
    task: str | None = typer.Option(None, "-t", "--task", help="Task/problem statement", show_default=False),
    yolo: bool = typer.Option(False, "-y", "--yolo", help="Run without confirmation"),
    cost_limit: float | None = typer.Option(None, "-l", "--cost-limit", help="Cost limit of the run, all agents together. Set to 0 to disable."),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help=_CONFIG_SPEC_HELP_TEXT, show_default="mini.yaml"),
    output: Path | None = typer.Option(None, "-o", "--output", help="Output directory (default: swarm_runs/<time> in mini's config dir)"),
    exit_immediately: bool = typer.Option(False, "--exit-immediately", help="Exit immediately when the agent wants to finish instead of prompting.", rich_help_panel="Advanced"),
    agents: int | None = typer.Option(None, "-n", "--agents", help="Number of agents", rich_help_panel="Swarm"),
    no_queue: bool = typer.Option(False, "--no-queue", help="No work queue for the agents", rich_help_panel="Swarm"),
    compact: bool = typer.Option(False, "--compact", help=f"Compact the context above {COMPACT_TOKENS} tokens (swarm.compact_at_tokens)", rich_help_panel="Swarm"),
    time_limit: float | None = typer.Option(None, "--time", metavar="MIN", help="Time limit of the run in minutes", rich_help_panel="Swarm"),
    scripted: Path | None = typer.Option(None, "--scripted", help="Dry run: replay bash commands from a JSON list instead of a model", rich_help_panel="Swarm"),
    print_config: bool = typer.Option(False, "--print-config", help="Print the merged config and exit", rich_help_panel="Swarm"),
) -> Any:
    # fmt: on
    configs = [{"swarm": SWARM_DEFAULTS}] + [get_config_from_spec(spec) for spec in config_spec]
    swarm: dict = {
        "n_agents": agents if agents is not None else UNSET,
        "queue": False if no_queue else UNSET,
        "compact_at_tokens": COMPACT_TOKENS if compact else UNSET,
    }
    configs.append({
        "run": {"task": task or UNSET},
        "agent": {
            "agent_class": agent_class or UNSET,
            "mode": "yolo" if yolo else UNSET,
            "confirm_exit": False if exit_immediately else UNSET,
            "cost_limit": cost_limit if cost_limit is not None else UNSET,
            "wall_time_limit_seconds": round(time_limit * 60) if time_limit is not None else UNSET,
        },
        "model": {
            "model_class": "miniswarm.scripted.ScriptedResponseModel" if scripted else (model_class or UNSET),
            "model_name": model_name or ("scripted" if scripted else UNSET),
            "replies": str(scripted.resolve()) if scripted else UNSET,
        },
        "environment": {"environment_class": environment_class or UNSET},
        "swarm": swarm,
    })
    config = recursive_merge(*configs)
    if print_config:
        print(yaml.safe_dump(config, sort_keys=False, width=120), end="")
        return config
    if not config.get("run", {}).get("task"):
        raise typer.BadParameter("give the task: -t \"<text>\" (or run.task in a config)")

    from miniswarm.team.runner import Aborted, run_swarm
    from miniswarm.team.triggers import oneline

    out = output or DEFAULT_OUTPUT_DIR / f"{time.strftime('%y%m%d-%H%M%S')}-{os.getpid()}"
    stop, abort = threading.Event(), threading.Event()
    previous = _on_ctrl_c(stop, abort)
    try:
        result = run_swarm(config, out, stop, abort)
    except Aborted:
        console.print(f"[bold yellow]ended at once: nothing collected; the trajectories so far are in '{out}'[/bold yellow]")
        sys.stdout.flush()
        os._exit(130)   # agent threads may be in a model call: no waiting
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    statuses = ", ".join(f"{k}: {v['exit_status']}" for k, v in result["agents"].items())
    console.print(f"Agents: {statuses}; cost ${result['cost']:.4f}")
    if result.get("submission"):
        console.print(f"Final diff in [bold green]'{Path(out) / result['submission']}'[/bold green]")
    elif result.get("submission_error"):
        console.print(f"[bold yellow]no final diff: {escape(oneline(result['submission_error'], 2000))}[/bold yellow]")
    console.print(f"Saved the run to [bold green]'{out}'[/bold green]")
    if all(a["error"] for a in result["agents"].values()):
        raise typer.Exit(1)   # every agent ended on an exception, which mini's run re-raises
    return result


def _on_ctrl_c(stop: threading.Event, abort: threading.Event) -> dict:
    """First Ctrl-C (SIGINT, SIGTERM): the agents stop after their current step and the run is collected. The second
    ends the run at once. Returns the previous handlers."""
    def on_signal(signum, frame):
        (abort if stop.is_set() else stop).set()
        console.print("[bold yellow]" + ("ending at once" if abort.is_set() else "stopping after the current steps; "
                                         "Ctrl-C again to end at once") + "[/bold yellow]")

    if threading.current_thread() is not threading.main_thread():
        return {}
    return {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM)
            if signal.getsignal(sig) is not signal.SIG_IGN}   # e.g. `nohup ... &`: stays ignored


if __name__ == "__main__":
    app()
