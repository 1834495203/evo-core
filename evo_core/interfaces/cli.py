"""Strongly-typed CLI entrypoint for EvoCore (`probe`, `run`, `status`, `ask`, `steer`, `mcp`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rich.console import Console

from ..bootstrap import KernelBuilder
from ..config import ConfigOverrides, load_config
from ..core.llm import ChatClient
from ..domain.events import (
    ContextCompactedEvent,
    KernelEvent,
    ModelTurnCompletedEvent,
    RunFinishedEvent,
    RunStartedEvent,
)
from ..domain.models import (
    CompletionRequest,
    MessageRole,
    SerializedMessage,
    SteerKind,
    StudyStatus,
    ToolDeclaration,
    ToolParameterProperty,
)
from .mcp_server import EvoCoreOperator, serve

console = Console()


class RichConsoleEventListener:
    """Typed KernelEventListener rendering progress events to the terminal."""

    def __init__(self, rich_console: Console) -> None:
        self._console = rich_console

    def on_event(self, event: KernelEvent) -> None:
        if isinstance(event, RunStartedEvent):
            self._console.print(
                f"[cyan]Run {event.run_id}[/cyan] model={event.model} backend={event.backend}"
            )
        elif isinstance(event, ModelTurnCompletedEvent):
            self._console.print(
                f"  [dim]call {event.call_index}[/dim] tools={list(event.tool_names)} "
                f"in={event.usage.input_tokens} (cached={event.usage.cached_input_tokens}) "
                f"out={event.usage.output_tokens}"
            )
        elif isinstance(event, ContextCompactedEvent):
            self._console.print(f"  [magenta]compacted[/magenta] at call {event.call_index}")
        elif isinstance(event, RunFinishedEvent):
            r = event.result
            self._console.print(
                f"[bold green]Finished[/bold green] status={r.status.value} "
                f"calls={r.model_calls} elapsed={r.elapsed_seconds}s"
            )


def _cmd_probe(args: argparse.Namespace) -> int:
    overrides = ConfigOverrides(model=args.model) if args.model else None
    cfg = load_config(args.config, overrides=overrides)
    creds = cfg.resolved_api_credentials()
    client = ChatClient(
        api_key=creds.api_key,
        base_url=creds.base_url,
        default_model=cfg.model,
        thinking=cfg.thinking,
        reasoning_effort=cfg.reasoning_effort,
        timeout=cfg.operator_policy.probe_timeout_seconds,
        max_retries=cfg.max_retries,
        retry_policy=cfg.retry_policy,
    )
    ping_tool = ToolDeclaration(
        name="ping",
        description="Connectivity verification tool.",
        properties=(ToolParameterProperty(name="status", json_type="string"),),
        required=("status",),
    )
    req = CompletionRequest(
        messages=(SerializedMessage(role=MessageRole.USER, content="Call ping with status='READY'."),),
        tools=(ping_tool,),
        max_tokens=cfg.operator_policy.probe_max_output_tokens,
    )
    resp = client.complete(req)
    ok = any(tc.name == "ping" for tc in resp.tool_calls)
    console.print(
        f"[bold]Probe[/bold] model={cfg.model} tool_ok={ok} "
        f"in={resp.usage.input_tokens} out={resp.usage.output_tokens}"
    )
    return 0 if ok else 1


def _cmd_run(args: argparse.Namespace) -> int:
    clear_calls = args.max_calls is not None and args.max_calls <= 0
    max_calls_val = args.max_calls if (args.max_calls is not None and args.max_calls > 0) else None
    overrides = ConfigOverrides(
        workspace=args.workspace,
        run_dir=args.run_dir,
        model=args.model,
        max_calls=max_calls_val,
        clear_max_calls=clear_calls,
    )
    cfg = load_config(args.config, overrides=overrides)

    prompt = args.prompt
    if not prompt and args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt:
        console.print("[red]Error: provide --prompt or --prompt-file[/red]")
        return 2

    kernel = (
        KernelBuilder(cfg)
        .with_event_listener(RichConsoleEventListener(console))
        .build()
    )
    result = kernel.run(prompt, rubric=args.rubric, resume=args.resume)
    console.print(result.model_dump_json(indent=2))
    return 0 if result.status in {StudyStatus.COMPLETED, StudyStatus.PAUSED} else 1


def _cmd_status(args: argparse.Namespace) -> int:
    op = EvoCoreOperator(default_config=args.config)
    try:
        rep = op.status(args.run_dir, include_tails=not args.no_tails)
        console.print(rep.model_dump_json(indent=2))
        return 0
    finally:
        op.close()


def _cmd_ask(args: argparse.Namespace) -> int:
    op = EvoCoreOperator(default_config=args.config)
    try:
        ans = op.ask(args.run_dir, args.question, no_llm=args.no_llm)
        console.print(ans.model_dump_json(indent=2))
        return 0
    finally:
        op.close()


def _cmd_steer(args: argparse.Namespace) -> int:
    op = EvoCoreOperator()
    try:
        rec = op.steer(args.run_dir, SteerKind(args.kind), args.text or "")
        console.print(rec.model_dump_json(indent=2))
        return 0
    finally:
        op.close()


def _cmd_mcp(args: argparse.Namespace) -> int:
    serve(default_config=args.config, transport=args.transport, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evocore", description="EvoCore Autonomous Research Kernel")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Test LLM API connectivity and tool calling")
    p_probe.add_argument("--config")
    p_probe.add_argument("--model")
    p_probe.set_defaults(func=_cmd_probe)

    p_run = sub.add_parser("run", help="Run an autonomous research task")
    p_run.add_argument("--config")
    p_run.add_argument("--prompt")
    p_run.add_argument("--prompt-file")
    p_run.add_argument("--workspace")
    p_run.add_argument("--run-dir")
    p_run.add_argument("--model")
    p_run.add_argument("--max-calls", type=int)
    p_run.add_argument("--rubric")
    p_run.add_argument("--resume", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_stat = sub.add_parser("status", help="Inspect live study status, experiments, and tails")
    p_stat.add_argument("run_dir")
    p_stat.add_argument("--config")
    p_stat.add_argument("--no-tails", action="store_true")
    p_stat.set_defaults(func=_cmd_status)

    p_ask = sub.add_parser("ask", help="Ask the read-only Companion Q&A Agent")
    p_ask.add_argument("run_dir")
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--no-llm", action="store_true")
    p_ask.add_argument("--config")
    p_ask.set_defaults(func=_cmd_ask)

    p_steer = sub.add_parser("steer", help="Send a steering command to a running study")
    p_steer.add_argument("run_dir")
    p_steer.add_argument("--kind", required=True, choices=[k.value for k in SteerKind])
    p_steer.add_argument("--text", default="")
    p_steer.set_defaults(func=_cmd_steer)

    p_mcp = sub.add_parser("mcp", help="Run the EvoCore Operator MCP Server (stdio or streamable-http)")
    p_mcp.add_argument("--config")
    p_mcp.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8770)
    p_mcp.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
