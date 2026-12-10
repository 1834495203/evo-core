"""Clean CLI entrypoint for EvoCore (`probe`, `run`, `status`, `ask`, `steer`, `mcp`)."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

from rich.console import Console

from ..config import load_config
from ..core.kernel import ResearchKernel
from ..core.llm import ChatClient
from .mcp_server import EvoCoreOperator, serve

console = Console()


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.model:
        cfg.model = args.model
    api_key, base_url = cfg.resolved_api_credentials()
    client = ChatClient(
        api_key=api_key,
        base_url=base_url,
        default_model=cfg.model,
        thinking=cfg.thinking,
        reasoning_effort=cfg.reasoning_effort,
        timeout=30.0,
    )
    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Connectivity verification tool.",
                "parameters": {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
            },
        }
    ]
    resp = client.complete([{"role": "user", "content": "Call ping with status='READY'."}], tools=tool_schema, max_tokens=256)
    ok = any(tc.name == "ping" for tc in resp.tool_calls)
    console.print(f"[bold]Probe[/bold] model={cfg.model} tool_ok={ok} in={resp.input_tokens} out={resp.output_tokens}")
    return 0 if ok else 1


def _cmd_run(args: argparse.Namespace) -> int:
    overrides: dict = {}
    if args.workspace:
        overrides["workspace"] = args.workspace
    if args.run_dir:
        overrides["run_dir"] = args.run_dir
    if args.model:
        overrides["model"] = args.model
    cfg = load_config(args.config, overrides=overrides)
    if args.max_calls is not None:
        cfg.budget.max_calls = args.max_calls if args.max_calls > 0 else None

    prompt = args.prompt
    if not prompt and args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt:
        console.print("[red]Error: provide --prompt or --prompt-file[/red]")
        return 2

    def on_event(evt: dict) -> None:
        kind = evt.get("event")
        if kind == "run_start":
            console.print(f"[cyan]Run {evt['run_id']}[/cyan] model={evt['model']} backend={evt['backend']}")
        elif kind == "model_end":
            console.print(
                f"  [dim]call {evt['call']}[/dim] tools={evt['tools']} "
                f"in={evt['input_tokens']} (cached={evt['cached_tokens']}) out={evt['output_tokens']}"
            )
        elif kind == "context_compacted":
            console.print(f"  [magenta]compacted[/magenta] at call {evt['call']}")
        elif kind == "run_end":
            console.print(f"[bold green]Finished[/bold green] status={evt['status']} calls={evt['model_calls']} elapsed={evt['elapsed_seconds']}s")

    result = ResearchKernel(cfg, on_event=on_event).run(prompt, rubric=args.rubric, resume=args.resume)
    console.print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0 if result.status in {"completed", "paused"} else 1


def _cmd_status(args: argparse.Namespace) -> int:
    op = EvoCoreOperator(default_config=args.config)
    try:
        rep = op.status(args.run_dir, include_tails=not args.no_tails)
        console.print(json.dumps(asdict(rep), ensure_ascii=False, indent=2))
        return 0
    finally:
        op.close()


def _cmd_ask(args: argparse.Namespace) -> int:
    op = EvoCoreOperator(default_config=args.config)
    try:
        ans = op.ask(args.run_dir, args.question, no_llm=args.no_llm)
        console.print(json.dumps(asdict(ans), ensure_ascii=False, indent=2))
        return 0
    finally:
        op.close()


def _cmd_steer(args: argparse.Namespace) -> int:
    op = EvoCoreOperator()
    try:
        rec = op.steer(args.run_dir, args.kind, args.text or "")
        console.print(json.dumps(asdict(rec), ensure_ascii=False, indent=2))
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
    p_steer.add_argument("--kind", required=True, choices=["suggestion", "change_direction", "pause", "resume"])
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
