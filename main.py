#!/usr/bin/env python3
"""
GraphRAG Multi-Agent Demo - CLI Entry Point.

Usage:
    python main.py --help
    python main.py validate          # Run setup validation
    python main.py chat              # Start interactive chat
    python main.py mcp-server        # Start MCP server
"""

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()  # Load .env before anything else

app = typer.Typer(
    name="graphrag-demo",
    help="GraphRAG Multi-Agent Demo with Cosmos DB",
    add_completion=False,
)
console = Console()


@app.command()
def chat(
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Enable verbose output",
    ),
    no_mcp: bool = typer.Option(
        False, "--no-mcp",
        help="Skip auto-starting MCP server",
    ),
):
    """Start interactive chat with the agent system."""
    import asyncio
    import os
    import subprocess
    import sys
    import time
    import uuid
    from rich.prompt import Prompt
    from rich.status import Status

    from src.graph.builder import build_graph
    from src.models.state import create_initial_state

    # Auto-start MCP server as a subprocess
    mcp_process = None
    mcp_log = None
    if not no_mcp:
        # Kill any existing process on port 9100
        try:
            import signal
            existing = subprocess.run(
                ["lsof", "-i", ":9100", "-t"],
                capture_output=True, text=True, check=False,
            )
            for pid_str in existing.stdout.strip().split():
                os.kill(int(pid_str), signal.SIGKILL)
            if existing.stdout.strip():
                time.sleep(1)
        except Exception:
            pass

        console.print("[dim]Starting MCP server...[/dim]")
        mcp_log = open("/tmp/mcp_server.log", "w")
        mcp_process = subprocess.Popen(
            [sys.executable, "-m", "cosmos_mcp_server"],
            stdout=mcp_log,
            stderr=mcp_log,
        )
        time.sleep(3)

        if mcp_process.poll() is not None:
            console.print(
                "[red]MCP server failed to start. "
                "Check /tmp/mcp_server.log[/red]"
            )
            raise SystemExit(1)
        pid = mcp_process.pid
        console.print(
            f"[dim]MCP server running (pid {pid}).[/dim]"
        )

    try:
        # Langfuse setup
        lf_host = os.getenv(
            "LANGFUSE_HOST",
            "https://cloud.langfuse.com",
        )
        lf_pk = os.getenv("LANGFUSE_PUBLIC_KEY")
        lf_sk = os.getenv("LANGFUSE_SECRET_KEY")
        lf_enabled = bool(lf_pk and lf_sk)
        if lf_enabled:
            lf_status = f"[green]on[/green] → {lf_host}"
        else:
            lf_status = "[red]off[/red]"

        langfuse_handler = None
        session_id = f"chat_{uuid.uuid4().hex[:8]}"
        if lf_enabled:
            try:
                from langfuse.langchain import CallbackHandler
                langfuse_handler = CallbackHandler()
            except Exception:  # pylint: disable=broad-except
                langfuse_handler = None

        model = os.getenv(
            "AZURE_OPENAI_CHAT_DEPLOYMENT", "unknown",
        )
        console.print(Panel.fit(
            "[bold blue]GraphRAG Multi-Agent Chat"
            "[/bold blue]\n"
            "Type your questions to interact "
            "with the agent system.\n"
            "Type 'quit' or 'exit' to stop.\n\n"
            f"[dim]Model: {model} | "
            f"Langfuse: {lf_status} | "
            f"Session: {session_id}[/dim]",
            title="🤖 Agent Chat",
        ))

        try:
            graph = build_graph().compile()
        except Exception as exc:
            console.print(
                f"[red]Failed to build graph: {exc}[/red]"
            )
            raise SystemExit(1) from exc

        session_state: dict | None = None
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            while True:
                try:
                    user_input = Prompt.ask(
                        "\n[bold green]You[/bold green]"
                    )
                    stripped = user_input.strip()

                    if stripped.lower() in ("quit", "exit", "q"):
                        console.print("[dim]Goodbye![/dim]")
                        break

                    if not stripped:
                        continue

                    state = create_initial_state(user_input)
                    summary = (
                        session_state.get("conversation_summary")
                        if session_state else None
                    )
                    if summary:
                        state["conversation_summary"] = summary

                    with Status(
                        "[bold yellow]Thinking...",
                        console=console,
                    ):
                        cfg: dict = {}
                        if langfuse_handler:
                            cfg["callbacks"] = [langfuse_handler]
                            cfg["metadata"] = {
                                "session_id": session_id,
                                "user_query": stripped[:100],
                            }
                            cfg["run_name"] = (
                                f"query: {stripped[:50]}"
                            )
                        result = loop.run_until_complete(
                            graph.ainvoke(
                                state,  # type: ignore[arg-type]
                                config=cfg,  # type: ignore[arg-type]
                            )
                        )
                        session_state = result

                    answer = result.get(
                        "consolidated_answer",
                        "No answer generated.",
                    )
                    conf = result.get("overall_confidence", 0)
                    if conf >= 0.8:
                        cc = "green"
                    elif conf >= 0.5:
                        cc = "yellow"
                    else:
                        cc = "red"

                    console.print(Panel(
                        f"{answer}\n\n"
                        f"[{cc}]Confidence: {conf:.0%}[/]",
                        title="💡 Answer",
                        border_style="cyan",
                    ))

                    if verbose:
                        n = len(result.get("smart_actions", []))
                        res = result.get("needs_research", False)
                        itr = result.get("iteration_count", 0)
                        console.print(
                            f"[dim]SMART actions: {n} | "
                            f"Research: {res} | "
                            f"Iterations: {itr}[/dim]"
                        )
                        if lf_enabled:
                            console.print(
                                f"[dim]Langfuse: "
                                f"{lf_host}/traces[/dim]"
                            )

                except KeyboardInterrupt:
                    console.print(
                        "\n[dim]Interrupted. Goodbye![/dim]"
                    )
                    break
        finally:
            loop.run_until_complete(
                loop.shutdown_asyncgens()
            )
            loop.close()

    finally:
        # Clean up MCP server subprocess
        if mcp_process and mcp_process.poll() is None:
            console.print("[dim]Stopping MCP server...[/dim]")
            mcp_process.terminate()
            mcp_process.wait(timeout=5)


@app.command(name="mcp-server")
def mcp_server(
    host: str = typer.Option(
        "localhost", "--host", "-h",
        help="Host to bind to",
    ),
    port: int = typer.Option(
        8080, "--port", "-p",
        help="Port to bind to",
    ),
):
    """Start the Cosmos DB MCP server."""
    console.print(Panel.fit(
        f"[bold blue]Starting MCP Server[/bold blue]\n"
        f"Host: {host}\n"
        f"Port: {port}",
        title="🔌 MCP Server",
    ))

    from cosmos_mcp_server.server import mcp
    mcp.run(
        transport="streamable-http",
        host=host,
        port=port,
    )


@app.command(name="setup-cosmos")
def setup_cosmos():
    """Create Cosmos DB database and containers."""
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "scripts/setup_cosmos.py"],
        check=True,
    )


@app.command()
def version():
    """Show version information."""
    console.print(Panel.fit(
        "[bold]GraphRAG Multi-Agent Demo[/bold]\n"
        "Version: 0.1.0\n"
        "Python: 3.11+\n"
        "Framework: LangGraph + FastMCP",
        title="ℹ️ Version Info",
    ))


@app.callback()
def main_callback():
    """GraphRAG Multi-Agent Demo with Cosmos DB."""


if __name__ == "__main__":
    app()
