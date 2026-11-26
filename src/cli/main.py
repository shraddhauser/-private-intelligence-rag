"""
Interactive Rich Terminal Interface for Private Intelligence On-Device RAG.
Demonstrates dual-tier routing, live personal indexing, reversible PII masking, and latency profiling.
"""

import argparse
import logging
import platform
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.markup import escape
from rich import box

from src.ingestion.personal_data import PersonalContextLoader
from src.ingestion.vector_store import LocalHybridVectorStore
from src.backend.factory import get_backend
from src.backend.mock_backend import MockModelBackend
from src.pcc.cloud_client import get_cloud_service
from src.orchestrator.workflow import PrivateIntelligenceWorkflow


console = Console()


def render_banner():
    """Print Apple Intelligence aesthetic banner."""
    title_text = (
        "[bold cyan]PRIVATE INTELLIGENCE[/bold cyan] [bold white]On-Device RAG Engine[/bold white]\n"
        "[dim]Privacy-Preserving Personal Context • Apple MLX / Core ML Alignment • Private Cloud Compute[/dim]"
    )
    console.print(Panel(title_text, box=box.ROUNDED, expand=False, border_style="cyan"))


def display_system_info(backend):
    """Show edge hardware specs and memory status."""
    table = Table(title="Edge Hardware Profile & Execution Bounds", box=box.SIMPLE_HEAVY)
    table.add_column("Property", style="bold white")
    table.add_column("Value", style="cyan")

    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    is_mock = isinstance(backend, MockModelBackend)
    table.add_row("Platform OS", f"{platform.system()} ({platform.machine()})")
    table.add_row("Apple Silicon", "yes" if is_apple_silicon else "no")
    table.add_row(
        "Inference Engine",
        f"{backend.__class__.__name__} [bold yellow](SIMULATED: no model loaded)[/bold yellow]" if is_mock
        else backend.__class__.__name__,
    )
    table.add_row("Model", backend.model_id)
    table.add_row("Current Process RSS", f"{backend.get_memory_usage_mb():.2f} MB")
    console.print(table)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Interactive Private Intelligence RAG demo.")
    parser.add_argument(
        "--backend", choices=["mock", "llama", "mlx"], default=None,
        help="Local model backend (default: auto - MLX on Apple Silicon, llama if --model is given, else mock)",
    )
    parser.add_argument("--model", default=None, help="Path to a GGUF model file (llama backend)")
    parser.add_argument(
        "--cloud", choices=["simulated", "openai"], default=None,
        help="Tier 2 service (default: CLOUD_BACKEND env or 'simulated'). 'openai' needs CLOUD_API_KEY.",
    )
    return parser.parse_args(argv)


def run_interactive_session(backend_name=None, model_path=None, cloud_name=None):
    render_banner()

    # Step 1: Ingest Local Sandbox Data
    with console.status("[bold green]Indexing local personal sandbox (Calendar, Notes, Notifications)..."):
        loader = PersonalContextLoader()
        docs = loader.load_all()
        vector_store = LocalHybridVectorStore()
        vector_store.add_documents(docs)
        backend = get_backend(backend=backend_name, model_path=model_path)
        pcc_service = get_cloud_service(cloud_name)
        workflow = PrivateIntelligenceWorkflow(vector_store=vector_store, backend=backend, pcc_service=pcc_service)

    console.print(f"[bold green][OK][/bold green] Indexed [bold cyan]{len(docs)}[/bold cyan] personal records into local hybrid vector store.")
    if isinstance(backend, MockModelBackend):
        console.print("[bold yellow]Active backend: mock (SIMULATED - no language model loaded)[/bold yellow]\n")
    else:
        console.print(f"[bold green]Active backend: {backend.__class__.__name__} ({escape(backend.model_id)})[/bold green]\n")
    cloud_label = "simulated PCC (templated, no model)" if pcc_service.simulated else f"real API ({pcc_service.model})"
    console.print(f"[dim]Tier 2 cloud service: {escape(cloud_label)}[/dim]\n")
    display_system_info(backend)

    # Preset Sample Queries for Easy Exploration
    sample_queries = [
        "When is my follow-up appointment with Dr. Sarah Jenkins and what do I need to bring?",
        "What is the gate access code from my recent notifications?",
        "What is my WiFi password and monthly rent in my personal notes?",
        "Implement a distributed consensus algorithm in Python with quorum voting."
    ]

    console.print("\n[bold yellow]Suggested Demo Queries:[/bold yellow]")
    for i, q in enumerate(sample_queries, 1):
        tier_hint = "[dim green]\\[Tier 1: Personal][/dim green]" if i < 4 else "[dim magenta]\\[Tier 2: Cloud Fallback][/dim magenta]"
        console.print(f"  [bold cyan]{i}.[/bold cyan] {q} {tier_hint}")

    console.print("\n[dim]Type a query number (1-4), enter your own query, or type 'exit' to quit.[/dim]\n")

    while True:
        user_input = Prompt.ask("[bold white]Query[/bold white]").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            console.print("[dim cyan]Shutting down Private Intelligence sandbox. In-memory ephemeral vaults zeroed.[/dim cyan]")
            break

        # Handle numeric selection
        if user_input.isdigit() and 1 <= int(user_input) <= len(sample_queries):
            query = sample_queries[int(user_input) - 1]
            console.print(f"[dim]Running preset:[/dim] [italic]{query}[/italic]")
        else:
            query = user_input

        # Execute Orchestration State Machine
        with console.status("[bold cyan]Processing query through privacy pipeline..."):
            state = workflow.run(query)

        # Render Pipeline Results
        console.print("\n" + "=" * 70)
        
        # 1. Classification & Tier Info
        tier_style = "bold green" if state.execution_tier == 1 else "bold magenta"
        tier_badge = "TIER 1 (STRICTLY ON-DEVICE)" if state.execution_tier == 1 else "TIER 2 (CLOUD, PII SCRUBBED)"
        console.print(f"[{tier_style}][*] {tier_badge}[/{tier_style}]")
        console.print(f"[dim]Intent:[/dim] {state.classification.intent}  |  [dim]Confidence:[/dim] {state.classification.confidence * 100:.0f}%")
        console.print(f"[dim]Rationale:[/dim] {escape(state.classification.rationale)}")

        # 2. Privacy & Redaction Vault (if Tier 2)
        if state.execution_tier == 2 and state.entity_vault_manifest:
            vault_table = Table(title="Ephemeral Entity Vault (On-Device PII Tokenization)", box=box.ROUNDED)
            vault_table.add_column("Pseudonym Token Sent to Cloud", style="yellow")
            vault_table.add_column("Raw Value (Preserved On-Device Only)", style="red")
            for token, raw in state.entity_vault_manifest.items():
                vault_table.add_row(escape(token), escape(raw))
            console.print(vault_table)

        # 3. Final Safe Answer
        console.print(Panel(escape(state.final_answer), title="[bold white]Generated Response[/bold white]", border_style="green" if state.execution_tier == 1 else "magenta"))

        # 4. Latency & Hardware Metrics
        metrics = state.generation_metrics
        if metrics and metrics.simulated:
            console.print(
                f"[yellow]Simulated generator: timings are not model measurements.[/yellow] "
                f"[dim]RSS {metrics.memory_rss_mb:.1f} MB · simulated attestation "
                f"{'verified' if state.attestation_verified else 'n/a'}[/dim]"
            )
        elif metrics:
            metrics_table = Table(title="Hardware & Latency Telemetry", box=box.SIMPLE)
            metrics_table.add_column("TTFT (Time-to-First-Token)", style="cyan")
            metrics_table.add_column("Throughput", style="cyan")
            metrics_table.add_column("Total Latency", style="cyan")
            metrics_table.add_column("RAM Consumed", style="cyan")
            metrics_table.add_column("Attestation", style="green")

            local = state.execution_tier == 1
            metrics_table.add_row(
                f"{metrics.time_to_first_token_ms:.1f} ms" if local else "n/a (not streamed)",
                f"{metrics.tokens_per_second:.1f} tokens/s" if local else "n/a",
                f"{metrics.total_latency_ms:.1f} ms",
                f"{metrics.memory_rss_mb:.1f} MB",
                "simulated: verified" if state.attestation_verified else "n/a (local)"
            )
            console.print(metrics_table)

        # 5. Differential Privacy Report
        if state.differential_privacy_reports:
            last_report = state.differential_privacy_reports[-1]
            console.print(
                f"[dim]Differential Privacy (Laplace): ε spent = {last_report.epsilon_spent} | "
                f"Remaining Privacy Budget = {last_report.remaining_budget:.2f} / 10.0[/dim]\n"
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    run_interactive_session(backend_name=args.backend, model_path=args.model, cloud_name=args.cloud)
