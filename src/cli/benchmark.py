"""
Pipeline smoke benchmark.

Runs the full pipeline on a few queries and reports:
  1. Generation latency (only when a real model backend is loaded)
  2. Process RSS memory
  3. PII redaction on a few sample sentences (computed, not asserted)
  4. Reversible restoration

With the mock backend (no model weights) it prints a SIMULATED banner and does
not report TTFT/throughput. For real latency numbers use
``scripts/benchmark_real.py``; for the leakage metric use
``scripts/leakage_eval.py``.
"""

import os

import psutil
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from src.backend.factory import get_backend
from src.ingestion.personal_data import PersonalContextLoader
from src.ingestion.vector_store import LocalHybridVectorStore
from src.orchestrator.workflow import PrivateIntelligenceWorkflow
from src.pcc.server import SimulatedPCCService
from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber

console = Console()

SIMULATED_BANNER = "SIMULATED BACKEND — latency numbers are not measurements"

# (sentence, raw PII substrings that must not survive scrubbing)
PII_SAMPLES = [
    (
        "Reach out to Dr. Sarah Jenkins at sarah.jenkins@example.com or call +1-415-555-0192.",
        ["Sarah Jenkins", "sarah.jenkins@example.com", "+1-415-555-0192"],
    ),
    (
        "Monthly rent of $3,800 is sent to David Miller at 742 Evergreen Terrace.",
        ["$3,800", "David Miller", "742 Evergreen Terrace"],
    ),
    ("SSN last 4: 9812 with gate code #4092.", ["9812", "#4092"]),
]


def benchmark_suite(backend_name=None, model_path=None):
    console.print(Panel(
        "[bold cyan]PRIVATE INTELLIGENCE PIPELINE BENCHMARK[/bold cyan]\n"
        "[dim]Latency (real backends only), memory, PII redaction, restoration[/dim]",
        box=box.ROUNDED,
    ))

    loader = PersonalContextLoader()
    docs = loader.load_all()
    vector_store = LocalHybridVectorStore()
    vector_store.add_documents(docs)
    backend = get_backend(backend=backend_name, model_path=model_path)
    workflow = PrivateIntelligenceWorkflow(
        vector_store=vector_store, backend=backend, pcc_service=SimulatedPCCService()
    )
    console.print(f"[bold]Backend:[/bold] {backend.__class__.__name__} ({backend.model_id})")

    # 1. Latency
    test_queries = [
        "When is my appointment with Dr. Sarah Jenkins?",
        "What is the WiFi password in my notes?",
        "Explain distributed consensus quorum algorithms.",
    ]
    states = [workflow.run(q) for q in test_queries]
    any_simulated = any(s.generation_metrics and s.generation_metrics.simulated for s in states)

    if any_simulated:
        console.print(Panel(f"[bold yellow]{SIMULATED_BANNER}[/bold yellow]", border_style="yellow"))

    latency_table = Table(title="1. Pipeline Runs", box=box.ROUNDED)
    latency_table.add_column("Query", style="white")
    latency_table.add_column("Tier", style="yellow")
    latency_table.add_column("Generator", style="magenta")
    latency_table.add_column("TTFT (ms)", style="cyan")
    latency_table.add_column("Decode (tok/s)", style="cyan")

    for q, state in zip(test_queries, states):
        m = state.generation_metrics
        generator = "simulated" if m.simulated else backend.__class__.__name__
        ttft = "n/a (simulated)" if m.simulated else f"{m.time_to_first_token_ms:.1f}"
        tps = "n/a (simulated)" if m.simulated else f"{m.tokens_per_second:.1f}"
        latency_table.add_row(q[:38] + "...", f"Tier {state.execution_tier}", generator, ttft, tps)
    console.print(latency_table)

    # 2. Memory
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    mem_table = Table(title="2. Process Memory", box=box.ROUNDED)
    mem_table.add_column("Metric", style="white")
    mem_table.add_column("Measured Value", style="cyan")
    mem_table.add_column("Note", style="dim")
    note = "no model weights loaded" if any_simulated else "includes loaded model"
    mem_table.add_row("Resident Set Size (RSS)", f"{rss_mb:.2f} MB", note)
    console.print(mem_table)

    # 3. PII redaction (computed per sample)
    vault = EphemeralEntityVault()
    scrubber = PIIScrubber(vault)
    pii_table = Table(title="3. PII Redaction on Sample Sentences", box=box.ROUNDED)
    pii_table.add_column("Original Text", style="white")
    pii_table.add_column("Sanitized Payload", style="cyan")
    pii_table.add_column("Raw PII left", style="bold")

    total_leaks = 0
    for raw, expected in PII_SAMPLES:
        res = scrubber.scrub(raw)
        leaked = [e for e in expected if e in res.sanitized_text]
        total_leaks += len(leaked)
        status = "[green]none[/green]" if not leaked else f"[red]{escape(', '.join(leaked))}[/red]"
        pii_table.add_row(escape(raw[:36] + "..."), escape(res.sanitized_text[:40] + "..."), status)
    console.print(pii_table)
    console.print(
        f"[dim]{len(PII_SAMPLES)} sample sentences only; see scripts/leakage_eval.py for the full test set.[/dim]"
    )

    # 4. Restoration
    test_cloud_response = "Confirmed that <PERSON_1> was notified at <EMAIL_1>."
    restored = vault.restore_entities(test_cloud_response)
    ok = "<PERSON_1>" not in restored and "<EMAIL_1>" not in restored
    label = "[bold green][PASS][/bold green]" if ok else "[bold red][FAIL][/bold red]"
    console.print(f"{label} Reversible restoration of tokens inside the local process.")
    console.print(f"[dim]Sanitized cloud output:[/dim] {escape(test_cloud_response)}")
    console.print(f"[bold cyan]Restored locally:[/bold cyan] {escape(restored)}\n")

    return {"simulated": any_simulated, "raw_pii_left": total_leaks, "restoration_ok": ok}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--backend", choices=["mock", "llama", "mlx"], default=None)
    parser.add_argument("--model", default=None, help="Path to a GGUF file (llama backend)")
    args = parser.parse_args()
    benchmark_suite(backend_name=args.backend, model_path=args.model)
