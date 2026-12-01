"""
Render terminal captures of real CLI output to docs/images/screenshot-*.svg.

Usage:
    python -m scripts.render_cli_screens [--backend mock|llama|mlx] [--model PATH]

Runs the actual workflow and the CLI's own render_result(), recording what
Rich prints. With the default mock backend the captures show the [SIMULATED]
labels, exactly as a user would see them.
"""

import argparse
import io
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console  # noqa: E402

from scripts._common import REPO_ROOT  # noqa: E402
from src.backend.factory import get_backend  # noqa: E402
from src.cli.main import render_result  # noqa: E402
from src.ingestion.personal_data import PersonalContextLoader  # noqa: E402
from src.ingestion.vector_store import LocalHybridVectorStore  # noqa: E402
from src.orchestrator.workflow import PrivateIntelligenceWorkflow  # noqa: E402
from src.pcc.server import SimulatedPCCService  # noqa: E402

SCREENS = {
    "screenshot-tier1.svg": "What is the gate access code from my recent notifications?",
    "screenshot-tier2.svg": "Write a Python script implementing the protocol discussed with Dr. Sarah Jenkins.",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render CLI screenshots as SVG.")
    parser.add_argument("--backend", choices=["mock", "llama", "mlx"], default="mock")
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)

    store = LocalHybridVectorStore()
    store.add_documents(PersonalContextLoader().load_all())
    backend = get_backend(backend=args.backend, model_path=args.model)
    out_dir = REPO_ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, query in SCREENS.items():
        workflow = PrivateIntelligenceWorkflow(vector_store=store, backend=backend, pcc_service=SimulatedPCCService())
        console = Console(record=True, width=96, file=io.StringIO(), force_terminal=True, color_system="truecolor")
        console.print(f"[bold white]Query:[/bold white] {query}")
        render_result(workflow.run(query), console=console)
        console.save_svg(str(out_dir / name), title=f"python -m src.cli.main --backend {args.backend}")
        print(f"Wrote docs/images/{name}")


if __name__ == "__main__":
    main()
