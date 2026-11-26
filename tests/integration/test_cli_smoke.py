"""The CLI benchmark runs on the mock backend and labels itself as simulated."""

from src.cli import benchmark


def test_cli_benchmark_reports_simulated(capsys):
    summary = benchmark.benchmark_suite(backend_name="mock")
    out = capsys.readouterr().out
    assert summary["simulated"] is True
    assert benchmark.SIMULATED_BANNER in out
    assert summary["raw_pii_left"] == 0
    assert summary["restoration_ok"] is True


def test_cli_main_parses_flags():
    from src.cli import main

    args = main.parse_args(["--backend", "mock"])
    assert args.backend == "mock"
    assert args.model is None
