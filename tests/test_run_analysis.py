"""End-to-end execution of the analysis script."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_analysis_writes_tables_and_charts(tmp_path):
    outdir = tmp_path / "outputs"
    cmd = [
        sys.executable,
        str(ROOT / "run_analysis.py"),
        "--n-sims",
        "1500",
        "--seed",
        "20261228",
        "--outdir",
        str(outdir),
    ]
    completed = subprocess.run(cmd, cwd=ROOT, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    expected = [
        "bidders_comparative_statics.csv",
        "signal_noise_comparative_statics.csv",
        "auction_format_comparison.csv",
        "winners_curse_by_bidders.png",
        "bid_shading_and_noise.png",
        "asymmetric_information_npl.png",
    ]
    for name in expected:
        path = outdir / name
        assert path.exists(), name
        assert path.stat().st_size > 0
