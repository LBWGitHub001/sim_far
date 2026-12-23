"""End-to-end CLI integration test."""

from __future__ import annotations

import json
from pathlib import Path

from sim_far.cli import main


def test_cli_run_generates_all_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "spin_test"
    rc = main(
        [
            "run",
            "--scenario",
            "spin",
            "--duration",
            "2.0",
            "--fps",
            "100",
            "--noise-px",
            "1.0",
            "--seed",
            "42",
            "--estimators",
            "cv_ekf,cv_ca_imm",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    csv_path = out_dir / "frames.csv"
    html_path = out_dir / "report.html"

    assert summary_path.exists() and summary_path.stat().st_size > 0
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert html_path.exists() and html_path.stat().st_size > 10000

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["scenario"] == "spin"
    assert "cv_ekf" in summary["estimators"]
    assert "cv_ca_imm" in summary["estimators"]
    for est in ("cv_ekf", "cv_ca_imm"):
        m = summary["estimators"][est]
        assert "vel_rmse_mps" in m
        assert "ippe_flip_rate" in m
        assert "pred_armor_plane_rmse_m" in m
        assert "pred_theoretical_hit_rate" in m
