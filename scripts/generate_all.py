#!/usr/bin/env python3
"""Regenerate every quantitative figure included in the paper."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from paths import FIGURES_DIR

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "plot_main_results.py",
    "plot_static_landscape.py",
    "plot_regular_rho.py",
    "plot_regular_hamming.py",
    "plot_sk.py",
    "plot_frobenius.py",
]
EXPECTED = [
    "fig_results_3reg_combined_n20.pdf",
    "fig_combined3_3reg_n20_colV2.png",
    "fig_fixed_order_scatter_rho90.pdf",
    "fig_fixed_order_scatter_rho95.pdf",
    "fig_fixed_order_scatter_rho98.pdf",
    "fig_fixed_order_scatter_rho95_vs_problem.pdf",
    "fig_hamming_delta_le2_scatter_vs_vanilla.pdf",
    "fig_hamming_delta_le2_scatter_vs_problem.pdf",
    "fig_sk_scatter_rho95.pdf",
    "fig_sk_scatter_hamming_delta_le2_vs_vanilla.pdf",
    "fig_unit_peak_frobenius_ratio.pdf",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n==> {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPT_DIR / script)], check=True)

    missing = [name for name in EXPECTED if not (FIGURES_DIR / name).is_file()]
    if missing:
        raise SystemExit("Missing generated figures: " + ", ".join(missing))
    print(f"\nGenerated and verified {len(EXPECTED)} paper figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
