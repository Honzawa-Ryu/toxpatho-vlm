"""Aggregate experiment 0003's per-variant results into cross-model comparisons.

Reads every `outputs/0003_*/<model>__<pooling>__<stain>/` run directory and emits:

  1. the summary table (balanced accuracy / macro F1 / AUROC with marginal CIs),
  2. paired slide-level bootstrap tests between models within each stratum,
     which is what docs/plan.md 5.5 actually asks for -- checking whether two
     marginal CIs overlap is a different (and much more conservative) question
     than testing the difference,
  3. a C-grid boundary audit, since a probe whose selected C sat on the edge of
     the grid is not necessarily showing that embedding's best achievable score.

Paired tests require `bootstrap_replicates.npz`, written by runs from 2026-09-04
onwards; older run dirs are reported in the table but skipped for pairing.

Usage:
    python scripts/compare_probe_results.py [--exp 0003_20260902_eval_linear_probe]
                                            [--metric balanced_accuracy] [--stain mt]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

METRICS = ["balanced_accuracy", "macro_f1", "auroc_ovr"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="0003_20260902_eval_linear_probe")
    parser.add_argument("--metric", default="balanced_accuracy", choices=METRICS)
    parser.add_argument("--stain", default=None, choices=["he", "mt", "all"], help="Default: all strata.")
    return parser.parse_args()


def load_runs(exp_dir: Path) -> list[dict]:
    runs = []
    for results_path in sorted(exp_dir.glob("*/results.json")):
        results = json.loads(results_path.read_text())
        if results.get("skipped"):
            continue
        run_dir = results_path.parent
        replicates_path = run_dir / "bootstrap_replicates.npz"
        results["_replicates_path"] = replicates_path if replicates_path.exists() else None
        results["_run_dir"] = run_dir
        runs.append(results)
    return runs


def variant_label(run: dict) -> str:
    return f"{run['model']}:{run['pooling']}"


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, in the input order.

    All pairwise comparisons within one stratum are one family: at alpha=0.05
    across ~100 tests, several 'significant' results are expected by chance
    alone, so an uncorrected p near 0.05 says very little.
    """
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        # Step-down: each p is scaled by the number of hypotheses still standing,
        # and the sequence is forced to be non-decreasing.
        running = max(running, (n - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def fmt_p(p: float) -> str:
    """A bootstrap p of 0 means 'below this resolution', not 'exactly zero'."""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def print_summary_table(runs: list[dict], metric: str) -> None:
    print(f"\n{'=' * 100}\nSummary -- {metric}\n{'=' * 100}")
    for stain in ["he", "mt", "all"]:
        subset = [r for r in runs if r["stain"] == stain]
        if not subset:
            continue
        subset.sort(key=lambda r: -r["bootstrap"][metric]["point_estimate"])
        head = subset[0]
        print(
            f"\n[stain={stain}]  n_patches={head['n_patches']}  "
            f"n_slides={head['n_slides']}  n_classes={head['n_classes']}"
        )
        print(f"  {'variant':28} {'dim':>5} {metric:>10} {'95% CI':>20}  bestC")
        for r in subset:
            m = r["bootstrap"][metric]
            boundary = " <-- C at grid edge" if r.get("c_grid_boundary_hit") else ""
            dim = r.get("feature_dim", "?")
            best_c = sorted(set(r["per_fold_best_c"]))
            print(
                f"  {variant_label(r):28} {dim:>5} {m['point_estimate']:10.4f} "
                f"[{m['ci_lower_95']:.4f},{m['ci_upper_95']:.4f}]  {best_c}{boundary}"
            )


def print_paired_tests(runs: list[dict], metric: str, paired_bootstrap_diff) -> None:
    print(f"\n{'=' * 100}\nPaired slide-level bootstrap, A - B on {metric} (docs/plan.md 5.5)\n{'=' * 100}")

    for stain in ["he", "mt", "all"]:
        subset = [r for r in runs if r["stain"] == stain and r["_replicates_path"] is not None]
        if len(subset) < 2:
            n_missing = len([r for r in runs if r["stain"] == stain]) - len(subset)
            if n_missing:
                print(f"\n[stain={stain}] skipped: {n_missing} run(s) predate replicate saving; re-run to compare.")
            continue

        loaded = {}
        for r in subset:
            with np.load(r["_replicates_path"], allow_pickle=False) as npz:
                if metric not in npz:
                    continue
                loaded[variant_label(r)] = (
                    npz[metric],
                    str(npz["slides_fingerprint"]) if "slides_fingerprint" in npz else "",
                    r,
                )

        subset.sort(key=lambda r: -r["bootstrap"][metric]["point_estimate"])
        order = [variant_label(r) for r in subset if variant_label(r) in loaded]

        results = []
        for a, b in itertools.combinations(order, 2):
            rep_a, fp_a, _ = loaded[a]
            rep_b, fp_b, _ = loaded[b]
            if fp_a != fp_b:
                # Different slide sets => replicate i of each was computed on a
                # different resample, so subtracting them is meaningless.
                results.append((a, b, None))
                continue
            results.append((a, b, paired_bootstrap_diff(rep_a, rep_b)))

        testable = [r for r in results if r[2] is not None]
        p_adj = holm_adjust([r[2]["p_value_two_sided"] for r in testable])
        adj_of = {(a, b): p for (a, b, _), p in zip(testable, p_adj)}

        print(f"\n[stain={stain}]  {len(testable)} pairwise tests, Holm-adjusted as one family")
        print(f"  {'A':26} {'B':26} {'delta':>9} {'95% CI':>20} {'p':>8} {'p(Holm)':>9}  signif")

        for a, b, d in results:
            if d is None:
                print(f"  {a:26} {b:26} {'-':>9} {'not pairable':>20} {'-':>8} {'-':>9}  (slide sets differ)")
                continue
            pa = adj_of[(a, b)]
            # Survives correction only if it was significant to begin with.
            mark = "**" if (d["significant_at_95"] and pa < 0.05) else ("(*)" if d["significant_at_95"] else "ns")
            print(
                f"  {a:26} {b:26} {d['delta']:+9.4f} "
                f"[{d['ci_lower_95']:+.4f},{d['ci_upper_95']:+.4f}] "
                f"{fmt_p(d['p_value_two_sided']):>8} {fmt_p(pa):>9}  {mark}"
            )
        n_lost = sum(1 for a, b, d in results if d is not None and d["significant_at_95"] and adj_of[(a, b)] >= 0.05)
        if n_lost:
            print(f"  -> (*) = CI excluded 0 but does not survive Holm correction: {n_lost} pair(s)")


def print_boundary_audit(runs: list[dict]) -> None:
    hits = [r for r in runs if r.get("c_grid_boundary_hit")]
    print(f"\n{'=' * 100}\nC-grid boundary audit\n{'=' * 100}")
    if not hits:
        print("  No run selected a C on the edge of the grid.")
        return
    print("  These runs' regularization strength was clipped by the grid; their scores may")
    print("  understate the embedding, which distorts between-model comparison:")
    for r in hits:
        print(
            f"  {variant_label(r):28} stain={r['stain']:4} "
            f"boundary={r['c_grid_boundary_hit']} grid={r.get('c_grid', '?')}"
        )


def main() -> None:
    args = parse_args()
    project_root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(project_root))
    from lib.probe_eval import paired_bootstrap_diff

    exp_dir = project_root / "outputs" / args.exp
    if not exp_dir.is_dir():
        sys.exit(f"Error: no such experiment output dir: {exp_dir}")

    runs = load_runs(exp_dir)
    if not runs:
        sys.exit(f"Error: no completed run results found under {exp_dir}")
    if args.stain:
        runs = [r for r in runs if r["stain"] == args.stain]

    print_summary_table(runs, args.metric)
    print_paired_tests(runs, args.metric, paired_bootstrap_diff)
    print_boundary_audit(runs)
    print()


if __name__ == "__main__":
    main()
