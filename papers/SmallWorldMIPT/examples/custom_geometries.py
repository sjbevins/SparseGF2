"""Run monitored random Clifford circuits across five geometries side by side.

Demonstrates how to use SparseGF2 beyond the Paper 1 Watts-Strogatz ensemble:
  1. 1D nearest-neighbor brickwork (cycle + matching edge-coloring schedule)
  2. Watts-Strogatz small world (beta = 0.1, random_edges schedule)
  3. Watts-Strogatz fully rewired (beta = 1.0, random_edges schedule)
  4. All-to-all random circuit (complete graph + random_edges schedule)
  5. Custom imported graph (a 2D torus saved to .npz/.json via graphs.save and reloaded via graphs.load)

Usage:
    python examples/custom_geometries.py
    python examples/custom_geometries.py --n 32 --graphs 24 --layers 48 --p 0.10 --out replicated/custom_geometries
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sparsegf2 import analysis, graphs, mipt


def build_custom_torus(n: int) -> tuple[np.ndarray, int, int]:
    """Build a degree-4 periodic 2D square/rectangular torus edge list from scratch."""
    rows = int(math.isqrt(n))
    while rows > 1 and n % rows != 0:
        rows -= 1
    cols = n // rows
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            edges.append((u, r * cols + (c + 1) % cols))
            edges.append((u, ((r + 1) % rows) * cols + c))
    return graphs.from_edges(edges, num_nodes=n), rows, cols


def summarize_geometry(
    name: str,
    label: str,
    edge_list: list[np.ndarray],
    schedule: str,
    n: int,
    layers: int,
    p: float,
    e_rate: float,
    samples: int,
    seed: int,
    circuits_per_graph: int,
) -> dict:
    spec = mipt.MonitoredCircuit(
        num_system=n,
        edges=edge_list,
        circuits_per_graph=circuits_per_graph,
        layers=layers,
        measurement_rate=p,
        schedule=schedule,
        reference="purification",
        checkpoints=[layers],
        probes=[
            mipt.code_dimension(),
            mipt.logical_sites(),
            mipt.contiguous_distance(),
            mipt.erasure_first_failure(samples=samples),
            mipt.uncorrectable_region_counts(max_size=2),
        ],
    )
    res = spec.run(seed=seed)

    k = res.values["code_dimension"][:, -1]
    ell = res.values["logical_sites"][:, -1]
    dcont = res.values["contiguous_distance"][:, -1]
    first = res.values["erasure_first_failure"][:, -1]
    counts = res.values["uncorrectable_region_counts[2]"][:, -1]

    alive = k > 0
    q_plus = float(alive.mean())
    rate_alive = float(k[alive].mean() / n) if alive.any() else 0.0
    ell_alive = float(ell[alive].mean() / n) if alive.any() else 0.0
    dcont_alive = float(dcont[alive].mean() / n) if alive.any() else 0.0
    if alive.any():
        phi = analysis.erasure_failure_probability(first[alive], n, [e_rate], exact_counts=counts[alive]).mean(axis=0)
        pf_val = float(phi[0])
        mu_val = float(analysis.mean_first_failure(first[alive], n).mean())
        p_m = analysis.failure_by_size(first[alive], n).mean(axis=0)
    else:
        pf_val = 0.0
        mu_val = float(n + 1)
        p_m = np.zeros(n + 1)

    # Graph diagnostics averaged over up to 8 realizations
    diag_list = [graphs.stats(g, n) for g in edge_list[:8]]
    lam2 = float(np.mean([d["lambda2"] for d in diag_list]))
    path_len = float(np.nanmean([d["mean_path_length"] for d in diag_list]))
    clustering = float(np.mean([d["clustering"] for d in diag_list]))

    return {
        "name": name,
        "label": label,
        "schedule": schedule,
        "n": n,
        "p": p,
        "layers": layers,
        "trajectories": int(len(k)),
        "q_plus": round(q_plus, 4),
        "lambda2": round(lam2, 4),
        "mean_path_length": round(path_len, 4) if math.isfinite(path_len) else None,
        "clustering": round(clustering, 4),
        "rate_k_over_n": round(rate_alive, 4),
        "exposed_ell_over_n": round(ell_alive, 4),
        "dcont_over_n": round(dcont_alive, 4),
        "mean_first_failure_mu": round(mu_val, 3),
        "erasure_rate_e": e_rate,
        "pf_at_e": round(pf_val, 5),
        "p_m_curve": [round(float(x), 4) for x in p_m[: n // 2 + 1]],
    }


def make_plot(rows: list[dict], out_path: Path, n: int, p: float, layers: int) -> None:
    colors = ["#2563eb", "#7c3aed", "#c0392b", "#0f766e", "#d97706"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0), constrained_layout=True)

    short_labels = [
        r["label"]
        .replace("1D brickwork", "1D\nbrickwork")
        .replace("WS beta=", "WS\nβ=")
        .replace("Torus ", "Torus\n")
        for r in rows
    ]
    xs = np.arange(len(rows))

    ax = axes[0]
    ax.bar(xs, [r["lambda2"] for r in rows], color=colors[: len(rows)], width=0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=8.2)
    ax.set_ylabel(r"Spectral gap $\lambda_2$")
    ax.set_title("Graph connectivity")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    e_val = rows[0]["erasure_rate_e"]
    ax.bar(xs, [r["pf_at_e"] for r in rows], color=colors[: len(rows)], width=0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=8.2)
    ax.set_ylabel(rf"$P_f(e = {e_val:g}) \mid k > 0$")
    ax.set_title("Random erasure failure")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    m_vals = np.arange(len(rows[0]["p_m_curve"])) / n
    for row, col in zip(rows, colors):
        lbl = row["label"].replace("beta=", "β=")
        ax.plot(m_vals, row["p_m_curve"], label=lbl, color=col, linewidth=1.8)
    ax.set_xlabel(r"Erased fraction $m / n$")
    ax.set_ylabel(r"$P_C(m) \mid k > 0$")
    ax.set_title("Failure vs. erasure fraction")
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Custom geometry comparison (n = {n}, p = {p:g}, T = {layers} layers)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=32, help="even number of qubits (default: 32)")
    ap.add_argument("--graphs", type=int, default=16, help="WS graph realizations (default: 16)")
    ap.add_argument("--circuits-per-graph", type=int, default=2, help="circuits per WS graph (default: 2)")
    ap.add_argument("--layers", type=int, default=40, help="circuit depth T in layers (default: 40)")
    ap.add_argument("--p", type=float, default=0.10, help="measurement rate p (default: 0.10)")
    ap.add_argument("--e", type=float, default=0.05, help="i.i.d. erasure probability for P_f(e) (default: 0.05)")
    ap.add_argument("--samples", type=int, default=128, help="random qubit orderings per code (default: 128)")
    ap.add_argument("--seed", type=int, default=2026102029, help="circuit master seed")
    ap.add_argument("--graph-seed", type=int, default=2026102017, help="graph master seed")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "replicated" / "custom_geometries"))
    args = ap.parse_args()

    n = args.n
    if n < 8 or n % 2 != 0:
        ap.error("--n must be an even integer >= 8")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Save and reload a custom 2D torus graph to demonstrate file-based import
    torus_edges, rows_t, cols_t = build_custom_torus(n)
    npz_path = graphs.save(out / "custom_graph.npz", torus_edges, num_nodes=n)
    json_path = graphs.save(out / "custom_graph.json", torus_edges, num_nodes=n)
    n_loaded, reloaded_npz, _ = graphs.load(npz_path)
    _, reloaded_json, _ = graphs.load(json_path)
    assert n_loaded == n and np.array_equal(torus_edges, reloaded_npz[0]) and np.array_equal(torus_edges, reloaded_json[0])

    # Match total trajectory count across single-graph and multi-graph ensembles
    total_traj = args.graphs * args.circuits_per_graph
    configs = [
        ("brickwork_1d", "1D brickwork", [graphs.cycle(n)], "matching", total_traj),
        ("ws_beta_01", "WS beta=0.1", [graphs.watts_strogatz(n, 4, 0.1, seed=(args.graph_seed, g)) for g in range(args.graphs)], "random_edges", args.circuits_per_graph),
        ("ws_beta_10", "WS beta=1.0", [graphs.watts_strogatz(n, 4, 1.0, seed=(args.graph_seed, g)) for g in range(args.graphs)], "random_edges", args.circuits_per_graph),
        ("all_to_all", "All-to-all", [graphs.complete(n)], "random_edges", total_traj),
        (f"custom_torus_{rows_t}x{cols_t}", f"Torus {rows_t}x{cols_t}", reloaded_npz, "random_edges", total_traj),
    ]

    results = []
    print(f"Running 5 geometries at n = {n}, p = {args.p:g}, T = {args.layers}, {total_traj} trajectories each...")
    print(f"{'geometry':<18} {'sched':<13} {'lam2':>7} {'path':>6} {'q+':>5} {'k/n':>6} {'l/n':>6} {'mu':>6} {'Pf(e)':>8}")
    for name, label, elist, sched, cpg in configs:
        row = summarize_geometry(name, label, elist, sched, n, args.layers, args.p, args.e, args.samples, args.seed, cpg)
        results.append(row)
        print(
            f"{label:<18} {sched:<13} {row['lambda2']:7.3f} {str(row['mean_path_length']):>6} "
            f"{row['q_plus']:5.2f} {row['rate_k_over_n']:6.3f} {row['exposed_ell_over_n']:6.3f} "
            f"{row['mean_first_failure_mu']:6.2f} {row['pf_at_e']:8.4f}"
        )

    csv_cols = [
        "name", "label", "schedule", "n", "p", "layers", "trajectories", "q_plus", "lambda2",
        "mean_path_length", "clustering", "rate_k_over_n", "exposed_ell_over_n", "dcont_over_n",
        "mean_first_failure_mu", "erasure_rate_e", "pf_at_e",
    ]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    plot_path = out / "geometry_comparison.png"
    make_plot(results, plot_path, n, args.p, args.layers)

    receipt = {
        "n": n,
        "p": args.p,
        "layers": args.layers,
        "e": args.e,
        "trajectories_per_geometry": total_traj,
        "custom_graph_files": ["custom_graph.npz", "custom_graph.json"],
        "summary_csv": "summary.csv",
        "plot": "geometry_comparison.png",
        "rows": [{k: r[k] for k in csv_cols} for r in results],
    }
    (out / "geometry_comparison.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved outputs to {out}")
    print("  summary.csv, geometry_comparison.png, custom_graph.npz, custom_graph.json, geometry_comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
