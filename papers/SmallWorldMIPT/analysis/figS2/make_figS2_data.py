"""Fig. S2's plotted numbers: every CSV of figures/figS2, written to analysis/figS2/out/.

    python make_figS2_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR] [--panels a b c d e f g h]

(a), (b), (e), and (f), at n = 256, read the datasets part1 and theta50; (c), (d), (g), and (h), at n = 2048, read
leaky-n2048. Definitions and data: README.md. About 6 minutes on one core.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

# the config of each dataset holding each beta (part1's two configs write into one data folder)
CONFIGS = {
    "part1": {"0": "supporting/part1.json", "1": "supporting/part1_beta1_to_p0.95.json"},
    "theta50": {"0": "purification-transition/theta50.json", "1": "purification-transition/theta50.json"},
    "leaky-n2048": {"0": "supporting/leaky-n2048.json", "1": "supporting/leaky-n2048.json"},
}
N, T_KD = 256, 4096  # (a), (b), (e), (f): n = 256, layers 1..16n
N2, T_PHI = 2048, 1000  # (c), (d), (g), (h): n = 2048, layers 1..1000
G = 1000  # circuits per (n, beta, p): one on each of graphs 0..999
P_MIN, P_MAX = Fraction("0.05"), Fraction("0.95")
ALIVE_MIN = 0.1  # the mask: values are drawn where at least 10% of the circuits hold a code
PANELS = {  # letter -> (beta, quantity)
    "a": ("0", "k"), "b": ("0", "d"), "c": ("0", "phi"), "d": ("0", "var"),
    "e": ("1", "k"), "f": ("1", "d"), "g": ("1", "phi"), "h": ("1", "var"),
}


def in_range(p: str) -> bool:
    return P_MIN <= Fraction(p) <= P_MAX


def kd_maps(data: dict, beta: str) -> tuple[np.ndarray, dict]:
    """n = 256: <k>/n over all circuits, <d_cont | k > 0>, and the share with k > 0, at T = 1..4096, for every rate
    0.05 <= p <= 0.95 of part1 (0.01 steps) and of theta50 (0.05 steps and 0.005 near p_c); where both hold a rate,
    part1's is read (the same seeds: the same circuits). Each kept in single precision (float32)."""
    studies = {name: common.open_study(name, data, CONFIGS[name][beta]) for name in ("part1", "theta50")}
    have = {}
    for name, st in studies.items():
        for p in st.rates(N, beta):
            if in_range(p) and Fraction(p) not in have:
                have[Fraction(p)] = (name, p)
    rates = sorted(have)
    K, D, A = (np.empty((len(rates), T_KD), np.float32) for _ in range(3))
    for i, q in enumerate(rates):
        name, p = have[q]
        tr = studies[name].trajectories(N, p, beta=beta, depth=T_KD, rows=G)
        m, _, cnt = tr.mean_dcont()
        K[i] = tr.mean_k()[0][1:]
        D[i] = m[1:]
        A[i] = (cnt / tr.rows)[1:]
    from_part1 = sum(name == "part1" for name, _ in have.values())
    print(f"  beta = {beta}, n = {N}: {len(rates)} rates ({from_part1} part1, {len(rates) - from_part1} theta50)")
    return np.array([float(q) for q in rates]), {"k": K, "d": D, "alive": A}


def phi_maps(data: dict, beta: str) -> tuple[np.ndarray, dict]:
    """n = 2048: Phi_n(T) = P(tau_enc <= T) over all circuits, tau_enc the first layer T >= 1 with k > 0 and N_log = 0
    (a circuit that purifies first counts as not encoded), and the share with k > 0, at T = 1..1000, for every rate
    0.05 <= p <= 0.95 of leaky-n2048 (0.005 steps). Each kept in single precision (float32)."""
    st = common.open_study("leaky-n2048", data, CONFIGS["leaky-n2048"][beta])
    rates = [p for p in st.rates(N2, beta) if in_range(p)]
    t = np.arange(1, T_PHI + 1)
    PHI, A = (np.empty((len(rates), T_PHI), np.float32) for _ in range(2))
    for i, p in enumerate(rates):
        tr = st.trajectories(N2, p, beta=beta, depth=T_PHI, rows=G)
        enc = tr.distance_two()[:, 1:]
        tau = np.where(enc.any(axis=1), np.argmax(enc, axis=1) + 1, np.inf)
        PHI[i] = (tau[:, None] <= t[None, :]).mean(axis=0)
        A[i] = (tr.k[:, 1:] > 0).mean(axis=0)
    print(f"  beta = {beta}, n = {N2}: {len(rates)} rates (leaky-n2048)")
    return np.array([float(p) for p in rates]), {"phi": PHI, "alive": A}


def panel_values(kind: str, maps: dict) -> np.ndarray:
    """What a panel draws (float32; NaN: masked, fewer than 10% of the circuits hold a code)."""
    ok = maps["alive"] >= ALIVE_MIN
    if kind == "k":
        return maps["k"]
    if kind == "d":
        return np.where(ok, maps["d"] / N, np.nan).astype(np.float32)  # <d_cont | k > 0>/n
    F = maps["phi"]
    return np.where(ok, F if kind == "phi" else F * (1 - F), np.nan).astype(np.float32)


def write_map(path: Path, p: np.ndarray, T: np.ndarray, V: np.ndarray) -> None:
    """One row per rate: p, then the value at each depth T (each float32 written as str prints it, its shortest exact
    form, unlike common.num's float64 repr; empty: masked)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["p," + ",".join(str(int(x)) for x in T)]
    for pi, row in zip(p, V.astype(np.float32)):
        lines.append(repr(float(pi)) + "," + ",".join("" if np.isnan(v) else str(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = common.parser("Fig. S2's plotted numbers from the simulation data.", HERE)
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    args = common.parse(ap)
    maps = {}  # (kd or phi, beta) -> (rates, maps), each read once for the panels that share it
    for s in args.panels:
        t = time.time()
        beta, kind = PANELS[s]
        which = "kd" if kind in ("k", "d") else "phi"
        if (which, beta) not in maps:
            maps[(which, beta)] = (kd_maps if which == "kd" else phi_maps)(args.data, beta)
        p, m = maps[(which, beta)]
        T = np.arange(1, (T_KD if which == "kd" else T_PHI) + 1)
        write_map(args.out / s / f"figS2{s}.csv", p, T, panel_values(kind, m))
        print(f"({s}) written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
