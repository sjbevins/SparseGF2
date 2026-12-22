"""Build web previews and the compact offline catalog for papers/SmallWorldMIPT/index.html.

    python portal/build_catalog.py

Reads paper_figures/*.pdf and figures/* (never mutates them), writes:
  - portal/previews/<fig>.png       compact RGB previews for all 14 figures
  - portal/paper_catalog.js         window.SWMIPT_CATALOG = {...} (metadata, CSV previews, lab data)
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = ROOT / "figures"
PAPER_FIGURES = ROOT / "paper_figures"
PREVIEWS = HERE / "previews"

sys.path.insert(0, str(ROOT / "analysis"))
import common  # noqa: E402

FIGURE_META = [
    {
        "id": "fig1",
        "label": "Fig. 1",
        "group": "letter",
        "title": "Tunable small-world monitored circuits",
        "lab_id": "lab2",
        "plain": (
            "Introduces the model and the big picture: rewiring a ring into a small-world network, running layers of "
            "random two-qubit gates and measurements while keeping a reference memory, and mapping where a quantum "
            "code lives in the depth-versus-measurement-rate plane."
        ),
        "takeaway": "Below p_c = 0.376 ± 0.005 at β = 1, shallow circuits are exposed; past T_enc they form an encoded phase.",
        "datasets": ["part1", "theta50", "theta50-n512", "n1024"],
        "analysis_note": "Panel (a) draws W(16, β) directly from seed 2026102017; (c) reads part1 plus Fig. 4's p_c.",
        "panels": [
            ("a", "Watts-Strogatz graphs W(16, β) from ring (blue) to fully rewired (red)."),
            ("b", "Purification-picture circuit: system qubits Bell-paired with reference R, gates, and Z measurements."),
            ("c", "Phase diagram at n = 256, β = 1: ⟨d_cont | k > 0⟩, T_enc, med τ₁ (k ≤ 1), and p_c."),
        ],
        "runtime": "~1 min analysis (after Fig. 4)",
    },
    {
        "id": "fig2",
        "label": "Fig. 2",
        "group": "letter",
        "title": "Small-world code properties",
        "lab_id": "lab3",
        "plain": (
            "Shows why rewired networks make stronger quantum codes at short logarithmic depth (T = 8 log₂ n): "
            "larger protected regions at the same code rate, a domain-wall tension shift that keeps walls in the bulk, "
            "and far fewer failures when random qubits are erased."
        ),
        "takeaway": "Filtering to d ≥ 2 keeps 65.2% of β = 1 codes (cutting failure 141× at e = 0.01) vs. 1.5% on the ring.",
        "datasets": ["theta50", "rate-distance", "prefix-iar", "iid-erasure"],
        "analysis_note": "Panels (a), (b), (d) take ~1 min; (c) redraws graphs up to n = 32,768 (~20 h single core, splittable with --sizes-c).",
        "panels": [
            ("a", "Rate-distance trade-off at T = 8 log₂ n for seven rewiring angles; inset scales n = 96-256."),
            ("b", "Encoded information share I(A:R)/(2k) vs. arc fraction |A|/n, with domain-wall cartoons."),
            ("c", "Gaussian interface tension shift 𝒟(β, 0.1, n) vs. n = 64-32,768 with pinned-arc insets."),
            ("d", "Mean i.i.d. erasure failure ⟨P_f(e)⟩ for all codes vs. d ≥ 2 codes; bars show d ≥ 2 share."),
        ],
        "runtime": "~1 min for (a,b,d); ~20 h (1 core) for full (c)",
    },
    {
        "id": "fig3",
        "label": "Fig. 3",
        "group": "letter",
        "title": "Short-depth coding transition",
        "lab_id": "lab5",
        "plain": (
            "Measures how many layers it takes for a circuit to hide information from every single qubit (ℓ = 0, i.e. "
            "d ≥ 2). On a local 1D ring that depth grows as a power law in n, whereas fully rewired circuits get there "
            "in logarithmic depth."
        ),
        "takeaway": "T_enc grows as a + 5.01 ln n at β = 1 (62 layers at n = 32,768) vs. n^0.402 on the ring (702 layers).",
        "datasets": ["fp-10k", "fronts-100k", "fp-large-n", "leaky-n2048"],
        "analysis_note": "All four panels regenerate in ~5 min from the stored datasets.",
        "panels": [
            ("a", "Encoding fronts Φ_n(T) = P(τ_enc ≤ T) at p ≈ p_c/2 for n = 256-4,096."),
            ("b", "Collapse of fronts against u = (T - T_enc)/w; inset shows variance Φ_n(1 - Φ_n)."),
            ("c", "Mean exposed-qubit fraction ⟨ℓ | k > 0⟩/n at n = 2,048, β = 1, comparing T_enc and T_{1/n}."),
            ("d", "T_enc vs. n up to 32,768 with power-law (ring) and logarithmic (β = 1) fits."),
        ],
        "runtime": "~5 min analysis",
    },
    {
        "id": "fig4",
        "label": "Fig. 4",
        "group": "letter",
        "title": "Purification transition across 50 rewiring angles",
        "lab_id": "lab6",
        "plain": (
            "Tracks the critical measurement rate p_c and critical exponents ν and z as the ring is smoothly rewired "
            "along 50 Fisher-Rao angles θ_j = jπ/98 (β = sin²θ). Rewiring lets the code withstand 2.6× more measurements "
            "and rapidly shifts the scaling exponents."
        ),
        "takeaway": "p_c rises from 0.1447 ± 0.0006 to 0.376 ± 0.005; ν goes 1.27 → 2.3 and z goes 0.99 → 0.22.",
        "datasets": ["theta50", "theta50-n512", "n1024"],
        "analysis_note": "Depends on shared finite-size-scaling fit analysis/fss/fss.py (~2.2 h single core, splittable by --angles).",
        "panels": [
            ("a", "Critical rate p_c vs. θ (β on top); inset: algebraic connectivity ratio λ₂(θ)/λ₂(0)."),
            ("b", "Window-narrowing exponent ν (plum, left; not a spatial length exponent for β > 0) and dynamical exponent z (green, right) vs. θ."),
            ("c", "Ring (β = 0) scaling collapse of med τ₁ / (n^z exp(n^-ω G)) vs. x; inset: uncollapsed vs. p."),
            ("d", "Fully rewired (β = 1) scaling collapse over n = 64-1,024; inset: uncollapsed vs. p."),
        ],
        "runtime": "~2.2 h shared FSS + ~4 min fig4",
    },
    {
        "id": "figS1",
        "label": "Fig. S1",
        "group": "supplement",
        "title": "Graph invariants vs. rewiring angle",
        "lab_id": "lab1",
        "plain": (
            "Tracks eight structural properties of the simulated Watts-Strogatz graphs W(n, β) across n = 64-1,024 "
            "and all 50 angles θ, each normalized to the unrewired ring (or mean degree 4 for degree spread)."
        ),
        "takeaway": "Adding shortcuts collapses path length and diameter while rapidly boosting spectral gap λ₂ and arc expansion.",
        "datasets": ["graphs only (seed 2026102017)"],
        "analysis_note": "No circuit simulation needed; redraws 450,000 graphs from seed 2026102017. Use --workers to parallelize.",
        "panels": [
            ("a", "Mean shortest-path length L(β)/L(0) between qubits."),
            ("b", "Average local clustering coefficient C(β)/C(0)."),
            ("c", "Algebraic connectivity (Laplacian spectral gap) λ₂(β)/λ₂(0)."),
            ("d", "Degree standard deviation σ_deg relative to mean degree 4."),
            ("e", "Spanning-tree count per qubit [N(β)/N(0)]^(1/n) (matrix-tree theorem)."),
            ("f", "Mean effective resistance R̄(β)/R̄(0) treating every bond as a unit resistor."),
            ("g", "Graph diameter diam(β)/diam(0) (largest shortest path)."),
            ("h", "Minimum arc expansion h_arc(β)/h_arc(0) over ring arcs |A| ≤ n/2."),
        ],
        "runtime": "~4 h (1 core) / ~1 h (6 workers)",
    },
    {
        "id": "figS2",
        "label": "Fig. S2",
        "group": "supplement",
        "title": "Phase diagrams side by side (ring vs. β = 1)",
        "lab_id": "lab2",
        "plain": (
            "Compares the 1D ring (top row, β = 0) and fully rewired graphs (bottom row, β = 1) across four "
            "diagnostics in the (T, p) plane: surviving code rate, contiguous distance, encoding front, and front variance."
        ),
        "takeaway": "Rewiring shifts the encoded phase up by 2.6× in p and drives the encoding front sharply earlier in T.",
        "datasets": ["part1", "theta50", "leaky-n2048"],
        "analysis_note": "Regenerates from part1, theta50, and leaky-n2048 in ~6 min.",
        "panels": [
            ("a", "Ring (β = 0, n = 256): mean code rate ⟨k⟩/n over all circuits."),
            ("b", "Ring (β = 0, n = 256): ⟨d_cont | k > 0⟩/n where ≥ 10% hold a code."),
            ("c", "Ring (β = 0, n = 2,048): encoding front Φ_n(T) = P(τ_enc ≤ T)."),
            ("d", "Ring (β = 0, n = 2,048): binary encoding variance Φ_n(1 - Φ_n)."),
            ("e", "β = 1 (n = 256): mean code rate ⟨k⟩/n."),
            ("f", "β = 1 (n = 256): ⟨d_cont | k > 0⟩/n."),
            ("g", "β = 1 (n = 2,048): encoding front Φ_n(T)."),
            ("h", "β = 1 (n = 2,048): binary encoding variance Φ_n(1 - Φ_n)."),
        ],
        "runtime": "~6 min analysis",
    },
    {
        "id": "figS3",
        "label": "Fig. S3",
        "group": "supplement",
        "title": "Contiguous-distance scaling exponent vs. θ",
        "lab_id": "lab3",
        "plain": (
            "At fixed code rate r = k/n = 0.25, fits ⟨d_cont | k > 0⟩ ∼ n^α over n = 96-256 across all 50 angles: "
            "α = 1 means distance grows in proportion to n (extensive), while α = 0 means it stays bounded."
        ),
        "takeaway": "Rewired graphs cross rapidly from sub-extensive scaling on the ring toward linear-in-n scaling.",
        "datasets": ["theta50", "rate-distance"],
        "analysis_note": "Reads theta50 and rate-distance (5-30 min).",
        "panels": [
            ("a", "Fixed-depth exponent α_T at T = 32, 64, 128, 256, and 1,024 layers."),
            ("b", "Depth-growth exponent γ = d ln⟨d_cont | k > 0⟩ / d ln T along five depth families."),
            ("c", "Scaling exponent α along depth families T(n) = 4/8/16 log₂ n, n, and 4n."),
        ],
        "runtime": "~5-30 min analysis",
    },
    {
        "id": "figS4",
        "label": "Fig. S4",
        "group": "supplement",
        "title": "Contiguous distance vs. depth at fixed code rate r = 0.25",
        "lab_id": "lab3",
        "plain": (
            "Holds the code rate fixed at r = k/n = 0.25 and watches mean contiguous distance grow with circuit depth T "
            "across the seven representative rewiring angles from Fig. 2."
        ),
        "takeaway": "Higher rewiring builds extensive contiguous distance far earlier at the same code rate r = k/n.",
        "datasets": ["theta50"],
        "analysis_note": "Reads theta50 (~1-6 min).",
        "panels": [
            ("a", "Normalized distance ⟨d_cont | k > 0⟩/n vs. depth T for n = 96 and 256."),
            ("b", "Instantaneous growth exponent γ = d ln⟨d_cont | k > 0⟩ / d ln T vs. T."),
            ("c", "Size-scaling exponent α_T vs. depth T over n = 96-256."),
        ],
        "runtime": "~1-6 min analysis",
    },
    {
        "id": "figS5",
        "label": "Fig. S5",
        "group": "supplement",
        "title": "Decoupling size A* up to n = 4,096",
        "lab_id": "lab3",
        "plain": (
            "Extends the arc decoupling size A* from Fig. 2(b) out to n = 4,096 qubits at p ≈ p_c/2, contrasting "
            "logarithmic growth (ring) with linear-in-n growth (β = 1)."
        ),
        "takeaway": "⟨A*⟩/n drifts slowly downward (0.242 → 0.167 over n = 64-4,096); at T = 8 log₂ n, c n^0.918 + d and an extensive asymptote (→ 0.10) fit equally well.",
        "datasets": ["prefix-iar", "astar-large"],
        "analysis_note": "Analysis runs in ~1 second from prefix-iar and astar-large.",
        "panels": [
            ("a", "Mean A*/n vs. n = 64-4,096 with power-law (β = 1) and logarithmic (ring) weighted fits."),
            ("b", "Histogram of A*/n across 1,000 circuits at n = 4,096."),
        ],
        "runtime": "~1 s analysis",
    },
    {
        "id": "figS6",
        "label": "Fig. S6",
        "group": "supplement",
        "title": "Encoding-time scaling diagnostics up to n = 32,768",
        "lab_id": "lab5",
        "plain": (
            "Tests whether T_enc grows logarithmically (a + c ln n, where slope dT/d(ln n) is flat at c = 5.01) or "
            "as a power law (A n^η, where dT/d(ln n) keeps climbing) using local derivatives and residuals."
        ),
        "takeaway": "dT_enc/d(ln n) flattens near 5.01 at β = 1 while climbing steadily on the ring.",
        "datasets": ["fp-10k", "fp-large-n"],
        "analysis_note": "Reads fp-10k and fp-large-n (~3 min).",
        "panels": [
            ("a", "T_enc vs. n with power-law and logarithmic fits plus standardized residuals."),
            ("b", "Discrete log-slope dT_enc / d(ln n) vs. n."),
            ("c", "Discrete linear slope dT_enc / dn vs. n."),
        ],
        "runtime": "~3 min analysis",
    },
    {
        "id": "figS7",
        "label": "Fig. S7",
        "group": "supplement",
        "title": "Encoding time between the two ends (0 < β < 1)",
        "lab_id": "lab5",
        "plain": (
            "Shows how T_enc drops as soon as a few shortcuts are added to the 2n ring edges (horizontal axis 2nβ is "
            "the expected number of rewiring attempts). Most of the speedup arrives long before β = 1."
        ),
        "takeaway": "Roughly 77% of the reduction in T_enc from β = 0 to 1 is already achieved by β ≈ 0.10.",
        "datasets": ["leaky-part2"],
        "analysis_note": "Reads leaky-part2 (~10 min).",
        "panels": [
            ("a", "Encoding-time ratio vs. expected rewiring attempts 2nβ for n = 64-512."),
            ("b", "Median ΔT_enc(β)/ΔT_enc(1) = [T_enc(0) − T_enc(β)]/[T_enc(0) − T_enc(1)] across all 50 angles θ."),
        ],
        "runtime": "~10 min analysis",
    },
    {
        "id": "figS8",
        "label": "Fig. S8",
        "group": "supplement",
        "title": "Finite-size-scaling fits at seven rewiring angles",
        "lab_id": "lab6",
        "plain": (
            "Shows the full FSS fit y = z ln n + F(x) + n^-ω G(x) (Eq. 1 / Eq. S32), uncollapsed curves vs. p, and "
            "collapsed curves vs. x at seven angles from the ring (j = 0, β = 0) to fully rewired (j = 49, β = 1)."
        ),
        "takeaway": "Both the quadratic scaling field u_r(δ) = δ + bδ² and correction n^-ω G(x) yield consistent collapses across all seven angles.",
        "datasets": ["theta50", "theta50-n512", "n1024"],
        "analysis_note": "Reads shared analysis/fss output (runs in seconds once fss is done).",
        "panels": [
            (f"j{j:02d}", f"FSS fit at j = {j} (β = {math.sin(math.pi * j / 98) ** 2:.3f}).")
            for j in (0, 10, 13, 18, 23, 30, 49)
        ],
        "runtime": "seconds (after shared FSS)",
    },
    {
        "id": "figS9",
        "label": "Fig. S9",
        "group": "supplement",
        "title": "Loss landscapes of the FSS fits",
        "lab_id": "lab6",
        "plain": (
            "Topographic maps of goodness-of-fit error (χ² contours) around the best-fit parameters at the seven "
            "angles: a tight bull's-eye means a parameter is sharply pinned down rather than sliding along a flat valley."
        ),
        "takeaway": "Every angle has a single closed minimum; once rewired, pairs (ν, b), (ω, z), and (p_c, b) are strongly correlated.",
        "datasets": ["theta50", "theta50-n512", "n1024"],
        "analysis_note": "Evaluates grids around analysis/fss minima (~30 min single core).",
        "panels": [
            (f"j{j:02d}", f"χ² landscape at j = {j} (β = {math.sin(math.pi * j / 98) ** 2:.3f}).")
            for j in (0, 10, 13, 18, 23, 30, 49)
        ],
        "runtime": "~30 min (after shared FSS)",
    },
    {
        "id": "figS10",
        "label": "Fig. S10",
        "group": "supplement",
        "title": "FSS drift from n ≤ 256 to 512 to 1,024",
        "lab_id": "lab6",
        "plain": (
            "Convergence test comparing the fitted p_c, ν, and z curves across all 50 angles as the largest simulated "
            "system grows from 256 to 512 to 1,024 qubits."
        ),
        "takeaway": "Above β ≈ 0.16 the fits barely shift from n ≤ 512 to 1,024; residual drift sits in the small-world crossover.",
        "datasets": ["theta50", "theta50-n512", "n1024"],
        "analysis_note": "Reads shared analysis/fss output (runs in seconds once fss is done).",
        "panels": [
            ("a", "p_c vs. θ for n ≤ 256, 512, and 1,024."),
            ("b", "ν vs. θ for n ≤ 256, 512, and 1,024."),
            ("c", "z vs. θ for n ≤ 256, 512, and 1,024."),
        ],
        "runtime": "seconds (after shared FSS)",
    },
]

DATASETS_META = [
    ("theta50", "purification-transition/theta50.json", "64-256", "50 angles", "1,000", "16n", "Fig. 4, Fig. 2(a), S2-S4, S8-S10", "~39 min", ""),
    ("theta50-n512", "purification-transition/theta50-n512.json", "512", "50 angles", "1,000", "16n", "Fig. 4, S8-S10", "~5 min", ""),
    ("n1024", "purification-transition/n1024.json", "1024", "50 angles", "1,000", "16n", "Fig. 4, S8-S10", "~6 min", ""),
    ("fp-10k", "coding-front/fp-10k.json", "64-8192", "0, 1", "1,000-100,000", "up to 1536", "Fig. 3(a,b,d), S6", "~4 min", ""),
    ("fronts-100k", "coding-front/fronts-100k.json", "512-4096", "1", "100,000", "256", "Fig. 3(a,b,d)", "~2 min", ""),
    ("fp-large-n", "coding-front/fp-large-n.json", "4096-32768", "0, 1", "100", "256-3072", "Fig. 3(d), S6", "~51 min", ""),
    ("part1", "supporting/part1.json (+ part1_beta1_to_p0.95.json)", "256", "0, 1", "1,000", "32n", "Fig. 1(c), S2", "~2 min", ""),
    ("leaky-n2048", "supporting/leaky-n2048.json", "2048", "0, 1", "1,000", "1000", "Fig. 3(c), S2", "~5 min", ""),
    ("leaky-part2", "supporting/leaky-part2.json", "64-512", "50 angles", "1,000", "16n", "Fig. S7", "~47 min", ""),
    ("rate-distance", "supporting/rate-distance_{lowp,n256,n512}.json", "64-512", "50 angles", "1,000", "at_depths", "Fig. 2(a), S3(c)", "~2 min", "partial: regenerated copy + 1-graph run"),
    ("prefix-iar", "supporting/prefix-iar.json", "64-256", "0, 1", "1,000", "prefix_info", "Fig. 2(b), S5", "~3 min", "partial: regenerated copy + 1-graph run"),
    ("astar-large", "supporting/astar-large.json", "384-4096", "0, 1", "1,000", "prefix_info", "Fig. S5", "~3 min", "legacy raw format: 1-graph digest"),
    ("iid-erasure", "supporting/iid-erasure.json", "256", "0, 1", "1,000", "64", "Fig. 2(d)", "~4 min", "legacy raw format: 1-graph digest"),
]


def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return (rows[0], rows[1:]) if rows else ([], [])


def fnum(val: str) -> float | None:
    if val == "" or val is None:
        return None
    try:
        x = float(val)
        return round(x, 6) if math.isfinite(x) else None
    except ValueError:
        return None


def render_previews() -> dict[str, dict[str, int]]:
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    dims: dict[str, dict[str, int]] = {}
    for meta in FIGURE_META:
        fid = meta["id"]
        pdf = PAPER_FIGURES / f"{fid}.pdf"
        out = PREVIEWS / f"{fid}.png"
        with fitz.open(pdf) as doc:
            page = doc[0]
            scale = min(2.4, max(1.6, 1150.0 / page.rect.width))
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(out))
            dims[fid] = {"w": pix.width, "h": pix.height, "bytes": out.stat().st_size}
    return dims


def downsample_rows(rows: list, max_points: int) -> list:
    if len(rows) <= max_points:
        return rows
    step = (len(rows) - 1) / (max_points - 1)
    idxs = sorted({round(i * step) for i in range(max_points)})
    return [rows[i] for i in idxs]


def checks_ok_for(fid: str) -> bool | None:
    checks_path = FIGURES / fid / "checks.json"
    if not checks_path.exists():
        return None
    ck = json.loads(checks_path.read_text(encoding="utf-8"))
    if "pixels" in ck and isinstance(ck["pixels"], dict):
        px = ck["pixels"]
        if fid in px and isinstance(px[fid], dict):
            return bool(px[fid].get("same"))
        whole_keys = [k for k in px if k.startswith(f"{fid}_") and "vs_installed_cell" not in k]
        if whole_keys:
            return all(bool(px[k].get("same")) for k in whole_keys if isinstance(px[k], dict))
    if "pdf_pixels" in ck and isinstance(ck["pdf_pixels"], dict):
        items = ck["pdf_pixels"].get("150 dpi", [])
        if items:
            return all(int(it.get("differ", 1)) == 0 for it in items)
    if "pixels_vs_sm_figure" in ck and isinstance(ck["pixels_vs_sm_figure"], dict):
        pv = ck["pixels_vs_sm_figure"]
        return bool(pv.get("same_shape")) and int(pv.get("differ", 1)) == 0
    return None


def _load_s2_map(rel_path: str, n_t: int, n_p: int, scale: float = 1.0, decimals: int = 3) -> dict:
    """Downsample a wide figS2 matrix CSV (rows: p, cols: T=1..Tmax) to compact row-major arrays."""
    with (FIGURES / rel_path).open(encoding="utf-8", newline="") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        t_all = [int(x) for x in hdr[1:]]
        t_max = t_all[-1]
        t_vals = sorted({int(round(t_max ** (i / (n_t - 1)))) for i in range(n_t)})
        t_idx = [t - 1 for t in t_vals]  # 1-based consecutive columns
        raw_rows = list(rdr)
    p_all = [float(r[0]) for r in raw_rows]
    p_idx = sorted({int(round(i * (len(raw_rows) - 1) / (n_p - 1))) for i in range(n_p)})
    rates = [round(p_all[i], 4) for i in p_idx]
    rows: list[list] = []
    for ri in p_idx:
        r = raw_rows[ri]
        out_r = []
        for ti in t_idx:
            s = r[1 + ti]
            out_r.append(None if s == "" else round(float(s) * scale, decimals))
        rows.append(out_r)
    return {"rates": rates, "depths": t_vals, "rows": rows}


def _load_fig3c_map(n_t: int = 44, n_p: int = 46) -> dict:
    """Downsample fig3c_map.csv onto log-spaced T in [4, 1000] and rates in [0.05, 0.95]."""
    p_map: dict[float, dict[int, float | None]] = {}
    t_set_all: set[int] = set()
    with (FIGURES / "fig3" / "c" / "fig3c_map.csv").open(encoding="utf-8", newline="") as f:
        rdr = csv.reader(f)
        next(rdr)
        for p_s, t_s, ell_s in rdr:
            t_i = int(t_s)
            if t_i < 4:
                continue
            pv = round(float(p_s), 4)
            p_map.setdefault(pv, {})[t_i] = None if ell_s == "" else round(float(ell_s), 5)
            t_set_all.add(t_i)
    t_all = sorted(t_set_all)
    t_vals = sorted({min(t_all, key=lambda x: abs(x - 4 * (1000 / 4) ** (i / (n_t - 1)))) for i in range(n_t)})
    p_all = sorted(p_map)
    p_vals = sorted({p_all[int(round(i * (len(p_all) - 1) / (n_p - 1)))] for i in range(n_p)})
    rows = [[p_map[pv].get(tv) for tv in t_vals] for pv in p_vals]
    return {"rates": p_vals, "depths": t_vals, "rows": rows}


def build_lab_data() -> dict:
    labs: dict = {}

    # Lab 1: Fig. 1(a) actual paper W(16, beta) graphs + Fig. S1 invariants (L, C, lambda2, diam)
    _, r1a = read_csv_rows(FIGURES / "fig1" / "a" / "fig1a_edges.csv")
    fig1a: dict[str, list] = {}
    for beta, u, v, bond in r1a:
        fig1a.setdefault(beta, []).append([int(u), int(v), 1 if bond == "rewired" else 0])
    labs["fig1a_edges"] = fig1a

    s1_sizes = [64, 96, 128, 160, 192, 224, 256, 512, 1024]
    s1_thetas: list[float] = []
    s1_betas: list[float] = []
    s1_data: dict[str, dict[str, list[float]]] = {}
    for key, fname in [("L", "a/figS1a.csv"), ("C", "b/figS1b.csv"), ("lambda2", "c/figS1c.csv"), ("diam", "g/figS1g.csv")]:
        _, rows_s1 = read_csv_rows(FIGURES / "figS1" / fname)
        by_n: dict[str, list[tuple[int, float]]] = {}
        for r in rows_s1:
            n_s, j_i = r[0], int(r[1])
            if key == "L" and n_s == "64":
                s1_thetas.append(round(float(r[2]), 5))
                s1_betas.append(round(float(r[3]), 5))
            val = float(r[4])
            by_n.setdefault(n_s, []).append((j_i, round(val, 4 if val < 100 else 2)))
        s1_data[key] = {str(n): [v for _, v in sorted(by_n[str(n)])] for n in s1_sizes}
    labs["figS1"] = {"sizes": s1_sizes, "thetas": s1_thetas, "betas": s1_betas, **s1_data}

    # Lab 2: Fig. 1(c) curves, p_c, downsampled fig1c_map (for exact alive readout), and Fig. S2 maps
    h1c, r1c = read_csv_rows(FIGURES / "fig1" / "c" / "fig1c_curves.csv")
    labs["fig1c_curves"] = [
        {h1c[i]: fnum(r[i]) for i in range(len(h1c))}
        for r in r1c
        if (fnum(r[0]) or 0.0) >= 0.0475
    ]
    h1pc, r1pc = read_csv_rows(FIGURES / "fig1" / "c" / "fig1c_pc.csv")
    labs["fig1c_pc"] = {h1pc[i]: fnum(r1pc[0][i]) for i in range(len(h1pc))}
    h1te, r1te = read_csv_rows(FIGURES / "fig1" / "c" / "fig1c_tau1_edge.csv")
    labs["fig1c_tau1_edge"] = {h1te[i]: fnum(r1te[0][i]) for i in range(len(h1te))}

    target_ts = sorted({int(round(4096 ** (i / 51))) for i in range(52)})
    tset = set(target_ts)
    rates_kept = sorted({round(0.05 + 0.01 * i, 2) for i in range(0, 91, 2)})
    rset = set(rates_kept)
    grid: list[list] = []
    with (FIGURES / "fig1" / "c" / "fig1c_map.csv").open(encoding="utf-8", newline="") as f:
        rdr = csv.reader(f)
        next(rdr)
        for p_s, t_s, alive_s, d_s in rdr:
            t_i = int(t_s)
            if t_i not in tset:
                continue
            p_v = round(float(p_s), 2)
            if p_v not in rset:
                continue
            av = float(alive_s)
            dv = None if (d_s == "" or av < 0.1) else round(float(d_s), 2)
            grid.append([p_v, t_i, round(av, 3), dv])
    labs["fig1c_map"] = {"rates": rates_kept, "depths": target_ts, "cells": grid}

    labs["figS2"] = {
        "b0_k": _load_s2_map("figS2/a/figS2a.csv", 52, 46, scale=1.0, decimals=4),
        "b0_d": _load_s2_map("figS2/b/figS2b.csv", 52, 46, scale=256.0, decimals=2),
        "b0_phi": _load_s2_map("figS2/c/figS2c.csv", 46, 46, scale=1.0, decimals=4),
        "b1_k": _load_s2_map("figS2/e/figS2e.csv", 52, 46, scale=1.0, decimals=4),
        "b1_d": _load_s2_map("figS2/f/figS2f.csv", 52, 46, scale=256.0, decimals=2),
        "b1_phi": _load_s2_map("figS2/g/figS2g.csv", 46, 46, scale=1.0, decimals=4),
    }

    # Lab 3: Fig. 2(a) main + full inset, Fig. 2(b) all 6 sizes, Fig. 2(c) D(beta,0.1,n)
    _, r2cc = read_csv_rows(FIGURES / "fig2" / "c" / "fig2c_colors.csv")
    labs["fig2_colors"] = {str(j): col for j, _b, col in r2cc}

    _, r2a = read_csv_rows(FIGURES / "fig2" / "a" / "fig2a_curves.csv")
    curves2a: dict[str, list] = {}
    inset2a: dict[str, list] = {}
    for row in r2a:
        panel, n_s, j, _beta, p_s, rate_s, dist_s, se_s, _alive, half_pc = row[:10]
        if panel == "main":
            curves2a.setdefault(j, []).append([
                round(float(p_s), 4),
                round(float(rate_s), 4),
                round(float(dist_s), 4),
                round(float(se_s), 4),
                int(half_pc),
            ])
        elif panel == "inset":
            inset2a.setdefault(f"j{j}_n{n_s}", []).append([
                round(float(p_s), 4),
                round(float(rate_s), 4),
                round(float(dist_s), 4),
                round(float(se_s), 4),
            ])
    labs["fig2a_main"] = curves2a
    labs["fig2a_inset"] = inset2a

    _, r2b = read_csv_rows(FIGURES / "fig2" / "b" / "fig2b_curves.csv")
    curves2b: dict[str, list] = {}
    for beta, n_s, _T, _p, _A, x_s, y_s, _col in r2b:
        curves2b.setdefault(f"b{beta}_n{n_s}", []).append([round(float(x_s), 4), round(float(y_s), 4)])
    for k in list(curves2b):
        curves2b[k] = downsample_rows(curves2b[k], 50)
    _, r2bo = read_csv_rows(FIGURES / "fig2" / "b" / "fig2b_onsets.csv")
    labs["fig2b"] = {
        "sizes": [96, 128, 160, 192, 224, 256],
        "curves": curves2b,
        "onsets": [
            {"beta": int(r[0]), "n": int(r[1]), "Astar_over_n": round(float(r[4]), 5), "color": r[6]}
            for r in r2bo
        ],
    }

    _, r2c = read_csv_rows(FIGURES / "fig2" / "c" / "fig2c_D.csv")
    curves2c: dict[str, list] = {}
    for j, _beta, n_s, _m, _g, _ng, dm, dse in r2c:
        curves2c.setdefault(j, []).append([int(n_s), round(float(dm) * 100, 4), round(float(dse) * 100, 4)])
    labs["fig2c_D"] = curves2c

    # Lab 4: Fig. 2(d) IID erasure + postselection bars + exact slope guides
    _, r2dp = read_csv_rows(FIGURES / "fig2" / "d" / "fig2d_points.csv")
    pts2d: dict[str, list] = {}
    for beta, _p, codes, e_s, pf_s, se_s, *_ in r2dp:
        pts2d.setdefault(f"b{beta}_{codes}", []).append([float(e_s), float(pf_s), float(se_s)])
    _, r2ds = read_csv_rows(FIGURES / "fig2" / "d" / "fig2d_shares.csv")
    h2dg, r2dg = read_csv_rows(FIGURES / "fig2" / "d" / "fig2d_guides.csv")
    labs["fig2d"] = {
        "points": pts2d,
        "shares": [
            {
                "beta": float(r[0]),
                "p": float(r[1]),
                "n": int(r[2]),
                "T": int(r[3]),
                "codes": int(r[4]),
                "codes_d2": int(r[5]),
                "share": round(float(r[6]), 5),
                "share_se": round(float(r[7]), 5),
            }
            for r in r2ds
        ],
        "guides": [
            {
                "label": r[h2dg.index("label")],
                "slope": float(r[h2dg.index("slope")]),
                "e_start": float(r[h2dg.index("e_start")]),
                "e_end": float(r[h2dg.index("e_end")]),
                "P_start": float(r[h2dg.index("P_start")]),
                "P_end": float(r[h2dg.index("P_end")]),
            }
            for r in r2dg
        ],
    }

    # Lab 5: Fig. 3(a), (b), (c), (d), Fig. S7(a), Fig. S7(b)
    _, r3a = read_csv_rows(FIGURES / "fig3" / "a" / "fig3a_fronts.csv")
    f3a: dict[str, list] = {}
    for beta, n_s, _p, _g, t_s, phi_s, lo_s, hi_s in r3a:
        f3a.setdefault(f"b{beta}_n{n_s}", []).append([int(t_s), round(float(phi_s), 4), round(float(lo_s), 4), round(float(hi_s), 4)])
    for k in list(f3a):
        f3a[k] = downsample_rows(f3a[k], 55)
    labs["fig3a"] = f3a

    _, r3b = read_csv_rows(FIGURES / "fig3" / "b" / "fig3b_fronts.csv")
    f3b: dict[str, list] = {}
    for beta, n_s, _p, _g, _tc, _w, u_s, phi_s in r3b:
        u_v = float(u_s)
        if -4.0 <= u_v <= 6.0:
            f3b.setdefault(f"b{beta}_n{n_s}", []).append([round(u_v, 3), round(float(phi_s), 4)])
    for k in list(f3b):
        f3b[k] = downsample_rows(f3b[k], 55)
    labs["fig3b"] = f3b

    _, r3cf = read_csv_rows(FIGURES / "fig3" / "c" / "fig3c_fronts.csv")
    c3f: dict[str, list] = {}
    for curve_name, p_s, t_s, lo_s, hi_s in r3cf:
        tv = fnum(t_s)
        pv = fnum(p_s)
        if tv is not None and pv is not None:
            c3f.setdefault(curve_name, []).append([
                round(pv, 4),
                round(tv, 2),
                round(fnum(lo_s) or 0.0, 2),
                round(fnum(hi_s) or 0.0, 2),
            ])
    labs["fig3c_fronts"] = c3f
    labs["fig3c_map"] = _load_fig3c_map(44, 46)

    _, r3d = read_csv_rows(FIGURES / "fig3" / "d" / "fig3d_tc.csv")
    labs["fig3d_tc"] = [
        [int(r[0]), int(r[2]), round(float(r[3]), 3), round(float(r[4]), 3), round(float(r[5]), 3), int(r[6])]
        for r in r3d
    ]
    h3df, r3df = read_csv_rows(FIGURES / "fig3" / "d" / "fig3d_fits.csv")
    labs["fig3d_fits"] = [{h3df[i]: (fnum(r[i]) if i >= 3 else r[i]) for i in range(len(h3df))} for r in r3df]

    _, rs7a = read_csv_rows(FIGURES / "figS7" / "a" / "figS7a.csv")
    s7a: dict[str, list] = {}
    for r in rs7a:
        s7a.setdefault(r[0], []).append([round(float(r[2]), 3), round(float(r[3]), 4), round(float(r[4]), 4), round(float(r[5]), 4)])
    labs["figS7a"] = s7a

    _, rs7b = read_csv_rows(FIGURES / "figS7" / "b" / "figS7b.csv")
    labs["figS7b"] = [
        [int(r[0]), round(float(r[1]), 5), round(float(r[2]), 5), round(float(r[3]), 4), round(float(r[4]), 4), round(float(r[5]), 4)]
        for r in rs7b
    ]

    # Lab 6: Fig. 4(a,b,c,d), Fig. S8 (all 7 angles x 9 sizes), Fig. S10 (n_max comparison)
    _, r4a = read_csv_rows(FIGURES / "fig4" / "a" / "fig4a_pc.csv")
    labs["fig4a_pc"] = [
        [int(r[0]), round(float(r[1]), 5), round(float(r[2]), 5), round(float(r[3]), 5), round(float(r[4]), 5), round(float(r[5]), 5)]
        for r in r4a
    ]
    _, r4b = read_csv_rows(FIGURES / "fig4" / "b" / "fig4b_exponents.csv")
    labs["fig4b_exp"] = [
        [
            int(r[0]),
            round(float(r[3]), 4),
            round(float(r[4]), 4),
            round(float(r[5]), 4),
            round(float(r[6]), 4),
            round(float(r[7]), 4),
            round(float(r[8]), 4),
        ]
        for r in r4b
    ]
    _, r4ai = read_csv_rows(FIGURES / "fig4" / "a" / "fig4a_inset.csv")
    g4i: dict[str, dict] = {}
    for n_s, j_s, _th, _b, gain, col, _g in r4ai:
        entry = g4i.setdefault(n_s, {"color": col, "pts": []})
        entry["pts"].append([int(j_s), round(float(gain), 3)])
    labs["fig4a_inset"] = g4i

    s8_data: dict[str, dict] = {}
    for j in (0, 10, 13, 18, 23, 30, 49):
        _, rfit = read_csv_rows(FIGURES / "figS8" / f"j{j:02d}" / f"figS8_j{j:02d}_fit.csv")
        fr = rfit[0]
        beta_v, pc_v, nu_v, z_v, omega_v, b_v = (
            float(fr[2]), float(fr[3]), float(fr[6]), float(fr[7]), float(fr[8]), float(fr[9]),
        )
        _, rpts = read_csv_rows(FIGURES / "figS8" / f"j{j:02d}" / f"figS8_j{j:02d}.csv")
        by_n: dict[str, list] = {}
        for r in rpts:
            n_i = int(r[0])
            p_v, x_v, med_v, col_v = float(r[1]), float(r[6]), float(r[7]), float(r[10])
            y_nz = med_v / (n_i ** z_v)
            by_n.setdefault(str(n_i), []).append([round(p_v, 4), round(x_v, 3), round(col_v, 3), round(med_v, 2), round(y_nz, 3)])
        for nk in list(by_n):
            if len(by_n[nk]) > 40:
                by_n[nk] = downsample_rows(by_n[nk], 40)
        s8_data[str(j)] = {
            "j": j,
            "beta": round(beta_v, 4),
            "p_c": round(pc_v, 5),
            "nu": round(nu_v, 3),
            "z": round(z_v, 3),
            "omega": round(omega_v, 3),
            "b": round(b_v, 3),
            "color": labs["fig2_colors"].get(str(j), "#2079e0"),
            "sizes": by_n,
        }
    labs["figS8"] = s8_data

    s10_data: dict[str, dict] = {}
    for key, fname in [("p_c", "a/figS10_a.csv"), ("nu", "b/figS10_b.csv"), ("z", "c/figS10_c.csv")]:
        _, rs10 = read_csv_rows(FIGURES / "figS10" / fname)
        s10_data[key] = {
            "n256": [[int(r[0]), round(float(r[3]), 4), round(float(r[4]), 4), round(float(r[5]), 4)] for r in rs10],
            "n512": [[int(r[0]), round(float(r[6]), 4), round(float(r[7]), 4), round(float(r[8]), 4)] for r in rs10],
            "n1024": [[int(r[0]), round(float(r[9]), 4), round(float(r[10]), 4), round(float(r[11]), 4)] for r in rs10],
        }
    labs["figS10"] = s10_data

    _, r4e = read_csv_rows(FIGURES / "fig4" / "a" / "fig4a_ends.csv")
    _, r4be = read_csv_rows(FIGURES / "fig4" / "b" / "fig4b_ends.csv")
    labs["fig4_ends"] = [
        {"quantity": r[0], "beta": r[1], "label": r[11], "value": fnum(r[4]), "stat": fnum(r[18]), "syst": fnum(r[19]), "total": fnum(r[20])}
        for r in (r4e + r4be)
    ]
    return labs


def build_figure_entries(dims: dict[str, dict[str, int]]) -> list[dict]:
    entries = []
    for meta in FIGURE_META:
        fid = meta["id"]
        fdir = FIGURES / fid
        csv_list = []
        for cp in sorted(fdir.rglob("*.csv")):
            rel = cp.relative_to(ROOT).as_posix()
            sub = cp.relative_to(fdir).as_posix()
            header, rows = read_csv_rows(cp)
            sample = [[c[:24] for c in r] for r in rows[:5]]
            csv_list.append({
                "name": sub,
                "path": rel,
                "rows": len(rows),
                "bytes": cp.stat().st_size,
                "columns": header,
                "sample": sample,
            })
        panel_scripts = [p.relative_to(ROOT).as_posix() for p in sorted(fdir.glob("*/plot_*.py"))]
        entries.append({
            **meta,
            "preview": f"portal/previews/{fid}.png",
            "preview_w": dims[fid]["w"],
            "preview_h": dims[fid]["h"],
            "paper_pdf": f"paper_figures/{fid}.pdf",
            "rebuilt_pdf": f"figures/{fid}/{fid}.pdf",
            "rebuilt_png": f"figures/{fid}/{fid}.png",
            "make_script": f"figures/{fid}/make_{fid}.py",
            "analysis_script": f"analysis/{fid}/make_{fid}_data.py",
            "readme": f"figures/{fid}/README.md",
            "analysis_readme": f"analysis/{fid}/README.md",
            "panel_scripts": panel_scripts,
            "csvs": csv_list,
            "checks_ok": checks_ok_for(fid),
        })
    return entries


def build_datasets_entries() -> list[dict]:
    out = []
    for name, cfg, sizes, betas, graphs, depth, used_by, check_time, legacy_note in DATASETS_META:
        dig = ROOT / "simulations" / "digests" / f"{name}.json"
        if not dig.exists():
            dig = dig.with_suffix(".json.gz")
        out.append({
            "name": name,
            "configs": common.DATASETS[name],
            "config_display": cfg,
            "sizes": sizes,
            "betas": betas,
            "graphs": graphs,
            "depth": depth,
            "used_by": used_by,
            "check_time": check_time,
            "legacy_note": legacy_note,
            "digest_file": dig.relative_to(ROOT).as_posix() if dig.exists() else "",
        })
    return out


def _existing_preview_dims() -> dict[str, dict[str, int]]:
    import struct
    dims: dict[str, dict[str, int]] = {}
    for meta in FIGURE_META:
        fid = meta["id"]
        p = HERE / "previews" / f"{fid}.png"
        data = p.read_bytes()
        w, h = struct.unpack(">II", data[16:24])
        dims[fid] = {"w": int(w), "h": int(h), "bytes": len(data)}
    return dims


def main() -> int:
    skip_previews = "--skip-previews" in sys.argv[1:]
    dims = _existing_preview_dims() if skip_previews else render_previews()
    catalog = {
        "paper": {
            "title": "Small-world networks yield tunable quantum codes at short circuit depth",
            "authors": "Samuel Bevins and Gregory Bentsen",
            "affiliation": "Department of Physics, William & Mary, Williamsburg, Virginia 23187, USA",
            "arxiv": "2611.31224",
            "arxiv_url": "https://arxiv.org/abs/2611.31224",
            "seeds": {
                "graph": 2026102017,
                "gate": 2026102029,
                "measurement": 2026102039,
            },
            "sparsegf2_version": "3.0.0.dev12",
            "graph_law": "ws-range2-vertex-major/2",
        },
        "figures": build_figure_entries(dims),
        "datasets": build_datasets_entries(),
        "labs": build_lab_data(),
    }
    out_path = HERE / "paper_catalog.js"
    payload = json.dumps(catalog, separators=(",", ":"), ensure_ascii=True)
    out_path.write_text(f"window.SWMIPT_CATALOG = {payload};\n", encoding="utf-8")
    total_png = sum(d["bytes"] for d in dims.values()) / (1024 * 1024)
    print(f"wrote {len(dims)} previews ({total_png:.2f} MB) and {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
