# Fig. 2 from the simulation data

`make_fig2_data.py` makes every data CSV of [`figures/fig2`](../../figures/fig2) from four datasets and from the
Watts-Strogatz graphs themselves. (a), (b), and (d) take about a minute on one core; (c) about 20 h.

```
python make_fig2_data.py --panels a b d   # reads simulations/data/<dataset>, writes out/
python make_fig2_data.py --panels c       # (c): 1.2 million graphs redrawn from the graph seed
python ../check.py fig2                   # compares out/ with figures/fig2/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder),
`--out DIR`, `--panels a b` (only those panels; without it, all four, (c) last), and `--sizes-c N ...` ((c) at those
sizes only). (c) splits by size across cores or sessions: run each group of sizes with its own `--out`, then join the
`c/fig2c_D.csv` files (one header, rows in increasing n) into `out/c/`; `python ../check.py fig2 --partial` checks a
part alone. (c) also needs SciPy (`scipy.sparse.linalg.splu`). The datasets are made by `sparsegf2 study run <config>`
in [`simulations/`](../../simulations):

| dataset | config | used for |
|---|---|---|
| theta50 | `purification-transition/theta50.json` | (a): every rate it runs at n = 96-256 (the 0.05 grid, and every 0.005 near p_c) |
| rate-distance | `supporting/rate-distance_lowp.json`, `supporting/rate-distance_n256.json` | (a): the low rates p = 0.001-0.045, 0.075, 0.125, the extra rates at n = 256, and p ≃ p_c/2 |
| prefix-iar | `supporting/prefix-iar.json` | (b): n = 96-256 at p ≃ p_c/2 |
| iid-erasure | `supporting/iid-erasure.json` | (d): its two rates at p ≃ p_c/2 |
| (graphs only) | the graph seed of the configs, 2026102017 | (c) |

D takes two sparse factorizations per graph: about 1 ms at n ≤ 256, 0.12 s at n = 4096, and 28 s at n = 32768 on fully
rewired graphs (3 s at the intermediate angles). The β = 1 graphs at n = 2048 and 4096 (5.5 h) and all graphs at
n = 32768 (12 h) take most of the 20 h.

## Definitions

- **n**: the number of qubits. **W(n, β)**: the ring C(n, 2) (each qubit bonded to its two nearest neighbors on each
  side; 2n bonds), each bond rewired with probability **β** = sin²(θ_j), θ_j = jπ/98, j = 0 ... 49 (the `j` of the
  CSVs); Fig. 2 uses j = 0, 10, 13, 18, 23, 30, 49. β = 0 is the ring, β = 1 fully rewired.
- **Layer**: n/2 random two-qubit Clifford gates, each on a uniformly drawn bond, then each qubit measured in Z with
  probability **p**. **T**: the depth, in layers; here T = 8 log₂ n to the nearest layer (53, 56, 59, 61, 62, 64 at
  n = 96-256).
- **R**: the reference; each qubit starts in a Bell pair with its own qubit of R. **k** = S_R: the number of logical
  qubits. **⟨... | k > 0⟩**: the mean over the circuits with k > 0 (the codes).
- **d_cont**: the contiguous distance, the length of the shortest arc of consecutive qubits (in ring order) that holds
  information about R (0 where k = 0). **d**: the code distance; d ≥ 2 when no single qubit holds information about R.
- **I(A:R)**: the mutual information of A, the first |A| qubits in ring order, with R (the record
  `prefix_information`). **A***: the largest |A| with I(A:R) = 0.
- **D(β, a, n)**: for a graph with Laplacian L (in ring labels), m = round(a n) and A = {0, ..., m - 1},
  D = ln det L_{A^c A^c}/(n - m) - ln det' L/n, averaged over graphs (det' omits the zero eigenvalue:
  ln det' L = ln n + ln det L⁽⁰⁾, L⁽⁰⁾ without row and column 0); a = 0.1.
- **P_f(e)**: per circuit, the probability that erasing each qubit independently with probability e loses logical
  information: P_f(e) = Σ_m C(n, m) e^m (1 - e)^(n-m) f(m), f(m) the fraction of the m-qubit regions whose erasure
  loses information; exact for m ≤ 4 (the record `erasure`: every region counted), and for m > 4 the fraction of the
  10⁶ random orderings of the qubits that fail by their m-th qubit.
- **p ≃ p_c/2**: p = 0.0728 on the ring and 0.1779 at β = 1; in (a), between the ends, p = 0.5 p_c(θ_j) to 4 decimals:
  0.1225, 0.1396, 0.1535, 0.1681, 0.1705 at j = 10, 13, 18, 23, 30.
- **Graphs**: every dataset has one circuit on each of graphs g = 0..999 per (n, β); every average is over them, each
  graph once.

## The CSVs

In (a), the point of rate p on the curve (n, j) comes from theta50 where theta50's config runs that rate, otherwise from
rate-distance: graph g of (n, β, p) is the same circuit in both (the same graph law, seeds, and stop rule), so a rate
held by both gives the same point. Drawn: the rates p ≤ 0.05, those on the 0.01 grid above, and 0.075, 0.125, 0.175,
where some circuit holds a code and the rate ⟨k | k > 0⟩/n is at least 0.02.

| CSV | contents |
|---|---|
| `a/fig2a_curves.csv` | `main`: n = 256 at the seven angles; `inset`: n = 96-256 at β = 0 and 1. At T = 8 log₂ n, per rate: `rate` = ⟨k \| k > 0⟩/n, `distance` = ⟨d_cont \| k > 0⟩/n and `distance_se`, its standard error over the C codes, sqrt((Σd²/C - (Σd/C)²)/(C - 1))/n, `alive` = C/1000; each to 6 significant digits. Each main curve also holds its point at p ≃ p_c/2 (`half_pc` = 1), from rate-distance, unrounded, its error std(d, ddof = 1)/(n sqrt(C)). |
| `a/fig2a_half_pc.csv` | the seven points at p ≃ p_c/2 of (a), as in `fig2a_curves.csv` |
| `b/fig2b_curves.csv` | prefix-iar at p ≃ p_c/2 and T = 8 log₂ n, n = 96-256: ⟨I(A:R)/2k \| k > 0⟩ at \|A\| = 0..n/2, rounded to 6 decimals (I(A:R)/2k at \|A\| and n - \|A\| add up to 1) |
| `b/fig2b_onsets.csv` | the same circuits: ⟨A*/n \| k > 0⟩ (A* + 1 the first \|A\| with I(A:R) > 0), rounded to 6 decimals, and `alive`, the share holding a code, to 5 |
| `c/fig2c_D.csv` | D(β, 0.1, n) at the seven angles and n = 64-32768: the mean over graphs g = 0..G-1 and its standard error std(D, ddof = 1)/sqrt(G), unrounded. Graph g of (n, β) is drawn from the graph seed by SparseGF2's sampler (`fastgraph.draw`), the graph the simulations used. G (`graphs`): the most graphs a simulation of the paper drew at (n, β), 100,000 at β = 1 and n = 64-256, 512, 1024, 2048, 4096, 10,000 at 384, 768, 1536, 1000 at 8192-32768; 1000 at the five intermediate angles, drawn for D alone at n = 768 and 1536-32768 (`new_graphs`); and 1 at β = 0, where every graph is the ring. Each ln det is the sum of ln U_ii of a sparse LU (SuperLU in its symmetric mode, minimum-degree ordering on A + Aᵀ, no pivoting), every pivot checked positive; every graph is checked to be simple and connected, with 2n bonds. |
| `d/fig2d_points.csv` | iid-erasure, n = 256, T = 64, p ≃ p_c/2: ⟨P_f(e)⟩ (`P_f`) and its standard error std(ddof = 1)/sqrt(N) (`P_f_se`), over all 1000 circuits (`all`) and over the codes with d ≥ 2 (`d2`: k > 0 and no single qubit whose erasure loses information), each to 6 significant digits, at e = 10^(-4 + i/5), i = 0..17 (written to 6 significant digits) |
| `d/fig2d_shares.csv` | the share of the codes with d ≥ 2 and its standard error std(ddof = 1)/sqrt(codes), unrounded |

The figure's CSVs also hold the drawing's choices, which no data determine; they are not made here, and the check
leaves them out:

- the style columns of the data CSVs: `beta_rank`, `size_rank`, `color`, `marker` of `a/fig2a_curves.csv`; `color` of
  `b/fig2b_curves.csv`, `b/fig2b_onsets.csv`, and `d/fig2d_shares.csv`; `marker`, `fill`, `color` of
  `d/fig2d_points.csv`;
- `b/fig2b_arrows.csv`, `b/fig2b_cans.csv`, `b/fig2b_cartoon_labels.csv`, and `b/soupcans.pdf`: the cartoons, their
  places, labels, and arrows (the arrows' targets are read off the n = 256 curves where the drawing put them);
- `c/fig2c_colors.csv` (the curves' colors), `c/fig2c_insets.csv` (the insets' boxes and arrows), and
  `c/fig2c_inset_bonds.csv`, `c/fig2c_inset_vertices.csv` (the drawing of Fig. 1(a)'s graphs W(16, β) at β = 0 and 1,
  with the pinned arc A of four qubits);
- `d/fig2d_guides.csv`: the slope guides e and e², placed at 2.8 times the β = 0 curves of `fig2d_points.csv` at
  e = 1.25 x 10⁻⁴, over half a decade.
