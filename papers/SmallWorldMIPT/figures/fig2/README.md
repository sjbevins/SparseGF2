# Fig. 2

Fig. 2 of the Letter, code properties (four panels, one PRL column: 3.375 x 3.14 in, 243 x 226.08 pt), drawn from
the CSVs in this folder. `make_fig2.py` redraws the paper's figure pixel for pixel.

| file | what |
|---|---|
| `make_fig2.py` | draws the whole figure with the four panel scripts: `fig2.pdf`, `.png`, `.svg` (PNG 600 dpi; SVG with text as paths) |
| `fig2_common.py` | the style, the canvas and its four panels, the arrows, reading the CSVs, and saving |
| `a/`, `b/`, `c/`, `d/` | each panel: `plot_fig2<x>.py`, which draws `fig2<x>.*` (its cell of the whole figure), and its CSVs |
| `b/soupcans.pdf` | the hand-drawn cartoons of (b), as vector artwork |
| `checks.json` | the record of how this folder was checked against the paper's figure: the whole figure matches it pixel for pixel at 150 and 600 dpi; a panel drawn alone differs from its cell only in single antialiased edge pixels |

Plot: `python make_fig2.py`, or one panel, `python b/plot_fig2b.py`, with Python 3, numpy, matplotlib, and PyMuPDF
(`pip install pymupdf`; it places the vector cartoons of (b) and writes the PNG and SVG). Made with Python 3.14.2,
numpy 2.5.4, matplotlib 3.11.2, and PyMuPDF 1.27.2.3; another matplotlib version may move a pixel here and there.
`python ../../reproduce.py check fig2` redraws the figure and compares it with the paper's.

## Panels

- **(a)** The rate-distance trade-off: <d_cont | k > 0>/n against the code rate <k | k > 0>/n, one point per
  measurement rate p, at n = 256 and T = 8 log2 n = 64, for seven beta from the ring (blue) to fully rewired graphs
  (red); black rings: p ~ p_c/2 on each curve, joined by a dashed line. Inset: beta = 0 and 1 at n = 96-256, lighter
  for smaller n.
- **(b)** <I(A:R)/2k | k > 0>, the share of the encoded information held by the first |A| qubits, against |A|/n, at
  p ~ p_c/2 and T = 8 log2 n, n = 96-256 (lighter for smaller n; key "n = 96 ... 256"); ticks under the axis: each
  curve's mean decoupling size A*/n. Cartoons: the circuit's spacetime between the reference R (bottom) and the qubits
  A and A-bar (top). Upper left, the domain wall hangs free in the bulk (depinned: A protected), its arrow to the flat
  I(A:R) = 0 stretch of the n = 256, beta = 1 curve; lower right, the wall is bound to the top (pinned: A exposed), its
  arrow to that curve's rising stretch.
- **(c)** The tension difference D(beta, 0.1, n) of the Gaussian interface model (Supplemental Material, Sec. S5.D)
  against n = 64-32768, for the beta of (a) in their colors (the bar on the label row), in units of 10^-2. Insets:
  Fig. 1(a)'s graphs W(16, beta) at beta = 0 and 1 with a pinned arc A of four qubits (gold) and its bonds to the rest
  of the graph at full strength, the other bonds faded; each with an arrow to its curve.
- **(d)** The mean failure probability <P_f(e)> under i.i.d. erasure at n = 256, T = 64, and the rates of (b), for all
  codes (filled) and the codes with d >= 2 (open), with the slope guides e and e^2; bars: the share of the codes with
  d >= 2, with its standard error.

## Definitions

- **n**: the number of qubits. **W(n, beta)**: the ring C(n, 2) (each qubit bonded to its two nearest neighbors on each
  side; 2n bonds), each bond rewired with probability **beta** = sin^2(theta_j), theta_j = j pi/98, j = 0 ... 49 (the
  `j` of the CSVs). beta = 0 is the ring, beta = 1 fully rewired.
- **Layer**: n/2 random two-qubit Clifford gates, each on a uniformly drawn bond, then each qubit measured in Z with
  probability **p**. **T**: the depth, in layers.
- **R**: the reference; each qubit starts in a Bell pair with its own qubit of R. **k** = S_R: the number of logical
  qubits. **<... | k > 0>**: the mean over the circuits with k > 0.
- **d_cont**: the contiguous distance, the length of the shortest arc of consecutive qubits (in ring order) that holds
  information about R. **d**: the code distance; d >= 2 when no single qubit holds information about R.
- **I(A:R)**: the mutual information of A, the first |A| qubits in ring order, with R; I(A:R)/2k runs from 0 (A holds
  nothing) to 1 (A holds everything). **A***: the largest |A| with I(A:R) = 0.
- **D(beta, a, n)**: for a graph with Laplacian L, m = round(a n) and A = {0, ..., m - 1},
  D = ln det L_{A^c A^c}/(n - m) - ln det' L/n, averaged over graphs (det' omits the zero eigenvalue); a = 0.1.
- **P_f(e)**: per circuit, the probability that erasing each qubit independently with probability e loses logical
  information.
- **p ~ p_c/2**: p = 0.0728 on the ring and 0.1779 at beta = 1; in (a), between the ends, p = 0.5 p_c(theta_j).
- **Errors**: +- one standard error over graphs, one circuit per graph.

## Data

| file | columns |
|---|---|
| `a/fig2a_curves.csv` | `panel` (`main`: n = 256; `inset`), `n`, `j`, `beta`, `p`, `rate` (<k \| k > 0>/n), `distance` (<d_cont \| k > 0>/n), `distance_se`, `alive` (share of circuits with k > 0), `half_pc` (1 at p ~ p_c/2), `beta_rank`, `size_rank` (the stacking order), `color`, `marker` |
| `a/fig2a_half_pc.csv` | the rings: `j`, `beta`, `p`, `rate`, `distance` |
| `b/fig2b_curves.csv` | `beta`, `n`, `T`, `p`, `A` (= \|A\|), `A_over_n`, `I_over_2k`, `color` (\|A\| <= n/2: I(A:R)/2k at \|A\| and n - \|A\| add up to 1) |
| `b/fig2b_onsets.csv` | `beta`, `n`, `T`, `p`, `Astar_over_n` (the mean A*/n), `alive`, `color` |
| `b/fig2b_arrows.csv` | each cartoon's arrow: start (axes fraction), target (`to_A_over_n`, `to_I_over_2k`), `bend` (matplotlib's arc3 rad), `stop_pt` (how far short of the target it ends) |
| `b/fig2b_cans.csv` | each cartoon's rectangle on the page (pt from the top left) and its part of `soupcans.pdf` (artwork units) |
| `b/fig2b_cartoon_labels.csv` | the upper-left cartoon's labels A, A-bar, R, T (figure fractions, size, alignment) and its depth arrow |
| `c/fig2c_D.csv` | `j`, `beta`, `n`, `m`, `graphs`, `new_graphs` (graphs drawn for D alone), `D_mean`, `D_se` |
| `c/fig2c_colors.csv` | `j`, `beta`, `color` of each curve |
| `c/fig2c_insets.csv` | each graph inset's box (axes fraction) and its arrow (start, target n and 100 D, `stop_pt`) |
| `c/fig2c_inset_bonds.csv` | each bond of the two graphs: `u`, `v`, `rewired`, `touches_A`, `color`, `width_pt`, `shape` (`line` or `cubic`) and its points `x0` ... `y3` (pt from the inset's center) |
| `c/fig2c_inset_vertices.csv` | each vertex: `in_A`, `x`, `y` (pt) |
| `d/fig2d_points.csv` | `beta`, `p`, `codes` (`all` or `d2`), `e`, `P_f` (the mean), `P_f_se`, `marker`, `fill`, `color` |
| `d/fig2d_guides.csv` | the two slope guides: their ends (`e_start`, `e_end`, `P_start`, `P_end`) and labels |
| `d/fig2d_shares.csv` | `beta`, `p`, `n`, `T`, `codes`, `codes_d2`, `share`, `share_se`, `color` |

The arrows, the cartoons' rectangles and labels, the insets' boxes, the slope guides, and the color, marker, and rank
columns are drawing choices, not data.

## How these numbers are made

The simulations are four datasets of [`../../simulations`](../../simulations/README.md), simulated with SparseGF2
3.0.0.dev12 (graph law `ws-range2-vertex-major/2`, seeds graph 2026102017, circuit 2026102029, measurement
2026102039), one circuit on each of 1000 graphs per point: (a) theta50 (`purification-transition/theta50.json`) and
rate-distance (`supporting/rate-distance_lowp.json`, `supporting/rate-distance_n256.json`), (b) prefix-iar
(`supporting/prefix-iar.json`), and (d) iid-erasure (`supporting/iid-erasure.json`). (c) uses graphs only, no
circuits: the graphs the simulations ran on, redrawn from the graph seed. [`../../analysis/fig2`](../../analysis/fig2)
remakes every data CSV here from them and compares it with this folder: `python ../../reproduce.py analysis fig2`, or
`python make_fig2_data.py` in that folder and then `python ../check.py fig2`. (a), (b), and (d) take about a minute;
(c) about 20 h on one core (up to 100,000 graphs per size at beta = 1, n up to 32768), and it splits by size.
