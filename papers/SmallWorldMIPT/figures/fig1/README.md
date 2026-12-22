# Fig. 1

Fig. 1 (one PRL column, 3.375 x 3.040 in): (a) Watts-Strogatz graphs, (b) the purification picture, (c) the (T, p)
plane at n = 256, beta = 1 (fully rewired graphs), its color bar at the right.

| file | what |
|---|---|
| `make_fig1.py` | draws the whole figure with the three panel scripts: `fig1.pdf`, `.svg`, `.png` (PNG 600 dpi; in the PDF and SVG the color map of (c) is vector, every layer and rate at full resolution) |
| `fig1_common.py` | the canvas, style, and saving the scripts share |
| `a/` | `plot_fig1a.py` (draws `fig1a.*`), `fig1a_edges.csv` |
| `b/` | `plot_fig1b.py` (draws `fig1b.*`; a schematic: no data, no CSV) |
| `c/` | `plot_fig1c.py` (draws `fig1c.*`), `fig1c_map.csv`, `fig1c_curves.csv`, `fig1c_tau1_edge.csv`, `fig1c_pc.csv` |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure and each panel match it pixel for pixel at 600 dpi |

Run `python make_fig1.py`, or a panel's own script (`python c/plot_fig1c.py`), with Python 3, numpy, and matplotlib
(made with matplotlib 3.11.2). Each panel's files are its part of the whole figure. `python ../../reproduce.py check
fig1` redraws the figure and compares it with the paper's.

## Definitions

- **n**: the number of qubits (the vertices of the graph).
- **W(n, beta)**: a Watts-Strogatz graph: a ring with each qubit bonded to its two nearest neighbors on each side (2n
  bonds), each bond rewired to a random qubit with probability beta. beta = 0 is the ring; at beta = 1 every bond is
  rewired (fully rewired graphs; the small-world regime begins at small beta).
- **Layer**: n/2 random two-qubit Clifford gates, each on a randomly chosen bond of the graph, then every qubit
  measured (in Z) with probability **p**, the measurement rate. **T**: the depth, in layers.
- **R**: the reference. Each qubit starts in a Bell pair with its own qubit of R.
- **k**: the number of logical qubits still encoded, k = S(R) (k = n at T = 0).
- **d_cont**: the contiguous distance: the fewest consecutive qubits, in the order of the original ring, that hold
  information about R. d_cont = 1: some qubit is exposed on its own.
- **<d_cont | k > 0>**: the mean of d_cont over the circuits that still hold a code (k > 0).
- **tau_0**, **tau_1**: a circuit's first layer with k = 0 (purified), and with k <= 1.
- **tau_enc**: a circuit's first layer T >= 1 with d_cont >= 2 (a code with no exposed qubit).
- **med**: the median over the circuits, linear within the layer where half of them reach the event; a circuit that
  has not reached it by T = 4096 counts as later.
- **T_enc**: med tau_enc, the encoding time (column `T_c` in the CSV). Its band runs from T_25 to T_75, the 25% and
  75% quantiles of tau_enc. Both are drawn up to the last rate where T_enc < med tau_0: past it most circuits purify
  before they encode.
- **p_c**: the critical measurement rate at beta = 1, from finite-size scaling of med tau_1 on n = 64-1024 (the fit
  with B = 2000 graph resamples; the Letter's Fig. 4).

## (a) Graphs

W(16, beta) from the simulations' own graph sampler (law `ws-range2-vertex-major/2`, master graph seed 2026102017). At
beta = 0.1 and 0.4 the graph shown is the first index g with the expected number of rewiring attempts,
round(2 n beta). Blue (#185BA8): ring bonds kept; red (#B33B44): rewired bonds. These are the beta = 0 and beta = 1
colors of Figs. 2 and 3 mixed with 25% black, 0.57 and 0.68 pt wide; the qubits are dots 8 grid pixels (1.51 pt) in
radius. A bond's shape follows how far apart its two qubits are along the ring: nearest neighbors straight;
next-nearest neighbors arched inward (each curve a cubic Bezier curve with both control points at one point, pulled in
from the chord's midpoint by 0.121 of the chord's length); farther ones bent toward the center (that point at 0.60 of
the way from the center to the chord's midpoint). `plot_fig1a.py`: `NNN_ARCH`, `REWIRED_CTRL`.

| beta | graph g | rewired bonds (red) | ring bonds kept (blue) |
|---|---|---|---|
| 0 | 0 | 0 | 32 |
| 0.1 | 8 | 3 | 29 |
| 0.4 | 0 | 13 | 19 |
| 1 | 0 | 32 | 0 |

`fig1a_edges.csv`: `beta`, `u`, `v` (qubits 0-15 in ring order), `bond` (`ring` or `rewired`).

## (b) Purification picture

A schematic. Its coordinates are in `plot_fig1b.py`. The top row, "Q = A-bar + A ... R", stands on one baseline in
every file: mathtext in vector output rounds a box's height up to a whole point and its glyph rides up by the rounding,
so the PDF and SVG place each of these texts lower by that rise, and the PNG on the baseline itself
(`fig1_common.py`: `TWO_Y`).

## (c) The (T, p) plane

| parameter | value |
|---|---|
| n, beta | 256, 1 |
| circuits | 1000 graphs per rate, one circuit on each |
| rates | p = 0.01-0.95 in steps of 0.01: 95 rates, all in the CSVs |
| depth | each circuit ran to 32n = 8192 layers or until purified; drawn to 16n = 4096 |
| seeds | graph 2026102017, circuit 2026102029, measurement 2026102039 |

Drawn: the note "n = 256" over "beta = 1" above the plot's upper left corner, as in Fig. 3(c); T on a log axis from 1
to 4096, and p on a log axis from 0.0475 to 0.9525, as Fig. 3(c)'s, with ticks at 0.1, 0.2, and 0.5 (each rate's cells
span p +- 0.005, so the rows p = 0.01-0.04 lie below the axis: drawn, and clipped); the color <d_cont | k > 0> where at
least 10% of the circuits hold a code (108,363 of the 389,120 cells, 95 rates by 4,096 layers; the other 280,757
cells, the purified region, gray and hatched as Fig. 3(c)'s "no code" region: the plot's background is gray, #D2D2D2,
and one patch over exactly those cells is hatched "////" in #8C8C8C, 0.4 pt lines, under the curves; log scale from 1
to the largest value, 87.47, its color bar at the right of the plot as in Fig. 3(c); in the PDF and SVG each cell, one
layer by one rate, is drawn exactly, neighboring cells of one color as one rectangle: 27,394 rectangles); T_enc with
its band, both up to p = 0.37, the last rate where T_enc < med tau_0 (24.6 against 25.5 layers; at p = 0.38,
T_enc = 27.5 has passed med tau_0 = 22.9; the band, which needs T_75, ends at p = 0.34); med tau_1, a white line in a
dark casing, named in the key, where it is defined and on to the frame's right edge at p = 0.2442 (T = 4096), where
the share of circuits with tau_1 <= 4096 crosses 1/2 between p = 0.24 (0.208) and p = 0.25 (0.902), linear in p;
med tau_0 is not drawn (it only sets where T_enc ends); p_c = 0.3759, Fig. 4's p_c at beta = 1 (0.37587, drawn to 4
decimals; its 16-84% range over the 2000 resamples is 0.3744-0.3776).

- `fig1c_map.csv`: `p`, `T`, `alive` (the fraction of circuits with k > 0 at layer T), `d_cont` (<d_cont | k > 0>,
  empty if no circuit holds a code); rows by p, then T (389,120 rows).
- `fig1c_curves.csv`: per p (95 rows): `T_c` (T_enc), `T_25`, `T_75`, `tau0`, `tau1` (the medians), in layers; empty
  where undefined, and `T_c`, `T_25`, `T_75` also past p = 0.37, where T_enc and its band end.
- `fig1c_tau1_edge.csv`: the end point of med tau_1 on the frame's right edge: `T`, `p`, and the two rates around it
  (`p_below`, `p_above`) with the share of circuits that reached k <= 1 by T there (`F_below`, `F_above`).
- `fig1c_pc.csv`: `p_c` (drawn), `p_c_fit`, `q16`, `q84` (the 16% and 84% quantiles of the resampled fits).

## How these numbers are made

Panel (c) comes from the dataset part1 of [`../../simulations`](../../simulations/README.md)
(`supporting/part1.json`, then `supporting/part1_beta1_to_p0.95.json` into the same folder, which adds the rates
p = 0.61-0.95 at beta = 1), simulated with SparseGF2 3.0.0.dev12; the graphs of (a) are drawn from the master graph
seed alone. [`../../analysis/fig1`](../../analysis/fig1) remakes every CSV here from them and compares it with this
folder: `python ../../reproduce.py analysis fig1`, or `python make_fig1_data.py` in that folder and then
`python ../../analysis/check.py fig1`. `fig1c_pc.csv` is not computed from part1: it is the row j = 49 of Fig. 4's
[`a/fig4a_pc.csv`](../fig4/a/fig4a_pc.csv), the finite-size-scaling fit of [`../../analysis/fss`](../../analysis/fss)
(taken from Fig. 4's analysis when that has run, else from Fig. 4's folder).
