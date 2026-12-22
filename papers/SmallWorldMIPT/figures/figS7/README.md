# Fig. S7

Fig. S7 of the Supplemental Material (two panels, 6.8 in wide): the encoding time between the ends, over n = 64-512 and
p = 0.01-0.10.

| file | what |
|---|---|
| `make_figS7.py` | draws the whole figure with the two panel scripts: `figS7.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS7_common.py` | the canvas, style, colors, size tints and key, panel labels, and saving |
| `a/`, `b/` | each panel: `plot_figS7a.py`, which draws `figS7a.*`, and its CSVs |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS7.py`, or `python a/plot_figS7a.py`, with Python 3, numpy, and matplotlib (made with numpy
2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS7` redraws the figure and compares it with the
paper's.

## Definitions

- **T_enc**: the median over the circuits of a circuit's first layer with k > 0 and d_cont >= 2.
- **theta_j** = j pi/98, j = 0-49; **beta** = sin^2 theta.
- **2 n beta**: the expected number of rewired bonds.
- **Delta T_enc(beta)** = T_enc(0) - T_enc(beta).
- **lambda_2**: the graph Laplacian's second-smallest eigenvalue; **L**: the mean shortest-path length.
- **Gray span**: from the smallest 2 n beta at which lambda_2 doubles to the largest at which L halves, over n = 64-256
  and 512 (3.91-14.75).

## Panels

| panel | plotted | from |
|---|---|---|
| (a) | T_enc(beta)/T_enc(0) against 2 n beta, j = 1-49, per size: median over the 19 rates (line), quartiles (band); gray span | `figS7a.csv`, `figS7a_graphs.csv` |
| (b) | Delta T_enc(beta)/Delta T_enc(1) against theta: median over the 171 pairs (n, p) (line), quartiles (band); dot, j = 10 (beta = 0.099) | `figS7b.csv` |

Sizes: tints of plum #762A83, 0.3 of it at n = 64 to full at 512. (b): green #1B7837.

## Data

| parameter | value |
|---|---|
| sizes | 64-256 by 32, 384, 512 |
| rates | 0.01-0.10 by 0.005 |
| circuits | one on each of 1000 graphs per (n, theta_j, p), to T = 16n |
| dataset | leaky-part2 (8550 conditions) |
| seeds | graphs 2026102017, gates 2026102029, measurements 2026102039 |
| simulator | SparseGF2 3.0.0.dev12 |

T_enc is kept to 4 decimals, and the ratio T_enc(theta)/T_enc(0) to 6 significant digits.

CSVs, floats as shortest round-trip decimals:

- `a/figS7a.csv`: `n`, `j`, `x_2nbeta`, `median`, `q25`, `q75` (of the ratio over the rates).
- `a/figS7a_graphs.csv`: `n`, `lambda2_doubles`, `L_halves` (2 n beta, 4 significant digits).
- `b/figS7b.csv`: `j`, `theta`, `beta`, `median`, `q25`, `q75`, `min`, `max` (over the pairs, from T_enc, 4
  significant digits; `min`, `max` not drawn).

## How these numbers are made

The dataset is leaky-part2 (`supporting/leaky-part2.json`) of [`../../simulations`](../../simulations/README.md); the
gray span uses the graphs alone, g = 0..999 of each (n, theta_j), redrawn from the graph seed.
[`../../analysis/figS7`](../../analysis/figS7) remakes every CSV here from them and compares it with this folder:
`python ../../reproduce.py analysis figS7`, or `python make_figS7_data.py` in that folder and then
`python ../check.py figS7` (about 10 min). No resamples are used.
