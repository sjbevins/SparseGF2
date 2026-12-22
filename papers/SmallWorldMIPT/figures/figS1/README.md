# Fig. S1

Fig. S1 of the Supplemental Material (two rows of four square panels, 7.0 x 2.8 in): eight invariants of the graphs we
simulated, each relative to the ring, against the rewiring angle theta, at nine sizes. Drawn as lines through the means
with bands of one standard error.

| file | what |
|---|---|
| `make_figS1.py` | draws the whole figure with the eight panel scripts: `figS1.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS1_common.py` | the canvas, style, size colors, lines and bands, panel labels, and saving the scripts share |
| `a/` ... `h/` | each panel: `plot_figS1a.py`, which draws `figS1a.*` (its part of the whole figure; `d/` holds the size key), and `figS1a.csv` |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS1.py`, or a panel's own script (`python a/plot_figS1a.py`), with Python 3, numpy, and matplotlib
(made with matplotlib 3.11.2). `python ../../reproduce.py check figS1` redraws the figure and compares it with the
paper's.

## Definitions

- **W(n, beta)**: the ring of n qubits, each bonded to its two nearest neighbors on each side (2n bonds), with each bond
  {i, i+r} visited vertex by vertex and rewired with probability beta to a qubit not then bonded to i (SM Sec. S1.A).
- **theta**: the rewiring angle, beta = sin^2(theta); the grid is theta_j = j pi/98, j = 0..49 (beta = 0 to 1).
- **Laplacian**: the n x n matrix with the degrees on the diagonal and -1 for each bond; eigenvalues
  0 = lambda_1 < lambda_2 <= ... <= lambda_n.
- (a) **L**: the mean shortest-path distance between qubits, in bonds.
- (b) **C**: the clustering coefficient, the mean over qubits of (bonds among its neighbors) / (k(k-1)/2), k its degree.
- (c) **lambda_2**: the algebraic connectivity, the smallest nonzero eigenvalue of the Laplacian.
- (d) **sigma_deg**: the standard deviation of the qubit degrees, relative to the mean degree, 4, at every beta.
- (e) **N**: the number of spanning trees, (1/n) prod_{k>=2} lambda_k (matrix-tree theorem); plotted per qubit,
  [N(beta)/N(0)]^(1/n) = exp([<ln N>(beta) - <ln N>(0)]/n), from the mean of ln N over graphs.
- (f) **R_bar**: the mean effective resistance between two qubits, every bond a unit resistor,
  2/(n(n-1)) sum_{i<j} R_ij = 2/(n-1) sum_{k>=2} 1/lambda_k.
- (g) **diam**: the diameter, the largest number of bonds between two qubits.
- (h) **h_arc**: the arc expansion, the minimum over arcs A of 1 <= |A| <= n/2 consecutive qubits (ring order) of
  |dA|/|A|, |dA| the bonds that leave A.
- **X(beta)/X(0)**: the value relative to the ring (theta = 0).

## Data

| parameter | value |
|---|---|
| graphs | the 1000 graphs (g = 0..999) simulated at each (n, theta_j) |
| sizes | n = 64, 96, 128, 160, 192, 224, 256, 512, 1024 (color, logarithmic in n) |
| graph law, seed | `ws-range2-vertex-major/2`, master graph seed 2026102017 |
| L | from 64 random source qubits per graph (all n at n = 64); source seed (n, j, g, 20261118) |
| N, R_bar | from one Cholesky factor of Laplacian + (all-ones)/n per graph, exact up to rounding |
| lines, bands | the mean over graphs; bands, its standard error sd/sqrt(1000), mostly narrower than the lines |
| software | numpy 2.5.4, scipy 1.18.1, SparseGF2 3.0.0.dev12 |

Panel CSVs (`a/figS1a.csv`: L, `b/`: C, `c/`: lambda_2, `d/`: sigma_deg, `e/`: N per qubit, `f/`: R_bar, `g/`:
diam, `h/`: h_arc): `n`, `j`, `theta`, `beta`, `value` (as plotted: relative to theta = 0; in `d`, relative to 4), `se`.
Floats as shortest round-trip decimals.

## How these numbers are made

The figure uses graphs only, no circuits: the graphs of the datasets theta50 (n = 64-256,
`purification-transition/theta50.json`), theta50-n512 (`purification-transition/theta50-n512.json`), and n1024
(`purification-transition/n1024.json`) of [`../../simulations`](../../simulations/README.md), 450,000 in all, each
redrawn from the master graph seed with SparseGF2's graph sampler, as a run of those configs draws it.
[`../../analysis/figS1`](../../analysis/figS1) recomputes every CSV here from them and compares it with this folder:
`python ../../reproduce.py analysis figS1`, or `python make_figS1_data.py --workers 6` in that folder and then
`python ../check.py figS1`. It needs scipy as well, and takes about 4 h on one core (about 1 h on 6
workers); it splits by size.
