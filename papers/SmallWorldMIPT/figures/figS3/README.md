# Fig. S3

Fig. S3 of the Supplemental Material (three panels, 6.8 in wide): the exponent of the mean contiguous distance against
the rewiring angle theta, at the code rate r = 0.25 and over n = 96-256, along five depth families.

| file | what |
|---|---|
| `make_figS3.py` | draws the whole figure with the three panel scripts: `figS3.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS3_common.py` | the canvas, style, family colors, lines, bands, and saving the scripts share |
| `a/`, `b/`, `c/` | each panel: `plot_figS3a.py`, which draws `figS3a.*` (its part of the whole figure; `b/` holds the key), and `figS3a.csv` |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS3.py`, or `python a/plot_figS3a.py`, with Python 3, numpy, and matplotlib (made with numpy
2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS3` redraws the figure and compares it with the
paper's.

## Definitions

- **theta**: beta = sin^2(theta) (top axis); theta_j = j pi/98, j = 0..49.
- **d_cont**: the length of the shortest exposed arc of consecutive qubits along the ring; <d_cont | k > 0>, its mean
  over the circuits holding a code.
- **At r = 0.25**: where <k | k > 0>/n falls through 0.25 as the rate p grows, <d_cont | k > 0> and its standard error,
  interpolated linearly between neighboring rates.
- **Depth families** T(n), to the nearest layer: 4, 8, and 16 log2 n (teal, solid), n and 4n (amber, dashed); at
  n = 256, T = 32, 64, 128, 256, and 1024 (in the CSVs `4log2n`, `8log2n`, `16log2n`, `n`, `4n`).
- **alpha**: the slope of ln<d_cont | k > 0> against ln n along a family; weighted least squares over n = 96-256,
  weights (<d_cont | k > 0>/se)^2. 1 (gray dashed line) is an extensive mean distance, 0 a bounded one.
- **alpha_T**: the same fit at one depth T for all sizes.
- **gamma** = d ln<d_cont | k > 0>/d ln T: per size, the difference between layers round(T/1.25) and round(1.25 T)
  around the family's T(n), averaged over sizes.

## Panels

| panel | plotted | depths |
|---|---|---|
| (a) | alpha_T, band: its fit error | T = 32, 64, 128, 256, 1024 |
| (b) | gamma | T(n) |
| (c) | alpha, band: its fit error | T(n) |

Empty cells: at T = 32 (theta_0-theta_6) and T = 4 log2 n (theta_0-theta_7) some size has every code at d_cont = 1,
so no weighted fit.

## Data

| parameter | value |
|---|---|
| circuits | dataset theta50: one on each of 1000 graphs per (n, theta_j, p), n = 96, 128, ..., 256 |
| rates | p = 0.05-0.95 by 0.05, by 0.005 near p_c; (c) adds 0.001-0.045, 0.075, and 0.125 |
| (a), (b) | every layer T = 1..16n |
| (c) | the family depths |
| simulator | SparseGF2 3.0.0.dev12 |

CSVs, one row per angle: `j`, `theta`, `beta`, then (a) `alpha_T<T>`, `se_T<T>`; (b) `gamma_<family>`; (c)
`alpha_<family>`, `se_<family>`. Floats as shortest round-trip decimals; empty means no value.

## How these numbers are made

The datasets are theta50 (`purification-transition/theta50.json`) and, for the added rates of (c), rate-distance
(`supporting/rate-distance_lowp.json`, `supporting/rate-distance_n256.json`) of
[`../../simulations`](../../simulations/README.md). [`../../analysis/figS3`](../../analysis/figS3) remakes every CSV
here from them and compares it with this folder: `python ../../reproduce.py analysis figS3`, or
`python make_figS3_data.py` in that folder and then `python ../check.py figS3` (12-30 min). No resampling is used:
every error is a fit error from the standard errors of the means.
