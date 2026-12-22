# Fig. S4

Fig. S4 of the Supplemental Material (three panels, 6.8 in wide): the mean contiguous distance against the depth T at
the code rate r = 0.25, at the seven angles of the Letter's Fig. 2 (its colors), with its growth and its exponent.

| file | what |
|---|---|
| `make_figS4.py` | draws the whole figure with the three panel scripts: `figS4.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS4_common.py` | the canvas, style, the seven angles' colors, the two sizes' shades and dashes, labels, and saving |
| `a/`, `b/`, `c/` | each panel: `plot_figS4a.py`, which draws `figS4a.*` (its part of the whole figure; `b/` holds the keys), and `figS4a.csv` |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS4.py`, or `python a/plot_figS4a.py`, with Python 3, numpy, and matplotlib (made with numpy
2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS4` redraws the figure and compares it with the
paper's.

## Definitions

- **theta**: beta = sin^2(theta); theta_j = j pi/98. The seven angles and their colors:

  | j | 0 | 10 | 13 | 18 | 23 | 30 | 49 |
  |---|---|---|---|---|---|---|---|
  | beta | 0 | 0.0993 | 0.1638 | 0.2976 | 0.4520 | 0.6727 | 1 |
  | color | `#2079e0` | `#656ee6` | `#9063df` | `#b259cc` | `#ce51ae` | `#e34c87` | `#ef4f5a` |

  At n = 96 the color is mixed with white (0.45 of the color), dashed.
- **d_cont**: the length of the shortest exposed arc of consecutive qubits along the ring; <d_cont | k > 0>, its mean
  over the circuits holding a code.
- **At r = 0.25**: at each layer T, where <k | k > 0>/n falls through 0.25 as the rate p grows, <d_cont | k > 0> and
  its standard error, interpolated linearly between neighboring rates.
- **gamma** = d ln<d_cont | k > 0>/d ln T, per size: the difference between layers round(T/1.25) and round(1.25 T).
- **alpha_T**: the slope of ln<d_cont | k > 0> against ln n at one depth T for all sizes; weighted least squares over
  n = 96-256, weights (<d_cont | k > 0>/se)^2. 1 (gray dashed line) is an extensive mean distance, 0 a bounded one.

## Panels

| panel | plotted | shown at |
|---|---|---|
| (a) | <d_cont \| k > 0>/n, n = 96, 256 | T = 16-1536 |
| (b) | gamma, n = 96, 256 | T = 16-1536 where layer round(1.25 T) exists and its <d_cont \| k > 0> > 1.02 |
| (c) | alpha_T, band: its fit error | T where every size has <d_cont \| k > 0> > 1.02 |

At early depths every code has d_cont = 1 ((a) sits at 1/n); the 1.02 floor keeps (b) and (c) off it. The depths shown
per curve are in `checks.json` (`curves`): (b) at n = 96 stops at T = 1229 (its last layer is 1536), and (c) starts at
T = 63 on the ring and at T = 23-33 elsewhere.

## Data

| parameter | value |
|---|---|
| circuits | dataset theta50: one on each of 1000 graphs per (n, theta_j, p), n = 96, 128, ..., 256 |
| rates | p = 0.05-0.95 by 0.05, by 0.005 near p_c |
| layers | every layer T = 1..16n |
| simulator | SparseGF2 3.0.0.dev12 |

CSVs, one row per point: `j`, `theta`, `beta`, then (a) `n`, `T`, `dcont_over_n`; (b) `n`, `T`, `gamma`; (c) `T`,
`alpha_T`, `se`. Rows in drawing order (angle, then n = 96 before 256, then T). Floats as shortest round-trip decimals.

## How these numbers are made

The dataset is theta50 (`purification-transition/theta50.json`) of [`../../simulations`](../../simulations/README.md).
[`../../analysis/figS4`](../../analysis/figS4) remakes every CSV here from it and compares it with this folder:
`python ../../reproduce.py analysis figS4`, or `python make_figS4_data.py` in that folder and then
`python ../check.py figS4` (2.5-6 min). The mean at r = 0.25 is rounded to 4 decimals before (a) and (b) are made from it; no
resampling is used.
