# Fig. S6

Fig. S6 of the Supplemental Material (three panels, 6.79 in wide): the encoding time T_enc against size at p ~ p_c/2,
ring (blue, left axis) and beta = 1 (red, right axis).

| file | what |
|---|---|
| `make_figS6.py` | draws the whole figure with the three panel scripts: `figS6.pdf`, `.svg`, `.png` (PNG 300 dpi) |
| `figS6_common.py` | the canvas, style, colors, line styles, panel labels, and saving |
| `a/`, `b/`, `c/` | each panel: `plot_figS6a.py`, which draws `figS6a.*`, and its CSVs |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS6.py`, or `python a/plot_figS6a.py`, with Python 3, numpy, and matplotlib (made with numpy
2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS6` redraws the figure and compares it with the
paper's.

## Definitions

- **tau_enc**: a circuit's first layer with k > 0 and d_cont >= 2.
- **T_enc**: the median of tau_enc over the circuits, linear within the layer.
- **p ~ p_c/2** = p_c^pin/2, with p_c^pin = 0.1457 (ring) and 0.3559 (beta = 1), the preliminary estimates: p = 0.0728
  and 0.1779.
- **sigma**: half the 16-84% range of T_enc over 1000 graph resamples.
- **Fits** over n >= 512, weighted by the resamples' variances: ln T_enc = ln A + eta ln n (solid),
  T_enc = a + mu ln n (dashed).
- **DeltaT/sigma**: (T_enc - fit)/sigma.
- **Local slopes**: between neighboring sizes n1 < n2, at sqrt(n1 n2), DeltaT_enc/Delta ln n and DeltaT_enc/Delta n;
  error sqrt(sigma1^2 + sigma2^2) over the same difference.

## Panels

| panel | plotted | from |
|---|---|---|
| (a) | T_enc and sigma against ln n; both fits from n = 64; insets, DeltaT/sigma | `figS6a.csv`, `figS6a_curves.csv` |
| (b) | DeltaT_enc/Delta ln n; eta A n^eta (ring), mu (beta = 1) | `figS6b.csv`, `figS6b_curves.csv` |
| (c) | DeltaT_enc/Delta n; eta A n^(eta - 1), mu/n | `figS6c.csv`, `figS6c_curves.csv` |

## Data

| parameter | value |
|---|---|
| sizes | 64-256 by 32, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768 |
| graphs, one circuit each | 10^5 (n <= 256), 10^4 (384-4096; 10^5 at beta = 1, n = 512, 1024, 2048, 4096), 10^3 (8192), 100 |
| datasets | fp-10k, fronts-100k (beta = 1, 10^5 graphs), fp-large-n (n >= 16384) |
| seeds | graphs 2026102017, gates 2026102029, measurements 2026102039 |
| simulator | SparseGF2 3.0.0.dev12 |

CSVs, floats as shortest round-trip decimals; empty means no value:

- `a/figS6a.csv`: `beta`, `p`, `n`, `graphs`, `T_enc`, `T_enc_q16`, `T_enc_q84`, `sigma`, `resid_power`, `resid_log`.
- `a/figS6a_curves.csv`: `beta`, `n`, `power`, `log`.
- `a/figS6a_fits.csv`: `beta`, `p`, `form`, `slope` (eta, mu), `intercept` (ln A, a), `ci_lo`, `ci_hi` (95%), `chi2`,
  `dof`, `chi2_dof`, `n_min`, `n_max`.
- `b/`, `c/`: `beta`, `p`, `n1`, `n2`, `n_mid`, `dT_dlnn` or `dT_dn`, `err`; curves `beta`, `form`, `n`, and the same.

## How these numbers are made

The datasets are fp-10k (`coding-front/fp-10k.json`), fronts-100k (`coding-front/fronts-100k.json`), and fp-large-n
(`coding-front/fp-large-n.json`) of [`../../simulations`](../../simulations/README.md); each (beta, n) is read from
the dataset holding the most graphs of it (graph g is the same circuit in all three). The T_enc table is that of
Fig. 3(d), here with both fits at both ends. [`../../analysis/figS6`](../../analysis/figS6) remakes every CSV here from
them and compares it with this folder: `python ../../reproduce.py analysis figS6`, or `python make_figS6_data.py` in
that folder and then `python ../check.py figS6` (about 3 min). The 1000 graph resamples of each (n, beta) are drawn
from fixed seeds, listed in that folder's README.
