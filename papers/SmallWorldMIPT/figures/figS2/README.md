# Fig. S2

Fig. S2 of the Supplemental Material (7.0 in across the page): the phase diagram as maps on the plane of depth T and
measurement rate p, the ring (beta = 0) on top and fully rewired graphs (beta = 1) below, four quantities in four
columns, one color scale per column.

| file | what |
|---|---|
| `make_figS2.py` | draws the whole figure from the eight panel CSVs: `figS2.pdf`, `.svg`, `.png` (PDF and SVG vector with the maps rasterized at 300 dpi; PNG 600 dpi) |
| `figS2_common.py` | the style, layout, color scales, and drawing that the scripts share |
| `a/` ... `h/` | each panel: `figS2a.csv` and `plot_figS2a.py`, which draws `figS2a.*` (the panel on its own, with its column's color bar) |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure matches it pixel for pixel |

Plot: `python make_figS2.py`, or a panel's own script (`python a/plot_figS2a.py`), with Python 3, numpy, and matplotlib
(made with numpy 2.5.4 and matplotlib 3.11.2). `python ../../reproduce.py check figS2` redraws the figure and compares
it with the paper's.

## Panels

| panel | quantity | beta | n | depths | rates |
|---|---|---|---|---|---|
| (a), (e) | the code rate <k>/n, over all circuits (k = 0 once purified) | 0, 1 | 256 | T = 1..4096 (16n) | 75, 117 |
| (b), (f) | the contiguous distance per qubit <d_cont \| k > 0>/n, over the circuits holding a code | 0, 1 | 256 | T = 1..4096 | 75, 117 |
| (c), (g) | the encoding front Phi_n(T) = P(tau_enc <= T), over all circuits | 0, 1 | 2048 | T = 1..1000 | 181, 181 |
| (d), (h) | its variance over circuits, Phi_n(1 - Phi_n) | 0, 1 | 2048 | T = 1..1000 | 181, 181 |

- **tau_enc**: a circuit's first layer with k > 0 and no exposed qubit (N_log = 0: every logical operator has weight
  at least 2). A circuit that purifies before it encodes counts as not encoded, so Phi_n stays below 1 where part of
  the circuits purify first.
- **Mask**: (b), (c), (d), (f), (g), and (h) are gray and hatched (empty CSV cells) where fewer than 10% of the
  circuits hold a code (k > 0).
- **Color scales**: (a), (e) symlog, linear below 1/n; (b), (f) logarithmic from 1/n to 0.5; (c), (g) logarithmic from
  10^-3 to 1; (d), (h) from 10^-3 to 0.25. In (c), (d), (g), and (h), cells below 10^-3 (exact zeros: none of the 1000
  circuits) take the scale's lowest color.
- **Cells**: one per stored rate and layer, with edges at the geometric midpoints between neighbors; the rate axis runs
  from 0.0475 to 0.9525 on a logarithmic scale.

## Data

| parameter | value |
|---|---|
| circuits | 1000 per (n, beta, p): one on each of 1000 graphs; every rate with 1000 graphs is drawn |
| (a), (b), (e), (f) | datasets part1 (0.01 steps: p = 0.05-0.60 at beta = 0, 56 rates; 0.05-0.95 at beta = 1, 91 rates) and theta50 (0.005 steps near p_c: 19 more rates at beta = 0, 0.135-0.95; 26 at beta = 1, 0.235-0.485); at rates both hold, the two give equal values (the same seeds, so the same circuits), and part1 is kept |
| (c), (d), (g), (h) | dataset leaky-n2048: p = 0.05-0.95 in steps of 0.005 at both ends, to 1000 layers |
| simulator | SparseGF2 3.0.0.dev12 |

Panel CSVs: one row per rate; the first column `p`, then one column per layer `1, 2, ..., T` (header); values as
float32 in their shortest exact form; an empty cell is masked.

## How these numbers are made

The datasets are those of [`../../simulations`](../../simulations/README.md): part1 (`supporting/part1.json` for
beta = 0, then `supporting/part1_beta1_to_p0.95.json` into the same folder for beta = 1), theta50
(`purification-transition/theta50.json`, the rates at n = 256 that part1 does not hold), and leaky-n2048
(`supporting/leaky-n2048.json`). [`../../analysis/figS2`](../../analysis/figS2) remakes every CSV here from them and
compares it with this folder: `python ../../reproduce.py analysis figS2`, or `python make_figS2_data.py` in that
folder and then `python ../../analysis/check.py figS2` (about 6 min). Each value is computed in double precision over the 1000
circuits of its condition and kept in single precision.
