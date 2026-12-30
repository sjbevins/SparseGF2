# Small-world networks yield tunable quantum codes at short circuit depth

Samuel Bevins and Gregory Bentsen, Department of Physics, William & Mary ([arXiv:2611.31224](https://arxiv.org/abs/2611.31224)).

This folder reproduces the paper: every figure of the Letter (Figs. 1-4) and of its Supplemental Material (Figs.
S1-S10). Every simulation in the paper was run with SparseGF2, the simulator in this repository, and can be
regenerated bit for bit from its recorded seeds.

> **Interactive walkthrough:** View it online at
> [sjbevins.github.io/SparseGF2/papers/SmallWorldMIPT/](https://sjbevins.github.io/SparseGF2/papers/SmallWorldMIPT/),
> open [`index.html`](index.html) directly in a browser (works offline), or run
> `python reproduce.py serve` to browse the single-page walkthrough of `arXiv:2611.31224`, replication steps,
> figure and CSV index, local verification log, and geometry recipes.

## Quick start

```sh
# From the root of your SparseGF2 checkout (virtual environment activated):
python -m pip install -e ".[test]"             # installs SparseGF2 (plus stim, pytest, networkx)
cd papers/SmallWorldMIPT
python -m pip install -r requirements.txt      # exact pinned numpy, matplotlib, scipy, pymupdf
python reproduce.py check                      # redraw all 14 figures & compare pixel by pixel
python reproduce.py serve                      # open the interactive walkthrough and reference
```

(Replace `python -m pip` with `uv pip` if your environment uses `uv`.)

Useful commands:

```sh
python reproduce.py list                       # list all 14 figures
python reproduce.py figures fig2 figS6         # redraw only selected figures
python reproduce.py check-data --parallel 4    # verify graph 0 of all 13 datasets bit for bit against digests
python reproduce.py analysis figS6 --data DIR  # remake a figure's CSVs from DIR/<dataset> and check them
python reproduce.py custom-demo                # run the 5-geometry extension demo into replicated/custom_geometries/
python reproduce.py organize                   # refresh replicated/manifest.{json,js} and replicated/INDEX.md
```

Every `reproduce.py` verification command updates `replicated/` (gitignored) with receipts, `manifest.{json,js}`,
`INDEX.md`, and `custom_geometries/` (the figures and analysis CSVs themselves remain in `figures/<name>/` and
`analysis/<name>/out/`). Open `replicated/INDEX.md` or the **Local Verification Log** section of `index.html` to browse all
outputs together.

## What is here

```text
papers/SmallWorldMIPT/
  index.html          single-page walkthrough, replication guide, figure index, and verification log
  README.md           this file
  GEOMETRY_GUIDE.md   runnable guide for brickwork, all-to-all, 2D lattices, and custom imported graphs
  reproduce.py        one entry point: list, figures, check, check-data, analysis, custom-demo, organize, serve
  requirements.txt    exact Python package versions the figures were made with
  portal/             offline HTML app CSS/JS, web previews, and catalog builder (build_catalog.py)
  examples/           custom_geometries.py (5-geometry side-by-side comparison with .npz/.json graph import)
  figures/            one folder per figure (CSV data, panel scripts, make_<fig>.py, checks.json)
  paper_figures/      the figures exactly as they appear in the paper, for `check`
  simulations/        the 16 SparseGF2 configs (13 datasets), canonical digests, check_data.py (data/ gitignored)
  analysis/           scripts turning per-circuit records into every panel CSV, plus analysis/check.py (*/out/ gitignored)
  replicated/         (generated locally, gitignored) manifest, INDEX.md, check receipts, custom-demo outputs
```

Every figure folder has the same shape. Take `figures/figS6/`:

```text
figures/figS6/
  README.md           what each panel plots, the definitions, the CSV columns, the data behind them
  make_figS6.py       draws the whole figure: python make_figS6.py -> figS6.pdf, .png, .svg
  figS6_common.py     the canvas, style, colors, and saving that its panels share
  a/  b/  c/          one folder per panel: its plotted numbers (CSV) and plot_figS6a.py, which draws that panel
  checks.json         how the folder was checked against the paper's figure
```

A panel's CSV holds exactly the numbers drawn in the paper: points, error bars, fitted curves, and color maps. Open
it in any spreadsheet, inspect it in `index.html`, or read it with `numpy.genfromtxt(path, delimiter=",", names=True)`.

## The figures

| figure | shows |
|---|---|
| [fig1](figures/fig1) | Tunable small-world monitored circuits: Watts-Strogatz graphs, the monitored circuit, and the phase diagram at n = 256 on fully rewired graphs |
| [fig2](figures/fig2) | Small-world code properties: the rate-distance trade-off, the information held by a region and its domain walls, the tension difference D(beta, 0.1, n), and erasure |
| [fig3](figures/fig3) | The short-depth coding transition: encoding fronts, their collapse, exposed qubits, and the encoding time against n |
| [fig4](figures/fig4) | The purification transition from the ring to fully rewired graphs: p_c, nu, and z against the rewiring, and the finite-size-scaling collapses |
| [figS1](figures/figS1) | Graph invariants of the simulated graphs against the rewiring angle |
| [figS2](figures/figS2) | The ring and fully rewired graphs on the plane of depth and measurement rate |
| [figS3](figures/figS3) | The exponent of the mean contiguous distance against the rewiring angle |
| [figS4](figures/figS4) | The mean contiguous distance against depth at the code rate r = 0.25 |
| [figS5](figures/figS5) | The decoupling size A* at p ≃ p_c/2 |
| [figS6](figures/figS6) | The encoding time against size at p ≃ p_c/2 |
| [figS7](figures/figS7) | The encoding time between the ends |
| [figS8](figures/figS8) | The finite-size-scaling fits at seven rewiring angles |
| [figS9](figures/figS9) | Loss landscapes of those fits |
| [figS10](figures/figS10) | The finite-size-scaling fit at each of the 50 angles: p_c, nu, and z |

## From the simulations to the figures

The reproduction has three levels, each one step further back:

1. **Figures from their plotted numbers**: `reproduce.py figures` and `reproduce.py check`.
2. **Simulation data from the seeds**: [`simulations/`](simulations) holds the 16 SparseGF2 configs we ran, for the 13
   datasets behind the figures, and a walkthrough of every parameter. Run one with `sparsegf2 study run`, or shrink it
   to a few graphs to try it in seconds; change any parameter to run your own study of the same ensemble. Run from
   these configs in a fresh environment, every trajectory we compared equaled our data bit for bit.
   `python reproduce.py check-data --parallel 4` (or `python simulations/check_data.py`) runs every config with one
   graph per condition and compares graph 0 of every condition with ours (~2.6 hours sequentially, ~50 minutes in
   parallel; [`simulations/README.md`](simulations/README.md)).
3. **Plotted numbers from the simulation data**: [`analysis/`](analysis) turns the per-circuit records into each
   panel's CSV, one folder per figure, reading the data with SparseGF2's study reader: `reproduce.py analysis`, or each
   folder's `make_<figure>_data.py` and then `python analysis/check.py <figure>`. Run on our data, every CSV of every
   figure comes out identical to the figure's, character for character. Most figures take minutes; the finite-size-scaling
   fit behind Figs. 4 and S8-S10 about 2 hours, and the graph computations of Fig. 2(c) and Fig. S1 hours
   ([`analysis/README.md`](analysis/README.md) has the times and how to split them).

## Studying other geometries and circuits

Want to simulate a 1D nearest-neighbor brickwork, an all-to-all circuit, a power-law long-range model, a 2D torus, or
your own imported graph? Read [`GEOMETRY_GUIDE.md`](GEOMETRY_GUIDE.md) and run `python examples/custom_geometries.py`
(or `python reproduce.py custom-demo`).

Every graph, gate, and measurement is drawn from pseudorandom streams fixed by three master seeds, 2026102017 for the
graphs, 2026102029 for the gates, and 2026102039 for the measurements, and by the indices of its condition
(n, beta, p), graph, and circuit.
