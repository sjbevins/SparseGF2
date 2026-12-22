# The analysis: from the simulation data to the plotted numbers

Each folder here turns the per-circuit records that SparseGF2 stores into exactly the CSVs a figure draws (the CSVs in
[`../figures`](../figures)). Each has a README (the definitions, which data, the estimators, resamples and their
seeds, and the rounding of every CSV) and `make_<figure>_data.py`, which writes the CSVs into `out/`.

```
python ../reproduce.py analysis figS6            # make figS6's CSVs from simulations/data and check them
python ../reproduce.py analysis figS6 --data DIR # from the datasets in DIR/<dataset>
```

or, by hand, `python figS6/make_figS6_data.py --data DIR` and then `python check.py figS6`. Every script takes
`--out DIR` (default: its folder's `out/`) and, if it reads simulation data, `--data DIR` (the datasets in
`DIR/<dataset>`, by default `../simulations/data`, where the configs in [`../simulations`](../simulations) write them)
and `--dataset NAME=DIR` (one dataset from another folder).

Two files serve every folder. [`check.py`](check.py) compares a folder's `out/` (or `--out DIR`) with the figure's
CSVs: a cell matches when its text is the figure's, or when both are numbers within half a unit of the figure's last
printed digit; it prints one line per CSV and exits 0 only when every one matches. Its tables list what the analysis
does not make (Fig. 2's layout CSVs and the color and marker columns of Figs. 2 and 4), and `--partial` checks a run
on some angles or sizes, comparing only the CSVs and rows it made. [`common.py`](common.py) holds the dataset table
(each dataset's configs in [`../simulations`](../simulations)), opening a dataset with SparseGF2's reader, the
command-line options, and the CSV writer and number formats.

Run on our data, every CSV of every figure comes out identical, character for character, to the figure's. The
scripts need numpy, SciPy (only for Fig. 2(c), Fig. S1, and the fits), and SparseGF2 (plus numba via SparseGF2;
`fss.py` also accepts `--numpy`), whose study reader (`sparsegf2.study.studydata`) reads the data. Linear algebra runs
on one thread (the scripts set it): a threaded eigensolver changes some means in the 13th digit. Note that
`reproduce.py analysis` does not forward per-script flags (`--workers`, `--sizes-c`, `--angles`, `--resamples`); run
the folder's script directly when splitting a long computation, and pass `--skip-fss` to `reproduce.py analysis` when
reusing an existing `analysis/fss/out/`.

| folder | figure | datasets | time (one core) |
|---|---|---|---|
| [fig1](fig1) | Fig. 1: (a) the graphs drawn, (c) the (T, p) plane at n = 256 | part1 (and Fig. 4's p_c) | 1 min |
| [fig2](fig2) | Fig. 2 | theta50, rate-distance, prefix-iar, iid-erasure; (c) graphs only | 1 min; (c) 20 h |
| [fig3](fig3) | Fig. 3 | fp-10k, fronts-100k, fp-large-n, leaky-n2048 | 5 min |
| [fss](fss) | the finite-size-scaling fit behind Figs. 4, S8, S9, and S10 | theta50, theta50-n512, n1024 | 2.2 h |
| [fig4](fig4) | Fig. 4 | the fit (`fss`), theta50 graphs | 4 min |
| [figS1](figS1) | Fig. S1: graph invariants | graphs only | 4 h (1 h on 6 workers) |
| [figS2](figS2) | Fig. S2 | part1, theta50, leaky-n2048 | 6 min |
| [figS3](figS3) | Fig. S3 | theta50, rate-distance | 5 min |
| [figS4](figS4) | Fig. S4 | theta50 | 1 min |
| [figS5](figS5) | Fig. S5 | prefix-iar, astar-large | 1 s |
| [figS6](figS6) | Fig. S6 | fp-10k, fp-large-n | 3 min |
| [figS7](figS7) | Fig. S7 | leaky-part2 (and its graphs) | 10 min |
| [figS8](figS8) | Fig. S8 | the fit (`fss`) | seconds |
| [figS9](figS9) | Fig. S9: loss landscapes | the fit (`fss`) | 30 min |
| [figS10](figS10) | Fig. S10 | the fit (`fss`) | seconds |

Order: `fss/fss.py all` before Figs. 4, S8, S9, and S10, and Fig. 4 before Fig. 1 (whose (c) marks Fig. 4's p_c at
beta = 1); `reproduce.py analysis` keeps it. The long computations split: Fig. 2(c) by size (`--sizes-c`), Fig. S1 by
size and over workers (`--sizes`, `--workers`), the fit by angle and resample (`--angles`, `--resamples`), each part
deterministic on its own.

One number is an input rather than computed here: the four bootstrap calibration factors of p_c and nu at the two ends
of Fig. 4 ([`fss/calibration.csv`](fss/calibration.csv)), from a separate injection-recovery study; `fss/README.md`
says how they were made.
