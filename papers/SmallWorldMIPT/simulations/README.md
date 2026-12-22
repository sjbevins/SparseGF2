# The simulations

Every simulation of the paper is one JSON config run by SparseGF2's study command, `sparsegf2 study`. The configs here
are the ones we ran, unchanged except that the data folder is relative (`../data/<dataset>`, resolved from the config
file's own folder, so every dataset lands in `simulations/data/<dataset>` wherever you run the command from), the thread
count is `"auto"`, and the master seeds and circuit settings are written out (they are SparseGF2's defaults, which is
what we ran with). Run one, and you get our trajectories bit for bit; change a parameter, and you get your own study of the same
ensemble.

## Running a config

From this folder (`papers/SmallWorldMIPT/simulations/`), after installing SparseGF2 and the paper dependencies (from the repository root: `python -m pip install -e ".[test]"`, then `python -m pip install -r papers/SmallWorldMIPT/requirements.txt`; replace `python -m pip` with `uv pip` if using `uv`):

```
sparsegf2 study check  coding-front/fp-10k.json              # read the config, report every problem, write nothing
sparsegf2 study plan   coding-front/fp-10k.json --estimate   # what will be simulated, and how long it will take here
sparsegf2 study run    coding-front/fp-10k.json              # simulate into simulations/data/fp-10k; run again to resume
sparsegf2 study status coding-front/fp-10k.json
sparsegf2 study verify coding-front/fp-10k.json --samples 20 # rerun 20 stored trajectories from scratch, compare
```

A run writes its trajectories into `simulations/data/<dataset>/` as it goes. Interrupt it at any time; the same command
resumes where it stopped. One dataset, part1, has two configs: run them in the order listed below, into the same
folder; the second adds the rates p = 0.61-0.95 at beta = 1.

To try it in seconds, shrink a config first: ask for a few graphs, and switch off every size but one. Switch a size
off rather than deleting it, so that the tables the config keeps per size still name a size of the config:

```json
"sizes": [64, {"n": 96, "enabled": false}, {"n": 128, "enabled": false}],
"sampling": {"mode": "direct", "graphs_per_beta": 3},
```

The trajectories you get are exactly ours for those sizes and graphs: graph g of a given (n, beta) and its circuit
depend only on the seeds and on (n, beta, p, g), not on how many other graphs or sizes the config asks for.

## Checking that the data reproduce

`check_data.py` runs a dataset's configs with one graph per condition, into a temporary folder, and compares the
trajectory of graph 0 of every condition with ours, bit for bit. It compares digests (SparseGF2's
`sparsegf2.study.digest`): `digests/<dataset>.json` (or `.json.gz` for the five largest datasets) holds the digest of graph 0 of every condition, made from the data
behind the paper. Full regeneration of all 13 datasets takes ~50 GB of disk space.

```
python check_data.py part1 prefix-iar    # these datasets; with no names, all 13
python check_data.py --graphs 3          # three graphs per condition (graph 0 is still the one compared)
python check_data.py --keep DIR          # run into DIR/<dataset> and keep the data
python check_data.py --data DIR          # compare the data in DIR/<dataset> (a full regeneration) instead of running
```

It prints one line per dataset (the conditions compared, whether all are identical, the time) and exits with 0 only if
every one is. A condition runs its single trajectory on one thread, so more threads do not make it faster; to use them,
check several datasets at once via `python ../reproduce.py check-data --parallel 4` (or in separate shells; note that
`reproduce.py check-data` regenerates graph 0 unless `--data DIR` is explicitly passed, whereas `reproduce.py analysis`
defaults `--data` to `simulations/data/`). On our machine all 13 took about 2.6-2.9 hours one after another (~50 minutes
with `--parallel 6`), most of it in fp-large-n (51 minutes, its n = 16384 and 32768), leaky-part2 (47 minutes), and
theta50 (39 minutes); each of the others took under 7 minutes.

Four datasets are not checked against our data everywhere, and each digest file says so. For astar-large and
iid-erasure we hold only an older file format, so their digests come from a one-graph run of the configs. Those of
prefix-iar and rate-distance come from copies regenerated from these configs (which give the figures' CSVs
identically), and those of the conditions these copies lack from a one-graph run (listed in the file under
`one_graph_run`).

## Reading a config

Take `supporting/part1.json`, the data of Fig. 1(c) (n = 256 on the ring and on fully rewired graphs):

```json
{
  "study": "part1",
  "location": {"data": "../data/part1"},
  "seeds": {"graph": 2026102017, "circuit": 2026102029, "measurement": 2026102039},
  "circuit": {"picture": "purification", "schedule": "random_edges", "gates_per_layer": "n/2", "periodic": true,
              "random_orientation": false, "stop_at_purification": true},
  "betas": {"list": ["0", "1"]},
  "sampling": {"mode": "direct", "graphs_per_beta": 1000},
  "sizes": [256],
  "rates": {"from": "0.01", "to": "0.60", "step": "0.01"},
  "depth": {"scaling": "n", "coefficient": 32},
  "record": ["k", "d_cont"],
  "run": {"threads": "auto", "chunk": 512}
}
```

| key | here | in the paper |
|---|---|---|
| `seeds` | three master seeds | every graph, gate, and measurement is drawn from pseudorandom streams fixed by these and by the indices of the condition (n, beta, p), the graph g, and the circuit c |
| `circuit` | gates on random bonds, n/2 per layer | the monitored circuit: each layer applies n/2 random two-qubit Clifford gates, each on a bond drawn uniformly from the graph, then measures each qubit with probability p; every qubit starts Bell-paired with a reference qubit ("purification"), and a circuit stops once it has purified (k = 0) |
| `betas` | `["0", "1"]` | the rewiring probability beta of the Watts-Strogatz graphs W(n, beta): 0 is the ring, 1 fully rewired. `{"theta_grid": {"count": 50}}` gives the 50 angles theta_j = j pi/98 of Fig. 4, with beta = sin^2 theta (named `"0"`, `"t1-49"`, ..., `"t48-49"`, `"1"`) |
| `sampling` | 1000 graphs | one circuit on each of 1000 graphs per (n, beta) |
| `sizes` | `[256]` | the number of qubits n |
| `rates` | 0.01 to 0.60 every 0.01 | the measurement rate p. A `table` gives other rates per size and beta (the fine grids near p_c in Fig. 4's data) |
| `depth` | 32n layers | the depth T: a number, a multiple of n, of log2 n, or a table per size and beta |
| `record` | k and d_cont | what is stored at every layer: k (the number of logical qubits, from the first layer at which k falls to each value), d_cont (the contiguous distance), and for other datasets N_log, first touches, site information |
| `run` | threads, chunk size | how the work is split; neither changes a trajectory |

Betas and rates are decimal strings (`"0.1779"`, not `0.1779`): a condition's identity, and so its random streams, is
made from the exact decimal. The complete reference of the config is SparseGF2's `docs/STUDIES.md`.

## The datasets

The table of runs of the Supplemental Material groups them as below.

| config | the paper's data |
|---|---|
| `purification-transition/theta50.json` | Fig. 4 and Figs. S8-S10 at n = 64-256 (also most points of Fig. 2(a), and the rates of Fig. S2 at n = 256 that part1 does not hold): the 50 angles, p in steps of 0.05 and of 0.005 near p_c, 1000 graphs, depth 16n |
| `purification-transition/theta50-n512.json` | the same at n = 512 |
| `purification-transition/n1024.json` | the same at n = 1024 |
| `coding-front/fp-10k.json` | Fig. 3(a), (b), (d) and Fig. S6: the encoding front on the ring and at beta = 1, n = 64-8192 |
| `coding-front/fronts-100k.json` | Fig. 3(a), (b), (d): 100,000 graphs at beta = 1, n = 512-4096 |
| `coding-front/fp-large-n.json` | Fig. 3(d) and Fig. S6: n = 16384 and 32768 |
| `supporting/part1.json`, then `supporting/part1_beta1_to_p0.95.json` | Fig. 1(c) and Fig. S2: n = 256, the ring and beta = 1 |
| `supporting/leaky-n2048.json` | Fig. 3(c) and Fig. S2: n = 2048 |
| `supporting/leaky-part2.json` | Fig. S7: the encoding time between the ends, n = 64-512 at the 50 angles, p = 0.01-0.10 |
| `supporting/rate-distance_lowp.json`, `rate-distance_n256.json`, `rate-distance_n512.json` | Fig. 2(a) and Fig. S3(c): the contiguous distance and code rate at given depths, at low rates for every angle (n = 64-256), at the seven angles of Fig. 2 (n = 256, T = 64), and on a grid at n = 512 |
| `supporting/prefix-iar.json` | Fig. 2(b) and Fig. S5: the information I(A:R) held by the first \|A\| qubits, n = 64-256, at depths 4, 8, 16, and 32 log2 n |
| `supporting/astar-large.json` | Fig. S5: the same at n = 384-4096 |
| `supporting/iid-erasure.json` | Fig. 2(d): erasure of every region of up to 4 qubits and 10^6 random orderings, n = 256, T = 64, seven rates on each end |

The last four record quantities only at the layers they name (`at_depths`, `prefix_information`, `erasure` in
`record`; SparseGF2's `docs/STUDIES.md`, "Records at given depths"). The three rate-distance configs write into one
data folder; their conditions do not overlap.
