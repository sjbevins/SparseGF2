# Extending SparseGF2 to Other Geometries and Circuit Constructions

Paper 1 (`arXiv:2611.31224`) studies monitored random Clifford circuits on degree-4 Watts-Strogatz graphs `W(n, β)`.
In SparseGF2, **the core simulator does not hard-code Watts-Strogatz**: every graph is just an `(m, 2)` array of integer
edges `(a, b)` with `0 ≤ a, b < n` (normalized by `graphs.from_edges` so `a < b`, sorted, without duplicates or
self-loops). You can swap in a 1D nearest-neighbor brickwork, an all-to-all circuit, a 2D torus, a random expander, or
any custom graph from a file or NetworkX.

## Prerequisites

From the root of your `SparseGF2` checkout (with your virtual environment activated):

```sh
python -m pip install -e ".[test]"     # installs SparseGF2 (plus pytest, stim, and networkx)
cd papers/SmallWorldMIPT
python -m pip install -r requirements.txt
```

(`networkx` is optional: it is included in `.[test]`, or install it standalone with `pip install networkx` if you want
Option B below. Replace `python -m pip` with `uv pip` if your environment uses `uv`.)

## Which interface should you use?

| Tool | Best for | Graph support |
|---|---|---|
| `sparsegf2.mipt.MonitoredCircuit` (Python) | Custom geometries, brickwork, all-to-all, power-law weights, imported graphs, erasure probes | **Any graph or list of graphs** |
| `sparsegf2 ensemble spec.json` (CLI / MCP) | Resumable, chunked campaigns from a JSON spec | Built-in families + `{"family": "file", "path": ...}` under `"graph"` |
| `sparsegf2 study` (JSON config) | Reproducing or varying Paper 1's Watts-Strogatz survey (`ws-range2-vertex-major/2`) | Watts-Strogatz `k = 4` only |

## Run the 5-geometry demo in one command

```sh
cd papers/SmallWorldMIPT
python examples/custom_geometries.py
```

Or run `python reproduce.py custom-demo`, which writes to `replicated/custom_geometries/` and registers the output inside
the `index.html` **Replicated Results** tab. For custom parameters, run
`python examples/custom_geometries.py --n 64 --graphs 24 --layers 48 --p 0.12 --out replicated/custom_geometries` and
then `python reproduce.py organize`. It compares:

1. **1D nearest-neighbor brickwork** (`cycle` + `schedule="matching"`)
2. **Watts-Strogatz `β = 0.1`** (`watts_strogatz` + `schedule="random_edges"`)
3. **Watts-Strogatz `β = 1.0`** (`watts_strogatz` + `schedule="random_edges"`)
4. **All-to-all random circuit** (`complete` + `schedule="random_edges"`)
5. **Custom imported graph** (a 2D torus constructed from raw pairs, saved via `graphs.save`, reloaded via `graphs.load`)

Outputs land in `replicated/custom_geometries/`: `summary.csv`, `geometry_comparison.png`, `custom_graph.npz`,
`custom_graph.json`, and `geometry_comparison.json`.

---

## Recipe 1: 1D nearest-neighbor brickwork

On an even ring (`graphs.cycle(n)`) or open chain (`graphs.path(n)`), `schedule="matching"` colors the edges into even
and odd bonds and alternates them each layer:

```python
from sparsegf2 import graphs, mipt

n = 32
spec = mipt.MonitoredCircuit(
    num_system=n,
    edges=graphs.cycle(n),        # use graphs.path(n) for open boundaries
    layers=64,
    measurement_rate=0.16,
    schedule="matching",          # alternates even and odd bonds (brickwork)
    reference="purification",     # Bell-pair every system qubit with a reference
    checkpoints=[32, 64],
    probes=[
        mipt.code_dimension(),
        mipt.logical_sites(),     # exposed single qubits (ell)
        mipt.contiguous_distance(),
        mipt.erasure_first_failure(samples=200),
        mipt.uncorrectable_region_counts(max_size=2),
    ],
)
res = spec.run(trajectories=200, seed=1)
k = res.values["code_dimension"][:, -1]
alive = k > 0
print("q+ =", alive.mean(), "rate | k>0 =", k[alive].mean() / n)
```

For the entanglement measurement-induced transition (`-I_3`) on a 1D brickwork, use `reference="none"` and
`probes=[mipt.half_cut_entropy(), mipt.tripartite_information()]` (see `../../examples/transition_scan.py`).

## Recipe 2: All-to-all and power-law long-range circuits

Pass `graphs.complete(n)` with `schedule="random_edges"`. Add `edge_weights=graphs.power_law_weights(...)` to reproduce
power-law circuits where pair distance `r` is chosen proportional to `r^(-α)`:

```python
from sparsegf2 import graphs, mipt

n = 32
edges = graphs.complete(n)

# Uniform all-to-all: n/2 random pairs per layer
all_to_all = mipt.MonitoredCircuit(
    num_system=n,
    edges=edges,
    layers=64,
    measurement_rate=0.25,
    schedule="random_edges",
    gates_per_layer=n // 2,
    reference="purification",
    probes=[mipt.code_dimension(), mipt.erasure_first_failure(samples=100)],
)

# Power-law long-range (probability proportional to r^-alpha on the ring)
long_range = mipt.MonitoredCircuit(
    num_system=n,
    edges=edges,
    edge_weights=graphs.power_law_weights(edges, n, alpha=2.0, periodic=True),
    layers=64,
    measurement_rate=0.20,
    schedule="random_edges",
    reference="purification",
    probes=[mipt.code_dimension()],
)

res_all = all_to_all.run(trajectories=64, seed=1)
res_lr = long_range.run(trajectories=64, seed=1)
print("all-to-all mean k:", res_all.values["code_dimension"][:, -1].mean())
print("power-law mean k:", res_lr.values["code_dimension"][:, -1].mean())
```

## Recipe 3: Other built-in graph families

| Function | Description | Typical schedule |
|---|---|---|
| `graphs.lattice_2d(rows, cols, periodic=True)` | 2D square lattice or torus (`n = rows * cols`) | `"matching"` or `"random_edges"` |
| `graphs.newman_watts(n, k, p, seed=...)` | Ring plus added shortcuts (no ring edges deleted) | `"random_edges"` |
| `graphs.random_regular(n, d, seed=...)` | Uniform simple `d`-regular expander graph | `"random_edges"` or `"matching"` |
| `graphs.erdos_renyi(n, p, seed=...)` | Independent edges with probability `p` | `"random_edges"` |
| `graphs.watts_strogatz(n, k, beta, seed=...)` | Watts-Strogatz for any even `k` (`2 ≤ k < n`) | `"random_edges"` |

## Recipe 4: Importing your own custom graph

### Option A: From Python edge pairs, CSV, or an adjacency matrix

```python
import numpy as np
from sparsegf2 import graphs, mipt

# Any iterable of (u, v) pairs with 0 <= u, v < n (oriented u < v, deduplicated, sorted)
edges = graphs.from_edges([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], num_nodes=4)

# From an adjacency matrix A (n x n symmetric binary array)
# u, v = np.nonzero(np.triu(A, k=1))
# edges = graphs.from_edges(np.stack([u, v], axis=1), num_nodes=A.shape[0])

# Inspect spectral gap lambda_2, shortest-path length, clustering, and degrees
print(graphs.stats(edges, 4))
```

### Option B: From NetworkX

Requires `networkx` (installed via `pip install -e ".[test]"` or `pip install networkx`):

```python
import networkx as nx
from sparsegf2 import graphs

G = nx.petersen_graph()
G = nx.convert_node_labels_to_integers(G)  # SparseGF2 requires node labels 0..n-1
edges = graphs.from_networkx(G)
```

### Option C: Save once and load in Python or a JSON ensemble spec

`graphs.save(path, graphs_, num_nodes, weights=None)` accepts one edge array or a list of graphs (a disordered
ensemble), with optional per-edge weights via `weights=...` (not `edge_weights=`):

```python
from sparsegf2 import graphs, mipt

# Save as .npz (compact, fast) or .json (human-readable)
graphs.save("my_graph.npz", edges, num_nodes=4)
n, loaded_graphs, loaded_weights = graphs.load("my_graph.npz")

# For a single graph, pass loaded_graphs[0] so `trajectories=64` runs 64 circuits on it.
# (Passing the 1-element list `loaded_graphs` needs `circuits_per_graph=64` instead.)
res = mipt.MonitoredCircuit(
    num_system=n,
    edges=loaded_graphs[0],
    layers=16,
    measurement_rate=0.15,
    schedule="random_edges",
    reference="purification",
    probes=[mipt.code_dimension(), mipt.logical_sites()],
).run(trajectories=64, seed=1)
print("mean k:", res.values["code_dimension"][:, -1].mean())
```

To run that exact saved 4-node graph from the CLI:

```sh
sparsegf2 ensemble spec.json --trajectories 200 --seed 1 --output-dir runs/custom
```

where `spec.json` is (note `"graph"`, `"kind"`, and that relative file paths resolve against your **current working
directory**, not the directory containing `spec.json`):

```json
{
  "num_system": 4,
  "graph": {"family": "file", "path": "my_graph.npz"},
  "layers": 16,
  "measurement_rate": 0.15,
  "schedule": "random_edges",
  "reference": "purification",
  "checkpoints": [8, 16],
  "probes": [
    {"kind": "code_dimension"},
    {"kind": "logical_sites"},
    {"kind": "erasure_first_failure", "samples": 200}
  ]
}
```

Alternatively, wrap the run options in one self-contained file: `{"spec": { ... }, "trajectories": 200, "seed": 1}`.

### Choosing a schedule for an arbitrary graph

- **`"matching"`**: decomposes edges into vertex-disjoint matchings (`graphs.edge_coloring`) and applies one matching
  per layer. Exact even/odd brickwork on an even ring or open path.
- **`"random_edges"`**: draws `gates_per_layer` (default `n // 2`) edges per layer with replacement, uniformly or with
  `edge_weights`. This is the Paper 1 schedule.
- **`"all_edges"`**: applies one random two-qubit Clifford on every edge of the graph each layer, in edge order.

### Geometry-correlated erasures on your custom graph

Add `mipt.correlated_erasure(couplings=[0.0, 1.0], sizes=[1, 2, 3])` to `probes` to draw `m`-qubit erasures weighted by
`exp(-J * b_G(A))`, where `b_G(A)` is the number of graph edges crossing the boundary of `A` (`J = 0` recovers uniform
fixed-size `m`-qubit erasures; weight by `Bin(n, e)` for i.i.d. `P_f(e)`). See [`../../docs/observables/correlated-erasure.md`](../../docs/observables/correlated-erasure.md) and
[`../../examples/correlated_erasure.py`](../../examples/correlated_erasure.py).
