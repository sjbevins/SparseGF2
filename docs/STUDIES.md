# Studies: `sparsegf2 study`

A **study** is one JSON config. It says which monitored circuits to simulate (sizes, graph ensembles, measurement
rates, depth), what to record, and, optionally, which figures and analyses to make. `sparsegf2 study` plans the
work, simulates it into a data folder, resumes after an interruption, grows when the config grows, and checks the
stored trajectories by rerunning them. The same config on any machine gives the same trajectories bit for bit.

This is the second way to run ensembles at scale. [`sparsegf2 sweep`](SWEEPS.md) (the older path) is a spec of
conditions with a fixed set of probes and still works, and still reads and grows its own folders. A study differs in
what it records (first passages of k, change points of the contiguous distance, N_log, first touches, site
information and the records at given depths), in how it samples graphs (a mixture design as well as direct
sampling), in being resumable at the granularity of a chunk of trajectories, and in the digest that says two data
folders hold the same numbers (below).

Contents: [a first study](#a-first-study) · [the config](#the-config) · [records](#record-what-is-stored) ·
[commands](#commands) · [resume, grow, extend, rerecord](#resume-grow-extend-rerecord) ·
[verify, adopt and the digests](#verify-engines-and-digests) · [adopting an existing folder](#adopting-an-existing-ws-survey1-folder) ·
[reading the data](#reading-the-data) · [the data folder](#the-data-folder).

The tables of the plot and analysis options are generated from the code and live in
[STUDY_OPTIONS.md](STUDY_OPTIONS.md).

## A first study

On the command line:

```bash
sparsegf2 study new demo --data runs/demo   # writes demo.json (a starter config), checked
sparsegf2 study check demo.json             # every problem at once, nothing read or written
sparsegf2 study plan demo.json --estimate   # what will be simulated, and how long it will take
sparsegf2 study run demo.json --threads 16  # simulate; run again to resume or grow
sparsegf2 study status demo.json --json
sparsegf2 study verify demo.json --samples 20
```

The same, from Python, on a study small enough to run in seconds. `study(...)` below runs a command in-process and
returns its exit code and what it printed:

```python
import contextlib
import io
import json
from pathlib import Path

from sparsegf2.cli import main


def study(*args):
    """Run `sparsegf2 study ARGS...`: (exit code, what it printed on stdout)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(["study", *map(str, args)])
    return code, out.getvalue()


config = {
    "study": "demo",
    "location": {"data": "runs/demo"},
    "betas": {"list": ["0", "0.3"]},  # betas and rates are decimal strings
    "sampling": {"mode": "direct", "graphs_per_beta": 4},
    "sizes": [16],
    "rates": {"list": ["0.05", "0.3"]},
    "depth": 16,
    "record": ["k", "d_cont"],
    "run": {"threads": 2},
}
Path("demo.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

code, _ = study("check", "demo.json")
assert code == 0
code, text = study("plan", "demo.json", "--json")
plan = json.loads(text)
assert plan["summary"]["by_work"]["new"] == 4  # 2 betas x 2 rates, nothing stored yet
code, text = study("run", "demo.json", "--json")
done = json.loads(text)
assert code == 0 and done["trajectories"] == 16  # 4 conditions x 4 graphs
code, text = study("status", "demo.json", "--json")
assert json.loads(text)["done"] == 4
code, text = study("verify", "demo.json", "--samples", 5, "--json")
assert code == 0 and json.loads(text)["identical"]
```

> **In a script**, put the calls under `if __name__ == "__main__":`. `run` simulates in a separate process, which
> Windows and macOS start by importing the main module again; without the guard that import runs your script a
> second time and fails with "An attempt has been made to start a new process before the current process has
> finished its bootstrapping phase". The command line needs nothing.

What is on disk after the run is described under [the data folder](#the-data-folder). Everything is reproducible
from the config: the data folder can be deleted and remade.

## The config

One JSON object. Relative paths in it resolve against the folder that holds the config, wherever the command runs.
`check` and `plan` validate the whole file first and list every problem at once; an unknown key is an error with
the closest valid name (`"rate"` gets `did you mean "rates"?`), so a misspelling never falls back to a default
silently. `sparsegf2 study config demo.json` prints the config with every default filled in, `sparsegf2 study schema`
a JSON Schema of it (for an editor), `sparsegf2 study options [KIND]` the plot and analysis options.

**Rates and betas are decimal strings** (`"0.25"`, not `0.25`): they stay exact, and every condition has an exact
name.

| key | meaning |
|---|---|
| `study` (required) | the study's name, a folder name: letters, digits, `_`, `-`, `.` |
| `location` | `data`: where trajectories and `resolved/` live (default `../../runs/<study>` relative to the config; set it); `figures`: default `<data>/figures` |
| `graphs` | `law` (`"ws-range2-vertex-major/2"`, the only one) and `k` (`4`, the only one): the Watts-Strogatz ring with two neighbors on each side |
| `betas` (required) | `{"list": [...]}` or `{"theta_grid": {"count": J, "indices": [...]}}` |
| `sampling` | how graphs are drawn: `direct` (default) or `mixture` |
| `sizes` (required) | the system sizes n, even and at least 8: `[16, 32, 64]` |
| `rates` (required) | the measurement rates p: a rate set (below) |
| `depth` | the maximum circuit depth T: a scaling, a number of layers, or a table per beta and size |
| `circuit` | the circuit: schedule, gates per layer, circuits per graph, stop rules |
| `record` | what is stored (next section) |
| `seeds` | master seeds of the graphs, the gates and the measurement masks |
| `run` | `threads` (`"auto"`, `"all"` or a number) and `chunk` (trajectories per simulation call, default 512) |
| `plots`, `analyses`, `graph_analyses` | figures and analyses, optional: [STUDY_OPTIONS.md](STUDY_OPTIONS.md) |
| `same_circuits_as` | the data folder of another study whose circuits these are (below) |

### Betas, graphs and sampling

`{"theta_grid": {"count": 30}}` takes beta_j = sin²(π j / (2 (J − 1))), j = 0..J−1, uniform in θ = arcsin √β
(equal steps in θ are equally distinguishable for the number of rewiring attempts, Bin(2n, β)); `"indices": [0, 29]`
takes only some grid points. `plan` turns the grid into decimal strings once and stores them in `resolved/`; the
stored strings are authoritative from then on.

`{"mode": "direct", "graphs_per_beta": 1000}` draws, at each beta, graphs from P(n, β) itself (rewiring attempts
m ~ Bin(2n, β), then the vertex-major rewiring). `graphs_per_beta` is a number or an object per size,
`{"64": 500, "256": 1000}`. Graphs are drawn once per (n, beta) and cached in `<data>/graphs/`; `run` draws what its
work needs before it simulates, in worker processes when the work is large.

`{"mode": "mixture", ...}` stores graphs by their number m of rewiring attempts: the betas are anchors, a graph
drawn at beta has m ~ Bin(2n, β) and, given m, a law Q(n, m) that does not depend on beta, so
P(n, β) = Σ_m Bin(m; 2n, β) Q(n, m), and one fixed-m graph serves every beta. `plan` works out the allocation, the
quotas per m, the anchor graphs and the effective sample size and stores them in `resolved/mixture.json`.

| mixture key | default | meaning |
|---|---|---|
| `allocation` | `{"ess_target": 1000}` | the fewest graphs with effective sample size ≥ E at every beta of the scan; or `{"table": {"64": [N_0, ...]}}`, one count per anchor and size |
| `anchor_graphs` | `{"share": 0.2}` | `{"share": f}`: ⌈f N_j⌉ graphs at anchor j; `{"csv": path}` or `{"table": {...}}` |
| `coverage_tolerance` | `"1e-6"` | a target beta needs the strata whose left-out mass is at most this |
| `ess_check_points` | `5001` | betas of the effective-sample-size scan, uniform in θ |

### Rates

A rate set is one of `{"from": "0.05", "to": "0.70", "step": "0.005"}`, `{"list": ["0.1", "0.2"]}` or
`{"ranges": [{"from": ..., "to": ..., "step": ...}, ...]}` (a union; a rate in two ranges appears once), the same
at every (n, beta). Per (n, beta), in direct sampling: `{"table": {"default": <rate set>, "256": {"1": <rate set>}}}`
(a theta-grid point is named `"t1-4"` for t = 1/4), `{"window": {"centers": "file.csv", "half_width": "0.05", "step":
"0.005"}}` (the CSV has columns `n,beta,center`) and `{"bands": {"edges": "file.csv", "step": "0.005"}}` (columns
`n,beta,low,high`). Mixture designs take `{"coverage": {...}}`: windows per target beta, whose union over the betas
that hold a stratum m is that stratum's rates (`sparsegf2 study schema` lists its keys).

### Depth

`{"scaling": "log2n", "coefficient": 4}` gives T = ⌈4 log₂ n⌉; `scaling` is `const`, `log2n`, `sqrtn`, `n` (the
default, with coefficient 32) or `n2`. An integer is that many layers everywhere. A table,
`{"table": {"0": {"16": 64}}, "default": 32}`, gives a depth per beta (as `plan` names them) and size; `"default"`
covers what the table leaves out. A larger depth later extends only the trajectories not yet purified at the old
one; a smaller one needs no simulation.

### Circuit

| key | default | meaning |
|---|---|---|
| `picture` | `"purification"` | every system qubit Bell-paired with a reference (the only one) |
| `schedule` | `"random_edges"` | `random_edges` (gates on random graph edges), `matching`, `all_edges` |
| `gates_per_layer` | `"n/2"` | `"n/2"`, `"n"`, `"2n"` or a number (random_edges) |
| `periodic` | `true` | ring boundary |
| `random_orientation` | `false` | random gate orientation on each edge |
| `circuits_per_graph` | `1` | independent circuits on each graph |
| `stop_at_purification` | `true` | stop a trajectory once k = 0; nothing recorded changes after that |
| `stop_at_distance` | `null` | a stop rule (below) |

`stop_at_distance`: `{"at_least": 2, "not_before": H1}` stops each trajectory at the first layer t ≥ H1 by which
d_cont ≥ 2 has been seen, if it still holds a code (k > 0) there, and, as always, at its purification and at the
depth. Every trajectory is then followed over 0..H1 (so P(d_cont(T) ≥ 2) is exact up to H1) and on to its own first
good layer, and no further. `not_before` is a depth (a number, a scaling or a table). The rule needs `"d_cont"` in
`record`, uncapped or capped at c or more. It is part of each condition's identity: a stored condition keeps its
rule, and a config that gives it another one is refused. After a rule stop a row's later layers are unknown, and
readers refuse to use them. The records at given depths (below) cannot run under the rule.

### Seeds

`seeds` holds `graph`, `circuit` and `measurement` master seeds (integers). Graph g of (n, beta) is determined by
the graph seed, the trajectories by the circuit and measurement seeds; measurement masks are nested in the rate p.
A data folder refuses different seeds: give the config a new `location.data`.

### Switching parts off

An entry of `plots`, `analyses`, `graph_analyses` takes `"enabled": false`: it stays in the config and is still
checked, `plan` lists it as off. The same works inside lists:
`"sizes": [16, 32, {"n": 64, "enabled": false}]`, `"record": ["k", {"name": "d_cont", "enabled": false}]`, and a
rate range of `{"ranges": [...]}`. Switching something off only leaves it out of what the commands simulate; its
stored data stay where they are, and switching it on again simulates nothing already stored.

## `record`: what is stored

A list. Each entry is a name or an object `{"name": ..., ...}`. All of them are probes of the simulator: they read
the state and change no trajectory.

| entry | what it stores |
|---|---|
| `"k"` | k = S(R) as first passages (the first layer with k ≤ ℓ for every ℓ), from which k(t) is exact at every layer. Always included; it costs nothing |
| `"d_cont"` | the contiguous distance at every layer, as change points (the layer each run of equal values starts, and its value) |
| `{"name": "d_cont", "cap": c}` | min(d_cont, c) instead (c ≥ 2): it tells whether d_cont ≥ q for every q ≤ c, at about the cost of k alone at large n |
| `"N_log"` | N_log(t) = number of qubits i with I(i:R) > 0, at every layer (0 where k = 0). d_cont ≥ 2 exactly where k > 0 and N_log = 0 |
| `{"name": "site_information", "depths": [8, 16]}` | I(i:R) of every qubit (0, 1 or 2 bits) at the listed layers; `depths` is a list or `{"64": [...], "default": [...]}` per size |
| `"first_touch"` | for every qubit the first layer it took part in a gate or a measurement (−1: not by the row's last layer); gives N_bare(t) and the first time N_bare = 0 |

A capped d_cont is recorded for new conditions; a condition stored with the full distance keeps recording the full
distance, and one stored capped below what `record` asks is recorded again (`rerecord`, below).

### Records at given depths

Three more kinds are recorded only at the layers their `depths` name, each with its own checkpoints, so none of them
changes a trajectory. Every one needs `depths` (a list of layers, at most the condition's depth, or per size
`{"64": [...], "default": [...]}`; a key for a size the config does not run is unused, so a config shrinks by deleting
sizes). They are checked by `check`, run by `run`, compared by `verify` and covered by the
digests.

**`at_depths`**: d_cont and/or N_log at the listed layers only, instead of at every layer.

```json
{"name": "at_depths", "depths": [8, 16], "observables": ["d_cont", "N_log"], "cap": 2}
```

`observables` is a non-empty subset of `["d_cont", "N_log"]` (default `["d_cont"]`); `cap` (default `null`) caps
d_cont. The values are stored as `uint16` arrays of rows × layers. **Zero-extension convention:** where a row has no
code (k = 0) the value is 0, not NaN (`d0-zero-after-purification/1`, the engine's `zero_extension`). This differs
from the older per-layer script of the Watts-Strogatz studies (`sim_rd.py`), which stored NaN there; zero-extend old
values before comparing. k at those layers is read from the first passages, which every row stores.

**`erasure`**: at the listed layers, the erasure tolerance of the code of the state.

```json
{"name": "erasure", "depths": [8], "max_size": 2, "orderings": 100, "logical_sites": false, "snapshots": false}
```

For each layer: `counts`, the exact number of uncorrectable m-qubit regions for m = 1..`max_size` (every m-subset is
enumerated, so keep `max_size` small at large n); `hist`, over `orderings` random orderings of the qubits the
histogram of the size at which erasing in that order first fails (the orderings of a larger run begin with those of a
smaller one, so raising `orderings` extends a stored record); `hist_levels`, the same histogram after the first 10,
100, ... orderings. Options: `logical_sites` also stores N_log at those layers, `snapshots` the canonical tableau of
the joint state (uint64 words, large: n qubits and their references).

**`prefix_information`**: `{"name": "prefix_information", "depths": [8, 16]}` stores I(A:R) for A = the first a qubits
in label order, a = 0..n, at those layers (`int16`, rows × layers × (n + 1); −1 where k = 0). It is computed from the
entropy of A and of its complement, the latter read from a second pass of the same circuits with the system in
reverse order; `run` refuses a chunk whose two passes differ in k or first passages.

A layer a purified row was not stored at holds the values of a layer without a code (counts 0, every ordering failing
at n + 1, N_log 0, d_cont 0, information −1, no tableau); readers fill them in.

### Reusing the circuits of another study

`"same_circuits_as": "../first/runs/first"` states that this study's circuits are those of another study's data
folder (the same graphs, gates and measurement masks), for recording other observables of them. `plan` compares each
shared condition's identity and refuses a mismatch; `verify` also compares the graphs and the first passages of the
rows both folders hold and prints the report. Nothing is copied: the folders stay separate.

### Graph analyses

`graph_analyses` entries measure the graphs themselves. `{"name": "20_graph_measures", "kind": "graph_measures",
"measures": ["lambda_2", "shortcuts"]}` computes per graph the second Laplacian eigenvalue, the mean path length,
the transitivity, the attempted rewires and the shortcuts, for the circuits' own graphs (`"graphs_seed": null`) or
independent ones, into `<data>/analysis/<name>/` (`measures.json`, one `.npz` per (n, beta), a README). The options
are in [STUDY_OPTIONS.md](STUDY_OPTIONS.md). `status` reports whether it is made; it is run from Python
(`graph_measures.run(planner.make(config.load("demo.json")), entry)`), since `analyze` belongs to the plotting and
analysis layer, which is not part of this SparseGF2 yet.

## Commands

`sparsegf2 study COMMAND [config.json] ...`; the config defaults to `config.json` in the current folder.

| command | what it does |
|---|---|
| `new NAME [--like CONFIG] [--data PATH] [--out FILE] [--force]` | write a starter config (or the science keys of another config), checked, and say what to run |
| `check [config]` | validate; nothing is read or written. `--json`: `{ok, problems}`, or what the config asks for |
| `schema [--out FILE]` | a JSON Schema of the config |
| `options [KIND]` | every plot and analysis option with its default and meaning; kinds `heatmap`, `condition`, `curves`, `depth`, `onset`, `T_half`, `G_long`, `laplacian_spectrum`, `graph_measures` |
| `config [config]` | the config with every default filled in |
| `plan [config] [--estimate] [--threads N]` | compare the config with the data folder and list the work per condition (`new`, `rows`, `extend`, `rerecord`, `done`); store the resolved values in `resolved/`. Simulates nothing. `--estimate` times pilot trajectories and projects the run time |
| `run [config] [--threads N] [--sizes N ...]` | do what `plan` lists; every chunk of trajectories is stored as soon as it is done. `--sizes`: only these sizes |
| `status [config]` | what is stored, running (a live writer and its marker), and made |
| `verify [config] [--samples N] [--seed S] [--adopt]` | rerun stored trajectories from scratch and compare them bit for bit (below) |
| `digest DIR [--sample K]` | the canonical digests of a data folder: trajectories, conditions, the folder and its graphs (below) |
| `plot`, `analyze`, `all` | the plotting and analysis layer, not part of this SparseGF2 yet: they say so and exit with status 2 |

`--json` (on `new`, `check`, `plan`, `run`, `status`, `verify`, `digest`) prints one JSON object on stdout and nothing
else there (progress goes to stderr). `run --json` gives `{ok, status, study, data, engine, conditions,
trajectories, seconds, messages}`; `plan --json` gives `{ok, status, summary: {conditions, by_work,
trajectories_to_simulate, ...}, problems, data, estimate}`; `verify --json` gives `{ok, status, seed, trajectories,
conditions, records_compared, identical, mismatches, adopt, messages}`. A command that fails prints one object as
well, `{ok: false, status, error: {type, message}, messages}` (a config error adds its `problems`), and its text on
stderr; the exit status is the same as without `--json`.

**Exit status:** `0` done; `2` a config or data problem (the message says what to change: a config error, a missing
folder, a refused engine, another command writing the folder, a missing layer); `1` a mismatch (`verify` found a
trajectory that differs, or a chunk failed its audit) or an internal error; `130` stopped with Ctrl+C (everything
stored is kept; run again to continue).

One writer at a time: a `.lock` file in the data folder is held while `run` or `verify --adopt` writes, and a second
writer exits with status 2 saying who has it. `status` only reads; `plan` writes only what it resolved (`resolved/`,
with `estimate.json` after `--estimate`), never a trajectory, and takes no lock.

`--threads` overrides `run.threads`. With `"auto"`, `run` and `plan --estimate` time a short wave at the first
condition of each size from n = 2048 and use the fastest thread count (more threads than the memory system can feed
are slower at large n); below that every thread is used.

## Resume, grow, extend, rerecord

`run` is always the same command: it compares the config with the data folder and does the difference. Saved
trajectories never change.

| the config asks for | `plan` calls it | what `run` does |
|---|---|---|
| a condition (n, beta, p) with nothing stored | `new` | simulates every row over 0..T |
| more graphs, or more circuits per graph | `rows` | simulates only the missing rows |
| a larger depth T | `extend` | reruns the rows not purified at the old depth and stores the new layers only (the old ones are compared with the stored ones on the way; a row stopped by a stop rule is complete) |
| an observable the data lack (d_cont, or capped lower than asked; N_log or first touches; a site layer; an extra record) | `rerecord` | reruns every row of the condition and replaces it with one that records what the config asks and everything already stored |
| less than is stored (a smaller T, fewer rows, a shorter `record`) | `done` | nothing: the stored data cover it |

An interrupted run (Ctrl+C, a crash, a power cut) leaves complete chunks; the next `run` continues. A new size, beta
or rate is added by adding it to the config. Seeds, the picture, the circuit settings, a stop rule and a stored
condition's identity cannot change: `plan` names the field and `run` refuses; give the config a new `location.data`.
The identity's theta = arcsin √β is stored but not compared: it is derived from the exact β, and `math.asin` can round
its last digit differently on another operating system, where the folder still grows.

An extended or grown folder holds the same numbers as one run in one go. The example below grows a study (more graphs
and a deeper depth, so some rows extend), runs the final config from scratch into another folder, and compares the
two with the digest:

```python
from sparsegf2.study import digest

before = digest.digest_folder("runs/demo")["digest"]
config["sampling"]["graphs_per_beta"] = 6  # more graphs: new rows
config["depth"] = 32  # a deeper horizon: unpurified rows extend
Path("demo.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
code, text = study("plan", "demo.json", "--json")
work = json.loads(text)["summary"]["by_work"]
assert work["rows"] > 0 and work["new"] == 0
assert study("run", "demo.json")[0] == 0

fresh = {**config, "study": "oneshot", "location": {"data": "runs/oneshot"}}
Path("oneshot.json").write_text(json.dumps(fresh), encoding="utf-8")
assert study("run", "oneshot.json")[0] == 0
grown = digest.digest_folder("runs/demo")["digest"]
assert grown == digest.digest_folder("runs/oneshot")["digest"] != before
```

## Verify, engines and digests

**`verify`** reruns randomly chosen stored trajectories from scratch (`--samples N`, default 20; `--seed S` to repeat a
draw) and compares everything stored: first passages, final layers, stops, d_cont, N_log, first touches, I(i:R) at the
stored layers, the records at given depths, and the graphs themselves. Exit status 0 if every one is identical, 1
with the first differences named otherwise.

**Engine ids are provenance.** The first segment of a data folder records the engine that wrote it
(`resolved/study.json`): the SparseGF2 version, the fingerprint of the kernel sources, a hash of `mipt.py`,
`graphs.py` and of the source text of `simulate.build_circuit`, the Clifford tables, and the NumPy and llvmlite
versions, hashed to a 16-digit id; the git commit, Numba and Python versions are recorded beside it and are not part
of the id. A SparseGF2 with a different id may not add to the folder: `plan` prints a line saying so, and `run` refuses with status 2. Since the
id hashes the *source text* of `build_circuit`, a reformat of that function changes it without changing a trajectory.
So the id is not the criterion of equality.

**`verify --adopt`** is how a new engine takes over a folder: if at least 20 stored trajectories (and, when d_cont is
recorded, some with d_cont) are reproduced identically by this SparseGF2, the engine's record is appended to
`resolved/engines.json` with what was compared, and `run` continues the folder. No trajectory file is rewritten; a
mismatch adopts nothing. The criterion that two folders or two engines hold the same trajectories is the digest.

**Digests.** `sparsegf2 study digest DIR [--sample K] [--json]` prints a sha256 of every stored trajectory (K per
condition on request), of every condition, of the whole folder and of its graphs (per size and stratum, with K graph
digests on request), computed from what the reader returns: the digest
does not depend on how rows were split into chunks and segments, how many threads wrote them, the compression or the
engine id, and a row grown by extension digests the same as the row run to the final depth in one go. Equal digests
mean bit-for-bit equal trajectories of the same conditions. A folder written before a record kind existed digests as
before, byte for byte.

The encoding is version `sparsegf2.study.digest/1`. **`src/sparsegf2/study/digest.py` is the normative
specification** (its docstring is complete enough to reimplement the digest); in summary:

- A trajectory digest is the sha256 of a byte string made of length-prefixed UTF-8 strings (`uint32` length) and named
  arrays (the byte `A`, the name, numpy's little-endian dtype code, the number of dimensions as one byte (`uint8`),
  each dimension as an `int64`, then the elements in C order), little-endian throughout. It starts with the version
  string, then the identity (n, stratum key, p, graph g, circuit c), then the first passages (`int32[n + 1]`), the
  final layer and, with a stop rule, the stopped flag; then, for each record the folder holds, its arrays: d_cont's
  cap and change points, N_log's change points, the first touches, the diagnostic layers and I(i:R), and the extra
  records' settings (compact JSON with sorted keys, in canonical form: `at_depths` lists its observables as d_cont,
  N_log in whatever order the config gave them) and arrays.
- Change points are the layers where the value changes, from layer 0; segment boundaries are not change points; runs
  after the row's final layer are dropped (a stopped row's later values are unknown, a purified row's are 0).
- A condition digest is the sha256 of a label and the sorted 32-byte trajectory digests; the dataset digest is the
  same over the condition digests. The identity is inside every trajectory digest, so the order rows or conditions
  were stored in does not matter.
- A folder that holds d_cont, N_log or first touches in only some of the segments that must hold them is refused
  with a `ValueError` naming the condition, not digested without them.
- Graph digests sit beside these and change none of them. Per graph cache `graphs/n<nnnn>_<tag>.npz`, each graph's
  digest is `identity.edge_digest` (the sha256 of the bytes `SGF2EDGES1\0`, n as a `uint32`, then the canonical edge
  list, a < b and sorted, as `int32` pairs), and the stratum's graphs digest is the sha256 of the label
  `sparsegf2.study.digest/1 graphs`, n and the tag (as strings), the number of graphs as a `uint64`, then the graph
  digests in index order. `--json` lists them under `graphs`, keyed `n<nnnn>_<tag>`.

```python
result = digest.digest_folder("runs/demo", sample=1)  # what `sparsegf2 study digest runs/demo --sample 1 --json` prints
assert len(result["digest"]) == 64 and len(result["conditions"]) == 4
assert set(result["graphs"]) == {"n0016_b0", "n0016_b0.3"}  # the graphs of each (n, beta)
```

## Adopting an existing `ws-survey/1` folder

A data folder written by the survey framework this one was ported from (its `resolved/study.json` says
`"format": "ws-survey/1"`) is read as it is: the layout and the segment format are the same, and the same config
gives the same trajectories. To continue it, or to check it:

1. Write the config that made it (the science keys, the seeds and `location.data` pointing at the folder). `check`
   and `plan` compare it with the stored identities and name any field that differs.
2. `sparsegf2 study plan config.json` prints "engine ... is not this data folder's", and `run` refuses with "the data
   folder ... was made with engine ..." (status 2): the engine id differs, since it hashes this repository's source
   text. Nothing is wrong yet.
3. `sparsegf2 study verify config.json --samples 20 --adopt` reruns 20 or more stored trajectories with this SparseGF2
   and adopts it if all are identical. Use more samples (and a few seeds) for a folder you will extend.
4. `sparsegf2 study run config.json` now continues it: more graphs, a larger depth, another observable.
5. `sparsegf2 study digest DIR` records the digest of the folder, to compare it with a copy later.

A folder whose `verify` finds a mismatch should not be extended: keep working with the SparseGF2 that made it, or
start a new `location.data`.

## Reading the data

`sparsegf2.study.studydata` reads a study's stored trajectories without any plotting layer (numpy only):

```python
from sparsegf2.study import studydata

st = studydata.open("demo.json")
tr = st.trajectories(n=16, p="0.3", beta="0")  # one condition at the config's depth
assert tr.k.shape[1] == 33  # rows x (T + 1): k(t) at every layer
G, se = tr.good_fraction(q=2)  # G(T) = P(k(T) > 0 and d_cont(T) >= 2), with its standard error
```

`tr.k`, `tr.d` (d_cont, 0 where k = 0), `tr.alive`, `tr.first_passage(q)` (censored first-passage times: never average
them with their −1 entries; use the survival function or Kaplan-Meier, `studydata.km_quantiles`) and the other
quantities are documented in the module's docstring.

`studydata.open(config, data=DIR)` reads another data folder than the config's `location.data` (a copy, or the same
study regenerated elsewhere); opening reads no condition, so it is immediate however large the study. Three readers take
one condition straight from its stored change points, the config's rows in (graph, circuit) order, and also read rows a
stop rule ended early (`trajectories()` refuses them past their stop):

```python
fp = st.first_passage(n=16, p="0.3", q=2, beta="0")   # T_ex: the first layer with k > 0 and d_cont >= 2 (a FirstPassage)
tau = st.k_passage(n=16, p="0.3", level=1, beta="0")  # tau_1: the first layer with k <= 1, censored at the depth
rec = st.records_at(n=16, p="0.3", T=8, beta="0")     # k and every record taken at given depths, at layer 8 (or a list)
```

`sparsegf2.study.store.read(folder, ...)` gives the raw segments, merged row by row. Averages over graphs should give each graph equal weight (average the circuits of a
graph first) and take errors from the graph means; the module's functions do.

## The data folder

```
<data>/
  conditions/n<nnnn>_<stratum>_p<p>/    one folder per condition
      condition.json                    its identity: n, stratum, p, graph law, seeds, circuit settings, stop rule
      seg-t<from>-<to>-<part>.npz       one file per segment of rows over layers from..to
  graphs/n<nnnn>_<stratum>.npz          the cached graphs of (n, beta)
  resolved/                             what plan worked out: betas, rates, depths, conditions, mixture, study
      study.json                        format ws-survey/1, graphs, seeds, the circuit settings every condition
                                        shares (not the stop rule: that is per condition, in condition.json),
                                        the engine record
      engines.json                      the engines adopted by verify --adopt (when any)
  analysis/<name>/                      the analyses' outputs
  .lock                                 held by the running writer
```

A segment holds, per row (one trajectory, graph g and circuit c), the first passages, the final layer, and the
records as arrays (change points for d_cont and N_log); `src/sparsegf2/study/store.py` documents every array. The
trajectory's index in the random streams is `u = g * 2^32 + c`. A base segment (`from` = 0) holds new rows; an
extension continues rows not purified at its start layer.

## Notes

- One writer per data folder. To use several machines, give each its own `location.data` and compare digests.
- The sweep layer (`sparsegf2 sweep`, [SWEEPS.md](SWEEPS.md)) and a study use different folders and different seed
  rules; one does not read the other's data.
- Report numbers only from what the commands print or the files hold; do not re-derive them by hand.
