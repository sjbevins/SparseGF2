# Fig. 1 from the graph sampler and the simulation data

`make_fig1_data.py` makes every CSV of [`figures/fig1`](../../figures/fig1) in about 1.5 minutes on one core ((a) under
a second; (c) reads 95 conditions of 1000 circuits to 4096 layers).

```
python make_fig1_data.py      # reads simulations/data/part1, writes out/
python ../check.py fig1       # compares out/ with figures/fig1/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset part1=DIR` (the dataset from another folder),
`--out DIR`, and `--panels a` (only that panel). The dataset is made by `sparsegf2 study run supporting/part1.json`,
then `supporting/part1_beta1_to_p0.95.json` into the same folder, in [`simulations/`](../../simulations):

| dataset | config | used for |
|---|---|---|
| (none) | the master graph seed 2026102017 of every config | (a) |
| part1 | `supporting/part1_beta1_to_p0.95.json` (β = 1, p = 0.01-0.95) | (c) |

Panel (b) is a schematic (the purification picture): it has no data and no CSV.

## Definitions

- **n**: number of qubits; **W(n, β)**: a Watts-Strogatz graph, the ring with each qubit bonded to its two nearest
  neighbors on each side (2n bonds), each bond rewired to a random qubit with probability β (β = 0 the ring, β = 1
  fully rewired); **p**: the measurement rate; **T**: depth in layers. Each qubit starts in a Bell pair with its own
  qubit of the reference R; **k** = S(R).
- **d_cont**: the contiguous distance, the fewest consecutive qubits (in the order of the original ring) that hold
  information about R; 0 once k = 0. **⟨d_cont | k > 0⟩**: its mean over the circuits holding a code at T.
- **τ_0**, **τ_1**: a circuit's first layer with k = 0, and with k ≤ 1. **τ_enc**: its first layer T ≥ 1 with
  d_cont ≥ 2 (a code with no exposed qubit).
- **med**: the median over all circuits, T_q = the first depth where F(T) = P(1 ≤ τ ≤ T) reaches q, linear within the
  layer; a circuit that has not reached the event by T = 4096 (or purified first, for τ_enc) counts as later. **T_enc**
  = med τ_enc (column `T_c`), its band T_25 to T_75.
- **p_c**: the critical rate at β = 1, Fig. 4's: the finite-size-scaling fit of med τ_1 on n = 64-1024 with 2000 graph
  resamples.

## The CSVs

| CSV | contents |
|---|---|
| `a/fig1a_edges.csv` | W(16, β) at β = 0, 0.1, 0.4, 1, each graph g drawn as the simulations draw it (`fastgraph.draw` with the β's `points.Point` and the master graph seed): g = 0 at β = 0 and 1; at β = 0.1 and 0.4 the first g whose draw attempts the expected number of rewirings, round(2nβ) = 3 and 13 (g = 8 and 0). `bond`: `rewired` for the bonds rewiring made, `ring` for the ring bonds kept. The sampler returns only the final graph, so the script replays its loop (`fastgraph.build`) with the same draws to record each new bond, and checks that the replay's graph is the sampler's. Edges (u < v) sorted, β by β. |
| `c/fig1c_map.csv` | part1, n = 256, β = 1, the 95 rates p = 0.01-0.95, layers T = 1..4096 (the circuits ran to 32n = 8192; the figure draws 16n): `alive`, the share of the 1000 circuits with k > 0, and `d_cont`, ⟨d_cont \| k > 0⟩ (empty where no circuit holds a code). Unrounded. |
| `c/fig1c_curves.csv` | per rate: `T_c`, `T_25`, `T_75` (med and quartiles of τ_enc), `tau0`, `tau1` (med τ_0, med τ_1), over the 1000 circuits to T = 4096; empty where the median is not reached by 4096. `T_c`, `T_25`, `T_75` are also emptied from the first rate where T_enc ≥ med τ_0 (p = 0.38) on: T_enc and its band end at the last rate with T_enc < med τ_0 (p = 0.37). Unrounded. |
| `c/fig1c_tau1_edge.csv` | where med τ_1 meets the frame's right edge T = 4096: P(τ_1 ≤ 4096) crosses 1/2 once between neighboring rates (`p_below`, `p_above`, with those shares `F_below`, `F_above`), `p` linear in p between them. `p` rounded to 5 decimals, the two rates and shares to 4. |
| `c/fig1c_pc.csv` | not computed here: Fig. 4's p_c at β = 1, the row j = 49 of `fig4a_pc.csv` (`p_c`, `p_c_q16`, `p_c_q84`), read from `../fig4/out/a/` if Fig. 4's analysis has run, else from `figures/fig4/a/`. `p_c` is the drawn line, that value rounded to 4 decimals; `p_c_fit`, `q16`, `q84` as Fig. 4's. |

The drawing choices of (a) (positions on the circle, bond shapes, colors) and the coordinates of the schematic (b) are
in the figure's plot scripts, not in CSVs.
