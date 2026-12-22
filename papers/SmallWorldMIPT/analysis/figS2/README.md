# Fig. S2 from the simulation data

`make_figS2_data.py` makes every CSV of [`figures/figS2`](../../figures/figS2) from three datasets, in about 6 minutes
on one core ((a), (b), (e), and (f) read 192 conditions of 1000 circuits to 4096 layers; (c), (d), (g), and (h) read
362 conditions of 1000 circuits to 1000 layers).

```
python make_figS2_data.py     # reads simulations/data/<dataset>, writes out/
python ../check.py figS2      # compares out/ with figures/figS2/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder),
`--out DIR`, and `--panels a e` (only those panels). The datasets are made by `sparsegf2 study run <config>` in
[`simulations/`](../../simulations) (part1: `part1.json`, then `part1_beta1_to_p0.95.json`, into the same folder):

| dataset | config | used for |
|---|---|---|
| part1 | `supporting/part1.json` (β = 0) and `supporting/part1_beta1_to_p0.95.json` (β = 1) | (a), (b), (e), and (f): n = 256, p in steps of 0.01 |
| theta50 | `purification-transition/theta50.json` | (a), (b), (e), and (f): n = 256, the rates part1 does not hold (steps of 0.05, and of 0.005 near p_c) |
| leaky-n2048 | `supporting/leaky-n2048.json` | (c), (d), (g), and (h): n = 2048 |

Of the 75 rates at β = 0, 19 are theta50's (p = 0.135, 0.145, ..., 0.245, and 0.65, 0.70, ..., 0.95), and 26 of the
117 at β = 1 (p = 0.235, 0.245, ..., 0.485).

## Definitions

- **n**: number of qubits; **β**: the rewiring probability (β = 0 the ring, β = 1 fully rewired); **p**: the measurement
  rate; **T**: depth in layers. Each qubit starts in a Bell pair with its own qubit of the reference R; **k** = S(R),
  0 once the circuit purifies.
- **d_cont**: the contiguous distance, the fewest consecutive qubits (in the order of the original ring) that hold
  information about R. **⟨d_cont | k > 0⟩**: its mean over the circuits holding a code at T.
- **τ_enc**: a circuit's first layer T ≥ 1 with k > 0 and no exposed qubit (N_log = 0, so d_cont ≥ 2). A circuit that
  purifies before it encodes counts as not encoded. **Φ_n(T)** = P(τ_enc ≤ T), over all circuits.
- **Mask**: (b), (c), (d), (f), (g), and (h) are empty (gray and hatched in the figure) where fewer than 10% of the
  circuits hold a code (k > 0) at T.

## The CSVs

Every condition has 1000 circuits, one on each of graphs 0..999. Every CSV has one row per rate (`p`, ascending), then
one column per layer `1, 2, ..., T`; each value is computed in double precision, kept in single precision (float32), and
written in its shortest exact form (`str` of the float32); an empty cell is masked.

| CSV | contents |
|---|---|
| `a/figS2a.csv`, `e/figS2e.csv` | β = 0 and β = 1, n = 256, T = 1..4096: the code rate ⟨k⟩/n over all circuits. Rates: every rate 0.05 ≤ p ≤ 0.95 of part1 (β = 0: `part1.json`, to 0.60; β = 1: `part1_beta1_to_p0.95.json`) and of theta50 at n = 256; where both hold a rate, part1's is read (the same seeds: the same circuits). 75 rates at β = 0, 117 at β = 1. |
| `b/figS2b.csv`, `f/figS2f.csv` | the same conditions: ⟨d_cont \| k > 0⟩/n, its float32 divided by n; masked where the float32 share of circuits with k > 0 is below 0.1. |
| `c/figS2c.csv`, `g/figS2g.csv` | β = 0 and β = 1, n = 2048, T = 1..1000, leaky-n2048 at its 181 rates 0.05 ≤ p ≤ 0.95 (every 0.005): Φ_n(T); masked where the share with k > 0 is below 0.1. |
| `d/figS2d.csv`, `h/figS2h.csv` | the same conditions: Φ_n(1 − Φ_n), computed from the float32 Φ_n in float32; masked as (c), (g). |

The figure folder holds no style or layout CSV (the color scales and cell edges are set in `figS2_common.py`).
