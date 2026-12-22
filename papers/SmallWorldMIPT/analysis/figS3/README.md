# Fig. S3 from the simulation data

`make_figS3_data.py` makes every CSV of [`figures/figS3`](../../figures/figS3) from two datasets, in 12-30 minutes
on one core (most of it reading theta50's 19,255 conditions at n = 96-256).

```
python make_figS3_data.py     # reads simulations/data/<dataset>, writes out/
python ../check.py figS3      # compares out/ with figures/figS3/, CSV by CSV
```

Options: `--data DIR` (the datasets in `DIR/<dataset>`), `--dataset NAME=DIR` (one dataset from another folder),
`--out DIR`, and `--panels a c` (only those panels). The datasets are made by `sparsegf2 study run <config>` in
[`simulations/`](../../simulations):

| dataset | config(s) | used for |
|---|---|---|
| theta50 | `purification-transition/theta50.json` | every panel: n = 96-256, all 50 θ_j, every rate it ran, every layer T = 1..16n |
| rate-distance | `supporting/rate-distance_lowp.json`, `supporting/rate-distance_n256.json` | (c): the rates p = 0.001-0.045, 0.075, and 0.125 at the five depths T(n), n = 96-256, every θ_j; and the rates of n = 256 at T = 64 at θ_0, θ_13, θ_18, θ_23, θ_49 |

Of rate-distance, (c) reads the low-rate config's conditions at n = 96-256 (n = 64 is not fitted, so it may be switched
off) and the n = 256 config's at θ_0, θ_13, θ_18, θ_23, and θ_49 only (below). Each condition records d_cont only at
its depths (`at_depths`); k there comes from the first passages.

## Definitions

- **θ**: β = sin²θ (top axis); θ_j = jπ/98, j = 0..49.
- **d_cont**: the length of the shortest exposed arc of consecutive qubits along the ring; ⟨d_cont | k > 0⟩, its mean
  over the circuits holding a code.
- **At r = 0.25**: where ⟨k | k > 0⟩/n falls through 0.25 as the rate p grows, ⟨d_cont | k > 0⟩ and its standard error,
  interpolated linearly between neighboring rates.
- **Depth families** T(n), to the nearest layer: 4, 8, and 16 log₂ n, n and 4n; at n = 256, T = 32, 64, 128, 256, and
  1024 (in the CSVs `4log2n`, `8log2n`, `16log2n`, `n`, `4n`).
- **α**: the slope of ln⟨d_cont | k > 0⟩ against ln n along a family; weighted least squares over n = 96-256, weights
  (⟨d_cont | k > 0⟩/se)².
- **α_T**: the same fit at one depth T for all sizes.
- **γ** = d ln⟨d_cont | k > 0⟩/d ln T: per size, the difference between layers round(T/1.25) and round(1.25 T) around
  the family's T(n), averaged over sizes.

## The CSVs

Per condition (n, θ_j, p), over its 1000 circuits (graphs g = 0..999, one circuit each), at layer T: the circuits
holding a code (k > 0), and the sums of k, d_cont, and d_cont² (d_cont = 0 where k = 0), from SparseGF2's
`derive.compute` on the stored change points. Then ⟨k | k > 0⟩/n, ⟨d_cont | k > 0⟩ = Σd/codes, and its standard error
√(max(Σd²/codes − mean², 0)/(codes − 1)). At r = 0.25: over the rates sorted, the first neighboring pair with
⟨k | k > 0⟩/n ≥ 0.25 at the lower rate and < 0.25 at the higher (both defined), the mean and its error interpolated
linearly in ⟨k | k > 0⟩/n; none if no pair. No resampling anywhere: every error is a fit error from these standard
errors.

Each CSV has one row per angle j = 0..49: `j`, `theta` (= jπ/98), `beta` (= sin²θ, numpy), then the panel's columns;
empty where there is no value. Floats are Python's shortest round-trip decimals of the rounded values below.

| CSV | contents |
|---|---|
| `a/figS3a.csv` | `alpha_T<T>`, `se_T<T>` at T = 32, 64, 128, 256, 1024: from theta50, ⟨d_cont \| k > 0⟩ at r = 0.25 at layer T of each n = 96-256 (rates of theta50 only), the weighted fit of ln⟨d_cont⟩ on ln n (weights (mean/se)²), its slope and the slope's standard error √(Cov₁₁), each rounded to 4 decimals. No value where at some size there is no crossing or the mean or its error is 0 (every code at d_cont = 1: at T = 32, θ_0-θ_6). |
| `b/figS3b.csv` | `gamma_<family>`: from the same crossings at every layer, γ_n = ln(d(T₊)/d(T₋))/ln(T₊/T₋), T₋ = round(T(n)/1.25), T₊ = round(1.25 T(n)), at each n where both are defined; their mean over sizes, rounded to 3 decimals. Given only where every size has a crossing with nonzero error at T(n) and α_T is defined at T(160) or T(192). |
| `c/figS3c.csv` | `alpha_<family>`, `se_<family>`: at the family's depth T(n) of each n = 96-256, each rate's ⟨k \| k > 0⟩/n, ⟨d_cont \| k > 0⟩/n and its error, each to 6 significant digits (as they were kept); the rates are theta50's, then rate-distance's where theta50 does not have the rate (rates where no circuit holds a code left out); the crossing as above on those rounded numbers; the fit of ln(n ⟨d_cont⟩/n) on ln n with weights (mean/se)²; slope and error rounded to 3 decimals. No value where some size has no crossing, or a zero error (at 4 log₂ n: θ_0-θ_7). rate-distance's n = 256, T = 64 conditions are used at θ_0, θ_13, θ_18, θ_23, θ_49 only, the angles at which these numbers were first read; its conditions at θ_10 (p = 0.1225) and θ_30 (p = 0.15, 0.1705) are not. |
