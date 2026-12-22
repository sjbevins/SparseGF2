# Fig. S1 from the graphs

`make_figS1_data.py` makes every CSV of [`figures/figS1`](../../figures/figS1) from the graphs the simulations ran on,
in about 1 h on 6 cores (4 h on one); it uses half the machine's cores unless told otherwise.

```
python make_figS1_data.py                 # redraws every graph from its seed, writes out/
python ../check.py figS1                  # compares out/ with figures/figS1/, CSV by CSV
```

No simulation data is read: graph g of (n, θ_j) is redrawn from the master graph seed with SparseGF2's graph generator
(`sparsegf2.study.fastgraph`, the law the simulations ran, `ws-range2-vertex-major/2`), just as a `sparsegf2 study run`
of the configs below draws it. Options: `--sizes 64 96` (only those sizes; each panel is relative to its own size's
ring, so a subset gives the same rows: check it with `python ../check.py figS1 --partial`), `--panels a b` (only those
panels), `--workers K` (the angles of each size spread over K processes, by default half the cores; the same numbers
for any K), and `--out DIR`.

It needs scipy as well, for the shortest paths, the ARPACK eigenvalue, and the triangular solve, as the figure's numbers
were made. numpy alone would not give the same last digits: its dense `eigvalsh` gives a λ₂ that differs from ARPACK's
in every graph we tried (by up to 2e-13 relative, at n = 64 and 256), so the means differ too.

| config (in [`simulations/`](../../simulations)) | sizes | graphs |
|---|---|---|
| `purification-transition/theta50.json` | n = 64, 96, 128, 160, 192, 224, 256 | g = 0..999 at each θ_j, j = 0..49 |
| `purification-transition/theta50-n512.json` | n = 512 | the same |
| `purification-transition/n1024.json` | n = 1024 | the same |

That makes 450,000 graphs. On one core, n = 64 takes 103 s, n = 96 135 s, n = 128 201 s, one angle of n = 512 54 s,
and one angle of n = 1024 144-229 s: about 4 h for the whole figure (n = 1024 alone about 3 h). With `--workers 6` it
took 61 min (n = 64-256 7 min, n = 512 9 min, n = 1024 45 min).

## Definitions

- **W(n, β)**: the ring of n qubits, each bonded to its two nearest neighbors on each side (2n bonds), with each bond
  {i, i+r} visited vertex by vertex and rewired with probability β to a qubit not then bonded to i.
- **θ**: the rewiring angle, β = sin²θ; the grid is θ_j = jπ/98, j = 0..49 (β = 0 to 1).
- **Laplacian**: the n × n matrix with the degrees on the diagonal and −1 for each bond; eigenvalues
  0 = λ₁ < λ₂ ≤ ... ≤ λ_n.
- (a) **L**: the mean shortest-path distance between qubits, in bonds.
- (b) **C**: the clustering coefficient, the mean over qubits of (bonds among its neighbors) / (k(k−1)/2), k its degree.
- (c) **λ₂**: the algebraic connectivity, the smallest nonzero eigenvalue of the Laplacian.
- (d) **σ_deg**: the standard deviation of the qubit degrees, relative to the mean degree, 4, at every β.
- (e) **N**: the number of spanning trees, (1/n) ∏_{k≥2} λ_k (matrix-tree theorem); plotted per qubit,
  [N(β)/N(0)]^(1/n) = exp([⟨ln N⟩(β) − ⟨ln N⟩(0)]/n), from the mean of ln N over graphs.
- (f) **R̄**: the mean effective resistance between two qubits, every bond a unit resistor,
  2/(n(n−1)) Σ_{i<j} R_ij = 2/(n−1) Σ_{k≥2} 1/λ_k.
- (g) **diam**: the diameter, the largest number of bonds between two qubits.
- (h) **h_arc**: the arc expansion, the minimum over arcs A of 1 ≤ |A| ≤ n/2 consecutive qubits (ring order) of
  |∂A|/|A|, |∂A| the bonds that leave A.
- **X(β)/X(0)**: the value relative to the ring (θ = 0).

## The CSVs

Every CSV has one row per (n, j), sizes ascending, then j = 0..49: `n`, `j`, `theta` (= πj/98), `beta` (= sin²θ),
`value` (as plotted), and `se`. Per (n, θ_j), each invariant is computed per graph, then averaged over the 1000 graphs
(numpy `mean` over the graphs); `se` is the standard error of that mean, sd/√1000 (`std`, ddof 1), divided by the same
reference as the value. No resampling. Floats are Python's shortest round-trip decimals, unrounded. Every graph is
computed in one process with one BLAS thread (`OPENBLAS_NUM_THREADS=1`), as the figure's numbers were.

| CSV | per graph | value |
|---|---|---|
| `a/figS1a.csv` | L from 64 source qubits drawn without replacement by `default_rng([n, j, g, 20261118]).choice(n, 64, replace=False)` (all n sources at n = 64): the summed distances / (64 (n − 1)) | ⟨L⟩(θ_j)/⟨L⟩(0) |
| `b/figS1b.csv` | C, from the triangles at each qubit, (A²∘A)·1/2 | ⟨C⟩(θ_j)/⟨C⟩(0) |
| `c/figS1c.csv` | λ₂: the second of the two eigenvalues ARPACK (`scipy.sparse.linalg.eigsh`, k = 2, shift-invert at σ = −0.01) finds nearest σ, from the start vector `default_rng([n, j, g, 20261119]).random(n)` | ⟨λ₂⟩(θ_j)/⟨λ₂⟩(0) |
| `d/figS1d.csv` | σ_deg, the standard deviation (ddof 0) of the n degrees | ⟨σ_deg⟩(θ_j)/4 |
| `e/figS1e.csv` | ln N = 2 Σ ln C_ii − ln n, C the Cholesky factor of Laplacian + J/n (J all ones) | exp([⟨ln N⟩(θ_j) − ⟨ln N⟩(0)]/n); `se` = value × se(⟨ln N⟩)/n |
| `f/figS1f.csv` | R̄ = 2 (‖C⁻¹‖²_F − 1)/(n − 1), the same C, C⁻¹ by a triangular solve | ⟨R̄⟩(θ_j)/⟨R̄⟩(0) |
| `g/figS1g.csv` | diam, by breadth-first search from every qubit | ⟨diam⟩(θ_j)/⟨diam⟩(0) |
| `h/figS1h.csv` | h_arc over every arc start and length 1..n/2, from a 2-D prefix count of the bonds over the ring unrolled twice | ⟨h_arc⟩(θ_j)/⟨h_arc⟩(0) |
