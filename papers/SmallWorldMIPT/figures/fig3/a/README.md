# Fig. 3(a): the encoding fronts against depth

- **y**: Φ_n(T) = P(τ_enc ≤ T). **x**: depth T, log, from 4 to 1000; its tick labels are (c)'s, below, on the
  same axis.
- Lines: every layer (997 per curve); bands: the 16-84% range over 200 graph resamples. Gray dashed line:
  Φ_n = 1/2, where T_enc is read.
- p ≃ p_c/2: p = 0.0728 at β = 0 (azure) and 0.1779 at β = 1 (coral); n = 256, 512, 1024, 2048, 4096, lightest to the
  full color.
- Graphs per n, one circuit each (dataset): β = 0: 256: 100,000 (fp-10k), 512-4096: 10,000 (fp-10k); β = 1: 256:
  100,000 (fp-10k), 512-4096: 100,000 (fronts-100k).
- The star: T_enc = 46.23 (16-84%: 46.20-46.28) of n = 2048, β = 1, where the dashed link down to (c) starts
  (`../fig3_link.csv`).

`fig3a_fronts.csv`: `beta`, `n`, `p`, `graphs`, `T`, `Phi`, `Phi_lo`, `Phi_hi` (the band's ends).

The datasets are fp-10k (`coding-front/fp-10k.json`) and fronts-100k (`coding-front/fronts-100k.json`) of
[`../../../simulations`](../../../simulations/README.md); [`../../../analysis/fig3`](../../../analysis/fig3) remakes
this CSV from them (its README gives the resamples' seed).
