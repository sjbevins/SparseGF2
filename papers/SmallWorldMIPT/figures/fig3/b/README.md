# Fig. 3(b): the encoding fronts rescaled

- **y**: Φ_n, the curves of (a). **x**: u = (T − T_enc)/w, with each size's and β's own T_enc and w; Φ_n read
  linearly between layers.
- Inset: Φ_n(1 − Φ_n) against u. Gray dashed lines: u = 0.
- β = 0 (azure) at p = 0.0728 and β = 1 (coral) at p = 0.1779 (p ≃ p_c/2), β = 1 drawn on top; n = 256, 512, 1024,
  2048, 4096, lightest to the full color; the circuits of (a).

`fig3b_fronts.csv`: `beta`, `n`, `p`, `graphs`, `T_enc`, `w` (layers), `u`, `Phi`.

The datasets are those of (a), fp-10k (`coding-front/fp-10k.json`) and fronts-100k (`coding-front/fronts-100k.json`)
of [`../../../simulations`](../../../simulations/README.md); [`../../../analysis/fig3`](../../../analysis/fig3) remakes
this CSV from them.
