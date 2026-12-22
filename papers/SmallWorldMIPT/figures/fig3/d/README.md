# Fig. 3(d): encoding time against size

- **y**: T_enc = med τ_enc (layers). **x**: n. Both axes log.
- p ≃ p_c/2: β = 0 (azure) at p = 0.0728, β = 1 (coral) at p = 0.1779, the rates of (a) and (b).
- n = 64, 96, 128, 160, 192, 224, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768 (17 sizes). Graphs
  per n, one circuit each (dataset): β = 0: 64-256: 100,000 (fp-10k), 384-4096: 10,000 (fp-10k), 8192: 1,000 (fp-10k),
  16384-32768: 100 (fp-large-n); β = 1: 64-256: 100,000 (fp-10k), 384: 10,000 (fp-10k), 512: 100,000 (fronts-100k),
  768: 10,000 (fp-10k), 1024: 100,000 (fronts-100k), 1536: 10,000 (fp-10k), 2048-4096: 100,000 (fronts-100k), 8192:
  1,000 (fp-10k), 16384-32768: 100 (fp-large-n). Markers are open where fewer than 1,000 (n = 16384, 32768).
- Error bars: the 16-84% range of T_enc over 1000 graph resamples; most are smaller than a marker.
- Lines: the fits over n ≥ 512, weighted by the resamples' variances (95% intervals from the same fit on each
  resample), drawn from n = 64: β = 0 as T_enc = A n^x (dashed), x = 0.4018 [0.3986, 0.4049], χ²/dof 1.57;
  β = 1 as T_enc = a + b ln n (solid), b = 5.0096 [4.9583, 5.0619], χ²/dof 0.81.
- The β = 0 text's exponent, 0.4: the ring's fitted x at p ≃ p_c/2, 0.4018 (above), to one decimal; the mean of
  the fitted x at the three rates p = 0.0364, 0.0728, and 0.1093 (0.391, 0.402, 0.421) is 0.405, also 0.4.

`fig3d_tc.csv`: `beta`, `p`, `n`, `T_enc` (med τ_enc), `T_enc_q16`, `T_enc_q84` (its 16-84% range), `graphs`.
`fig3d_fits.csv`: `beta`, `p`, `law` (`power`: T_enc = A n^x; `log`: T_enc = a + b ln n), `slope` (x or b),
`slope_lo`, `slope_hi` (its 95% interval), `intercept` (ln A or a), `chi2_dof`, `fit_n_min`, `fit_n_max` (the fitted
sizes), `n_from`, `n_to` (the line drawn).

The datasets are fp-10k (`coding-front/fp-10k.json`), fronts-100k (`coding-front/fronts-100k.json`), and fp-large-n
(`coding-front/fp-large-n.json`) of [`../../../simulations`](../../../simulations/README.md);
[`../../../analysis/fig3`](../../../analysis/fig3) remakes both CSVs from them (its README gives the resamples'
seeds).
