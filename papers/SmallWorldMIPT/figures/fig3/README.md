# Fig. 3: the encoding transition in depth

| file | contents |
|---|---|
| `make_fig3.py` | draws the figure, 3.375 x 3.15 in, from the four panel scripts, with the arrow from (a) to (b) and the link's piece between (a) and (c): `fig3.pdf`, `.svg`, `.png` (PNG at 600 dpi) |
| `fig3_common.py` | every color of the figure (the COLORS block at its top), size, style, panel places, the link, saving |
| `fig3_link.csv` | the dashed link of (a) and (c): `n`, `beta`, `p` (its curve in (a), and (c)'s dashed line p_c/2), `T_enc` (its depth, layers), `p_star` ((c)'s star) |
| `a/` ... `d/` | one panel each: script, CSV data, README |
| `checks.json` | the record of how this folder was checked against the paper's figure: redrawn from these files, the figure and each panel match it pixel for pixel at 600 dpi |

Run `python make_fig3.py`, or one panel, e.g. `python a/plot_fig3a.py` (Python 3, numpy, matplotlib 3.11.2). To change
the colors, edit the COLORS block at the top of `fig3_common.py` and run again. Each panel's own file is that panel
drawn alone, cut to its cell of the figure (`CROP` in `fig3_common.py`). The arrow "rescale, T → u" and the link's
piece between (a) and (c) are in the whole figure only. `python ../../reproduce.py check fig3` redraws the figure and compares it with the
paper's.

## Definitions

- **n**: number of qubits. **β**: each bond of the ring (each qubit bonded to its two nearest neighbors on each side)
  is rewired with probability β; β = 0 is the ring, β = 1 the fully rewired graphs.
- **Layer**: n/2 random two-qubit Clifford gates on random bonds, then each qubit measured with probability **p**.
  **T**: depth in layers. **p_c**: the critical rate, the Letter's (its Fig. 4): 0.1447 at β = 0, 0.3759 at β = 1.
  **p ≃ p_c/2**: p = 0.0728 at β = 0 and 0.1779 at β = 1 (p/p_c = 0.503 and 0.473), the rate of (a), (b), and (d).
- **R**: the reference; each qubit starts in a Bell pair with its own qubit of R. **k** = S(R): logical qubits left.
- **ℓ**: the number of exposed qubits, each holding information about R on its own (I(q:R) > 0); ℓ = 0 exactly when no
  single qubit reveals anything about the code (code distance at least 2).
- **⟨… | k > 0⟩**: mean over the circuits with k > 0.
- **τ_enc**: a circuit's first layer with k > 0 and ℓ = 0 (never, if it purifies first).
- **Φ_n(T)** = P(τ_enc ≤ T): the share of the circuits encoded by layer T, over all circuits (one never encoded counts
  as not yet). **T_enc** = med τ_enc: the depth where Φ_n reaches 1/2, linear between layers.
  **w**: the depth from Φ_n = 1/4 to Φ_n = 3/4. **u** = (T − T_enc)/w.
- **T_1/n**: the first layer where ⟨ℓ | k > 0⟩/n falls below 1/n (fewer than one exposed qubit per code on average).
- **Errors**: the 16th to 84th percentiles over resamples of the graphs (one circuit each): 200 in (a) and (c), 1000
  in (d).
- **Colors**: β = 0 in azure, β = 1 in coral, as Fig. 2; several sizes are that color mixed with white, 0.3 of it for
  the smallest and all of it for the largest.

## How these numbers are made

The simulations are four datasets of [`../../simulations`](../../simulations/README.md), simulated with SparseGF2
3.0.0.dev12 (graph law `ws-range2-vertex-major/2`, seeds graph 2026102017, circuit 2026102029, measurement
2026102039): fp-10k (`coding-front/fp-10k.json`) and fronts-100k (`coding-front/fronts-100k.json`) for (a), (b), and
(d), fp-large-n (`coding-front/fp-large-n.json`) for n = 16384 and 32768 in (d), and leaky-n2048
(`supporting/leaky-n2048.json`) for (c). [`../../analysis/fig3`](../../analysis/fig3) remakes every CSV here from them
and compares it with this folder: `python ../../reproduce.py analysis fig3`, or `python make_fig3_data.py` in that
folder and then `python ../check.py fig3`. Each (β, n) is read from the dataset holding the most graphs of it (graph
g is the same circuit in all three coding-front datasets), and the graph resamples are drawn from fixed seeds, listed
in that folder's README.
