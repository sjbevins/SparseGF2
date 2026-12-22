"""Fig. S6's plotted numbers: every CSV of figures/figS6, written to analysis/figS6/out/.

    python make_figS6_data.py [--data DIR] [--dataset NAME=DIR ...] [--out DIR]

All three panels come from the table of Fig. 3(d), T_enc against n at p ~ p_c/2 with its graph resamples, read from the
datasets fp-10k, fronts-100k, and fp-large-n, here with both fits at both ends. The reading, the estimators, and the
fits are Fig. 3's, imported from ../fig3/make_fig3_data.py. Definitions: README.md. About 3 minutes on one core.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "fig3"))
import common  # noqa: E402
from common import num, write  # noqa: E402
from make_fig3_data import P_HALF, Fronts, fit, graph_resamples, level, phi  # noqa: E402

B = 1000  # graph resamples per (beta, n)
N_FIT = 512  # the fits use n >= 512
LAWS = ("power", "log")  # ln T_enc = ln A + eta ln n; T_enc = a + mu ln n
FAVORED = {"0": "power", "1": "log"}  # the fit whose derivatives (b) and (c) draw


def table(fronts: Fronts, beta: str) -> dict:
    """T_enc at p ~ p_c/2 for every size, over each condition's whole depth, and its 16th and 84th percentiles over the
    B resamples, each rounded to 3 decimals (the range NaN if more than 2.5% of the resamples never reach 1/2); and
    both fits over n >= 512, from the unrounded T_enc and resamples."""
    sizes, G, T, Tb, rounded = [], [], [], [], []
    for n in fronts.sizes():
        c = fronts.read(beta, n)
        tau, H = c["tau"], c["H"]
        t_enc = float(level(phi(tau, H), 0.5)[0])
        tb = np.concatenate([level(np.array([phi(tau, H, w) for w in W]), 0.5)
                             for W in graph_resamples(n, beta, c["G"], B)])
        ok = np.isfinite(tb)
        q16, q84 = np.percentile(tb[ok], [16, 84]) if ok.mean() >= 0.975 else (np.nan, np.nan)
        sizes.append(n), G.append(c["G"]), T.append(t_enc), Tb.append(tb)
        rounded.append(tuple(round(float(v), 3) for v in (t_enc, q16, q84)))
        print(f"  beta = {beta}, n = {n}: {c['G']} graphs ({c['dataset']}), T_enc = {t_enc:.3f}")
    use = [i for i, n in enumerate(sizes) if n >= N_FIT]
    fits = {law: fit([sizes[i] for i in use], np.array([T[i] for i in use]), np.array([Tb[i] for i in use]), law)
            for law in LAWS}
    return {"sizes": sizes, "graphs": G, "rounded": rounded, "fits": fits, "fit_sizes": [sizes[i] for i in use]}


def panels(tabs: dict, out: Path) -> None:
    """(a) T_enc, sigma = (q84 - q16)/2, both fits drawn at 120 sizes over n = 64-32768, and the residuals
    (T_enc - fit)/sigma at the fitted sizes; (b), (c) the slopes between neighboring sizes and the favored fit's
    derivatives. From the rounded table and the unrounded fits."""
    xs = np.geomspace(64, 32768, 120)
    pa, ca, fa, pb, cb, pc, cc = [], [], [], [], [], [], []
    for b in ("0", "1"):
        tab, p = tabs[b], P_HALF[b]
        n = np.array(tab["sizes"])
        T, lo, hi = (np.array([r[i] for r in tab["rounded"]]) for i in range(3))
        s = (hi - lo) / 2
        fp, fl = tab["fits"]["power"], tab["fits"]["log"]
        A, eta = np.exp(fp["intercept"]), fp["slope"]
        a, mu = fl["intercept"], fl["slope"]
        res_p = (T - A * n ** eta) / s
        res_l = (T - a - mu * np.log(n)) / s
        on = n >= min(tab["fit_sizes"])
        pa += [[b, p, n[i], tab["graphs"][i], num(T[i]), num(lo[i]), num(hi[i]), num(s[i]),
                num(res_p[i]) if on[i] else "", num(res_l[i]) if on[i] else ""] for i in range(len(n))]
        ca += [[b, num(x), num(y1), num(y2)] for x, y1, y2 in zip(xs, A * xs ** eta, a + mu * np.log(xs))]
        for law in LAWS:
            q = tab["fits"][law]
            fa.append([b, p, law, num(q["slope"]), num(q["intercept"]), num(q["lo"]), num(q["hi"]), num(q["chi2"]),
                       q["dof"], num(q["chi2_dof"]), min(tab["fit_sizes"]), max(tab["fit_sizes"])])
        # neighboring sizes n1 < n2, at sqrt(n1 n2): the difference over Delta ln n and over Delta n, the error
        # sqrt(sigma1^2 + sigma2^2) over the same (the sizes' graphs are independent)
        nm = np.sqrt(n[1:] * n[:-1])
        dT = T[1:] - T[:-1]
        dT_e = np.sqrt(s[1:] ** 2 + s[:-1] ** 2)
        dl = np.log(n[1:] / n[:-1])
        dn = n[1:] - n[:-1]
        pb += [[b, p, n[i], n[i + 1], num(nm[i]), num((dT / dl)[i]), num((dT_e / dl)[i])] for i in range(len(nm))]
        pc += [[b, p, n[i], n[i + 1], num(nm[i]), num((dT / dn)[i]), num((dT_e / dn)[i])] for i in range(len(nm))]
        if FAVORED[b] == "power":  # d T_enc / d ln n = eta A n^eta; d T_enc / d n = eta A n^(eta - 1)
            gb, gc = eta * A * xs ** eta, eta * A * xs ** (eta - 1)
        else:  # mu; mu / n
            gb, gc = mu + 0 * xs, mu / xs
        cb += [[b, FAVORED[b], num(x), num(y)] for x, y in zip(xs, gb)]
        cc += [[b, FAVORED[b], num(x), num(y)] for x, y in zip(xs, gc)]
        print(f"  beta = {b}: eta = {eta:.4f} (chi2/dof {fp['chi2_dof']:.2f}), mu = {mu:.4f} "
              f"(chi2/dof {fl['chi2_dof']:.2f})")
    write(out / "a" / "figS6a.csv", ["beta", "p", "n", "graphs", "T_enc", "T_enc_q16", "T_enc_q84", "sigma",
                                     "resid_power", "resid_log"], pa)
    write(out / "a" / "figS6a_curves.csv", ["beta", "n", "power", "log"], ca)
    write(out / "a" / "figS6a_fits.csv", ["beta", "p", "form", "slope", "intercept", "ci_lo", "ci_hi", "chi2", "dof",
                                          "chi2_dof", "n_min", "n_max"], fa)
    write(out / "b" / "figS6b.csv", ["beta", "p", "n1", "n2", "n_mid", "dT_dlnn", "err"], pb)
    write(out / "b" / "figS6b_curves.csv", ["beta", "form", "n", "dT_dlnn"], cb)
    write(out / "c" / "figS6c.csv", ["beta", "p", "n1", "n2", "n_mid", "dT_dn", "err"], pc)
    write(out / "c" / "figS6c_curves.csv", ["beta", "form", "n", "dT_dn"], cc)


def main() -> int:
    args = common.parse(common.parser("Fig. S6's plotted numbers from the simulation data.", HERE))
    t = time.time()
    fronts = Fronts(args.data)
    panels({b: table(fronts, b) for b in ("0", "1")}, args.out)
    print(f"written to {args.out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
