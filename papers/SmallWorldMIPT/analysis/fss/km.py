"""The Kaplan-Meier median of tau_1, the estimator of every cell of the fit.

A time is a circuit's tau_1, inf where it is censored (still k >= 2 at its depth). Each circuit carries a weight w_i:
1, or its post-stratification weight in a pooled cell. Sorted by time, the survival S steps down at each finite time by
the factor 1 - w_i / R_i, R_i the weight of this entry and every later one (tied times are taken one entry at a time).
The median is interpolated: S is taken linear over the unit before the first time t* with S(t*) <= 1/2 (or over the
gap to the previous time, if shorter), from S just before t* to S(t*); the median is where it crosses 1/2.
"""
from __future__ import annotations

import functools
import math

import numpy as np


def km_median_sorted(t: np.ndarray, w) -> np.ndarray:
    """The median of the times t, sorted ascending along the last axis, with the weights w (broadcast to t); NaN where
    S never falls to 1/2."""
    t, w = np.broadcast_arrays(t, w)
    at_risk = np.cumsum(w[..., ::-1], axis=-1)[..., ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.cumprod(np.where(np.isfinite(t) & (w > 0), 1 - w / np.maximum(at_risk, 1e-300), 1.0), axis=-1)
        crossed = S <= 0.5
        t_star = np.take_along_axis(t, np.argmax(crossed, axis=-1)[..., None], axis=-1)
        at = (t <= t_star).sum(axis=-1, keepdims=True) - 1  # the last entry at t*
        before = (t < t_star).sum(axis=-1, keepdims=True) - 1  # the last entry before t* (-1: none)
        s_at = np.take_along_axis(S, at, axis=-1)
        s_before = np.where(before >= 0, np.take_along_axis(S, np.maximum(before, 0), axis=-1), 1.0)
        t_before = np.where(before >= 0, np.take_along_axis(t, np.maximum(before, 0), axis=-1), -np.inf)
        width = np.minimum(1.0, t_star - t_before)
        med = (t_star - width + width * (s_before - 0.5) / (s_before - s_at))[..., 0]
    return np.where(crossed.any(axis=-1), med, np.nan)


def km_median(t: np.ndarray) -> np.ndarray:
    """The median of the times t along the last axis, every circuit weight 1."""
    return km_median_sorted(np.sort(t, axis=-1), 1.0)


def pooled_medians(t: np.ndarray, m: np.ndarray, g: np.ndarray, pim: np.ndarray, mult: np.ndarray, nm: int,
                   compiled: bool = True) -> np.ndarray:
    """The median of each resample b of a pooled cell. Entry i (sorted by time t_i) is graph g_i of a pooled grid point,
    with m_i attempted rewirings and binomial weight pim_i; in resample b it weighs pim_i mult[b, g_i] / C_b[m_i], C_b[v]
    the sum of mult[b, g_i] over the entries with m_i = v (v < nm). compiled: numba's loop (below), else numpy (the same
    numbers, 7-10 times slower)."""
    if compiled:
        return _compiled_loop()(t, m.astype(np.int64), g.astype(np.int64), pim, np.ascontiguousarray(mult), nm)
    H = np.zeros((mult.shape[1], nm))  # H[g, v]: the entries of graph g with m = v, so C_b = mult @ H (exact integers)
    np.add.at(H, (g, m), 1.0)
    C = mult @ H
    out = np.empty(len(mult))
    for b0 in range(0, len(mult), 250):
        M = mult[b0:b0 + 250][:, g]
        with np.errstate(divide="ignore", invalid="ignore"):
            W = np.where(M > 0, pim * M / C[b0:b0 + 250][:, m], 0.0)
        out[b0:b0 + 250] = km_median_sorted(t, W)
    return out


def pooled_medians_loop(t, m, g, pim, mult, nm):
    """pooled_medians as plain loops, the same arithmetic in the same order (numba compiles it)."""
    B, N = mult.shape[0], t.shape[0]
    out = np.empty(B)
    C, w, at_risk, S = np.empty(nm), np.empty(N), np.empty(N), np.empty(N)
    for b in range(B):
        C[:] = 0.0
        for i in range(N):
            C[m[i]] += mult[b, g[i]]
        for i in range(N):
            w[i] = pim[i] * mult[b, g[i]] / C[m[i]] if mult[b, g[i]] > 0 else 0.0
        acc = 0.0
        for i in range(N - 1, -1, -1):
            acc += w[i]
            at_risk[i] = acc
        s, first = 1.0, -1
        for i in range(N):
            if math.isfinite(t[i]) and w[i] > 0:
                s *= 1.0 - w[i] / max(at_risk[i], 1e-300)
            S[i] = s
            if first < 0 and s <= 0.5:
                first = i
        if first < 0:
            out[b] = np.nan
            continue
        t_star, at, before = t[first], first, first
        while at + 1 < N and t[at + 1] <= t_star:
            at += 1
        while before >= 0 and t[before] >= t_star:
            before -= 1
        s_before = S[before] if before >= 0 else 1.0
        t_before = t[before] if before >= 0 else -np.inf
        width = min(1.0, t_star - t_before)
        out[b] = t_star - width + width * (s_before - 0.5) / (s_before - S[at])
    return out


@functools.cache
def _compiled_loop():
    import numba  # a dependency of SparseGF2

    return numba.njit(pooled_medians_loop)
