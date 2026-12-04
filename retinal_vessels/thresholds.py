"""Global threshold selection methods working on a 256-bin histogram.

Every function takes the grey levels of the pixels to classify (a 1-D uint8
array) and returns a single threshold ``t``: pixels with value ``> t`` are
treated as foreground (vessel).
"""

from __future__ import annotations

import numpy as np


def histogram(values: np.ndarray) -> np.ndarray:
    """Return the 256-bin grey-level histogram of ``values``."""
    return np.bincount(values.ravel(), minlength=256).astype(np.float64)


def otsu(values: np.ndarray) -> int:
    """Otsu's method: maximise the between-class variance."""
    hist = histogram(values)
    p = hist / hist.sum()
    levels = np.arange(256)
    omega = np.cumsum(p)
    mu = np.cumsum(p * levels)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega))
    sigma_b = np.nan_to_num(sigma_b, nan=0.0, posinf=0.0)
    return int(np.argmax(sigma_b))


def max_entropy(values: np.ndarray) -> int:
    """Kapur's maximum entropy method.

    Chooses the threshold that maximises the sum of the entropies of the
    background and foreground grey-level distributions.
    """
    hist = histogram(values)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    cum_plogp = np.cumsum(plogp)
    total_plogp = cum_plogp[-1]

    best_t, best_h = 0, -np.inf
    for t in range(255):
        w0, w1 = omega[t], 1.0 - omega[t]
        if w0 <= 0 or w1 <= 0:
            continue
        h0 = np.log(w0) - cum_plogp[t] / w0
        h1 = np.log(w1) - (total_plogp - cum_plogp[t]) / w1
        if h0 + h1 > best_h:
            best_t, best_h = t, h0 + h1
    return best_t


def fuzzy(values: np.ndarray) -> int:
    """Huang's fuzzy thresholding.

    Each pixel gets a membership value describing how close it is to the
    mean of its class; the threshold that minimises the fuzziness (Shannon
    entropy of the membership values) is selected.
    """
    hist = histogram(values)
    levels = np.arange(256, dtype=np.float64)
    nonzero = np.nonzero(hist)[0]
    first, last = int(nonzero[0]), int(nonzero[-1])
    if first == last:
        return first
    c = float(last - first)

    cum_h = np.cumsum(hist)
    cum_gh = np.cumsum(hist * levels)

    best_t, best_e = first, np.inf
    for t in range(first, last):
        n0 = cum_h[t]
        n1 = cum_h[last] - cum_h[t]
        if n0 == 0 or n1 == 0:
            continue
        mu0 = cum_gh[t] / n0
        mu1 = (cum_gh[last] - cum_gh[t]) / n1

        g = levels[first : last + 1]
        mu = np.where(g <= t, mu0, mu1)
        membership = 1.0 / (1.0 + np.abs(g - mu) / c)
        membership = np.clip(membership, 1e-12, 1 - 1e-12)
        shannon = -membership * np.log(membership) - (1 - membership) * np.log(1 - membership)
        entropy = float(np.sum(shannon * hist[first : last + 1]))
        if entropy < best_e:
            best_t, best_e = t, entropy
    return best_t


def multilevel(values: np.ndarray) -> int:
    """Two-threshold (three-class) Otsu.

    The grey levels are split into dark / middle / bright classes by
    maximising the between-class variance; the upper threshold, which
    separates the brightest class, is returned.
    """
    hist = histogram(values)
    p = hist / hist.sum()
    levels = np.arange(256)
    omega = np.cumsum(p)
    mu = np.cumsum(p * levels)
    mu_t = mu[-1]

    best, best_var = (0, 0), -1.0
    for t1 in range(1, 254):
        w0 = omega[t1]
        if w0 <= 0:
            continue
        m0 = mu[t1] / w0
        t2 = np.arange(t1 + 1, 255)
        w1 = omega[t2] - w0
        w2 = 1.0 - omega[t2]
        valid = (w1 > 0) & (w2 > 0)
        if not valid.any():
            continue
        m1 = (mu[t2] - mu[t1]) / np.where(valid, w1, 1)
        m2 = (mu_t - mu[t2]) / np.where(valid, w2, 1)
        var = w0 * (m0 - mu_t) ** 2 + w1 * (m1 - mu_t) ** 2 + w2 * (m2 - mu_t) ** 2
        var = np.where(valid, var, -1.0)
        i = int(np.argmax(var))
        if var[i] > best_var:
            best_var, best = float(var[i]), (t1, int(t2[i]))
    return best[1]


METHODS = {
    "otsu": otsu,
    "entropy": max_entropy,
    "fuzzy": fuzzy,
    "multilevel": multilevel,
}
