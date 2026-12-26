"""Statistics used by the audit: bootstrap summaries, variance partitioning,
known-groups comparisons, associations with external outcomes and weight
sensitivity analysis.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def summarise_groups(values: np.ndarray, group_codes: np.ndarray, n_groups: int, bootstrap: int, ci_level: float,
                     rng: np.random.Generator, batch: int = 50) -> Dict[str, np.ndarray]:
    """Encounter-weighted group means with Poisson bootstrap intervals.

    ``values`` is an (encounters x indicators) array with NaN for undefined
    values. The same bootstrap weights are shared by all indicators of a
    group, so the computation is a pair of matrix products per batch.
    """
    n, k = values.shape
    mean = np.full((n_groups, k), np.nan)
    lo = np.full((n_groups, k), np.nan)
    hi = np.full((n_groups, k), np.nan)
    count = np.zeros((n_groups, k), dtype=np.int64)
    alpha = (1 - ci_level) / 2
    order = np.argsort(group_codes, kind="stable")
    bounds = np.searchsorted(group_codes[order], np.arange(n_groups + 1))
    for g in range(n_groups):
        idx = order[bounds[g]:bounds[g + 1]]
        if idx.size == 0:
            continue
        x = values[idx]
        valid = np.isfinite(x)
        xz = np.where(valid, x, 0.0)
        vcount = valid.sum(0)
        count[g] = vcount
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[g] = xz.sum(0) / vcount
        if bootstrap > 0 and idx.size > 1:
            boots = np.empty((bootstrap, k))
            vf = valid.astype(float)
            for start in range(0, bootstrap, batch):
                b = min(batch, bootstrap - start)
                w = rng.poisson(1.0, size=(b, idx.size)).astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    boots[start:start + b] = (w @ xz) / (w @ vf)
            lo[g], hi[g] = _column_quantiles(boots, alpha)
            lo[g][vcount < 2] = np.nan
            hi[g][vcount < 2] = np.nan
    return {"mean": mean, "lo": lo, "hi": hi, "n": count}


def _column_quantiles(boots: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper quantiles of each column, ignoring non-finite replicates."""
    k = boots.shape[1]
    lo = np.full(k, np.nan)
    hi = np.full(k, np.nan)
    finite = np.isfinite(boots)
    full = finite.all(0)
    if full.any():
        q = np.quantile(boots[:, full], [alpha, 1 - alpha], axis=0)
        lo[full], hi[full] = q[0], q[1]
    for j in np.flatnonzero(~full & (finite.sum(0) >= 2)):
        col = boots[finite[:, j], j]
        lo[j], hi[j] = np.quantile(col, [alpha, 1 - alpha])
    return lo, hi


def icc_oneway(values: np.ndarray, groups: np.ndarray, min_n: int = 1) -> Dict[str, float]:
    """One-way random-effects intraclass correlation and eta squared.

    Uses the ANOVA estimator with the unbalanced-design ``n0`` correction.
    Only groups with at least ``min_n`` valid values are used.
    """
    ok = np.isfinite(values)
    v, g = values[ok], groups[ok]
    if v.size == 0:
        return {"icc": np.nan, "eta2": np.nan, "n_groups": 0, "n": 0}
    frame = pd.DataFrame({"v": v, "g": g})
    sizes = frame.groupby("g")["v"].transform("size")
    frame = frame[sizes >= min_n]
    k = frame["g"].nunique()
    N = len(frame)
    if k < 2 or N <= k:
        return {"icc": np.nan, "eta2": np.nan, "n_groups": int(k), "n": int(N)}
    stats = frame.groupby("g")["v"].agg(["mean", "size"])
    grand = frame["v"].mean()
    ssb = float((stats["size"] * (stats["mean"] - grand) ** 2).sum())
    ssw = float(((frame["v"] - frame["g"].map(stats["mean"])) ** 2).sum())
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - (stats["size"] ** 2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else np.nan
    sst = ssb + ssw
    return {"icc": float(icc), "eta2": float(ssb / sst) if sst > 0 else np.nan, "n_groups": int(k), "n": int(N)}


def icc_from_moments(n: Sequence[float], mean: Sequence[float], ss: Sequence[float], min_n: int = 1
                     ) -> Dict[str, float]:
    """Intraclass correlation from per-group sufficient statistics.

    ``n``, ``mean`` and ``ss`` (sum of squared deviations from the group mean)
    are the only quantities a site has to share, so the between-site share of
    variance can be estimated across organisations without pooling records.
    Gives the same estimate as :func:`icc_oneway` on the pooled records.
    """
    n = np.asarray(n, dtype=float)
    mean = np.asarray(mean, dtype=float)
    ss = np.asarray(ss, dtype=float)
    ok = np.isfinite(n) & np.isfinite(mean) & np.isfinite(ss) & (n >= max(min_n, 1))
    n, mean, ss = n[ok], mean[ok], ss[ok]
    k = n.size
    N = n.sum()
    if k < 2 or N <= k:
        return {"icc": np.nan, "eta2": np.nan, "n_groups": int(k), "n": int(N)}
    grand = float((n * mean).sum() / N)
    ssb = float((n * (mean - grand) ** 2).sum())
    ssw = float(ss.sum())
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else np.nan
    sst = ssb + ssw
    return {"icc": float(icc), "eta2": float(ssb / sst) if sst > 0 else np.nan, "n_groups": int(k), "n": int(N)}


def variance_partition(enc_values: pd.DataFrame, group_codes: np.ndarray, min_n: int = 30) -> pd.DataFrame:
    """Share of encounter-level variance explained by groups for every indicator."""
    rows = []
    for col in enc_values.columns:
        res = icc_oneway(enc_values[col].to_numpy(dtype=float), group_codes, min_n)
        rows.append({"indicator": col, **res})
    return pd.DataFrame(rows)


def compare_groups(table: pd.DataFrame, value: str, by: str) -> Dict[str, object]:
    """Known-groups comparison of a group-level value across a site attribute.

    Uses the Mann-Whitney U test (two categories, with rank-biserial
    correlation) or the Kruskal-Wallis test (three or more categories, with
    epsilon squared).
    """
    from scipy import stats as st

    frame = table[[value, by]].dropna()
    groups = [g[value].to_numpy(dtype=float) for _, g in frame.groupby(by)]
    labels = [str(k) for k, _ in frame.groupby(by)]
    out: Dict[str, object] = {"value": value, "by": by, "groups": labels, "n": [len(g) for g in groups],
                              "medians": [float(np.median(g)) for g in groups]}
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        out.update(test=None, statistic=np.nan, p_value=np.nan, effect_size=np.nan)
        return out
    if len(groups) == 2:
        u, p = st.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        effect = 1 - 2 * u / (len(groups[0]) * len(groups[1]))
        out.update(test="mann-whitney", statistic=float(u), p_value=float(p), effect_size=float(effect),
                   effect_name="rank-biserial correlation")
    else:
        h, p = st.kruskal(*groups)
        n = sum(len(g) for g in groups)
        out.update(test="kruskal-wallis", statistic=float(h), p_value=float(p),
                   effect_size=float((h - len(groups) + 1) / (n - len(groups))) if n > len(groups) else np.nan,
                   effect_name="epsilon squared")
    return out


def relate(table: pd.DataFrame, x: str, y: str, method: str = "spearman", bootstrap: int = 1000, seed: int = 0,
           ci_level: float = 0.95) -> Dict[str, float]:
    """Association between a maturity measure and an external group-level outcome.

    Typical use: relate site maturity scores to model performance at each
    site (AUROC, calibration slope), to observed/expected mortality, or to
    any other site-level metric. Returns the correlation, a bootstrap
    confidence interval over groups and the p-value.
    """
    from scipy import stats as st

    frame = table[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(frame)
    if n < 3:
        return {"method": method, "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "n": n}
    fn = st.spearmanr if method == "spearman" else st.pearsonr
    est, p = fn(frame[x], frame[y])
    rng = np.random.default_rng(seed)
    xs, ys = frame[x].to_numpy(), frame[y].to_numpy()
    boots = []
    for _ in range(bootstrap):
        idx = rng.integers(0, n, n)
        if np.unique(xs[idx]).size > 1 and np.unique(ys[idx]).size > 1:
            boots.append(fn(xs[idx], ys[idx])[0])
    alpha = (1 - ci_level) / 2
    lo, hi = (np.nanquantile(boots, alpha), np.nanquantile(boots, 1 - alpha)) if boots else (np.nan, np.nan)
    return {"method": method, "estimate": float(est), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p), "n": int(n)}


def meta_regression(y: Sequence[float], x: Sequence[float], se: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Inverse-variance weighted linear regression of a site metric on maturity.

    ``se`` are the standard errors of ``y`` (for example of site-level
    AUROC); without them ordinary least squares is used.
    """
    from scipy import stats as st

    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    w = np.ones_like(y) if se is None else 1.0 / np.square(np.asarray(se, dtype=float))
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(w) & (w > 0)
    y, x, w = y[ok], x[ok], w[ok]
    if y.size < 3:
        return {"slope": np.nan, "se": np.nan, "p_value": np.nan, "intercept": np.nan, "n": int(y.size)}
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)
    xtwx = X.T @ W @ X
    beta = np.linalg.solve(xtwx, X.T @ W @ y)
    resid = y - X @ beta
    dof = max(y.size - 2, 1)
    sigma2 = float(resid @ W @ resid) / dof if se is None else 1.0
    cov = np.linalg.inv(xtwx) * sigma2
    slope_se = float(np.sqrt(cov[1, 1]))
    stat = beta[1] / slope_se if slope_se > 0 else np.nan
    p = 2 * (1 - (st.t.cdf(abs(stat), dof) if se is None else st.norm.cdf(abs(stat))))
    return {"slope": float(beta[1]), "se": slope_se, "p_value": float(p), "intercept": float(beta[0]),
            "n": int(y.size)}


def weight_sensitivity(scored: pd.DataFrame, group_cols: Sequence[str], profile, n_draws: int = 500,
                       concentration: float = 5.0, seed: int = 0) -> pd.DataFrame:
    """Robustness of profile scores to the choice of weights.

    Weights are drawn from a Dirichlet distribution centred on the profile
    weights (``concentration`` controls the spread). Returns, per group, the
    score under the profile weights, the 2.5th to 97.5th percentile range
    across draws and the probability that the group keeps its rank.
    """
    from scipy import stats as st

    ids = list(profile.weights)
    base = np.array([profile.weights[i] for i in ids], dtype=float)
    base = base / base.sum()
    pivot = scored[scored["indicator"].isin(ids)].pivot_table(index=list(group_cols), columns="indicator",
                                                              values="score", aggfunc="first")
    pivot = pivot.reindex(columns=ids)
    S = pivot.to_numpy(dtype=float)
    valid = np.isfinite(S)
    Sz = np.where(valid, S, 0.0)
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(base * concentration * len(ids), size=n_draws)

    def scores_for(w):
        num = Sz @ w
        den = valid.astype(float) @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    point = scores_for(base)
    sims = np.column_stack([scores_for(w) for w in draws])
    base_rank = st.rankdata(-np.nan_to_num(point, nan=-1))
    same = np.mean([st.rankdata(-np.nan_to_num(sims[:, j], nan=-1)) == base_rank for j in range(n_draws)], axis=0)
    rho = [st.spearmanr(point, sims[:, j], nan_policy="omit")[0] for j in range(min(n_draws, 200))] \
        if len(point) > 2 else [np.nan]
    out = pivot.index.to_frame(index=False)
    out["profile"] = profile.name
    out["score"] = point
    out["score_p2_5"] = np.nanquantile(sims, 0.025, axis=1)
    out["score_p97_5"] = np.nanquantile(sims, 0.975, axis=1)
    out["rank"] = base_rank
    out["p_same_rank"] = same
    out.attrs["median_rank_correlation"] = float(np.nanmedian(rho))
    return out
