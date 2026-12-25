from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

GROUPS = ["면세점업", "식음료업", "판매업"]
LABELS = dict(zip(GROUPS, ["Duty-free", "F&B", "Retail"]))
YEARS = ["2020", "2021", "2022"]
CHECKS: list[dict] = []


def write_csv(frame, path):
    pd.DataFrame(frame).to_csv(path, index=False, encoding="utf-8-sig")


def code(values):
    return pd.factorize(pd.Series(values), sort=True)[0]


def cluster_sum(a, codes):
    a = np.asarray(a)
    if a.ndim == 1:
        a = a[:, None]
    out = np.zeros((int(codes.max()) + 1, a.shape[1]))
    np.add.at(out, codes, a)
    return out


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ix = np.where(np.isfinite(p))[0]
    if len(ix):
        order = ix[np.argsort(p[ix])]

        adjusted = np.maximum.accumulate((len(p) - np.arange(len(ix))) * p[order])
        out[order] = np.minimum(adjusted, 1.0)
    return out


def safe_exp(x):
    if x == -np.inf:
        return 0.0
    if x == np.inf:
        return np.inf
    return float(np.exp(x)) if x < 709 else np.inf


@dataclass
class Design:
    df: pd.DataFrame
    X: np.ndarray
    names: list[str]
    shocks: list[tuple[str, str]]
    p: int
    rank: int
    bread: np.ndarray
    cid: np.ndarray
    ctime: np.ndarray
    cinter: np.ndarray
    df_t: int


def build_design(df, monthly=False):
    d = df.copy().reset_index(drop=True)
    periods = sorted(d.loc[d.year >= 2020, "year_month"].unique()) if monthly else YEARS
    shocks = [(g, per) for g in GROUPS for per in periods]

    per_values = d.year_month.astype(str) if monthly else d.year.astype(str)
    shocks = [(g, per) for g, per in shocks if ((d.industry == g) & (per_values == per)).any()]
    D = np.column_stack(
        [((d.industry == g) & (per_values == per)).to_numpy(float) for g, per in shocks]
    )
    cid = code(d.store_id)
    ctime = code(d.year_month)
    cinter = code(list(zip(d.store_id, d.year_month)))
    ids = np.eye(cid.max() + 1)[cid]
    months = pd.get_dummies(d.month, dtype=float).to_numpy()[:, 1:]
    X = np.column_stack([D, ids, months])
    names = [f"{LABELS[g]}::{per}" for g, per in shocks]
    names += [f"id_fe::{j}" for j in range(ids.shape[1])]
    names += [f"month_fe::{j}" for j in range(months.shape[1])]

    _, rr, piv = linalg.qr(X, mode="economic", pivoting=True, check_finite=False)
    tol = max(X.shape) * np.finfo(float).eps * abs(rr[0, 0])
    rank = int(np.sum(np.abs(np.diag(rr)) > tol))
    if rank < X.shape[1]:
        keep = sorted(piv[:rank])
        if not set(range(len(shocks))).issubset(keep):
            raise RuntimeError(
                "Shock coefficients unidentified in this sample; do not report them."
            )
        X = X[:, keep]
        names = [names[j] for j in keep]
    bread = linalg.cho_solve(
        linalg.cho_factor(X.T @ X, check_finite=False), np.eye(X.shape[1]), check_finite=False
    )
    return Design(
        d,
        X,
        names,
        shocks,
        len(shocks),
        rank,
        bread,
        cid,
        ctime,
        cinter,
        min(cid.max() + 1, ctime.max() + 1) - 1,
    )


def covariance_components(design, resid, bread=None, poisson=False):
    X, n, k = design.X, len(design.df), design.rank
    bread = design.bread if bread is None else bread
    scores = X * np.asarray(resid)[:, None]
    vc = []
    for cc in [design.cid, design.ctime, design.cinter]:
        sums = cluster_sum(scores, cc)
        G = len(sums)
        if G <= 1 or n <= k:
            raise RuntimeError("Insufficient clusters / residual df")
        fac = G / (G - 1) * (n - 1) / (n - k)
        v = fac * bread @ (sums.T @ sums) @ bread
        vc.append((v + v.T) / 2)
    two = vc[0] + vc[1] - vc[2]
    plus = vc[0] + vc[1]
    return dict(
        store=vc[0], time=vc[1], intersection=vc[2], two=(two + two.T) / 2, plus=(plus + plus.T) / 2
    )


def coefficient_row(b, variance, df_t):
    valid = bool(np.isfinite(variance) and variance > 0)
    se = math.sqrt(variance) if valid else np.nan
    p = float(2 * stats.t.sf(abs(b / se), df_t)) if valid else np.nan
    crit = stats.t.ppf(0.975, df_t)
    return dict(
        coefficient=float(b),
        variance_two_way=float(variance),
        se_two_way=se,
        p_two_way_t=p,
        index=safe_exp(b),
        ci95_lower=safe_exp(b - crit * se) if valid else np.nan,
        ci95_upper=safe_exp(b + crit * se) if valid else np.nan,
        nonpositive_variance=not valid,
    )


def wcr_store_test(design, y, beta, residual, r, B, seed):
    X, inv, cid = design.X, design.bread, design.cid
    n, G, k = len(y), cid.max() + 1, design.rank
    influence = X @ (inv @ r)
    contrast = float(r @ beta)
    var_base = float(r @ inv @ r)
    beta0 = beta - (inv @ r) * contrast / var_base
    u0 = y - X @ beta0
    A = cluster_sum(influence * u0, cid).ravel()
    H = cluster_sum(influence[:, None] * X, cid)
    S = cluster_sum(X * u0[:, None], cid)
    residual_score_map = np.diag(A) - H @ inv @ S.T
    fac = G / (G - 1) * (n - 1) / (n - k)
    se = math.sqrt(fac * np.sum(cluster_sum(influence * residual, cid) ** 2))
    tobs = contrast / se
    rng = np.random.default_rng(seed)
    exceeding = 0
    valid = 0
    for start in range(0, B, 500):
        b = min(500, B - start)
        weights = rng.choice(np.array([-1.0, 1.0]), size=(G, b))
        numerator = A @ weights
        v = fac * np.sum((residual_score_map @ weights) ** 2, axis=0)
        ok = v > 1e-24
        tstar = numerator[ok] / np.sqrt(v[ok])
        exceeding += int(np.sum(np.abs(tstar) >= abs(tobs)))
        valid += int(ok.sum())

    vv = rng.choice(np.array([-1.0, 1.0]), size=G)
    yy = X @ beta0 + u0 * vv[cid]
    bb = inv @ X.T @ yy
    uu = yy - X @ bb
    direct_se = math.sqrt(fac * np.sum(cluster_sum(influence * uu, cid) ** 2))
    fast_num = A @ vv
    fast_se = math.sqrt(fac * np.sum((residual_score_map @ vv) ** 2))
    err = max(abs(fast_num - float(r @ bb)), abs(fast_se - direct_se))
    CHECKS.append(dict(check="wcr_fast_vs_direct", value=err, passed=err < 1e-7))
    bootstrap_p = (1 + exceeding) / (1 + valid)
    return dict(
        se_store_only=se,
        t_store_only=tobs,
        p_store_wcr=bootstrap_p,
        bootstrap_monte_carlo_se=math.sqrt(bootstrap_p * (1 - bootstrap_p) / valid)
        if valid
        else np.nan,
        bootstrap_valid=valid,
        bootstrap_requested=B,
        bootstrap_seed=seed,
        bootstrap_scope="ONE-WAY ID only; sensitivity, not two-way inference",
    )


def fit_ols_sample(df, sample, out, B=4999, monthly=False):
    des = build_design(df, monthly)
    d, X = des.df, des.X
    outcomes = {"sales": np.log(d.sales.to_numpy(float))}
    if not monthly:
        outcomes["transactions"] = np.log(d.transactions.to_numpy(float))
        outcomes["avg_ticket"] = outcomes["sales"] - outcomes["transactions"]
        if "passengers" in d:
            outcomes["passengers"] = np.log(d.passengers.to_numpy(float))
            outcomes["intensity"] = outcomes["transactions"] - outcomes["passengers"]
            outcomes["pax_burden"] = outcomes["passengers"] - outcomes["sales"]
    all_estimates, contrasts, joint, bands, cov_audit, matrices = [], [], [], [], [], {}
    beta_cache = {}
    for outcome, y in outcomes.items():
        beta = des.bread @ (X.T @ y)
        u = y - X @ beta
        vc = covariance_components(des, u)
        beta_cache[outcome] = beta
        matrices[outcome] = vc
        q = des.p
        for typ, mat in vc.items():
            cov_audit.append(
                dict(
                    sample=sample,
                    frequency="monthly" if monthly else "annual",
                    outcome=outcome,
                    component=typ,
                    min_eigenvalue=float(linalg.eigvalsh(mat[:q, :q]).min()),
                    nonpositive_diagonals=int(np.sum(np.diag(mat[:q, :q]) <= 0)),
                    full_design_rank=des.rank,
                    n_obs=len(d),
                    n_ids=des.cid.max() + 1,
                    n_yearmonths=des.ctime.max() + 1,
                    df_t=des.df_t,
                )
            )
        for j, (g, per) in enumerate(des.shocks):
            row = dict(
                sample=sample,
                industry=LABELS[g],
                period=per,
                outcome=outcome,
                n_obs=len(d),
                n_ids_total=int(des.cid.max() + 1),
                n_ids_category=d.loc[d.industry == g, "store_id"].nunique(),
                n_ids_cell=d.loc[
                    (d.industry == g) & ((d.year_month if monthly else d.year.astype(str)) == per),
                    "store_id",
                ].nunique(),
                full_design_rank=des.rank,
                cluster_t_df=des.df_t,
            )
            row.update(coefficient_row(beta[j], vc["two"][j, j], des.df_t))
            if (
                not monthly
                and g == "면세점업"
                and outcome in ["sales", "transactions", "avg_ticket"]
            ):
                r = np.zeros(X.shape[1])
                r[j] = 1.0
                row.update(
                    wcr_store_test(
                        des,
                        y,
                        beta,
                        u,
                        r,
                        B,
                        20261300 + len(all_estimates) + 1000 * (sample != "original"),
                    )
                )
            all_estimates.append(row)
            if monthly:
                family_size = des.p
                critical = float(stats.t.ppf(1 - 0.05 / (2 * family_size), des.df_t))
                se_plus = math.sqrt(max(0.0, vc["plus"][j, j]))
                valid = vc["two"][j, j] > 0
                se_cgm = math.sqrt(vc["two"][j, j]) if valid else np.nan
                bands.append(
                    {
                        **row,
                        "family_size": family_size,
                        "bonferroni_critical": critical,
                        "se_plus": se_plus,
                        "cgm_bonf_lower": safe_exp(beta[j] - critical * se_cgm) if valid else 0.0,
                        "cgm_bonf_upper": safe_exp(beta[j] + critical * se_cgm)
                        if valid
                        else np.inf,
                        "plus_bonf_lower": safe_exp(beta[j] - critical * se_plus),
                        "plus_bonf_upper": safe_exp(beta[j] + critical * se_plus),
                        "band_scope": "87 coefficients within this sample; approximate t/CR1; plus is conservative sensitivity",
                    }
                )
        if not monthly and outcome in ["sales", "transactions", "avg_ticket"]:
            lookup = {key: j for j, key in enumerate(des.shocks)}
            for g1, g0 in [
                ("판매업", "식음료업"),
                ("면세점업", "식음료업"),
                ("면세점업", "판매업"),
            ]:
                rr = []
                for per in YEARS:
                    r = np.zeros(X.shape[1])
                    r[lookup[(g1, per)]] = 1
                    r[lookup[(g0, per)]] = -1
                    rr.append(r)
                    diff = float(r @ beta)
                    v = float(r @ vc["two"] @ r)
                    row = dict(
                        sample=sample,
                        outcome=outcome,
                        period=per,
                        comparison=f"{LABELS[g1]} minus {LABELS[g0]}",
                        cluster_t_df=des.df_t,
                    )
                    row.update(coefficient_row(diff, v, des.df_t))
                    row["index_ratio"] = row.pop("index")
                    if g1 == "판매업" and g0 == "식음료업":
                        row.update(
                            wcr_store_test(
                                des,
                                y,
                                beta,
                                u,
                                r,
                                B,
                                20261124 + len(contrasts) + 1000 * (sample != "original"),
                            )
                        )
                    contrasts.append(row)
                R = np.vstack(rr)
                delta = R @ beta
                V = R @ vc["two"] @ R.T
                eig = linalg.eigvalsh(V)
                rank = int(np.linalg.matrix_rank(V))
                ok = bool(rank == 3 and eig.min() > 0)
                F = float(delta @ linalg.solve(V, delta) / 3) if ok else np.nan
                joint.append(
                    dict(
                        sample=sample,
                        outcome=outcome,
                        comparison=f"{LABELS[g1]} minus {LABELS[g0]}",
                        restrictions=3,
                        covariance_rank=rank,
                        min_eigenvalue=float(eig.min()),
                        F=F,
                        df_num=3,
                        df_denom=des.df_t,
                        p=float(stats.f.sf(F, 3, des.df_t)) if ok else np.nan,
                        status="approximate cluster Wald F"
                        if ok
                        else "not reported: contrast covariance nonpositive/singular",
                    )
                )

            for per in YEARS:
                R = np.zeros((2, X.shape[1]))
                R[0, lookup[("판매업", per)]] = 1
                R[0, lookup[("식음료업", per)]] = -1
                R[1, lookup[("면세점업", per)]] = 1
                R[1, lookup[("식음료업", per)]] = -1
                v = R @ vc["two"] @ R.T
                delta = R @ beta
                eig = linalg.eigvalsh(v)
                ok = bool(np.linalg.matrix_rank(v) == 2 and eig.min() > 0)
                F = float(delta @ linalg.solve(v, delta) / 2) if ok else np.nan
                joint.append(
                    dict(
                        sample=sample,
                        outcome=outcome,
                        period=per,
                        comparison="all three categories equal",
                        restrictions=2,
                        covariance_rank=int(np.linalg.matrix_rank(v)),
                        min_eigenvalue=float(eig.min()),
                        F=F,
                        df_num=2,
                        df_denom=des.df_t,
                        p=float(stats.f.sf(F, 2, des.df_t)) if ok else np.nan,
                        status="approximate cluster Wald F; sparse duty-free support"
                        if ok
                        else "not reported: contrast covariance nonpositive/singular",
                    )
                )
    if not monthly:
        err = float(
            np.max(
                np.abs(beta_cache["sales"] - beta_cache["transactions"] - beta_cache["avg_ticket"])
            )
        )
        CHECKS.append(dict(check=f"{sample}_log_decomposition", value=err, passed=err < 1e-7))
        if "passengers" in beta_cache:
            err = float(
                np.max(
                    np.abs(
                        beta_cache["sales"]
                        - beta_cache["passengers"]
                        - beta_cache["intensity"]
                        - beta_cache["avg_ticket"]
                    )
                )
            )
            CHECKS.append(
                dict(check=f"{sample}_passenger_decomposition", value=err, passed=err < 1e-7)
            )
        cs = pd.DataFrame(contrasts)

        for comp, idx in cs.groupby("comparison").groups.items():
            cs.loc[idx, "p_two_way_holm_9"] = holm(cs.loc[idx, "p_two_way_t"])
            if comp == "Retail minus F&B":
                cs.loc[idx, "p_store_wcr_holm_9"] = holm(cs.loc[idx, "p_store_wcr"])
        write_csv(cs, out / f"{sample}_annual_contrasts.csv")
        write_csv(joint, out / f"{sample}_annual_joint_tests.csv")
        np.savez_compressed(
            out / f"{sample}_annual_covariance.npz",
            **{
                f"{o}__{c}": v[: des.p, : des.p]
                for o, dd in matrices.items()
                for c, v in dd.items()
            },
        )
    estimate_frame = pd.DataFrame(all_estimates)
    if not monthly:
        ids = estimate_frame.index[
            (estimate_frame.industry == "Duty-free")
            & estimate_frame.outcome.isin(["sales", "transactions", "avg_ticket"])
        ]
        estimate_frame.loc[ids, "p_store_wcr_holm_9"] = holm(estimate_frame.loc[ids, "p_store_wcr"])
    write_csv(estimate_frame, out / f"{sample}_{'monthly' if monthly else 'annual'}_estimates.csv")
    write_csv(
        cov_audit, out / f"{sample}_{'monthly' if monthly else 'annual'}_covariance_audit.csv"
    )
    if monthly:
        write_csv(bands, out / f"{sample}_monthly_simultaneous_bands.csv")
    return estimate_frame, pd.DataFrame(bands)


def prune_ppml(df):
    d = df.copy().reset_index(drop=True)
    events = []
    for iteration in range(30):
        changed = False
        totals = d.groupby("store_id").sales.sum()
        zero_ids = totals[totals == 0].index
        if len(zero_ids):
            drop = d.store_id.isin(zero_ids)
            events.append(
                dict(
                    reason="zero-only ID FE separation",
                    rows=int(drop.sum()),
                    ids=len(zero_ids),
                    iteration=iteration,
                )
            )
            d = d.loc[~drop].copy()
            changed = True

        sizes = d.groupby("store_id").size()
        singles = sizes[sizes == 1].index
        if len(singles):
            drop = d.store_id.isin(singles)
            events.append(
                dict(
                    reason="singleton ID FE",
                    rows=int(drop.sum()),
                    ids=len(singles),
                    iteration=iteration,
                )
            )
            d = d.loc[~drop].copy()
            changed = True
        if not changed:
            break
    return d.reset_index(drop=True), events


def separation_lp(design):
    y = design.df.sales.to_numpy(float)
    X = design.X
    zero = np.where(y == 0)[0]
    if not len(zero):
        return [], dict(
            zero_rows=0, positive_design_nullity=0, lp_status="no zeros", lp_objective=0.0
        )
    N = linalg.null_space(X[y > 0], rcond=1e-11)
    if N.shape[1] == 0:
        return [], dict(
            zero_rows=len(zero),
            positive_design_nullity=0,
            lp_status="positive rows full rank",
            lp_objective=0.0,
        )
    Z = X[zero] @ N
    sol = optimize.linprog(
        Z.sum(axis=0),
        A_ub=Z,
        b_ub=np.zeros(len(zero)),
        bounds=[(-1, 1)] * N.shape[1],
        method="highs",
    )
    if not sol.success:
        raise RuntimeError("Poisson separation LP did not solve: " + sol.message)
    values = Z @ sol.x
    drop = zero[values < -1e-8].tolist()
    return drop, dict(
        zero_rows=len(zero),
        positive_design_nullity=N.shape[1],
        lp_status=sol.message,
        lp_objective=float(sol.fun),
    )


def poisson_newton(design):
    X = design.X
    y = design.df.sales.to_numpy(float) / 1e6

    mean = design.df.assign(ys=y).groupby("store_id").ys.transform("mean").to_numpy()
    start_eta = np.log(mean)
    beta = design.bread @ X.T @ start_eta

    def obj(b):
        eta = X @ b
        if np.max(eta) > 700:
            return -np.inf
        return float(y @ eta - np.exp(eta).sum())

    history = []
    converged = False
    denom = 1 + np.abs(X).T @ y
    for iteration in range(200):
        eta = X @ beta
        mu = np.exp(eta)
        score = X.T @ (y - mu)
        relative_score = float(np.max(np.abs(score) / denom))
        Hess = X.T @ (mu[:, None] * X)
        step = linalg.solve(Hess, score, assume_a="pos", check_finite=False)
        current = obj(beta)
        step_scale = 1.0
        directional = float(score @ step)

        while step_scale > 2**-30:
            candidate = beta + step_scale * step
            delta_eta = X @ (step_scale * step)
            gain = (
                float(y @ delta_eta - mu @ np.expm1(delta_eta))
                if delta_eta.max() < 700
                else -np.inf
            )
            if gain >= 1e-4 * step_scale * directional - 1e-12:
                break
            step_scale *= 0.5
        history.append(
            dict(
                iteration=iteration,
                objective=current,
                max_relative_score=relative_score,
                max_step=float(np.max(np.abs(step))),
                step_scale=step_scale,
            )
        )
        beta = candidate
        if relative_score < 1e-10 and np.max(np.abs(step_scale * step)) < 1e-7:
            converged = True
            break
    eta = X @ beta
    mu = np.exp(eta)
    relative_score = float(np.max(np.abs(X.T @ (y - mu)) / denom))
    if not converged and relative_score < 1e-9:
        converged = True
    H = X.T @ (mu[:, None] * X)
    inv = linalg.cho_solve(
        linalg.cho_factor(H, check_finite=False), np.eye(H.shape[0]), check_finite=False
    )
    hessian_eigenvalues = linalg.eigvalsh(H)
    cov = covariance_components(design, y - mu, bread=inv, poisson=True)

    agg_error = float(
        np.max(
            np.abs(cluster_sum(y - mu, design.cid).ravel())
            / (1 + cluster_sum(y, design.cid).ravel())
        )
    )
    CHECKS.append(
        dict(
            check="ppml_score_and_ID_adding_up",
            value=max(relative_score, agg_error),
            passed=converged and max(relative_score, agg_error) < 1e-7,
        )
    )
    return (
        beta,
        cov,
        history,
        dict(
            converged=converged,
            iterations=len(history),
            max_relative_score=relative_score,
            max_id_sum_relative_error=agg_error,
            max_abs_coefficient=float(np.max(np.abs(beta))),
            hessian_min_eigenvalue=float(hessian_eigenvalues.min()),
            hessian_condition_number=float(hessian_eigenvalues.max() / hessian_eigenvalues.min()),
            min_fitted_sales_million=float(mu.min()),
            max_fitted_sales_million=float(mu.max()),
        ),
    )


def fit_ppml_sample(df, label, out):
    d = df.copy()
    events = []
    before = dict(
        rows_input=len(d),
        ids_input=d.store_id.nunique(),
        zero_sales_input=int((d.sales == 0).sum()),
        negative_sales_input=int((d.sales < 0).sum()),
        nonfinite_sales_input=int((~np.isfinite(d.sales)).sum()),
    )

    excluded = ~(np.isfinite(d.sales) & (d.sales >= 0))
    if excluded.any():
        events.append(
            dict(
                reason="negative or nonfinite observed sales: not imputed to zero",
                rows=int(excluded.sum()),
                ids=d.loc[excluded, "store_id"].nunique(),
                iteration=-1,
            )
        )
    d = d.loc[np.isfinite(d.sales) & (d.sales >= 0)].copy()
    for outer in range(20):
        d, ev = prune_ppml(d)
        events.extend(ev)
        design = build_design(d, False)
        drop, lp = separation_lp(design)
        if not drop:
            break
        events.append(
            dict(
                reason="general LP Poisson separation",
                rows=len(drop),
                ids=design.df.iloc[drop].store_id.nunique(),
                iteration=outer,
            )
        )
        d = design.df.drop(index=drop).reset_index(drop=True)
    else:
        raise RuntimeError("Separation removal did not terminate")
    beta, vc, history, diag = poisson_newton(design)
    CHECKS[-1]["sample"] = label
    rows = []
    for j, (g, per) in enumerate(design.shocks):
        cell = design.df.loc[(design.df.industry == g) & (design.df.year.astype(str) == per)]
        row = dict(
            sample=label,
            outcome="sales",
            industry=LABELS[g],
            period=per,
            n_obs=len(design.df),
            n_ids=design.df.store_id.nunique(),
            n_cell_ids=cell.store_id.nunique(),
            n_cell_rows=len(cell),
            full_design_rank=design.rank,
            cluster_t_df=design.df_t,
            estimand="conditional level mean multiplicative coefficient; not log decomposition or selection correction",
        )
        row.update(coefficient_row(beta[j], vc["two"][j, j], design.df_t))
        rows.append(row)
    audit = {
        **before,
        **lp,
        **diag,
        "sample": label,
        "rows_final": len(design.df),
        "ids_final": design.df.store_id.nunique(),
        "zeros_final": int((design.df.sales == 0).sum()),
        "full_design_rank": design.rank,
        "negative_variances_two_way": int(np.sum(np.diag(vc["two"])[: design.p] <= 0)),
        "minimum_shock_cov_eigenvalue": float(
            linalg.eigvalsh(vc["two"][: design.p, : design.p]).min()
        ),
    }
    write_csv(rows, out / f"{label}_ppml_estimates.csv")
    write_csv(
        pd.DataFrame(
            [{**e, "sample": label} for e in events],
            columns=["sample", "reason", "rows", "ids", "iteration"],
        ),
        out / f"{label}_ppml_exclusions.csv",
    )
    write_csv(history, out / f"{label}_ppml_iteration_log.csv")
    write_csv([audit], out / f"{label}_ppml_diagnostics.csv")
    write_csv(
        design.df.groupby(["airport", "industry", "year"])
        .agg(
            observations=("sales", "size"),
            ids=("store_id", "nunique"),
            zero_sales=("sales", lambda s: int((s == 0).sum())),
        )
        .reset_index(),
        out / f"{label}_ppml_support.csv",
    )
    write_csv(
        design.df.groupby(["airport", "industry"])
        .agg(
            observations=("sales", "size"),
            ids=("store_id", "nunique"),
            zero_sales=("sales", lambda s: int((s == 0).sum())),
        )
        .reset_index(),
        out / f"{label}_ppml_airport_category_support.csv",
    )
    return pd.DataFrame(rows), audit


def band_propagation(bands):
    rows = []
    for (sample, g), d in bands.groupby(["sample", "industry"]):
        x = d["index"].to_numpy()
        lo = d.plus_bonf_lower.to_numpy()
        hi = d.plus_bonf_upper.to_numpy()
        for c, h in [(1.5, 0.8), (2.0, 0.8), (3.0, 0.8), (2.0, 0.5), (3.0, 0.5)]:
            rows.append(
                dict(
                    sample=sample,
                    industry=g,
                    cap=c,
                    floor=h,
                    months=len(x),
                    K_point=int(np.sum(c * x >= h)),
                    K_lower_within_band=int(np.sum(c * lo >= h)),
                    K_upper_within_band=int(np.sum(c * hi >= h)),
                    x_min_point=float(x.min()),
                    x_min_band_lower=float(lo.min()),
                    x_min_band_upper=float(hi.min()),
                    hmax_point=min(1.0, c * x.min()),
                    hmax_band_lower=min(1.0, c * lo.min()),
                    hmax_band_upper=min(1.0, c * hi.min()),
                    classification="feasible throughout band"
                    if c * lo.min() >= h
                    else (
                        "infeasible throughout band"
                        if c * hi.min() < h
                        else "uncertain within simultaneous band"
                    ),
                    scope="approximate Bonferroni t bands using V_ID+V_YM; not exact small-sample coverage or future probability",
                )
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--bootstrap-reps", type=int, default=4999)
    args = ap.parse_args()
    out = args.project / "results/fe"
    out.mkdir(parents=True, exist_ok=True)
    inp = args.project / "data/panel"
    full = pd.read_csv(inp / "store_month_panel.csv")
    original = pd.read_csv(inp / "regression_sample.csv")
    matched_path = args.project / "data/traffic" / "matched_positive_analysis_sample.csv"
    matched = pd.read_csv(matched_path) if matched_path.exists() else None
    checks = [
        ("original_rows", len(original), 3426),
        ("original_IDs", original.store_id.nunique(), 113),
        ("all_monthly_rows", len(full), 5012),
    ]
    for name, value, target in checks:
        CHECKS.append(dict(check=name, value=value, target=target, passed=value == target))
    band_frames = []
    annual = []
    samples = {"original": original}
    if matched is not None:
        samples["passenger_matched"] = matched
    for label, d in samples.items():
        print("OLS annual:", label, flush=True)
        est, _ = fit_ols_sample(d, label, out, args.bootstrap_reps, False)
        annual.append(est)
        print("OLS monthly:", label, flush=True)
        _, bands = fit_ols_sample(d, label, out, args.bootstrap_reps, True)
        band_frames.append(bands)
    yearly = pd.concat(annual, ignore_index=True)
    write_csv(yearly, out / "all_annual_estimates.csv")
    bands = pd.concat(band_frames, ignore_index=True)
    write_csv(bands, out / "all_monthly_simultaneous_bands.csv")
    write_csv(band_propagation(bands), out / "feasibility_band_propagation.csv")
    old = pd.read_csv(args.project / "data/indices/original_year_estimates.csv")
    diffs = []
    for _, r in yearly[
        (yearly["sample"] == "original")
        & yearly.outcome.isin(["sales", "transactions", "avg_ticket"])
    ].iterrows():
        g = {v: k for k, v in LABELS.items()}[r.industry]
        rr = old[(old.industry == g) & (old.year.astype(str) == r.period)].iloc[0]
        diffs.append(
            dict(
                industry=r.industry,
                period=r.period,
                outcome=r.outcome,
                old=float(rr["coef_" + r.outcome]),
                new=r.coefficient,
                difference=r.coefficient - float(rr["coef_" + r.outcome]),
            )
        )
    write_csv(diffs, out / "original_coefficient_reproduction.csv")
    md = max(abs(r["difference"]) for r in diffs)
    CHECKS.append(dict(check="original_coefficient_reproduction", value=md, passed=md < 1e-7))

    previous_dir = args.project / "results/traffic"
    reproduction = []
    for frequency, filename in [
        ("annual", "year_fixed_effects_results.csv"),
        ("monthly", "monthly_fixed_effects_results.csv"),
    ]:
        pp = previous_dir / filename
        if matched is None or not pp.exists():
            continue
        previous = pd.read_csv(pp)
        previous = previous.loc[
            previous["sample"]
            == ("matched_positive" if frequency == "annual" else "matched_positive_monthly")
        ].copy()
        previous["industry"] = previous.industry.map(LABELS)
        previous["outcome"] = previous.outcome.replace({"ticket": "avg_ticket"})
        previous["period"] = previous.period.astype(str)
        current = pd.read_csv(out / f"passenger_matched_{frequency}_estimates.csv")
        current["period"] = current.period.astype(str)
        comparison = current.merge(
            previous, on=["industry", "period", "outcome"], suffixes=("_new", "_old")
        )
        for _, r in comparison.iterrows():
            reproduction.append(
                dict(
                    frequency=frequency,
                    industry=r.industry,
                    period=r.period,
                    outcome=r.outcome,
                    coefficient_difference=r.coefficient_new - r.coefficient_old,
                    se_difference=r.se_two_way_new - r.se_two_way_old,
                    invalid_variance_flag_equal=bool(
                        r.nonpositive_variance == r.negative_variance_flag
                    ),
                )
            )
    if reproduction:
        rr = pd.DataFrame(reproduction)
        write_csv(rr, out / "passenger_matched_reproduction.csv")
        CHECKS.append(
            dict(
                check="matched_coefficient_reproduction",
                value=float(rr.coefficient_difference.abs().max()),
                passed=bool(rr.coefficient_difference.abs().max() < 1e-7),
            )
        )
        CHECKS.append(
            dict(
                check="matched_SE_reproduction",
                value=float(rr.se_difference.abs().max()),
                passed=bool(rr.se_difference.abs().max() < 1e-7),
            )
        )
        CHECKS.append(
            dict(
                check="matched_invalid_variance_flags",
                value=int(rr.invalid_variance_flag_equal.sum()),
                target=len(rr),
                passed=bool(rr.invalid_variance_flag_equal.all()),
            )
        )
    ppml_specs = {
        "original_positive": original,
        "retained_IDs_observed_nonnegative": full.loc[full.store_id.isin(original.store_id)].copy(),
        "all_observed_nonnegative": full,
    }
    if matched is not None:
        ppml_specs["passenger_matched_positive"] = matched
    pp = []
    diag = []
    for label, d in ppml_specs.items():
        print("PPML:", label, flush=True)
        est, dd = fit_ppml_sample(d, label, out)
        pp.append(est)
        diag.append(dd)
    write_csv(pd.concat(pp, ignore_index=True), out / "all_ppml_estimates.csv")
    write_csv(diag, out / "all_ppml_diagnostics.csv")
    write_csv(CHECKS, out / "numerical_checks.csv")
    manifest = dict(
        bootstrap_repetitions=args.bootstrap_reps,
        bootstrap_scope="one-way store WCR only, separate sensitivity",
        two_way_covariance="store + year-month - intersection, full-rank CR1",
        t_df="minimum(store clusters, year-month clusters)-1",
        path_bands="Bonferroni over all 87 monthly sales coefficients within each sample; Vplus=Vstore+Vyearmonth",
        no_imputation=True,
        PPML_negative_values="excluded, not set to zero",
        PPML_sample_support="zero-only ID FE and singleton exclusions and LP separation audit reported",
        checks_all_passed=all(bool(c["passed"]) for c in CHECKS),
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
        input_sha256={
            str(p.relative_to(args.project)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [inp / "store_month_panel.csv", inp / "regression_sample.csv", matched_path]
            if p.exists()
        },
    )
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
