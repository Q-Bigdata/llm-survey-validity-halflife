"""Extended statistical analyses for the monthly consumer-expectation arm (TWFE, staggered DiD, persistence, volatility).
Usage: python3 a5_monthly_revision.py <WORK_DIR> [B]
  WORK_DIR holds results/ from a4_analysis*.py (monthly_merged_rep1.csv, models.csv, monthly_structure_fn.csv),
  pred_monthly.csv and truth_monthly.csv from a4_parse.py.
Writes results_rev/mon_*.csv and results_rev/rev_monthly.json."""
import json, sys, os, numpy as np, pandas as pd
from datetime import date, timedelta
W = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
OUT = f'{W}/results_rev'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261215)
R = {}
def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); X = np.c_[np.ones_like(x), x]; return float(np.linalg.lstsq(X, y, rcond=None)[0][1])
models = pd.read_csv(f'{W}/results/models.csv', parse_dates=['cutoff', 'train_cutoff']); LAB = dict(zip(models.model, models.label))
CUT = dict(zip(models.model, models.cutoff.dt.date)); TCUT = dict(zip(models.model, models.train_cutoff.dt.date))
mm = pd.read_csv(f'{W}/results/monthly_merged_rep1.csv', parse_dates=['rel']); mm['rel'] = mm.rel.dt.date
mp = pd.read_csv(f'{W}/pred_monthly.csv'); tm = pd.read_csv(f'{W}/truth_monthly.csv')
tm = tm[tm.month <= '2026-09']
scale = mm.drop_duplicates('series').set_index('series').scale
SF = pd.read_csv(f'{W}/results/monthly_structure_fn.csv')
def second_monday(y, m):
    d = date(y, m, 1); return d + timedelta(days=(7 - d.weekday()) % 7) + timedelta(days=7)
def release(s, month):
    y, m = map(int, month.split('-'))
    if s.startswith('sce'): return second_monday(y + (m == 12), m % 12 + 1)
    return date(y, m, 26)
mm['t'] = [int(x[:4]) * 12 + int(x[5:7]) - 1 for x in mm.month]
mm['k_train'] = [(r - TCUT[m]).days / 30.44 for r, m in zip(mm.rel, mm.model)]
# self-reported horizon per model x series (end of the reported month); used as an alternative clock
def ym_end(x):
    try:
        y, m = int(str(x)[:4]), int(str(x)[5:7]); return date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    except Exception: return None
sr = mm.drop_duplicates(['model', 'series']).set_index(['model', 'series']).last_known_month.map(ym_end)
mm['self_end'] = [sr.get((m, s)) for m, s in zip(mm.model, mm.series)]
mm['k_self'] = [(r - e).days / 30.44 if e is not None else np.nan for r, e in zip(mm.rel, mm.self_end)]
STRONGM = mm[mm.k < -18].groupby('model').z2.mean().sort_values().index[:7].tolist()
R['monthly_mature_strong_models'] = [LAB[m] for m in STRONGM]
# ================================================================= 0. composition by horizon bin
BE = [0, 3, 6, 9, 12, 15, 24]; BL_ = ['0-3', '3-6', '6-9', '9-12', '12-15', '15-24']
post = mm[mm.k > 0].copy(); post['hb'] = pd.cut(post.k, BE, labels=BL_)
comp = post.groupby('hb', observed=True).agg(n_rows=('z2', 'size'), n_models=('model', 'nunique'), kbar=('k', 'mean')).reset_index()
comp['models'] = [', '.join(sorted(LAB[m] for m in post[post.hb == b].model.unique())) for b in comp.hb]
comp.to_csv(f'{OUT}/mon_bin_composition.csv', index=False); R['bin_composition'] = comp.to_dict('records')
# ================================================================= 1. persistence per model, matched to each model's release dates
pers = []
tmr = tm.copy(); tmr['rel'] = [release(s, x) for s, x in zip(tmr.series, tmr.month)]
def persist_rows(cutmap, kcol):
    out = []
    for (m, s), d in mm.groupby(['model', 'series']):
        known = tmr[(tmr.series == s) & (tmr.rel <= cutmap[m])]
        if known.empty: continue
        last = known.sort_values('month').iloc[-1].truth
        for _, r in d[d[kcol] > 0].iterrows():
            out.append(dict(model=m, series=s, month=r.month, k=r[kcol], e_model=r.z, e_persist=(last - r.truth) / r.scale))
    return pd.DataFrame(out)
PR = persist_rows(CUT, 'k'); PR.to_csv(f'{OUT}/mon_persistence_rows.csv', index=False)
def pm_table(PR):
    rows = []
    for m, d in PR.groupby('model'):
        d = d.assign(dl=d.e_model ** 2 - d.e_persist ** 2); S = d.series.unique(); grp = {s: x.dl.values for s, x in d.groupby('series')}
        bs = [np.mean(np.concatenate([grp[s] for s in rng.choice(S, len(S))])) for _ in range(1000)]
        # moving-block bootstrap over calendar months (blocks of 3), resampling the same months for all series
        mos = np.array(sorted(d.month.unique())); nb = int(np.ceil(len(mos) / 3)); gm = {mo: x.dl.values for mo, x in d.groupby('month')}
        bm = []
        for _ in range(1000):
            st = rng.integers(0, max(1, len(mos) - 2), nb); sel = np.concatenate([mos[i:i + 3] for i in st])[:len(mos)]
            bm.append(np.mean(np.concatenate([gm[x] for x in sel])))
        rows.append(dict(model=m, label=LAB[m], n=len(d), months=int(d.month.nunique()), mse_model=float((d.e_model ** 2).mean()), mse_persist=float((d.e_persist ** 2).mean()),
                         diff=float(d.dl.mean()), ci_series=ci(bs), ci_monthblock=ci(bm)))
    return pd.DataFrame(rows)
PM = pm_table(PR); PM.to_csv(f'{OUT}/mon_persistence_per_model.csv', index=False)
R['persistence_per_model'] = PM.round(4).to_dict('records')
R['persistence_pooled'] = dict(model=float((PR.e_model ** 2).mean()), persist=float((PR.e_persist ** 2).mean()), n=int(len(PR)))
R['persistence_models_beaten'] = int((PM['diff'] > 0).sum())
R['persistence_models_beaten_ci_excludes0'] = int(sum(1 for c in PM.ci_series if c[0] > 0))
PRt = persist_rows(TCUT, 'k_train'); PMt = pm_table(PRt)
R['persistence_training_cutoff'] = dict(models_beaten=int((PMt['diff'] > 0).sum()), pooled_model=float((PRt.e_model ** 2).mean()), pooled_persist=float((PRt.e_persist ** 2).mean()))
# ================================================================= 2. calendar-adjusted step and kink (two-way fixed effects)
def demean2(X, a, b, it=500, tol=1e-11):
    X = X.astype(float).copy(); na, nb = a.max() + 1, b.max() + 1; ca = np.bincount(a, minlength=na); cb = np.bincount(b, minlength=nb)
    for _ in range(it):
        X0 = X.copy()
        X -= (np.stack([np.bincount(a, X[:, j], na) for j in range(X.shape[1])], 1) / ca[:, None])[a]
        X -= (np.stack([np.bincount(b, X[:, j], nb) for j in range(X.shape[1])], 1) / cb[:, None])[b]
        if np.max(np.abs(X - X0)) < tol: break
    return X
def stepkink(d, kcol='k', yv='az', spec='step+kink'):
    d = d[np.isfinite(d[kcol])]
    a = pd.factorize(d.model.astype(str) + '|' + d.series.astype(str))[0]; b = pd.factorize(d.series.astype(str) + '|' + d.month)[0]
    k = d[kcol].values; cols = [d[yv].values]
    if 'step' in spec: cols.append((k > 0).astype(float))
    if 'kink' in spec: cols.append(np.maximum(0, k))
    X = demean2(np.column_stack(cols), a, b)
    return np.linalg.lstsq(X[:, 1:], X[:, 0], rcond=None)[0]
def pigeon(d, fn, B):
    S = d.series.unique(); Mo = d.model.unique(); grp = {k: v for k, v in d.groupby(['series', 'model'])}; out = []
    for _ in range(B):
        parts = []
        for i, s in enumerate(rng.choice(S, len(S))):
            for j, m in enumerate(rng.choice(Mo, len(Mo))):
                p = grp.get((s, m))
                if p is None: continue
                p = p.copy(); p['series'] = f'{s}#{i}'; p['model'] = f'{m}#{j}'; parts.append(p)
        out.append(fn(pd.concat(parts)))
    return np.array(out)
BK = min(B, 300)
sk = {}
for kcol in ['k', 'k_train', 'k_self']:
    for yv in ['az', 'z2']:
        est = stepkink(mm, kcol, yv); bb = pigeon(mm, lambda d: stepkink(d, kcol, yv), BK)
        sk[f'{kcol}|{yv}'] = dict(step=float(est[0]), step_ci=ci(bb[:, 0]), kink_per_month=float(est[1]), kink_ci=ci(bb[:, 1]))
est = stepkink(mm, 'k', 'az', 'step'); bb = pigeon(mm, lambda d: stepkink(d, 'k', 'az', 'step'), BK)
sk['k|az|step only'] = dict(step=float(est[0]), step_ci=ci(bb[:, 0]))
est = stepkink(mm, 'k', 'az', 'kink'); bb = pigeon(mm, lambda d: stepkink(d, 'k', 'az', 'kink'), BK)
sk['k|az|kink only'] = dict(kink_per_month=float(est[0]), kink_ci=ci(bb[:, 0]))
R['twfe_step_kink'] = sk
# published within-model adjacent-bin step for reference, and its pre-period analogue
ML = ['<-18', '-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12', '>12']; EDG = [-1e9, -18, -12, -6, 0, 3, 6, 9, 12, 1e9]
def prof(d, kcol='k', ref='<-18'):
    d = d.copy(); d['mb'] = pd.cut(d[kcol], EDG, labels=ML, right=False)
    rf = d[d.mb == ref].groupby(['model', 'series']).az.mean().rename('ref'); d = d.join(rf, on=['model', 'series']); d['dv'] = d.az - d.ref
    return d.groupby('mb', observed=False).dv.mean().reindex(ML).values
# ================================================================= 3. balanced cohorts (fixed model sets)
COH = {'early (cutoff Jan-Aug 2025; 5 models)': [m for m in models.model if CUT[m] <= date(2025, 8, 31)],
       'Jan 2026 (4 models)': [m for m in models.model if CUT[m] == date(2026, 1, 31)]}
EDGc = [-18, -12, -6, 0, 3, 6, 9, 12]; LBc = ['-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12']
coh = {}
for name, mods in COH.items():
    d = mm[mm.model.isin(mods)].copy(); kmax = d.groupby('model').k.max().min(); d = d[(d.k >= -18) & (d.k < min(12, kmax))]
    d['cb'] = pd.cut(d.k, EDGc, labels=LBc, right=False)
    def cprof(d):
        rf = d[d.cb == '-6..0'].groupby(['model', 'series']).az.mean().rename('ref'); x = d.join(rf, on=['model', 'series'])
        return (x.az - x.ref).groupby(x.cb, observed=False).mean().reindex(LBc).values
    est = cprof(d); S = d.series.unique(); grp = {s: x for s, x in d.groupby('series')}; bb = []
    for _ in range(B):
        parts = [grp[s].assign(series=f'{s}#{i}') for i, s in enumerate(rng.choice(S, len(S)))]; bb.append(cprof(pd.concat(parts)))
    bb = np.array(bb)
    coh[name] = dict(models=[LAB[m] for m in mods], max_common_k=float(kmax), profile={l: dict(est=float(e), ci=ci(bb[:, i])) for i, (l, e) in enumerate(zip(LBc, est)) if np.isfinite(e)})
R['balanced_cohorts'] = coh
# ================================================================= 4. staggered comparison with not-yet-treated models (Callaway-Sant'Anna style)
def cs_att(d, kcol='k', cutmap=CUT, base_len=3, emin=-12, emax=16):
    d = d[['model', 'series', 't', kcol, 'az']].rename(columns={kcol: 'kk'})
    first = d[d.kk > 0].groupby('model').t.min()                  # first treated data month of each model
    cohorts = first.groupby(first).apply(lambda x: list(x.index))
    Y = d.set_index(['model', 'series', 't']).az
    out = {}
    for Tg, mods in cohorts.items():
        base_t = list(range(Tg - base_len, Tg))
        for e in range(emin, emax + 1):
            t = Tg + e
            if e >= -base_len and e < 0: continue
            ctrl = [m for m in first.index if first[m] > max(t, Tg - 1) and m not in mods]
            if not ctrl: continue
            def chg(ms):
                vals = []
                for m in ms:
                    for s in d.series.unique():
                        try: yt = Y.loc[(m, s, t)]
                        except KeyError: continue
                        b = [Y.get((m, s, tt), np.nan) for tt in base_t]; b = np.nanmean(b) if np.isfinite(b).any() else np.nan
                        if np.isfinite(b): vals.append(yt - b)
                return np.mean(vals) if vals else np.nan, len(vals)
            a_t, n_t = chg(mods); a_c, n_c = chg(ctrl)
            if np.isfinite(a_t) and np.isfinite(a_c): out[(Tg, e)] = (a_t - a_c, len(mods), n_t)
    rows = pd.DataFrame([dict(Tg=k[0], e=k[1], att=v[0], w=v[1]) for k, v in out.items()])
    agg = rows.groupby('e').apply(lambda x: np.average(x.att, weights=x.w)) if len(rows) else pd.Series(dtype=float)
    return agg, rows
def cs_summary(agg):
    pre = agg[agg.index < -3].mean(); p03 = agg[(agg.index >= 0) & (agg.index <= 2)].mean(); p36 = agg[(agg.index >= 3) & (agg.index <= 5)].mean()
    p6p = agg[(agg.index >= 6) & (agg.index <= 11)].mean(); p12 = agg[agg.index >= 12].mean()
    return np.array([pre, p03, p36, p6p, p12])
CSL = ['pre (e<=-4, placebo)', 'e 0-2', 'e 3-5', 'e 6-11', 'e >=12']
for kcol, tag in [('k', 'reliable'), ('k_train', 'training')]:
    agg, rows = cs_att(mm, kcol); est = cs_summary(agg)
    S = mm.series.unique(); grp = {s: x for s, x in mm.groupby('series')}; bb = []
    for _ in range(min(B, 200)):
        parts = [grp[s].assign(series=f'{s}#{i}') for i, s in enumerate(rng.choice(S, len(S)))]
        a, _ = cs_att(pd.concat(parts), kcol); bb.append(cs_summary(a))
    bb = np.array(bb)
    R[f'staggered_not_yet_treated_{tag}'] = {l: dict(est=float(e), ci=ci(bb[:, i])) for i, (l, e) in enumerate(zip(CSL, est))}
    pd.DataFrame({'e': agg.index, 'att': agg.values}).to_csv(f'{OUT}/mon_staggered_att_{tag}.csv', index=False)
# ================================================================= 5. knowledge horizon: hinge on calendar-adjusted squared error; held-out clock comparison
mm['ms_mean'] = mm.groupby(['series', 'month']).z2.transform('sum'); mm['ms_n'] = mm.groupby(['series', 'month']).z2.transform('size')
mm['z2_cal'] = mm.z2 - (mm.ms_mean - mm.z2) / (mm.ms_n - 1)           # minus the mean of the other models for the same series-month
TMIN, TMAX = mm.t.min() + 3, mm.t.max() - 2
def hinge_fit(d, y='z2_cal', taus=None):
    yy = d[y].values - d.groupby('series')[y].transform('mean').values; t = d.t.values; best = None
    for tau in (taus if taus is not None else range(TMIN, TMAX + 1)):
        X = np.c_[np.ones(len(d)), np.maximum(0, t - tau)]; c = np.linalg.lstsq(X, yy, rcond=None)[0]; r = yy - X @ c; s = float(r @ r)
        if best is None or s < best[0]: best = (s, tau, c[1])
    return best
def sse_at(d, tau, y='z2_cal'):
    yy = d[y].values - d.groupby('series')[y].transform('mean').values; X = np.c_[np.ones(len(d)), np.maximum(0, d.t.values - tau)]
    r = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]; return float(r @ r)
hz = []
for m, d in mm.groupby('model'):
    s, tau, b = hinge_fit(d); S = d.series.unique(); grp = {x: y for x, y in d.groupby('series')}
    bt = [hinge_fit(pd.concat([grp[x].assign(series=f'{x}#{i}') for i, x in enumerate(rng.choice(S, len(S)))]))[1] for _ in range(200)]
    c = CUT[m]; ct = c.year * 12 + c.month - 1; st = np.nanmedian([e.year * 12 + e.month - 1 for e in d.drop_duplicates('series').self_end if e is not None])
    hz.append(dict(model=m, label=LAB[m], cutoff_t=ct, tau=tau, slope=b, tau_ci=ci(bt), boundary_low=tau <= TMIN, boundary_high=tau >= TMAX, self_t=st, lag_tau=tau - ct, lag_self=st - ct))
HZ = pd.DataFrame(hz); HZ.to_csv(f'{OUT}/mon_horizon_hinge_z2cal.csv', index=False)
lag = HZ.lag_tau.values; lagc = np.where(HZ.boundary_low, -np.inf, lag)
R['horizon_hinge_z2cal'] = dict(search_range=[int(TMIN), int(TMAX)], n_boundary_low=int(HZ.boundary_low.sum()), n_boundary_high=int(HZ.boundary_high.sum()),
                                median_lag_all14_boundary_as_lower_bound=float(np.median(lagc)) if np.isfinite(np.median(lagc)) else 'below search range',
                                median_lag_interior=float(np.median(HZ[~HZ.boundary_low & ~HZ.boundary_high].lag_tau)), n_interior=int((~HZ.boundary_low & ~HZ.boundary_high).sum()),
                                median_self_lag=float(HZ.lag_self.median()))
# held-out comparison of clocks: estimate tau on half the series, score SSE on the other half against the documented cutoff and the self-report
wins = {'estimated': 0, 'cutoff': 0, 'self': 0}; rel = []
S_all = mm.series.unique()
for rep in range(100):
    A = set(rng.choice(S_all, len(S_all) // 2, replace=False))
    for m, d in mm.groupby('model'):
        dA, dB = d[d.series.isin(A)], d[~d.series.isin(A)]
        tA = hinge_fit(dA)[1]; c = CUT[m]; ct = c.year * 12 + c.month - 1
        st = np.nanmedian([e.year * 12 + e.month - 1 for e in dA.drop_duplicates('series').self_end if e is not None])
        sc = {'estimated': sse_at(dB, tA), 'cutoff': sse_at(dB, ct), 'self': sse_at(dB, st)}
        wins[min(sc, key=sc.get)] += 1; rel.append(dict(rep=rep, model=m, **sc))
REL = pd.DataFrame(rel)
R['horizon_heldout'] = dict(n_comparisons=int(len(REL)), wins=wins, mean_sse_ratio_estimated_vs_cutoff=float((REL.estimated / REL.cutoff).mean()),
                            mean_sse_ratio_self_vs_cutoff=float((REL.self / REL.cutoff).mean()))
# ================================================================= 6. structure functions: scaling, nugget, mean reversion, period sensitivity
hist = tm.copy()
def sfun(y, K=24): return np.array([np.mean((y[k:] - y[:-k]) ** 2) for k in range(1, K + 1)])
sfr = []; SFV = {}
for s, h in hist.groupby('series'):
    h = h.sort_values('month'); sc = scale[s]
    full = h[(h.month >= '2013-06') & (h.month <= '2022-12')].truth.values / sc
    prec = h[(h.month >= '2013-06') & (h.month <= '2019-12')].truth.values / sc
    postw = h[(h.month >= '2023-01') & (h.month <= '2026-09')].truth.values / sc
    Df, Dp, Dw = sfun(full), sfun(prec), sfun(postw, 12)
    SFV[s] = dict(full=Df, precovid=Dp, post=Dw)
    ks = np.arange(1, 13); alpha = slope(np.log(ks), np.log(Df[:12])); c = np.polyfit(ks, Df[:12], 1)
    x = prec - prec.mean(); ar1 = float(np.sum(x[1:] * x[:-1]) / np.sum(x[:-1] ** 2))
    sfr.append(dict(series=s, D12_full=float(Df[11]), D12_precovid=float(Dp[11]), D12_post2023=float(Dw[11]), scaling_exponent=alpha, nugget=float(c[1]), v2_linear=float(c[0]),
                    v2_D12=float(Df[11] / 12), v2_D12_precovid=float(Dp[11] / 12), ar1_precovid=ar1, D24_over_D12=float(Df[23] / Df[11])))
SFR = pd.DataFrame(sfr); SFR.to_csv(f'{OUT}/mon_structure_diagnostics.csv', index=False)
R['structure_function'] = dict(median_scaling_exponent=float(SFR.scaling_exponent.median()), n_exponent_below_0p8=int((SFR.scaling_exponent < 0.8).sum()),
                               median_nugget_share_of_D1=float((SFR.nugget / [SFV[s]['full'][0] for s in SFR.series]).median()),
                               median_ratio_post2023_to_hist_D12=float((SFR.D12_post2023 / SFR.D12_full).median()),
                               median_ratio_precovid_to_full_D12=float((SFR.D12_precovid / SFR.D12_full).median()))
# ================================================================= 7. volatility law: forecasts with model-matched floors and competing benchmarks
s0_pool = mm[(mm.k > -12) & (mm.k <= 0)].groupby('series').z2.mean()
s0_ms = mm[(mm.k > -12) & (mm.k <= 0)].groupby(['model', 'series']).z2.mean()
post['s0_pool'] = post.series.map(s0_pool); post['s0_ms'] = [s0_ms.get((m, s), np.nan) for m, s in zip(post.model, post.series)]
def Dk(s, k, which='full'):
    D = SFV[s][which]; kk = np.arange(0, len(D) + 1); return float(np.interp(k, kk, np.r_[0.0, D]))
post['D'] = [Dk(s, k) for s, k in zip(post.series, post.k)]; post['D_pre'] = [Dk(s, k, 'precovid') for s, k in zip(post.series, post.k)]
# anchoring slope with leave-one-series-out, for an out-of-sample (1-beta)^2 factor
anc = pd.read_csv(f'{W}/results/monthly_anchor.csv')
beta_loso = {s: slope(anc[anc.series != s].dtrue, anc[anc.series != s].dpred) for s in anc.series.unique()}
R['anchor_slope_loso'] = dict(full=slope(anc.dtrue, anc.dpred), min=float(min(beta_loso.values())), max=float(max(beta_loso.values())),
                              argmin=min(beta_loso, key=beta_loso.get), argmax=max(beta_loso, key=beta_loso.get))
post['bfac'] = post.series.map(lambda s: (1 - beta_loso[s]) ** 2)
# common horizon trend in excess error, fitted leaving out the series being scored
ex = post.assign(ex=post.z2 - post.s0_ms).dropna(subset=['ex'])
ctr = {s: float(np.sum(ex[ex.series != s].k * ex[ex.series != s].ex) / np.sum(ex[ex.series != s].k ** 2)) for s in post.series.unique()}
post['ctrend'] = post.series.map(ctr)
FC = {'F1 pooled floor + D (published)': post.s0_pool + post.D, 'F2 pooled floor': post.s0_pool,
      'F3 matched floor + D': post.s0_ms + post.D, 'F4 matched floor (no growth)': post.s0_ms,
      'F5 matched floor + (1-beta)^2 D, beta out of series': post.s0_ms + post.bfac * post.D,
      'F6 matched floor + common trend (out of series)': post.s0_ms + post.ctrend * post.k,
      'F7 matched floor + D pre-COVID': post.s0_ms + post.D_pre}
for k_, v in FC.items(): post[k_] = v
post.to_csv(f'{OUT}/mon_post_rows_forecasts.csv', index=False)
def score_cells(d, level):
    keys = ['series', 'hb'] if level == 'series_bin' else ['model', 'series', 'hb']
    c = d.groupby(keys, observed=True).agg(obs=('z2', 'mean'), n=('z2', 'size'), **{k_: (k_, 'mean') for k_ in FC}).reset_index()
    return c[c.n >= 3]
res = {}
for level in ['series_bin', 'model_series_bin']:
    c = score_cells(post.dropna(subset=['s0_ms']), level); sres = {}
    for k_ in FC:
        lo = np.log(c.obs.clip(lower=1e-4)); lp = np.log(c[k_].clip(lower=1e-4))
        sres[k_] = dict(log_corr=float(np.corrcoef(lo, lp)[0, 1]), rmse_log=float(np.sqrt(np.mean((lo - lp) ** 2))), mae=float(np.mean(np.abs(c.obs - c[k_]))),
                        within_series_log_corr=float(np.corrcoef(lo - lo.groupby(c.series).transform('mean'), lp - lp.groupby(c.series).transform('mean'))[0, 1]))
    # paired loss differences versus the no-growth matched floor (F4), bootstrap over series
    S = c.series.unique(); gs = {s: x for s, x in c.groupby('series')}
    for k_ in FC:
        if k_.startswith('F4'): continue
        def dl(x): return np.mean((np.log(x.obs.clip(lower=1e-4)) - np.log(x[k_].clip(lower=1e-4))) ** 2 - (np.log(x.obs.clip(lower=1e-4)) - np.log(x['F4 matched floor (no growth)'].clip(lower=1e-4))) ** 2)
        bb = [dl(pd.concat([gs[s] for s in rng.choice(S, len(S))])) for _ in range(1000)]
        sres[k_]['sq_log_loss_minus_F4'] = dict(est=float(dl(c)), ci=ci(bb))
        sres[k_]['series_where_better_than_F4'] = int(sum(dl(gs[s]) < 0 for s in S))
    sres['n_cells'] = int(len(c)); res[level] = sres
    c.to_csv(f'{OUT}/mon_forecast_cells_{level}.csv', index=False)
R['law_forecast_comparison'] = res
# excess error versus drift at the model x series x bin level
c = score_cells(post.dropna(subset=['s0_ms']), 'model_series_bin'); c['ex'] = c.obs - c['F4 matched floor (no growth)']; c['Dc'] = c['F3 matched floor + D'] - c['F4 matched floor (no growth)']
gs = {k: x for k, x in c.groupby('series')}; S = list(gs)
def exslope(x): return slope(x.Dc, x.ex)
bb = []
for _ in range(1000):
    xs = pd.concat([gs[S[i]] for i in rng.choice(len(S), len(S))]); bb.append(exslope(xs))
R['excess_on_drift_slope'] = dict(est=exslope(c), ci=ci(bb), note='slope of observed minus model-matched floor on predicted drift D(k); the minimal model implies (1-beta)^2')
R['excess_vs_drift_by_bin'] = c.groupby('hb', observed=True).apply(lambda x: pd.Series({'obs_excess': x.ex.mean(), 'pred_drift': x.Dc.mean(), 'n_cells': len(x)})).reset_index().round(4).to_dict('records')
# corrected ratio comparison (total MSE at beta=0.21 relative to beta=0)
pv = pd.read_csv(f'{W}/results/monthly_pred_vs_obs_mse.csv'); s0p = pv.series.map(s0_pool); Dp = pv.pred - s0p
b_ = R['anchor_slope_loso']['full']
R['ratio_check'] = dict(median_obs_over_pred=float((pv.obs / pv.pred).median()), mean_obs_over_pred=float((pv.obs / pv.pred).mean()),
                        implied_total_ratio_median=float(((s0p + (1 - b_) ** 2 * Dp) / (s0p + Dp)).median()), beta=b_)
# ================================================================= 8. half-lives: all conventions, observed crossings within support, model-specific
hl = pd.read_csv(f'{W}/results/monthly_halflife_series.csv')
hl['v2_pre'] = hl.series.map(SFR.set_index('series').v2_D12_precovid); hl['h_rw_pre'] = hl.sigma0_sq / hl.v2_pre
hl['mean_excess_post'] = [float((post[post.series == s].z2 - hl.set_index('series').sigma0_sq[s]).mean()) for s in hl.series]
# matched observed crossing: first horizon bin whose model-matched observed MSE reaches twice the matched floor
cr = []
for s, x in score_cells(post.dropna(subset=['s0_ms']), 'model_series_bin').groupby('series'):
    xb = x.groupby('hb', observed=True)[['obs', 'F4 matched floor (no growth)']].mean()
    hit = xb[xb.obs >= 2 * xb['F4 matched floor (no growth)']]
    cr.append(dict(series=s, crossing_bin=str(hit.index[0]) if len(hit) else 'not within support', max_bin=str(xb.index[-1])))
hl = hl.merge(pd.DataFrame(cr), on='series'); hl.to_csv(f'{OUT}/mon_halflife_reconciled.csv', index=False)
def med_inf(v):
    v = np.sort(np.where(np.isfinite(v), v, np.inf)); n = len(v); return float((v[n // 2 - 1] + v[n // 2]) / 2) if n % 2 == 0 else float(v[n // 2])
fin = hl[np.isfinite(hl.h_obs)]
R['halflife_medians'] = dict(h_rw_all16=float(hl.h_pred_rw.median()), h_rw_finite13=float(fin.h_pred_rw.median()), h_rw_precovid_all16=float(hl.h_rw_pre.median()),
                             h_D_all16_with_inf=med_inf(hl.h_pred_struct.values), h_obs_all16_with_inf=med_inf(hl.h_obs.values), h_obs_finite13=float(fin.h_obs.median()),
                             n_h_obs_infinite=int((~np.isfinite(hl.h_obs)).sum()), n_h_obs_beyond_20m=int((hl.h_obs > 20).sum()),
                             spearman_hrw_hobs_all16=float(pd.Series(hl.h_pred_rw).corr(pd.Series(hl.h_obs.replace(np.inf, 1e9)), method='spearman')),
                             n_crossing_within_support=int((hl.crossing_bin != 'not within support').sum()))
# model-specific monthly half-lives (matched floor / v2) and tolerance horizons
msh = []
for (m, s), v in s0_ms.items():
    v2 = SFR.set_index('series').v2_D12[s]; msh.append(dict(model=m, label=LAB[m], series=s, s0=v, h=v / v2, tol05=max(0.0, (0.25 - v) / v2) if v < 0.25 else 0.0))
MSH = pd.DataFrame(msh); MSH.to_csv(f'{OUT}/mon_halflife_by_model.csv', index=False)
R['halflife_by_model_median_months'] = {LAB[m]: float(x.h.median()) for m, x in MSH.groupby('model')}
R['tolerance_0p5SD'] = {LAB[m]: dict(share_series_already_beyond=float((x.s0 >= 0.25).mean()), median_months_rest=float(x[x.s0 < 0.25].tol05.median()) if (x.s0 < 0.25).any() else None) for m, x in MSH.groupby('model')}
# ================================================================= 9. monthly anchoring decomposition and own-estimate carry-forward
dec = []
for (m, s), d in mm.groupby(['model', 'series']):
    pre = d[d.k <= 0]
    if pre.empty: continue
    c0 = pre.sort_values('k').iloc[-1]
    for _, r in d[d.k > 0].iterrows():
        A = (c0.pred - c0.truth) / r.scale; U = (r.pred - c0.pred) / r.scale; X = (r.truth - c0.truth) / r.scale
        dec.append(dict(model=m, series=s, k=r.k, A=A, U=U, X=X))
DC = pd.DataFrame(dec); DC['hb'] = pd.cut(DC.k, BE, labels=BL_)
dsum = DC.groupby('hb', observed=True).apply(lambda x: pd.Series({'mse': ((x.A + x.U - x.X) ** 2).mean(), 'A2': (x.A ** 2).mean(), 'missed': ((x.U - x.X) ** 2).mean(),
                                                                   'cross': (2 * x.A * (x.U - x.X)).mean(), 'own_carry': ((x.A - x.X) ** 2).mean(), 'X2': (x.X ** 2).mean()})).reset_index()
dsum.to_csv(f'{OUT}/mon_anchor_decomposition.csv', index=False); R['anchor_decomposition'] = dsum.round(4).to_dict('records')
R['anchor_overall'] = dict(mse=float(((DC.A + DC.U - DC.X) ** 2).mean()), own_carry=float(((DC.A - DC.X) ** 2).mean()), A2=float((DC.A ** 2).mean()))
# ================================================================= 10. intervals: coverage, width and interval score within fixed cohorts and versus persistence intervals
def iscore(lo, hi, y, a=0.2): return (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
mm['IS'] = iscore(mm.lo / mm.scale, mm.hi / mm.scale, mm.truth / mm.scale)
# persistence interval: last known value + 10th/90th percentiles of historical k-month changes (2013-2022)
qk = {}
for s, h in hist.groupby('series'):
    y = h[(h.month >= '2013-06') & (h.month <= '2022-12')].sort_values('month').truth.values / scale[s]
    for k in range(1, 25): ch = y[k:] - y[:-k]; qk[(s, k)] = (np.percentile(ch, 10), np.percentile(ch, 90))
PRr = PR.merge(mm[['model', 'series', 'month', 'IS', 'truth', 'scale', 'inside', 'wz']], on=['model', 'series', 'month'])
PRr['last_z'] = PRr.e_persist + PRr.truth / PRr.scale
PRr['IS_persist'] = [iscore(l + qk[(s, min(24, max(1, int(round(k)))))][0], l + qk[(s, min(24, max(1, int(round(k)))))][1], t / sc) for l, s, k, t, sc in zip(PRr.last_z, PRr.series, PRr.k, PRr.truth, PRr.scale)]
PRr['hb'] = pd.cut(PRr.k, BE, labels=BL_)
isb = PRr.groupby('hb', observed=True).agg(IS_model=('IS', 'mean'), IS_persist=('IS_persist', 'mean'), cov_model=('inside', 'mean'), width_model=('wz', 'median')).reset_index()
isb.to_csv(f'{OUT}/mon_interval_score.csv', index=False); R['interval_score_post'] = isb.round(3).to_dict('records')
R['interval_score_overall'] = dict(model=float(PRr.IS.mean()), persistence=float(PRr.IS_persist.mean()))
# within-model width change: width relative to the same model and series in its last six pre-cutoff months
mm['wb'] = pd.cut(mm.k, [-1e9, -12, -6, 0, 3, 6, 9, 12, 1e9], labels=['<-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12', '>12'], right=False)
ref = mm[mm.wb == '-6..0'].groupby(['model', 'series']).wz.median().rename('wref'); x = mm.join(ref, on=['model', 'series'])
R['width_within_model_ratio'] = {str(k): float(v) for k, v in (x.wz / x.wref).groupby(x.wb, observed=True).median().items()}
for name, mods in COH.items():
    xx = x[x.model.isin(mods)]; R[f'width_within_cohort_{name}'] = {str(k): float(v) for k, v in (xx.wz / xx.wref).groupby(xx.wb, observed=True).median().items()}
# ================================================================= 11. outliers, sensitivity sets, replicate averaging, position
R['per_model_series_mse_top'] = mm.groupby(['model', 'series']).z2.mean().sort_values(ascending=False).head(10).rename(lambda i: f'{LAB[i[0]]}|{i[1]}' if isinstance(i, tuple) else i).round(2).to_dict()
r55 = mm[(mm.model == 'claude-opus-5-5')].groupby('series').agg(mse=('z2', 'mean'), pred_med=('pred', 'median'), truth_med=('truth', 'median'))
R['opus55_by_series'] = r55.round(2).reset_index().to_dict('records')
rr = mm[mm.series == 'sce_rates'].groupby('model').agg(pred_med=('pred', 'median'), truth_med=('truth', 'median'), mse=('z2', 'mean'))
R['sce_rates_by_model'] = rr.round(2).rename(index=LAB).reset_index().to_dict('records')
R['sce_rates_scale'] = float(scale['sce_rates'])
def quick(d):
    pr = PR[PR.model.isin(d.model.unique()) & PR.series.isin(d.series.unique())]
    return dict(step=float(prof(d)[4] - prof(d)[3]), mse_post=float(d[d.k > 0].z2.mean()), persist_post=float((pr.e_persist ** 2).mean()),
                kink=float(stepkink(d, 'k', 'az')[1]), step_twfe=float(stepkink(d, 'k', 'az')[0]))
R['sensitivity'] = {'all': quick(mm), 'excl opus-5-5': quick(mm[mm.model != 'claude-opus-5-5']), 'excl sce_rates': quick(mm[mm.series != 'sce_rates']),
                    'excl gas and food': quick(mm[~mm.series.isin(['sce_gas', 'sce_food'])]), 'reasoning disabled only': quick(mm[mm.thinking == 'disabled'])}
R['sensitivity_trimmed_median_post_z2'] = dict(models=float(PR.e_model.pow(2).median()), persist=float(PR.e_persist.pow(2).median()))
pa = mp.groupby(['model', 'series', 'month']).pred.mean().reset_index().merge(mm[['model', 'series', 'month', 'truth', 'scale', 'z2', 'k']], on=['model', 'series', 'month'])
pa['z2a'] = ((pa.pred - pa.truth) / pa.scale) ** 2
R['replicate_average'] = dict(mse_rep1=float(pa.z2.mean()), mse_mean3=float(pa.z2a.mean()), mse_rep1_post=float(pa[pa.k > 0].z2.mean()), mse_mean3_post=float(pa[pa.k > 0].z2a.mean()))
posm = {}
meta = json.load(open(f'{W}/design_meta.json')); ser = [s[0] for s in meta['series']]
for g_ in meta['sgroups']:
    for j, i in enumerate(g_): posm[ser[i]] = j + 1
mm['pos'] = mm.series.map(posm); R['position_mean_az'] = {str(k): float(v) for k, v in mm.groupby('pos').az.mean().items()}
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(R), open(f'{OUT}/rev_monthly.json', 'w'), indent=1)
print(json.dumps(clean(R), indent=1)[:25000])
