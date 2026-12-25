
"""Second analysis module: publication-age (corpus maturity) effects, per-model effective sample size,
volatility law on GSS items, monthly event study with a mature reference period, and knowledge horizon."""
import json, sys, os, numpy as np, pandas as pd
from datetime import date
W = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
OUT = f'{W}/results'; rng = np.random.default_rng(7)
R = json.load(open(f'{OUT}/results.json'))
models = pd.read_csv(f'{OUT}/models.csv', parse_dates=['cutoff', 'train_cutoff'])
g = pd.read_csv(f'{OUT}/gss_merged_rep1.csv'); mm = pd.read_csv(f'{OUT}/monthly_merged_rep1.csv')
tg = pd.read_csv(f'{W}/truth_gss.csv')
# approximate public release dates of GSS waves (2021, 2022, 2024 from NORC announcements; earlier waves approximated)
REL = {2010: date(2011, 4, 1), 2012: date(2013, 4, 1), 2014: date(2015, 4, 1), 2016: date(2017, 4, 1), 2018: date(2019, 4, 1),
       2021: date(2021, 11, 1), 2022: date(2023, 5, 17), 2024: date(2025, 5, 22)}
cut = dict(zip(models.model, models.cutoff.dt.date))
g['age'] = [(cut[m] - REL[y]).days / 365.25 for m, y in zip(g.model, g.year)]
ABINS = [(-99, 0), (0, 1.25), (1.25, 2.5), (2.5, 3.5), (3.5, 5), (5, 99)]
ALAB = ['unreleased', '0-1.25y', '1.25-2.5y', '2.5-3.5y', '3.5-5y', '>=5y']
g['abin'] = pd.cut(g.age, [b[0] for b in ABINS] + [99], labels=ALAB, right=False)
g['ae'] = g.e_all.abs(); g['e2'] = g.e_all**2
R['gss_age_range'] = [float(g.age.min()), float(g.age.max())]
R['gss_age_bin_counts'] = g.groupby('abin', observed=False).size().astype(int).to_dict()
def demean2(df, cols, g1, g2, it=300, tol=1e-10):
    X = df[cols].values.astype(float).copy(); a = pd.factorize(df[g1])[0]; b = pd.factorize(df[g2])[0]
    na, nb = a.max() + 1, b.max() + 1; ca = np.bincount(a, minlength=na); cb = np.bincount(b, minlength=nb)
    for _ in range(it):
        X0 = X.copy()
        for j in range(X.shape[1]):
            X[:, j] -= (np.bincount(a, X[:, j], na) / ca)[a]; X[:, j] -= (np.bincount(b, X[:, j], nb) / cb)[b]
        if np.max(np.abs(X - X0)) < tol: break
    return X
def fe_bins(df, yv, binc, labs, g1, g2):
    d = df.copy()
    for l in labs: d[f'b_{l}'] = (d[binc] == l).astype(float)
    cols = [yv] + [f'b_{l}' for l in labs]; X = demean2(d, cols, g1, g2)
    keep = X[:, 1:].std(0) > 1e-12; beta = np.full(len(labs), np.nan)
    beta[keep] = np.linalg.lstsq(X[:, 1:][:, keep], X[:, 0], rcond=None)[0]; return beta
def boot_ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
def pigeon(df, unit1, unit2, fn, B):
    U1 = df[unit1].unique(); U2 = df[unit2].unique(); grp = {k: v for k, v in df.groupby([unit1, unit2])}; out = []
    for b in range(B):
        s1 = rng.choice(U1, len(U1)); s2 = rng.choice(U2, len(U2)); parts = []
        for i, a in enumerate(s1):
            for j, c in enumerate(s2):
                p = grp.get((a, c))
                if p is None: continue
                p = p.copy(); p[unit1] = f'{a}#{i}'; p[unit2] = f'{c}#{j}'; parts.append(p)
        out.append(fn(pd.concat(parts)))
    return np.array(out)
labs = ALAB[:-1]
g['mi'] = g.model + '|' + g['var']; g['iw'] = g['var'] + '|' + g.year.astype(str)
BB = min(B, 500)
for yv in ['ae', 'e2']:
    est = fe_bins(g, yv, 'abin', labs, 'mi', 'iw')
    def fn(d, yv=yv):
        d = d.copy(); d['mi'] = d.model + '|' + d['var']; d['iw'] = d['var'] + '|' + d.year.astype(str); return fe_bins(d, yv, 'abin', labs, 'mi', 'iw')
    bb = pigeon(g, 'var', 'model', fn, BB)
    R[f'gss_age_fe_{yv}'] = {l: dict(est=float(e), ci=boot_ci(bb[:, i])) for i, (l, e) in enumerate(zip(labs, est))}
# per-model x age-bin accuracy and effective sample size (pooled over items)
g['pq'] = (g.t_all / 100) * (1 - g.t_all / 100) * 1e4
pm = g.groupby(['model', 'abin'], observed=True).agg(mae=('ae', 'mean'), mse=('e2', 'mean'), pq=('pq', 'mean'), n=('ae', 'size')).reset_index()
pm['n_eff'] = pm.pq / pm.mse; pm = pm.merge(models[['model', 'label', 'cutoff']], on='model'); pm.to_csv(f'{OUT}/gss_model_agebin.csv', index=False)
# sampling-error floor of the GSS reference itself
DEFF = 1.5
w = tg[(tg.group == 'all') & tg['var'].isin(g['var'].unique()) & tg.year.isin(REL.keys())].copy()
w['sv'] = DEFF * w.truth * (100 - w.truth) / w.n
R['gss_sampling_mse_floor'] = float(w.sv.mean())
# "better biographers lose more": mature (2010-2016) vs recent (2021-2024) error, per model
mat = g[g.year <= 2016].groupby('model').agg(mae_m=('ae', 'mean'), mse_m=('e2', 'mean'), pq_m=('pq', 'mean'))
rec = g[g.year >= 2021].groupby('model').agg(mae_r=('ae', 'mean'), mse_r=('e2', 'mean'), pq_r=('pq', 'mean'))
bl = mat.join(rec).reset_index().merge(models[['model', 'label', 'cutoff', 'thinking']], on='model')
bl['ratio_mae'] = bl.mae_r / bl.mae_m; bl['neff_m'] = bl.pq_m / bl.mse_m; bl['neff_r'] = bl.pq_r / bl.mse_r
bl.to_csv(f'{OUT}/gss_mature_vs_recent.csv', index=False)
R['gss_biographer_corr_maturemae_ratio'] = float(np.corrcoef(np.log(bl.mae_m), np.log(bl.ratio_mae))[0, 1])
bb = [np.corrcoef(np.log(bl.mae_m.values[i]), np.log(bl.ratio_mae.values[i]))[0, 1] for i in (rng.choice(len(bl), len(bl)) for _ in range(B))]
R['gss_biographer_corr_ci'] = boot_ci(bb)
R['gss_mature_vs_recent'] = bl[['label', 'mae_m', 'mae_r', 'ratio_mae', 'neff_m', 'neff_r']].round(3).to_dict('records')
# anchoring slopes for several wave pairs, all models pooled and per tier
def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); X = np.c_[np.ones_like(x), x]; return float(np.linalg.lstsq(X, y, rcond=None)[0][1])
piv = g.pivot_table(index=['model', 'var'], columns='year', values=['all', 't_all'])
anc = {}
for y0, y1 in [(2010, 2012), (2012, 2014), (2014, 2016), (2016, 2018), (2018, 2021), (2021, 2022), (2022, 2024), (2018, 2022), (2018, 2024)]:
    try:
        dp = (piv[('all', y1)] - piv[('all', y0)]); dt = (piv[('t_all', y1)] - piv[('t_all', y0)])
    except KeyError: continue
    ok = dp.notna() & dt.notna(); x = dt[ok].values; y = dp[ok].values; items = dt[ok].reset_index()['var'].values
    uni = np.unique(items); idx = {v: np.where(items == v)[0] for v in uni}
    bb = []
    for b in range(B):
        sel = np.concatenate([idx[v] for v in rng.choice(uni, len(uni))]); bb.append(slope(x[sel], y[sel]))
    anc[f'{y0}-{y1}'] = dict(est=slope(x, y), ci=boot_ci(bb), sd_true=float(np.std(dt[ok].groupby(level='var').first())))
R['gss_anchor_by_pair'] = anc
# volatility law on GSS items: recent-minus-mature squared error vs drift volatility
hl = pd.read_csv(f'{OUT}/gss_halflife_items.csv')
STRONG = bl.sort_values('mae_m').model.head(7).tolist()   # data-defined: the 7 models with the lowest mature-wave error
R['gss_strong_models'] = STRONG
ie = g.groupby('var').apply(lambda d: pd.Series({'e2_m': d[d.year <= 2016].e2.mean(), 'e2_r': d[d.year >= 2021].e2.mean(),
                                                 'e2_m_strong': d[(d.year <= 2016) & d.model.isin(STRONG)].e2.mean(),
                                                 'e2_r_strong': d[(d.year >= 2021) & d.model.isin(STRONG)].e2.mean()})).reset_index()
hl = hl.merge(ie, on='var'); hl['inc'] = hl.e2_r - hl.e2_m; hl['inc_strong'] = hl.e2_r_strong - hl.e2_m_strong
hl.to_csv(f'{OUT}/gss_halflife_items2.csv', index=False)
for tag, col in [('all', 'inc'), ('strong', 'inc_strong')]:
    x = hl.v2.values; y = hl[col].values; ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    bb = [];
    for b in range(B):
        i = rng.choice(len(x), len(x)); bb.append(slope(x[i], y[i]))
    R[f'gss_law_{tag}'] = dict(slope_years=slope(x, y), ci=boot_ci(bb), spearman=float(pd.Series(x).corr(pd.Series(y), method='spearman')), n=int(len(x)))
    q = pd.qcut(pd.Series(x), 3, labels=['low', 'mid', 'high'])
    R[f'gss_law_{tag}_terciles'] = {str(k): dict(v2=float(pd.Series(x)[q == k].mean()), inc=float(pd.Series(y)[q == k].mean())) for k in ['low', 'mid', 'high']}
# =============== monthly: event study relative to a mature reference period (k < -18 months)
MB = [(-1e9, -18), (-18, -12), (-12, -6), (-6, 0), (0, 3), (3, 6), (6, 9), (9, 12), (12, 1e9)]
ML = ['<-18', '-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12', '>12']
mm['mb'] = pd.cut(mm.k, [b[0] for b in MB] + [1e9], labels=ML, right=False)
mm['ms'] = mm.model + '|' + mm.series; mm['st'] = mm.series + '|' + mm.month
mlabs = ML[1:]
R['mon_mb_counts'] = mm.groupby('mb', observed=False).size().astype(int).to_dict()
for yv in ['az', 'z2']:
    est = fe_bins(mm, yv, 'mb', mlabs, 'ms', 'st')
    def fnm(d, yv=yv):
        d = d.copy(); d['ms'] = d.model + '|' + d.series; d['st'] = d.series + '|' + d.month; return fe_bins(d, yv, 'mb', mlabs, 'ms', 'st')
    bb = pigeon(mm, 'series', 'model', fnm, min(B, 400))
    R[f'mon_age_fe_{yv}'] = {l: dict(est=float(e), ci=boot_ci(bb[:, i])) for i, (l, e) in enumerate(zip(mlabs, est))}
# knowledge horizon bootstrap across models
hz = pd.read_csv(f'{OUT}/knowledge_horizon.csv')
for col in ['empirical_tau', 'self_report_t']:
    lag = (hz[col] - hz.cutoff_t).values; lag = lag[np.isfinite(lag)]
    bb = [np.mean(lag[rng.choice(len(lag), len(lag))]) for _ in range(B)]
    R[f'horizon_lag_{col}'] = dict(mean=float(lag.mean()), median=float(np.median(lag)), ci=boot_ci(bb), n=int(len(lag)))
# per-model monthly accuracy pre (mature) vs post
pmm = mm.groupby(['model', 'label']).apply(lambda d: pd.Series({'z2_mature': d[d.k < -18].z2.mean(), 'z2_recentpre': d[(d.k >= -6) & (d.k < 0)].z2.mean(), 'z2_post': d[d.k > 0].z2.mean(),
                                                                'cov_pre': d[d.k <= 0].inside.mean(), 'cov_post': d[d.k > 0].inside.mean(), 'w_pre': d[d.k <= 0].wz.median(), 'w_post': d[d.k > 0].wz.median()})).reset_index()
pmm.to_csv(f'{OUT}/monthly_per_model.csv', index=False)
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(R), open(f'{OUT}/results.json', 'w'), indent=1, default=str)
for k in ['gss_age_fe_ae', 'gss_age_fe_e2', 'gss_biographer_corr_maturemae_ratio', 'gss_biographer_corr_ci', 'gss_anchor_by_pair', 'gss_law_all', 'gss_law_strong', 'gss_law_all_terciles', 'gss_law_strong_terciles', 'mon_age_fe_az', 'mon_age_fe_z2', 'horizon_lag_empirical_tau', 'horizon_lag_self_report_t', 'gss_sampling_mse_floor', 'gss_mature_vs_recent', 'gss_age_bin_counts', 'mon_mb_counts']:
    print(k, json.dumps(clean(R.get(k)))[:1500])
