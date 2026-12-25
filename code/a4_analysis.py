
"""Core statistical analysis for the GSS and monthly consumer-expectation study."""
import json, sys, os, numpy as np, pandas as pd
from datetime import date, timedelta
W = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
OUT = f'{W}/results'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261018)
meta = json.load(open(f'{W}/design_meta.json'))
MON = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
def month_end(s):
    m, y = s.split(); m = MON[m[:3]]; y = int(y)
    nxt = date(y + (m == 12), m % 12 + 1, 1); return nxt - timedelta(days=1)
models = pd.DataFrame([dict(model=k, cutoff=month_end(v['Reliable knowledge cutoff']), train_cutoff=month_end(v['Training data cutoff']),
                            thinking=v['thinking'], released=v['Released']) for k, v in meta['models'].items()]).sort_values('cutoff').reset_index(drop=True)
models['label'] = models.model.str.replace('claude-', '').str.replace(r'-2025\d{4}', '', regex=True)
R = {}   # scalar results
def boot_ci(a):
    a = np.asarray(a); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [np.nan, np.nan]
# =================================================================== GSS
gp = pd.read_csv(f'{W}/pred_gss.csv'); tg = pd.read_csv(f'{W}/truth_gss.csv')
REL = {2022: date(2023, 5, 17), 2024: date(2025, 5, 22)}
tw = tg.pivot_table(index=['var', 'year'], columns='group', values='truth').reset_index()
nn = tg[tg.group == 'all'][['var', 'year', 'n']]
def prep_gss(gp, cutcol='cutoff', thresh=30):
    g = gp.merge(tw, on=['var', 'year'], how='inner').merge(nn, on=['var', 'year'])
    g = g.merge(models[['model', cutcol, 'thinking']].rename(columns={cutcol: 'cut'}), on='model')
    g['gap24'] = (g['cut'] - REL[2024]).apply(lambda d: d.days)
    g['unexposed'] = g.gap24 < thresh
    g['e_all'] = g['all_x'] - g['all_y'] if 'all_x' in g else np.nan
    return g
gp1 = gp[gp.rep == 1].copy()
def build(gpx, cutcol='cutoff', thresh=30):
    g = gpx.merge(tw.rename(columns={'all': 't_all', 'dem': 't_dem', 'ind': 't_ind', 'rep': 't_rep'}), on=['var', 'year'], how='inner').merge(nn, on=['var', 'year'])
    g = g.merge(models[['model', cutcol, 'thinking']].rename(columns={cutcol: 'cut'}), on='model')
    g['gap24'] = g['cut'].apply(lambda d: (d - REL[2024]).days)
    g['unexposed'] = g.gap24 < thresh
    for grp, pc in [('all', 'all'), ('dem', 'dem'), ('ind', 'ind'), ('rep', 'repub')]:
        g[f'e_{grp}'] = g[pc] - g[f't_{grp}']
    g['inside'] = (g['t_all'] >= g['lo']) & (g['t_all'] <= g['hi'])
    g['width'] = g['hi'] - g['lo']
    return g
g = build(gp1)
g.to_csv(f'{OUT}/gss_merged_rep1.csv', index=False)
R['gss_n_items'] = int(g['var'].nunique()); R['gss_n_models'] = int(g.model.nunique()); R['gss_n_rows'] = int(len(g))
unexp_models = sorted(g[g.unexposed].model.unique().tolist()); R['gss_unexposed_models'] = unexp_models
# per-model MAE by wave
mae = g.groupby(['model', 'year']).e_all.apply(lambda x: np.mean(np.abs(x))).unstack(); mae.to_csv(f'{OUT}/gss_mae_model_wave.csv')
def did_stats(g, err='e_all', pre=(2022,), sq=False):
    f = (lambda x: x**2) if sq else np.abs
    a = g[g.year == 2024].set_index(['model', 'var'])[err].apply(f)
    b = g[g.year.isin(pre)].groupby(['model', 'var'])[err].apply(lambda x: f(x).mean())
    d = (a - b).dropna().reset_index(); d.columns = ['model', 'var', 'd']
    return d
def did_from(d, unexp):
    pm = d.groupby('model').d.mean()
    return pm[pm.index.isin(unexp)].mean() - pm[~pm.index.isin(unexp)].mean(), pm
def did_boot(d, unexp, B):
    items = d['var'].unique(); mods_u = [m for m in d.model.unique() if m in unexp]; mods_e = [m for m in d.model.unique() if m not in unexp]
    piv = d.pivot(index='var', columns='model', values='d')
    out = np.empty(B)
    for b in range(B):
        ii = rng.choice(len(items), len(items)); mu = rng.choice(mods_u, len(mods_u)); me = rng.choice(mods_e, len(mods_e))
        P = piv.iloc[ii]
        out[b] = np.nanmean(P[mu].values) - np.nanmean(P[me].values)
    return out
for tag, pre, sq, err in [('main', (2022,), False, 'e_all'), ('pre3', (2018, 2021, 2022), False, 'e_all'), ('sq', (2022,), True, 'e_all'),
                          ('dem', (2022,), False, 'e_dem'), ('ind', (2022,), False, 'e_ind'), ('rep', (2022,), False, 'e_rep')]:
    d = did_stats(g, err, pre, sq); est, pm = did_from(d, unexp_models); bb = did_boot(d, unexp_models, B)
    R[f'gss_did_{tag}'] = dict(est=float(est), ci=boot_ci(bb), p_one_sided=float(np.mean(bb <= 0)),
                              unexposed_mean_change=float(pm[pm.index.isin(unexp_models)].mean()), exposed_mean_change=float(pm[~pm.index.isin(unexp_models)].mean()))
    if tag == 'main':
        pmd = pm.reset_index().merge(models[['model', 'label', 'cutoff', 'thinking']], on='model'); pmd['gap24'] = pmd.cutoff.apply(lambda c: (c - REL[2024]).days)
        # per-model bootstrap CI over items
        piv = d.pivot(index='var', columns='model', values='d')
        cis = {m: boot_ci([np.nanmean(piv[m].values[rng.choice(len(piv), len(piv))]) for _ in range(1000)]) for m in piv.columns}
        pmd['lo'] = pmd.model.map(lambda m: cis[m][0]); pmd['hi'] = pmd.model.map(lambda m: cis[m][1])
        pmd.to_csv(f'{OUT}/gss_did_per_model.csv', index=False)
# robustness: exposure thresholds and training-data cutoff, replicate means, excluding adaptive-thinking models
d = did_stats(g); 
for th in [0, 60]:
    un = sorted(g[g.gap24 < th].model.unique()); est, _ = did_from(d, un); R[f'gss_did_thresh{th}'] = dict(est=float(est), unexposed=un)
gt = build(gp1, 'train_cutoff'); un_t = sorted(gt[gt.unexposed].model.unique()); R['gss_train_cutoff_unexposed'] = un_t
gm = gp.groupby(['model', 'var', 'year'])[['all', 'lo', 'hi', 'dem', 'ind', 'repub']].mean().reset_index(); gm['rep'] = 0
g_rm = build(gm); d_rm = did_stats(g_rm); est, _ = did_from(d_rm, unexp_models); bb = did_boot(d_rm, unexp_models, B)
R['gss_did_repmean'] = dict(est=float(est), ci=boot_ci(bb))
nt = models[models.thinking == 'disabled'].model.tolist(); d_nt = d[d.model.isin(nt)]; est, _ = did_from(d_nt, unexp_models)
R['gss_did_no_adaptive'] = dict(est=float(est))
# ---- anchoring: predicted vs true change 2022->2024, and pre-period analog 2018->2022
def change_tab(g, y0, y1):
    a = g[g.year == y1].set_index(['model', 'var']); b = g[g.year == y0].set_index(['model', 'var'])
    c = pd.DataFrame({'dpred': a['all'] - b['all'], 'dtrue': a['t_all'] - b['t_all'], 'e1': a['e_all']}).dropna().reset_index()
    return c
def slope(x, y):
    x = np.asarray(x); y = np.asarray(y); X = np.c_[np.ones_like(x), x]; return float(np.linalg.lstsq(X, y, rcond=None)[0][1])
ch = change_tab(g, 2022, 2024); ch['unexposed'] = ch.model.isin(unexp_models); ch.to_csv(f'{OUT}/gss_change_22_24.csv', index=False)
ch0 = change_tab(g, 2018, 2022); ch0.to_csv(f'{OUT}/gss_change_18_22.csv', index=False)
def slope_boot(c, B):
    items = c['var'].unique(); idx = {v: np.where(c['var'].values == v)[0] for v in items}; out = np.empty(B)
    for b in range(B):
        sel = np.concatenate([idx[v] for v in rng.choice(items, len(items))]); out[b] = slope(c.dtrue.values[sel], c.dpred.values[sel])
    return out
for tag, c in [('unexposed', ch[ch.unexposed]), ('exposed', ch[~ch.unexposed]), ('pre_18_22', ch0)]:
    bb = slope_boot(c, B); R[f'gss_anchor_slope_{tag}'] = dict(est=slope(c.dtrue, c.dpred), ci=boot_ci(bb), n=int(len(c)))
    R[f'gss_bias_on_change_{tag}'] = dict(est=slope(c.dtrue, c.e1))
R['gss_anchor_per_model'] = {m: slope(c.dtrue, c.dpred) for m, c in ch.groupby('model')}
R['gss_sd_true_change_22_24'] = float(ch.drop_duplicates('var').dtrue.std())
# ---- baselines for 2024 and 2022: persistence and linear trend
T = tw.set_index(['var', 'year'])['all']
def persist(v, y, prev):
    return T.get((v, prev), np.nan)
def trend(v, y, yrs):
    pts = [(yy, T.get((v, yy), np.nan)) for yy in yrs]; pts = [(a, b) for a, b in pts if np.isfinite(b)]
    if len(pts) < 3: return np.nan
    a = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1); return float(np.polyval(a, y))
base = []
for v in g['var'].unique():
    for y, prev, yrs in [(2024, 2022, [2014, 2016, 2018, 2021, 2022]), (2022, 2021, [2012, 2014, 2016, 2018, 2021])]:
        tr = T.get((v, y), np.nan)
        if not np.isfinite(tr): continue
        base.append(dict(var=v, year=y, truth=tr, persist=persist(v, y, prev), trend=trend(v, y, yrs), longmean=np.nanmean([T.get((v, yy), np.nan) for yy in range(1990, y - 1)])))
base = pd.DataFrame(base); base.to_csv(f'{OUT}/gss_baselines.csv', index=False)
def mse(x): x = np.asarray(x, float); return float(np.nanmean(x**2))
comp = {}
for y in [2022, 2024]:
    bb_ = base[base.year == y]
    comp[y] = dict(persistence=mse(bb_.persist - bb_.truth), trend=mse(bb_.trend - bb_.truth), longrun_mean=mse(bb_.longmean - bb_.truth))
    gy = g[g.year == y]
    comp[y]['models_unexposed'] = mse(gy[gy.unexposed].e_all) if y == 2024 else np.nan
    comp[y]['models_exposed'] = mse(gy[~gy.unexposed].e_all) if y == 2024 else mse(gy.e_all)
R['gss_mse_comparison'] = comp
# ---- calibration
cov = g.groupby(['year', 'unexposed']).agg(coverage=('inside', 'mean'), width=('width', 'median'), mae=('e_all', lambda x: np.mean(np.abs(x)))).reset_index()
cov.to_csv(f'{OUT}/gss_coverage.csv', index=False)
R['gss_coverage_2024'] = {('unexposed' if k else 'exposed'): float(v) for k, v in g[g.year == 2024].groupby('unexposed').inside.mean().items()}
R['gss_coverage_pre'] = float(g[g.year.isin([2016, 2018, 2021, 2022])].inside.mean())
R['gss_width_2024'] = {('unexposed' if k else 'exposed'): float(v) for k, v in g[g.year == 2024].groupby('unexposed').width.median().items()}
R['gss_width_2022'] = {('unexposed' if k else 'exposed'): float(v) for k, v in g[g.year == 2022].groupby('unexposed').width.median().items()}
# ---- self-reported knowledge horizon
lk = g.drop_duplicates(['model', 'var']).groupby('model').last_known_year.median(); R['gss_last_known_year_median'] = lk.to_dict()
# ---- half-life law for GSS items: sigma0^2 (pre-cutoff error floor), v^2 (drift volatility), predicted vs observed 2024 increase
DEFF = 1.5
hist = tg[(tg.group == 'all') & (tg.year >= 1990) & (tg.year <= 2022)].sort_values(['var', 'year'])
vol = []
for v, h in hist.groupby('var'):
    h = h[h['var'].isin(g['var'].unique())] if False else h
    y = h.year.values; p = h.truth.values / 100; n = h.n.values
    if len(y) < 4: continue
    dy = np.diff(y); dp = np.diff(p) * 100
    sv = DEFF * 1e4 * (p[1:] * (1 - p[1:]) / n[1:] + p[:-1] * (1 - p[:-1]) / n[:-1])
    v2 = np.mean((dp**2 - sv) / dy)
    vol.append(dict(var=v, v2_raw=float(np.mean(dp**2 / dy)), v2=float(max(v2, 0.05)), nwaves=len(y)))
vol = pd.DataFrame(vol)
s0 = g[g.year.isin([2016, 2018, 2021, 2022])].groupby('var').e_all.apply(lambda x: np.mean(x**2)).rename('sigma0_sq')
inc = did_stats(g, 'e_all', (2022,), True)
inc_u = inc[inc.model.isin(unexp_models)].groupby('var').d.mean().rename('inc_sq_unexp'); inc_e = inc[~inc.model.isin(unexp_models)].groupby('var').d.mean().rename('inc_sq_exp')
hl = vol.set_index('var').join([s0, inc_u, inc_e], how='inner').reset_index()
p24 = tw[tw.year == 2024].set_index('var')['all'] / 100; hl['p24'] = hl['var'].map(p24)
hl['half_life_years'] = hl.sigma0_sq / hl.v2
hl['pred_inc_sq'] = 2.0 * hl.v2          # two years of drift after the last known wave (2022)
hl['n_eff0'] = 1e4 * hl.p24 * (1 - hl.p24) / hl.sigma0_sq
hl.to_csv(f'{OUT}/gss_halflife_items.csv', index=False)
R['gss_halflife_median_years'] = float(hl.half_life_years.median()); R['gss_halflife_iqr'] = [float(hl.half_life_years.quantile(.25)), float(hl.half_life_years.quantile(.75))]
R['gss_sigma0_median_pp'] = float(np.sqrt(hl.sigma0_sq.median())); R['gss_v_median_pp_per_sqrt_year'] = float(np.sqrt(hl.v2.median()))
R['gss_neff0_median'] = float(hl.n_eff0.median())
# test: increase in squared error for unexposed models vs predicted 2*v2 (item level), relative to exposed models
x = hl.pred_inc_sq.values; yu = hl.inc_sq_unexp.values - hl.inc_sq_exp.values
R['gss_law_slope_inc_vs_pred'] = slope(x, yu); R['gss_law_corr_inc_vs_pred'] = float(np.corrcoef(x, yu)[0, 1])
bb = []
for b in range(B):
    ii = rng.choice(len(hl), len(hl)); bb.append(slope(x[ii], yu[ii]))
R['gss_law_slope_ci'] = boot_ci(bb)
# volatility terciles: observed DiD by tercile
hl['vt'] = pd.qcut(hl.v2, 3, labels=['low', 'mid', 'high'])
R['gss_did_by_volatility'] = {str(k): dict(inc_sq_diff=float((gr.inc_sq_unexp - gr.inc_sq_exp).mean()), pred=float(gr.pred_inc_sq.mean()), n=int(len(gr)),
                                           abs_change=float(ch[ch['var'].isin(gr['var'])].drop_duplicates('var').dtrue.abs().mean())) for k, gr in hl.groupby('vt')}
# n_eff of the silicon sample before and after the 2024 cutoff crossing (median over items)
e24 = g[g.year == 2024].copy(); e24['p'] = e24.t_all / 100
neff = e24.groupby(['var', 'unexposed']).apply(lambda x: 1e4 * x.p.iloc[0] * (1 - x.p.iloc[0]) / np.mean(x.e_all**2)).unstack()
R['gss_neff_2024_median'] = {('unexposed' if k else 'exposed'): float(neff[k].median()) for k in neff.columns}
e22 = g[g.year == 2022].copy(); e22['p'] = e22.t_all / 100
neff22 = e22.groupby(['var', 'unexposed']).apply(lambda x: 1e4 * x.p.iloc[0] * (1 - x.p.iloc[0]) / np.mean(x.e_all**2)).unstack()
R['gss_neff_2022_median'] = {('unexposed' if k else 'exposed'): float(neff22[k].median()) for k in neff22.columns}
# reliability between replicates (GSS)
rr = gp.pivot_table(index=['model', 'var', 'year'], columns='rep', values='all').dropna()
if 2 in rr.columns: R['gss_rep_corr'] = float(rr[1].corr(rr[2])); R['gss_rep_mad'] = float((rr[1] - rr[2]).abs().mean()); R['gss_rep_n'] = int(len(rr))
# partisan gap
g['gap_pred'] = g['dem'] - g['repub']; g['gap_true'] = g['t_dem'] - g['t_rep']
pg = g[g.year.isin([2022, 2024])].groupby(['year', 'unexposed']).apply(lambda x: pd.Series({'mae_gap': np.mean(np.abs(x.gap_pred - x.gap_true)), 'corr_gap': x.gap_pred.corr(x.gap_true)})).reset_index()
pg.to_csv(f'{OUT}/gss_partisan_gap.csv', index=False)
# =================================================================== MONTHLY
mp = pd.read_csv(f'{W}/pred_monthly.csv'); tm = pd.read_csv(f'{W}/truth_monthly.csv')
def second_monday(y, m):
    d = date(y, m, 1); first_mon = d + timedelta(days=(7 - d.weekday()) % 7); return first_mon + timedelta(days=7)
def release(series, month):
    y, m = map(int, month.split('-'))
    if series.startswith('sce'):
        ny, nm = (y + (m == 12), m % 12 + 1); return second_monday(ny, nm)
    return date(y, m, 26)
hist_m = tm[(tm.month >= '2013-06') & (tm.month <= '2022-12')]
scale = hist_m.groupby('series').truth.std().rename('scale')
mp1 = mp[mp.rep == 1].copy()
def build_m(mpx, cutcol='cutoff'):
    m = mpx.merge(tm, on=['series', 'month'], how='inner').merge(scale.reset_index(), on='series')
    m = m.merge(models[['model', cutcol, 'thinking', 'label']].rename(columns={cutcol: 'cut'}), on='model')
    m['rel'] = [release(s, mo) for s, mo in zip(m.series, m.month)]
    m['k'] = [(r - c).days / 30.44 for r, c in zip(m.rel, m.cut)]
    m['z'] = (m.pred - m.truth) / m.scale; m['az'] = m.z.abs(); m['z2'] = m.z**2
    m['inside'] = (m.truth >= m.lo) & (m.truth <= m.hi); m['wz'] = (m.hi - m.lo) / m.scale
    m['post'] = m.k > 0
    return m
mm = build_m(mp1); mm.to_csv(f'{OUT}/monthly_merged_rep1.csv', index=False)
R['mon_n_rows'] = int(len(mm)); R['mon_n_series'] = int(mm.series.nunique()); R['mon_post_share'] = float(mm.post.mean()); R['mon_max_k'] = float(mm.k.max())
BINS = [(-1e9, -12), (-12, -6), (-6, 0), (0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 1e9)]
BLAB = ['<-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12', '12..15', '>15']
mm['bin'] = pd.cut(mm.k, [b[0] for b in BINS] + [1e9], labels=BLAB, right=False)
def demean2(df, cols, g1, g2, it=200, tol=1e-10):
    X = df[cols].values.astype(float).copy(); a = pd.factorize(df[g1])[0]; b = pd.factorize(df[g2])[0]
    na, nb = a.max() + 1, b.max() + 1; ca = np.bincount(a, minlength=na); cb = np.bincount(b, minlength=nb)
    for _ in range(it):
        X0 = X.copy()
        for j in range(X.shape[1]):
            X[:, j] -= (np.bincount(a, X[:, j], na) / ca)[a]
            X[:, j] -= (np.bincount(b, X[:, j], nb) / cb)[b]
        if np.max(np.abs(X - X0)) < tol: break
    return X
POSTB = BLAB[3:]
def event_fe(df, yv='az'):
    d = df.copy(); d['ms'] = d.model + '|' + d.series.astype(str); d['st'] = d.series.astype(str) + '|' + d.month
    for bl in POSTB: d[f'b_{bl}'] = (d['bin'] == bl).astype(float)
    cols = [yv] + [f'b_{bl}' for bl in POSTB]
    Xd = demean2(d, cols, 'ms', 'st'); y = Xd[:, 0]; X = Xd[:, 1:]
    keep = X.std(0) > 1e-12; beta = np.full(len(POSTB), np.nan); beta[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    return beta
def pigeon(df, fn, B):
    S = df.series.unique(); Mo = df.model.unique(); out = []
    groups = {k: v for k, v in df.groupby(['series', 'model'])}
    for b in range(B):
        ss = rng.choice(S, len(S)); ms = rng.choice(Mo, len(Mo)); parts = []
        for i, s in enumerate(ss):
            for j, m in enumerate(ms):
                p = groups.get((s, m))
                if p is None: continue
                p = p.copy(); p['series'] = f'{s}#{i}'; p['model'] = f'{m}#{j}'; parts.append(p)
        out.append(fn(pd.concat(parts)))
    return np.array(out)
BM = min(B, 400)
for yv in ['az', 'z2']:
    est = event_fe(mm, yv); bb = pigeon(mm, lambda d: event_fe(d, yv), BM)
    R[f'mon_event_{yv}'] = {bl: dict(est=float(e), ci=boot_ci(bb[:, i])) for i, (bl, e) in enumerate(zip(POSTB, est))}
# raw binned means (series-demeaned)
mm['az_dm'] = mm.az - mm.groupby(['model', 'series']).az.transform(lambda x: x[mm.loc[x.index, 'k'] < 0].mean())
evr = mm.assign(kk=np.floor(mm.k).clip(-24, 20)).groupby('kk').agg(az=('az', 'mean'), z2=('z2', 'mean'), cov=('inside', 'mean'), wz=('wz', 'median'), n=('az', 'size')).reset_index()
evr.to_csv(f'{OUT}/monthly_event_raw.csv', index=False)
covb = mm.groupby('bin', observed=False).agg(coverage=('inside', 'mean'), width=('wz', 'median'), az=('az', 'mean'), z2=('z2', 'mean'), n=('az', 'size')).reset_index(); covb.to_csv(f'{OUT}/monthly_bins.csv', index=False)
R['mon_coverage_pre'] = float(mm[~mm.post].inside.mean()); R['mon_coverage_post'] = float(mm[mm.post].inside.mean())
R['mon_coverage_post_gt6'] = float(mm[mm.k > 6].inside.mean())
R['mon_width_pre'] = float(mm[~mm.post].wz.median()); R['mon_width_post'] = float(mm[mm.post].wz.median())
R['mon_mse_pre_recent'] = float(mm[(mm.k > -12) & (mm.k <= 0)].z2.mean()); R['mon_mse_post'] = float(mm[mm.post].z2.mean())
# anchoring (monthly): change in prediction from cutoff month vs true change
anc = []
for (mo, s), d in mm.groupby(['model', 'series']):
    pre = d[d.k <= 0]
    if pre.empty: continue
    c = pre.sort_values('k').iloc[-1]
    for _, r in d[d.k > 0].iterrows():
        anc.append(dict(model=mo, series=s, k=r.k, dpred=(r.pred - c.pred) / r.scale, dtrue=(r.truth - c.truth) / r.scale))
anc = pd.DataFrame(anc); anc.to_csv(f'{OUT}/monthly_anchor.csv', index=False)
R['mon_anchor_slope'] = slope(anc.dtrue, anc.dpred) if len(anc) else np.nan
bb = []
S_ = anc.series.unique()
for b in range(B):
    sel = pd.concat([anc[anc.series == s] for s in rng.choice(S_, len(S_))]); bb.append(slope(sel.dtrue, sel.dpred))
R['mon_anchor_slope_ci'] = boot_ci(bb)
# persistence baseline: latest truth released before cutoff
pers = []
for (mo, s), d in mm.groupby(['model', 'series']):
    cut = d.cut.iloc[0]; tt = tm[tm.series == s].copy(); tt['rel'] = [release(s, x) for x in tt.month]
    known = tt[tt.rel <= cut]
    if known.empty: continue
    last = known.sort_values('month').iloc[-1].truth
    for _, r in d[d.k > 0].iterrows(): pers.append(dict(model=mo, series=s, k=r.k, e_model=r.z, e_persist=(last - r.truth) / r.scale))
pers = pd.DataFrame(pers); pers.to_csv(f'{OUT}/monthly_persistence.csv', index=False)
R['mon_post_mse_model'] = float((pers.e_model**2).mean()); R['mon_post_mse_persistence'] = float((pers.e_persist**2).mean())
R['mon_post_corr_model_persist_err'] = float(pers.e_model.corr(pers.e_persist))
# half-life law (monthly): structure function from 2013-2022 history, sigma0^2 from recent pre-cutoff errors
SF = []
for s, h in hist_m.groupby('series'):
    y = h.sort_values('month').truth.values / scale[s]
    for k in range(1, 25): SF.append(dict(series=s, k=k, D=float(np.mean((y[k:] - y[:-k])**2))))
SF = pd.DataFrame(SF); SF.to_csv(f'{OUT}/monthly_structure_fn.csv', index=False)
s0m = mm[(mm.k > -12) & (mm.k <= 0)].groupby('series').z2.mean().rename('sigma0_sq')
hlm = []
for s, d in SF.groupby('series'):
    s0 = s0m.get(s, np.nan); Dk = d.D.values; ks = d.k.values
    above = np.where(Dk >= s0)[0]
    if len(above) == 0: hpred = np.nan
    elif above[0] == 0: hpred = float(s0 / Dk[0])
    else:
        i = above[0]; hpred = float(ks[i - 1] + (s0 - Dk[i - 1]) / (Dk[i] - Dk[i - 1]))
    v2 = float(Dk[11] / 12)
    post = mm[(mm.series == s) & (mm.k > 0)]
    # observed: fit MSE(k) = s0 (1 + k/h) by least squares on post rows
    if len(post) > 5 and np.isfinite(s0):
        kk = post.k.values; yy = post.z2.values
        slope_ = np.sum(kk * (yy - s0)) / np.sum(kk**2); hobs = float(s0 / slope_) if slope_ > 0 else np.inf
    else: hobs = np.nan
    hlm.append(dict(series=s, sigma0_sq=s0, v2_per_month=v2, h_pred_struct=hpred, h_pred_rw=float(s0 / v2), h_obs=hobs, n_post=int(len(post))))
hlm = pd.DataFrame(hlm); hlm.to_csv(f'{OUT}/monthly_halflife_series.csv', index=False)
fin = hlm[np.isfinite(hlm.h_obs) & np.isfinite(hlm.h_pred_rw) & (hlm.h_obs > 0)]
R['mon_halflife_obs_median_months'] = float(fin.h_obs.median()); R['mon_halflife_pred_median_months'] = float(fin.h_pred_rw.median())
R['mon_halflife_logcorr'] = float(np.corrcoef(np.log(fin.h_obs), np.log(fin.h_pred_rw))[0, 1]) if len(fin) > 2 else np.nan
R['mon_halflife_logslope'] = slope(np.log(fin.h_pred_rw), np.log(fin.h_obs)) if len(fin) > 2 else np.nan
# predicted vs observed post-cutoff MSE by series x k-bin
pv = []
for s, d in mm[mm.k > 0].groupby('series'):
    s0 = s0m.get(s, np.nan); sf = SF[SF.series == s].set_index('k').D
    for lo, hi in [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 24)]:
        dd = d[(d.k > lo) & (d.k <= hi)]
        if len(dd) < 5: continue
        kbar = dd.k.mean(); Dk = np.interp(kbar, sf.index.values, sf.values)
        pv.append(dict(series=s, kbin=f'{lo}-{hi}', kbar=kbar, obs=dd.z2.mean(), pred=s0 + Dk, n=len(dd)))
pv = pd.DataFrame(pv); pv.to_csv(f'{OUT}/monthly_pred_vs_obs_mse.csv', index=False)
if len(pv) > 2:
    R['mon_law_logcorr'] = float(np.corrcoef(np.log(pv.pred), np.log(pv.obs))[0, 1]); R['mon_law_logslope'] = slope(np.log(pv.pred), np.log(pv.obs))
    R['mon_law_ratio_median'] = float((pv.obs / pv.pred).median())
# empirical knowledge horizon per model: hinge fit of |z| on calendar month
horiz = []
mm['t'] = [int(x[:4]) * 12 + int(x[5:]) - 1 for x in mm.month]
for mo, d in mm.groupby('model'):
    best = None; y = d.az.values - d.groupby('series').az.transform('mean').values
    for tau in range(d.t.min() + 3, d.t.max() - 1):
        hinge = np.maximum(0, d.t.values - tau); X = np.c_[np.ones(len(d)), hinge]
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; sse = float(res @ res)
        if best is None or sse < best[0]: best = (sse, tau)
    tau = best[1]; lkm = pd.Series(d.drop_duplicates('series').last_known_month).dropna()
    lkm_t = np.median([int(x[:4]) * 12 + int(x[5:7]) - 1 for x in lkm if isinstance(x, str) and len(x) >= 7]) if len(lkm) else np.nan
    c = d.cut.iloc[0]
    horiz.append(dict(model=mo, label=d.label.iloc[0], cutoff_t=c.year * 12 + c.month - 1, empirical_tau=tau, self_report_t=lkm_t))
horiz = pd.DataFrame(horiz); horiz.to_csv(f'{OUT}/knowledge_horizon.csv', index=False)
R['horizon_corr_empirical_vs_cutoff'] = float(horiz.empirical_tau.corr(horiz.cutoff_t))
R['horizon_mean_lag_selfreport_minus_cutoff_months'] = float((horiz.self_report_t - horiz.cutoff_t).mean())
R['horizon_mean_lag_empirical_minus_cutoff_months'] = float((horiz.empirical_tau - horiz.cutoff_t).mean())
# robustness: replicate mean, no-adaptive models, training cutoff
mrm = mp.groupby(['model', 'series', 'month'])[['pred', 'lo', 'hi']].mean().reset_index(); mrm['last_known_month'] = None
mm_rm = build_m(mrm); mm_rm['bin'] = pd.cut(mm_rm.k, [b[0] for b in BINS] + [1e9], labels=BLAB, right=False)
R['mon_event_az_repmean'] = dict(zip(POSTB, map(float, event_fe(mm_rm, 'az'))))
R['mon_event_az_no_adaptive'] = dict(zip(POSTB, map(float, event_fe(mm[mm.thinking == 'disabled'], 'az'))))
mm_tr = build_m(mp1, 'train_cutoff'); mm_tr['bin'] = pd.cut(mm_tr.k, [b[0] for b in BINS] + [1e9], labels=BLAB, right=False)
R['mon_event_az_traincut'] = dict(zip(POSTB, map(float, event_fe(mm_tr, 'az'))))
rrm = mp.pivot_table(index=['model', 'series', 'month'], columns='rep', values='pred').dropna()
R['mon_rep_corr_z'] = float(((rrm[1] - rrm[2]).abs() / rrm.reset_index().series.map(scale).values).mean()) if 2 in rrm.columns else np.nan
models.to_csv(f'{OUT}/models.csv', index=False)
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
json.dump(clean(R), open(f'{OUT}/results.json', 'w'), indent=1, default=str)
print(json.dumps(clean(R), indent=1, default=str)[:6000])
