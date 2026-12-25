"""Extended statistical analyses for the GSS arm (cutoff tests, mode stratification, anchoring, volatility).
Usage: python3 a5_gss_revision.py <WORK_DIR> <TRUTH_EXT_CSV> [B]
  WORK_DIR   : directory holding results/ from a4_analysis*.py (gss_merged_rep1.csv, models.csv, results.json),
               truth_gss.csv, pred_gss.csv, design_meta.json and the prompts_and_requests/req_gss_*.jsonl copies
  TRUTH_EXT  : truth_gss_ext.csv written by a5_stage_gss_ext.py (design-based variances, alternative weights, mode splits)
Writes results_rev/gss_*.csv and results_rev/rev_gss.json."""
import json, sys, os, itertools, re, numpy as np, pandas as pd
from datetime import date
from scipy import stats
W = sys.argv[1]; TEXT = sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
OUT = f'{W}/results_rev'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261214)
R = {}
def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); X = np.c_[np.ones_like(x), x]
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])
meta = json.load(open(f'{W}/design_meta.json'))
models = pd.read_csv(f'{W}/results/models.csv', parse_dates=['cutoff', 'train_cutoff'])
LAB = dict(zip(models.model, models.label))
g = pd.read_csv(f'{W}/results/gss_merged_rep1.csv'); g['ae'] = g.e_all.abs(); g['e2'] = g.e_all ** 2
gp_all = pd.read_csv(f'{W}/pred_gss.csv')
TX = pd.read_csv(TEXT)
TXa = TX[TX.group == 'all'].set_index(['var', 'year'])
REL24 = date(2025, 5, 22)
models['gap24'] = [(c.date() - REL24).days for c in models.cutoff]
UNEXP4 = models[models.gap24 < 30].model.tolist()          # reliable-knowledge cutoff before release + 30 days
UNEXP2 = models[models.gap24 < 0].model.tolist()           # reliable-knowledge cutoff before release
R['groups'] = dict(unexposed_margin30=[LAB[m] for m in UNEXP4], unexposed_nomargin=[LAB[m] for m in UNEXP2],
                   training_cutoff_before_release=[LAB[m] for m, c in zip(models.model, models.train_cutoff) if c.date() < REL24],
                   gap_days={LAB[m]: int(d) for m, d in zip(models.model, models.gap24)})
STRONG = json.load(open(f'{W}/results/results.json'))['gss_strong_models']
WEAK = [m for m in models.model if m not in STRONG]
DISABLED = models[models.thinking == 'disabled'].model.tolist()
# ---------------------------------------------------------------- item batteries and prompt batches (clusters)
def battery(v):
    for p in ['nat', 'con', 'ab', 'fe', 'racdif', 'spk', 'col', 'lib', 'help', 'suicide', 'job', 'fin', 'sat', 'hap', 'sex', 'pray', 'reborn']:
        if v.startswith(p): return p
    if v in ('premarsx', 'teensex', 'xmarsex', 'homosex', 'pornlaw', 'sexeduc', 'pillok'): return 'sexmorals'
    if v in ('letdie1',): return 'suicide'
    return v
g['battery'] = g['var'].map(battery)
R['n_batteries'] = int(g.battery.nunique())
# ================================================================= 1. difference-in-differences and placebos
def did_table(g, y1, y0, err='e_all', sq=False):
    f = (lambda x: x ** 2) if sq else np.abs
    a = g[g.year == y1].set_index(['model', 'var'])[err].apply(f)
    b = g[g.year.isin(y0 if isinstance(y0, (list, tuple)) else [y0])].groupby(['model', 'var'])[err].apply(lambda x: f(x).mean())
    d = (a - b).dropna().reset_index(); d.columns = ['model', 'var', 'd']
    return d.pivot(index='var', columns='model', values='d')
def did_est(P, unexp):
    # mean over items within model, then over models (as in the published estimator, averaging within model first)
    pm = P.mean(axis=0, skipna=True)
    u = [m for m in P.columns if m in unexp]; e = [m for m in P.columns if m not in unexp]
    return float(pm[u].mean() - pm[e].mean())
def did_boot(P, unexp, B, cluster=None):
    u = [m for m in P.columns if m in unexp]; e = [m for m in P.columns if m not in unexp]
    items = P.index.values; out = np.empty(B)
    if cluster is not None:
        cl = pd.Series(cluster, index=items); ucl = cl.unique(); idx = {c: np.where(cl.values == c)[0] for c in ucl}
    for b in range(B):
        if cluster is None: ii = rng.choice(len(items), len(items))
        else: ii = np.concatenate([idx[c] for c in rng.choice(ucl, len(ucl))])
        mu = rng.choice(u, len(u)); me = rng.choice(e, len(e)); Q = P.iloc[ii]
        out[b] = np.nanmean(Q[mu].mean(axis=0).values) - np.nanmean(Q[me].mean(axis=0).values)
    return out
P_main = did_table(g, 2024, 2022)
est = did_est(P_main, UNEXP4); bb = did_boot(P_main, UNEXP4, B)
R['did_main'] = dict(est=est, ci=ci(bb), note='bootstrap resamples items and, independently, models within each group; means within model first')
pm = P_main.mean(axis=0)
R['did_main_group_changes'] = dict(unexposed=float(pm[[m for m in pm.index if m in UNEXP4]].mean()), exposed=float(pm[[m for m in pm.index if m not in UNEXP4]].mean()))
# item-only bootstrap (models fixed) and battery- and batch-clustered versions
bb_items = np.empty(B); items = P_main.index.values
for b in range(B):
    Q = P_main.iloc[rng.choice(len(items), len(items))]; bb_items[b] = did_est(Q, UNEXP4)
R['did_main_item_only_ci'] = ci(bb_items)
bat = g.drop_duplicates('var').set_index('var').battery.reindex(P_main.index).values
R['did_main_battery_cluster_ci'] = ci(did_boot(P_main, UNEXP4, B, cluster=bat))
bch = g.drop_duplicates('var').set_index('var').batch.reindex(P_main.index).values
R['did_main_batch_cluster_ci'] = ci(did_boot(P_main, UNEXP4, B, cluster=bch))
# exact permutation over all assignments of four "unexposed" labels among 14 models
cols = list(P_main.columns); pmv = P_main.mean(axis=0)
perm = np.array([pmv[list(c)].mean() - pmv[[m for m in cols if m not in c]].mean() for c in itertools.combinations(cols, len(UNEXP4))])
R['did_main_permutation'] = dict(n_assignments=int(len(perm)), p_two_sided=float(np.mean(np.abs(perm) >= abs(est) - 1e-12)),
                                 perm_2p5_97p5=[float(np.percentile(perm, 2.5)), float(np.percentile(perm, 97.5))])
# no-margin grouping, excluding adaptive-reasoning models, replicate means, partisan groups -- all with intervals
est2 = did_est(P_main, UNEXP2); R['did_nomargin'] = dict(est=est2, ci=ci(did_boot(P_main, UNEXP2, B)))
Pd = P_main[[m for m in P_main.columns if m in DISABLED]]
R['did_no_adaptive'] = dict(est=did_est(Pd, UNEXP4), ci=ci(did_boot(Pd, UNEXP4, B)))
gm = gp_all.groupby(['model', 'var', 'year'])[['all']].mean().reset_index().merge(g[['model', 'var', 'year', 't_all']].drop_duplicates(), on=['model', 'var', 'year'])
gm['e_all'] = gm['all'] - gm['t_all']; Prm = did_table(gm, 2024, 2022)
R['did_repmean'] = dict(est=did_est(Prm, UNEXP4), ci=ci(did_boot(Prm, UNEXP4, B)))
for pg in ['dem', 'ind', 'rep']:
    Pp = did_table(g, 2024, 2022, err=f'e_{pg}'); R[f'did_party_{pg}'] = dict(est=did_est(Pp, UNEXP4), ci=ci(did_boot(Pp, UNEXP4, B)))
Psq = did_table(g, 2024, 2022, sq=True); R['did_sq'] = dict(est=did_est(Psq, UNEXP4), ci=ci(did_boot(Psq, UNEXP4, B)))
# leave-one-model-out
R['did_leave_one_model_out'] = {LAB[m]: did_est(P_main.drop(columns=m), UNEXP4) for m in P_main.columns}
# placebo contrasts: same grouping applied to earlier wave pairs, when neither group could have learnt the later wave differently
plac = {}
for y0, y1 in [(2010, 2012), (2012, 2014), (2014, 2016), (2016, 2018), (2018, 2021), (2021, 2022)]:
    P = did_table(g, y1, y0); plac[f'{y0}-{y1}'] = dict(est=did_est(P, UNEXP4), ci=ci(did_boot(P, UNEXP4, B)))
plac['2022-2024 (main)'] = R['did_main']
R['did_placebo_pairs'] = plac
# within-family comparisons holding the reasoning setting fixed (all disabled)
fam = {'opus': (['claude-opus-4-5-20251101', 'claude-opus-4-6'], ['claude-opus-4-7', 'claude-opus-4-8', 'claude-opus-5']),
       'sonnet': (['claude-sonnet-4-5-20250929'], ['claude-sonnet-4-6', 'claude-sonnet-5']),
       'haiku': (['claude-haiku-4-5-20251001'], ['claude-haiku-5-5'])}
for k, (u, e) in fam.items():
    P = P_main[u + e]
    bbf = np.empty(B)
    for b in range(B):
        Q = P.iloc[rng.choice(len(P), len(P))]; bbf[b] = Q[u].mean(axis=0).mean() - Q[e].mean(axis=0).mean()
    R[f'did_within_{k}'] = dict(est=float(P[u].mean(axis=0).mean() - P[e].mean(axis=0).mean()), ci=ci(bbf), unexposed=[LAB[m] for m in u], exposed=[LAB[m] for m in e])
# size of a full-retrieval effect for comparison: how far exposed models' 2024 error would fall if 2024 were retrieved like 2010-2016
mat = g[g.year <= 2016].groupby('model').ae.mean(); e24 = g[g.year == 2024].groupby('model').ae.mean(); e22 = g[g.year == 2022].groupby('model').ae.mean()
exp_models = [m for m in models.model if m not in UNEXP4]
R['full_retrieval_benchmark_pp'] = float((e24[exp_models] - mat[exp_models]).mean())
R['did_upper_as_share_of_full_retrieval'] = float(R['did_main']['ci'][1] / R['full_retrieval_benchmark_pp'])
pmd = pd.DataFrame({'model': P_main.columns, 'label': [LAB[m] for m in P_main.columns], 'd': pm.values})
pmd = pmd.merge(models[['model', 'gap24', 'thinking']], on='model'); pmd['group'] = np.where(pmd.model.isin(UNEXP2), 'before release', np.where(pmd.model.isin(UNEXP4), 'within 30 days after', 'later'))
cis = {m: ci([np.nanmean(P_main[m].values[rng.choice(len(P_main), len(P_main))]) for _ in range(1000)]) for m in P_main.columns}
pmd['lo'] = pmd.model.map(lambda m: cis[m][0]); pmd['hi'] = pmd.model.map(lambda m: cis[m][1]); pmd.to_csv(f'{OUT}/gss_did_per_model.csv', index=False)
# coverage difference-in-differences (2024 vs 2016-2022) by group
cv = g.assign(grp=np.where(g.model.isin(UNEXP4), 'unexposed', 'exposed')).groupby(['grp', g.year.isin([2016, 2018, 2021, 2022]).map({True: 'pre', False: 'other'})]).inside.mean()
c24 = g[g.year == 2024].assign(grp=np.where(g[g.year == 2024].model.isin(UNEXP4), 'unexposed', 'exposed')).groupby('grp').inside.mean()
cpre = g[g.year.isin([2016, 2018, 2021, 2022])].assign(grp=lambda d: np.where(d.model.isin(UNEXP4), 'unexposed', 'exposed')).groupby('grp').inside.mean()
R['coverage_by_group'] = {k: dict(pre_2016_2022=float(cpre[k]), y2024=float(c24[k])) for k in c24.index}
R['coverage_did'] = float((c24['exposed'] - cpre['exposed']) - (c24['unexposed'] - cpre['unexposed']))
# ================================================================= 2. survey mode: reference values by interview mode and by randomized sequence arm
mode_rows = []
for (v, y), r in TXa.iterrows():
    if y not in (2021, 2022, 2024): continue
    mode_rows.append(dict(var=v, year=y, t_all=r.truth, t_inperson=r.get('truth_inperson'), t_web=r.get('truth_web'),
                          t_arm_ip=r.get('truth_arm_ipfirst'), t_arm_web=r.get('truth_arm_webfirst'),
                          n_ip=r.get('n_inperson'), n_web=r.get('n_web'), vs_ip=r.get('vsrs_inperson'), vs_web=r.get('vsrs_web'),
                          n_aip=r.get('n_arm_ipfirst'), n_aweb=r.get('n_arm_webfirst'), vs_aip=r.get('vsrs_arm_ipfirst'), vs_aweb=r.get('vsrs_arm_webfirst')))
MD = pd.DataFrame(mode_rows)
MD['mode_gap'] = MD.t_inperson - MD.t_web; MD['arm_gap'] = MD.t_arm_ip - MD.t_arm_web
deff_iy = (TXa['var_design'] / TXa['var_srs'])
MD['deff'] = [deff_iy.get((v, y), np.nan) for v, y in zip(MD['var'], MD.year)]
MD['arm_gap_se'] = np.sqrt((MD.vs_aip + MD.vs_aweb) * MD.deff)   # SRS variances inflated by the item-wave design effect
# item mode sensitivity: randomized sequence-arm contrast pooled over 2022 and 2024 (sampling-corrected squared gap)
ms = MD[MD.year.isin([2022, 2024])].groupby('var').apply(lambda d: pd.Series({
    'arm_gap_mean': d.arm_gap.mean(), 'arm_gap_abs': d.arm_gap.abs().mean(),
    'arm_gap_sq_net': np.nanmean(d.arm_gap ** 2 - d.arm_gap_se ** 2),
    'mode_gap_abs': d.mode_gap.abs().mean()})).reset_index()
ms.to_csv(f'{OUT}/gss_item_mode_sensitivity.csv', index=False)
R['mode_sensitivity_summary'] = dict(median_abs_arm_gap=float(ms.arm_gap_abs.median()), median_abs_realized_mode_gap=float(ms.mode_gap_abs.median()),
                                     share_items_arm_gap_net_positive=float((ms.arm_gap_sq_net > 0).mean()))
gm_ = g.merge(MD[['var', 'year', 't_inperson', 't_web', 't_arm_ip', 't_arm_web']], on=['var', 'year'], how='left')
mode_err = []
for y in (2021, 2022, 2024):
    d = gm_[gm_.year == y]
    for tier, mods in [('strong', STRONG), ('weak', WEAK)]:
        dd = d[d.model.isin(mods)]
        rec = dict(year=y, tier=tier)
        for lab, col in [('all', 't_all'), ('in-person', 't_inperson'), ('web', 't_web'), ('arm in-person first', 't_arm_ip'), ('arm web first', 't_arm_web')]:
            ok = dd[col].notna(); rec[f'mae_{lab}'] = float((dd['all'][ok] - dd[col][ok]).abs().mean()) if ok.any() else np.nan
        mode_err.append(rec)
ME = pd.DataFrame(mode_err); ME.to_csv(f'{OUT}/gss_mode_reference_errors.csv', index=False)
R['mode_reference_errors'] = ME.round(3).to_dict('records')
# strong-tier recent/mature error ratio within strata of item mode sensitivity
ms['mode_tercile'] = pd.qcut(ms.arm_gap_abs.rank(method='first'), 3, labels=['low', 'mid', 'high'])
gg = g.merge(ms[['var', 'mode_tercile', 'arm_gap_abs']], on='var')
def tier_wave_ratio(d, mods, years_recent=(2021, 2022, 2024)):
    out = {}
    for m in mods:
        dm = d[d.model == m]; base = dm[dm.year <= 2016].ae.mean()
        out[m] = {y: dm[dm.year == y].ae.mean() / base for y in years_recent}
        out[m]['add'] = dm[dm.year.isin(years_recent)].ae.mean() - base
        out[m]['add_mse'] = dm[dm.year.isin(years_recent)].e2.mean() - dm[dm.year <= 2016].e2.mean()
    return pd.DataFrame(out).T.mean()
strat = {}
for t in ['low', 'mid', 'high']:
    d = gg[gg.mode_tercile == t]; its = d['var'].unique()
    est_s = tier_wave_ratio(d, STRONG); est_w = tier_wave_ratio(d, WEAK)
    bbs = []; bbw = []
    for b in range(min(B, 1000)):
        sel = rng.choice(its, len(its)); dd = pd.concat([d[d['var'] == v].assign(var=f'{v}#{i}') for i, v in enumerate(sel)])
        bbs.append(tier_wave_ratio(dd, STRONG).values); bbw.append(tier_wave_ratio(dd, WEAK).values)
    bbs = np.array(bbs); bbw = np.array(bbw)
    strat[t] = dict(n_items=int(len(its)), mean_abs_arm_gap=float(d.drop_duplicates('var').arm_gap_abs.mean()),
                    strong={k: dict(est=float(v), ci=ci(bbs[:, i])) for i, (k, v) in enumerate(est_s.items())},
                    weak={k: dict(est=float(v), ci=ci(bbw[:, i])) for i, (k, v) in enumerate(est_w.items())})
R['mode_strata'] = strat
# item-level: does the strong models' recent-minus-mature squared-error increase track mode sensitivity?
it = g[g.model.isin(STRONG)].groupby('var').apply(lambda d: d[d.year >= 2021].e2.mean() - d[d.year <= 2016].e2.mean()).rename('inc_strong').reset_index().merge(ms, on='var')
R['mode_item_spearman_inc_vs_armgap'] = float(stats.spearmanr(it.inc_strong, it.arm_gap_abs).correlation)
# ================================================================= 3. absolute versus relative deterioration ("better retrievers lose more")
mat = g[g.year <= 2016].groupby('model').agg(mae_m=('ae', 'mean'), mse_m=('e2', 'mean'))
rec = g[g.year >= 2021].groupby('model').agg(mae_r=('ae', 'mean'), mse_r=('e2', 'mean'))
BL = mat.join(rec).reset_index(); BL['label'] = BL.model.map(LAB); BL['d_mae'] = BL.mae_r - BL.mae_m; BL['d_mse'] = BL.mse_r - BL.mse_m
BL['tier'] = np.where(BL.model.isin(STRONG), 'strong', 'weak'); BL['thinking'] = BL.model.map(dict(zip(models.model, models.thinking)))
def biog(gx, mods=None):
    d = gx if mods is None else gx[gx.model.isin(mods)]
    m = d[d.year <= 2016].groupby('model').agg(a=('ae', 'mean'), s=('e2', 'mean')); r = d[d.year >= 2021].groupby('model').agg(a=('ae', 'mean'), s=('e2', 'mean'))
    lm, lr = np.log(m.a), np.log(r.a)
    return dict(slope_logr_on_logm=slope(lm, lr), corr_log_levels=float(np.corrcoef(lm, lr)[0, 1]),
                corr_logm_logratio=float(np.corrcoef(lm, lr - lm)[0, 1]), corr_logm_dmae=float(np.corrcoef(lm, r.a - m.a)[0, 1]),
                corr_mse_m_dmse=float(np.corrcoef(m.s, r.s - m.s)[0, 1]),
                strong_minus_weak_dmae=float((r.a - m.a)[[x for x in r.index if x in STRONG]].mean() - (r.a - m.a)[[x for x in r.index if x not in STRONG]].mean()),
                strong_minus_weak_dmse=float((r.s - m.s)[[x for x in r.index if x in STRONG]].mean() - (r.s - m.s)[[x for x in r.index if x not in STRONG]].mean()))
bio = biog(g); items_ = g['var'].unique(); idx = {v: np.where(g['var'].values == v)[0] for v in items_}
bbb = []
for b in range(B):
    sel = np.concatenate([idx[v] for v in rng.choice(items_, len(items_))]); bbb.append(biog(g.iloc[sel]))
R['biographer'] = {k: dict(est=v, ci=ci([x[k] for x in bbb])) for k, v in bio.items()}
bio_d = biog(g, DISABLED); R['biographer_disabled_only'] = bio_d
# split-sample: rank and normalize with one random half of items, evaluate on the other half
sp = []
for b in range(1000):
    perm_items = rng.permutation(items_); A = set(perm_items[:len(items_) // 2])
    ga = g[g['var'].isin(A)]; gb = g[~g['var'].isin(A)]
    ma = ga[ga.year <= 2016].groupby('model').ae.mean()
    mb = gb[gb.year <= 2016].groupby('model').ae.mean(); rb = gb[gb.year >= 2021].groupby('model').ae.mean()
    sp.append(dict(corr_logratio=float(np.corrcoef(np.log(ma), np.log(rb / mb))[0, 1]), corr_dmae=float(np.corrcoef(np.log(ma), rb - mb)[0, 1]),
                   top7_minus_rest_dmae=float((rb - mb)[ma.sort_values().index[:7]].mean() - (rb - mb)[ma.sort_values().index[7:]].mean())))
SP = pd.DataFrame(sp)
R['biographer_split_sample'] = {c: dict(mean=float(SP[c].mean()), pct2p5=float(SP[c].quantile(.025)), pct97p5=float(SP[c].quantile(.975))) for c in SP.columns}
# common additive-shock null: identical squared-error increment for every model
tau2 = float(BL.d_mse.mean()); BL['mae_r_null'] = np.sqrt(BL.mae_m ** 2 + tau2 * (BL.mae_m ** 2 / BL.mse_m))
R['common_shock_tau2'] = tau2
R['common_shock_corr_logm_logratio_under_null'] = float(np.corrcoef(np.log(BL.mae_m), np.log(BL.mae_r_null / BL.mae_m))[0, 1])
# test of equal squared-error increments across models (item bootstrap of the spread)
def spread(gx):
    m = gx[gx.year <= 2016].groupby('model').e2.mean(); r = gx[gx.year >= 2021].groupby('model').e2.mean(); d = r - m
    return float(d[[x for x in d.index if x in STRONG]].mean() - d[[x for x in d.index if x not in STRONG]].mean())
R['dmse_strong_minus_weak'] = dict(est=spread(g), ci=ci([spread(g.iloc[np.concatenate([idx[v] for v in rng.choice(items_, len(items_))])]) for _ in range(min(B, 1000))]))
BL.to_csv(f'{OUT}/gss_model_absolute_relative.csv', index=False)
# ================================================================= 4. anchoring: decomposition, measurement-error-corrected slopes, competing anchors
piv = g.pivot_table(index=['model', 'var'], columns='year', values=['all', 't_all']).dropna()
dec = []
for tag, mods in [('all', list(models.model)), ('unexposed', UNEXP4), ('exposed', [m for m in models.model if m not in UNEXP4]), ('strong', STRONG), ('weak', WEAK)]:
    p = piv[piv.index.get_level_values('model').isin(mods)]
    e0 = p[('all', 2022)] - p[('t_all', 2022)]; u = (p[('all', 2024)] - p[('all', 2022)]) - (p[('t_all', 2024)] - p[('t_all', 2022)])
    dec.append(dict(group=tag, mse2024=float(((e0 + u) ** 2).mean()), start_error=float((e0 ** 2).mean()), missed_change=float((u ** 2).mean()),
                    cross=float((2 * e0 * u).mean()), mean_sq_true_change=float(((p[('t_all', 2024)] - p[('t_all', 2022)]) ** 2).mean()),
                    mean_sq_pred_change=float(((p[('all', 2024)] - p[('all', 2022)]) ** 2).mean())))
R['anchor_decomposition_2024'] = dec
# EIV-corrected slopes of predicted on observed change, using design-based sampling variances of the two waves
vd = TXa['var_design']
eiv = {}
for y0, y1 in [(2010, 2012), (2012, 2014), (2014, 2016), (2016, 2018), (2018, 2021), (2021, 2022), (2022, 2024)]:
    for tier, mods in [('all', list(models.model)), ('strong', STRONG), ('weak', WEAK)]:
        p = piv[piv.index.get_level_values('model').isin(mods)]
        dp = (p[('all', y1)] - p[('all', y0)]).values; dt = (p[('t_all', y1)] - p[('t_all', y0)]).values
        vv = np.array([vd.get((v, y1), np.nan) + vd.get((v, y0), np.nan) for v in p.index.get_level_values('var')])
        items_p = p.index.get_level_values('var').values; uni = np.unique(items_p); ix = {v: np.where(items_p == v)[0] for v in uni}
        def corr_slope(sel):
            s = slope(dt[sel], dp[sel]); varx = np.var(dt[sel]); lam = (varx - np.nanmean(vv[sel])) / varx
            return s, s / lam, lam
        s, sc, lam = corr_slope(np.arange(len(dt)))
        bbx = np.array([corr_slope(np.concatenate([ix[v] for v in rng.choice(uni, len(uni))])) for _ in range(min(B, 1000))])
        eiv[f'{y0}-{y1}|{tier}'] = dict(slope=s, slope_ci=ci(bbx[:, 0]), reliability=lam, slope_corrected=sc, corrected_ci=ci(bbx[:, 1]))
R['anchor_slopes_eiv'] = eiv
# competing anchors for the 2024 estimate: distance to own 2022 estimate, published 2022 and 2018 values, 1990-2018 item mean, own 2010-2016 mean
lr = TX[(TX.group == 'all') & (TX.year >= 1990) & (TX.year <= 2018)].groupby('var').truth.mean()
anc = []
for (m, v), r in piv.iterrows():
    anc.append(dict(model=m, var=v, yhat24=r[('all', 2024)], own22=r[('all', 2022)], own_mature=np.mean([r[('all', y)] for y in (2010, 2012, 2014, 2016)]),
                    y22=r[('t_all', 2022)], y21=r[('t_all', 2021)], y18=r[('t_all', 2018)], y24=r[('t_all', 2024)], lrmean=lr.get(v, np.nan)))
AN = pd.DataFrame(anc)
dist = {}
for tier, mods in [('all', list(models.model)), ('strong', STRONG), ('weak', WEAK)]:
    d = AN[AN.model.isin(mods)]
    dist[tier] = {k: float(((d.yhat24 - d[k]) ** 2).mean()) for k in ['own22', 'own_mature', 'y24', 'y22', 'y21', 'y18', 'lrmean']}
R['anchor_distance_mse'] = dist
# retrieval index by wave: does the estimate for wave w carry that wave's idiosyncratic deviation from the item's smooth path?
# smooth path = quadratic in year fitted to the item's 1998-2024 waves excluding w; slope of (estimate - path) on (published - path)
TXs = TX[(TX.group == 'all') & (TX.year >= 1998)].sort_values(['var', 'year'])
dev = {}
for v, h in TXs.groupby('var'):
    for w_ in [2010, 2012, 2014, 2016, 2018, 2021, 2022, 2024]:
        o = h[h.year != w_]
        if (h.year == w_).any() and len(o) >= 5:
            cf = np.polyfit(o.year - 2010, o.truth, 2); dev[(v, w_)] = (float(np.polyval(cf, w_ - 2010)), float(h[h.year == w_].truth.iloc[0]))
gr = g.copy(); gr['path'] = [dev.get((v, y), (np.nan, np.nan))[0] for v, y in zip(gr['var'], gr.year)]
gr['dpub'] = gr.t_all - gr.path; gr['dest'] = gr['all'] - gr.path
ret = {}
lowmode = set(ms[ms.mode_tercile == 'low']['var'])
for tier, mods, itset in [('strong', STRONG, None), ('weak', WEAK, None), ('strong_lowmode', STRONG, lowmode)]:
    for w_ in [2010, 2012, 2014, 2016, 2018, 2021, 2022, 2024]:
        d = gr[(gr.year == w_) & gr.model.isin(mods)].dropna(subset=['dpub', 'dest'])
        if itset is not None: d = d[d['var'].isin(itset)]
        uni = d['var'].unique(); ix = {v: np.where(d['var'].values == v)[0] for v in uni}
        bbx = [slope(d.dpub.values[s_], d.dest.values[s_]) for s_ in (np.concatenate([ix[v] for v in rng.choice(uni, len(uni))]) for _ in range(min(B, 1000)))]
        ret[f'{tier}|{w_}'] = dict(est=slope(d.dpub, d.dest), ci=ci(bbx), sd_dev=float(d.drop_duplicates('var').dpub.std()))
R['retrieval_index_by_wave'] = ret
# self-reported last known wave versus which wave the 2024 estimate is closest to
lk = g.drop_duplicates(['model', 'var'])[['model', 'var', 'last_known_year']]
AN2 = AN.merge(lk, on=['model', 'var'])
cl = AN2.assign(c18=(AN2.yhat24 - AN2.y18).abs(), c22=(AN2.yhat24 - AN2.y22).abs())
R['anchor_selfreport_closeness'] = {str(int(k)): dict(n=int(len(d)), share_closer_to_2022=float((d.c22 < d.c18).mean())) for k, d in cl.groupby('last_known_year') if len(d) >= 20}
AN.to_csv(f'{OUT}/gss_anchor_candidates.csv', index=False)
# ================================================================= 5. persistence per model (2024, matched items)
T = TX[TX.group == 'all'].set_index(['var', 'year']).truth
per = []
for m, d in g[g.year == 2024].groupby('model'):
    pe = np.array([T.get((v, 2022), np.nan) for v in d['var']]) - d.t_all.values; me = d.e_all.values
    ok = np.isfinite(pe) & np.isfinite(me); dd = me[ok] ** 2 - pe[ok] ** 2
    bbx = [np.mean(dd[rng.choice(len(dd), len(dd))]) for _ in range(1000)]
    per.append(dict(model=m, label=LAB[m], n=int(ok.sum()), mse_model=float(np.mean(me[ok] ** 2)), mse_persist=float(np.mean(pe[ok] ** 2)), diff=float(dd.mean()), lo=ci(bbx)[0], hi=ci(bbx)[1]))
PER = pd.DataFrame(per); PER.to_csv(f'{OUT}/gss_persistence_per_model.csv', index=False)
R['gss_persistence_models_beaten'] = int((PER['diff'] > 0).sum()); R['gss_persistence_min_model_mse'] = float(PER.mse_model.min())
# sampling noise in the persistence benchmark: design-based variance of the 2022 and 2024 references
R['gss_persist_sampling_var_pp2'] = float(np.nanmean([TXa['var_design'].get((v, 2022), np.nan) + TXa['var_design'].get((v, 2024), np.nan) for v in g['var'].unique()]))
# ================================================================= 6. interval score for 80% intervals (alpha = 0.2)
def iscore(lo, hi, y, a=0.2):
    return (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
g['IS'] = iscore(g.lo, g.hi, g.t_all)
# benchmark: persistence interval from the item's historical changes over comparable gaps (1990-2018 consecutive waves)
hist = TX[(TX.group == 'all') & (TX.year >= 1990) & (TX.year <= 2018)].sort_values(['var', 'year'])
qch = hist.groupby('var').apply(lambda h: pd.Series({'q10': np.percentile(np.diff(h.truth.values), 10), 'q90': np.percentile(np.diff(h.truth.values), 90)}))
isb = []
for y, prev in [(2022, 2021), (2024, 2022)]:
    for v in g['var'].unique():
        if (v, y) in T.index and (v, prev) in T.index and v in qch.index:
            isb.append(dict(year=y, var=v, IS_persist=float(iscore(T[(v, prev)] + qch.loc[v, 'q10'], T[(v, prev)] + qch.loc[v, 'q90'], T[(v, y)]))))
ISB = pd.DataFrame(isb)
isr = g[g.year.isin([2022, 2024])].groupby(['year', np.where(g[g.year.isin([2022, 2024])].model.isin(UNEXP4), 'unexposed', 'exposed')]).IS.mean()
R['interval_score_gss'] = dict(models={f'{k[0]}|{k[1]}': float(v) for k, v in isr.items()}, persistence={str(k): float(v) for k, v in ISB.groupby('year').IS_persist.mean().items()},
                               by_wave_all_models={str(k): float(v) for k, v in g.groupby('year').IS.mean().items()})
# ================================================================= 7. volatility law with disjoint estimation windows, design-based sampling variance, tiers
TXv = TX[(TX.group == 'all')].sort_values(['var', 'year'])
def drift(v_end, deff=None, floor=0.05, start=1990):
    out = {}
    for v, h in TXv[(TXv.year >= start) & (TXv.year <= v_end)].groupby('var'):
        y = h.year.values; p = h.truth.values; dy = np.diff(y); dp = np.diff(p)
        if deff is None: sv = h.var_design.values; s = sv[1:] + sv[:-1]
        else: sr = h.var_srs.values; s = deff * (sr[1:] + sr[:-1])
        terms = (dp ** 2 - s) / dy
        out[v] = dict(v2_raw=float(np.mean(terms)), v2=float(max(np.mean(terms), floor)), m=len(terms), term_var=float(np.var(terms, ddof=1) / len(terms)) if len(terms) > 1 else np.nan)
    return pd.DataFrame(out).T
inc = g.groupby('var').apply(lambda d: pd.Series({
    'inc_all': d[d.year >= 2021].e2.mean() - d[d.year <= 2016].e2.mean(),
    'inc_strong': d[(d.year >= 2021) & d.model.isin(STRONG)].e2.mean() - d[(d.year <= 2016) & d.model.isin(STRONG)].e2.mean(),
    'inc24_strong': d[(d.year == 2024) & d.model.isin(STRONG)].e2.mean() - d[(d.year <= 2016) & d.model.isin(STRONG)].e2.mean(),
    's0_all_mature': d[d.year <= 2016].e2.mean(), 's0_strong_mature': d[(d.year <= 2016) & d.model.isin(STRONG)].e2.mean(),
    's0_weak_mature': d[(d.year <= 2016) & d.model.isin(WEAK)].e2.mean(), 's0_all_1622': d[d.year.isin([2016, 2018, 2021, 2022])].e2.mean()}))
law = {}
variants = {'v1990_2022_deff1.5 (published)': dict(v_end=2022, deff=1.5), 'v1990_2016_design': dict(v_end=2016), 'v1990_2018_design': dict(v_end=2018),
            'v1990_2016_deff1.0': dict(v_end=2016, deff=1.0), 'v1990_2016_deff2.0': dict(v_end=2016, deff=2.0),
            'v1990_2016_design_floor0.01': dict(v_end=2016, floor=0.01), 'v1990_2016_design_floor0.2': dict(v_end=2016, floor=0.2)}
VOL = {}
for name, kw in variants.items():
    vv = drift(**kw); VOL[name] = vv
    d = inc.join(vv[['v2']].astype(float), how='inner')
    for col in ['inc_all', 'inc_strong']:
        x = d.v2.values; y = d[col].values; ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
        bbx = []
        for b in range(min(B, 1000)):
            i = rng.choice(len(x), len(x)); bbx.append([slope(x[i], y[i]), stats.spearmanr(x[i], y[i]).correlation])
        bbx = np.array(bbx); ts = stats.theilslopes(y, x)
        loo = [slope(np.delete(x, j), np.delete(y, j)) for j in range(len(x))]
        q = pd.qcut(pd.Series(x).rank(method='first'), 3, labels=['low', 'mid', 'high'])
        law[f'{name}|{col}'] = dict(ols_slope_years=slope(x, y), ols_ci=ci(bbx[:, 0]), spearman=float(stats.spearmanr(x, y).correlation), spearman_ci=ci(bbx[:, 1]),
                                    theil_sen=float(ts[0]), theil_sen_ci=[float(ts[2]), float(ts[3])], loo_range=[float(min(loo)), float(max(loo))],
                                    n_floor=int((vv.v2_raw.astype(float) < kw.get('floor', 0.05)).sum()),
                                    terciles={str(k): dict(v2=float(np.mean(x[q.values == k])), inc=float(np.mean(y[q.values == k]))) for k in ['low', 'mid', 'high']})
R['gss_law_variants'] = law
# empirical-Bayes shrinkage of item volatility (normal-normal, method of moments) for the primary disjoint window
vv = VOL['v1990_2016_design'].astype(float); mu = vv.v2_raw.mean(); tau2_ = max(vv.v2_raw.var() - vv.term_var.mean(), 1e-6)
vv['v2_eb'] = np.maximum(mu + (tau2_ / (tau2_ + vv.term_var)) * (vv.v2_raw - mu), 0.05)
d = inc.join(vv[['v2_eb']], how='inner'); x = d.v2_eb.values; y = d.inc_strong.values
R['gss_law_eb_strong'] = dict(ols_slope_years=slope(x, y), spearman=float(stats.spearmanr(x, y).correlation))
# influence: specific items and leave-one-battery-out (primary disjoint window, strong tier)
d = inc.join(VOL['v1990_2016_design'][['v2']].astype(float), how='inner'); d['battery'] = [battery(v) for v in d.index]
base_s = slope(d.v2, d.inc_strong)
R['gss_law_influence_strong'] = {'none': base_s, **{f'drop_{v}': slope(d.drop(v).v2, d.drop(v).inc_strong) for v in ['conarmy', 'jobfind', 'marblk', 'liveblks', 'tax', 'abnomore'] if v in d.index},
                                 'drop_top2_sigma0': slope(d.drop(['liveblks', 'marblk'], errors='ignore').v2, d.drop(['liveblks', 'marblk'], errors='ignore').inc_strong)}
lob = {bt: slope(dd.v2, dd.inc_strong) for bt, dd in [(bt, d[d.battery != bt]) for bt in d.battery.unique()]}
R['gss_law_leave_one_battery_out_strong'] = dict(min=float(min(lob.values())), max=float(max(lob.values())))
# half-lives by tier with mature-wave sigma0^2 and disjoint-window volatility; absolute tolerance horizons
HL = inc.join(VOL['v1990_2016_design'][['v2', 'v2_raw']].astype(float), how='inner')
for tier in ['strong', 'weak', 'all']:
    s0 = HL[f's0_{tier}_mature']; HL[f'h_{tier}'] = s0 / HL.v2
HL['h_all_published_def'] = HL.s0_all_1622 / VOL['v1990_2022_deff1.5 (published)'].v2.astype(float).reindex(HL.index)
for T_ in (3.0, 5.0):
    HL[f'tol{int(T_)}_strong_years'] = np.where(HL.s0_strong_mature < T_ ** 2, (T_ ** 2 - HL.s0_strong_mature) / HL.v2, 0.0)
HL['at_floor'] = HL.v2_raw < 0.05
HL.to_csv(f'{OUT}/gss_halflife_by_tier.csv')
def med_ci(s):
    s = s.dropna().values; return dict(median=float(np.median(s)), ci=ci([np.median(s[rng.choice(len(s), len(s))]) for _ in range(2000)]),
                                       iqr=[float(np.percentile(s, 25)), float(np.percentile(s, 75))], n=int(len(s)))
R['gss_halflife'] = {t: med_ci(HL[f'h_{t}']) for t in ['strong', 'weak', 'all']}
R['gss_halflife']['published_definition'] = med_ci(HL.h_all_published_def)
R['gss_halflife_strong_at_floor'] = int(HL.at_floor.sum())
R['gss_tolerance'] = {f'{T_}pp': dict(share_items_already_beyond=float((HL.s0_strong_mature >= T_ ** 2).mean()),
                                      median_years_among_rest=float(HL.loc[HL.s0_strong_mature < T_ ** 2, f'tol{int(T_)}_strong_years'].median())) for T_ in (3.0, 5.0)}
# observed versus predicted increase for strong models (drift accumulated from the mature midpoint 2013 to the recent midpoint 2022.3)
HL['pred_inc_strong'] = HL.v2 * (2022.33 - 2013.0)
R['gss_strong_obs_over_pred_increase_median'] = float((HL.inc_strong / HL.pred_inc_strong).median())
R['gss_strong_obs_vs_pred_increase_mean'] = dict(obs=float(HL.inc_strong.mean()), pred=float(HL.pred_inc_strong.mean()))
# ================================================================= 8. partisan groups: levels, gaps, anchoring of the gap
g['gap_pred'] = g.dem - g.repub; g['gap_true'] = g.t_dem - g.t_rep; g['gap_err'] = g.gap_pred - g.gap_true
pgr = g.groupby(['year', np.where(g.model.isin(STRONG), 'strong', 'weak')]).apply(lambda d: pd.Series({
    'mae_gap': d.gap_err.abs().mean(), 'mae_dem': d.e_dem.abs().mean(), 'mae_ind': d.e_ind.abs().mean(), 'mae_rep': d.e_rep.abs().mean(),
    'mean_signed_gap_err': d.gap_err.mean(), 'corr_gap': d.gap_pred.corr(d.gap_true)})).reset_index().rename(columns={'level_1': 'tier'})
pgr.to_csv(f'{OUT}/gss_partisan_by_wave_tier.csv', index=False)
R['partisan_gap_ratio_strong'] = float(pgr[(pgr.tier == 'strong') & (pgr.year >= 2021)].mae_gap.mean() / pgr[(pgr.tier == 'strong') & (pgr.year <= 2016)].mae_gap.mean())
R['partisan_gap_ratio_weak'] = float(pgr[(pgr.tier == 'weak') & (pgr.year >= 2021)].mae_gap.mean() / pgr[(pgr.tier == 'weak') & (pgr.year <= 2016)].mae_gap.mean())
pv = g.pivot_table(index=['model', 'var'], columns='year', values=['gap_pred', 'gap_true']).dropna()
dpg = pv[('gap_pred', 2024)] - pv[('gap_pred', 2022)]; dtg = pv[('gap_true', 2024)] - pv[('gap_true', 2022)]
R['partisan_gap_anchor_slope_22_24'] = slope(dtg, dpg)
R['partisan_gap_signed_error_recent'] = float(g[g.year >= 2021].gap_err.mean()); R['partisan_gap_signed_error_mature'] = float(g[g.year <= 2016].gap_err.mean())
R['partisan_gap_abs_true_recent_vs_mature'] = dict(recent=float(g[g.year >= 2021].drop_duplicates(['var', 'year']).gap_true.abs().mean()), mature=float(g[g.year <= 2016].drop_duplicates(['var', 'year']).gap_true.abs().mean()))
# ================================================================= 9. outlier items, prompt-wording defects, item position, reliability, decoding noise
top = g[g.year.isin([2016, 2018, 2021, 2022])].groupby('var').e2.mean().sort_values(ascending=False)
R['largest_error_items'] = {v: float(np.sqrt(top[v])) for v in top.index[:6]}
lb = g[g['var'].isin(['liveblks', 'marblk'])].groupby(['var', 'year']).agg(pred=('all', 'median'), truth=('t_all', 'first')).reset_index()
R['liveblks_marblk'] = lb.round(1).to_dict('records')
# defects in the item blocks sent to the models, identified by reading every block in prompts_and_requests/req_gss_*.jsonl:
#   question text cut mid-sentence (PREMARSX, HELPPOOR, HELPSICK, HELPNOT, EQWLTH, FEFAM); key response naming an unlabeled scale
#   point ("or 2", "or 2 or 3": HELPBLK, HELPPOOR, HELPSICK, HELPNOT, EQWLTH); a derived classification rather than a question (FUND)
defect = {'premarsx': ['question cut'], 'helppoor': ['question cut', 'unlabeled scale point'], 'helpsick': ['question cut', 'unlabeled scale point'],
          'helpnot': ['question cut', 'unlabeled scale point'], 'eqwlth': ['question cut', 'unlabeled scale points; only endpoints labeled'],
          'fefam': ['question cut'], 'helpblk': ['unlabeled scale point'], 'fund': ['derived classification']}
R['prompt_defect_items'] = defect
it_meta = {it['var']: it for it in meta['items']}
R['fund_label'] = it_meta.get('fund', {}).get('label')
excl = set(defect)
gx = g[~g['var'].isin(excl)]
Px = did_table(gx, 2024, 2022)
R['sens_exclude_defect_items'] = dict(n_excluded=len(excl), did=did_est(Px, UNEXP4), biographer=biog(gx)['corr_logm_logratio'],
                                      strong_ratio_recent=float(np.mean([gx[(gx.model == m) & (gx.year >= 2021)].ae.mean() / gx[(gx.model == m) & (gx.year <= 2016)].ae.mean() for m in STRONG])))
# item position within the prompt batch
pos = {}
for bi, b in enumerate(meta['batches']):
    for j, ii in enumerate(b): pos[meta['items'][ii]['var']] = j + 1
g['pos'] = g['var'].map(pos)
R['position_mae'] = {str(int(k)): float(v) for k, v in g.groupby('pos').ae.mean().items()}
R['position_slope_pp_per_position'] = slope(g.pos, g.ae)
# reliability and decoding noise from the replicated batches
rr = gp_all.pivot_table(index=['model', 'var', 'year'], columns='rep', values='all').dropna().reset_index()
rr = rr.merge(g[['model', 'var', 'year', 't_all']], on=['model', 'var', 'year'])
rr['mad'] = (rr[1] - rr[2]).abs(); rr['e1'] = rr[1] - rr.t_all; rr['eavg'] = (rr[1] + rr[2]) / 2 - rr.t_all
R['retest_per_model_mad'] = {LAB[m]: float(d.mad.mean()) for m, d in rr.groupby('model')}
mse1 = float((rr.e1 ** 2).mean()); mseavg = float((rr.eavg ** 2).mean())
R['decoding'] = dict(mse_rep1=mse1, mse_avg2=mseavg, decoding_var_est=2 * (mse1 - mseavg), share_of_mse=2 * (mse1 - mseavg) / mse1,
                     mad_strong=float(rr[rr.model.isin(STRONG)].mad.mean()), mad_weak=float(rr[rr.model.isin(WEAK)].mad.mean()),
                     corr_changes=float(rr.sort_values('year').groupby(['model', 'var']).apply(lambda d: pd.Series({'c1': d[1].diff().iloc[-1], 'c2': d[2].diff().iloc[-1]})).corr().iloc[0, 1]))
big = rr.sort_values('mad', ascending=False).head(12)
R['retest_largest_discrepancies'] = [dict(model=LAB[r.model], var=r['var'], year=int(r.year), rep1=float(r[1]), rep2=float(r[2]), truth=float(r.t_all)) for _, r in big.iterrows()]
# weights: published-target sensitivity (WTSSNRPS for all waves; WTSSALL for 2010-2018)
wsens = []
for col in ['truth_wtssnrps', 'truth_wtssall']:
    m_ = g.merge(TX[TX.group == 'all'][['var', 'year', col]], on=['var', 'year'])
    m_ = m_[m_[col].notna()]
    wsens.append(dict(weight=col.replace('truth_', ''), mean_abs_reference_shift=float((m_[col] - m_.t_all).drop_duplicates().abs().mean()),
                      mae_models_primary=float(m_.ae.mean()), mae_models_alt=float((m_['all'] - m_[col]).abs().mean())))
R['weight_sensitivity'] = wsens
m_ = g.merge(TX[TX.group == 'all'][['var', 'year', 'truth_wtssnrps']], on=['var', 'year']); m_['e_alt'] = m_['all'] - m_.truth_wtssnrps
Palt = did_table(m_.drop(columns='e_all').rename(columns={'e_alt': 'e_all'}), 2024, 2022)
R['did_weight_wtssnrps'] = did_est(Palt, UNEXP4)
# design effects and sampling floor
dv = TX[(TX.group == 'all') & TX['var'].isin(g['var'].unique()) & TX.year.isin([2010, 2012, 2014, 2016, 2018, 2021, 2022, 2024])].copy()
dv['deff'] = dv.var_design / dv.var_srs
R['design_effects'] = {str(int(k)): float(v) for k, v in dv.groupby('year').deff.median().items()}
R['sampling_floor_design_pp2'] = {str(int(k)): float(v) for k, v in dv.groupby('year').var_design.mean().items()}
R['sampling_floor_design_all_waves'] = float(dv.var_design.mean())
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(R), open(f'{OUT}/rev_gss.json', 'w'), indent=1)
print(json.dumps(clean(R), indent=1)[:20000])
