
"""Within-model contrasts that avoid the linear event-time identification problem."""
import json, sys, numpy as np, pandas as pd
W = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
OUT = f'{W}/results'; rng = np.random.default_rng(11)
R = json.load(open(f'{OUT}/results.json'))
g = pd.read_csv(f'{OUT}/gss_merged_rep1.csv'); g['ae'] = g.e_all.abs()
STRONG = R['gss_strong_models']; WEAK = [m for m in g.model.unique() if m not in STRONG]
def boot_ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
# within-model normalised GSS error by wave: MAE(m,w)/MAE(m, 2010-2016), averaged over a model tier; bootstrap over items
piv = g.pivot_table(index='var', columns=['model', 'year'], values='ae')
years = sorted(g.year.unique())
def tier_ratio(P, mods):
    out = {}
    for y in years:
        r = [np.nanmean(P[(m, y)].values) / np.nanmean(P[[(m, yy) for yy in years if yy <= 2016]].values) for m in mods if (m, y) in P]
        out[y] = float(np.nanmean(r))
    return out
rows = []
for tier, mods in [('strong', STRONG), ('weak', WEAK)]:
    est = tier_ratio(piv, mods); bb = {y: [] for y in years}
    for b in range(B):
        P = piv.iloc[rng.choice(len(piv), len(piv))]; e = tier_ratio(P, mods)
        for y in years: bb[y].append(e[y])
    for y in years: rows.append(dict(tier=tier, year=y, ratio=est[y], lo=boot_ci(bb[y])[0], hi=boot_ci(bb[y])[1]))
nr = pd.DataFrame(rows); nr.to_csv(f'{OUT}/gss_norm_ratio_by_wave.csv', index=False)
R['gss_norm_ratio'] = {f'{r.tier}_{r.year}': dict(est=r.ratio, ci=[r.lo, r.hi]) for r in nr.itertuples()}
# mean publication age of each wave at the strong models' cutoffs
from datetime import date
REL = {2010: date(2011, 4, 1), 2012: date(2013, 4, 1), 2014: date(2015, 4, 1), 2016: date(2017, 4, 1), 2018: date(2019, 4, 1), 2021: date(2021, 11, 1), 2022: date(2023, 5, 17), 2024: date(2025, 5, 22)}
models = pd.read_csv(f'{OUT}/models.csv', parse_dates=['cutoff'])
cs = models[models.model.isin(STRONG)].cutoff.dt.date
R['gss_wave_age_strong'] = {str(y): [float(min((c - d).days for c in cs) / 365.25), float(max((c - d).days for c in cs) / 365.25)] for y, d in REL.items()}
# monthly: event-time profile with model x series fixed effects only (descriptive), mature reference k < -18
mm = pd.read_csv(f'{OUT}/monthly_merged_rep1.csv')
ML = ['<-18', '-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12', '>12']
EDG = [-1e9, -18, -12, -6, 0, 3, 6, 9, 12, 1e9]
mm['mb'] = pd.cut(mm.k, EDG, labels=ML, right=False)
def prof(d, yv='az'):
    d = d.copy(); ref = d[d.mb == '<-18'].groupby(['model', 'series'])[yv].mean().rename('ref')
    d = d.join(ref, on=['model', 'series']); d['dv'] = d[yv] - d['ref']
    return d.groupby('mb', observed=False).dv.mean().reindex(ML).values
est = prof(mm); S = mm.series.unique(); Mo = mm.model.unique(); grp = {k: v for k, v in mm.groupby(['series', 'model'])}; bb = []
for b in range(B):
    parts = []
    for i, s in enumerate(rng.choice(S, len(S))):
        for j, m in enumerate(rng.choice(Mo, len(Mo))):
            p = grp[(s, m)].copy(); p['series'] = f'{s}#{i}'; p['model'] = f'{m}#{j}'; parts.append(p)
    bb.append(prof(pd.concat(parts)))
bb = np.array(bb)
R['mon_profile_msfe_az'] = {l: dict(est=float(est[i]), ci=boot_ci(bb[:, i])) for i, l in enumerate(ML)}
# step at the cutoff: last pre bin (-6..0) vs first post bin (0..3) within model x series
R['mon_step_at_cutoff'] = dict(est=float(est[4] - est[3]), ci=boot_ci(bb[:, 4] - bb[:, 3]))
R['mon_ramp_before_cutoff'] = dict(est=float(est[3] - est[0]), ci=boot_ci(bb[:, 3] - bb[:, 0]))
# knowledge horizon robust summaries
hz = pd.read_csv(f'{OUT}/knowledge_horizon.csv'); first = mm.assign(t=[int(x[:4]) * 12 + int(x[5:]) - 1 for x in mm.month]).t.min() + 3
hz['boundary'] = hz.empirical_tau <= first
lag = (hz.empirical_tau - hz.cutoff_t)[~hz.boundary]; lag_s = (hz.self_report_t - hz.cutoff_t).dropna()
R['horizon_empirical_nonboundary'] = dict(median=float(lag.median()), mean=float(lag.mean()), n=int(len(lag)), n_boundary=int(hz.boundary.sum()))
R['horizon_selfreport'] = dict(median=float(lag_s.median()), mean=float(lag_s.mean()), n=int(len(lag_s)), n_before_cutoff=int((lag_s < 0).sum()))
hz.to_csv(f'{OUT}/knowledge_horizon.csv', index=False)
json.dump(R, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
for k in ['gss_norm_ratio', 'gss_wave_age_strong', 'mon_profile_msfe_az', 'mon_step_at_cutoff', 'mon_ramp_before_cutoff', 'horizon_empirical_nonboundary', 'horizon_selfreport']: print(k, json.dumps(R[k])[:1500])
