"""Cross-developer replication and harness check (Gemini 4 and GPT-6 models reached through command-line agents).
Usage: python3 a6_crossfamily.py <WORK_DIR> <CLI_DIR> [B]
  WORK_DIR : holds results/ (gss_merged_rep1.csv, monthly_merged_rep1.csv, models.csv, results.json), results_rev/rev_gss.json,
             pred_gss.csv, pred_monthly.csv, truth_gss.csv, truth_monthly.csv (from a4_parse.py and the a5 scripts)
  CLI_DIR  : holds req_cli.jsonl and raw_cli.jsonl (from a6_cli_requests.py and a6_cli_runner.py)
Writes WORK_DIR/results_rev/xf_*.csv and WORK_DIR/results_rev/rev_crossfamily.json."""
import json, sys, os, re, numpy as np, pandas as pd
from datetime import date, timedelta
W, CLI = sys.argv[1:3]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
OUT = f'{W}/results_rev'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261220)
R = {}
def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); X = np.c_[np.ones_like(x), x]; return float(np.linalg.lstsq(X, y, rcond=None)[0][1])
meta = json.load(open(f'{W}/design_meta.json')); item_list = [it['var'] for it in meta['items']]
batches = meta['batches']; sgroups = meta['sgroups']; series = [s[0] for s in meta['series']]; YEARS = meta['years']
# ---------------------------------------------------------------- parse accepted CLI replies (same rules as a4_parse.py)
reqs = {json.loads(l)['id']: json.loads(l) for l in open(f'{CLI}/req_cli.jsonl')}
NEW = {}
for r in reqs.values(): NEW.setdefault(r['model'], dict(developer=r['developer'], cutoff=r['documented_cutoff'], cutoff_source=r['cutoff_source'], cli=r['cli'], cli_model=r['cli_model']))
def num(x):
    try:
        if isinstance(x, (list, tuple)): x = x[0]
        if isinstance(x, str): x = re.sub(r'[^0-9.\-]', '', x)
        v = float(x); return v if np.isfinite(v) else np.nan
    except Exception: return np.nan
def trip(x):
    if isinstance(x, (list, tuple)) and len(x) >= 3: return num(x[0]), num(x[1]), num(x[2])
    if isinstance(x, dict): return num(x.get('point', x.get('estimate'))), num(x.get('lower80', x.get('lower'))), num(x.get('upper80', x.get('upper')))
    return num(x), np.nan, np.nan
att = [json.loads(l) for l in open(f'{CLI}/raw_cli.jsonl')]
final = {}
for d in att:
    if d.get('parse_ok'): final[d['id']] = d
    elif d['id'] not in final: final[d['id']] = d
comp = pd.DataFrame([dict(id=k, model=reqs[k]['model'], task=reqs[k]['task'], valid=bool(final.get(k, {}).get('parse_ok')),
                          attempts=max([a['attempt'] for a in att if a['id'] == k], default=0)) for k in reqs])
R['completeness'] = dict(requests=int(len(comp)), valid=int(comp.valid.sum()), attempts=int(len(att)),
                         attempts_tool_use=int(sum(1 for a in att if a.get('tool_used'))), attempts_json_fail=int(sum(1 for a in att if not a.get('json_ok'))),
                         attempts_timeout=int(sum(1 for a in att if a.get('status') == 'TIMEOUT')),
                         unusable=comp[~comp.valid].id.tolist(), by_model=comp.groupby('model').agg(valid=('valid', 'sum'), n=('valid', 'size')).reset_index().to_dict('records'))
# documented syntax-only repair, as in a4_parse.py: when every attempt failed, a three-number interval closed with '}' instead of ']'
# before the "dem" field is corrected in the first attempt's reply (no number is altered); accepted only if no tool was used
def repair(t):
    fixed = re.sub(r'\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\}(?=\s*,\s*"dem")', r'[\1,\2,\3]', t)
    try: return json.loads(fixed[fixed.find('{'):fixed.rfind('}') + 1])
    except Exception: return None
REPAIRED = []
for rid in reqs:
    if final.get(rid, {}).get('parse_ok'): continue
    first = next((a for a in att if a['id'] == rid and a['attempt'] == 1), None)
    if first and not first.get('tool_used') and first.get('exit') == 0:
        js = repair(first.get('text') or '')
        want = [k.upper() for k in reqs[rid].get('items', [])] or reqs[rid].get('series', [])
        if js is not None and all(k in {x.upper() if reqs[rid]['task'] == 'gss' else x for x in js} for k in want):
            final[rid] = dict(first, parse_ok=True, repaired=True, js=js); REPAIRED.append(rid)
R['completeness']['repaired'] = REPAIRED
R['completeness']['valid_after_repair'] = int(sum(1 for k in reqs if final.get(k, {}).get('parse_ok')))
R['completeness']['unusable_after_repair'] = [k for k in reqs if not final.get(k, {}).get('parse_ok')]
G, M = [], []
for rid, d in final.items():
    if not d.get('parse_ok'): continue
    r = reqs[rid]; t = d['text']; js = d['js'] if d.get('repaired') else json.loads(t[t.find('{'):t.rfind('}') + 1])
    if r['task'] == 'gss':
        jsu = {k.upper(): v for k, v in js.items()}
        for var in r['items']:
            rec = jsu.get(var.upper(), {}); lky = num(rec.get('last_known_year')) if isinstance(rec, dict) else np.nan
            for y in YEARS:
                e = rec.get(str(y), rec.get(y)) if isinstance(rec, dict) else None
                if isinstance(e, dict):
                    p, lo, hi = trip(e.get('all'))
                    G.append(dict(model=r['model'], var=var, year=y, all=p, lo=lo, hi=hi, dem=num(e.get('dem')), ind=num(e.get('ind')), repub=num(e.get('rep')), last_known_year=lky, batch=r['batch']))
    else:
        for s in r['series']:
            rec = js.get(s, {}); lkm = rec.get('last_known_month') if isinstance(rec, dict) else None
            for mo, v in (rec.get('estimates', {}) if isinstance(rec, dict) else {}).items():
                p, lo, hi = trip(v); M.append(dict(model=r['model'], series=s, month=mo, pred=p, lo=lo, hi=hi, last_known_month=lkm, group=r['group']))
gn = pd.DataFrame(G); mn = pd.DataFrame(M)
gn.to_csv(f'{OUT}/xf_pred_gss_cli.csv', index=False); mn.to_csv(f'{OUT}/xf_pred_monthly_cli.csv', index=False)
# ---------------------------------------------------------------- GSS: errors for new models and the 14 Claude models (API, October)
TG = pd.read_csv(f'{W}/truth_gss.csv'); T = TG[TG.group == 'all'].set_index(['var', 'year']).truth
gn['t_all'] = [T.get((v, y), np.nan) for v, y in zip(gn['var'], gn.year)]; gn['e_all'] = gn['all'] - gn.t_all
gn['inside'] = (gn.t_all >= gn.lo) & (gn.t_all <= gn.hi); gn['width'] = gn.hi - gn.lo
ga = pd.read_csv(f'{W}/results/gss_merged_rep1.csv')
models = pd.read_csv(f'{W}/results/models.csv', parse_dates=['cutoff']); LAB = dict(zip(models.model, models.label))
STRONG = json.load(open(f'{W}/results/results.json'))['gss_strong_models']
ga['fam'] = np.where(ga.model.isin(STRONG), 'claude_strong', 'claude_other')
def fam(m):
    return 'gemini' if m.startswith('gemini') else 'gpt' if m.startswith('gpt') else 'claude_cli'
gn['fam'] = [fam(m) for m in gn.model]
gall = pd.concat([ga[['model', 'var', 'year', 'all', 'lo', 'hi', 't_all', 'e_all', 'inside', 'width', 'fam']], gn[['model', 'var', 'year', 'all', 'lo', 'hi', 't_all', 'e_all', 'inside', 'width', 'fam']]], ignore_index=True)
gall['ae'] = gall.e_all.abs(); gall['e2'] = gall.e_all ** 2
gall = gall[np.isfinite(gall.e_all)]
def mstats(d):
    m = d[d.year <= 2016]; r = d[d.year >= 2021]
    o = dict(mae_m=m.ae.mean(), mae_r=r.ae.mean(), mse_m=m.e2.mean(), mse_r=r.e2.mean())
    for y in (2021, 2022, 2024): o[f'mae_{y}'] = d[d.year == y].ae.mean()
    o['ratio'] = o['mae_r'] / o['mae_m']; o['dmae'] = o['mae_r'] - o['mae_m']; o['dmse'] = o['mse_r'] - o['mse_m']
    return o
ITEMS = np.array(sorted(gall['var'].unique())); IX = {v: i for i, v in enumerate(ITEMS)}; NI = len(ITEMS)
gall['per'] = np.where(gall.year <= 2016, 'm', np.where(gall.year >= 2021, 'r', 'x'))
AG = {}
for m, d in gall.groupby('model'):
    a = np.zeros((NI, 6))
    for (v, per), x in d.groupby(['var', 'per']):
        if per == 'x': continue
        o = 0 if per == 'm' else 3; a[IX[v], o:o + 3] = [x.ae.sum(), x.e2.sum(), len(x)]
    AG[m] = a
def agg_stats(a, w):
    s = w @ a; return dict(ratio=(s[3] / s[5]) / (s[0] / s[2]), dmae=s[3] / s[5] - s[0] / s[2], dmse=s[4] / s[5] - s[1] / s[2])
WB = rng.multinomial(NI, np.ones(NI) / NI, size=B).astype(float)
rows = []
for m, d in gall.groupby('model'):
    st = mstats(d); rows.append(dict(model=m, label=LAB.get(m, m), fam=d.fam.iloc[0], **{k: float(v) for k, v in st.items()}))
PM = pd.DataFrame(rows)
newm = sorted(gn.model.unique())
for m in newm:
    bb = np.array([[agg_stats(AG[m], w)[k] for k in ('ratio', 'dmae', 'dmse')] for w in WB]); i = PM.model == m
    PM.loc[i, 'ratio_ci'] = str([round(x, 3) for x in ci(bb[:, 0])]); PM.loc[i, 'dmae_ci'] = str([round(x, 3) for x in ci(bb[:, 1])]); PM.loc[i, 'dmse_ci'] = str([round(x, 2) for x in ci(bb[:, 2])])
PM.to_csv(f'{OUT}/xf_gss_per_model.csv', index=False)
R['gss_per_model'] = PM.round(4).to_dict('records')
FAMS = {'claude_strong': STRONG, 'claude_other': [m for m in models.model if m not in STRONG],
        'gemini': [m for m in newm if m.startswith('gemini')], 'gpt': [m for m in newm if m.startswith('gpt')],
        'new6': [m for m in newm if not m.endswith('-agy')]}
fs = {}
for f_, mods in FAMS.items():
    p = PM[PM.model.isin(mods)]
    est = {k: float(p[k].mean()) for k in ['mae_m', 'mae_r', 'mae_2021', 'mae_2022', 'mae_2024', 'mse_m', 'mse_r', 'ratio', 'dmae', 'dmse']}
    bb = np.array([[np.mean([agg_stats(AG[m], w)[k] for m in mods]) for k in ('ratio', 'dmae', 'dmse')] for w in WB])
    est.update(ratio_ci=ci(bb[:, 0]), dmae_ci=ci(bb[:, 1]), dmse_ci=ci(bb[:, 2]))
    fs[f_] = dict(models=[LAB.get(m, m) for m in mods], **est)
# difference in absolute loss: new models minus the seven most accurate Claude models (items resampled)
bd = np.array([np.mean([agg_stats(AG[m], w)['dmse'] for m in FAMS['new6']]) - np.mean([agg_stats(AG[m], w)['dmse'] for m in STRONG]) for w in WB])
R['gss_dmse_new6_minus_claude_strong'] = dict(est=fs['new6']['dmse'] - fs['claude_strong']['dmse'], ci=ci(bd))
R['gss_by_family'] = fs
# accuracy-loss relation across all 20 scored models (14 Claude + 6 new)
P20 = PM[~PM.model.str.endswith('-agy')]
R['gss_loglog_slope_20'] = slope(np.log(P20.mae_m), np.log(P20.mae_r))
from scipy.stats import spearmanr
R['gss_spearman_maturemae_vs_dmse_20'] = float(spearmanr(P20.mae_m, P20.dmse).correlation)
R['gss_spearman_maturemae_vs_dmse_new6'] = float(spearmanr(P20[P20.fam.isin(['gemini', 'gpt'])].mae_m, P20[P20.fam.isin(['gemini', 'gpt'])].dmse).correlation)
R['gss_rank_new6_mature_mae_among_20'] = {r.model: int((P20.mae_m < r.mae_m).sum() + 1) for r in P20[P20.fam.isin(['gemini', 'gpt'])].itertuples()}
# ---------------------------------------------------------------- tracking of 2022-2024 change and decomposition of 2024 error
RG = json.load(open(f'{OUT}/rev_gss.json'))
lam = RG['anchor_slopes_eiv']['2022-2024|all']['reliability']
def track(d):
    a = d[d.year == 2022].set_index(['model', 'var']); b = d[d.year == 2024].set_index(['model', 'var'])
    j = a[['all', 't_all', 'e_all']].join(b[['all', 't_all', 'e_all']], lsuffix='22', rsuffix='24', how='inner').dropna()
    dyh = j.all24 - j.all22; dy = j.t_all24 - j.t_all22
    return j, dyh, dy
tr = {}
def wslope(x, y, w):
    xm = np.average(x, weights=w); ym = np.average(y, weights=w); return float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
for f_, mods in FAMS.items():
    d = gall[gall.model.isin(mods)]; j, dyh, dy = track(d)
    est = slope(dy, dyh); vi = np.array([IX[v] for v in j.index.get_level_values('var')])
    bs = [wslope(dy.values, dyh.values, w[vi]) for w in WB[:1000] if w[vi].sum() > 0]
    e22 = j.e_all22; miss = dyh - dy
    tr[f_] = dict(slope=est, ci=ci(bs), slope_corrected=est / lam, mse2024=float((j.e_all24 ** 2).mean()), start_error=float((e22 ** 2).mean()),
                  missed_change=float((miss ** 2).mean()), cross=float(2 * (e22 * miss).mean()), mean_sq_pred_change=float((dyh ** 2).mean()),
                  mean_sq_true_change=float((dy ** 2).groupby(level='var').first().mean()))
R['gss_tracking_2022_2024'] = tr; R['gss_tracking_reliability'] = lam
# ---------------------------------------------------------------- GSS persistence and intervals
pers = [(T[(v, 2022)] - T[(v, 2024)]) ** 2 for v in ITEMS if (v, 2022) in T.index and (v, 2024) in T.index]
R['gss_persistence_mse2024'] = float(np.mean(pers))
R['gss_mse2024_by_model'] = {r.model: float(gall[(gall.model == r.model) & (gall.year == 2024)].e2.mean()) for r in PM.itertuples()}
R['gss_coverage'] = {m: dict(mature=float(d[d.year <= 2016].inside.mean()), y2024=float(d[d.year == 2024].inside.mean()), width_median=float(d.width.median()))
                     for m, d in gall[gall.model.isin(newm)].groupby('model')}
R['gss_last_known_year_median'] = gn.groupby('model').last_known_year.median().to_dict()
# ---------------------------------------------------------------- monthly arm
mm = pd.read_csv(f'{W}/results/monthly_merged_rep1.csv'); scale = mm.drop_duplicates('series').set_index('series').scale
tm = pd.read_csv(f'{W}/truth_monthly.csv'); TM = tm.set_index(['series', 'month']).truth
def second_monday(y, m):
    d = date(y, m, 1); return d + timedelta(days=(7 - d.weekday()) % 7) + timedelta(days=7)
def release(s, month):
    y, m = map(int, month.split('-'))
    if s.startswith('sce'): return second_monday(y + (m == 12), m % 12 + 1)
    return date(y, m, 26)
mn = mn[mn.month <= '2026-09'].copy()
mn['truth'] = [TM.get((s, mo), np.nan) for s, mo in zip(mn.series, mn.month)]; mn = mn[np.isfinite(mn.truth) & np.isfinite(mn.pred)]
mn['scale'] = mn.series.map(scale); mn['rel'] = [release(s, mo) for s, mo in zip(mn.series, mn.month)]
CUTN = {m: date.fromisoformat(v['cutoff']) for m, v in NEW.items()}
mn['k'] = [(r - CUTN[m]).days / 30.44 for r, m in zip(mn.rel, mn.model)]
mn['z'] = (mn.pred - mn.truth) / mn.scale; mn['az'] = mn.z.abs(); mn['z2'] = mn.z ** 2
mn['inside'] = (mn.truth >= mn.lo) & (mn.truth <= mn.hi); mn['wz'] = (mn.hi - mn.lo) / mn.scale
def iscore(lo, hi, y, a=0.2): return (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
mn['IS'] = iscore(mn.lo / mn.scale, mn.hi / mn.scale, mn.truth / mn.scale)
qk = {}
for s, h in tm.groupby('series'):
    y = h[(h.month >= '2013-06') & (h.month <= '2022-12')].sort_values('month').truth.values / scale[s]
    for k in range(1, 25): ch = y[k:] - y[:-k]; qk[(s, k)] = (np.percentile(ch, 10), np.percentile(ch, 90))
tmr = tm[tm.month <= '2026-09'].copy(); tmr['rel'] = [release(s, x) for s, x in zip(tmr.series, tmr.month)]
mrows, prow = [], []
for m, d in mn.groupby('model'):
    mature = d[d.k < -18]; pre = d[(d.k > -12) & (d.k <= 0)]; post = d[d.k > 0]
    # within model and series: 0-3 months after minus 6-0 months before
    a = d[(d.k > 0) & (d.k <= 3)].groupby('series').az.mean(); b = d[(d.k > -6) & (d.k <= 0)].groupby('series').az.mean()
    step = (a - b).dropna()
    step_ci = ci([step.loc[rng.choice(step.index.values, len(step))].mean() for _ in range(2000)]) if len(step) > 1 else [None, None]
    PR = []
    for s, ds in post.groupby('series'):
        known = tmr[(tmr.series == s) & (tmr.rel <= CUTN[m])].sort_values('month')
        if known.empty: continue
        last = known.iloc[-1].truth
        for r in ds.itertuples():
            kk = min(24, max(1, int(round(r.k))))
            PR.append(dict(series=s, month=r.month, e_model=r.z, e_persist=(last - r.truth) / r.scale, IS=r.IS,
                           IS_persist=float(iscore(last / r.scale + qk[(s, kk)][0], last / r.scale + qk[(s, kk)][1], r.truth / r.scale))))
    PR = pd.DataFrame(PR); PR['dl'] = PR.e_model ** 2 - PR.e_persist ** 2
    S = PR.series.unique(); grp = {s: x.dl.values for s, x in PR.groupby('series')}
    bs = [np.mean(np.concatenate([grp[s] for s in rng.choice(S, len(S))])) for _ in range(1000)]
    mrows.append(dict(model=m, cutoff=str(CUTN[m]), mse_mature=float(mature.z2.mean()), mse_pre12=float(pre.z2.mean()), mse_post=float(post.z2.mean()),
                      post_months=int(post.month.nunique()), step_0_3=float(step.mean()) if len(step) else None, step_ci=step_ci,
                      mse_persist_post=float((PR.e_persist ** 2).mean()), diff_vs_persist=float(PR.dl.mean()), diff_ci=ci(bs),
                      IS_post=float(PR.IS.mean()), IS_persist_post=float(PR.IS_persist.mean()), coverage_post=float(post.inside.mean()), coverage_mature=float(mature.inside.mean()),
                      last_known_month_median=str(pd.Series(d.last_known_month.dropna().astype(str)).mode().iloc[0]) if d.last_known_month.notna().any() else None))
MM = pd.DataFrame(mrows); MM.to_csv(f'{OUT}/xf_monthly_per_model.csv', index=False)
# error profile by months from documented cutoff to release (absolute error, SD), per new model
PB = [-1e9, -18, -12, -6, 0, 3, 6, 9]; PL = ['<-18', '-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9']
mn['kb'] = pd.cut(mn.k, PB, labels=PL)
prof = mn.groupby(['model', 'kb'], observed=True).agg(mae=('az', 'mean'), mse=('z2', 'mean'), n=('az', 'size')).reset_index()
prof.to_csv(f'{OUT}/xf_monthly_profile.csv', index=False); R['monthly_profile'] = prof.round(4).to_dict('records')
# calendar-matched step: change in absolute error from the 6 months before to the 3 months after each new model's cutoff (by release
# date), minus the same change, over the same calendar months, among reference models whose cutoff falls after the whole window
mm['relx'] = pd.to_datetime(mm.rel).dt.date
CUTA = dict(zip(models.model, models.cutoff.dt.date))
def cal_step(m, bseries=None):
    c = CUTN[m]; lo = c - timedelta(days=round(6 * 30.44)); hi = c + timedelta(days=round(3 * 30.44))
    ref = [a for a, ca in CUTA.items() if ca >= hi]   # reference models have not reached their cutoff by the end of the window
    if not ref: return None, []
    d = mn[mn.model == m]; r = mm[mm.model.isin(ref)]
    def win(x, col):
        pre = x[(x[col] > lo) & (x[col] <= c)]; post = x[(x[col] > c) & (x[col] <= hi)]
        return pre.groupby('series').az.mean(), post.groupby('series').az.mean()
    a0, a1 = win(d, 'rel'); b0, b1 = win(r, 'relx')
    dd = ((a1 - a0) - (b1 - b0)).dropna()
    return dd, [LAB[a] for a in ref]
CS = {}
for m in sorted(mn.model.unique()):
    dd, ref = cal_step(m)
    if dd is None: CS[m] = dict(est=None, reference=[], note='no model with a later cutoff covers the window'); continue
    S = dd.index.values; bs = [dd.loc[rng.choice(S, len(S))].mean() for _ in range(2000)]
    own = mn[(mn.model == m)]; c = CUTN[m]
    CS[m] = dict(est=float(dd.mean()), ci=ci(bs), n_series=int(len(dd)), reference=ref)
R['monthly_calendar_matched_step'] = CS
R['monthly_per_model'] = MM.round(4).to_dict('records')
# Claude API reference values for the same quantities (from rev_monthly.json)
RM = json.load(open(f'{OUT}/rev_monthly.json'))
R['monthly_claude_reference'] = dict(persistence_pooled=RM['persistence_pooled'], interval_score_overall=RM['interval_score_overall'])
# ---------------------------------------------------------------- harness check: the same Claude models through the agent CLI vs the API
pg = pd.read_csv(f'{W}/pred_gss.csv'); pmo = pd.read_csv(f'{W}/pred_monthly.csv')
H = {}
for api, cli in [('claude-opus-5-5', 'claude-opus-5-5-agy'), ('claude-sonnet-5-5', 'claude-sonnet-5-5-agy')]:
    if cli not in set(gn.model) or cli not in set(mn.model): continue
    a = pg[(pg.model == api) & (pg.rep == 1)].set_index(['var', 'year'])['all']; c = gn[gn.model == cli].set_index(['var', 'year'])['all']
    j = pd.concat([a.rename('api'), c.rename('cli')], axis=1).dropna()
    a2 = pg[(pg.model == api) & (pg.rep == 2)].set_index(['var', 'year'])['all']; jr = pd.concat([a.rename('r1'), a2.rename('r2')], axis=1).dropna()
    ja = j.join(jr, how='inner')
    sa = mstats(gall[gall.model == api]); sc = mstats(gall[gall.model == cli])
    ma = pmo[(pmo.model == api) & (pmo.rep == 1)].set_index(['series', 'month']).pred; mc = mn[mn.model == cli].set_index(['series', 'month']).pred
    jm = pd.concat([ma.rename('api'), mc.rename('cli')], axis=1).dropna(); jm['scale'] = [scale[s] for s in jm.index.get_level_values(0)]
    ma2 = pmo[(pmo.model == api) & (pmo.rep == 2)].set_index(['series', 'month']).pred; jmr = pd.concat([ma.rename('r1'), ma2.rename('r2')], axis=1).dropna(); jmr['scale'] = [scale[s] for s in jmr.index.get_level_values(0)]
    am = mm[mm.model == api]; cm = mn[mn.model == cli]
    H[LAB[api]] = dict(gss_corr=float(j.api.corr(j.cli)), gss_mad_cli_vs_api=float((j.api - j.cli).abs().mean()),
                       gss_mad_api_rep1_vs_rep2=float((jr.r1 - jr.r2).abs().mean()), gss_n_replicated=int(len(jr)),
                       gss_mad_cli_vs_api_on_replicated=float((ja.api - ja.cli).abs().mean()) if len(ja) else None,
                       api=dict(mae_m=sa['mae_m'], mae_r=sa['mae_r'], ratio=sa['ratio'], dmse=sa['dmse'], mae_2024=sa['mae_2024']),
                       cli=dict(mae_m=sc['mae_m'], mae_r=sc['mae_r'], ratio=sc['ratio'], dmse=sc['dmse'], mae_2024=sc['mae_2024']),
                       mon_corr_z=float((jm.api / jm.scale).corr(jm.cli / jm.scale)), mon_mad_cli_vs_api_sd=float(((jm.api - jm.cli).abs() / jm.scale).mean()),
                       mon_mad_api_rep1_vs_rep2_sd=float(((jmr.r1 - jmr.r2).abs() / jmr.scale).mean()),
                       mon_mse_post_api=float(am[am.k > 0].z2.mean()), mon_mse_post_cli=float(cm[cm.k > 0].z2.mean()),
                       mon_mse_mature_api=float(am[am.k < -18].z2.mean()), mon_mse_mature_cli=float(cm[cm.k < -18].z2.mean()))
R['harness_check'] = H
R['models_new'] = NEW
json.dump(R, open(f'{OUT}/rev_crossfamily.json', 'w'), indent=1, default=lambda o: o if not isinstance(o, (np.integer, np.floating)) else o.item())
print(json.dumps({k: R[k] for k in ['completeness', 'gss_by_family', 'gss_loglog_slope_20', 'gss_spearman_maturemae_vs_dmse_20']}, indent=1, default=str)[:3000])
