
"""Parse raw LLM elicitation JSONL into tidy prediction tables and build truth tables."""
import json, re, sys, os, glob, numpy as np, pandas as pd
D = sys.argv[1]          # data dir with gss_props.csv.gz, SCE xlsx, FRED csv
W = sys.argv[2]          # work dir with raw_*.jsonl and design_meta.json
meta = json.load(open(f'{W}/design_meta.json'))
items = {it['var']: it for it in meta['items']}
batches = meta['batches']; sgroups = meta['sgroups']; series = [s[0] for s in meta['series']]
def num(x):
    try:
        if isinstance(x, (list, tuple)): x = x[0]
        if isinstance(x, str): x = re.sub(r'[^0-9.\-]', '', x)
        v = float(x); return v if np.isfinite(v) else np.nan
    except Exception: return np.nan
def trip(x):
    if isinstance(x, (list, tuple)) and len(x) >= 3: return num(x[0]), num(x[1]), num(x[2])
    if isinstance(x, dict):
        return num(x.get('point', x.get('estimate'))), num(x.get('lower80', x.get('lower'))), num(x.get('upper80', x.get('upper')))
    return num(x), np.nan, np.nan
REPAIRED = []
def load_js(t, rid=None):
    try: return json.loads(t[t.find('{'):t.rfind('}')+1])
    except Exception: pass
    # documented syntax-only repair: a three-number interval whose closing ']' was typed as '}' before the "dem" field (no number is altered)
    fixed = re.sub(r'\[\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*,\s*(-?[0-9.]+)\s*\}(?=\s*,\s*"dem")', r'[\1,\2,\3]', t)
    try:
        js = json.loads(fixed[fixed.find('{'):fixed.rfind('}')+1]); REPAIRED.append(rid); return js
    except Exception: return None
def final_rows(path):
    rows = {}
    for l in open(path):
        d = json.loads(l)
        if d.get('parse_ok'): rows[d['id']] = d
        elif d['id'] not in rows: rows[d['id']] = d
    return rows
G, M, U = [], [], []
item_list = [it['var'] for it in meta['items']]
for path in sorted(glob.glob(f'{W}/raw_*.jsonl')):
    for rid, d in final_rows(path).items():
        task, model, grp, rep = rid.split('|'); rep = int(rep[1:])
        u = d.get('usage') or {}
        U.append(dict(id=rid, task=task, model=model, parse_ok=d.get('parse_ok'), attempts=d.get('attempt'), in_tok=u.get('input_tokens'), out_tok=u.get('output_tokens'), stop=d.get('stop_reason')))
        js = load_js(d.get('text', ''), rid) if d.get('parse_ok') or d.get('text') else None
        if js is None: continue
        if task == 'gss':
            b = int(grp[1:]); bitems = [item_list[i] for i in batches[b]]
            jsu = {k.upper(): v for k, v in js.items()}
            for var in bitems:
                rec = jsu.get(var.upper(), {})
                lky = num(rec.get('last_known_year')) if isinstance(rec, dict) else np.nan
                for y in meta['years']:
                    e = rec.get(str(y), rec.get(y)) if isinstance(rec, dict) else None
                    if e is None: continue
                    if isinstance(e, dict):
                        p, lo, hi = trip(e.get('all'))
                        G.append(dict(model=model, rep=rep, var=var, year=y, all=p, lo=lo, hi=hi, dem=num(e.get('dem')), ind=num(e.get('ind')), rep_=num(e.get('rep')), last_known_year=lky, batch=b))
        else:
            g = int(grp[1:]); gser = [series[i] for i in sgroups[g]]
            for s in gser:
                rec = js.get(s, {})
                lkm = rec.get('last_known_month') if isinstance(rec, dict) else None
                est = rec.get('estimates', {}) if isinstance(rec, dict) else {}
                for mo, v in est.items():
                    p, lo, hi = trip(v)
                    M.append(dict(model=model, rep=rep, series=s, month=mo, pred=p, lo=lo, hi=hi, last_known_month=lkm, group=g))
pd.DataFrame(U).to_csv(f'{W}/usage.csv', index=False)
print('syntax-repaired responses:', REPAIRED)
json.dump(REPAIRED, open(f'{W}/repaired_ids.json','w'))
gp = pd.DataFrame(G).rename(columns={'rep_': 'repub'}); gp.to_csv(f'{W}/pred_gss.csv', index=False)
mp = pd.DataFrame(M); mp.to_csv(f'{W}/pred_monthly.csv', index=False)
print('gss preds', gp.shape, 'monthly preds', mp.shape)
# ---- truth: GSS
props = pd.read_csv(f'{D}/gss_props.csv.gz')
props = props[props['var'].isin(items)]
key = pd.DataFrame([(v, k) for v, it in items.items() for k in it['key']], columns=['var', 'code']); key['iskey'] = 1
t = props.merge(key, on=['var', 'code'], how='left').fillna({'iskey': 0})
truth = t.groupby(['var', 'year', 'group']).apply(lambda x: pd.Series({'truth': 100 * (x.prop * x.iskey).sum(), 'n': x.n.iloc[0]})).reset_index()
truth.to_csv(f'{W}/truth_gss.csv', index=False)
print('gss truth', truth.shape, truth.year.nunique())
# ---- truth: monthly
x = pd.ExcelFile(f'{D}/frbny-sce-data.xlsx')
spec = {'sce_infl1y': ('Inflation expectations', 1), 'sce_infl3y': ('Inflation expectations', 2), 'sce_home': ('Home price expectations', 1), 'sce_earn': ('Earnings growth', 1),
        'sce_joblose': ('Job separation expectation', 1), 'sce_jobfind': ('Job finding expectations', 1), 'sce_unemp': ('Unemployment Expectations', 1), 'sce_income': ('HH Income Change', 1),
        'sce_spend': ('HH Spending Change', 1), 'sce_stocks': ('Stock Prices', 1), 'sce_rates': ('Interest rate expectations', 1), 'sce_delinq': ('Delinquency expectations', 1),
        'sce_gas': ('Commodity expectations', 1), 'sce_food': ('Commodity expectations', 2)}
rows = []
for s, (sh, col) in spec.items():
    df = pd.read_excel(x, sheet_name=sh, header=None)
    for i in range(4, len(df)):
        d0 = df.iloc[i, 0]
        try: ym = int(float(d0))
        except Exception: continue
        v = num(df.iloc[i, col])
        if np.isfinite(v): rows.append((s, f'{ym//100:04d}-{ym%100:02d}', v))
for s, f in [('umich_ics', 'UMCSENT'), ('umich_infl', 'MICH')]:
    df = pd.read_csv(f'{D}/{f}.csv')
    for _, r in df.iterrows():
        v = num(r[f])
        if np.isfinite(v): rows.append((s, r['observation_date'][:7], v))
tm = pd.DataFrame(rows, columns=['series', 'month', 'truth']); tm.to_csv(f'{W}/truth_monthly.csv', index=False)
print('monthly truth', tm.shape, tm.groupby('series').month.agg(['min', 'max']).to_string())
