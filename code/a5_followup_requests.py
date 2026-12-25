"""Generate request files for two unexecuted follow-up elicitation designs (single-period and last-value-supplied).
  A  single-period: one GSS wave (2016, 2022 or 2024) or one month per request, without asking for the latest known period
  B  last-value-supplied: the published value of the latest period released before the model's documented cutoff is given in the
     prompt (GSS: the 2022 wave, released 17 May 2023, which precedes every cutoff; monthly: per model and series)
Both reuse the system prompt, item and series blocks, models and settings of the original replicate-1 requests verbatim.
Usage: python3 a5_followup_requests.py <ORIG_REQUEST_DIR> <TRUTH_GSS_CSV> <TRUTH_MONTHLY_CSV> <MODELS_CSV> <OUT_DIR>"""
import json, sys, os, re, datetime as dt
import pandas as pd
RQ, TG, TM, MC, OUT = sys.argv[1:6]; os.makedirs(OUT, exist_ok=True)
reqs = [json.loads(l) for f in ['req_gss_early.jsonl', 'req_gss_late.jsonl', 'req_monthly.jsonl'] for l in open(f'{RQ}/{f}')]
reqs = [r for r in reqs if r['rep'] == 1]
tg = pd.read_csv(TG); tg = tg[tg.group == 'all'].set_index(['var', 'year']).truth
tm = pd.read_csv(TM).set_index(['series', 'month']).truth
models = pd.read_csv(MC, parse_dates=['cutoff']).set_index('model')
LASTK_G = re.compile(r'\n\nFor each item, also report the latest GSS survey year for which you believe you\s+know the actual published result for that item\.', re.S)
LASTK_M = re.compile(r'\n\nFor each statistic, also report the latest month for which you believe you know\s+the actual published value \(YYYY-MM\)\.', re.S)
def gss_single(r, year):
    p = r['prompt'].replace('Survey years: 2010, 2012, 2014, 2016, 2018, 2021, 2022, 2024', f'Survey year: {year}')
    p = p.replace('in each GSS survey year\nlisted', 'in the GSS survey year\nlisted').replace('in each GSS survey year listed', 'in the GSS survey year listed')
    p, n = LASTK_G.subn('', p); assert n == 1, r['id']
    p = re.sub(r'\{"ITEM_CODE": \{"YEAR": \{"all": \[point, lower80, upper80\], "dem": point, "ind": point, "rep": point\}, \.\.\., "last_known_year": YYYY\}, \.\.\.\}',
               '{"ITEM_CODE": {"YEAR": {"all": [point, lower80, upper80], "dem": point, "ind": point, "rep": point}}, ...}', p)
    p = p.replace('and YEAR is each survey year listed.', f'and YEAR is {year}.')
    return p
def gss_lastvalue(r):
    p = gss_single(r, 2024)
    for v in r['items']:
        val = tg[(v, 2022)]
        blk = re.search(r'(\[\d+\] GSS variable ' + v.upper() + r' .*?Response of interest: "[^"]*")', p, re.S).group(1)
        p = p.replace(blk, blk + f'\nPublished 2022 GSS value (all adults, weighted): {val:.1f}%')
    p = p.replace('Survey year: 2024', 'Survey year: 2024 (the published 2022 value for all adults is given with each item; it was released in May 2023)')
    return p
MON_ALL = ', '.join(f'{y}-{m:02d}' for y in range(2023, 2027) for m in range(1, 13) if f'{y}-{m:02d}' <= '2026-09')
def mon_months(r, months):
    p = r['prompt'].replace(f'Months: {MON_ALL}', 'Months: ' + ', '.join(months))
    assert 'Months: ' + ', '.join(months) in p, r['id']
    p, n = LASTK_M.subn('', p); assert n == 1, r['id']
    p = p.replace('{"SERIES_CODE": {"estimates": {"YYYY-MM": [point, lower80, upper80], ...}, "last_known_month": "YYYY-MM"}, ...}', '{"SERIES_CODE": {"estimates": {"YYYY-MM": [point, lower80, upper80], ...}}, ...}')
    return p
def release(series, month):
    y, m = map(int, month.split('-'))
    if series.startswith('umich'): return dt.date(y, m, 26)
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1); d = dt.date(y2, m2, 1)
    first_mon = d + dt.timedelta(days=(7 - d.weekday()) % 7); return first_mon + dt.timedelta(days=7)
def last_released(series, cutoff):
    ms = [mo for (s, mo) in tm.index if s == series and release(s, mo) <= cutoff]
    return max(ms)
out = {'A_single_period_gss': [], 'A_single_period_monthly': [], 'B_last_value_gss': [], 'B_last_value_monthly': []}
QUARTERLY = [f'{y}-{m:02d}' for y in range(2023, 2027) for m in (3, 6, 9, 12) if f'{y}-{m:02d}' <= '2026-09']
for r in reqs:
    base = {k: v for k, v in r.items() if k not in ('prompt', 'id')}
    if r['task'] == 'gss':
        for y in (2016, 2022, 2024):
            out['A_single_period_gss'].append(dict(base, id=r['id'].replace('|r1', f'|single{y}'), design='A_single_period', target_year=y, prompt=gss_single(r, y)))
        out['B_last_value_gss'].append(dict(base, id=r['id'].replace('|r1', '|lastvalue2022'), design='B_last_value', target_year=2024, prompt=gss_lastvalue(r)))
    else:
        for mo in QUARTERLY:
            out['A_single_period_monthly'].append(dict(base, id=r['id'].replace('|r1', f'|single{mo}'), design='A_single_period', target_month=mo, prompt=mon_months(r, [mo])))
        cut = models.loc[r['model'], 'cutoff'].date()
        lv = {s: last_released(s, cut) for s in r['series']}
        start = min(lv.values())
        months = [mo for mo in MON_ALL.split(', ') if mo > start]
        p = mon_months(r, months)
        note = '\n'.join(f'[{s}] latest value published before {cut.isoformat()}: {lv[s]} = {tm[(s, lv[s])]:.2f}' for s in r['series'])
        p = p.replace('\n\nStatistics:\n', '\n\nFor reference, the latest published values available on ' + cut.isoformat() + ' were:\n' + note + '\n\nStatistics:\n')
        out['B_last_value_monthly'].append(dict(base, id=r['id'].replace('|r1', '|lastvalue'), design='B_last_value', last_values=lv, prompt=p))
for k, v in out.items():
    with open(f'{OUT}/req_followup_{k}.jsonl', 'w') as f:
        for r in v: f.write(json.dumps(r) + '\n')
    print(k, len(v))
