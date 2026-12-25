"""Extended GSS reference values (design-based variances, weights, and interview-mode splits).
Usage: python3 a5_stage_gss_ext.py <GSS_stata.zip> <design_meta.json> <OUT_CSV>
For the 102 study items, every wave from 1990 and the four groups (all, Democrats, Independents, Republicans), writes:
  truth            weighted share of the key response among substantive answers (WTSSPS; identical to the primary reference)
  var_design       Taylor-linearised design-based sampling variance of that share (strata VSTRAT, PSUs VPSU; pp^2; all adults only)
  var_srs          simple-random-sampling variance p(1-p)/n (pp^2)
  truth_wtssnrps   share with the nonresponse-adjusted post-stratification weight; truth_wtssall: with WTSSALL (waves to 2018)
  truth_inperson / truth_web            share among in-person and web interviews (MODE = 1 or 4), 2021-2024
  truth_arm_ipfirst / truth_arm_webfirst  share in the randomized in-person-first and web-first sequence arms (MODESEQUENCE), 2022 and 2024
GSS_stata.zip is the public Release 3a file (md5 8af30b0e859b9f9cca51400fe5a190c3)."""
import sys, json, zipfile, os, tempfile, numpy as np, pandas as pd
ZIP, META, OUTF = sys.argv[1:4]
meta = json.load(open(META)); items = [it['var'] for it in meta['items']]; keys = {it['var']: set(it['key']) for it in meta['items']}
tmp = tempfile.mkdtemp(); z = zipfile.ZipFile(ZIP); dta = [n for n in z.namelist() if n.lower().endswith('.dta')][0]; z.extract(dta, tmp)
cols = ['year', 'partyid', 'wtssps', 'wtssnrps', 'wtssall', 'vstrat', 'vpsu', 'mode', 'modesequence'] + items
gd = pd.read_stata(os.path.join(tmp, dta), columns=cols, convert_categoricals=False, convert_missing=False)
gd = gd[gd.year >= 1990].copy()
pid = gd.partyid; grp = pd.Series('other', index=gd.index)
grp[pid.isin([0, 1])] = 'dem'; grp[pid.isin([2, 3, 4])] = 'ind'; grp[pid.isin([5, 6])] = 'rep'; gd['grp'] = grp
def design_var(y, w, strat, psu):
    W_ = w.sum(); p = (w * y).sum() / W_; z = w * (y - p) / W_
    t = pd.DataFrame({'z': z, 'h': strat, 'j': psu}).groupby(['h', 'j']).z.sum().reset_index(); v = 0.0
    for h, th in t.groupby('h'):
        nh = len(th)
        if nh >= 2: v += nh / (nh - 1) * ((th.z - th.z.mean()) ** 2).sum()
    return p, v
rows = []
for v in items:
    s = gd[v]; ok = s.notna() & (s >= 0)
    sub = gd.loc[ok, ['year', 'grp', 'wtssps', 'wtssnrps', 'wtssall', 'vstrat', 'vpsu', 'mode', 'modesequence']].copy()
    sub['y'] = s[ok].astype(int).isin(keys[v]).astype(float)
    for yr, sy in sub.groupby('year'):
        for gname, gg in [('all', sy)] + [(x, sy[sy.grp == x]) for x in ['dem', 'ind', 'rep']]:
            if len(gg) < 20: continue
            w = gg.wtssps.fillna(gg.wtssall).fillna(1.0)
            if gname == 'all': p, vd = design_var(gg.y.values, w.values, gg.vstrat.values, gg.vpsu.values)
            else: p, vd = (w * gg.y).sum() / w.sum(), np.nan
            n = len(gg)
            rec = dict(var=v, year=int(yr), group=gname, n=n, truth=100 * p, var_design=1e4 * vd if np.isfinite(vd) else np.nan, var_srs=1e4 * p * (1 - p) / n)
            for wc in ['wtssnrps', 'wtssall']:
                ww = gg[wc]; rec[f'truth_{wc}'] = 100 * (ww * gg.y).sum() / ww.sum() if ww.notna().all() and ww.sum() > 0 else np.nan
            rec['truth_unw'] = 100 * gg.y.mean()
            if gname == 'all' and yr in (2021, 2022, 2024):
                for lab, mask in [('inperson', gg['mode'] == 1), ('web', gg['mode'] == 4), ('arm_ipfirst', gg.modesequence == 1), ('arm_webfirst', gg.modesequence == 2)]:
                    m = gg[mask]
                    if len(m) >= 30:
                        wm = m.wtssps; t_ = 100 * (wm * m.y).sum() / wm.sum()
                        rec[f'truth_{lab}'] = t_; rec[f'n_{lab}'] = len(m); rec[f'vsrs_{lab}'] = t_ * (100 - t_) / len(m)
            rows.append(rec)
pd.DataFrame(rows).to_csv(OUTF, index=False)
print('rows', len(rows))
