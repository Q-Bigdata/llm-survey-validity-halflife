"""Supplementary tables S1-S10 as LaTeX fragments.
Usage: python3 a5_tables.py <WORK_DIR> <OUT_DIR>"""
import json, sys, os, numpy as np, pandas as pd
W, OUTD = sys.argv[1], sys.argv[2]; os.makedirs(OUTD, exist_ok=True)
R = json.load(open(f'{W}/results/results.json')); RG = json.load(open(f'{W}/results_rev/rev_gss.json')); RM = json.load(open(f'{W}/results_rev/rev_monthly.json'))
meta = json.load(open(f'{W}/design_meta.json'))
models = pd.read_csv(f'{W}/results/models.csv', parse_dates=['cutoff', 'train_cutoff']); LAB = dict(zip(models.model, models.label))
STRONG = R['gss_strong_models']
def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return '--'
    return (f'{x:+.{d}f}' if sign else f'{x:.{d}f}').replace('-', '$-$')
def ci(c, d=2, sign=False): return f'[{f(c[0], d, sign)}, {f(c[1], d, sign)}]'
def tex(s): return str(s).replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')
def W_(name, s): open(f'{OUTD}/{name}.tex', 'w').write(s)
# ---------------------------------------------------------------- S1 models
bl = pd.read_csv(f'{W}/results_rev/gss_model_absolute_relative.csv').set_index('model')
pmm = pd.read_csv(f'{W}/results/monthly_per_model.csv').set_index('model')
gp = pd.read_csv(f'{W}/results_rev/gss_persistence_per_model.csv').set_index('model')
mp = pd.DataFrame(RM['persistence_per_model']).set_index('model')
mr = pd.read_csv(f'{W}/results/gss_mature_vs_recent.csv').set_index('model')
rows = []
for _, m in models.sort_values(['cutoff', 'label']).iterrows():
    k = m.model; b = bl.loc[k]
    rows.append(' & '.join([m.label, tex(k), m.cutoff.strftime('%b %Y'), m.train_cutoff.strftime('%b %Y'), m.thinking, f(b.mae_m), f(b.mae_r), f(b.d_mae, 2, True), f(b.mse_m, 1), f(b.mse_r, 1),
                            f'{mr.loc[k].neff_m:.0f}', f'{mr.loc[k].neff_r:.0f}', f(gp.loc[k].mse_model, 1), f(pmm.loc[k].z2_mature), f(mp.loc[k].mse_model), f(mp.loc[k].mse_persist), f(mp.loc[k]['diff'], 2, True)]) + r' \\')
W_('tableS1', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Models, documented dates and accuracy.} Dates as documented by the developer (accessed 18 October 2026); model identifier as sent to and returned by the interface. Thinking: reasoning disabled where the model allows it, otherwise adaptive. GSS: MAE and MSE over 102 items on the 2010--2016 (m) and 2021--2024 (r) waves (pp, pp$^2$); $\Delta$: recent minus mature MAE; $n_m$, $n_r$: simple-random-sampling MSE equivalents $\overline{p(1-p)}/\overline{e^2}$ (descriptive; see text S1); MSE$_{24}$: 2024 GSS MSE (persistence: 12.6 pp$^2$). Monthly (squared series SD): MSE$_m$ on months released more than 18 months before the cutoff; MSE$_{post}$ after the cutoff; Pers.: MSE of carrying forward the last value released before the model's cutoff on the same series and months; Diff.: MSE$_{post}$ minus Pers. (intervals in table S8).}
\resizebox{\textwidth}{!}{\begin{tabular}{llllllrrrrrrrrrrr}\toprule
&&\multicolumn{3}{c}{Documentation} & \multicolumn{8}{c}{GSS} & \multicolumn{4}{c}{Monthly}\\\cmidrule(lr){3-5}\cmidrule(lr){6-13}\cmidrule(lr){14-17}
Model & Identifier & Reliable & Training & Thinking & MAE$_m$ & MAE$_r$ & $\Delta$ & MSE$_m$ & MSE$_r$ & $n_m$ & $n_r$ & MSE$_{24}$ & MSE$_m$ & MSE$_{post}$ & Pers. & Diff.\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}}\end{table}''')
# ---------------------------------------------------------------- S2 GSS items
items = {it['var']: it for it in meta['items']}
hl = pd.read_csv(f'{W}/results_rev/gss_halflife_by_tier.csv').set_index('var'); ms = pd.read_csv(f'{W}/results_rev/gss_item_mode_sensitivity.csv').set_index('var')
old = pd.read_csv(f'{W}/results/gss_halflife_items2.csv').set_index('var')
defect = RG['prompt_defect_items']
rows = []
for v in sorted(items):
    it = items[v]; key = it['keylabel']
    rows.append(' & '.join([v.upper() + ('$^\\dagger$' if v in defect else ''), tex(it['label']), tex(key), f(old.loc[v].v2, 2), f(hl.loc[v].v2, 2), f(np.sqrt(hl.loc[v].s0_strong_mature), 1), f(hl.loc[v].inc_strong, 1), f(ms.loc[v].arm_gap_mean, 1, True),
                            ('$\\geq$999' if hl.loc[v].h_strong >= 999 else f(hl.loc[v].h_strong, 1))]) + r' \\')
W_('tableS2', r'''{\scriptsize\begin{longtable}{l>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{3.3cm}rrrrrr}
\caption{\textbf{GSS items.} Key response: the response whose weighted share among substantive answers was elicited and scored (for the HELP and EQWLTH scales, numbered points are unlabeled points of the GSS scale). $v^2_{22}$: drift volatility over 1990--2022 with an assumed design effect of 1.5 (overlapping window); $v^2_{16}$: over 1990--2016 with design-based sampling variances (primary pre-outcome window); both in pp$^2$ per year, floored at 0.05. $\sigma_0$: root MSE of the seven most accurate models on 2010--2016 (pp). $\Delta e^2$: their change in squared error from 2010--2016 to 2021--2024 (pp$^2$). Mode: in-person-first minus web-first share, mean of 2022 and 2024 (pp). $h$: projected half-life $\sigma_0^2/v^2_{16}$ in years (a conditional projection; text S1). $^\dagger$Prompt wording flag (text S4).}\\\toprule
Item & Label & Key response & $v^2_{22}$ & $v^2_{16}$ & $\sigma_0$ & $\Delta e^2$ & Mode & $h$\\\midrule\endfirsthead
\toprule Item & Label & Key response & $v^2_{22}$ & $v^2_{16}$ & $\sigma_0$ & $\Delta e^2$ & Mode & $h$\\\midrule\endhead
''' + '\n'.join(rows) + r'''
\bottomrule\end{longtable}}''')
# ---------------------------------------------------------------- S3 monthly series
hm = pd.read_csv(f'{W}/results_rev/mon_halflife_reconciled.csv').set_index('series'); sd = pd.read_csv(f'{W}/results_rev/mon_structure_diagnostics.csv').set_index('series')
desc = {s[0]: s[1] for s in meta['series']}
rows = []
for s in hm.index:
    r = hm.loc[s]; d = sd.loc[s]
    def hh(x): return '$\\infty$' if not np.isfinite(x) else ('--' if x != x else f(x, 1))
    rows.append(' & '.join([tex(s), tex(desc[s]), f(r.sigma0_sq), f(r.v2_per_month, 3), f(d.v2_D12_precovid, 3), f(d.scaling_exponent), f(d.D12_post2023 / d.D12_full), hh(r.h_pred_rw), hh(r.h_rw_pre), hh(r.h_pred_struct) if np.isfinite(r.h_pred_struct) else '--', hh(r.h_obs), tex(r.crossing_bin)]) + r' \\')
hmed = RM['halflife_medians']
W_('tableS3', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Monthly series, structure functions and half-lives.} $\sigma_0^2$: MSE of all models for months released 0 to 12 months before each model's cutoff (squared SD of the series over June 2013 to December 2022). $v^2$: $D(12)/12$ from 2013--2022; $v^2_{pre}$: from 2013--2019. $\alpha$: exponent of $D(k)\propto k^{\alpha}$ fitted over $k=1,\dots,12$ (1 for a random walk). Post/hist: $D(12)$ over 2023--2026 relative to 2013--2022. Half-lives in months: $h_{rw}=\sigma_0^2/v^2$; $h_{rw,pre}$ with $v^2_{pre}$; $h_D$: lag at which the structure function first reaches $\sigma_0^2$, linearly interpolated between integer lags with $D(0)=0$ (-- if not within 24 months); $h_{obs}$: least-squares fit of $\mathrm{MSE}(k)=\sigma_0^2(1+k/h)$ through the post-cutoff squared errors ($\infty$ if the fitted slope is not positive). Crossing: first post-cutoff horizon bin in which model-matched MSE reached twice the model-matched pre-cutoff MSE. Medians over all 16 series (infinite values ordered last): $h_{rw}$ ''' + f(hmed['h_rw_all16'], 2) + r''', $h_{rw,pre}$ ''' + f(hmed['h_rw_precovid_all16'], 1) + r''', $h_D$ ''' + f(hmed['h_D_all16_with_inf'], 2) + r''', $h_{obs}$ ''' + f(hmed['h_obs_all16_with_inf'], 2) + r''' months; over the 13 series with finite $h_{obs}$: $h_{rw}$ ''' + f(hmed['h_rw_finite13'], 2) + r''', $h_{obs}$ ''' + f(hmed['h_obs_finite13'], 2) + r''' months.}
\resizebox{\textwidth}{!}{\begin{tabular}{lp{5.2cm}rrrrrrrrrl}\toprule
Series & Statistic & $\sigma_0^2$ & $v^2$ & $v^2_{pre}$ & $\alpha$ & Post/hist & $h_{rw}$ & $h_{rw,pre}$ & $h_D$ & $h_{obs}$ & Crossing\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}}\end{table}''')
# ---------------------------------------------------------------- S4 GSS cutoff comparisons
g = RG
lines = [('Main: change in MAE, 2022 to 2024 (items and models resampled)', g['did_main']['est'], g['did_main']['ci']),
         ('\\quad items resampled, models fixed', g['did_main']['est'], g['did_main_item_only_ci']),
         ('\\quad items resampled in 43 batteries', g['did_main']['est'], g['did_main_battery_cluster_ci']),
         ('\\quad items resampled in 21 prompt batches', g['did_main']['est'], g['did_main_batch_cluster_ci']),
         ('No diffusion margin (2 vs 12 models)', g['did_nomargin']['est'], g['did_nomargin']['ci']),
         ('Reasoning-disabled models only (4 vs 6)', g['did_no_adaptive']['est'], g['did_no_adaptive']['ci']),
         ('Replicate-mean estimates', g['did_repmean']['est'], g['did_repmean']['ci']),
         ('Squared error (pp$^2$)', g['did_sq']['est'], g['did_sq']['ci']),
         ('Democrats', g['did_party_dem']['est'], g['did_party_dem']['ci']), ('Independents', g['did_party_ind']['est'], g['did_party_ind']['ci']), ('Republicans', g['did_party_rep']['est'], g['did_party_rep']['ci'])]
for k in ['opus', 'sonnet', 'haiku']:
    v = g[f'did_within_{k}']; lines.append((f"Within {k} line: {', '.join(v['unexposed'])} vs {', '.join(v['exposed'])}", v['est'], v['ci']))
for k, v in g['did_placebo_pairs'].items():
    if 'main' in k: continue
    lines.append((f'Placebo: same groups, {k}', v['est'], v['ci']))
rows = [f'{a} & {f(e, 2, True)} & {ci(c, 2, True)}' + r' \\' for a, e, c in lines]
extra = [f"Reference weight WTSSNRPS & {f(g['did_weight_wtssnrps'], 2, True)} & \\\\",
         f"Excluding 8 items with prompt wording flags & {f(g['sens_exclude_defect_items']['did'], 2, True)} & \\\\",
         f"Exact permutation over 1,001 labelings: two-sided $P$ & {g['did_main_permutation']['p_two_sided']:.2f} & \\\\",
         f"Full-retrieval benchmark for the later group (pp) & {f(g['full_retrieval_benchmark_pp'], 2)} & \\\\",
         f"Leave one model out: range & {f(min(g['did_leave_one_model_out'].values()), 2, True)} to {f(max(g['did_leave_one_model_out'].values()), 2, True)} & \\\\",
         f"Coverage of 80\\% intervals, early group: 2016--2022 / 2024 & {g['coverage_by_group']['unexposed']['pre_2016_2022']:.2f} / {g['coverage_by_group']['unexposed']['y2024']:.2f} & \\\\",
         f"Coverage of 80\\% intervals, later group: 2016--2022 / 2024 & {g['coverage_by_group']['exposed']['pre_2016_2022']:.2f} / {g['coverage_by_group']['exposed']['y2024']:.2f} & \\\\"]
W_('tableS4', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{GSS comparison of models with early and later documented reliable-knowledge cutoffs.} Early group: the four models with cutoffs before 22 May 2025 plus 30 days (two before the release, two nine days after). No model's training-data cutoff precedes the release. Estimates: mean over models of the mean over items of the change in absolute error, early minus later group (pp). Brackets, 95\% bootstrap intervals (2,000 replicates) resampling items (or clusters of items) and, independently, models within each group, unless stated.}
\begin{tabular}{p{10.5cm}rl}\toprule Comparison & Estimate & 95\% interval\\\midrule
''' + '\n'.join(rows + extra) + r'''
\bottomrule\end{tabular}\end{table}''')
# ---------------------------------------------------------------- S5 monthly event time
sk = RM['twfe_step_kink']; st = RM['staggered_not_yet_treated_reliable']; stt = RM['staggered_not_yet_treated_training']
lines = [('Within model and series: 0--3 months after vs 6--0 months before (unadjusted)', R['mon_step_at_cutoff']['est'], R['mon_step_at_cutoff']['ci']),
         ('Within model and series: 6--0 months before vs more than 18 months before', R['mon_profile_msfe_az']['-6..0']['est'], R['mon_profile_msfe_az']['-6..0']['ci'])]
for kc, lab in [('k', 'reliable-knowledge cutoff'), ('k_train', 'training-data cutoff'), ('k_self', 'self-reported horizon')]:
    for yv, yl in [('az', 'absolute error'), ('z2', 'squared error')]:
        v = sk[f'{kc}|{yv}']
        lines.append((f'Two-way FE, {lab}, {yl}: step', v['step'], v['step_ci'])); lines.append((f'\\quad slope change per month', v['kink_per_month'], v['kink_ci']))
lines.append(('Two-way FE, reliable cutoff, step only', sk['k|az|step only']['step'], sk['k|az|step only']['step_ci']))
lines.append(('Two-way FE, reliable cutoff, slope change only', sk['k|az|kink only']['kink_per_month'], sk['k|az|kink only']['kink_ci']))
for tag, dd in [('reliable', st), ('training', stt)]:
    for k, v in dd.items():
        if v['est'] is None: continue
        lines.append((f'Not-yet-treated comparison ({tag} cutoff), {k}', v['est'], v['ci']))
for name, v in RM['balanced_cohorts'].items():
    for k in ['0..3', '3..6', '6..9', '9..12']:
        if k in v['profile']: lines.append((f'Fixed cohort {name}, {k} vs $-6$..0', v['profile'][k]['est'], v['profile'][k]['ci']))
rows = [f'{a} & {f(e, 3, True)} & {ci(c, 2, True)}' + r' \\' for a, e, c in lines]
comp = pd.DataFrame(RM['bin_composition'])
crow = ' ; '.join(f"{r.hb}: {r.n_models} models, {r.n_rows} rows" for r in comp.itertuples())
hz = RM['horizon_hinge_z2cal']; ho = RM['horizon_heldout']; sens = RM['sensitivity']
extra = [f"Composition of post-cutoff bins (months): {crow} & & \\\\",
         f"Hinge on calendar-adjusted squared error: at lower search bound & {hz['n_boundary_low']} of 14 & \\\\",
         f"\\quad median break minus cutoff, {hz['n_interior']} interior fits (months) & {f(hz['median_lag_interior'], 1, True)} & \\\\",
         f"Self-reported latest month minus cutoff, median (months) & {f(hz['median_self_lag'], 1, True)} & \\\\",
         f"Held-out clock comparison (1,400): best fit by estimated break / self-report / cutoff & {ho['wins']['estimated']} / {ho['wins']['self']} / {ho['wins']['cutoff']} & \\\\",
         f"\\quad mean held-out squared error relative to cutoff: estimated break / self-report & {ho['mean_sse_ratio_estimated_vs_cutoff']:.3f} / {ho['mean_sse_ratio_self_vs_cutoff']:.3f} & \\\\"]
for k, v in sens.items():
    extra.append(f"Sensitivity, {tex(k)}: within-model step / two-way FE step / post MSE / persistence MSE & {f(v['step'], 2, True)} / {f(v['step_twfe'], 2, True)} / {f(v['mse_post'], 2)} / {f(v['persist_post'], 2)} & \\\\")
W_('tableS5', r'''{\scriptsize\begin{longtable}{p{10.3cm}rl}
\caption{\textbf{Monthly series: error around the documented cutoff.} Outcome: absolute error in SD of the series over June 2013 to December 2022, unless stated. Two-way FE: model-by-series and series-by-month fixed effects with a step $\mathbf{1}(k>0)$ and a slope change $\max(0,k)$ in event time $k$, both identified with staggered cutoffs (text S2). Not-yet-treated: change in error from the three months before a cohort's first post-cutoff target, relative to the same change among models whose cutoff had not yet been reached in that month, averaged over cohorts (text S2). Brackets, 95\% bootstrap intervals resampling series and models (300 replicates for two-way FE, 200 for not-yet-treated, 1,000 otherwise; series only for fixed cohorts).}\\\toprule Quantity & Estimate & 95\% interval\\\midrule\endfirsthead
\toprule Quantity & Estimate & 95\% interval\\\midrule\endhead
''' + '\n'.join(rows + extra) + r'''
\bottomrule\end{longtable}}''')
# ---------------------------------------------------------------- S6 forecast comparison
fc = RM['law_forecast_comparison']; rows = []
for k in [k for k in fc['series_bin'] if k.startswith('F')]:
    a = fc['series_bin'][k]; b = fc['model_series_bin'][k]
    def d(x): return f"{f(x['sq_log_loss_minus_F4']['est'], 2, True)} {ci(x['sq_log_loss_minus_F4']['ci'], 2, True)}" if 'sq_log_loss_minus_F4' in x else 'reference'
    disp_k = k.replace(' (published)', '').replace('(1-beta)^2', '(1$-\\beta$)$^2$')
    rows.append(' & '.join([tex(disp_k) if '$\\beta$' not in disp_k else disp_k, f(a['log_corr']), f(a['within_series_log_corr']), f(a['rmse_log']), f(a['mae']), d(a), str(a.get('series_where_better_than_F4', '--')), f(b['rmse_log']), f(b['mae']), d(b)]) + r' \\')
rc = RM['ratio_check']; ex = RM['excess_on_drift_slope']
W_('tableS6', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Forecasts of post-cutoff monthly MSE.} Cells: 96 series-by-horizon bins (bins 0--3, 3--6, 6--9, 9--12, 12--15, 15--24 months), or 672 model-by-series-by-bin cells with at least three observations. Pooled floor: MSE of all models in the 12 months before their cutoffs; own floor: the same model and series. $D$: structure function at the cell's mean lag (2013--2022 unless stated). $\beta$: anchoring slope estimated without the scored series. Common trend: linear growth in excess error estimated on the other series. Log corr.: correlation of log forecast and log observed MSE, pooled and after subtracting series means. RMSE log: root mean squared difference of natural logs. MAE in SD$^2$. $\Delta$ loss: paired difference in squared log loss relative to the own-floor, no-growth forecast, with 95\% intervals from resampling series; Better: series in which the forecast beat that reference. For log-scale metrics, observed and predicted cell MSE values are floored at $10^{-4}$ SD$^2$ (affecting 5 of 96 cells where F6 yields negative forecasts, and 122 of 672 cells where F6 yields negative or sub-floor forecasts---121 negative, 1 below $10^{-4}$---plus 4 observed cells below $10^{-4}$, 3 exact zero, in the 672-cell panel). Slope of observed excess over the own floor on predicted drift: ''' + f"{f(ex['est'], 2, True)} {ci(ex['ci'], 2, True)}" + r'''. Median observed/predicted ratio under complete anchoring ''' + f"{rc['median_obs_over_pred']:.2f}" + r''' (mean ''' + f"{rc['mean_obs_over_pred']:.2f}" + r'''); predicted ratio $[\sigma_0^2+(1-\beta)^2D]/(\sigma_0^2+D)$ at $\beta=''' + f"{rc['beta']:.2f}" + r'''$, median ''' + f"{rc['implied_total_ratio_median']:.2f}" + r'''.}
\resizebox{\textwidth}{!}{\begin{tabular}{p{4.6cm}rrrrlrrrl}\toprule
& \multicolumn{6}{c}{Series $\times$ bin (96 cells)} & \multicolumn{3}{c}{Model $\times$ series $\times$ bin (672 cells)}\\\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Forecast & Log corr. & Within & RMSE log & MAE & $\Delta$ loss & Better & RMSE log & MAE & $\Delta$ loss\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}}\end{table}''')
# ---------------------------------------------------------------- S7 GSS volatility variants and half-lives
lv = RG['gss_law_variants']; rows = []
names = {'v1990_2022_deff1.5 (published)': '1990--2022, design effect 1.5 (overlapping)', 'v1990_2016_design': '1990--2016, design-based (primary)', 'v1990_2018_design': '1990--2018, design-based',
         'v1990_2016_deff1.0': '1990--2016, design effect 1.0', 'v1990_2016_deff2.0': '1990--2016, design effect 2.0', 'v1990_2016_design_floor0.01': '1990--2016, design-based, floor 0.01', 'v1990_2016_design_floor0.2': '1990--2016, design-based, floor 0.2'}
for k, lab in names.items():
    for col, cl in [('inc_all', 'all'), ('inc_strong', '7 most accurate')]:
        v = lv[f'{k}|{col}']
        rows.append(f"{lab} & {cl} & {f(v['ols_slope_years'], 2, True)} {ci(v['ols_ci'], 2, True)} & {f(v['theil_sen'], 2, True)} & {f(v['spearman'], 2, True)} {ci(v['spearman_ci'], 2, True)} & {f(v['loo_range'][0], 2, True)} to {f(v['loo_range'][1], 2, True)} & {v['terciles']['low']['inc']:.1f} / {v['terciles']['mid']['inc']:.1f} / {v['terciles']['high']['inc']:.1f}" + r' \\')
hlr = RG['gss_halflife']; inf = RG['gss_law_influence_strong']; tol = RG['gss_tolerance']
W_('tableS7', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Does item drift volatility predict the increase in GSS error?} Outcome: change in squared error from 2010--2016 to 2021--2024 (pp$^2$), averaged over all models or the seven most accurate. Volatility: mean over consecutive waves in the window of (squared change minus sampling variance of the change)/(years between waves), floored at 0.05 pp$^2$ per year unless stated. OLS slope in years with 95\% item-bootstrap interval; Theil--Sen slope; Spearman correlation with interval; range of OLS slopes leaving one item out; mean outcome by volatility tercile. Empirical-Bayes shrinkage of volatility (primary window, seven most accurate): slope ''' + f"{f(RG['gss_law_eb_strong']['ols_slope_years'], 2, True)}" + r''', Spearman ''' + f"{f(RG['gss_law_eb_strong']['spearman'], 2, True)}" + r'''. Leave-one-battery-out slopes (primary, seven most accurate): ''' + f"{f(RG['gss_law_leave_one_battery_out_strong']['min'], 2, True)} to {f(RG['gss_law_leave_one_battery_out_strong']['max'], 2, True)}" + r'''. Projected half-lives $\sigma_0^2/v^2$ with $\sigma_0^2$ from 2010--2016 and the primary volatility (median years, 95\% interval, interquartile range): seven most accurate ''' + f"{hlr['strong']['median']:.1f} {ci(hlr['strong']['ci'], 1)}, IQR {hlr['strong']['iqr'][0]:.1f}--{hlr['strong']['iqr'][1]:.1f}" + r'''; other seven ''' + f"{hlr['weak']['median']:.1f} {ci(hlr['weak']['ci'], 1)}" + r'''; pooled overlapping-window baseline (all models, 2016--2022 error, 1990--2022 volatility) ''' + f"{hlr['published_definition']['median']:.1f} {ci(hlr['published_definition']['ci'], 1)}" + r'''. Items at the floor: ''' + f"{RG['gss_halflife_strong_at_floor']}" + r''' of 102. Share of items whose mature root MSE for the seven most accurate models already exceeds 3 pp: ''' + f"{tol['3.0pp']['share_items_already_beyond']:.2f}" + r'''; 5 pp: ''' + f"{tol['5.0pp']['share_items_already_beyond']:.2f}" + r'''.}
\resizebox{\textwidth}{!}{\begin{tabular}{llllllr}\toprule
Volatility window & Models & OLS slope (years) & Theil--Sen & Spearman & Leave-one-out & Terciles (low/mid/high)\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}}\end{table}''')
# ---------------------------------------------------------------- S8 anchoring and persistence
e = RG['anchor_slopes_eiv']; rows = []
for p in ['2010-2012', '2012-2014', '2014-2016', '2016-2018', '2018-2021', '2021-2022', '2022-2024']:
    cells = [p.replace('-', '--')]
    for t in ['all', 'strong', 'weak']:
        v = e[f'{p}|{t}']; cells += [f"{f(v['slope'])} {ci(v['slope_ci'])}", f"{f(v['slope_corrected'])}"]
    cells.append(f"{e[f'{p}|all']['reliability']:.2f}")
    rows.append(' & '.join(cells) + r' \\')
dec = {d['group']: d for d in RG['anchor_decomposition_2024']}
drows = [f"{k} & {d['mse2024']:.1f} & {d['start_error']:.1f} & {d['missed_change']:.1f} & {f(d['cross'], 1, True)} & {d['mean_sq_pred_change']:.1f} & {d['mean_sq_true_change']:.1f}" + r' \\' for k, d in dec.items()]
dist = RG['anchor_distance_mse']
dstr = '; '.join(f"{t}: own 2022 estimate {d['own22']:.1f}, published 2022 {d['y22']:.1f}, published 2018 {d['y18']:.1f}, 1990--2018 mean {d['lrmean']:.1f}" for t, d in dist.items())
pm = pd.DataFrame(RM['persistence_per_model']); prow = [f"{r.label} & {r.months} & {r.mse_model:.3f} & {r.mse_persist:.3f} & {f(r['diff'], 3, True)} & {ci(r.ci_series, 2, True)}" + r' \\' for _, r in pm.merge(models[['label', 'cutoff']], on='label').sort_values(['cutoff', 'label']).iterrows()]
md = pd.DataFrame(RM['anchor_decomposition'])
mrows = [f"{r.hb} & {r.mse:.2f} & {r.A2:.2f} & {r.missed:.2f} & {f(r.cross, 2, True)} & {r.own_carry:.2f}" + r' \\' for r in md.itertuples()]
W_('tableS8', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Tracking of change, error decomposition and persistence.} Top: slope of estimated change on published change between consecutive waves (pooled OLS; 95\% item-cluster bootstrap) and the slope divided by the reliability of the published change, $\lambda=[\mathrm{Var}(\Delta y)-\overline{s^2_\Delta}]/\mathrm{Var}(\Delta y)$, with $s^2_\Delta$ the sum of the two waves' design-based sampling variances (correction for tracking population rather than published change; unstable when $\lambda$ is small). Middle: 2024 GSS MSE decomposed as $E[e_{22}^2]+E[(\Delta\hat y-\Delta y)^2]+2E[e_{22}(\Delta\hat y-\Delta y)]$ (pp$^2$), with mean squared estimated and published change. Mean squared distance of the 2024 estimate from candidate anchors (pp$^2$): ''' + dstr + r'''. Bottom left: monthly post-cutoff MSE by horizon, decomposed into error at the last pre-cutoff month ($A^2$), error in estimated change and their cross-term (twice the mean product), with the MSE of carrying that month's own estimate forward. Bottom right: per-model monthly persistence comparison on identical series and months (95\% series bootstrap).}
\resizebox{\textwidth}{!}{\begin{tabular}{lllllllr}\toprule
Waves & All: slope & corrected & 7 most accurate: slope & corrected & Other 7: slope & corrected & $\lambda$\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}}\\[6pt]
\begin{tabular}{lrrrrrr}\toprule Models & MSE 2024 & 2022 error & Missed change & Cross & Est. change$^2$ & Published change$^2$\\\midrule
''' + '\n'.join(drows).replace('strong', '7 most accurate').replace('weak', 'other 7').replace('unexposed', 'early cutoffs').replace('exposed', 'later cutoffs').replace('all &', 'all 14 &') + r'''
\bottomrule\end{tabular}\\[6pt]
\begin{minipage}[t]{0.5\textwidth}\centering\begin{adjustbox}{max width=0.97\linewidth}\begin{tabular}{lrrrrr}\toprule Months & MSE & $A^2$ & Missed & Cross & Own carry\\\midrule
''' + '\n'.join(mrows) + r'''
\bottomrule\end{tabular}\end{adjustbox}\end{minipage}%
\begin{minipage}[t]{0.5\textwidth}\centering\begin{adjustbox}{max width=0.97\linewidth}\begin{tabular}{lrrrrl}\toprule Model & Months & Model & Persist. & Diff. & 95\% interval\\\midrule
''' + '\n'.join(prow) + r'''
\bottomrule\end{tabular}\end{adjustbox}\end{minipage}\end{table}''')
# ---------------------------------------------------------------- S9 completeness and reliability
dc = RG['decoding']; ra = RM['replicate_average']
W_('tableS9', r'''\begin{table}[p]\centering\footnotesize
\caption{\textbf{Elicitation completeness and repeatability.} A request was valid when its response parsed as JSON containing every requested item or series and was not truncated; invalid requests were retried up to three more times (four attempts in all). Three GSS requests to claude-sonnet-5-5 failed all four attempts because of one typographical error (an interval closed with ``\}'' instead of ``]''); their first responses were repaired by a regular expression that altered no number. Two GSS requests remained unusable: claude-sonnet-5 batch b14 (replicate 1; five items lost in all eight waves for that model) and claude-sonnet-5-5 batch b06 (replicate 2 only). The unusable monthly request was a repeated refusal by claude-haiku-5-5 (replicate 3 of group g0; text S5). One accepted batch (claude-opus-4-7, b19) returned 29 point estimates without intervals, which count as point estimates but not in interval coverage.}
\begin{tabular}{lrrrr}\toprule
Task & Requests & Valid & Repaired & Unusable\\\midrule
GSS (14 models, 21 batches, 1--2 replicates) & 448 & 443 & 3 & 2\\
Monthly (14 models, 4 groups, 3 replicates) & 168 & 167 & 0 & 1\\
Total & 616 & 610 & 3 & 3\\\bottomrule
\end{tabular}\\[8pt]
\begin{tabular}{lr}\toprule Repeatability & Value\\\midrule
GSS replicate correlation (5,784 pairs) / mean absolute difference (pp) & ''' + f"{R['gss_rep_corr']:.3f} / {R['gss_rep_mad']:.2f}" + r'''\\
\quad mean absolute difference, 7 most accurate / other 7 (pp) & ''' + f"{dc['mad_strong']:.2f} / {dc['mad_weak']:.2f}" + r'''\\
\quad correlation of the two replicates' 2022--2024 changes & ''' + f"{dc['corr_changes']:.2f}" + r'''\\
GSS MSE, replicate 1 / mean of two replicates, replicated batches (pp$^2$) & ''' + f"{dc['mse_rep1']:.1f} / {dc['mse_avg2']:.1f}" + r'''\\
\quad implied decoding variance (pp$^2$) and share of replicate-1 MSE & ''' + f"{dc['decoding_var_est']:.1f}, {dc['share_of_mse']:.2f}" + r'''\\
Monthly MSE, replicate 1 / mean of three replicates, all months (SD$^2$) & ''' + f"{ra['mse_rep1']:.2f} / {ra['mse_mean3']:.2f}" + r'''\\
\quad post-cutoff months & ''' + f"{ra['mse_rep1_post']:.2f} / {ra['mse_mean3_post']:.2f}" + r'''\\\bottomrule
\end{tabular}\end{table}''')
# ---------------------------------------------------------------- S10 mode, weights, design effects, partisan
me = pd.DataFrame(RG['mode_reference_errors'])
mrow = [f"{int(r.year)} & {'7 most accurate' if r.tier == 'strong' else 'other 7'} & {f(r.mae_all)} & {f(r['mae_in-person'])} & {f(r.mae_web)} & {f(r['mae_arm in-person first'])} & {f(r['mae_arm web first'])}" + r' \\' for _, r in me.iterrows()]
st = RG['mode_strata']; srow = []
for t in ['low', 'mid', 'high']:
    for tier in ['strong', 'weak']:
        v = st[t][tier]
        srow.append(f"{t} ({st[t]['mean_abs_arm_gap']:.1f}) & {'7 most accurate' if tier == 'strong' else 'other 7'} & {v['2021']['est']:.2f} & {v['2022']['est']:.2f} & {v['2024']['est']:.2f} & {f(v['add']['est'], 2, True)} {ci(v['add']['ci'], 2, True)} & {f(v['add_mse']['est'], 1, True)} {ci(v['add_mse']['ci'], 1, True)}" + r' \\')
de = RG['design_effects']; sf = RG['sampling_floor_design_pp2']; ws = RG['weight_sensitivity']
W_('tableS10', r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Interview mode, weights and sampling error in the GSS references.} Top: MAE (pp) of each group's estimates against reference values computed from all respondents, from respondents interviewed in person or by web (self-selected modes), and from the randomized in-person-first and web-first sequence arms (2022 and 2024; the 2021 wave had no in-person interviews and no sequence arms). Middle: by tercile of item sensitivity to the sequence arm (mean absolute arm difference, pp), ratio of each group's MAE on 2021, 2022 and 2024 to its MAE on 2010--2016, and the change in MAE (pp) and MSE (pp$^2$) from 2010--2016 to 2021--2024 (95\% item bootstrap). Bottom: median design effect of the 102 reference shares by wave (Taylor linearization with the GSS variance strata and primary sampling units) and mean design-based sampling variance (pp$^2$); mean absolute shift of reference values with alternative weights.}
\begin{tabular}{llrrrrr}\toprule Wave & Models & All & In person & Web & In-person-first arm & Web-first arm\\\midrule
''' + '\n'.join(mrow) + r'''
\bottomrule\end{tabular}\\[6pt]
\resizebox{\textwidth}{!}{\begin{tabular}{llrrrll}\toprule Mode sensitivity & Models & 2021 & 2022 & 2024 & Change in MAE & Change in MSE\\\midrule
''' + '\n'.join(srow) + r'''
\bottomrule\end{tabular}}\\[6pt]
\begin{tabular}{l''' + 'r' * len(de) + r'''}\toprule Wave & ''' + ' & '.join(de.keys()) + r'''\\\midrule
Design effect & ''' + ' & '.join(f'{v:.2f}' for v in de.values()) + r'''\\
Sampling variance (pp$^2$) & ''' + ' & '.join(f'{sf[k]:.2f}' for k in de) + r'''\\\bottomrule\end{tabular}\\[4pt]
Reference shift with WTSSNRPS (all waves): ''' + f"{ws[0]['mean_abs_reference_shift']:.2f}" + r''' pp; with WTSSALL (2010--2018): ''' + f"{ws[1]['mean_abs_reference_shift']:.2f}" + r''' pp. Item-level Spearman correlation between the seven most accurate models' error increase and mode sensitivity: ''' + f"{RG['mode_item_spearman_inc_vs_armgap']:.2f}" + r'''.
\end{table}''')
print('tables written')
