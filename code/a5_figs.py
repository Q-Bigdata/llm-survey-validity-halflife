"""Generate main Figs. 1-4 and supplementary Figs. S1-S10.
Usage: python3 a5_figs.py <WORK_DIR> <OUT_DIR>
WORK_DIR holds results/ (a4_*.py), results_rev/ (a5_*.py), truth_monthly.csv and pred_monthly.csv."""
import json, sys, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
W = sys.argv[1] if len(sys.argv) > 1 else '.'
OUTD = sys.argv[2] if len(sys.argv) > 2 else 'figs'
FW = 7.2  # full page width, inches
def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
                         'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'xtick.direction': 'out', 'ytick.direction': 'out',
                         'axes.linewidth': 0.7, 'lines.linewidth': 1.2})
def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')
STRONG_C, WEAK_C, GREY = '#1F5FA8', '#8C8C8C', '#6B6B6B'
PRE_C, MARG_C, LATE_C = '#B84A00', '#E69F00', '#1F5FA8'
R = json.load(open(f'{W}/results/results.json')); RG = json.load(open(f'{W}/results_rev/rev_gss.json')); RM = json.load(open(f'{W}/results_rev/rev_monthly.json'))
models = pd.read_csv(f'{W}/results/models.csv', parse_dates=['cutoff', 'train_cutoff', ]); LAB = dict(zip(models.model, models.label))
STRONG = R['gss_strong_models']
def ci_err(est, ci): return [[est - ci[0]], [ci[1] - est]]

# ============================================================== Fig 1: clocks and cutoff comparisons
def fig1():
    fig = plt.figure(figsize=(FW, 6.4)); gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.1], hspace=0.75, wspace=0.75)
    # A timeline
    ax = fig.add_subplot(gs[:, 0]); letter(ax, 'A', dx=-0.36, dy=1.0)
    hz = pd.read_csv(f'{W}/results/knowledge_horizon.csv').set_index('model')
    m = models.sort_values(['cutoff', 'label']).reset_index(drop=True)
    def t2d(t): return pd.Timestamp(year=int(t) // 12, month=int(t) % 12 + 1, day=15)
    for i, r in m.iterrows():
        ax.plot([r.cutoff, r.train_cutoff], [i, i], color='#BBBBBB', lw=1, zorder=1)
        ax.scatter(r.cutoff, i, s=22, color='black', zorder=3)
        if r.train_cutoff != r.cutoff: ax.scatter(r.train_cutoff, i, s=22, facecolor='white', edgecolor='black', marker='s', zorder=3)
        st = hz.loc[r.model, 'self_report_t']
        if np.isfinite(st): ax.scatter(t2d(st), i, s=22, marker='v', color=GREY, zorder=2)
    for d, lab in [('2021-11-01', '2021\nGSS'), ('2023-05-17', '2022\nGSS'), ('2025-05-22', '2024\nGSS')]:
        ax.axvline(pd.Timestamp(d), ls='--', lw=0.8, color=PRE_C)
        ax.text(pd.Timestamp(d), -1.0, lab, va='bottom', ha='center', fontsize=7, color=PRE_C,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.8, alpha=0.85))
    ax.axvspan(pd.Timestamp('2023-01-01'), pd.Timestamp('2026-10-01'), color='#EEEEEE', zorder=0)
    ax.text(pd.Timestamp('2023-02-15'), len(m) - 0.35, 'monthly targets', fontsize=7, color=GREY, va='center')
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.label); ax.set_ylim(len(m), -2.6)
    ax.set_xlim(pd.Timestamp('2021-06-01'), pd.Timestamp('2026-11-01'))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator()); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("'%y"))
    ax.set_title('Documented and self-reported dates', pad=4)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='black', ms=4, label='reliable-knowledge cutoff'),
                       Line2D([], [], marker='s', ls='', mfc='white', mec='black', ms=4, label='training-data cutoff'),
                       Line2D([], [], marker='v', ls='', color=GREY, ms=4, label='self-reported latest month (monthly series)')],
              loc='upper left', bbox_to_anchor=(-0.45, -0.05), ncol=1, handletextpad=0.3)
    # B per-model DiD
    ax = fig.add_subplot(gs[0, 1]); letter(ax, 'B', dx=-0.42)
    d = pd.read_csv(f'{W}/results_rev/gss_did_per_model.csv')
    for grp, c, mk in [('before release', PRE_C, 'o'), ('within 30 days after', MARG_C, 'D'), ('later', LATE_C, 's')]:
        x = d[d.group == grp]
        ax.errorbar(x.gap24, x.d, yerr=[x.d - x.lo, x.hi - x.d], fmt=mk, color=c, ms=4, lw=0.8, capsize=0, label=grp)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=PRE_C, lw=0.8, ls='--')
    est = RG['did_main']; ax.set_xlabel('Cutoff minus 2024 GSS release (days)'); ax.set_ylabel('Change in MAE,\n2022 to 2024 (pp)')
    ax.set_title(f"No detectable difference: {est['est']:+.2f} pp [{est['ci'][0]:+.2f}, {est['ci'][1]:+.2f}]")
    ax.set_ylim(-0.3, 2.45); ax.set_xlim(-150, 620); ax.legend(loc='upper right', ncol=1, fontsize=6.8, handletextpad=0.15, borderaxespad=0.2)
    # C placebo pairs
    ax = fig.add_subplot(gs[1, 1]); letter(ax, 'C', dx=-0.42)
    rows = []
    for k in ['2014-2016', '2016-2018', '2018-2021', '2021-2022', '2022-2024 (main)']:
        v = RG['did_placebo_pairs'][k]; rows.append((k.replace(' (main)', ''), v['est'], v['ci'], k.endswith('(main)')))
    for y, (lab, e, c, main) in enumerate(rows):
        ax.errorbar(e, y, xerr=ci_err(e, c), fmt='o', color=STRONG_C if main else GREY, ms=4, lw=0.9)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlabel('Early minus later group, change in MAE (pp)')
    ax.set_title('Same groups, earlier GSS wave pairs')
    # D monthly specifications
    ax = fig.add_subplot(gs[2, 1]); letter(ax, 'D', dx=-0.42)
    sk = RM['twfe_step_kink']; st = RM['staggered_not_yet_treated_reliable']
    rows2 = [('within model\n(unadjusted)', R['mon_step_at_cutoff']['est'], R['mon_step_at_cutoff']['ci']),
             ('calendar FE,\nreliable cutoff', sk['k|az']['step'], sk['k|az']['step_ci']),
             ('calendar FE,\ntraining cutoff', sk['k_train|az']['step'], sk['k_train|az']['step_ci']),
             ('not-yet-treated,\nmonths 0-2', st['e 0-2']['est'], st['e 0-2']['ci'])]
    for j, (lab, e, c) in enumerate(rows2):
        ax.errorbar(e, j, xerr=ci_err(e, c), fmt='o', color=STRONG_C if j == 0 else GREY, ms=4, lw=0.9)
    ax.axvline(0, color=GREY, lw=0.6); ax.set_yticks(range(len(rows2))); ax.set_yticklabels([r[0] for r in rows2]); ax.invert_yaxis()
    ax.set_xlabel('Monthly step in |error| at cutoff (series SD)')
    ax.set_title('Monthly step vanishes with calendar control')
    return fig
# ============================================================== Fig 2: recent GSS waves
GEM_C, GPT_C = '#1B7F5F', '#6A3D9A'
XF = json.load(open(f'{W}/results_rev/rev_crossfamily.json')) if os.path.exists(f'{W}/results_rev/rev_crossfamily.json') else None
def end_labels(ax, pts, gap, x_text=None):
    # pts: list of (x, y, text, color); spreads labels vertically so that they are at least `gap` apart (data units)
    pts = sorted(pts, key=lambda t: t[1]); ys = [p[1] for p in pts]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap: ys[i] = ys[i - 1] + gap
    for (x, y, t, c), yl in zip(pts, ys):
        xt = x_text if x_text is not None else (x + 0.25)
        need_arrow = abs(yl - y) > gap * 0.3 or (x_text is not None and abs(xt - x) > 0.35)
        ax.annotate(t, (x, y), xytext=(xt, yl), textcoords='data', fontsize=6.5, color=c, va='center',
                    arrowprops=dict(arrowstyle='-', color=c, lw=0.45, shrinkA=0, shrinkB=2) if need_arrow else None)
def xf_wave_mae():
    gn = pd.read_csv(f'{W}/results_rev/xf_pred_gss_cli.csv'); tg = pd.read_csv(f'{W}/truth_gss.csv'); T = tg[tg.group == 'all'].set_index(['var', 'year']).truth
    gn['ae'] = (gn['all'] - [T.get((v, y), np.nan) for v, y in zip(gn['var'], gn.year)]).abs()
    return gn.groupby(['model', 'year']).ae.mean().unstack()
def fig2():
    fig, axs = plt.subplots(2, 2, figsize=(FW, 5.3), gridspec_kw=dict(wspace=0.38, hspace=0.75)); axs = axs.flatten()
    mae = pd.read_csv(f'{W}/results/gss_mae_model_wave.csv').set_index('model'); yrs = [int(c) for c in mae.columns]
    ax = axs[0]; letter(ax, 'A', dx=-0.2)
    for mdl, r in mae.iterrows():
        s = mdl in STRONG; ax.plot(range(len(yrs)), r.values, '-o', ms=2.5, lw=1.1 if s else 0.8, color=STRONG_C if s else WEAK_C, alpha=1 if s else 0.8)
    ax.set_xticks(range(len(yrs))); ax.set_xticklabels(["'" + str(y)[2:] for y in yrs], fontsize=7)
    ax.axvspan(4.5, 7.5, color='#EEEEEE', zorder=0); ax.set_ylabel('Mean absolute error (pp)'); ax.set_xlabel('GSS wave')
    ax.set_title('Error rises on 2021-2024 waves')
    ax.legend(handles=[Line2D([], [], color=STRONG_C, marker='o', ms=2.5, label='seven most accurate'), Line2D([], [], color=WEAK_C, marker='o', ms=2.5, label='other seven')],
              loc='center left', bbox_to_anchor=(0.0, 0.56), fontsize=7, handletextpad=0.3, borderaxespad=0)
    ax = axs[1]; letter(ax, 'B', dx=-0.31)
    bl = pd.read_csv(f'{W}/results_rev/gss_model_absolute_relative.csv')
    for _, r in bl.iterrows():
        sg = r.model in STRONG; ax.scatter(r.mse_m, r.d_mse, s=18, color=STRONG_C if sg else WEAK_C, marker='o' if r.thinking == 'disabled' else '^', zorder=3)
    for lab, dx, dy in [('fable-5-1', -8, 7), ('opus-4-6', 4, 2), ('sonnet-5', 2, 5), ('haiku-4-5', -6, 6), ('haiku-5-5', -30, 6)]:
        r = bl[bl.label == lab].iloc[0]; ax.annotate(lab, (r.mse_m, r.d_mse), xytext=(dx, dy), textcoords='offset points', fontsize=7)
    ax.axhline(0, color=GREY, lw=0.6); ax.axhline(RG['common_shock_tau2'], color=GREY, lw=0.8, ls=':')
    ax.text(6.5, RG['common_shock_tau2'] - 3, 'all-model mean', fontsize=7, color=GREY, ha='left', va='top')
    ax.set_xscale('log'); ax.set_xticks([10, 30, 100, 300]); ax.set_xticklabels(['10', '30', '100', '300'])
    b_ = RG['dmse_strong_minus_weak']
    ax.set_xlabel('MSE on 2010-2016 waves (pp$^2$)'); ax.set_ylabel('Recent minus mature MSE (pp$^2$)')
    ax.set_title(f"Accurate models gain more error\n(+{b_['est']:.0f} pp$^2$ [{b_['ci'][0]:.0f}, {b_['ci'][1]:.0f}] vs others)")
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color='black', ms=3.5, label='reasoning disabled'), Line2D([], [], marker='^', ls='', color='black', ms=3.5, label='adaptive reasoning')],
              loc='lower left', fontsize=7, handletextpad=0.2)
    ax.set_ylim(-50, 52); ax.margins(x=0.08)
    ax = axs[2]; letter(ax, 'C', dx=-0.31)
    st = RG['mode_strata']; x = np.arange(3)
    for j, (tier, c, off) in enumerate([('strong', STRONG_C, -0.13), ('weak', WEAK_C, 0.13)]):
        e = [st[t][tier]['add_mse']['est'] for t in ['low', 'mid', 'high']]; lo = [st[t][tier]['add_mse']['ci'][0] for t in ['low', 'mid', 'high']]; hi = [st[t][tier]['add_mse']['ci'][1] for t in ['low', 'mid', 'high']]
        ax.errorbar(x + off, e, yerr=[np.array(e) - lo, np.array(hi) - e], fmt='o' if tier == 'strong' else 's', color=c, ms=4, lw=0.9, label='seven most accurate' if tier == 'strong' else 'other seven')
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xticks(x); ax.set_xticklabels([f"{t}\n({st[t]['mean_abs_arm_gap']:.1f} pp)" for t in ['low', 'mid', 'high']])
    ax.set_xlabel('Item sensitivity to interview mode'); ax.set_ylabel('Recent minus mature MSE (pp$^2$)')
    ax.set_title('Rise persists for mode-insensitive items'); ax.legend(loc='upper left', fontsize=7, handletextpad=0.2)
    ax = axs[3]; letter(ax, 'D', dx=-0.31)
    wm = xf_wave_mae(); yrs2 = list(wm.columns); pts = []
    for mdl, r in mae.iterrows():
        if mdl in STRONG: ax.plot(range(len(yrs)), r.values / r.values[:4].mean(), '-', color=STRONG_C, lw=0.6, alpha=0.35, zorder=1)
    for mdl, r in wm.iterrows():
        if mdl.endswith('-agy'): continue
        c = GEM_C if mdl.startswith('gemini') else GPT_C; mk = 'D' if mdl.startswith('gemini') else 's'
        v = r.values / r.values[:4].mean(); ax.plot(range(len(yrs2)), v, '-' + mk, color=c, ms=2.8, lw=1.0, zorder=3)
        lab = mdl.replace('gemini-4-', 'Gemini 4 ').replace('gpt-', 'GPT-').replace('neon', 'Neon').replace('hydrogen', 'Hydrogen').replace('-astra', ' Astra').replace('-sol', ' Sol').replace('-terra', ' Terra').replace('-luna', ' Luna')
        pts.append((len(yrs2) - 1, v[-1], lab, c))
    end_labels(ax, pts, 0.075)
    ax.axhline(1, color=GREY, lw=0.6); ax.axvspan(4.5, 7.5, color='#EEEEEE', zorder=0)
    ax.set_xticks(range(len(yrs2))); ax.set_xticklabels(["'" + str(y)[2:] for y in yrs2], fontsize=7); ax.set_xlim(-0.3, 9.6)
    ax.set_xlabel('GSS wave'); ax.set_ylabel('MAE relative to own 2010-2016 MAE')
    f6 = XF['gss_by_family']['new6']
    ax.set_title(f"Other developers' models lose accuracy too\n(mean ratio {f6['ratio']:.2f} [{f6['ratio_ci'][0]:.2f}, {f6['ratio_ci'][1]:.2f}])")
    ax.legend(handles=[Line2D([], [], color=GEM_C, marker='D', ms=2.8, label='Gemini 4'), Line2D([], [], color=GPT_C, marker='s', ms=2.8, label='GPT-6'),
                       Line2D([], [], color=STRONG_C, lw=0.6, alpha=0.5, label='seven most accurate Claude')], loc='upper left', fontsize=6.5, handletextpad=0.3)
    return fig
# ============================================================== Fig 3: tracking change and persistence
def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.8), gridspec_kw=dict(wspace=0.7, width_ratios=[1.1, 0.85, 1.05]))
    ax = axs[0]; letter(ax, 'A')
    pairs = ['2010-2012', '2012-2014', '2014-2016', '2016-2018', '2018-2021', '2021-2022', '2022-2024']; e = RG['anchor_slopes_eiv']
    for tier, c, off, mk in [('strong', STRONG_C, -0.12, 'o'), ('weak', WEAK_C, 0.12, 's')]:
        v = [e[f'{p}|{tier}']['slope'] for p in pairs]; lo = [e[f'{p}|{tier}']['slope_ci'][0] for p in pairs]; hi = [e[f'{p}|{tier}']['slope_ci'][1] for p in pairs]
        ax.errorbar(np.arange(len(pairs)) + off, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt=mk, color=c, ms=3.5, lw=0.8, label='seven most accurate' if tier == 'strong' else 'other seven')
    ax.axhline(0, color=GREY, lw=0.6); ax.axhline(1, color=GREY, lw=0.6, ls=':')
    ax.set_xticks(range(len(pairs))); ax.set_xticklabels([p.replace('20', '').replace('-', '-') for p in pairs], rotation=45, ha='right')
    ax.set_xlabel('Consecutive GSS waves'); ax.set_ylabel('Slope of predicted on published change'); ax.set_title('Change tracking falls\nto near zero')
    ax.legend(loc='upper right', fontsize=7, handletextpad=0.2); ax.set_ylim(-0.15, 1.08)
    ax = axs[1]; letter(ax, 'B')
    dec = {d['group']: d for d in RG['anchor_decomposition_2024']}
    labs = ['strong', 'weak']; x = np.arange(2)
    se = [dec[l]['start_error'] for l in labs]; mc = [dec[l]['missed_change'] for l in labs]; cr = [dec[l]['cross'] for l in labs]
    ax.bar(x, se, color='#A6C1E0', width=0.55, label='2022 error carried')
    ax.bar(x, mc, bottom=se, color=STRONG_C, width=0.55, label='change not tracked')
    ax.bar(x, cr, bottom=[a + b if c > 0 else 0 for a, b, c in zip(se, mc, cr)], color='#444444', width=0.55, label='cross term')
    pers = R['gss_mse_comparison']['2024']['persistence']
    ax.axhline(pers, color=PRE_C, ls='--', lw=1); ax.text(1.42, pers + 2, f'carry 2022\nforward: {pers:.1f}', color=PRE_C, fontsize=7, va='bottom', ha='right')
    ax.set_xticks(x); ax.set_xticklabels(['seven most\naccurate', 'other\nseven']); ax.set_ylabel('2024 GSS mean squared error (pp$^2$)')
    ax.set_title('Most 2024 error\nis inherited'); ax.legend(loc='upper left', fontsize=7, handletextpad=0.3, borderaxespad=0); ax.set_ylim(0, 175)
    ax = axs[2]; letter(ax, 'C')
    pm = pd.DataFrame(RM['persistence_per_model']).merge(models[['label', 'cutoff']], on='label').sort_values(['cutoff', 'label'])
    y = np.arange(len(pm))
    for i, (_, r) in enumerate(pm.iterrows()):
        c = r.ci_series; win = c[0] > 0
        ax.errorbar(r['diff'], i, xerr=[[r['diff'] - c[0]], [c[1] - r['diff']]], fmt='o', color=PRE_C if win else GREY, ms=3.5, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.6); ax.set_xscale('symlog', linthresh=0.5); ax.set_yticks(y); ax.set_yticklabels(pm.label); ax.invert_yaxis()
    ax.set_xticks([-1, 0, 1, 10]); ax.set_xticklabels(['-1', '0', '1', '10'])
    ax.set_xlabel('Model minus persistence\nMSE (SD$^2$)'); ax.set_title('Monthly: persistence better\nfor 11 of 14 (4 clearly)')
    return fig
# ============================================================== Fig 4: volatility does not forecast error growth
def fig4():
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.85), gridspec_kw=dict(wspace=1.45, width_ratios=[1.0, 0.72, 1.1]))
    ax = axs[0]; letter(ax, 'A')
    eb = pd.DataFrame(RM['excess_vs_drift_by_bin'])
    x = np.arange(len(eb))
    ax.plot(x, eb.pred_drift, '-s', color=GREY, ms=3.5, label='predicted\n(2013-2022 drift)')
    ax.plot(x, eb.obs_excess, '-o', color=STRONG_C, ms=3.5, label='observed')
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xticks(x); ax.set_xticklabels(eb.hb, rotation=45, ha='right'); ax.set_xlabel('Months from cutoff to release')
    ax.set_ylabel('Rise in MSE above own pre-cutoff\nerror (SD$^2$)'); ax.set_title('Monthly error grows far less\nthan drift predicts'); ax.set_ylim(-0.75, 2.25); ax.legend(loc='upper left', fontsize=6.5, handletextpad=0.3, borderaxespad=0.15, labelspacing=0.35)
    ax = axs[1]; letter(ax, 'B')
    fc = RM['law_forecast_comparison']['series_bin']
    names = [k for k in fc if k.startswith('F')]
    short = {'F1': 'pooled + drift', 'F2': 'pooled, no growth', 'F3': 'own + drift', 'F4': 'own, no growth', 'F5': 'own + (1-$\\beta$)$^2$ drift', 'F6': 'own + common trend', 'F7': 'own + pre-2020 drift'}
    for i, k in enumerate(names):
        v = fc[k]; e = v.get('sq_log_loss_minus_F4')
        if e is None: ax.scatter(0, i, marker='D', color='black', s=16, zorder=3); continue
        ax.errorbar(e['est'], i, xerr=ci_err(e['est'], e['ci']), fmt='o', color=STRONG_C if k.startswith('F1') else GREY, ms=4, lw=0.9)
    ax.axvline(0, color=GREY, lw=0.6); ax.set_yticks(range(len(names))); ax.set_yticklabels([short[k[:2]] for k in names]); ax.invert_yaxis()
    ax.set_xscale('symlog', linthresh=1); ax.set_xticks([-1, 0, 1, 10]); ax.set_xticklabels(['-1', '0', '1', '10']); ax.set_xlabel('Log loss vs no-growth')
    ax.set_title('Drift adds no forecast skill')
    ax = axs[2]; letter(ax, 'C')
    hl = pd.read_csv(f'{W}/results_rev/gss_halflife_by_tier.csv')
    old = pd.read_csv(f'{W}/results/gss_halflife_items2.csv')
    ax.scatter(old.v2, old.inc_strong, s=7, color='#C9C9C9', label='drift 1990-2022 (overlapping)', zorder=2)
    ax.scatter(hl.v2, hl.inc_strong, s=9, color=STRONG_C, label='drift 1990-2016 (before outcomes)', zorder=3)
    ax.set_xscale('log'); ax.axhline(0, color=GREY, lw=0.6)
    for lab, src in [('conarmy', old), ('marblk', hl), ('liveblks', hl)]:
        r = src[src['var'] == lab]
        if len(r): ax.annotate(lab.upper(), (r.v2.iloc[0], r.inc_strong.iloc[0]), xytext=(3, 3), textcoords='offset points', fontsize=7)
    lv = RG['gss_law_variants']; a = lv['v1990_2022_deff1.5 (published)|inc_strong']; b = lv['v1990_2016_design|inc_strong']
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
    ax.set_xlabel('Drift volatility (pp$^2$/year)'); ax.set_ylabel('Recent minus mature squared\nerror, most accurate (pp$^2$)')
    ax.set_title(f"GSS: no gradient with disjoint\nwindows ($\\rho$ = {b['spearman']:.2f} vs {a['spearman']:.2f})"); ax.legend(loc='upper left', fontsize=7, handletextpad=0.2, borderaxespad=0)
    ax.set_ylim(min(-160, ax.get_ylim()[0]), max(ax.get_ylim()[1], 520))
    return fig
# ============================================================== Supplementary figures
def figS1():
    mm = pd.read_csv(f'{W}/results/monthly_merged_rep1.csv'); tm = pd.read_csv(f'{W}/truth_monthly.csv')
    ex = [('umich_ics', 'Michigan sentiment index (points)'), ('sce_infl1y', 'SCE 1-year inflation expectation (%)'), ('sce_unemp', 'SCE P(higher unemployment) (%)'), ('sce_jobfind', 'SCE P(find a job) (%)')]
    show = ['claude-sonnet-4-5-20250929', 'claude-fable-5', 'claude-fable-5-1']; cols = ['#B84A00', '#1F5FA8', '#2E8B57']
    fig, axs = plt.subplots(2, 2, figsize=(FW, 4.4), sharex=True, gridspec_kw=dict(hspace=0.35, wspace=0.28))
    for ax, (s, name), L in zip(axs.flat, ex, 'ABCD'):
        letter(ax, L, dx=-0.12)
        t = tm[(tm.series == s) & (tm.month >= '2022-01') & (tm.month <= '2026-09')]
        ax.plot(pd.to_datetime(t.month), t.truth, color='black', lw=1.4, label='published')
        for mdl, c in zip(show, cols):
            d = mm[(mm.model == mdl) & (mm.series == s)].sort_values('month')
            ax.plot(pd.to_datetime(d.month), d.pred, color=c, lw=1, label=LAB[mdl])
            ax.axvline(models.set_index('model').cutoff[mdl], color=c, ls='--', lw=0.8)
        ax.set_title(name)
    axs[0, 0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.32), fontsize=7, ncol=4, handletextpad=0.3)
    for ax in axs[1]: ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
    fig.text(0.5, 0.01, 'Survey month (dashed: model reliable-knowledge cutoff; release follows the survey month by up to six weeks)', ha='center', fontsize=7)
    return fig
def figS2():
    mm = pd.read_csv(f'{W}/results/monthly_merged_rep1.csv')
    mm['kb'] = np.where(mm.k > 0, np.ceil(mm.k / 3) * 3 - 1.5, np.floor(mm.k / 3) * 3 + 1.5)
    fig, axs = plt.subplots(4, 4, figsize=(FW, 6.4), sharex=True, gridspec_kw=dict(hspace=0.45, wspace=0.35))
    for ax, (s, d) in zip(axs.flat, mm.groupby('series')):
        a = d.groupby('kb').agg(z2=('z2', 'mean'), n=('z2', 'size')).reset_index()
        ax.plot(a.kb, a.z2, '-', color=STRONG_C, lw=1)
        small = a.n < 20
        ax.scatter(a.kb[~small], a.z2[~small], s=8, color=STRONG_C, zorder=3); ax.scatter(a.kb[small], a.z2[small], s=10, facecolor='white', edgecolor=STRONG_C, zorder=3)
        ax.axvline(0, color=PRE_C, ls='--', lw=0.7); ax.set_title(s, fontsize=7.5); ax.set_ylim(bottom=0)
    for ax in axs[-1]: ax.set_xlabel('Months, cutoff\nto release')
    for ax in axs[:, 0]: ax.set_ylabel('MSE (SD$^2$)')
    return fig
def figS3():
    pg = pd.read_csv(f'{W}/results_rev/gss_partisan_by_wave_tier.csv')
    fig, axs = plt.subplots(1, 4, figsize=(FW, 2.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    yrs = sorted(pg.year.unique())
    for ax, col, ttl in zip(axs, ['mae_dem', 'mae_ind', 'mae_rep', 'mae_gap'], ['Democrats', 'Independents', 'Republicans', 'Democrat-Republican gap']):
        for tier, c, mk in [('strong', STRONG_C, 'o'), ('weak', WEAK_C, 's')]:
            d = pg[pg.tier == tier].sort_values('year'); ax.plot(range(len(yrs)), d[col], '-' + mk, color=c, ms=3, lw=1, label='seven most accurate' if tier == 'strong' else 'other seven')
        ax.set_title(ttl); ax.set_xticks(range(len(yrs))); ax.set_xticklabels([str(y)[2:] for y in yrs])
    axs[0].set_ylabel('MAE (pp)'); axs[0].legend(loc='upper center', bbox_to_anchor=(2.1, 1.35), ncol=2, fontsize=7, handletextpad=0.2)
    fig.text(0.5, -0.04, 'GSS wave (20xx)', ha='center')
    return fig
def figS4():
    gp = pd.read_csv(f'{W}/pred_gss.csv'); rr = gp.pivot_table(index=['model', 'var', 'year'], columns='rep', values='all').dropna().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(FW, 3.0), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1.2]))
    ax = axs[0]; letter(ax, 'A')
    ax.scatter(rr[1], rr[2], s=3, alpha=0.25, color=STRONG_C, lw=0); ax.plot([0, 100], [0, 100], ls='--', color=GREY, lw=0.8)
    ax.set_xlabel('Replicate 1 estimate (%)'); ax.set_ylabel('Replicate 2 estimate (%)')
    ax.set_title(f"r = {R['gss_rep_corr']:.3f}; mean |difference| {R['gss_rep_mad']:.2f} pp")
    ax = axs[1]; letter(ax, 'B')
    md = pd.Series(RG['retest_per_model_mad']).sort_values()
    ax.barh(range(len(md)), md.values, color=[STRONG_C if any(LAB[m] == l for m in STRONG) else WEAK_C for l in md.index]); ax.set_yticks(range(len(md))); ax.set_yticklabels(md.index)
    ax.set_xlabel('Mean |replicate 1 - replicate 2| (pp)'); ax.set_title('Repeatability by model')
    return fig
def figS5():
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.6), gridspec_kw=dict(wspace=0.52))
    for ax, tag, L in [(axs[0], 'reliable', 'A'), (axs[1], 'training', 'B')]:
        letter(ax, L); a = pd.read_csv(f'{W}/results_rev/mon_staggered_att_{tag}.csv')
        ax.plot(a.e, a.att, '-o', ms=2.5, color=STRONG_C, lw=1); ax.axhline(0, color=GREY, lw=0.6); ax.axvline(-0.5, color=PRE_C, ls='--', lw=0.8)
        ax.set_xlabel('Months since first post-cutoff target')
        if L == 'A': ax.set_ylabel('Change in |error| vs not-yet-treated\n(series SD)')
        ax.set_title(f'Not-yet-treated comparison,\n{tag} cutoff')
    ax = axs[2]; letter(ax, 'C')
    for (name, v), c, mk in zip(RM['balanced_cohorts'].items(), [STRONG_C, PRE_C], ['o', 's']):
        labs = list(v['profile']); e = [v['profile'][l]['est'] for l in labs]; lo = [v['profile'][l]['ci'][0] for l in labs]; hi = [v['profile'][l]['ci'][1] for l in labs]
        xx = np.arange(len(labs)) + (0.1 if mk == 's' else -0.1)
        ax.errorbar(xx, e, yerr=[np.array(e) - lo, np.array(hi) - e], fmt='-' + mk, ms=3, lw=0.9, color=c, label=name.split(' (')[0] + f' ({len(v["models"])} models)')
    ax.set_xticks(range(7)); ax.set_xticklabels(['-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9', '9..12'], rotation=45, ha='right')
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xlabel('Months from cutoff to release'); ax.set_ylabel('|error| relative to -6..0 bin (SD)')
    ax.set_title('Fixed cohorts, no calendar control'); ax.legend(loc='lower center', bbox_to_anchor=(0.45, -0.47), ncol=2, fontsize=7, handletextpad=0.2, borderaxespad=0)
    return fig
def figS6():
    tm = pd.read_csv(f'{W}/truth_monthly.csv'); tm = tm[tm.month <= '2026-09']
    sc = pd.read_csv(f'{W}/results/monthly_merged_rep1.csv').drop_duplicates('series').set_index('series').scale
    fig, axs = plt.subplots(4, 4, figsize=(FW, 6.2), sharex=True, gridspec_kw=dict(hspace=0.45, wspace=0.4))
    def sfun(y, K=24): return np.array([np.mean((y[k:] - y[:-k]) ** 2) for k in range(1, K + 1)])
    for ax, (s, h) in zip(axs.flat, tm.groupby('series')):
        h = h.sort_values('month'); k = np.arange(1, 25)
        full = sfun(h[(h.month >= '2013-06') & (h.month <= '2022-12')].truth.values / sc[s]); pre = sfun(h[(h.month >= '2013-06') & (h.month <= '2019-12')].truth.values / sc[s])
        post = sfun(h[(h.month >= '2023-01')].truth.values / sc[s], 12)
        ax.plot(k, full, color=STRONG_C, lw=1.1); ax.plot(k, pre, color=GREY, lw=1); ax.plot(np.arange(1, 13), post, color=PRE_C, lw=1)
        ax.plot(k, full[11] / 12 * k, ls=':', color='black', lw=0.8); ax.set_title(s, fontsize=7.5); ax.set_ylim(bottom=0)
    axs[0, 0].legend(handles=[Line2D([], [], color=STRONG_C, label='2013-2022'), Line2D([], [], color=GREY, label='2013-2019'), Line2D([], [], color=PRE_C, label='2023-2026'), Line2D([], [], color='black', ls=':', label='random walk, D(12)/12')], fontsize=7, loc='upper center', bbox_to_anchor=(2.3, 1.45), ncol=4, handlelength=1.2, borderaxespad=0)
    for ax in axs[-1]: ax.set_xlabel('Lag (months)')
    for ax in axs[:, 0]: ax.set_ylabel('D(k) (SD$^2$)')
    return fig
def figS7():
    hz = pd.read_csv(f'{W}/results_rev/mon_horizon_hinge_z2cal.csv').merge(models[['label', 'cutoff']], on='label').sort_values(['cutoff', 'label'])
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    for i, (_, r) in enumerate(hz.iterrows()):
        c = json.loads(r.tau_ci)
        ax.plot([c[0] - r.cutoff_t, c[1] - r.cutoff_t], [i, i], color='#BBBBBB', lw=2)
        ax.scatter(r.lag_tau, i, s=18, marker='<' if r.boundary_low else 'o', color=STRONG_C, zorder=3)
        ax.scatter(r.lag_self, i, s=18, marker='v', color=GREY, zorder=3)
    ax.axvline(0, color=PRE_C, ls='--', lw=0.8); ax.set_yticks(range(len(hz))); ax.set_yticklabels(hz.label); ax.invert_yaxis()
    ax.set_xlabel('Months relative to reliable-knowledge cutoff')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=STRONG_C, ms=4, label='hinge break (interior)'), Line2D([], [], marker='<', ls='', color=STRONG_C, ms=4, label='at lower search bound'),
                       Line2D([], [], marker='v', ls='', color=GREY, ms=4, label='self-reported latest month'), Line2D([], [], color='#BBBBBB', lw=2, label='95% bootstrap range')], fontsize=7, loc='upper left', bbox_to_anchor=(-0.35, -0.16), ncol=2, borderaxespad=0)
    ax.set_title('Error onset cannot be dated')
    return fig
def figS8():
    hl = pd.read_csv(f'{W}/results_rev/gss_halflife_by_tier.csv')
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.6), gridspec_kw=dict(wspace=0.4))
    ax = axs[0]; letter(ax, 'A')
    data = [np.log10(hl[c].clip(upper=1e3)) for c in ['h_strong', 'h_weak', 'h_all_published_def']]
    for j, d in enumerate(data):
        x = np.random.default_rng(1).normal(j, 0.07, len(d)); ax.scatter(x, d, s=5, alpha=0.5, color=[STRONG_C, WEAK_C, GREY][j], lw=0)
        ax.plot([j - 0.25, j + 0.25], [np.median(d)] * 2, color='black', lw=1.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(['seven most\naccurate', 'other\nseven', 'overlapping\nwindow']); ax.set_yticks([-1, 0, 1, 2, 3]); ax.set_yticklabels(['0.1', '1', '10', '100', '>=1000'])
    ax.set_ylabel('Projected half-life (years)'); ax.set_title('Conditional projections, not forecasts')
    ax = axs[1]; letter(ax, 'B')
    mh = pd.DataFrame([(k, v) for k, v in RM['halflife_by_model_median_months'].items()], columns=['label', 'h']).merge(models[['label', 'cutoff']], on='label').sort_values('h')
    ax.barh(range(len(mh)), mh.h, color=STRONG_C); ax.set_yticks(range(len(mh))); ax.set_yticklabels(mh.label)
    ax.set_xlabel('Median projected half-life (months)'); ax.set_title('Monthly projections by model')
    return fig
def figS9():
    ms = pd.read_csv(f'{W}/results_rev/gss_item_mode_sensitivity.csv'); me = pd.DataFrame(RG['mode_reference_errors'])
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.6), gridspec_kw=dict(wspace=0.4))
    ax = axs[0]; letter(ax, 'A')
    ax.hist(ms.arm_gap_mean, bins=25, color=STRONG_C); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel('In-person-first minus web-first share\n(pp; 2022 and 2024 mean)'); ax.set_ylabel('Items'); ax.set_title('Randomized mode-sequence contrast by item')
    ax = axs[1]; letter(ax, 'B')
    cols = [('mae_all', 'full sample'), ('mae_arm in-person first', 'in-person-first arm'), ('mae_arm web first', 'web-first arm')]
    for j, (col, lab) in enumerate(cols):
        for tier, c, mk, off in [('strong', STRONG_C, 'o', -0.08), ('weak', WEAK_C, 's', 0.08)]:
            d = me[(me.tier == tier) & me.year.isin([2022, 2024])]
            ax.plot(np.array([0, 1]) + off, d[col].values, ['o', 'D', 's'][j] + ['-', '--', ':'][j], color=c, ms=3.5, lw=0.9, label=f'{lab}' if tier == 'strong' else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['2022', '2024']); ax.set_ylabel('MAE against reference (pp)'); ax.set_title('Same errors against either randomized arm\n(blue: seven most accurate; grey: other seven)')
    ax.legend(loc='center right', fontsize=7, handletextpad=0.3); ax.set_xlim(-0.4, 1.6)
    return fig
def figS10():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.8), gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1]))
    ax = axs[0]; letter(ax, 'A')
    pr = pd.DataFrame(XF['monthly_profile']); order = ['<-18', '-18..-12', '-12..-6', '-6..0', '0..3', '3..6', '6..9']; pts = []
    for mdl, d in pr.groupby('model'):
        d = d.set_index('kb').reindex(order); x = np.arange(len(order))
        c = GEM_C if mdl.startswith('gemini') else GPT_C if mdl.startswith('gpt') else '#222222'
        ls = '--' if mdl.endswith('-agy') else '-'; mk = 'D' if mdl.startswith('gemini') else 's' if mdl.startswith('gpt') else 'o'
        ax.plot(x, d.mae.values, ls + mk, color=c, ms=2.6, lw=0.9)
        last = np.where(np.isfinite(d.mae.values))[0][-1]
        if mdl in ('gemini-4-neon', 'gemini-4-hydrogen', 'gpt-6.2-sol', 'gpt-6-luna'):
            pts.append((last, d.mae.values[last], mdl.replace('gemini-4-', 'Gemini 4 ').replace('gpt-', 'GPT-').replace('neon', 'Neon').replace('hydrogen', 'Hydrogen').replace('-sol', ' Sol').replace('-luna', ' Luna'), c))
    end_labels(ax, pts, 0.065, x_text=6.3)
    ax.axvline(3.5, color=PRE_C, ls='--', lw=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=40, ha='right'); ax.set_xlim(-0.3, 8.8); ax.set_ylim(0, 1.03)
    ax.set_xlabel('Months from documented cutoff to release'); ax.set_ylabel('Mean absolute error (series SD)')
    ax.set_title('Monthly error around the documented cutoff')
    ax.legend(handles=[Line2D([], [], color=GEM_C, marker='D', ms=2.6, label='Gemini 4'), Line2D([], [], color=GPT_C, marker='s', ms=2.6, label='GPT-6'),
                       Line2D([], [], color='#222222', marker='o', ls='--', ms=2.6, label='Claude 5.5 via Antigravity')], loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=6.5, handletextpad=0.3)
    ax = axs[1]; letter(ax, 'B')
    gn = pd.read_csv(f'{W}/results_rev/xf_pred_gss_cli.csv'); pg = pd.read_csv(f'{W}/pred_gss.csv')
    for api, cli, c, mk in [('claude-opus-5-5', 'claude-opus-5-5-agy', '#222222', 'o'), ('claude-sonnet-5-5', 'claude-sonnet-5-5-agy', '#999999', '^')]:
        a = pg[(pg.model == api) & (pg.rep == 1)].set_index(['var', 'year'])['all']; b = gn[gn.model == cli].set_index(['var', 'year'])['all']
        j = pd.concat([a.rename('api'), b.rename('cli')], axis=1).dropna()
        h = XF['harness_check'][LAB[api]]
        ax.scatter(j.api, j.cli, s=2.5, color=c, marker=mk, alpha=0.5, lw=0, label=f"{LAB[api]} (r = {h['gss_corr']:.3f})")
    ax.plot([0, 100], [0, 100], color=GREY, lw=0.6, ls=':'); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel('Estimate via API, October (%)'); ax.set_ylabel('Estimate via Antigravity CLI (%)')
    ax.set_title('Harness check: same model, two settings'); ax.legend(loc='upper left', fontsize=6.5, handletextpad=0.2, markerscale=3)
    return fig
FIGS = dict(Fig1=fig1, Fig2=fig2, Fig3=fig3, Fig4=fig4, FigS1=figS1, FigS2=figS2, FigS3=figS3, FigS4=figS4, FigS5=figS5, FigS6=figS6, FigS7=figS7, FigS8=figS8, FigS9=figS9, FigS10=figS10)
if __name__ == '__main__':
    style(); os.makedirs(OUTD, exist_ok=True)
    for name, fn in FIGS.items():
        f = fn(); f.savefig(f'{OUTD}/{name}.png', bbox_inches='tight', pad_inches=0.16); plt.close(f); print('saved', name)
