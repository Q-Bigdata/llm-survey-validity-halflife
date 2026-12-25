"""Supplementary tables S11 (cross-developer replication) and S12 (harness check) as LaTeX fragments.
Usage: python3 a6_tables.py <WORK_DIR> <OUT_DIR>"""
import json, sys, os, numpy as np
W, OUTD = sys.argv[1], sys.argv[2]; os.makedirs(OUTD, exist_ok=True)
X = json.load(open(f'{W}/results_rev/rev_crossfamily.json'))
def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return '--'
    return (f'{x:+.{d}f}' if sign else f'{x:.{d}f}').replace('-', '$-$')
def ci(c, d=2, sign=False): return f'[{f(c[0], d, sign)}, {f(c[1], d, sign)}]'
NAME = {'gemini-4-neon': 'Gemini 4 Neon', 'gemini-4-hydrogen': 'Gemini 4 Hydrogen', 'gpt-6.3-astra': 'GPT-6.3 Astra', 'gpt-6.2-sol': 'GPT-6.2 Sol',
        'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna'}
ORDER = list(NAME)
G = {r['model']: r for r in X['gss_per_model']}; Mo = {r['model']: r for r in X['monthly_per_model']}; MD = X['models_new']; CS = X['monthly_calendar_matched_step']
cov = X['gss_coverage']; m24 = X['gss_mse2024_by_model']
def parse(s): return [float(v) for v in s.strip('[]').split(',')]
rows1, rows2 = [], []
for m in ORDER:
    g = G[m]; md = MD[m]
    rows1.append(' & '.join([NAME[m], md['cli_model'], md['cutoff'][:7], f(g['mae_m']), f(g['mae_r']), f"{f(g['ratio'])} {ci(parse(g['ratio_ci']))}",
                             f"{f(g['dmse'], 1, True)} {ci(parse(g['dmse_ci']), 1, True)}", f(m24[m], 1), f"{cov[m]['mature']:.2f}/{cov[m]['y2024']:.2f}"]) + r' \\')
    o = Mo[m]; c = CS[m]
    rows2.append(' & '.join([NAME[m], f(o['mse_mature'], 3), f(o['mse_pre12'], 3), f(o['mse_post'], 3), str(o['post_months']),
                             f"{f(o['step_0_3'], 2, True)} {ci(o['step_ci'], 2, True)}", (f"{f(c['est'], 2, True)} {ci(c['ci'], 2, True)}" if c.get('est') is not None else '--'),
                             f"{f(o['diff_vs_persist'], 2, True)} {ci(o['diff_ci'], 2, True)}", f"{f(o['IS_post'], 1)} / {f(o['IS_persist_post'], 1)}", f"{o['coverage_post']:.2f}"]) + r' \\')
fam = X['gss_by_family']; tr = X['gss_tracking_2022_2024']; comp = X['completeness']
famrow = lambda k, lab: f"{lab} & & & {f(fam[k]['mae_m'])} & {f(fam[k]['mae_r'])} & {f(fam[k]['ratio'])} {ci(fam[k]['ratio_ci'])} & {f(fam[k]['dmse'], 1, True)} {ci(fam[k]['dmse_ci'], 1, True)} & & \\\\"
clrow = lambda k, lab: f"{lab} & & & {f(fam[k]['mae_m'])} & {f(fam[k]['mae_r'])} & {f(fam[k]['ratio'])} & {f(fam[k]['dmse'], 1, True)} & & \\\\"
d6 = X['gss_dmse_new6_minus_claude_strong']
open(f'{OUTD}/tableS11.tex', 'w').write(r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Replication with two other developers' models.} Six models reached through the developers' command-line agents (Antigravity CLI for Gemini, Codex CLI for GPT) with reasoning effort low and the original prompts (text S6). Documented knowledge cutoffs from the developers' model pages (accessed 20 December 2026). Of ''' + f"{comp['requests']}" + r''' requests (including the harness check), all were usable; ''' + f"{comp['attempts']}" + r''' attempts were made, none used a tool, and five replies were repaired by the documented bracket rule (all from Claude Sonnet 5.5 through Antigravity). Top: GSS MAE on 2010--2016 (m) and 2021--2024 (r) waves (pp), ratio, change in MSE (pp$^2$) with 95\% item-bootstrap intervals (2,000 replicates), MSE on the 2024 wave (persistence: ''' + f"{X['gss_persistence_mse2024']:.1f}" + r''' pp$^2$) and coverage of 80\% intervals on 2010--2016 and 2024. Group rows average over models; the six models' change in MSE was ''' + f"{f(d6['est'], 1, True)} {ci(d6['ci'], 1, True)}" + r''' pp$^2$ relative to the seven most accurate Claude models. Tracking of 2022--2024 change (slope of estimated on published change): six models ''' + f"{f(tr['new6']['slope'])} {ci(tr['new6']['ci'], 2, True)}" + r''' (corrected for sampling error, ''' + f"{f(tr['new6']['slope_corrected'])}" + r'''); 2024 MSE of the six = ''' + f"{tr['new6']['start_error']:.1f}" + r''' (2022 error) + ''' + f"{tr['new6']['missed_change']:.1f}" + r''' (missed change) ''' + (f"+ {tr['new6']['cross']:.1f}" if tr['new6']['cross'] >= 0 else f"$-$ {abs(tr['new6']['cross']):.1f}") + r''' (cross) pp$^2$. Bottom: monthly MSE (SD$^2$) on months released more than 18 months before the documented cutoff, 0--12 months before and after; months after the cutoff that were scored; within-model step (absolute error 0--3 months after minus 6--0 months before, series bootstrap); calendar-matched step relative to Claude models whose cutoff (30 June 2026) follows the window (possible only for the March-2026 cutoffs); MSE minus that of carrying forward the last value released before the cutoff on the same months (series bootstrap); interval score of the model and of persistence intervals; coverage after the cutoff.}
\resizebox{\textwidth}{!}{\begin{tabular}{lllrrllrl}\toprule
Model & CLI model & Cutoff & MAE$_m$ & MAE$_r$ & Ratio & $\Delta$MSE & MSE$_{24}$ & Coverage\\\midrule
''' + '\n'.join(rows1) + '\n\\midrule\n' + famrow('gemini', 'Gemini 4 (2 models)') + '\n' + famrow('gpt', 'GPT-6 (4 models)') + '\n' + famrow('new6', 'All six') + '\n' +
clrow('claude_strong', 'Claude, seven most accurate') + '\n' + clrow('claude_other', 'Claude, other seven') + r'''
\bottomrule\end{tabular}}\\[8pt]
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrllll r}\toprule
Model & MSE$_{<-18}$ & MSE$_{-12..0}$ & MSE$_{post}$ & Months & Step (within) & Step (calendar) & vs persistence & Interval score & Cov.\\\midrule
''' + '\n'.join(rows2) + r'''
\bottomrule\end{tabular}}\end{table}''')
H = X['harness_check']; hr = []
for k, h in H.items():
    hr.append(f"{k} & {h['gss_corr']:.3f} & {h['gss_mad_cli_vs_api_on_replicated']:.2f} & {h['gss_mad_api_rep1_vs_rep2']:.2f} & {h['api']['ratio']:.2f} / {h['cli']['ratio']:.2f} & {f(h['api']['dmse'], 1, True)} / {f(h['cli']['dmse'], 1, True)} & {h['mon_corr_z']:.3f} & {h['mon_mad_cli_vs_api_sd']:.2f} & {h['mon_mad_api_rep1_vs_rep2_sd']:.2f} & {h['mon_mse_post_api']:.2f} / {h['mon_mse_post_cli']:.2f}" + r' \\')
open(f'{OUTD}/tableS12.tex', 'w').write(r'''\begin{table}[p]\centering\scriptsize
\caption{\textbf{Harness check: the same Claude models through the Antigravity CLI and through the API.} The CLI run (20 December 2026) used the coding agent's own system prompt with the original system prompt prepended to the request, gave the model the current date, and fixed reasoning effort at low; the API run (18 October 2026) used the original system prompt, no date, and adaptive reasoning (the only reasoning mode supported by Opus 5.5 and Sonnet 5.5). GSS: correlation of all-adult estimates over item-waves; mean absolute difference between CLI and API estimates on the 11 batches elicited twice through the API, and between the two API replicates on the same batches (pp); recent/mature MAE ratio and change in MSE (pp$^2$), API / CLI. Monthly: correlation of standardized estimates; mean absolute difference (SD) between CLI and API, and between API replicates 1 and 2; post-cutoff MSE (SD$^2$), API / CLI (the API value for opus-5-5 reflects its large bias on sce\_rates, absent through the CLI).}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrllrrrl}\toprule
& \multicolumn{5}{c}{GSS} & \multicolumn{4}{c}{Monthly}\\\cmidrule(lr){2-6}\cmidrule(lr){7-10}
Model & $r$ & CLI vs API & API rep.\ 1 vs 2 & Ratio & $\Delta$MSE & $r$ & CLI vs API & API rep.\ 1 vs 2 & MSE$_{post}$\\\midrule
''' + '\n'.join(hr) + r'''
\bottomrule\end{tabular}}\end{table}''')
print('S11, S12 written')
