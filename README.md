# Retrospective Benchmarks Overstate How Well Language Models Estimate Current Survey Statistics

Replication package for the manuscript *Retrospective benchmarks overstate how well language models estimate current survey statistics*.

> **Permanent Zenodo archive:** Concept DOI [https://doi.org/10.5281/zenodo.25623575](https://doi.org/10.5281/zenodo.25623575) (always resolves to the latest archival release; initial `v1.0.0` snapshot: [10.5281/zenodo.25623576](https://doi.org/10.5281/zenodo.25623576)). Note: the `UMCSENT.csv` MD5 checksum below was corrected after `v1.0.0` to include the full 32-character digest (`8cd8b0c3734f7f3caff2e8fb0428e37e`).

> **Synthetic-data notice:** Files under `raw_model_responses/`, `cross_developer/`, and `derived_data/scored/pred_*.csv` contain synthetic model estimates generated for a benchmark study. Do not use or cite them as human survey data.

## Repository Layout

| Path | Contents |
|---|---|
| `code/` | Analysis, parsing, figure, and table scripts (`a4_*.py` core pipeline; `a5_*.py` extended analyses, figures, tables, and follow-up request builders; `a6_*.py` cross-developer CLI requests, runner, analyses, and tables; `elicit_runner.py` API elicitation helper). |
| `prompts_and_requests/` | Exact payloads for all 616 API requests (`req_*.jsonl`), `design_meta.json`, and `followup_not_run/` (unexecuted single-period and last-value-supplied request designs). |
| `raw_model_responses/` | Raw API responses (`raw_*.jsonl`), `repaired_ids.json` (three syntax-only bracket repairs), and `usage_summary.csv`. |
| `cross_developer/` | 200 cross-developer CLI requests (`req_cli.jsonl`), 240 attempt records (`raw_cli.jsonl`), and full per-attempt event streams (`events/`) verifying zero tool calls. |
| `derived_data/` | Weighted GSS proportions (`gss_props.csv.gz`), item screen (`gss_candidates.json`), FRED copies of Michigan series, and `scored/` parsed predictions and human reference tables (`pred_*.csv`, `truth_*.csv`, `usage.csv`). |
| `results/` | Core analysis outputs (`results.json`, `models.csv`, and CSV summaries). |
| `results_revision/` | Extended and cross-developer analysis outputs (`rev_gss.json`, `rev_monthly.json`, `rev_crossfamily.json`, and CSV summaries). |
| `figures_revision/` | Main Figs. 1–4 and Supplementary Figs. S1–S10 (PNG). |
| `tables_revision/` | Supplementary Tables S1–S12 (LaTeX). |
| `run_all.sh` | End-to-end reproduction script starting from public survey downloads and archived raw model responses. |

## Public Survey Inputs (Not Redistributed)

To re-run staging and parsing from raw survey microdata, download the two non-redistributed public sources into a local `<DATA_DIR>` along with copies of `derived_data/FRED_UMCSENT.csv` (renamed `UMCSENT.csv`) and `derived_data/FRED_MICH.csv` (renamed `MICH.csv`):

| File | Source | MD5 of Copy Used |
|---|---|---|
| `GSS_stata.zip` (GSS 1972–2024 Cumulative File, Release 3a, Stata) | https://gss.norc.org | `8af30b0e859b9f9cca51400fe5a190c3` |
| `frbny-sce-data.xlsx` (NY Fed SCE public workbook through Nov 2026; scored through Sep 2026) | https://www.newyorkfed.org/microeconomics/sce | `f9344d68882912545cb208cd2b996289` |
| `UMCSENT.csv` / `MICH.csv` (Michigan ICS & inflation expectations via FRED; copies in `derived_data/`) | https://fred.stlouisfed.org | `8cd8b0c3734f7f3caff2e8fb0428e37e` / `cc7da20de05fe4cd26dcfbb948bee3e3` |

## Environment

Python 3.11+ with the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Reproduction

### Option A: Fast reproduction from archived scored tables (no external downloads required)

Stage the archived scored tables into a working directory `<WORK_DIR>` and re-run analyses, figures, and tables:

```bash
mkdir -p work/results work/results_rev
cp derived_data/scored/* prompts_and_requests/design_meta.json work/
cp results/* work/results/
cp results_revision/rev_monthly.json work/results_rev/

cd code
python a4_analysis.py ../work 2000
python a4_analysis2.py ../work 1000
python a4_analysis3.py ../work 1000
python a5_gss_revision.py ../work ../work/truth_gss_ext.csv 2000
# Optional (~45 min): python a5_monthly_revision.py ../work 1000
python a6_crossfamily.py ../work ../cross_developer 2000
python a5_figs.py ../work ../work/figures
python a5_tables.py ../work ../work/tables
python a6_tables.py ../work ../work/tables
python a5_followup_requests.py ../prompts_and_requests ../work/truth_gss.csv ../work/truth_monthly.csv ../work/results/models.csv ../work/followup_requests
```

### Option B: Full end-to-end reproduction from public microdata

```bash
bash run_all.sh <DATA_DIR> <WORK_DIR>
```

Bootstrap random seeds are fixed in each script. `a5_monthly_revision.py` takes approximately 45 minutes; all other scripts complete within a few minutes.

> **Elicitation scripts:** Original API responses (`raw_model_responses/`) were collected on 18 October 2026 using `elicit_runner.py` (which invokes an internal batch API wrapper `host.llm`), and cross-developer CLI responses (`cross_developer/`) were collected on 20 December 2026 using `a6_cli_runner.py` with Antigravity CLI 1.6.1 and Codex CLI 0.179.0. Re-running elicitation requires active model provider credentials and will yield different draws at temperature 1; all downstream analyses operate on the archived responses.

## Result-to-Output Map

| Manuscript Element | Primary Output Files |
|---|---|
| Completeness, replicate agreement, decoding variance (Table S9) | `results/results.json`, `results_revision/rev_gss.json`, `results_revision/rev_monthly.json` |
| GSS cutoff DiD, permutation, robustness, placebos (Fig. 1B–C; Table S4) | `results_revision/rev_gss.json`, `results_revision/gss_did_per_model.csv` |
| Monthly step, TWFE, not-yet-treated, cohorts, hinge, held-out clocks (Fig. 1D; Figs. S5, S7; Table S5) | `results/results.json`, `results_revision/rev_monthly.json` |
| Recent vs. mature GSS error, absolute contrasts, split-sample (Fig. 2A–B; Table S1) | `results_revision/rev_gss.json`, `results_revision/gss_model_absolute_relative.csv`, `results/gss_mature_vs_recent.csv` |
| Interview-mode stratification and weights (Fig. 2C; Fig. S9; Table S10; Text S3) | `results_revision/rev_gss.json`, `results_revision/gss_item_mode_sensitivity.csv`, `results_revision/gss_mode_reference_errors.csv` |
| Change tracking, error decomposition, persistence (Fig. 3A–C; Table S8) | `results_revision/rev_gss.json`, `results_revision/rev_monthly.json`, `results_revision/*_persistence_per_model.csv` |
| Monthly volatility forecast comparisons & structure functions (Fig. 4A–B; Figs. S6, S8B; Tables S3, S6) | `results_revision/rev_monthly.json`, `results_revision/mon_forecast_cells_*.csv`, `results_revision/mon_halflife_reconciled.csv` |
| GSS volatility tests & half-lives (Fig. 4C; Fig. S8A; Tables S2, S7) | `results_revision/rev_gss.json`, `results_revision/gss_halflife_by_tier.csv` |
| Cross-developer models & CLI-vs-API harness check (Fig. 2D; Fig. S10; Tables S11–S12; Text S6) | `results_revision/rev_crossfamily.json`, `results_revision/xf_*.csv` |
| Party subgroups & prompt/item diagnostics (Fig. S3; Text S4) | `results_revision/rev_gss.json`, `results_revision/gss_partisan_by_wave_tier.csv` |

## License

- **Code** (`code/`, `run_all.sh`): MIT License (see `LICENSE`).
- **Original prompts, model responses, derived tables, and outputs**: CC-BY-4.0 (synthetic benchmark data; public survey microdata remain subject to NORC GSS, Federal Reserve Bank of New York SCE, and University of Michigan terms).
