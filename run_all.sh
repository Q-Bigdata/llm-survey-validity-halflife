#!/usr/bin/env bash
# Regenerates every number, table, and figure of the manuscript from archived raw responses and public survey inputs.
# The cross-developer replies were collected with a6_cli_runner.py (needs the Antigravity and Codex CLIs, signed in); they are archived in cross_developer/.
# Usage: bash run_all.sh <DATA_DIR> <WORK_DIR>
#   DATA_DIR must contain GSS_stata.zip (Release 3a), frbny-sce-data.xlsx, UMCSENT.csv and MICH.csv (copies of the last two are in derived_data/).
#   WORK_DIR is created; all outputs are written there.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DATA="$1"; WORK="$2"; mkdir -p "$WORK"
cp "$HERE"/raw_model_responses/raw_*.jsonl "$HERE"/raw_model_responses/repaired_ids.json "$HERE"/prompts_and_requests/design_meta.json "$WORK"/
cd "$HERE/code"
python3 -I a4_stage_gss.py "$DATA"                       # weighted GSS proportions (derived_data/gss_props.csv.gz)
python3 -I a4_parse.py "$DATA" "$WORK"                   # parse responses; reference tables
python3 -I a4_analysis.py "$WORK" 2000                   # original analyses (results/)
python3 -I a4_analysis2.py "$WORK" 1000
python3 -I a4_analysis3.py "$WORK" 1000
python3 -I a5_stage_gss_ext.py "$DATA/GSS_stata.zip" "$WORK/design_meta.json" "$WORK/truth_gss_ext.csv"   # design variances, weights, mode splits
python3 -I a5_gss_revision.py "$WORK" "$WORK/truth_gss_ext.csv" 2000      # extended GSS analyses (results_rev/rev_gss.json)
python3 -I a5_monthly_revision.py "$WORK" 1000                             # extended monthly analyses (results_rev/rev_monthly.json; about 45 min)
python3 -I a6_crossfamily.py "$WORK" "$HERE/cross_developer" 2000                 # other developers' models and harness check (results_rev/rev_crossfamily.json)
python3 -I a5_figs.py "$WORK" "$WORK/figures"                              # Figs 1-4, S1-S10
python3 -I a5_tables.py "$WORK" "$WORK/tables"                             # Tables S1-S10 (LaTeX)
python3 -I a6_tables.py "$WORK" "$WORK/tables"                             # Tables S11-S12 (LaTeX)
python3 -I a5_followup_requests.py "$HERE/prompts_and_requests" "$WORK/truth_gss.csv" "$WORK/truth_monthly.csv" "$WORK/results/models.csv" "$WORK/followup_requests"
echo "done: outputs in $WORK"
