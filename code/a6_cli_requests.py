"""Requests for the cross-developer replication (models reached through command-line agents).
Reuses the 25 replicate-1 prompts of the original design verbatim (21 GSS batches, 4 monthly groups; identical across models)
and prepends the original system prompt to the user prompt, because neither CLI lets its own system prompt be replaced.
Usage: python3 a6_cli_requests.py <ORIG_REQUEST_DIR> <OUT_JSONL>"""
import json, sys
RQ, OUT = sys.argv[1:3]
MODELS = [  # label, CLI, CLI model id (reasoning effort low throughout), developer, documented knowledge cutoff, source
    ('gemini-4-neon', 'agy', 'gemini-4-neon-low', 'Google', '2026-03-31', 'Google DeepMind model card'),
    ('gemini-4-hydrogen', 'agy', 'gemini-4-hydrogen-low', 'Google', '2026-03-31', 'Google DeepMind model card'),
    ('gpt-6.3-astra', 'codex', 'gpt-6.3-astra', 'OpenAI', '2026-05-18', 'OpenAI API model page'),
    ('gpt-6.2-sol', 'codex', 'gpt-6.2-sol', 'OpenAI', '2026-06-01', 'OpenAI API model page'),
    ('gpt-6.1-terra', 'codex', 'gpt-6.1-terra', 'OpenAI', '2026-06-01', 'OpenAI API model page'),
    ('gpt-6-luna', 'codex', 'gpt-6-luna', 'OpenAI', '2026-05-18', 'OpenAI API model page'),
    ('claude-opus-5-5-agy', 'agy', 'claude-opus-5-5-low', 'Anthropic', '2026-06-30', 'harness check (same model as API run)'),
    ('claude-sonnet-5-5-agy', 'agy', 'claude-sonnet-5-5-low', 'Anthropic', '2026-06-30', 'harness check (same model as API run)'),
]
src = {}
for f in ['req_gss_early.jsonl', 'req_gss_late.jsonl', 'req_monthly.jsonl']:
    for l in open(f'{RQ}/{f}'):
        r = json.loads(l)
        if r['rep'] != 1: continue
        key = ('gss', r['batch']) if r['task'] == 'gss' else ('mon', r['group'])
        src.setdefault(key, r)
out = []
for label, cli, cli_model, dev, cut, cut_src in MODELS:
    for (task, k), r in sorted(src.items()):
        rid = f"gss|{label}|b{k:02d}|r1" if task == 'gss' else f"mon|{label}|g{k}|r1"
        out.append(dict(id=rid, task=r['task'], model=label, cli=cli, cli_model=cli_model, developer=dev, documented_cutoff=cut, cutoff_source=cut_src,
                        rep=1, **({'batch': r['batch'], 'items': r['items']} if r['task'] == 'gss' else {'group': r['group'], 'series': r['series']}),
                        prompt=r['system'].strip() + '\n\n' + r['prompt']))
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r) + '\n')
print(len(out), 'requests for', len(MODELS), 'models')
