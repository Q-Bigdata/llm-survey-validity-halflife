"""Resumable runner for the cross-developer replication: sends each request through the Antigravity CLI (agy) or the Codex CLI
(codex) in non-interactive mode, saves the full event stream of every attempt, and accepts a reply only if
  (1) the agent finished in a single turn with no tool call (any tool use is rejected, so no reply can draw on a web search or a shell),
  (2) the final message parses as JSON containing every requested item or series (same rule as elicit_runner.py), and
  (3) the CLI exited normally within the time limit.
Invalid replies are re-requested, up to four attempts in all. Each CLI call runs in a new empty working directory.
Usage: python3 a6_cli_runner.py <REQ_JSONL> <OUT_DIR> [n_agy_workers] [n_codex_workers] [model_filter]"""
import json, os, sys, time, subprocess, tempfile, threading, re
from concurrent.futures import ThreadPoolExecutor
REQ, OUT = sys.argv[1:3]
NA = int(sys.argv[3]) if len(sys.argv) > 3 else 3
NC = int(sys.argv[4]) if len(sys.argv) > 4 else 3
FILT = sys.argv[5] if len(sys.argv) > 5 else ''
AGY = os.path.expanduser('~/.local/bin/agy'); CODEX = 'codex'
MAX_ATT = 4; TIMEOUT = 900
os.makedirs(f'{OUT}/events', exist_ok=True)
LOG = f'{OUT}/raw_cli.jsonl'; lock = threading.Lock()

def parse_ok(r, text):
    try: js = json.loads(text[text.find('{'):text.rfind('}') + 1])
    except Exception: return False
    keys = r.get('items') or r.get('series') or []
    want = [k.upper() for k in keys] if r['task'] == 'gss' else keys
    got = {k.upper() if r['task'] == 'gss' else k for k in js}
    return all(k in got for k in want)

def run_agy(r, ev_path, wd):
    cmd = [AGY, '-p', r['prompt'], '--model', r['cli_model'], '--output-format', 'stream-json', '--sandbox', '--print-timeout', f'{TIMEOUT - 30}s']
    p = subprocess.run(cmd, cwd=wd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
    open(ev_path, 'w').write(p.stdout)
    ev = []
    for l in p.stdout.splitlines():
        try: ev.append(json.loads(l))
        except Exception: pass
    res = next((e['result'] for e in ev if e.get('event') == 'result' and isinstance(e.get('result'), dict)), {})
    steps = [e.get('step_update') or {} for e in ev if e.get('event') == 'step_update']
    step_types = sorted({str(s.get('step_type')) for s in steps})
    # only the prompt and the model's own reply (and, if present, its reasoning) are allowed; any other step is a tool or agent action
    other = [t for t in step_types if t not in ('user_input', 'agent_response', 'agent_thinking', 'thinking')]
    return dict(text=res.get('response', ''), status=res.get('status'), num_turns=res.get('num_turns'), usage=res.get('usage'),
                duration=res.get('duration_seconds'), step_types=step_types,
                tool_used=bool(other) or (res.get('num_turns') not in (None, 1)) or res.get('status') != 'SUCCESS',
                exit=p.returncode, stderr=p.stderr[-500:])

def run_codex(r, ev_path, wd):
    last = os.path.join(wd, 'last.txt')
    cmd = [CODEX, 'exec', '--json', '--ephemeral', '--skip-git-repo-check', '-m', r['cli_model'], '-s', 'read-only',
           '-c', 'model_reasoning_effort=low', '-c', 'web_search=disabled', '-o', last, r['prompt']]
    p = subprocess.run(cmd, cwd=wd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
    open(ev_path, 'w').write(p.stdout)
    ev = []
    for l in p.stdout.splitlines():
        try: ev.append(json.loads(l))
        except Exception: pass
    kinds = [((e.get('item') or {}).get('type')) for e in ev if e.get('type') in ('item.started', 'item.completed')]
    usage = next((e.get('usage') for e in ev if e.get('type') == 'turn.completed'), None)
    turns = sum(1 for e in ev if e.get('type') == 'turn.completed')
    text = open(last).read() if os.path.exists(last) else ''
    return dict(text=text, status='SUCCESS' if p.returncode == 0 else 'ERROR', num_turns=turns, usage=usage,
                tool_used=any(k not in (None, 'agent_message', 'reasoning') for k in kinds), item_kinds=sorted({k for k in kinds if k}),
                exit=p.returncode, stderr=p.stderr[-500:])

def attempt(r, k):
    ev_path = f"{OUT}/events/{r['id'].replace('|', '__')}__a{k}.jsonl"
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix='cli_') as wd:
        try:
            x = (run_agy if r['cli'] == 'agy' else run_codex)(r, ev_path, wd)
        except subprocess.TimeoutExpired:
            x = dict(text='', status='TIMEOUT', tool_used=False, exit=None)
    ok_json = parse_ok(r, x.get('text') or '')
    x.update(id=r['id'], model=r['model'], cli=r['cli'], cli_model=r['cli_model'], attempt=k, ts=t0, wall_seconds=round(time.time() - t0, 1),
             json_ok=ok_json, parse_ok=bool(ok_json and not x.get('tool_used') and x.get('exit') == 0))
    with lock:
        with open(LOG, 'a') as f: f.write(json.dumps(x) + '\n')
    return x['parse_ok']

def work(r):
    done = 0
    for k in range(1, MAX_ATT + 1):
        if attempt(r, k): return (r['id'], True, k)
        time.sleep(3)
    return (r['id'], False, MAX_ATT)

reqs = [json.loads(l) for l in open(REQ)]
reqs = [r for r in reqs if FILT in r['model']]
doneids = set()
if os.path.exists(LOG):
    for l in open(LOG):
        d = json.loads(l)
        if d.get('parse_ok'): doneids.add(d['id'])
todo = [r for r in reqs if r['id'] not in doneids]
print(f'{len(reqs)} requests, {len(reqs) - len(todo)} already valid, {len(todo)} to run', flush=True)
ea, ec = ThreadPoolExecutor(NA), ThreadPoolExecutor(NC)
futs = [(ea if r['cli'] == 'agy' else ec).submit(work, r) for r in todo]
n = 0
for f in futs:
    rid, ok, k = f.result(); n += 1
    print(f'[{n}/{len(todo)}] {rid} {"OK" if ok else "FAILED"} after {k} attempt(s)', flush=True)
print('DONE', flush=True)
