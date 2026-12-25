
"""Resumable elicitation runner. Usage inside a python kernel that has `host`:
    exec(open(RUNNER_PATH).read()); run(REQ_PATH, OUT_PATH)
Writes one JSON line per completed request to OUT_PATH (raw text, usage, stop_reason, attempt count, parse_ok).
Requests already present in OUT_PATH with parse_ok=True are skipped, so the call can be repeated after any interruption."""
import json, os, time
KEEP = ('prompt','model','max_tokens','thinking','system','temperature')
def _parse_ok(r, text):
    try:
        js = json.loads(text[text.find('{'):text.rfind('}')+1])
    except Exception:
        return False
    keys = r.get('items') or r.get('series') or []
    want = [k.upper() for k in keys] if r['task']=='gss' else keys
    got = {k.upper() if r['task']=='gss' else k for k in js}
    return all(k in got for k in want)
def run(req_path, out_path, chunk=48, conc=16, max_attempts=4):
    reqs = [json.loads(l) for l in open(req_path)]
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            d = json.loads(l)
            if d.get('parse_ok'): done[d['id']] = d
    todo = [r for r in reqs if r['id'] not in done]
    attempts = {r['id']: 0 for r in todo}
    print(f'{len(reqs)} requests, {len(done)} already done, {len(todo)} to run')
    while todo:
        nxt = []
        for i in range(0, len(todo), chunk):
            part = todo[i:i+chunk]
            try:
                res = host.llm([{k: r[k] for k in KEEP if k in r} for r in part], max_concurrency=conc)
            except RuntimeError as e:
                print('host.llm raised:', str(e)[:300]); print('STOPPING; rerun later to resume'); return False
            with open(out_path, 'a') as f:
                for r, x in zip(part, res):
                    attempts[r['id']] += 1
                    if 'error' in x:
                        rec = dict(id=r['id'], parse_ok=False, error=x['error'][:500], attempt=attempts[r['id']])
                    else:
                        ok = _parse_ok(r, x.get('text','')) and x.get('stop_reason') != 'max_tokens'
                        rec = dict(id=r['id'], parse_ok=ok, text=x.get('text',''), usage=x.get('usage'), stop_reason=x.get('stop_reason'), model_returned=x.get('model'), attempt=attempts[r['id']], ts=time.time())
                    f.write(json.dumps(rec) + '\n')
                    if not rec['parse_ok'] and attempts[r['id']] < max_attempts: nxt.append(r)
            print(f'chunk {i//chunk}: {sum(1 for r in part if r not in nxt)} ok-or-final / {len(part)}')
        todo = nxt
        if todo: print('retrying', len(todo)); time.sleep(5)
    # summary
    final = {}
    for l in open(out_path):
        d = json.loads(l); 
        if d.get('parse_ok') or d['id'] not in final: final[d['id']] = d
    nok = sum(1 for d in final.values() if d.get('parse_ok'))
    print(f'FINAL: {nok}/{len(reqs)} parsed OK; failures: {[k for k,d in final.items() if not d.get("parse_ok")][:20]}')
    return True
