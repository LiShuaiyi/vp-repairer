import json, sys
from collections import Counter, defaultdict
f = sys.argv[1]
L = [json.loads(l) for l in open(f)]
cases = {(d['scenario'], d['ego_id']) for d in L}
print('lines', len(L), 'cases', len(cases))
# original violation pattern per case
pat = {}
for d in L:
    k = (d['scenario'], d['ego_id'])
    pat[k] = tuple(sorted(r for r, v in d['orig'].items() if 'error' not in v and v.get('orig_fv') is not None))
print('orig violated-rule sets:', Counter(pat.values()).most_common())
err = Counter(r+':'+v['error'][:60] for d in L for r, v in d['orig'].items() if 'error' in v)
print('orig eval errors:', err.most_common(6))
print('status by target:', Counter((d.get('target'), d.get('status')) for d in L).most_common())
st0 = Counter((d.get('target'), d['orig'][d['target']].get('orig_fv') == 0) for d in L if d.get('target') and 'error' not in d['orig'].get(d['target'], {'error':1}))
sec = Counter((d['target'], tuple(d['secondary'])) for d in L if d.get('status') == 'ok')
print('secondary by target:', sec.most_common())
fix = Counter((d['target'], tuple(d['collateral_fix'])) for d in L if d.get('status') == 'ok')
print('collateral fixes:', fix.most_common())
mism = [(d['scenario'], d['ego_id'], d['target']) for d in L if d.get('status') == 'ok' and not d.get('target_fixed_by_remonitor')]
print('target not fixed under re-monitor:', len(mism), mism[:5])
md = defaultdict(list)
for d in L:
    if d.get('status') == 'ok':
        for r, v in d['margin_drop'].items():
            md[(d['target'], r)].append(v)
for k, v in sorted(md.items()):
    v = sorted(v)
    print('margin delta', k, 'n', len(v), 'min %.4f med %.4f max %.4f' % (v[0], v[len(v)//2], v[-1]), 'n_decreased', sum(x < -1e-9 for x in v))
print('examples of secondary:')
for d in L:
    if d.get('status') == 'ok' and d['secondary']:
        print('  ', d['scenario'], d['ego_id'], 'target', d['target'], 'mode', d.get('mode'), 'sec', d['secondary'],
              {r: (d['orig'][r].get('orig_fv'), d['after'][r].get('rep_fv'), round(d['orig'][r].get('orig_min') or 0, 4), round(d['after'][r].get('rep_min') or 0, 4)) for r in d['secondary']})
w = sorted(d['total_wall'] for d in L)
print('total wall per case median %.1f max %.1f' % (w[len(w)//2], w[-1]))
