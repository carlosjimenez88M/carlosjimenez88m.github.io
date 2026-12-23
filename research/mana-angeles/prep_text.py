"""Split lyrics into stanzas and tokens (private cache in, private cache out)."""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; CACHE = ROOT / '.research-cache/mana-angeles'
L = json.loads((CACHE / 'lyrics.json').read_text())
TS = re.compile(r'^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$')
def tokens(s):
    s = s.lower().replace('’', "'")
    return re.findall(r"[a-záéíóúüñ]+", s)
rows = []
for key, r in L.items():
    synced = [TS.match(x) for x in (r['synced'] or '').splitlines()]
    times = [(int(m[1])*60+float(m[2]), m[3].strip()) for m in synced if m]
    # stanzas from plain lyrics (blank-line separated)
    stanzas = [s.strip() for s in re.split(r'\n\s*\n', r['plain'].strip()) if s.strip()]
    seen = {}
    ti = 0
    for i, st in enumerate(stanzas):
        lines = [x.strip() for x in st.splitlines() if x.strip()]
        # align first line to synced timestamp, scanning forward
        t0 = None
        for j in range(ti, len(times)):
            if times[j][1].lower() == lines[0].lower():
                t0 = times[j][0]; ti = j + 1; break
        norm = ' '.join(tokens(st))
        rep = seen.get(norm); seen.setdefault(norm, i)
        rows.append({'album': r['album'], 'n': r['n'], 'title': r['title'], 'stanza': i,
                     'start': t0, 'n_lines': len(lines), 'repeat_of': rep,
                     'tokens': tokens(st), 'text': st})
(CACHE / 'stanzas.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
import collections
for a in dict.fromkeys(x['album'] for x in rows):
    A = [x for x in rows if x['album'] == a]
    print(a, 'stanzas', len(A), 'unique', sum(x['repeat_of'] is None for x in A),
          'aligned', sum(x['start'] is not None for x in A), 'tokens', sum(len(x['tokens']) for x in A))
for t in dict.fromkeys((x['n'], x['title']) for x in rows if x['album'].startswith('¿')):
    A = [x for x in rows if x['album'].startswith('¿') and x['n'] == t[0]]
    print(f"  {t[0]:2d} {t[1][:24]:24s} st={len(A):2d} uniq={sum(x['repeat_of'] is None for x in A):2d} words={sum(len(x['tokens']) for x in A)}")
