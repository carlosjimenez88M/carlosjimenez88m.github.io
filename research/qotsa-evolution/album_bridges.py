"""Find cross-album reading candidates in existing, separate embedding spaces.

Post-hoc exploration, not an independent evaluation or a measure of agreement
between propositions. No provider calls, lyrics, or cross-provider vector means.
"""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent


def main():
    geometry = json.loads((HERE / 'results/geometry.json').read_text())
    songs = {s['song_id']: s for s in json.loads((HERE / 'results/songs.json').read_text())}
    ids = geometry['song_ids']
    models = [m for m in geometry['models']
              if m['view'] == 'full' and m['dimensions'] == 1024
              and m['short'] in ('small', 'large', 'e5')]
    assert len(models) == 3
    transitions = []
    for left, right in zip(geometry['albums'], geometry['albums'][1:]):
        li = [i for i, sid in enumerate(ids) if songs[sid]['album_id'] == left['album_id']]
        ri = [i for i, sid in enumerate(ids) if songs[sid]['album_id'] == right['album_id']]
        measurements = []
        for m in models:
            sims = np.asarray(m['song_similarity_matrix'])[np.ix_(li, ri)]
            a_to_b = rankdata(-sims, method='min', axis=1)
            b_to_a = rankdata(-sims, method='min', axis=0)
            measurements.append((m['short'], sims, a_to_b, b_to_a))
        pairs = []
        for a, ai in enumerate(li):
            for b, bi in enumerate(ri):
                readings = [{'encoder': name, 'cosine': float(sim[a, b]),
                             'left_to_right_rank': int(ab[a, b]),
                             'right_to_left_rank': int(ba[a, b])}
                            for name, sim, ab, ba in measurements]
                score = float(np.mean([(.5 / r['left_to_right_rank'] + .5 / r['right_to_left_rank'])
                                       for r in readings]))
                pairs.append({'left_id': ids[ai], 'left_title': songs[ids[ai]]['title'],
                              'right_id': ids[bi], 'right_title': songs[ids[bi]]['title'],
                              'mean_symmetric_reciprocal_rank': score,
                              'mutual_top3_encoder_count': sum(r['left_to_right_rank'] <= 3
                                                              and r['right_to_left_rank'] <= 3
                                                              for r in readings),
                              'ranks': readings})
        pairs.sort(key=lambda p: (-p['mean_symmetric_reciprocal_rank'], p['left_id'], p['right_id']))
        transitions.append({'from': left, 'to': right, 'candidate_pairs': len(pairs),
                            'top_six': pairs[:6], 'all_pairs': pairs})
    output = {'purpose': 'Post-hoc cross-album reading candidates; not interpretation or a maturity measure.',
              'input': '88 complete lyrics; separate small, large and E5 1024-dimensional spaces.',
              'ranking': 'Mean symmetric reciprocal rank across three encoders; ranks restricted to each adjacent album pair.',
              'caution': 'Every album has a nearest neighbour even if it is not meaningfully similar. Concordant proximity does not establish compatible positions or a shared narrator.',
              'transitions': transitions}
    (HERE / 'results/album-bridges.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    for t in transitions:
        print(f"{t['from']['year']} → {t['to']['year']}")
        for p in t['top_six'][:3]:
            ranks = ', '.join(f"{r['encoder']} {r['left_to_right_rank']}/{r['right_to_left_rank']}" for r in p['ranks'])
            print(f"  {p['left_title']} → {p['right_title']} [{ranks}]")


if __name__ == '__main__':
    main()
