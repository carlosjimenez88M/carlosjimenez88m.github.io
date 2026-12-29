"""Album timeline of broad themes (topics) and subtopics, from frozen readings.

Topics: the eight researcher-defined themes of the first catalogue reading
(annotation-rubric.json, fixed before the catalogue readings).
Subtopics: the six themes of the later, exploratory subtopic rubric.
Both were read by the same two models (gpt-5.4-mini, claude-haiku-4-5).

Each subtopic is attached to the topic it co-occurs with most, measured as lift
P(topic | subtopic) / P(topic) within the same reader and song, pooled over the
two readers. That nesting is data-derived and descriptive, not a taxonomy.
No API calls, no lyric text.
"""
from pathlib import Path
import collections
import json

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / 'topics-timeline.json'
YEARS = [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]
READERS = {'openai': 'Mini', 'anthropic': 'Haiku'}
TOPIC_ES = {
    'attachment_desire': 'Deseo y apego', 'loss_separation': 'Pérdida y separación',
    'agency_control': 'Poder y control', 'escape_intoxication': 'Evasión y alteración',
    'identity_performance': 'Identidad y máscara', 'mortality_time': 'Muerte y tiempo',
    'social_alienation': 'Alienación social', 'material_exchange': 'Intercambio material'}
SUB_ES = {'ST01': 'Retención del vínculo', 'ST02': 'Amparo ofrecido', 'ST03': 'Rastros del vínculo',
          'ST04': 'Credibilidad y promesa', 'ST05': 'El yo como precio', 'ST06': 'Remedio'}


def main():
    manifest = {t['song_id']: t for t in json.loads((BASE / 'corpus-manifest.json').read_text()) if not t['is_instrumental']}
    topics = collections.defaultdict(dict)
    for row in json.loads((BASE / 'results/readings.json').read_text())['rows']:
        if row['song_id'] in manifest and isinstance(row['parsed'], dict):
            topics[row['song_id']][row['provider']] = {t['label'] for t in row['parsed']['themes']}
    subs = collections.defaultdict(dict)
    for row in json.loads((BASE / 'results/subtopic-readings.json').read_text())['rows']:
        if row['song_id'] in manifest and isinstance(row['parsed'], dict):
            subs[row['song_id']][row['provider']] = {s['id'] for s in row['parsed']['subtopics'] if s['status'] == 'present'}
    songs = sorted(manifest, key=lambda k: (manifest[k]['year'], manifest[k]['position']))
    assert all(len(topics[s]) == 2 and len(subs[s]) == 2 for s in songs)

    def series(get, key):
        out = []
        for y in YEARS:
            ids = [s for s in songs if manifest[s]['year'] == y]
            m = [key in get(s, 'openai') for s in ids]
            h = [key in get(s, 'anthropic') for s in ids]
            out.append({'year': y, 'n': len(ids), 'Mini': sum(m), 'Haiku': sum(h),
                        'both': sum(a and b for a, b in zip(m, h)), 'either': sum(a or b for a, b in zip(m, h))})
        return out

    tget = lambda s, p: topics[s][p]
    sget = lambda s, p: subs[s][p]
    topic_rows = {k: {'label_es': v, 'series': series(tget, k)} for k, v in TOPIC_ES.items()}
    sub_rows = {k: {'label_es': v, 'series': series(sget, k)} for k, v in SUB_ES.items()}

    # Data-derived nesting: lift of each topic given each subtopic, same reader and song.
    lifts = {}
    for st in SUB_ES:
        n_sub = collections.Counter()
        n_both = collections.Counter()
        n_topic = collections.Counter()
        total = 0
        for s in songs:
            for p in READERS:
                total += 1
                for t in TOPIC_ES:
                    n_topic[t] += t in topics[s][p]
                if st in subs[s][p]:
                    n_sub[st] += 1
                    for t in TOPIC_ES:
                        n_both[t] += t in topics[s][p]
        lift = {t: round((n_both[t] / n_sub[st]) / (n_topic[t] / total), 3) if n_sub[st] and n_topic[t] else None
                for t in TOPIC_ES}
        best = max((t for t in lift if lift[t] is not None and n_both[t] >= 5), key=lambda t: lift[t])
        lifts[st] = {'lift': lift, 'parent': best, 'parent_es': TOPIC_ES[best], 'co_labels': n_both[best]}

    OUT.write_text(json.dumps({
        'schema': 'qotsa-topics-timeline-v1',
        'topics_rubric': 'annotation-rubric.json (fixed before catalogue readings)',
        'subtopics_rubric': 'subtopic-rubric.json (exploratory, after corpus exploration)',
        'readers': {'Mini': 'gpt-5.4-mini', 'Haiku': 'claude-haiku-4-5-20251001'},
        'nesting_rule': 'Parent = topic with highest lift given the subtopic, requiring at least five co-labels, pooled over readers.',
        'topics': topic_rows, 'subtopics': sub_rows, 'nesting': lifts}, ensure_ascii=False, indent=1))
    for st, v in lifts.items():
        print(st, SUB_ES[st], '->', v['parent_es'], v['lift'][v['parent']], v['co_labels'])
    for k, v in topic_rows.items():
        print(v['label_es'].ljust(24), [f"{x['both']}-{x['either']}/{x['n']}" for x in v['series']])


if __name__ == '__main__':
    main()
