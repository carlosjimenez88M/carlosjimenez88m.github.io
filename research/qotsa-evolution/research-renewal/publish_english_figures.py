"""Render the English figures for the published essay into static/img/qotsa-evolution/.

Uses the same data and layout code as the Spanish figures, switching the language
mode of arc_development_figures (shared by trajectory_figures) and drawing an
English version of the paired-endpoint figure. No API calls.

  .research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/publish_english_figures.py
"""
from pathlib import Path
import json

import arc_development_figures as base
import trajectory_figures as traj
import context_variance as stats
import renewal_figures as v

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'static/img/qotsa-evolution'

RELATIONS_EN = {
    'CP01': ('Revaluation by overlap', 'Blocked access → drowning plus blocked access'),
    'CP02': ('A figurative relation changes', 'Distant passing → collision; both can coexist'),
    'CP03': ('Two fortresses, two functions', 'Your defense → my refuge if yours falls'),
    'CP04': ('A list that persists', 'List → list'),
    'CP05': ('Command and refusal persist', 'Command and refusal → command and refusal'),
    'CP06': ('A promise that persists', 'Commitment → renewed commitment'),
}
CASE_COLORS = (v.BLUE, v.RUST, v.TEAL, '#969c9c', '#68757a', '#413f59')


def number(value, places=3):
    return f'{value:.{places}f}'.replace('-', '−')


def endpoint_panel(ops, x, y, width, name, relation, rows, color):
    v.box(ops, x, y, width, 206)
    v.text(ops, x + 13, y + 12, name, width - 25, font=15, weight='bold')
    v.text(ops, x + 13, y + 36, relation[0], width - 25, font=10.5, color=v.INK, weight='bold')
    v.text(ops, x + 13, y + 53, relation[1], width - 25, font=10, color=v.MUTED)
    left, right = x + 45, x + width - 75

    def px(m):
        return left + (m + .20) / .33 * (right - left)

    for tick in (-.20, -.10, 0., .10):
        xx = px(tick)
        v.line(ops, xx, y + 91, xx, y + 166, color=v.INK if tick == 0 else v.GRID, dashed=tick == 0)
        v.text(ops, xx - 13, y + 174, number(tick, 1), 30, font=9, color=v.MUTED)
    v.text(ops, x + width - 63, y + 78, 'Δm', 38, font=9.5, weight='bold', color=v.MUTED)
    for index, (window, row) in enumerate(zip(stats.WINDOWS, rows)):
        yy = y + 102 + index * 25
        early, late = px(row['early_margin']), px(row['late_margin'])
        v.text(ops, x + 12, yy - 6, f'{window} ln', 31, font=9.5, color=v.MUTED)
        v.line(ops, early, yy, late, yy, color=color, width=2)
        v.dot(ops, early, yy, color, radius=4.7, filled=False)
        v.dot(ops, late, yy, color, radius=3.2)
        d = number(row['delta_margin'])
        if row['delta_margin'] > 0:
            d = '+' + d
        v.text(ops, x + width - 63, yy - 6, d, 54, font=10, weight='bold', color=v.INK)


def endpoints(groups, mobile):
    width, pad = (386, 16) if mobile else (1120, 26)
    body = width - 2 * pad
    ops = []
    title = 'What changes between the two passages of each song'
    y = v.text(ops, pad, 20, title, body, font=22 if mobile else 30, weight='bold', gap=10)
    y = v.text(ops, pad, y, 'OpenAI large · wording I. Hollow circle = early passage. Filled dot = late passage. '
               'Left of zero the margin favors the song’s profile A; right of zero, profile B.',
               body, font=12 if mobile else 15, color=v.MUTED, gap=18)
    y = v.text(ops, pad, y, 'Δm is the late margin minus the early one. A filled dot inside a circle means the same margin.',
               body, font=11.5 if mobile else 13, color=v.MUTED, gap=15)
    columns = 1 if mobile else 3
    pw = (body - (columns - 1) * 12) / columns
    for index, (case_id, (name, _)) in enumerate(stats.CASES.items()):
        r, c = divmod(index, columns)
        values = [groups['large', 'A', w]['cases'][index] for w in stats.WINDOWS]
        assert all(x['case_id'] == case_id for x in values)
        endpoint_panel(ops, pad + c * (pw + 12), y + r * 219, pw, name, RELATIONS_EN[case_id], values, CASE_COLORS[index])
    y += (len(stats.CASES) // columns) * 219
    y = v.text(ops, pad, y, 'Lines join two observations. The windows re-measure the same anchors. In the three '
               'persistence cases, the one-line text is identical in both passages; so is the three-line text in '
               'Feel Good Hit… and Sick, Sick, Sick.', body, font=11.5 if mobile else 13, color=v.MUTED, gap=15)
    v.save(ops, width, y, 'arc-endpoints' + ('-mobile' if mobile else ''), title,
           'Early and late margins in the six frozen cases.', mobile=mobile)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base.LANG = 'en'
    base.OUT = OUT
    for mobile in (False, True):
        base.form_by_album(mobile)
        base.arcs_by_album(mobile)
        base.arc_swimlane(mobile)
        base.mechanism_shift(mobile)
        traj.topics_timeline(mobile)
        traj.novelty_profile(mobile)
        traj.trajectory_pca(mobile)
        traj.catalogue_centroids(mobile)
        traj.dimension_check(mobile)
    v.OUT = OUT
    v.QA = Path('/private/tmp/qotsa-english-figures-qa')
    groups = stats.summarize(json.loads(stats.SOURCE.read_text())['rows'])
    for mobile in (False, True):
        endpoints(groups, mobile)
    print('English figures in', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
