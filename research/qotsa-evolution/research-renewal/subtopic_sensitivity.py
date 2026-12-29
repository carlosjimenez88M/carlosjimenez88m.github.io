#!/usr/bin/env python3
"""Recheck album contrasts and pair overlap against frozen reading labels."""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

from subtopics_exploration import LABELS, PROVIDERS, cooccurrence, load_data

OUT = Path(__file__).with_name('subtopic-sensitivity.json')
POLICIES = {
    'present_only': frozenset({'present'}),
    'present_or_ambiguous': frozenset({'present', 'ambiguous'}),
}


def accepted(songs, provider, topic, statuses):
    return {
        song['id']
        for song in songs
        if song['readers'][provider][topic]['status'] in statuses
    }


def review():
    songs, _ = load_data()
    albums = {
        year: [song for song in songs if song['year'] == year]
        for year in sorted({song['year'] for song in songs})
    }
    label_sensitivity = {}
    for topic in LABELS:
        label_sensitivity[topic] = {}
        for year, album in albums.items():
            policies = {}
            for name, statuses in POLICIES.items():
                mini, haiku = (
                    accepted(album, provider, topic, statuses)
                    for provider in PROVIDERS
                )
                policies[name] = {
                    'openai': len(mini),
                    'anthropic': len(haiku),
                    'both': len(mini & haiku),
                    'either': len(mini | haiku),
                }
            label_sensitivity[topic][year] = {'n': len(album), **policies}

    existing_pairs = cooccurrence(songs)
    pair_sensitivity = {}
    for left, right in combinations(LABELS, 2):
        key = f'{left}:{right}'
        pair_sensitivity[key] = {}
        for provider in PROVIDERS:
            per_album = {}
            expected = Fraction(0)
            for year, album in albums.items():
                a, b = (
                    accepted(album, provider, topic, POLICIES['present_only'])
                    for topic in (left, right)
                )
                joint = len(a & b)
                reference = Fraction(len(a) * len(b), len(album))
                expected += reference
                per_album[year] = {
                    'n': len(album),
                    'left': len(a),
                    'right': len(b),
                    'both': joint,
                    'expected_both': float(reference),
                }
            observed = sum(row['both'] for row in per_album.values())
            pooled = existing_pairs[key][provider]
            if observed != pooled['both']:
                raise ValueError(f'Album overlaps do not sum to pooled overlap for {key}/{provider}')
            pair_sensitivity[key][provider] = {
                'observed_both': observed,
                'expected_both_pooled': pooled['independent_expected_both'],
                'expected_both_given_album': float(expected),
                'by_album': per_album,
            }

    return {
        'schema': 'qotsa-subtopic-sensitivity-v1',
        'songs': len(songs),
        'ambiguity_policy': (
            'Each policy applies the same accepted statuses to both readers. '
            'Intersection and union describe their observed agreement.'
        ),
        'cooccurrence_reference': (
            'Sum over albums of the product of the two positive label counts '
            'divided by the album song count, separately for each reader. '
            'This is a descriptive expected overlap, without a significance test.'
        ),
        'labels_by_album': label_sensitivity,
        'pairs': pair_sensitivity,
    }


if __name__ == '__main__':
    OUT.write_text(json.dumps(review(), ensure_ascii=False, indent=2) + '\n')
