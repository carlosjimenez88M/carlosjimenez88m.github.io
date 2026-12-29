"""Exact descriptive geometry from the previously frozen, cached context vectors.

No provider calls; no lyric text exported. This is a post-hoc explanatory
re-expression of existing measurements, not a new preregistered experiment.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / '.research-cache/qotsa-evolution/context-probe'
DESIGN = 'f2927c2a8c56'


def unit(x):
    n = np.linalg.norm(x)
    if n < 1e-12:
        raise ValueError('Degenerate vector or axis')
    return x / n


def dot(a, b):
    # Elementwise reduction avoids spurious Accelerate/BLAS warnings on some ARM builds.
    return float(np.sum(a*b))


def cosine(a, b):
    return float(np.clip(dot(unit(a), unit(b)), -1, 1))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    data = json.loads((CACHE / 'inputs.json').read_text())
    records = {r['input_id']: r for r in data['records']}
    encoders = ['small', 'large', 'e5', 'tfidf_unigram', 'tfidf']
    result = {
        'schema': 'qotsa-exact-profile-plane-1',
        'analysis_status': 'posthoc_explanatory_geometry_of_previously_frozen_vectors',
        'input_hashes': {'inputs.json': sha(CACHE / 'inputs.json')},
        'formulas': {
            's': '(A+B)/||A+B||',
            'd': '(B-A)/||B-A||',
            'x': 'dot(unit(window),s)',
            'y': 'dot(unit(window),d)',
            'margin': 'cos(window,B)-cos(window,A) = ||B-A||*y',
            'residual_norm': 'sqrt(max(0,1-x*x-y*y))',
            'cosA': '(||A+B||*x-||B-A||*y)/2',
            'cosB': '(||A+B||*x+||B-A||*y)/2',
            'displacement_plane_fraction': '(dx*dx+dy*dy)/||late-early||^2',
        },
        'interpretation_limits': [
            'The two axes are constructed from descriptions, not native dimensions or decoded internal semantic variables.',
            'The sum axis is algebraic; its label is not a claim that it captures a common literary theme.',
            'Residual norm is omitted geometry, not missing meaning, noise or unexplained semantic variance.',
            'Different encoders and case/prototype bases define separate spaces; positions are not mutually aligned.',
            'The projection is exact for reconstructing the two affinities, not for all distances between windows.',
            'Context windows differ in words, length and repetition. Geometric change does not isolate narrative reasoning.',
            'Directions and counterprofiles were operational hypotheses, not mutually exclusive literary truths.',
        ],
        'bases': [], 'points': [], 'paired_displacements': [],
        'wording_direction_comparisons': [],
    }
    max_error = 0.0
    for enc in encoders:
        path = CACHE / f'{enc}-{DESIGN}.npz'
        result['input_hashes'][path.name] = sha(path)
        z = np.load(path)['vectors'].astype(float)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        for case in [f'CP{i:02}' for i in range(1, 7)]:
            directions = {}
            for st in ['A', 'B']:
                a = z[records[f'{case}.proto.set{st}.fnA']['vector_index']]
                b = z[records[f'{case}.proto.set{st}.fnB']['vector_index']]
                sum_norm = float(np.linalg.norm(a+b))
                difference_norm = float(np.linalg.norm(b-a))
                s, d = unit(a+b), unit(b-a)
                directions[st] = d
                assert abs(dot(s,d)) < 1e-10
                base = {'encoder': enc, 'case_id': case, 'prototype_set': st,
                        'prototype_cosine': cosine(a,b),
                        'prototype_angle_degrees': math.degrees(math.acos(cosine(a,b))),
                        'sum_norm': sum_norm, 'difference_norm': difference_norm,
                        'orthogonality_dot': float(dot(s,d))}
                result['bases'].append(base)
                for window in [1,3,6]:
                    xy, vectors = {}, {}
                    for position in ['early','late']:
                        record=records[f'{case}.{position}.w{window}']
                        v=z[record['vector_index']]
                        x,y=float(dot(v,s)),float(dot(v,d))
                        cos_a,cos_b=float(dot(v,a)),float(dot(v,b))
                        reconstructed_a=(sum_norm*x-difference_norm*y)/2
                        reconstructed_b=(sum_norm*x+difference_norm*y)/2
                        error=max(abs(cos_a-reconstructed_a),abs(cos_b-reconstructed_b))
                        max_error=max(max_error,error)
                        assert error<1e-10
                        result['points'].append({
                            'encoder':enc,'case_id':case,'prototype_set':st,
                            'input_id':record['input_id'],'position':position,'window':window,
                            'word_count':record['word_count'],'source_line_ids':record['line_ids'],
                            'sum_axis_coordinate':x,'contrast_axis_coordinate':y,
                            'residual_norm':math.sqrt(max(0.,1-x*x-y*y)),
                            'squared_norm_in_plane':x*x+y*y,
                            'cos_A':cos_a,'cos_B':cos_b,'margin_B_minus_A':cos_b-cos_a,
                        })
                        xy[position]=np.array([x,y]); vectors[position]=v
                    delta=vectors['late']-vectors['early']
                    delta_xy=xy['late']-xy['early']
                    total=float(dot(delta,delta))
                    captured=float(dot(delta_xy,delta_xy))
                    assert captured<=total+1e-10
                    result['paired_displacements'].append({
                        'encoder':enc,'case_id':case,'prototype_set':st,'window':window,
                        'early_late_cosine':cosine(vectors['early'],vectors['late']),
                        'chord_distance_full':math.sqrt(total),
                        'chord_distance_in_plane':math.sqrt(captured),
                        'sum_coordinate_change':float(delta_xy[0]),
                        'contrast_coordinate_change':float(delta_xy[1]),
                        'squared_displacement_fraction_in_plane':captured/total if total>1e-12 else None,
                        'squared_displacement_fraction_along_contrast':float(delta_xy[1]**2)/total if total>1e-12 else None,
                    })
            agreement=cosine(directions['A'],directions['B'])
            result['wording_direction_comparisons'].append({
                'encoder':enc,'case_id':case,'contrast_direction_cosine':agreement,
                'contrast_direction_angle_degrees':math.degrees(math.acos(agreement)),
            })
    result['validation']={
        'bases':len(result['bases']),'points':len(result['points']),
        'paired_displacements':len(result['paired_displacements']),
        'wording_direction_comparisons':len(result['wording_direction_comparisons']),
        'max_affinity_reconstruction_error':max_error,
        'api_calls':0,'lyric_text_exported':False,
    }
    (HERE/'narrative-nlp-geometry.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['validation']))


if __name__=='__main__':
    main()
