import json

import runpy

import sys

from pathlib import Path

import numpy as np

import polars as pl

from scipy.stats import norm

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

old = runpy.run_path(str(ROOT / '97_Q04_story_strengthening.py'))

q, st = old['q'], old['st']

def counts(frame):
    return {'n': frame.height, 'deaths': int(frame['hospital_death'].sum())}

def difference(probability, gradient, cov):
    se = np.sqrt(gradient @ cov @ gradient)
    assert np.isfinite(se) and se > 0
    return {'estimate': probability, 'CI95': [probability - 1.96*se, probability + 1.96*se],
            'p': float(2 * norm.sf(abs(probability/se)))}

def comparison(sample, db, group_name):
    x, names, _ = q.design(sample, True)
    group = sample[group_name].to_numpy().astype(float)
    assert set(group) == {0, 1}
    if np.linalg.matrix_rank(np.column_stack([x, group])) > x.shape[1]:
        x = np.column_stack([x, group])
        names = names + [group_name]
    x = np.column_stack([x, group * sample[st.MEAN].to_numpy()])
    names = names + ['history_by_group']
    info, beta, cov = old['fit'](sample, x, names, db, group_name)
    assert info['qualified_for_bounded_interpretation']
    j, k = names.index(st.MEAN), names.index('history_by_group')
    info['interaction'] = old['wald'](beta, cov, [k])
    info['strata'] = []
    contrasts = []
    for level in (0, 1):
        mask = group == level
        selected = sample.filter(pl.col(group_name) == level)
        g = np.zeros(len(beta))
        g[j], g[k] = 1, level
        result = {**counts(selected), 'level': level, 'OR': old['contrast'](beta, cov, g)}
        if group_name == 'max_eye_motor':
            # Marginalize separately over the actual covariate distribution of each stratum.
            design = old['fix_current'](x[mask], names, old['current_info'](sample), 17.)
            risks = []
            for history in (15., 20.):
                observed = selected.filter(
                    (pl.col('rr_late') - 17).abs() <= 0.5,
                    (pl.col(st.MEAN)*5 - history).abs() <= 1)
                assert observed.height > 0
                design[:, j] = history/5
                design[:, k] = level*history/5
                risk, derivative = old['risk'](design, beta, cov)
                result[f'history_{int(history)}'] = {**risk, 'local_support_n': observed.height}
                risks.append((risk['probability'], derivative))
            rd, grad = risks[1][0]-risks[0][0], risks[1][1]-risks[0][1]
            result['risk_difference'] = difference(rd, grad, cov)
            contrasts.append((rd, grad))
        info['strata'].append(result)
    if contrasts:
        info['difference_of_differences'] = difference(
            contrasts[1][0]-contrasts[0][0], contrasts[1][1]-contrasts[0][1], cov)
    return info
