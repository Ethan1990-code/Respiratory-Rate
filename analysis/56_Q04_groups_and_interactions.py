import hashlib

import json

import platform

import sys

import time

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels

import statsmodels.api as sm

from scipy.special import expit

from scipy.stats import chi2, norm

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('stability', ROOT / '41_Q04_current_stability.py')

st = module_from_spec(spec)

spec.loader.exec_module(st)

screen, comp = st.screen, st.comp

CUTS = np.asarray([15.713598901098901, 17.3125, 19.11111111111111])

def groups(values):
    return np.searchsorted(CUTS, values, side='left') + 1

def profile(d):
    values = d[st.MEAN].to_numpy()*5
    codes = groups(values)
    result = []
    for k in range(1, 5):
        sub = d.filter(pl.Series(codes == k))
        v = values[codes == k]
        result.append({'group': 'Q'+str(k), 'n': sub.height,
                       'deaths': int(sub['hospital_death'].sum()),
                       'crude_death_fraction': float(sub['hospital_death'].mean()),
                       'RR_mean': float(v.mean()), 'RR_sd': float(v.std(ddof=1)),
                       'RR_min_median_max': np.quantile(v, [0, .5, 1]).tolist(),
                       'current_RR_median': float(sub['rr_late'].median()),
                       'severity_mean': float(sub['admission_severity'].mean())})
    return result

def fit(d, x, names, db, label):
    y = d['hospital_death'].to_numpy().astype(float)
    info = {'id': label, 'n': d.height, 'deaths': int(y.sum()),
            'people': d['patient_cluster'].n_unique(),
            'hospitals': d['hospital_cluster'].n_unique(), 'parameters': names,
            'rank': int(np.linalg.matrix_rank(x))}
    if info['rank'] != x.shape[1]:
        return {**info, 'status': 'not_estimable_rank'}, None, None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = sm.GLM(y, x, family=sm.families.Binomial()).fit(maxiter=100)
    info.update(converged=bool(model.converged),
                warning_classes=sorted(set(type(w.message).__name__ for w in caught)))
    if not model.converged:
        return {**info, 'status': 'not_estimable_convergence'}, None, None
    people = np.unique(d['patient_cluster'].to_numpy(), return_inverse=True)[1]
    hospitals = np.unique(d['hospital_cluster'].to_numpy(), return_inverse=True)[1]
    cov = cov_cluster_2groups(model, hospitals, people)[0] if db == 'eicu' else cov_cluster(model, people)
    return {**info, 'status': 'estimated'}, model.params, cov

def contrast(beta, cov, vector):
    b = float(vector @ beta)
    var = float(vector @ cov @ vector)
    if not np.isfinite(var) or var <= 0:
        return {'status': 'not_estimable_robust_variance'}
    se = float(np.sqrt(var))
    return {'status': 'estimated', 'beta': b, 'robust_se': se,
            'OR': float(np.exp(b)), 'CI95': np.exp(b+np.array([-1, 1])*1.96*se).tolist(),
            'p': float(2*norm.sf(abs(b/se)))}

def categorical(d, adjustment, scores, db, cohort, form):
    x, names = st.design(d, 'observed_stable_flexible')
    keep = [i for i, n in enumerate(names) if n != st.MEAN and n not in adjustment['omit']]
    x, names = x[:, keep], [names[i] for i in keep]
    codes = groups(d[st.MEAN].to_numpy()*5)
    descriptives = profile(d)
    info = {'id': cohort+'__'+adjustment['id']+'__'+form, 'cohort': cohort,
            'adjustment': adjustment['id'], 'form': form, 'groups': descriptives}
    if any(min(p['deaths'], p['n']-p['deaths']) < 20 for p in descriptives):
        return {**info, 'status': 'insufficient_group_events'}, None
    if form == 'categorical':
        x = np.column_stack([x]+[(codes == k).astype(float) for k in [2, 3, 4]])
        names += ['Q2_vs_Q1', 'Q3_vs_Q1', 'Q4_vs_Q1']
    else:
        x = np.column_stack([x, np.asarray(scores)[codes-1]/5])
        names += ['group_median_RR_per5']
    estimate, beta, cov = fit(d, x, names, db, info['id'])
    info.update(estimate)
    if beta is None:
        return info, None
    if form == 'categorical':
        indices = [names.index('Q'+str(k)+'_vs_Q1') for k in [2, 3, 4]]
        info['comparisons'] = []
        for k, j in zip([2, 3, 4], indices):
            v = np.zeros(len(beta)); v[j] = 1
            info['comparisons'].append({'comparison': 'Q'+str(k)+'_vs_Q1', **contrast(beta, cov, v)})
        block = cov[np.ix_(indices, indices)]
        if np.linalg.eigvalsh(block).min() > 0:
            w = float(beta[indices] @ np.linalg.solve(block, beta[indices]))
            info['overall_wald'] = {'status': 'estimated', 'df': 3, 'statistic': w,
                                    'p': float(chi2.sf(w, 3))}
        else:
            info['overall_wald'] = {'status': 'not_estimable_robust_covariance'}
        risks, grads = [], []
        for k in [1, 2, 3, 4]:
            xx = x.copy(); xx[:, indices] = 0
            if k > 1:
                xx[:, indices[k-2]] = 1
            p = expit(xx @ beta)
            mean = float(p.mean())
            g = np.mean((p*(1-p))[:, None]*xx, axis=0)
            variance = float(g @ cov @ g)
            assert variance >= 0 and np.isfinite(variance)
            se = np.sqrt(variance)/(mean*(1-mean))
            risks.append({'group': 'Q'+str(k), 'probability': mean,
                          'CI95': expit(np.log(mean/(1-mean))+np.array([-1, 1])*1.96*se).tolist()})
            grads.append(g)
        diff = risks[3]['probability']-risks[0]['probability']
        grad = grads[3]-grads[0]; variance = float(grad @ cov @ grad)
        assert variance >= 0 and np.isfinite(variance)
        info['standardized_risks'] = {'groups': risks,
            'Q4_minus_Q1': {'risk_difference': diff, 'CI95': (diff+np.array([-1, 1])*1.96*np.sqrt(variance)).tolist()},
            'meaning': 'model_standardized_association_not_causal_or_intervention; no_independent_validation'}
        return info, info.get('overall_wald')
    v = np.zeros(len(beta)); v[-1] = 1
    info['trend'] = contrast(beta, cov, v)
    return info, info['trend']

def interaction(d, subgroup, db):
    x, names = st.design(d, 'observed_stable_flexible')
    flag = {'age65': (d['age'].to_numpy() >= 65), 'sex': d['male'].to_numpy() == 1,
            'mv_record': d['mv_recorded'].to_numpy() == 1,
            'observed_stability': (d['late_min'].to_numpy() >= 12) & (d['late_max'].to_numpy() <= 20)}[subgroup['id']]
    levels = []
    for value in [0, 1]:
        sub = d.filter(pl.Series(flag == value))
        levels.append({'level': value, 'n': sub.height, 'deaths': int(sub['hospital_death'].sum())})
    if any(p['n'] < 1000 or min(p['deaths'], p['n']-p['deaths']) < 100 for p in levels):
        return {'id': subgroup['id'], 'status': 'insufficient_stratum_events', 'levels': levels}
    if subgroup['existing_covariate'] is None:
        x = np.column_stack([x, flag.astype(float)]); names += [subgroup['id']+'_main']
    x = np.column_stack([x, flag*d[st.MEAN].to_numpy()]); names += ['history_x_'+subgroup['id']]
    info, beta, cov = fit(d, x, names, db, subgroup['id'])
    info.update(definition=subgroup['definition'], adjustment='full_score', levels=levels,
                estimates_from_same_joint_model=True)
    if beta is None:
        return info
    v = np.zeros(len(beta)); v[-1] = 1
    info['interaction'] = contrast(beta, cov, v)
    for level in levels:
        v = np.zeros(len(beta)); v[names.index(st.MEAN)] = 1; v[-1] = level['level']
        level.update(contrast(beta, cov, v))
    return info

def holm(rows, label):
    valid = [row for row in rows if row.get('status') == 'estimated' and 'p' in row]
    for row, p in zip(valid, multipletests([row['p'] for row in valid], method='holm')[1]):
        row[label] = float(p)
    return len(valid)
