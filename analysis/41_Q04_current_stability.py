import hashlib

import json

import sys

import time

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels.api as sm

from patsy import dmatrix

from scipy.special import expit

from scipy.stats import norm

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('comparison', ROOT/'20_Q04_same_sample_compare.py')

comp = module_from_spec(spec)

spec.loader.exec_module(comp)

screen, FULL, MEAN = comp.screen, comp.FULL, 'rr_early_mean5'

KINDS = ['all_linear_current', 'all_flexible_current', 'all_flexible_plus_observed_anomaly',
         'observed_stable_linear', 'observed_stable_flexible']

def late_features(h):
    return h.filter(pl.col('hour') >= 18, pl.col('rr').is_not_null()).group_by('id').agg(
        pl.len().alias('late_observed'), (pl.col('rr') > 20).mean().alias('late_high_fraction'),
        (pl.col('rr') < 12).mean().alias('late_low_fraction'),
        pl.col('rr').min().alias('late_min'), pl.col('rr').max().alias('late_max'))

def design(d, kind):
    names = ['intercept', MEAN]; cols = [np.ones(d.height), d[MEAN].to_numpy()]
    for name in FULL:
        if name == 'rr_late' and 'linear' not in kind:
            basis = np.asarray(dmatrix(
                'bs(v,df=4,degree=3,include_intercept=False,lower_bound=12,upper_bound=20)-1',
                {'v': d[name].to_numpy()}))
            cols.extend(basis.T); names.extend(['current_rr_bs'+str(j) for j in range(4)])
        else:
            cols.append(d[name].to_numpy()); names.append(name)
    if kind == 'all_flexible_plus_observed_anomaly':
        for name in ['late_high_fraction', 'late_low_fraction', 'late_observed']:
            cols.append(d[name].to_numpy()); names.append(name)
    return np.column_stack(cols).astype(float), names

def averaged_risk(x, beta, exposure_column, rr):
    values = x.copy(); values[:, exposure_column] = rr/5
    prob = expit(values @ beta)
    return float(prob.mean()), np.mean(prob[:, None]*(1-prob[:, None])*values, axis=0)

def absolute_risks(d, x, names, beta, cov):
    bounds = np.quantile(d[MEAN].to_numpy()*5, [.01, .99])
    points = []; gradients = {}
    for rr in [15, 20, 25]:
        support = d.filter((pl.col(MEAN)*5-rr).abs() <= 2.5).height
        row = {'prior_RR': rr, 'observed_nearby_admissions': support}
        if not bounds[0] <= rr <= bounds[1]:
            row['status'] = 'not_estimated_outside_sample_P1_P99'
        else:
            p, g = averaged_risk(x, beta, names.index(MEAN), rr)
            variance = float(g @ cov @ g)
            assert variance >= 0 and np.isfinite(variance)
            se_logit = np.sqrt(variance)/(p*(1-p))
            row.update(status='estimated', probability=p,
                       CI95=expit(np.log(p/(1-p))+np.array([-1, 1])*1.96*se_logit).tolist())
            gradients[rr] = (p, g)
        points.append(row)
    differences = []
    for low, high in [(15, 20), (20, 25)]:
        if low not in gradients or high not in gradients:
            continue
        p0, g0 = gradients[low]; p1, g1 = gradients[high]; g = g1-g0
        variance = float(g @ cov @ g)
        assert variance >= 0 and np.isfinite(variance)
        difference = p1-p0
        differences.append({'from_prior_RR': low, 'to_prior_RR': high,
                            'risk_difference': difference,
                            'CI95': (difference+np.array([-1, 1])*1.96*np.sqrt(variance)).tolist()})
    return {'support_P1_P99': bounds.tolist(), 'points': points, 'paired_differences': differences,
            'meaning': 'model_standardized_association_not_intervention; conditional_on_observed_covariates'}
