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

OUT = Path(__file__).resolve().parent

spec = spec_from_file_location('screen', OUT / '05_bounded_broad_screen.py')

screen = module_from_spec(spec)

spec.loader.exec_module(screen)

FULL = ['age','male','hr_late','map_late','rr_late','n_early_rr','spo2_late',
        'temp_late','admission_severity','pressor_recorded','mv_recorded']

EXP = 'rr_high_25'

def design(d, flexible=False, interaction=False):
    cols = [np.ones(d.height), d[EXP].to_numpy()]
    names = ['intercept', EXP]
    for var in FULL:
        values = d[var].to_numpy().astype(float)
        if np.unique(values).size == 1:
            continue
        if flexible and var in ['age','rr_late','admission_severity']:
            basis = np.asarray(dmatrix('bs(v, df=4, degree=3, include_intercept=False) - 1', {'v':values}))
            cols.extend(basis.T)
            names.extend([var + '_bs' + str(i) for i in range(4)])
        else:
            cols.append(values)
            names.append(var)
    if interaction:
        cols.append(d[EXP].to_numpy() * d['mv_recorded'].to_numpy())
        names.append('history_x_mv')
    return np.column_stack(cols), names
