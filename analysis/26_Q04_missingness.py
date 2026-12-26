import hashlib

import json

import sys

import time

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import pandas as pd

import polars as pl

import statsmodels.api as sm

from scipy.stats import norm, t

from statsmodels.imputation.mice import MICEData

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('comparison',ROOT/'20_Q04_same_sample_compare.py')

comp = module_from_spec(spec)

spec.loader.exec_module(comp)

screen, FULL, EXP = comp.screen, comp.FULL, comp.EXP

MEAN = 'rr_early_mean5'

MINIMUM = FULL[:6]

TARGETS = ['spo2_late','temp_late','admission_severity']

def estimate(d,exposure,covariates,db,codes=None):
    x = sm.add_constant(d.select([exposure]+covariates).to_numpy().astype(float),has_constant='add')
    y = d['hospital_death'].to_numpy().astype(float)
    assert np.linalg.matrix_rank(x)==x.shape[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=100)
    assert model.converged
    if codes is None:
        p = np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
        h = np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
    else: p,h = codes
    cov = cov_cluster_2groups(model,h,p)[0] if db=='eicu' else cov_cluster(model,p)
    beta,variance = float(model.params[1]),float(cov[1,1])
    assert variance>0 and np.isfinite(variance)
    se=np.sqrt(variance)
    return {'beta':beta,'variance':variance,'robust_se':float(se),'OR':float(np.exp(beta)),
        'CI95':np.exp(beta+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(beta/se))),
        'n':d.height,'deaths':int(y.sum()),'converged':True,'rank':x.shape[1],
        'warning_classes':sorted(set(type(w.message).__name__ for w in caught))}

def pool(draws,complete_df):
    m=len(draws); beta=np.array([r['beta'] for r in draws]); u=np.array([r['variance'] for r in draws])
    q=float(beta.mean()); U=float(u.mean()); B=float(beta.var(ddof=1)); extra=(1+1/m)*B; T=U+extra
    lam=extra/T; old_df=(m-1)/lam**2 if lam>0 else float('inf')
    obs_df=(complete_df+1)/(complete_df+3)*complete_df*(1-lam)
    df=1/(1/old_df+1/obs_df); se=np.sqrt(T); critical=t.ppf(.975,df)
    return {'imputations':m,'beta':q,'U':U,'B':B,'T':T,'robust_se':float(se),'df':float(df),
        'OR':float(np.exp(q)),'CI95':np.exp(q+np.array([-1,1])*critical*se).tolist(),
        'p':float(2*t.sf(abs(q/se),df)),'lambda':lam,
        'fraction_missing_information':float(lam+(1-lam)*2/(df+3)),
        'MCSE_beta':float(np.sqrt(B/m)),'MCSE_over_total_SE':float(np.sqrt(B/m)/se),
        'n':draws[0]['n'],'deaths':draws[0]['deaths']}

def shifted(frame,masks,direction,severity_step,score_max):
    result=frame.copy()
    for var,step,low,high in [('spo2_late',2,50,100),('temp_late',.5,30,43),
                              ('admission_severity',severity_step,0,score_max)]:
        result.loc[masks[var],var]=np.clip(result.loc[masks[var],var]+direction*step,low,high)
    return result

def imputer(frame,db):
    imp=MICEData(frame,perturbation_method='gaussian',k_pmm=20)
    missing=[v for v in TARGETS if frame[v].isna().any()]
    numeric=[v for v in frame.columns if v!='hospital_factor']
    formulas={}
    for var in missing:
        formula=' + '.join(v for v in numeric if v!=var)
        if db=='eicu': formula+=' + C(hospital_factor)'
        imp.set_imputer(var,formula=formula,k_pmm=20,perturbation_method='gaussian')
        formulas[var]=formula
    return imp,formulas

def profile(d):
    result={'n':d.height,'people':d['patient_cluster'].n_unique(),'hospitals':d['hospital_cluster'].n_unique(),
            'deaths':int(d['hospital_death'].sum()),'missing':{},'hospital_absence':{}}
    for var in TARGETS:
        result['missing'][var]=d[var].null_count()
        by=d.group_by('hospital_cluster').agg(pl.len().alias('n'),pl.col(var).count().alias('observed'))
        absent=by.filter(pl.col('observed')==0)
        result['hospital_absence'][var]={'entirely_missing_hospitals':absent.height,
            'admissions_in_entirely_missing_hospitals':int(absent['n'].sum()),
            'hospitals_with_fewer_than10_observed':by.filter(pl.col('observed')<10).height}
    return result
