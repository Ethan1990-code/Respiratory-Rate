import hashlib

import json

import sys

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

from scipy.stats import norm

from statsmodels.duration.hazard_regression import PHReg

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('q04process_analysis', ROOT/'72_Q04_future_process_probe.py')

p = module_from_spec(spec)

spec.loader.exec_module(p)

def cluster_meat(scores, group):
    codes = np.unique(group, return_inverse=True)[1]
    sums = np.zeros((codes.max()+1,scores.shape[1]))
    np.add.at(sums,codes,scores)
    return sums.T@sums

def covariance(model, params, d):
    scores = model.score_residuals(params)
    undefined = ~np.isfinite(scores).all(axis=1)
    if undefined.any():
        first_event = float(np.min(model.endog[model.status==1]))
        assert np.all(model.endog[undefined]<first_event)
        scores[undefined,:] = 0
    bread = np.linalg.inv(-model.hessian(params))
    people = np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
    meat = cluster_meat(scores,people)
    if d['hospital_cluster'].n_unique()>1:
        hospitals = np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
        intersection = np.unique(np.column_stack([people,hospitals]),axis=0,return_inverse=True)[1]
        meat += cluster_meat(scores,hospitals)-cluster_meat(scores,intersection)
    cov = bread@meat@bread
    return cov, int(undefined.sum())

def fit(d,db,name):
    x,names = p.st.design(d,'all_flexible_current')
    x,names = x[:,1:],names[1:]
    assert np.linalg.matrix_rank(x)==x.shape[1]
    duration = d['followup_hours'].to_numpy()
    status = d['documented_event'].to_numpy().astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = PHReg(duration,x,status=status,ties='breslow')
        result = model.fit(disp=False,maxiter=100)
    params = result.params
    gradient = float(np.max(np.abs(model.score(params))))
    assert np.isfinite(params).all() and gradient<1e-3
    cov,undefined = covariance(model,params,d)
    j=names.index(p.st.MEAN)
    assert np.isfinite(cov[j,j]) and cov[j,j]>0
    beta,se=float(params[j]),float(np.sqrt(cov[j,j]))
    return {'id':name,'database':db,'n':d.height,'people':d['patient_cluster'].n_unique(),
            'hospitals':d['hospital_cluster'].n_unique(),'events':int(status.sum()),
            'beta':beta,'robust_se':se,'HR_per_prior_RR_5':float(np.exp(beta)),
            'CI95':np.exp(beta+np.array([-1,1])*1.96*se).tolist(),
            'p':float(2*norm.sf(abs(beta/se))),'max_score_gradient':gradient,
            'rank':int(np.linalg.matrix_rank(x)),'parameters':names,
            'warning_classes':sorted(set(type(w.message).__name__ for w in caught)),
            'undefined_score_rows_without_information':undefined,
            'followup_median_hours':float(np.median(duration)),
            'meaning':'documented_reacceleration_cause_specific_association_not_new_mortality_endpoint_or_causal_effect'}

def rr_sql(db):
    if db=='eicu':
        return p.screen.E_BASE+""", raw AS (
        SELECT c.id,floor(v.chartoffset/60.0)::int AS hour,
        CASE WHEN v.respiratoryrate BETWEEN 4 AND 60 THEN v.respiratoryrate::double precision END rr
        FROM c JOIN patient e ON e.patientunitstayid=c.id JOIN pivoted_vital v ON v.patientunitstayid=c.id
        AND v.chartoffset>=0 AND v.chartoffset<least(4320,e.unitdischargeoffset,
        CASE WHEN e.hospitaldischargestatus='Expired' THEN e.hospitaldischargeoffset ELSE 4320 END))
        SELECT id,hour,percentile_cont(0.5) WITHIN GROUP(ORDER BY rr) rr FROM raw GROUP BY id,hour"""
    return p.screen.M_BASE+""", raw AS (
    SELECT c.id,floor(extract(epoch FROM(v.charttime-c.t0))/3600)::int AS hour,
    CASE WHEN v.resp_rate BETWEEN 4 AND 60 THEN v.resp_rate::double precision END rr
    FROM c JOIN mimiciv_derived.icustay_detail e ON e.stay_id=c.id
    JOIN mimiciv_hosp.admissions a ON a.hadm_id=e.hadm_id
    JOIN mimiciv_derived.vitalsign v ON v.stay_id=c.id AND v.charttime>=c.t0
    AND v.charttime<least(c.t0+interval '72 hour',e.icu_outtime,coalesce(a.deathtime,c.t0+interval '72 hour')))
    SELECT id,hour,percentile_cont(0.5) WITHIN GROUP(ORDER BY rr) rr FROM raw GROUP BY id,hour"""
