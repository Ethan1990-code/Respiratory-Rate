import hashlib

import json

import sys

import time

import traceback

import warnings

from importlib.util import module_from_spec,spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels.api as sm

from scipy.stats import chi2,norm

from statsmodels.stats.sandwich_covariance import cov_cluster,cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent

spec=spec_from_file_location('q04_cv_context',ROOT/'88_Q04_current_context.py')

q=module_from_spec(spec)

spec.loader.exec_module(q)

p,st=q.p,q.st

CV=['cv_hf','cv_ihd','cv_af','history_doc']

def history_sql(db):
    if db=='mimiciv':
        return p.screen.M_BASE+''', idx AS (
          SELECT c.id,a.hadm_id,a.subject_id,a.admittime FROM c
          JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id
          JOIN mimiciv_hosp.admissions a ON a.hadm_id=i.hadm_id), prior AS (
          SELECT idx.id,di.icd_version,upper(replace(di.icd_code,'.','')) code
          FROM idx LEFT JOIN mimiciv_hosp.admissions prev ON prev.subject_id=idx.subject_id
          AND prev.hadm_id<>idx.hadm_id AND prev.dischtime<=idx.admittime
          LEFT JOIN mimiciv_hosp.diagnoses_icd di ON di.hadm_id=prev.hadm_id)
          SELECT id,max(CASE WHEN code IS NOT NULL THEN 1 ELSE 0 END) history_doc,
          max(CASE WHEN
          (icd_version=9 AND (left(code,3)='428' OR left(code,5) IN
            ('39891','40201','40211','40291','40401','40403','40411','40413','40491','40493')
            OR left(code,4) BETWEEN '4254' AND '4259')) OR
          (icd_version=10 AND (left(code,3) IN('I43','I50') OR left(code,4) IN
            ('I099','I110','I130','I132','I255','I420','I425','I426','I427','I428','I429','P290')))
          THEN 1 ELSE 0 END) cv_hf,
          max(CASE WHEN (icd_version=9 AND (left(code,3) BETWEEN '410' AND '414' OR code IN('V4581','V4582')))
          OR (icd_version=10 AND (left(code,3) BETWEEN 'I20' AND 'I25' OR left(code,4) IN('Z951','Z955')))
          THEN 1 ELSE 0 END) cv_ihd,
          max(CASE WHEN (icd_version=9 AND code IN('42731','42732')) OR (icd_version=10 AND left(code,3)='I48')
          THEN 1 ELSE 0 END) cv_af,
          count(*) FILTER(WHERE code IS NOT NULL) history_rows
          FROM prior GROUP BY id'''
    return p.screen.E_BASE+''', hist AS (
      SELECT c.id,x.pasthistoryid,lower(coalesce(x.pasthistorypath,'')) path,
      coalesce(nullif(lower(trim(x.pasthistoryvalue)),''),nullif(lower(trim(x.pasthistoryvaluetext)),''),'') val
      FROM c LEFT JOIN pasthistory x ON x.patientunitstayid=c.id
      AND x.pasthistoryoffset<1440 AND x.pasthistoryenteredoffset<1440), valid AS (
      SELECT *,pasthistoryid IS NOT NULL AND val NOT IN
      ('','not performed','not obtainable','unknown','unable to obtain','unable to assess') usable FROM hist)
      SELECT id,max(usable::int) history_doc,
      max(CASE WHEN usable AND path LIKE '%/cardiovascular (r)/congestive heart failure/%' THEN 1 ELSE 0 END) cv_hf,
      max(CASE WHEN usable AND path ~ '/cardiovascular [(]r[)]/(myocardial infarction|angina|procedural coronary intervention|coronary artery bypass)/'
      THEN 1 ELSE 0 END) cv_ihd,
      max(CASE WHEN usable AND path LIKE '%/cardiovascular (r)/arrhythmias/%' AND
      (path LIKE '%atrial fibrillation%' OR path LIKE '%atrial flutter%') THEN 1 ELSE 0 END) cv_af,
      count(*) FILTER(WHERE usable) history_rows FROM valid GROUP BY id'''

def profile(d):
    rows={}
    for condition in CV[:3]:
        states=[(d[condition]==1,'recorded_condition'),((d['history_doc']==1)&(d[condition]==0),'history_available_no_condition_record'),(d['history_doc']==0,'history_unavailable')]
        rows[condition]={label:{'admissions':f.height,'people':f['patient_cluster'].n_unique(),
            'deaths':int(f['hospital_death'].sum()),'mean_history_RR':float(f[st.MEAN].mean()*5) if f.height else None,
            'mean_current_RR':float(f['rr_late'].mean()) if f.height else None}
            for mask,label in states for f in [d.filter(mask)]}
    return rows

def matrix(d,cv=False,interaction=None):
    x,names,absent=q.design(d,True)
    if cv:
        for col in CV:
            if d[col].n_unique()==1: absent.append(col)
            else: x=np.column_stack([x,d[col].to_numpy()]);names.append(col)
    if interaction:
        for col in ['history_doc',interaction]:
            term='history_x_'+col
            x=np.column_stack([x,d[st.MEAN].to_numpy()*d[col].to_numpy()]);names.append(term)
    assert np.isfinite(x).all() and np.linalg.matrix_rank(x)==x.shape[1]
    return x,names,absent

def fit(d,db,label,cv=False,interaction=None):
    x,names,absent=matrix(d,cv,interaction)
    y=d['hospital_death'].to_numpy().astype(int)
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(2):
        warnings.simplefilter('always')
        model=sm.GLM(y,x,family=sm.families.Binomial())
        fitted=model.fit(maxiter=100)
        assert fitted.converged and np.isfinite(fitted.params).all()
        people=np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
        hospitals=np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
        cov=cov_cluster_2groups(fitted,hospitals,people)[0] if db=='eicu' else cov_cluster(fitted,people)
        gradient=float(np.max(np.abs(model.score(fitted.params))))
        assert gradient<1e-3 and np.isfinite(cov).all()
    def contrast(terms):
        v=np.zeros(len(names))
        for term in terms: v[names.index(term)]=1
        beta=float(v@fitted.params);variance=float(v@cov@v)
        if variance<=0: return {'estimable':False,'reason':'nonpositive_two_way_cluster_contrast_variance'}
        se=float(np.sqrt(variance))
        return {'estimable':True,'beta':beta,'robust_se':se,'OR':float(np.exp(beta)),
                'CI95':np.exp(beta+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(beta/se)))}
    out={'id':label,'database':db,'n':d.height,'people':d['patient_cluster'].n_unique(),
        'hospitals':d['hospital_cluster'].n_unique(),'deaths':int(y.sum()),'CV_adjusted':cv,
        'interaction_condition':interaction,'parameters':names,'constant_terms_not_estimated':absent,
        'case_set_sha256':hashlib.sha256(d.sort('id')['id'].to_numpy().tobytes()).hexdigest(),
        'history_RR_per5':contrast([st.MEAN]),'max_score_gradient':gradient,
        'rank':x.shape[1],'converged':bool(fitted.converged),
        'warning_classes':sorted({type(w.message).__name__ for w in caught}),
        'prediction_or_causal_claim':False}
    if interaction:
        doc='history_x_history_doc';term='history_x_'+interaction
        out['state_specific_history_OR']={
            'history_unavailable':contrast([st.MEAN]),
            'history_available_no_condition_record':contrast([st.MEAN,doc]),
            'recorded_condition':contrast([st.MEAN,doc,term])}
        out['clinical_record_interaction']=contrast([term])
        js=[names.index(doc),names.index(term)]
        sub=cov[np.ix_(js,js)];beta=fitted.params[js]
        if np.linalg.eigvalsh(sub).min()>0:
            statistic=float(beta@np.linalg.solve(sub,beta))
            out['overall_state_interaction']={'estimable':True,'wald_chi2':statistic,'df':2,'p':float(chi2.sf(statistic,2))}
        else: out['overall_state_interaction']={'estimable':False,'reason':'nonpositive_two_way_cluster_submatrix'}
    return out
