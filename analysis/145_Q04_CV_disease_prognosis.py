import hashlib

import json

import sys

import time

import traceback

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels.api as sm

from scipy.stats import norm

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('q04_disease_cv', ROOT/'125_Q04_CV_background.py')

cv = module_from_spec(spec)

spec.loader.exec_module(cv)

q, p, st = cv.q, cv.p, cv.st

DISEASES = ['hf','ihd','ami','htn','cevd']

def flags():
    return {
        'hf':"(version=9 AND (left(code,3)='428' OR left(code,5) IN ('39891','40201','40211','40291','40401','40403','40411','40413','40491','40493') OR left(code,4) BETWEEN '4254' AND '4259')) OR (version=10 AND (left(code,3) IN('I43','I50') OR left(code,4) IN('I099','I110','I130','I132','I255','I420','I425','I426','I427','I428','I429','P290'))) OR path LIKE '%|congestive heart failure%' OR path LIKE '%/cardiovascular (r)/congestive heart failure/%'",
        'ihd':"(version=9 AND (left(code,3) BETWEEN '410' AND '414' OR code IN('V4581','V4582'))) OR (version=10 AND (left(code,3) BETWEEN 'I20' AND 'I25' OR left(code,4) IN('Z951','Z955'))) OR path ~ '[|](coronary artery disease|acute coronary syndrome|acute myocardial infarction)([|]|$)' OR path ~ '/cardiovascular [(]r[)]/(myocardial infarction|angina|procedural coronary intervention|coronary artery bypass)/'",
        'ami':"(version=9 AND left(code,3)='410') OR (version=10 AND left(code,3) IN('I21','I22')) OR path ~ '[|]acute myocardial infarction([ (|]|$)'",
        'htn':"(version=9 AND left(code,3) BETWEEN '401' AND '405') OR (version=10 AND left(code,3) BETWEEN 'I10' AND 'I15') OR path ~ '^cardiovascular[|](vascular disorders|ventricular disorders)[|]hypertension([|]|$)' OR path LIKE '%/cardiovascular (r)/hypertension requiring treatment/%'",
        'cevd':"(version=9 AND left(code,3) BETWEEN '430' AND '438') OR (version=10 AND (left(code,3) IN('G45','G46') OR left(code,3) BETWEEN 'I60' AND 'I69' OR left(code,4)='H340')) OR path LIKE 'neurologic|disorders of vasculature|stroke%' OR path LIKE '%/neurologic/strokes/%'"
    }

def flagged_sql(raw):
    expressions = ','.join(f'({condition}) AS {name}' for name,condition in flags().items())
    aggregates = ','.join(f'coalesce(max({name}::int) FILTER(WHERE episode),0) episode_{name},coalesce(max({name}::int) FILTER(WHERE known),0) known_{name}' for name in DISEASES)
    return raw + ', marked AS (SELECT *,' + expressions + ' FROM raw) SELECT id,'+aggregates+',count(*) FILTER(WHERE episode) episode_code_rows,count(*) FILTER(WHERE known) known_code_rows FROM marked GROUP BY id'

def disease_sql(db):
    if db == 'mimiciv':
        raw = p.screen.M_BASE + """, idx AS (
          SELECT c.id,a.hadm_id,a.subject_id,a.admittime FROM c
          JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id
          JOIN mimiciv_hosp.admissions a ON a.hadm_id=i.hadm_id), raw AS (
          SELECT idx.id,di.icd_version version,upper(replace(di.icd_code,'.','')) code,
          ''::text path,true episode,false known FROM idx JOIN mimiciv_hosp.diagnoses_icd di ON di.hadm_id=idx.hadm_id
          UNION ALL
          SELECT idx.id,di.icd_version,upper(replace(di.icd_code,'.','')),''::text,false,true
          FROM idx JOIN mimiciv_hosp.admissions prev ON prev.subject_id=idx.subject_id
          AND prev.hadm_id<>idx.hadm_id AND prev.dischtime<=idx.admittime
          JOIN mimiciv_hosp.diagnoses_icd di ON di.hadm_id=prev.hadm_id)"""
    else:
        raw = p.screen.E_BASE + """, diag AS (
          SELECT c.id,upper(replace(trim(token),'.','')) code,lower(x.diagnosisstring) path,
          true episode,x.diagnosisoffset<1440 known FROM c JOIN patient e ON e.patientunitstayid=c.id
          JOIN diagnosis x ON x.patientunitstayid=c.id AND x.diagnosisoffset<=e.unitdischargeoffset
          CROSS JOIN LATERAL regexp_split_to_table(coalesce(x.icd9code,''),'[,;[:space:]]+') token
          WHERE lower(x.diagnosisstring) !~ '(suspected|rule[ -]?out|ruled[ -]?out)'
          UNION ALL
          SELECT c.id,''::text,lower(x.pasthistorypath),false,true FROM c
          JOIN pasthistory x ON x.patientunitstayid=c.id AND x.pasthistoryoffset<1440 AND x.pasthistoryenteredoffset<1440
          WHERE coalesce(nullif(lower(trim(x.pasthistoryvalue)),''),nullif(lower(trim(x.pasthistoryvaluetext)),''),'') NOT IN
          ('','not performed','not obtainable','unknown','unable to obtain','unable to assess')),
          raw AS (SELECT *,CASE WHEN code ~ '^[0-9VE]' THEN 9 WHEN code<>'' THEN 10 ELSE 0 END version FROM diag)"""
    return flagged_sql(raw)

def group_mask(d,tier,group):
    col = lambda name: pl.col(tier+'_'+name)==1
    if group in DISEASES:
        return col(group)
    if group == 'cardiac_any':
        return col('hf') | col('ihd')
    if group == 'major_cv_any':
        return col('hf') | col('ihd') | col('cevd')
    left,right = group.split('_')
    return col(left) & col(right)

def matrix(d,clinical):
    x,names = st.design(d,'all_flexible_current')
    if clinical:
        for col in q.CONTEXT:
            x=np.column_stack([x,d[col].to_numpy()]); names.append(col)
    kept,excluded = [],[]
    for j,name in enumerate(names):
        if name != 'intercept' and np.ptp(x[:,j])==0:
            excluded.append({'name':name,'reason':'constant_in_subcohort'})
        elif np.linalg.matrix_rank(x[:,kept+[j]])>len(kept):
            kept.append(j)
        else:
            excluded.append({'name':name,'reason':'exact_redundancy_reference_coding'})
    x=x[:,kept]; names=[names[j] for j in kept]
    assert names[0]=='intercept' and st.MEAN in names and 'admission_severity' in names
    assert np.isfinite(x).all() and np.linalg.matrix_rank(x)==x.shape[1]
    return x,names,excluded

def fit(d,db,label,clinical,forced_hold=None):
    out={'id':label,'database':db,'clinical':clinical,'n':d.height,
         'people':d['patient_cluster'].n_unique(),'hospitals':d['hospital_cluster'].n_unique(),
         'deaths':int(d['hospital_death'].sum()),'case_set_sha256':hashlib.sha256(d.sort('id')['id'].to_numpy().tobytes()).hexdigest()}
    if forced_hold or d.height<200:
        return {**out,'executed':False,'reason':forced_hold or 'n_below_predefined_200'}
    x,names,excluded=matrix(d,clinical)
    out.update(parameters=names,reference_or_constant_terms=excluded,rank=x.shape[1])
    if min(out['deaths'],out['n']-out['deaths'])<2*x.shape[1]:
        return {**out,'executed':False,'reason':'events_or_nonevents_below_two_per_parameter'}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model=sm.GLM(d['hospital_death'].to_numpy().astype(int),x,family=sm.families.Binomial())
        result=model.fit(maxiter=100)
        people=np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
        hospitals=np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
        cov=cov_cluster_2groups(result,hospitals,people)[0] if db=='eicu' else cov_cluster(result,people)
    j=names.index(st.MEAN); variance=float(cov[j,j])
    gradient=float(np.max(np.abs(model.score(result.params))))
    out.update(executed=True,converged=bool(result.converged),max_score_gradient=gradient,
        warning_classes=sorted({type(w.message).__name__ for w in caught}),
        events_per_parameter=out['deaths']/x.shape[1],
        low_information_caution=out['deaths']/x.shape[1]<10)
    if not result.converged or not np.isfinite(result.params).all() or gradient>=1e-3 or not np.isfinite(variance) or variance<=0:
        return {**out,'usable':False,'reason':'convergence_gradient_or_target_covariance_not_qualified'}
    beta,se=float(result.params[j]),float(np.sqrt(variance))
    out.update(usable=not out['warning_classes'],beta=beta,robust_se=se,OR=float(np.exp(beta)),
        CI95=np.exp(beta+np.array([-1,1])*1.96*se).tolist(),p=float(2*norm.sf(abs(beta/se))))
    return out
