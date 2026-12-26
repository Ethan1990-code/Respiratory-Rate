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

R=Path(__file__).resolve().parent

def module(name,file):
    s=spec_from_file_location(name,R/file); m=module_from_spec(s); s.loader.exec_module(m); return m

a=module('q04_existing_disease','145_Q04_CV_disease_prognosis.py')

q,p,st=a.q,a.p,a.st

course=module('q04_early_sepsis','161_Q04_course_extension.py')

NAMES={'hf': 'Heart failure', 'ihd': 'Ischaemic heart disease', 'ami': 'Acute MI', 'htn': 'Hypertension', 'cevd': 'Cerebrovascular disease', 'stroke': 'Stroke', 'pulmonary_heart': 'Pulmonary heart disease or PH', 'copd': 'COPD', 'asthma': 'Asthma', 'pneumonia': 'Pneumonia', 'respiratory_failure': 'Respiratory failure', 'ild': 'ILD', 'pe': 'Pulmonary embolism', 'sepsis': 'Sepsis', 'cardiac_any': 'HF or CHD'}

def flags():
    f=a.flags().copy()
    f.update({
      'stroke':"(version=9 AND (left(code,3) IN('430','431','432','436') OR (left(code,3) IN('433','434') AND length(code)=5 AND right(code,1)='1'))) OR (version=10 AND left(code,3) BETWEEN 'I60' AND 'I64') OR path ~ '^neurologic[|]disorders of vasculature[|]stroke([|]|$)'",
      'pulmonary_heart':"(version=9 AND left(code,3)='416') OR (version=10 AND left(code,3)='I27') OR path ~ '[|](pulmonary hypertension|cor pulmonale)([|]|$)'",
      'copd':"(version=9 AND (left(code,3) BETWEEN '490' AND '492' OR left(code,3)='496')) OR (version=10 AND left(code,3) IN('J40','J41','J42','J43','J44')) OR path ~ '[|](copd|emphysema|chronic bronchitis)([ /|]|$)' OR path ~ '/pulmonary/copd/'",
      'asthma':"(version=9 AND left(code,3)='493') OR (version=10 AND left(code,3) IN('J45','J46')) OR path ~ '[|]asthma([ /|]|$)' OR path ~ '/pulmonary/asthma/'",
      'pneumonia':"(version=9 AND left(code,3) BETWEEN '480' AND '486') OR (version=10 AND left(code,3) BETWEEN 'J12' AND 'J18') OR path ~ '[|]pneumonia([ /|]|$)'",
      'respiratory_failure':"(version=9 AND (left(code,5) IN('51881','51882','51883','51884','51851','51852','51853') OR code='7991')) OR (version=10 AND left(code,3)='J96') OR path ~ '[|](acute respiratory failure|chronic respiratory failure|respiratory failure)([ /|]|$)'",
      'ild':"(version=9 AND left(code,3) IN('515','516')) OR (version=10 AND left(code,3)='J84') OR path ~ '[|](interstitial lung disease|pulmonary fibrosis)([ /|]|$)'",
      'pe':"(version=9 AND left(code,4)='4151') OR (version=10 AND left(code,3)='I26') OR path ~ '[|]pulmonary embol(is[mui]|us)([ /|]|$)'"})
    return f

def source_sql(db):
    f=flags(); cols=list(f)
    marked=','.join(f'({expr}) {name}' for name,expr in f.items())
    if db=='mimiciv':
        raw=p.screen.M_BASE+""", idx AS (SELECT c.id,a.hadm_id,a.subject_id,a.admittime FROM c
        JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id JOIN mimiciv_hosp.admissions a ON a.hadm_id=i.hadm_id), raw AS (
        SELECT idx.id,x.icd_version version,upper(replace(trim(x.icd_code),'.','')) code,''::text path,true episode,false known
        FROM idx JOIN mimiciv_hosp.diagnoses_icd x ON x.hadm_id=idx.hadm_id UNION ALL
        SELECT idx.id,x.icd_version,upper(replace(trim(x.icd_code),'.','')),''::text,false,true FROM idx
        JOIN mimiciv_hosp.admissions v ON v.subject_id=idx.subject_id AND v.hadm_id<>idx.hadm_id AND v.dischtime<=idx.admittime
        JOIN mimiciv_hosp.diagnoses_icd x ON x.hadm_id=v.hadm_id), marked AS (SELECT *,"""+marked+" FROM raw)"
        agg=','.join(f'coalesce(max({n}::int) FILTER(WHERE episode),0) episode_{n},coalesce(max({n}::int) FILTER(WHERE known),0) known_{n}' for n in cols)
        return raw+f' SELECT id,{agg},count(*) FILTER(WHERE episode) episode_code_rows,count(*) FILTER(WHERE known) known_code_rows FROM marked GROUP BY id'
    agg=','.join(f'max({n}::int) {n}' for n in cols)
    diag=','.join(f'max(m.{n}) episode_{n},coalesce(max(m.{n}) FILTER(WHERE x.diagnosisoffset<1440),0) known_{n}' for n in cols)
    hist=','.join(f'max({n}::int) known_{n}' for n in cols)
    final=','.join(f'coalesce(d.episode_{n},0) episode_{n},greatest(coalesce(d.known_{n},0),coalesce(h.known_{n},0)) known_{n}' for n in cols)
    return p.screen.E_BASE+f""", pairs AS (SELECT DISTINCT diagnosisstring,coalesce(icd9code,'') icd9code FROM diagnosis
    WHERE lower(diagnosisstring) !~ '(suspected|rule[ -]?out|ruled[ -]?out)'), tokens AS (
    SELECT diagnosisstring,icd9code,upper(replace(trim(token),'.','')) code,lower(diagnosisstring) path FROM pairs
    CROSS JOIN LATERAL regexp_split_to_table(icd9code,'[,;[:space:]]+') token), raw AS (
    SELECT *,CASE WHEN code ~ '^[0-9VE]' THEN 9 WHEN code<>'' THEN 10 ELSE 0 END version FROM tokens), marked AS (
    SELECT *,{marked} FROM raw), dictionary AS (SELECT diagnosisstring,icd9code,{agg} FROM marked GROUP BY diagnosisstring,icd9code), diag AS (
    SELECT c.id,{diag},count(*) episode_code_rows,count(*) FILTER(WHERE x.diagnosisoffset>=0 AND x.diagnosisoffset<1440) known_code_rows
    FROM c JOIN patient e ON e.patientunitstayid=c.id JOIN diagnosis x ON x.patientunitstayid=c.id
    AND x.diagnosisoffset<=e.unitdischargeoffset JOIN dictionary m ON m.diagnosisstring=x.diagnosisstring
    AND m.icd9code=coalesce(x.icd9code,'') GROUP BY c.id), hist_raw AS (
    SELECT c.id,0 version,''::text code,lower(x.pasthistorypath) path FROM c JOIN pasthistory x ON x.patientunitstayid=c.id
    AND x.pasthistoryoffset<1440 AND x.pasthistoryenteredoffset<1440
    WHERE coalesce(nullif(lower(trim(x.pasthistoryvalue)),''),nullif(lower(trim(x.pasthistoryvaluetext)),''),'') NOT IN
    ('','not performed','not obtainable','unknown','unable to obtain','unable to assess')), hist_marked AS (
    SELECT *,{marked} FROM hist_raw), history AS (SELECT id,{hist},count(*) known_code_rows FROM hist_marked GROUP BY id)
    SELECT c.id,{final},coalesce(d.episode_code_rows,0) episode_code_rows,coalesce(d.known_code_rows,0)+coalesce(h.known_code_rows,0) known_code_rows
    FROM c LEFT JOIN diag d USING(id) LEFT JOIN history h USING(id)"""

def matrix(d,layer):
    x,names,excluded=a.matrix(d,layer==4)
    omit=['admission_severity','pressor_recorded','mv_recorded'] if layer==1 else ['pressor_recorded','mv_recorded'] if layer==2 else []
    keep=[i for i,n in enumerate(names) if n not in omit]
    return x[:,keep],[names[i] for i in keep],excluded

def fit(d,db,label,layer=4,interaction=None,hold=None):
    out={'id':label,'database':db,'layer':layer,'n':d.height,'deaths':int(d['hospital_death'].sum()),'people':d['patient_cluster'].n_unique(),
         'hospitals':d['hospital_cluster'].n_unique(),'case_set_sha256':hashlib.sha256(d.sort('id')['id'].to_numpy().tobytes()).hexdigest(),'executed':False}
    if hold or d.height<200:return {**out,'reason':hold or 'n_below_existing_200_gate'}
    x,names,excluded=matrix(d,layer)
    target=st.MEAN
    if interaction:
        g=d[interaction].to_numpy().astype(float)
        if np.ptp(g)==0:return {**out,'reason':'no_group_variation'}
        x=np.column_stack([x,g,g*d[st.MEAN].to_numpy()]);names+=['disease_record','history_by_disease'];target='history_by_disease'
    out.update(parameters=names,structural_exclusions=excluded,rank=int(np.linalg.matrix_rank(x)))
    if out['rank']!=x.shape[1]:return {**out,'reason':'rank_deficient'}
    if min(out['deaths'],out['n']-out['deaths'])<2*x.shape[1]:return {**out,'reason':'existing_two_events_per_parameter_gate'}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); model=sm.GLM(d['hospital_death'].to_numpy().astype(int),x,family=sm.families.Binomial());f=model.fit(maxiter=100)
        people=np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1];hos=np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
        cov=cov_cluster_2groups(f,hos,people)[0] if db=='eicu' else cov_cluster(f,people)
    j=names.index(target);v=float(cov[j,j]);grad=float(np.max(np.abs(model.score(f.params))))
    out.update(executed=True,converged=bool(f.converged),gradient=grad,warning_classes=sorted({type(w.message).__name__ for w in caught}),events_per_parameter=out['deaths']/len(names))
    if not f.converged or grad>=1e-3 or not np.isfinite(v) or v<=0 or not np.isfinite(f.params).all():return {**out,'usable':False,'reason':'convergence_or_covariance'}
    b,se=float(f.params[j]),float(np.sqrt(v))
    return {**out,'usable':not out['warning_classes'],'target':target,'beta':b,'robust_se':se,'OR':float(np.exp(b)),
            'CI95':np.exp(b+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(b/se)))}

def load_cohort(conn,db,log):
    previous=q.r.rr_sql;q.r.rr_sql=lambda database:previous(database).replace('4320','1440').replace('72 hour','24 hour')
    try:d,h=q.cohort(conn,db,log)
    finally:q.r.rr_sql=previous
    assert h['hour'].max()<24
    for tag,sql in [('neuro',q.neuro_sql(db)),('drug',q.drugs_sql(db)),('support',q.support_sql(db)),('disease',source_sql(db)),('early_sepsis',course.sepsis_sql(db))]:
        if db=='eicu' and tag=='neuro':sql=sql.replace("FROM '^-?[0-9]+([.][0-9]+)?'","FROM '^-?[0-9.]+'");
        d=d.join(p.timed_read(conn,sql,db+'_'+tag,log),on='id',how='left',validate='1:1')
    d=q.encode(d)
    d=d.with_columns(pl.col([tier+'_'+n for tier in ['episode','known'] for n in flags()]+['episode_code_rows','known_code_rows','sepsis_early_record']).fill_null(0))
    for n in flags():d=d.with_columns((pl.col('episode_'+n) if n=='ami' else pl.max_horizontal('episode_'+n,'known_'+n)).alias('group_'+n))
    d=d.with_columns(pl.max_horizontal('group_hf','group_ihd').alias('group_cardiac_any'),pl.max_horizontal('known_hf','known_ihd').alias('known_cardiac_any'),pl.col('sepsis_early_record').alias('group_sepsis'),pl.col('sepsis_early_record').alias('known_sepsis'))
    return d.sort('id')


def save(db,out):
    (R/f'272_{db}_Q04_systematic_disease_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def run(db):
    out={'date':'2026-10-23','database':db,'complete':False,'models':[],'profiles':{},'query_log':[],'patient_rows_exported':False,'primary_scores_gates_changed':False}
    started=time.time()
    try:
        with p.screen.probe.audit.connect(db) as conn:
            assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on';conn.execute("SET statement_timeout='600s'")
            d=load_cohort(conn,db,out['query_log'])

        rep=fit(d,db,'parent_M4_reproduction')
        out['parent_reproduction']=rep;save(db,out)

        acute={'ami','stroke','pneumonia','respiratory_failure','pe'}
        for n in ['hf', 'ihd', 'ami', 'htn', 'cevd', 'stroke', 'pulmonary_heart', 'copd', 'asthma', 'pneumonia', 'respiratory_failure', 'ild', 'pe', 'sepsis', 'cardiac_any']:
            g='group_'+n;sub=d.filter(pl.col(g)==1);other=d.filter(pl.col(g)==0)
            out['profiles'][n]={'label':NAMES[n],'record_positive_n':sub.height,'record_positive_deaths':int(sub['hospital_death'].sum()),'no_record_n':other.height,'no_record_deaths':int(other['hospital_death'].sum()),'qualified_history_or_early_n':d.filter(pl.col('known_'+n)==1).height,'mean_history_RR':float(sub[st.MEAN].mean()*5) if sub.height else None,'unknown_is_not_healthy':True,'retrospective_disease_background':n!='sepsis'}
            for layer in range(1,5):out['models'].append(fit(sub,db,n+f'_positive_M{layer}',layer))
            out['models'].append(fit(other,db,n+'_no_record_M4'))
            out['models'].append(fit(d,db,n+'_interaction_M4',interaction=g))
            # Prior acute disease is not proof that this admission's acute event preceded landmark.
            hold='MIMIC_current_acute_disease_timing_not_identified_by_prior_codes' if db=='mimiciv' and n in acute else None
            known=d.filter(pl.col('known_'+n)==1)
            out['models'].append(fit(known,db,n+'_qualified_source_M4',hold=hold))
            save(db,out);print(db,n,'fixed disease slots completed',flush=True)
        out['source_visibility']={n:int(d[n].sum()) for n in ['episode_code_rows','known_code_rows']}
        out['actual_fits']=sum(m['executed'] for m in out['models']);out['held_slots']=sum(not m['executed'] for m in out['models'])

        out.update(complete=True,elapsed_seconds=round(time.time()-started,2));save(db,out)
    except Exception as e:
        out['failure_type']=type(e).__name__;out['failure_locations']=[{'file':Path(t.filename).name,'line':t.lineno,'function':t.name} for t in traceback.extract_tb(e.__traceback__)];save(db,out);print(db,'incomplete',out['failure_type'],out['failure_locations'],flush=True);raise SystemExit(1)
