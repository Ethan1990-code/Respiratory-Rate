import hashlib

import json

import sys

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels.api as sm

from scipy.stats import norm

from statsmodels.duration.hazard_regression import PHReg

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('q04rec', ROOT/'80_Q04_documented_reacceleration.py')

r = module_from_spec(spec)

spec.loader.exec_module(r)

p, st = r.p, r.p.st

CONTEXT = ['eye_below_max', 'eye_missing', 'motor_below_max', 'motor_missing',
           'verbal_unassessable_record', 'sedative_record', 'opioid_record',
           'support_other', 'support_oxygen', 'support_noninvasive', 'support_invasive']

def neuro_sql(db):
    if db == 'mimiciv':
        return p.screen.M_BASE + """, raw AS (
        SELECT c.id,x.itemid,x.valuenum,x.value FROM c JOIN mimiciv_icu.chartevents x
        ON x.stay_id=c.id AND x.charttime>=c.t0+interval '18 hour' AND x.charttime<c.t0+interval '24 hour'
        WHERE x.itemid IN(220739,223901,223900,228096))
        SELECT id,percentile_cont(.5) WITHIN GROUP(ORDER BY valuenum) FILTER(WHERE itemid=220739 AND valuenum BETWEEN 1 AND 4) eye,
        percentile_cont(.5) WITHIN GROUP(ORDER BY valuenum) FILTER(WHERE itemid=223901 AND valuenum BETWEEN 1 AND 6) motor,
        max(CASE WHEN itemid=223900 AND (lower(value) LIKE '%ett%' OR lower(value) LIKE '%intubat%' OR lower(value) LIKE '%unable%') THEN 1 ELSE 0 END) verbal_unassessable_record,
        percentile_cont(.5) WITHIN GROUP(ORDER BY valuenum) FILTER(WHERE itemid=228096 AND valuenum BETWEEN -5 AND 4) rass,
        count(*) FILTER(WHERE itemid=228096) rass_records
        FROM raw GROUP BY id"""
    return p.screen.E_BASE + """, raw AS (
    SELECT c.id,x.nursingchartcelltypevallabel label,x.nursingchartcelltypevalname name,
    lower(trim(x.nursingchartvalue)) text_value,
    CASE WHEN trim(x.nursingchartvalue) ~ '^-?[0-9]+([.][0-9]+)?([[:space:]]|$)'
    THEN substring(trim(x.nursingchartvalue) FROM '^-?[0-9]+(?:[.][0-9]+)?')::double precision END value
    FROM c JOIN nursecharting x ON x.patientunitstayid=c.id
    AND x.nursingchartoffset>=1080 AND x.nursingchartoffset<1440
    WHERE lower(x.nursingchartcelltypevallabel||' '||x.nursingchartcelltypevalname) ~ '(glasgow|gcs|rass|richmond|sedation)')
    SELECT id,
    percentile_cont(.5) WITHIN GROUP(ORDER BY value) FILTER(WHERE label='Glasgow coma score' AND name='Eyes' AND value BETWEEN 1 AND 4) eye,
    percentile_cont(.5) WITHIN GROUP(ORDER BY value) FILTER(WHERE label='Glasgow coma score' AND name='Motor' AND value BETWEEN 1 AND 6) motor,
    max(CASE WHEN label='Glasgow coma score' AND name='Verbal' AND
    (text_value ~ '(ett|intubat|unable|trach)' OR value=0) THEN 1 ELSE 0 END) verbal_unassessable_record,
    percentile_cont(.5) WITHIN GROUP(ORDER BY value) FILTER(WHERE label='RASS' AND name='Value' AND value BETWEEN -5 AND 4) rass,
    count(*) FILTER(WHERE label='RASS' AND name='Value') rass_records,
    percentile_cont(.5) WITHIN GROUP(ORDER BY value) FILTER(WHERE
    ((label='Glasgow coma score' AND name='GCS Total') OR (label='Score (Glasgow Coma Scale)' AND name='Value'))
    AND value BETWEEN 3 AND 15) total_gcs_for_coverage_only
    FROM raw GROUP BY id"""

def drugs_sql(db):
    if db == 'mimiciv':
        return p.screen.M_BASE + """ SELECT c.id,
        max(CASE WHEN x.itemid IN(221668,222168,225150,229420,221712) THEN 1 ELSE 0 END) sedative_record,
        max(CASE WHEN x.itemid IN(221744,225942,225972) THEN 1 ELSE 0 END) opioid_record
        FROM c JOIN mimiciv_icu.inputevents x ON x.stay_id=c.id
        AND x.starttime<c.t0+interval '24 hour' AND (x.endtime>c.t0+interval '18 hour'
        OR (x.starttime=x.endtime AND x.starttime>=c.t0+interval '18 hour'))
        WHERE x.itemid IN(221668,222168,225150,229420,221712,221744,225942,225972)
        AND (x.statusdescription IS NULL OR x.statusdescription<>'Rewritten')
        AND (x.amount>0 OR x.rate>0) GROUP BY c.id"""
    return p.screen.E_BASE + """ SELECT c.id,
    max(CASE WHEN lower(x.drugname) ~ '(propofol|midazolam|versed|dexmedetomidine|precedex|ketamine)' THEN 1 ELSE 0 END) sedative_record,
    max(CASE WHEN lower(x.drugname) ~ '(fentanyl|morphine|hydromorphone)' THEN 1 ELSE 0 END) opioid_record
    FROM c JOIN infusiondrug x ON x.patientunitstayid=c.id AND x.infusionoffset>=1080 AND x.infusionoffset<1440
    WHERE CASE WHEN trim(x.drugrate) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(x.drugrate)::double precision>0 ELSE false END
    AND lower(x.drugname) ~ '(propofol|midazolam|versed|dexmedetomidine|precedex|ketamine|fentanyl|morphine|hydromorphone)'
    GROUP BY c.id"""

def support_sql(db):
    if db == 'mimiciv':
        return p.screen.M_BASE + """, flags AS (
        SELECT c.id,CASE WHEN x.ventilation_status IN('InvasiveVent','Tracheostomy') THEN 4
        WHEN x.ventilation_status IN('NonInvasiveVent','HFNC') THEN 3
        WHEN x.ventilation_status='SupplementalOxygen' THEN 2 ELSE 1 END support_class
        FROM c JOIN mimiciv_derived.ventilation x ON x.stay_id=c.id
        AND x.starttime<c.t0+interval '24 hour' AND x.endtime>c.t0+interval '18 hour'
        UNION ALL
        SELECT c.id,CASE WHEN greatest(coalesce(x.o2_flow,0),coalesce(x.o2_flow_additional,0))>0 THEN 2 ELSE 1 END
        FROM c JOIN mimiciv_derived.oxygen_delivery x ON x.stay_id=c.id
        AND x.charttime>=c.t0+interval '18 hour' AND x.charttime<c.t0+interval '24 hour')
        SELECT id,max(support_class) support_class FROM flags GROUP BY id"""
    return p.screen.E_BASE + """, flags AS (
    SELECT c.id,CASE WHEN lower(trim(x.airwaytype)) IN('oral ett','nasal ett','tracheostomy') THEN 4 ELSE 1 END support_class
    FROM c JOIN respiratorycare x ON x.patientunitstayid=c.id AND x.respcarestatusoffset>=1080 AND x.respcarestatusoffset<1440
    UNION ALL
    SELECT c.id,CASE WHEN
    (x.cplgroup='Airway' AND x.cplitemvalue IN('Intubated/oral ETT','Intubated/nasal ETT','Intubated/oral ETT - difficult','Intubated/nasal ETT - difficult'))
    OR (x.cplgroup='Ventilation' AND x.cplitemvalue IN('Ventilated - with daily extubation evaluation',
    'Ventilated - with no daily extubation trial','Ventilated - rapid wean/extubation','Ventilated - chronic dependency')) THEN 4
    WHEN lower(x.cplitemvalue) ~ '(non.?invasive|bipap|bi-pap|high.?flow)' THEN 3 ELSE 1 END
    FROM c JOIN careplangeneral x ON x.patientunitstayid=c.id AND x.cplitemoffset>=1080 AND x.cplitemoffset<1440
    WHERE x.cplgroup IN('Airway','Ventilation')
    UNION ALL
    SELECT c.id,CASE WHEN lower(x.treatmentstring) LIKE '%|mechanical ventilation%' AND lower(x.treatmentstring) !~ '(non-invasive|noninvasive)' THEN 4
    WHEN lower(x.treatmentstring) ~ '(non.?invasive ventilation|bipap|bi-pap|high.?flow)' THEN 3 ELSE 1 END
    FROM c JOIN treatment x ON x.patientunitstayid=c.id AND x.treatmentoffset>=1080 AND x.treatmentoffset<1440
    WHERE lower(x.treatmentstring) ~ '(ventilation|oxygen|airway|bipap|bi-pap)'
    UNION ALL
    SELECT c.id,CASE WHEN lower(x.respchartvaluelabel) ~ '(endotracheal|ett|et tube|tube size)' THEN 4
    WHEN lower(x.respchartvaluelabel) ~ '(non-invasive|^niv)' THEN 3
    WHEN x.respchartvaluelabel IN('O2 Device','Oxygen Delivery Method','Respiratory Device') AND lower(x.respchartvalue) ~ '(ett|endotracheal|trach)' THEN 4
    WHEN x.respchartvaluelabel IN('O2 Device','Oxygen Delivery Method','Respiratory Device') AND lower(x.respchartvalue) ~ '(bipap|bi-pap|cpap|high.?flow|hfnc|non.?invasive)' THEN 3
    WHEN x.respchartvaluelabel IN('O2 Device','Oxygen Delivery Method','Respiratory Device') AND lower(x.respchartvalue) ~ '(cannula|mask|oxygen|nasal)' THEN 2
    WHEN x.respchartvaluelabel IN('LPM O2','Oxygen Flow Rate') AND
    CASE WHEN trim(x.respchartvalue) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(x.respchartvalue)::double precision>0 ELSE false END THEN 2
    ELSE 1 END
    FROM c JOIN respiratorycharting x ON x.patientunitstayid=c.id AND x.respchartoffset>=1080 AND x.respchartoffset<1440)
    SELECT id,max(support_class) support_class FROM flags GROUP BY id"""

def encode(d):
    return d.with_columns(pl.col('verbal_unassessable_record','sedative_record','opioid_record','support_class').fill_null(0)).with_columns(
        (pl.col('eye')<4).fill_null(False).cast(pl.Int32).alias('eye_below_max'),
        pl.col('eye').is_null().cast(pl.Int32).alias('eye_missing'),
        (pl.col('motor')<6).fill_null(False).cast(pl.Int32).alias('motor_below_max'),
        pl.col('motor').is_null().cast(pl.Int32).alias('motor_missing'),
        *[(pl.col('support_class')==i).cast(pl.Int32).alias(name) for i,name in enumerate(
            ['support_other','support_oxygen','support_noninvasive','support_invasive'],1)])

def design(d, adjusted, cox=False):
    x,names = st.design(d,'all_flexible_current')
    absent = []
    if adjusted:
        for name in CONTEXT:
            if d[name].n_unique()==1:
                absent.append(name)
            else:
                x=np.column_stack([x,d[name].to_numpy()]); names.append(name)
    if cox: x,names=x[:,1:],names[1:]
    assert np.isfinite(x).all()
    assert np.linalg.matrix_rank(x)==x.shape[1]
    return x,names,absent

def estimate(d, db, name, adjusted, cox=False):
    x,names,absent = design(d,adjusted,cox)
    y = d['documented_event' if cox else 'hospital_death'].to_numpy().astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if cox:
            model=PHReg(d['followup_hours'].to_numpy(),x,status=y,ties='breslow')
            fitted=model.fit(disp=False,maxiter=100)
            cov,undefined=r.covariance(model,fitted.params,d)
            gradient=float(np.max(np.abs(model.score(fitted.params))))
            assert gradient<1e-3
        else:
            fitted=sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=100)
            assert fitted.converged
            people=np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
            hospitals=np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
            cov=cov_cluster_2groups(fitted,hospitals,people)[0] if db=='eicu' else cov_cluster(fitted,people)
            gradient=float(np.max(np.abs(fitted.model.score(fitted.params))))
            undefined=0
    j=names.index(st.MEAN); beta=float(fitted.params[j]); se=float(np.sqrt(cov[j,j]))
    assert np.isfinite(fitted.params).all() and np.isfinite(se) and se>0
    other=np.delete(x,j,axis=1)
    if cox: other=np.column_stack([np.ones(d.height),other])
    v=x[:,j]; resid=v-other@np.linalg.lstsq(other,v,rcond=None)[0]
    id_hash=hashlib.sha256(d.sort('id')['id'].to_numpy().tobytes()).hexdigest()
    return {'id':name,'database':db,'endpoint':'documented_reacceleration' if cox else 'hospital_death',
        'adjusted_clinical_block':adjusted,'n':d.height,'people':d['patient_cluster'].n_unique(),
        'hospitals':d['hospital_cluster'].n_unique(),'events':int(y.sum()),'case_set_sha256':id_hash,
        'beta':beta,'robust_se':se,'effect_measure':'HR' if cox else 'OR','effect':float(np.exp(beta)),
        'CI95':np.exp(beta+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(beta/se))),
        'rank':x.shape[1],'parameters':names,'structurally_constant_context_not_estimated':absent,
        'history_vif':float(((v-v.mean())**2).sum()/(resid**2).sum()),'max_score_gradient':gradient,
        'warning_classes':sorted(set(type(w.message).__name__ for w in caught)),
        'undefined_pre_event_score_rows':undefined,'PH_full_audit_completed':False if cox else None,
        'interpretation':'explanatory_conditional_association_not_causal_mediation_or_intervention'}

def cohort(conn,db,log):
    base=p.screen.M_BASE if db=='mimiciv' else p.screen.E_BASE
    c=p.timed_read(conn,base+' SELECT * FROM c',db+'_context_original_landmark',log)
    h=p.timed_read(conn,r.rr_sql(db),db+'_context_RR_only0_72',log)
    sql=p.screen.hourly_sql(db)
    sql=sql.replace('v.charttime>=c.t0 ',"v.charttime>=c.t0+interval '18 hour' ") if db=='mimiciv' else sql.replace('v.chartoffset>=0 ','v.chartoffset>=1080 ')
    late=p.timed_read(conn,sql,db+'_context_late_vitals',log).with_columns(pl.lit(None,dtype=pl.Float64).alias('fio2'))
    features=p.screen.features(late).select('id','hr_late','map_late','spo2_late','temp_late')
    f=h.filter(pl.col('hour')<24).group_by('id').agg(
        pl.col('rr').filter(pl.col('hour')<18).drop_nulls().len().alias('n_early_rr'),
        pl.col('rr').filter(pl.col('hour')>=18).drop_nulls().len().alias('n_late_rr'),
        (pl.col('rr').filter(pl.col('hour')<18).mean()/5).alias(st.MEAN),
        ((pl.col('rr')>24).filter((pl.col('hour')<18)&pl.col('rr').is_not_null()).mean()/.25).alias(p.comp.EXP),
        pl.col('rr').filter(pl.col('hour')>=18).median().alias('rr_late'),
        pl.col('rr').filter(pl.col('hour')>=18).min().alias('late_min'),
        pl.col('rr').filter(pl.col('hour')>=18).max().alias('late_max'))
    support=p.timed_read(conn,p.screen.support_sql(db),db+'_context_original_score_support',log)
    d=c.join(f,on='id',how='left',validate='1:1').join(features,on='id',how='left',validate='1:1').join(support,on='id',how='left',validate='1:1')
    q=dict(id='Q04',minimum_early_hours=12,minimum_late_hours=4)
    d=p.screen.subset(d,q).drop_nulls(st.FULL+[st.MEAN,p.comp.EXP])
    assert d['id'].n_unique()==d.height
    if db=='eicu':
        flags=p.timed_read(conn,p.comp.VENT_SQL,db+'_context_original_multisource_flag',log)
        d=d.join(flags,on='id',how='left',validate='1:1').with_columns(pl.col('mv_refined').alias('mv_recorded'))
    d=d.with_columns(((pl.col('late_min')>=12)&(pl.col('late_max')<=20)).alias('observed_stable'))
    return d.sort('id'),h
