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

import scipy

from scipy.stats import norm, t

import statsmodels

import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

OUT = Path(__file__).resolve().parent

spec = spec_from_file_location('probe', OUT / '10_bounded_association_probe.py')

probe = module_from_spec(spec)

spec.loader.exec_module(probe)

VARIABLES = ['hr', 'map', 'dbp', 'pp', 'rr', 'spo2', 'temp', 'fio2']

TARGETS = {'Q01': 'dbp', 'Q02': 'pp', 'Q03': 'fio2', 'Q04': 'rr', 'Q05': 'hr', 'Q07': 'temp', 'Q08': 'pp'}

M_BASE = """WITH ranked AS (
 SELECT i.*,row_number() OVER(PARTITION BY i.hadm_id ORDER BY i.icu_intime,i.stay_id) rn
 FROM mimiciv_derived.icustay_detail i WHERE admission_age>=18
), c AS MATERIALIZED (
 SELECT i.stay_id id,i.subject_id patient_cluster,1 hospital_cluster,i.icu_intime t0,
 i.admission_age::double precision age,CASE WHEN i.gender='M' THEN 1 WHEN i.gender='F' THEN 0 END male,
 a.hospital_expire_flag hospital_death FROM ranked i JOIN mimiciv_hosp.admissions a USING(hadm_id)
 WHERE rn=1 AND i.icu_outtime>i.icu_intime+interval '24 hour'
 AND (a.deathtime IS NULL OR a.deathtime>i.icu_intime+interval '24 hour')
 AND a.hospital_expire_flag IN(0,1))"""

E_BASE = """WITH ranked AS (
 SELECT p.*,row_number() OVER(PARTITION BY patienthealthsystemstayid ORDER BY unitvisitnumber,patientunitstayid) rn
 FROM patient p
), c AS MATERIALIZED (
 SELECT patientunitstayid id,uniquepid patient_cluster,hospitalid hospital_cluster,0 t0,
 CASE WHEN age IN('> 89','>89') THEN 90 WHEN age ~ '^[0-9]+$' THEN age::int END age,
 CASE WHEN gender='Male' THEN 1 WHEN gender='Female' THEN 0 END male,
 CASE WHEN hospitaldischargestatus='Expired' THEN 1 ELSE 0 END hospital_death
 FROM ranked WHERE rn=1 AND unitdischargeoffset>1440 AND hospitaldischargeoffset>1440
 AND hospitaldischargestatus IN('Alive','Expired')
 AND (age IN('> 89','>89') OR (age ~ '^[0-9]+$' AND age::int>=18)))"""

def valid(name, low, high):
    return f'CASE WHEN {name} BETWEEN {low} AND {high} THEN {name}::double precision END'

def hourly_sql(db):
    if db == 'mimiciv':
        base = M_BASE
        source = """SELECT c.id,floor(extract(epoch FROM (v.charttime-c.t0))/3600)::int AS hour,
        v.heart_rate hr,v.mbp map,v.sbp,v.dbp,v.resp_rate rr,v.spo2,v.temperature temp
        FROM c JOIN mimiciv_derived.vitalsign v ON v.stay_id=c.id
        AND v.charttime>=c.t0 AND v.charttime<c.t0+interval '24 hour'"""
    else:
        base = E_BASE
        bp_ok = "v.ibp_systolic>v.ibp_diastolic AND v.ibp_systolic BETWEEN 50 AND 260 AND v.ibp_diastolic BETWEEN 20 AND 160 AND v.ibp_mean BETWEEN v.ibp_diastolic AND v.ibp_systolic AND v.ibp_mean BETWEEN 30 AND 180"
        source = f"""SELECT c.id,floor(v.chartoffset/60.0)::int AS hour,
        v.heartrate hr,CASE WHEN {bp_ok} THEN v.ibp_mean ELSE v.nibp_mean END map,
        CASE WHEN {bp_ok} THEN v.ibp_systolic ELSE v.nibp_systolic END sbp,
        CASE WHEN {bp_ok} THEN v.ibp_diastolic ELSE v.nibp_diastolic END dbp,
        v.respiratoryrate rr,v.spo2,v.temperature temp FROM c JOIN pivoted_vital v ON v.patientunitstayid=c.id
        AND v.chartoffset>=0 AND v.chartoffset<1440"""
    bp = 'sbp>dbp AND sbp BETWEEN 50 AND 260 AND dbp BETWEEN 20 AND 160 AND map BETWEEN dbp AND sbp AND map BETWEEN 30 AND 180 AND (sbp-dbp) BETWEEN 5 AND 200'
    fields = {'hr': valid('hr',25,220), 'map': valid('map',30,180), 'rr': valid('rr',4,60),
              'spo2': valid('spo2',50,100), 'temp': valid('temp',30,43),
              'dbp': f'CASE WHEN {bp} THEN dbp::double precision END',
              'pp': f'CASE WHEN {bp} THEN (sbp-dbp)::double precision END'}
    medians = ','.join(f'percentile_cont(0.5) WITHIN GROUP(ORDER BY {v}) {k}' for k, v in fields.items())
    return base + ', raw AS (' + source + ') SELECT id,hour,' + medians + ' FROM raw GROUP BY id,hour'

def features(h):
    rules = {'dbp_low_25': ('dbp', pl.col('dbp') < 50), 'pp_narrow_25': ('pp', pl.col('pp') < 30),
             'pp_wide_25': ('pp', pl.col('pp') > 80), 'rr_high_25': ('rr', pl.col('rr') > 24),
             'hr_high_25': ('hr', pl.col('hr') >= 100), 'temp_low_25': ('temp', pl.col('temp') < 36),
             'fio2_high_25': ('fio2', pl.col('fio2') >= 60)}
    expr = []
    for var in VARIABLES:
        expr.extend([pl.col(var).filter(pl.col('hour') < 18).drop_nulls().len().alias('n_early_' + var),
                     pl.col(var).filter(pl.col('hour') >= 18).drop_nulls().len().alias('n_late_' + var),
                     pl.col(var).filter(pl.col('hour') >= 18).median().alias(var + '_late')])
    for name, (var, rule) in rules.items():
        expr.append((rule.filter((pl.col('hour') < 18) & pl.col(var).is_not_null()).mean() / .25).alias(name))
    return h.group_by('id').agg(expr)

def support_sql(db):
    if db == 'mimiciv':
        return M_BASE + """, ps AS (SELECT c.id,1 pressor_recorded FROM c JOIN mimiciv_derived.vasoactive_agent v
        ON v.stay_id=c.id AND v.starttime<c.t0+interval '24 hour' AND v.endtime>c.t0
        WHERE greatest(coalesce(v.dopamine,0),coalesce(v.epinephrine,0),coalesce(v.norepinephrine,0),
        coalesce(v.phenylephrine,0),coalesce(v.vasopressin,0))>0 GROUP BY c.id),
        mv AS (SELECT c.id,1 mv_recorded FROM c JOIN mimiciv_derived.ventilation v
        ON v.stay_id=c.id AND v.starttime<c.t0+interval '24 hour' AND v.endtime>c.t0
        WHERE ventilation_status='InvasiveVent' GROUP BY c.id)
        SELECT c.id,coalesce(ps.pressor_recorded,0) pressor_recorded,coalesce(mv.mv_recorded,0) mv_recorded,
        s.sofa::double precision admission_severity FROM c LEFT JOIN ps USING(id) LEFT JOIN mv USING(id)
        LEFT JOIN mimiciv_derived.first_day_sofa s ON s.stay_id=c.id"""
    return E_BASE + """, ps AS (SELECT c.id,1 pressor_recorded FROM c JOIN infusiondrug v
    ON v.patientunitstayid=c.id AND v.infusionoffset>=0 AND v.infusionoffset<1440
    WHERE lower(drugname) ~ '(norepinephrine|noradrenaline|epinephrine|adrenaline|phenylephrine|vasopressin|dopamine)'
    AND CASE WHEN trim(drugrate) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(drugrate)::double precision>0 ELSE false END GROUP BY c.id),
    mv AS (SELECT c.id,1 mv_recorded FROM c JOIN respiratorycare v ON v.patientunitstayid=c.id
    AND v.respcarestatusoffset>=0 AND v.respcarestatusoffset<1440 WHERE lower(airwaytype) IN('oral ett','nasal ett') GROUP BY c.id),
    sv AS (SELECT c.id,CASE WHEN count(DISTINCT s.acutephysiologyscore) FILTER(WHERE s.acutephysiologyscore>=0)=1
    THEN max(s.acutephysiologyscore) FILTER(WHERE s.acutephysiologyscore>=0) END::double precision admission_severity
    FROM c LEFT JOIN apachepatientresult s ON s.patientunitstayid=c.id GROUP BY c.id)
    SELECT c.id,coalesce(ps.pressor_recorded,0) pressor_recorded,coalesce(mv.mv_recorded,0) mv_recorded,
    sv.admission_severity FROM c LEFT JOIN ps USING(id) LEFT JOIN mv USING(id) JOIN sv USING(id)"""

def subset(d, q):
    var = TARGETS[q['id']]
    x = d.filter(pl.col('n_early_' + var) >= q['minimum_early_hours'],
                 pl.col('n_late_' + var) >= q['minimum_late_hours'])
    if q['id'] == 'Q01':
        return x.filter(pl.col('map_late') >= 65, pl.col('dbp_late') >= 50)
    if q['id'] in ['Q02', 'Q08']:
        return x.filter(pl.col('map_late') >= 65, pl.col('pp_late').is_between(30,80))
    if q['id'] == 'Q03':
        return x.filter(pl.col('spo2_late') >= 94, pl.col('fio2_late').is_not_null())
    if q['id'] == 'Q04':
        return x.filter(pl.col('rr_late').is_between(12,20))
    if q['id'] == 'Q05':
        return x.filter(pl.col('hr_late').is_between(60,100), pl.col('map_late') >= 65)
    return x.filter(pl.col('temp_late').is_between(36,37.5))
