import hashlib

import json

import sys

import time

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location("q04stability", ROOT / "41_Q04_current_stability.py")

st = module_from_spec(spec)

spec.loader.exec_module(st)

screen, comp = st.screen, st.comp

def timed_read(conn, sql, name, log):
    started = time.monotonic()
    d = screen.probe.read(conn, sql)
    log.append({"query": name, "seconds": round(time.monotonic()-started, 3), "returned_rows": d.height, "sql_sha256": hashlib.sha256(sql.encode()).hexdigest()})
    print(name, "read and kept in local RAM", flush=True)
    return d

def future_sql(db):
    sql = screen.hourly_sql(db)
    if db == "mimiciv":
        sql = sql.replace("FROM c JOIN mimiciv_derived.vitalsign v", "FROM c JOIN mimiciv_derived.icustay_detail e ON e.stay_id=c.id JOIN mimiciv_hosp.admissions a ON a.hadm_id=e.hadm_id JOIN mimiciv_derived.vitalsign v")
        sql = sql.replace("v.charttime<c.t0+interval '24 hour'", "v.charttime<least(c.t0+interval '72 hour',e.icu_outtime,coalesce(a.deathtime,c.t0+interval '72 hour'))")
    else:
        sql = sql.replace("FROM c JOIN pivoted_vital v", "FROM c JOIN patient e ON e.patientunitstayid=c.id JOIN pivoted_vital v")
        sql = sql.replace("v.chartoffset<1440", "v.chartoffset<least(4320,e.unitdischargeoffset,CASE WHEN e.hospitaldischargestatus='Expired' THEN e.hospitaldischargeoffset ELSE 4320 END)")
    return sql

def exit_sql(db):
    if db == "mimiciv":
        return screen.M_BASE + """ SELECT c.id,
        extract(epoch FROM (e.icu_outtime-c.t0))/3600.0 unit_exit_hour,
        extract(epoch FROM (a.deathtime-c.t0))/3600.0 known_death_hour
        FROM c JOIN mimiciv_derived.icustay_detail e ON e.stay_id=c.id
        JOIN mimiciv_hosp.admissions a ON a.hadm_id=e.hadm_id"""
    return screen.E_BASE + """ SELECT c.id,e.unitdischargeoffset/60.0 unit_exit_hour,
    CASE WHEN e.unitdischargestatus='Expired' THEN e.unitdischargeoffset/60.0
    WHEN e.hospitaldischargestatus='Expired' THEN e.hospitaldischargeoffset/60.0 END known_death_hour
    FROM c JOIN patient e ON e.patientunitstayid=c.id"""

def current_sql(db):
    if db == "mimiciv":
        return screen.M_BASE + """, g AS (
        SELECT c.id,count(*) n_gcs,count(*) FILTER(WHERE v.gcs BETWEEN 3 AND 15) n_gcs_numeric,
        count(*) FILTER(WHERE v.gcs_unable=1) n_gcs_unable
        FROM c JOIN mimiciv_derived.gcs v ON v.stay_id=c.id
        AND v.charttime>=c.t0+interval '18 hour' AND v.charttime<c.t0+interval '24 hour' GROUP BY c.id),
        v AS (SELECT c.id,count(*) n_support,
        count(*) FILTER(WHERE ventilation_status='InvasiveVent') n_invasive_late,
        count(*) FILTER(WHERE ventilation_status='InvasiveVent' AND starttime<=c.t0+interval '24 hour' AND endtime>c.t0+interval '24 hour') n_invasive_at24
        FROM c JOIN mimiciv_derived.ventilation x ON x.stay_id=c.id
        AND x.starttime<c.t0+interval '24 hour' AND x.endtime>c.t0+interval '18 hour' GROUP BY c.id),
        s AS (SELECT c.id,count(*) n_vent_setting,
        count(*) FILTER(WHERE respiratory_rate_set IS NOT NULL) n_set_rr,
        count(*) FILTER(WHERE respiratory_rate_spontaneous IS NOT NULL) n_spont_rr,
        count(*) FILTER(WHERE fio2 IS NOT NULL) n_fio2
        FROM c JOIN mimiciv_derived.ventilator_setting x ON x.stay_id=c.id
        AND x.charttime>=c.t0+interval '18 hour' AND x.charttime<c.t0+interval '24 hour' GROUP BY c.id),
        z AS (SELECT c.id,
        count(*) FILTER(WHERE x.itemid IN(221668,222168,225150,229420,221712)) n_sedative_admin,
        count(*) FILTER(WHERE x.itemid IN(221744,225942,225972)) n_opioid_admin
        FROM c JOIN mimiciv_icu.inputevents x ON x.stay_id=c.id
        AND x.starttime<c.t0+interval '24 hour' AND x.endtime>c.t0+interval '18 hour'
        WHERE x.itemid IN(221668,222168,225150,229420,221712,221744,225942,225972)
        AND (x.statusdescription IS NULL OR x.statusdescription<>'Rewritten')
        AND (x.amount>0 OR x.rate>0) GROUP BY c.id)
        SELECT c.id,coalesce(g.n_gcs,0) n_gcs,coalesce(g.n_gcs_numeric,0) n_gcs_numeric,
        coalesce(g.n_gcs_unable,0) n_gcs_unable,coalesce(v.n_support,0) n_support,
        coalesce(v.n_invasive_late,0) n_invasive_late,coalesce(v.n_invasive_at24,0) n_invasive_at24,
        coalesce(s.n_vent_setting,0) n_vent_setting,coalesce(s.n_set_rr,0) n_set_rr,
        coalesce(s.n_spont_rr,0) n_spont_rr,coalesce(s.n_fio2,0) n_fio2,
        coalesce(z.n_sedative_admin,0) n_sedative_admin,coalesce(z.n_opioid_admin,0) n_opioid_admin
        FROM c LEFT JOIN g USING(id) LEFT JOIN v USING(id) LEFT JOIN s USING(id) LEFT JOIN z USING(id)"""
    return screen.E_BASE + """, g AS (
    SELECT c.id,count(*) FILTER(WHERE lower(x.nursingchartcelltypevallabel||' '||x.nursingchartcelltypevalname) ~ '(glasgow|gcs)') n_gcs,
    count(*) FILTER(WHERE lower(x.nursingchartcelltypevalname) ~ '(total|glasgow)' AND trim(x.nursingchartvalue) ~ '^[0-9]+([.][0-9]+)?$'
    AND CASE WHEN trim(x.nursingchartvalue) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(x.nursingchartvalue)::double precision BETWEEN 3 AND 15 ELSE false END) n_gcs_numeric,
    count(*) FILTER(WHERE lower(x.nursingchartcelltypevallabel||' '||x.nursingchartcelltypevalname) ~ '(rass|richmond|sedation)') n_sedation_scale
    FROM c JOIN nursecharting x ON x.patientunitstayid=c.id AND x.nursingchartoffset>=1080 AND x.nursingchartoffset<1440
    WHERE lower(x.nursingchartcelltypevallabel||' '||x.nursingchartcelltypevalname) ~ '(glasgow|gcs|rass|richmond|sedation)' GROUP BY c.id),
    v AS (SELECT c.id,count(*) n_resp_care,count(*) FILTER(WHERE lower(trim(x.airwaytype)) IN('oral ett','nasal ett')) n_ett_late,
    count(*) FILTER(WHERE x.ventstartoffset<=1440 AND (x.ventendoffset>1440 OR x.ventendoffset IS NULL)
    AND lower(trim(x.airwaytype)) IN('oral ett','nasal ett')) n_ett_interval_at24
    FROM c JOIN respiratorycare x ON x.patientunitstayid=c.id AND x.respcarestatusoffset>=1080 AND x.respcarestatusoffset<1440 GROUP BY c.id),
    s AS (SELECT c.id,count(*) n_resp_setting,
    count(*) FILTER(WHERE lower(x.respchartvaluelabel) ~ '(fio2|inspired oxygen)') n_fio2,
    count(*) FILTER(WHERE lower(x.respchartvaluelabel) ~ '(total.*rate|rate.*total)') n_total_rr,
    count(*) FILTER(WHERE lower(x.respchartvaluelabel) ~ '(set.*rate|rate.*set)') n_set_rr
    FROM c JOIN respiratorycharting x ON x.patientunitstayid=c.id AND x.respchartoffset>=1080 AND x.respchartoffset<1440 GROUP BY c.id),
    z AS (SELECT c.id,
    count(*) FILTER(WHERE lower(drugname) ~ '(propofol|midazolam|versed|dexmedetomidine|precedex|ketamine)') n_sedative_infusion_record,
    count(*) FILTER(WHERE lower(drugname) ~ '(fentanyl|morphine|hydromorphone)') n_opioid_infusion_record
    FROM c JOIN infusiondrug x ON x.patientunitstayid=c.id AND x.infusionoffset>=1080 AND x.infusionoffset<1440
    WHERE CASE WHEN trim(x.drugrate) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(x.drugrate)::double precision>0 ELSE false END GROUP BY c.id)
    SELECT c.id,coalesce(g.n_gcs,0) n_gcs,coalesce(g.n_gcs_numeric,0) n_gcs_numeric,
    coalesce(g.n_sedation_scale,0) n_sedation_scale,coalesce(v.n_resp_care,0) n_resp_care,
    coalesce(v.n_ett_late,0) n_ett_late,coalesce(v.n_ett_interval_at24,0) n_ett_interval_at24,
    coalesce(s.n_resp_setting,0) n_resp_setting,coalesce(s.n_fio2,0) n_fio2,
    coalesce(s.n_total_rr,0) n_total_rr,coalesce(s.n_set_rr,0) n_set_rr,
    coalesce(z.n_sedative_infusion_record,0) n_sedative_infusion_record,
    coalesce(z.n_opioid_infusion_record,0) n_opioid_infusion_record
    FROM c LEFT JOIN g USING(id) LEFT JOIN v USING(id) LEFT JOIN s USING(id) LEFT JOIN z USING(id)"""

def ventilation_sql(db):
    if db == "mimiciv":
        return screen.M_BASE + """ SELECT c.id,extract(epoch FROM(v.starttime-c.t0))/3600.0 start_hour,
        extract(epoch FROM(v.endtime-c.t0))/3600.0 end_hour
        FROM c JOIN mimiciv_derived.ventilation v ON v.stay_id=c.id
        AND v.starttime<c.t0+interval '72 hour' AND v.endtime>c.t0 WHERE v.ventilation_status='InvasiveVent'"""
    return screen.E_BASE + """ SELECT c.id,x.respcarestatusoffset/60.0 record_hour,
    x.ventstartoffset/60.0 start_hour,x.ventendoffset/60.0 end_hour
    FROM c JOIN respiratorycare x ON x.patientunitstayid=c.id AND x.respcarestatusoffset>=0 AND x.respcarestatusoffset<4320
    WHERE lower(trim(x.airwaytype)) IN('oral ett','nasal ett')"""

def recurrence(h, d):
    future = h.filter(pl.col('hour')>=24, pl.col('hour')<72, pl.col('rr').is_not_null()).join(d.select('id','observation_end','end_type'), on='id', how='inner')
    future = future.filter(pl.col('hour')+1<=pl.col('observation_end')).sort('id','hour')
    pairs = future.with_columns(pl.col('hour').shift(1).over('id').alias('previous_hour'), pl.col('rr').shift(1).over('id').alias('previous_rr'))
    pairs = pairs.filter(pl.col('hour')==pl.col('previous_hour')+1, pl.col('rr')>24, pl.col('previous_rr')>24)
    pairs = pairs.with_columns((pl.col('hour')+1).cast(pl.Float64).alias('confirm_hour'))
    ties = pairs.filter(pl.col('confirm_hour')==pl.col('observation_end'), pl.col('end_type')!='administrative72')
    pairs = pairs.filter((pl.col('confirm_hour')<pl.col('observation_end')) | (pl.col('end_type')=='administrative72'))
    first = pairs.group_by('id').agg(pl.col('confirm_hour').min().alias('rr_recurrence_hour'))
    return future, first, ties['id'].n_unique()

def count_value(n):
    return int(n) if n==0 or n>=10 else '<10'

def profile(d, h, current, vents, db):
    future, first, ties = recurrence(h, d)
    out = {'admissions': d.height, 'people': d['patient_cluster'].n_unique(), 'hospitals': d['hospital_cluster'].n_unique(),
           'hospital_deaths_original': int(d['hospital_death'].sum()), 'observed_stable': int(d['observed_stable'].sum()),
           'first_confirmed_RR_reacceleration_count': count_value(first.height), 'end_time_ties_excluded': count_value(ties),
           'end_types': {name:count_value(d.filter(pl.col('end_type')==name).height) for name in ['known_death','ICU_exit_before_known_death','administrative72']},
           'future_coverage': [], 'current_source_coverage': {}, 'ventilation_record_time_audit': {}}
    for start, end in [(24,48),(48,72),(24,72)]:
        risk = d.filter(pl.col('observation_end')>start)
        measured = future.filter(pl.col('hour')>=start, pl.col('hour')<end)
        expected = np.maximum(0, np.minimum(np.floor(risk['observation_end'].to_numpy()), end)-start)
        cover = measured.group_by('id').agg(pl.len().alias('observed'))
        joined = risk.select('id','observation_end').join(cover,on='id',how='left').with_columns(pl.col('observed').fill_null(0))
        proportion = joined['observed'].to_numpy()/np.maximum(expected,1)
        out['future_coverage'].append({'start_hour':start,'end_hour':end,'at_risk_admissions':risk.height,
             'expected_complete_clock_hours':int(expected.sum()),'observed_valid_clock_hours':measured.height,
             'hour_coverage_ratio':float(measured.height/expected.sum()) if expected.sum() else None,
             'no_valid_full_hour':count_value(int((joined['observed'].to_numpy()==0).sum())),
             'at_least_two_valid_hours':count_value(int((joined['observed'].to_numpy()>=2).sum())),
             'coverage_at_least_75pct_of_expected':count_value(int(((expected>=2)&(proportion>=.75)).sum())),
             'recurrence_confirmed_by_window_end':count_value(first.filter(pl.col('rr_recurrence_hour')<=end).height) if start==24 else None})
    observed = current.join(d.select('id'),on='id',how='inner')
    for col in observed.columns:
        if col=='id': continue
        n = observed.filter(pl.col(col)>0).height
        out['current_source_coverage'][col] = {'admissions_with_record':count_value(n),'fraction':float(n/d.height)}
    v = vents.join(d.select('id','observation_end'),on='id',how='inner')
    before = v.filter(pl.col('start_hour')<=24)
    candidate = v.filter(pl.col('start_hour')>24,pl.col('start_hour')<pl.col('observation_end'))
    candidates_without_previous_start = candidate.join(before.select('id').unique(),on='id',how='anti')
    audit = {'admissions_with_ETT_or_invasive_interval_record':count_value(v['id'].n_unique()),
             'candidate_start_after24_before_observation_end':count_value(candidate['id'].n_unique()),
             'candidate_without_recorded_start_at_or_before24':count_value(candidates_without_previous_start['id'].n_unique()),
             'start_missing_rows':count_value(v['start_hour'].null_count()),
             'end_before_start_rows':count_value(v.filter(pl.col('end_hour')<pl.col('start_hour')).height),
             'role':'raw_feasibility_not_verified_new_invasive_support_endpoint'}
    if db=='eicu':
        audit.update(start_zero_rows=count_value(v.filter(pl.col('start_hour')==0).height),
                     start_after_record_rows=count_value(v.filter(pl.col('start_hour')>pl.col('record_hour')).height),
                     recorded_after24_but_started_before_or_at24=count_value(v.filter(pl.col('record_hour')>=24,pl.col('start_hour')<=24)['id'].n_unique()),
                     missing_start_admissions=count_value(v.filter(pl.col('start_hour').is_null())['id'].n_unique()))
    out['ventilation_record_time_audit'] = audit
    stable = d.filter(pl.col('observed_stable'))
    _, stable_first, _ = recurrence(h, stable)
    out['stable_subset_feasibility'] = {'admissions':stable.height,'confirmed_RR_reacceleration':count_value(stable_first.height)}
    return out
