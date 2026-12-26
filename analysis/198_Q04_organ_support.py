import hashlib

import json

import sys

import time

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

s = spec_from_file_location('a48', ROOT / '184_Q04_48h_discordance.py')

a = module_from_spec(s)

s.loader.exec_module(a)

def limitation_sql(db):
    if db == 'mimiciv':
        raw = """SELECT c.id,extract(epoch FROM(x.charttime-c.t0))/3600.0 AS hour,lower(trim(x.value)) value
          FROM c JOIN mimiciv_icu.chartevents x ON x.stay_id=c.id
          WHERE x.itemid IN(223758,228687,229784) AND x.charttime>=c.t0
          AND x.charttime<c.t0+interval '48 hour' AND x.storetime<c.t0+interval '48 hour'"""
    else:
        raw = """SELECT c.id,x.cplitemoffset/60.0 AS hour,lower(trim(x.cplitemvalue)) value
          FROM c JOIN careplangeneral x ON x.patientunitstayid=c.id
          WHERE x.cplgroup='Care Limitation' AND x.cplitemoffset>=0 AND x.cplitemoffset<2880"""
    return a.base(db) + ', raw AS (' + raw + ") SELECT id,hour,value FROM raw"

def limitation_features(x):
    limited = pl.col('value').str.contains('dnr|dnar|dni|do not|no cpr|no intubation|no cardioversion|no vasopressors|no augmentation|no blood|comfort')
    full = pl.col('value').is_in(['full code','full therapy'])
    z = x.with_columns(pl.when(limited).then(2).when(full).then(1).otherwise(0).alias('code'))
    latest = z.group_by('id').agg(pl.col('hour').max().alias('last_hour'))
    last = z.join(latest,on='id',how='left').filter(pl.col('hour') == pl.col('last_hour')).group_by('id').agg(
        pl.col('code').max().alias('code48'),
        ((pl.col('code')==1).any() & (pl.col('code')==2).any()).alias('code48_conflict'))
    ever = z.group_by('id').agg((pl.col('code')==2).any().alias('ever_limited48'))
    return last.join(ever,on='id',validate='1:1')

def nonresp_sql():
    return a.base('mimiciv') + """, scores AS (
      SELECT c.id,CASE WHEN s.endtime<=c.t0+interval '24 hour' THEN 0 ELSE 1 END period,
      extract(epoch FROM(s.endtime-c.t0))/3600.0 AS hour,
      s.coagulation,s.liver,s.cardiovascular,s.cns,s.renal
      FROM c JOIN mimiciv_derived.sofa s ON s.stay_id=c.id
      WHERE s.endtime>c.t0 AND s.endtime<=c.t0+interval '48 hour')
      SELECT id,period,max(hour) last_hour,count(*) n_hours,
      max(coagulation) coag,max(liver) liver,max(cardiovascular) cv,max(cns) cns,max(renal) renal,
      count(coagulation) coag_n,count(liver) liver_n,count(cardiovascular) cv_n,count(cns) cns_n,count(renal) renal_n
      FROM scores GROUP BY id,period"""

def lab_sql(db):
    if db == 'mimiciv':
        parts=[]
        for table,value,label in [('chemistry','creatinine','creatinine'),('enzyme','bilirubin_total','bilirubin'),('complete_blood_count','platelet','platelet')]:
            parts.append(f"""SELECT c.id,extract(epoch FROM(x.charttime-c.t0))/3600.0 AS hour,'{label}'::text label,x.{value} value
              FROM c JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id JOIN mimiciv_derived.{table} x ON x.hadm_id=i.hadm_id
              WHERE x.charttime>=c.t0 AND x.charttime<c.t0+interval '48 hour'""")
        raw=' UNION ALL '.join(parts)
    else:
        raw="""SELECT c.id,x.labresultoffset/60.0 AS hour,
          CASE lower(trim(x.labname)) WHEN 'creatinine' THEN 'creatinine' WHEN 'total bilirubin' THEN 'bilirubin' ELSE 'platelet' END label,
          x.labresult value FROM c JOIN lab x ON x.patientunitstayid=c.id
          WHERE x.labresultoffset>=0 AND x.labresultoffset<2880 AND coalesce(x.labresultrevisedoffset,x.labresultoffset)<2880
          AND lower(trim(x.labname)) IN('creatinine','total bilirubin','platelets x 1000')"""
    return a.base(db) + ', raw AS ('+raw+"""), valid AS (
      SELECT id,hour,label,percentile_cont(.5) WITHIN GROUP(ORDER BY value) value FROM raw
      WHERE (label='creatinine' AND value BETWEEN .1 AND 20) OR (label='bilirubin' AND value BETWEEN .01 AND 100)
      OR (label='platelet' AND value BETWEEN 1 AND 2000) GROUP BY id,hour,label)
      SELECT id,CASE WHEN hour<24 THEN 0 ELSE 1 END period,label,
      CASE WHEN label='platelet' THEN min(value) ELSE max(value) END value,
      max(hour) last_hour,count(*) records FROM valid GROUP BY id,period,label"""

def score(value, label):
    v = pl.col(value)
    if label=='creatinine':
        return pl.when(v>=5).then(4).when(v>=3.5).then(3).when(v>=2).then(2).when(v>=1.2).then(1).otherwise(0)
    if label=='bilirubin':
        return pl.when(v>=12).then(4).when(v>=6).then(3).when(v>=2).then(2).when(v>=1.2).then(1).otherwise(0)
    return pl.when(v<20).then(4).when(v<50).then(3).when(v<100).then(2).when(v<150).then(1).otherwise(0)

def recovery_scores(x, kind):
    domains=['coag','liver','cv','cns','renal'] if kind=='organ' else ['creatinine','bilirubin','platelet']
    if kind=='lab':
        z=[]
        for domain in domains:
            part=x.filter(pl.col('label')==domain)
            part=part.filter((pl.col('period')==0)|(pl.col('last_hour')>=36))
            z.append(part.select('id','period',score('value',domain).alias(domain)))
        x=z[0]
        for v in z[1:]: x=x.join(v,on=['id','period'],how='inner',validate='1:1')
    else:
        x=x.filter(pl.col('last_hour')>=pl.when(pl.col('period')==0).then(23).otherwise(47))
    pairs=None
    for period in [0,1]:
        block=x.filter(pl.col('period')==period).drop_nulls(domains).select('id',*[pl.col(k).alias(f'{kind}{period}_{k}') for k in domains])
        pairs=block if pairs is None else pairs.join(block,on='id',how='inner',validate='1:1')
    pairs=pairs.with_columns(*[pl.sum_horizontal([f'{kind}{j}_{k}' for k in domains]).alias(f'{kind}{j}_sum') for j in [0,1]])
    improved=(pl.col(f'{kind}0_sum')-pl.col(f'{kind}1_sum')>=2)
    for k in domains: improved=improved & (pl.col(f'{kind}1_{k}')<=pl.col(f'{kind}0_{k}'))
    return pairs.with_columns(improved.alias(kind+'_improved'))

def pressor_sql(db):
    if db=='mimiciv':
        return a.base(db)+""" SELECT c.id,
          bool_or(v.starttime<c.t0+interval '24 hour' AND v.endtime>c.t0) initial_pressor,
          max(extract(epoch FROM(v.endtime-c.t0))/3600.0) last_pressor_end,
          bool_or(v.endtime IS NULL OR v.endtime<=v.starttime) invalid_end,
          bool_or(v.starttime<c.t0+interval '48 hour' AND v.endtime>c.t0+interval '42 hour') positive42
          FROM c JOIN mimiciv_derived.vasoactive_agent v ON v.stay_id=c.id
          WHERE v.starttime<c.t0+interval '48 hour' AND (v.endtime>c.t0 OR v.endtime IS NULL)
          AND greatest(v.dopamine,v.epinephrine,v.norepinephrine,v.phenylephrine,v.vasopressin)>0 GROUP BY c.id"""
    return a.base(db)+""", raw AS (
      SELECT c.id,x.infusionoffset/60.0 AS hour,lower(x.drugname) name,
      CASE WHEN trim(x.drugrate) ~ '^([0-9]+([.][0-9]*)?|[.][0-9]+)$' THEN trim(x.drugrate)::double precision END dr,
      CASE WHEN trim(x.infusionrate) ~ '^([0-9]+([.][0-9]*)?|[.][0-9]+)$' THEN trim(x.infusionrate)::double precision END ir
      FROM c JOIN infusiondrug x ON x.patientunitstayid=c.id WHERE x.infusionoffset>=0 AND x.infusionoffset<2880
      AND lower(x.drugname) ~ 'norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine|levophed|neosynephrine'), family AS (
      SELECT *,CASE WHEN name ~ 'norepinephrine|levophed' THEN 'NE' WHEN name ~ 'epinephrine' THEN 'EPI'
      WHEN name ~ 'phenylephrine|neosynephrine' THEN 'PE' WHEN name ~ 'vasopressin' THEN 'VP' ELSE 'DA' END drug,
      CASE WHEN dr>0 OR ir>0 THEN 1 WHEN dr=0 OR ir=0 THEN 0 ELSE -1 END state FROM raw)
      SELECT id,hour,drug,max(state) state FROM family GROUP BY id,hour,drug"""

def pressor_features(x, db):
    if db=='mimiciv':
        return x.with_columns((pl.col('initial_pressor') & ~pl.col('invalid_end') & ~pl.col('positive42') &
            pl.col('last_pressor_end').is_between(24,42,closed='left')).alias('pressor_stopped')).select('id','pressor_stopped')
    # Each drug family that had any positive record must have a later explicit zero.
    family=x.group_by('id','drug').agg(
        ((pl.col('state')==1)&(pl.col('hour')<24)).any().alias('initial_pressor'),
        pl.col('hour').filter(pl.col('state')==1).max().alias('last_positive'),
        pl.col('state').sort_by('hour').last().alias('last_state'),
        pl.col('hour').filter(pl.col('state')==0).max().alias('last_zero'),
        pl.col('hour').filter(pl.col('state')==-1).max().alias('last_unknown'))
    x=x.join(family.select('id','drug','last_positive'),on=['id','drug'],how='left',validate='m:1')
    first_stop=x.filter(pl.col('state')==0,pl.col('hour')>pl.col('last_positive')).group_by('id','drug').agg(pl.col('hour').min().alias('stop_hour'))
    family=family.join(first_stop,on=['id','drug'],how='left',validate='1:1').filter(pl.col('last_positive').is_not_null())
    family=family.with_columns(((pl.col('last_state')==0)&(pl.col('last_zero')>pl.col('last_positive'))&
        (pl.col('last_unknown').is_null()|(pl.col('last_unknown')<pl.col('last_positive')))&
        (pl.col('last_positive')<42)&(pl.col('stop_hour')<42)&(pl.col('last_zero')>=42)).fill_null(False).alias('off'))
    return family.group_by('id').agg((pl.col('initial_pressor').any() & pl.col('off').all() &
        (pl.col('stop_hour').max()>=24)).alias('pressor_stopped'))

def ventilation_sql(db):
    if db=='mimiciv':
        return a.base(db)+""", ext AS (
          SELECT c.id,max(x.starttime) extime FROM c JOIN mimiciv_icu.procedureevents x ON x.stay_id=c.id
          WHERE x.itemid=227194 AND x.starttime>=c.t0+interval '24 hour' AND x.starttime<c.t0+interval '42 hour'
          AND x.storetime<c.t0+interval '48 hour' GROUP BY c.id)
          SELECT c.id,true planned_extubation,
          bool_or(v.starttime<c.t0+interval '24 hour' AND v.endtime>c.t0) initial_invasive,
          bool_or(v.endtime IS NULL OR v.endtime<=v.starttime) invalid_end,
          bool_or(v.starttime<c.t0+interval '48 hour' AND v.endtime>c.t0+interval '42 hour') invasive42
          FROM c JOIN ext ON ext.id=c.id JOIN mimiciv_derived.ventilation v ON v.stay_id=c.id
          WHERE v.ventilation_status='InvasiveVent' AND v.starttime<c.t0+interval '48 hour'
          GROUP BY c.id"""
    return a.base(db)+""" SELECT c.id,
      bool_or(x.ventstartoffset<1440 AND x.ventendoffset>=1440 AND x.ventendoffset<2520 AND x.ventendoffset>x.ventstartoffset
       AND x.respcarestatusoffset>=x.ventendoffset AND lower(x.airwaytype) LIKE '%ett%') documented_end,
      bool_or(x.respcarestatusoffset>=2520 AND lower(x.airwaytype) ~ 'ett|tracheostomy' AND
       (x.ventendoffset IS NULL OR x.ventendoffset>=2520 OR x.ventendoffset<=x.ventstartoffset)) invasive42
      FROM c JOIN respiratorycare x ON x.patientunitstayid=c.id
      WHERE x.respcarestatusoffset>=0 AND x.respcarestatusoffset<2880 GROUP BY c.id"""

def eligible_fit(part):
    if part.height<200: return False
    deaths=int(part['hospital_death'].sum())
    if min(deaths,part.height-deaths)<50: return False
    return all(g.height>=50 and int(g['hospital_death'].sum())>=10 for g in [part.filter(pl.col('rr48_group')==k) for k in [1,3]])


def run(db):
    started=time.monotonic()
    d, load=a.run(db,return_data=True)
    out={'database':db,'exploratory':True,'primary_unchanged':True,'ECG_used':False,'local_only':True,
        'load_audit':load,'query_log':[],'models':[],'held':[],'failures':[],'complete':False}
    def save(): a.save(f'199_{db}_Q04_organ_support_results.json',out)
    def model(name,part,extra=None,family=None):
        desc={'id':name,**a.profile(part),'RR_groups':[{'group':k,**a.profile(part.filter(pl.col('rr48_group')==k))} for k in range(4)]}
        if not eligible_fit(part): out['held'].append({**desc,'reason':'fixed_information_floor','test_family':family});save();return
        try:
            result=a.result(part,db,name,extra=extra)
            result['test_family']=family
            result['RR_group_profiles']=desc['RR_groups']
            out['models'].append(result)
            print(db,name,'completed',flush=True)
        except Exception as error:
            out['failures'].append({'id':name,'error':type(error).__name__,'message':str(error)[:140],'test_family':family})
            print(db,name,'failed',type(error).__name__,flush=True)
        save()
    with a.p.screen.probe.audit.connect(db) as conn:
        assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'
        conn.execute("SET statement_timeout='600s'")
        def read(sql,tag):return a.p.timed_read(conn,sql,db+'_organ_'+tag,out['query_log'])
        codes=read(limitation_sql(db),'code_status')
        out['code_dictionary_used']=codes.group_by('value').agg(pl.len().alias('records')).to_dicts()
        d=d.join(limitation_features(codes),on='id',how='left',validate='1:1').with_columns(
            pl.col('code48').fill_null(0),pl.col('code48_conflict').fill_null(False),pl.col('ever_limited48').fill_null(False))
        d=d.with_columns((pl.col('code48')==2).cast(pl.Int32).alias('limited48'),(pl.col('code48')==0).cast(pl.Int32).alias('unknown_code48'))
        d=d.with_columns(pl.col('ever_limited48').cast(pl.Int32))
        lim=['limited48','unknown_code48','ever_limited48']
        out['code_profiles']=[{'group':j,**a.profile(d.filter(pl.col('code48')==j)),
            'ever_limited':int(d.filter(pl.col('code48')==j)['ever_limited48'].sum())} for j in [0,1,2]]
        out['latest_code_conflicts']=int(d['code48_conflict'].sum())
        out['cohort_reproduction']=a.profile(d)
        model('all48_before_limitation',d)
        model('all48_with_limitation',d,lim)
        model('all48_documented_full',d.filter(pl.col('code48')==1))
        vital=d.filter(pl.col('three_vital_recovery'))
        model('vital_recovery_before_limitation',vital)
        model('vital_recovery_with_limitation',vital,lim)
        model('vital_recovery_documented_full',vital.filter(pl.col('code48')==1),family='recovery')
        labs=read(lab_sql(db),'paired_labs')
        out['paired_lab_availability']=labs.group_by('period','label').agg(pl.col('id').n_unique().alias('stays'),pl.col('records').sum()).to_dicts()
        lab=recovery_scores(labs,'lab')
        blocks=[('lab',lab)]
        if db=='mimiciv':
            raw=read(nonresp_sql(),'raw_nonresp_sofa')
            out['raw_sofa_coverage']=raw.group_by('period').agg(pl.len().alias('stays'),
                *[pl.col(k).is_not_null().sum().alias(k+'_measured') for k in ['coag','liver','cv','cns','renal']]).to_dicts()
            blocks.append(('organ',recovery_scores(raw,'organ')))
        for kind,features in blocks:
            part=d.join(features,on='id',how='inner',validate='1:1')
            sums=[f'{kind}0_sum',f'{kind}1_sum']
            model(kind+'_paired_no_scores',part)
            model(kind+'_paired_with_scores',part,sums+lim)
            recovered=part.filter(pl.col(kind+'_improved'))
            out[kind+'_paired_profile']=a.profile(part)
            out[kind+'_recovered_profile']=a.profile(recovered)
            out[kind+'_score_distribution']=part.group_by(*sums,kind+'_improved').agg(pl.len().alias('n')).to_dicts()
            model(kind+'_improved_no_scores',recovered)
            model(kind+'_improved_with_scores_limitation',recovered,sums+lim,family='recovery')
            model(kind+'_improved_prior_RR_above20',recovered.filter(pl.col(a.st.MEAN)>4),sums+lim,family='recovery')
        press=pressor_features(read(pressor_sql(db),'pressor'),db)
        vent=read(ventilation_sql(db),'ventilation')
        if db=='mimiciv': vent=vent.with_columns((pl.col('planned_extubation')&pl.col('initial_invasive')&~pl.col('invalid_end')&~pl.col('invasive42')).alias('vent_ended'))
        else: vent=vent.with_columns((pl.col('documented_end')&~pl.col('invasive42')).fill_null(False).alias('vent_ended'))
        d=d.join(press,on='id',how='left',validate='1:1').join(vent.select('id','vent_ended'),on='id',how='left',validate='1:1')
        d=d.with_columns((pl.col('pressor_stopped').fill_null(False)&(pl.col('updated_map')>=65)&(pl.col('updated_pressor_recorded')==0)).alias('pressor_stopped'),
            (pl.col('vent_ended').fill_null(False)&pl.col('support_class').is_in([1,2])).alias('vent_ended'))
        for scenario in ['pressor_stopped','vent_ended']:
            part=d.filter(pl.col(scenario))
            out[scenario+'_profile']=a.profile(part)
            model(scenario+'_before_limitation',part)
            model(scenario+'_with_limitation',part,lim,family='recovery')
            model(scenario+'_documented_full',part.filter(pl.col('code48')==1),family='recovery')
        for modifier in ['code48','pressor_stopped','vent_ended']:
            part=d.filter(pl.col('code48')>0) if modifier=='code48' else d.with_columns(pl.col(modifier).cast(pl.Int32))
            if modifier!='code48' and not eligible_fit(d.filter(pl.col(modifier))):
                out['held'].append({'id':'interaction_'+modifier,'reason':'fixed_information_floor','test_family':'interaction'});continue
            try:
                result=a.interaction(part,db,modifier);result['test_family']='interaction';out['models'].append(result)
            except Exception as error:out['failures'].append({'id':'interaction_'+modifier,'error':type(error).__name__,'test_family':'interaction'})
            save()
    out['complete']=not out['failures']
    out['seconds']=time.monotonic()-started

    save();print(db,'finished',len(out['models']),'fits',len(out['held']),'held',len(out['failures']),'failures',flush=True)
