import hashlib

import json

import sys

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

from scipy.special import expit

from statsmodels.duration.survfunc import CumIncidenceRight

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

sp = spec_from_file_location('course_story', ROOT/'97_Q04_story_strengthening.py')

b = module_from_spec(sp)

sp.loader.exec_module(b)

q, p, st = b.q, b.p, b.st

def label_bins(values):
    v = np.asarray(values)
    return np.select([v<12,v<=20,v<=24],[0,1,2],default=3).astype(int)

def historical_runs(h):
    early = h.filter(pl.col('hour')<18,pl.col('rr').is_not_null()).sort('id','hour')
    high = early.filter(pl.col('rr')>24).with_columns(pl.col('hour').diff().over('id').alias('gap'))
    high = high.with_columns((pl.col('gap').fill_null(99)!=1).cast(pl.Int32).cum_sum().over('id').alias('segment'))
    runs = high.group_by('id','segment').agg(pl.len().alias('length')).group_by('id').agg(pl.col('length').max().alias('longest_high_run'))
    return early.group_by('id').agg(
        (pl.col('rr')<12).mean().alias('early_low_fraction'),
        (pl.col('rr')>20).mean().alias('early_above20_fraction'),
        (pl.col('rr')>24).mean().alias('early_above24_fraction'),
        pl.len().alias('observed_early_hours')).join(runs,on='id',how='left').with_columns(
        pl.col('longest_high_run').fill_null(0)).with_columns(
        (pl.col('longest_high_run')/2).alias('longest_high_run2'),
        (pl.col('longest_high_run')>=2).cast(pl.Int32).alias('early_sustained'))

def count(d):
    return {'n':d.height,'deaths':int(d['hospital_death'].sum()),
        'people':d['patient_cluster'].n_unique(),'case_set_sha256':b.case_hash(d)}

def basic_design(d):
    return q.design(d,True)[:2]

def add_groups(x,names,group,reference,levels,label):
    indices=[]
    for value in levels:
        if value==reference: continue
        col=(group==value).astype(float)
        if np.unique(col).size<2: continue
        indices.append(len(names)); x=np.column_stack([x,col]); names=names+[label+str(value)]
    return x,names,indices

def fit(d,x,names,db,name,targets=(),groups=None,indices=()):
    info,beta,cov=b.fit(d,x,names,db,name)
    info['terms']={}
    for target in targets:
        g=np.zeros(len(names)); g[names.index(target)]=1
        info['terms'][target]=b.contrast(beta,cov,g)
    if indices: info['overall_group_test']=b.wald(beta,cov,indices)
    if groups is not None:
        info['groups']=groups
        info['standardized_group_risks']=[]
        baseline=x.copy(); baseline[:,indices]=0
        for label,j in [('reference',None)]+[(names[j],j) for j in indices]:
            xx=baseline.copy()
            if j is not None: xx[:,j]=1
            risk,gradient=b.risk(xx,beta,cov)
            row={'group':label,**risk}
            if j is not None:
                g=np.zeros(len(names)); g[j]=1
                row['OR_vs_reference']=b.contrast(beta,cov,g)
            info['standardized_group_risks'].append(row)
    # Diagnostic only: standardizing columns does not change the fitted model.
    z=x[:,1:]; z=(z-z.mean(axis=0))/np.maximum(z.std(axis=0),1e-12)
    info['standardized_condition_number']=float(np.linalg.cond(np.column_stack([np.ones(len(x)),z])))
    for name0 in targets:
        j=names.index(name0); y=x[:,j]; others=np.delete(x,j,axis=1)
        resid=y-others@np.linalg.lstsq(others,y,rcond=None)[0]
        info.setdefault('target_VIF',{})[name0]=float(((y-y.mean())**2).sum()/(resid**2).sum())
    return info

def update_sql(db,sql):
    base=p.screen.M_BASE if db=='mimiciv' else p.screen.E_BASE
    assert sql.startswith(base)
    tail=sql[len(base):]
    if db=='mimiciv':
        tail=tail.replace("'18 hour'","'42 hour'").replace("'24 hour'","'48 hour'")
    else:
        tail=tail.replace('>=1080','>=2520').replace('<1440','<2880')
    return base+tail

def updated_vitals_sql(db):
    base=p.screen.M_BASE if db=='mimiciv' else p.screen.E_BASE
    tail=p.screen.hourly_sql(db)[len(base):]
    if db=='mimiciv':
        tail=tail.replace('v.charttime>=c.t0 ',"v.charttime>=c.t0+interval '42 hour' ").replace("'24 hour'","'48 hour'")
    else:
        tail=tail.replace('v.chartoffset>=0 ','v.chartoffset>=2520 ').replace('<1440','<2880')
    return base+tail

def sepsis_sql(db):
    if db=='mimiciv':
        return p.screen.M_BASE+""" SELECT c.id,
        max(CASE WHEN s.sepsis3 AND s.sofa_time<c.t0+interval '24 hour'
        AND s.suspected_infection_time<c.t0+interval '24 hour'
        AND s.antibiotic_time<c.t0+interval '24 hour'
        AND s.culture_time<c.t0+interval '24 hour' THEN 1 ELSE 0 END) sepsis_early_record,
        max(CASE WHEN s.sepsis3 AND s.suspected_infection_time<c.t0+interval '24 hour' THEN 1 ELSE 0 END) early_suspicion_any_confirmation,
        count(s.stay_id) sepsis_source_records
        FROM c LEFT JOIN mimiciv_derived.sepsis3 s ON s.stay_id=c.id GROUP BY c.id"""
    return p.screen.E_BASE+""" SELECT c.id,
    max(CASE WHEN a.admitdxenteredoffset>=0 AND a.admitdxenteredoffset<1440
    AND lower(coalesce(a.admitdxpath,'')||' '||coalesce(a.admitdxname,''))
    ~ '(sepsis|septicemia|septicaemia|septic shock)' THEN 1 ELSE 0 END) sepsis_early_record,
    count(a.admissiondxid) FILTER(WHERE a.admitdxenteredoffset>=0 AND a.admitdxenteredoffset<1440) sepsis_source_records
    FROM c LEFT JOIN admissiondx a ON a.patientunitstayid=c.id GROUP BY c.id"""

def joint(d):
    return d.with_columns((pl.col('early_sustained')+2*pl.col('recurrence_by48')).alias('course_group'))

def updated_matrix(d):
    x,names=basic_design(d)
    knots=np.array([13.61111111111111, 16.36111111111111, 18.294117647058822, 22.166666666666668])
    basis=b.rcs(d['updated_rr'].to_numpy(),knots)
    columns={f'updated_rr_rcs{j}':basis[:,j] for j in range(3)}
    for name in ['hr','map','spo2','temp']:
        columns['updated_'+name]=d['updated_'+name].to_numpy()
    for name in q.CONTEXT: columns['updated_'+name]=d['updated_'+name].to_numpy()
    constant=[]
    for name,values in columns.items():
        if np.unique(values).size<2: constant.append(name); continue
        candidate=np.column_stack([x,values])
        if np.linalg.matrix_rank(candidate)==candidate.shape[1]: x=candidate; names=names+[name]
        else: constant.append(name)
    return x,names,constant

def aj_curve(time,event,weights,grid):
    unique,inverse=np.unique(time,return_inverse=True)
    removed=np.bincount(inverse,weights=weights,minlength=len(unique))
    at_risk=np.cumsum(removed[::-1])[::-1]
    increments=np.column_stack([np.bincount(inverse,weights=weights*(event==k),minlength=len(unique)) for k in [1,2,3]])
    hazards=np.divide(increments,at_risk[:,None],out=np.zeros_like(increments),where=at_risk[:,None]>0)
    survival=np.cumprod(np.maximum(0,1-hazards.sum(axis=1)))
    previous=np.r_[1.,survival[:-1]]
    cumulative=np.cumsum(previous[:,None]*hazards,axis=0)
    locations=np.searchsorted(unique,grid,side='right')-1
    answer=np.zeros((len(grid),3)); valid=locations>=0
    answer[valid]=cumulative[locations[valid]]
    assert np.all(answer>=-1e-10) and np.all(answer.sum(axis=1)<=1+1e-8)
    return answer

def cif(d,h,db):
    proc=b.process_data(d,h)
    last=proc['last_pair_end'].to_numpy(); end=proc['observation_end'].to_numpy()
    event=proc['documented_event'].to_numpy().astype(bool)
    cause=np.where(proc['end_type'].to_numpy()=='known_death',2,3)
    terminal=(proc['end_type'].to_numpy()!='administrative72')&(last>=np.floor(end))
    time=np.where(event,proc['rr_recurrence_hour'].fill_null(0).to_numpy(),np.where(terminal,end,last))-24
    status=np.where(event,1,np.where(terminal,cause,0))
    assert np.all(time>0) and np.all(time<=48)
    group=label_bins(proc[st.MEAN].to_numpy()*5)
    people=np.unique(proc['patient_cluster'].to_numpy(),return_inverse=True)[1]
    hospitals=np.unique(proc['hospital_cluster'].to_numpy(),return_inverse=True)[1]
    grid=np.arange(0,49,dtype=float)
    rng=np.random.default_rng(20261016); weights=[]
    # Only bootstrap weights are retained; none are written to disk.
    npeople=people.max()+1; nhosp=hospitals.max()+1
    for _ in range(300):
        w=rng.multinomial(npeople,np.full(npeople,1/npeople))[people].astype(float)
        if db=='eicu': w*=rng.multinomial(nhosp,np.full(nhosp,1/nhosp))[hospitals]
        weights.append(w)
    result={'population':count(proc),'competing_event_counts':{str(k):int((status==k).sum()) for k in range(4)},
        'terminal_rule_addition_vs_previous_Cox':int((~event&terminal&(end>last)).sum()),
        'without_future_adjacent_pair':d.height-proc.height,'old_Cox_not_changed':True,
        'bootstrap':{'replicates':300,'seed':20261016,'clustering':'patient_x_hospital_pigeonhole' if db=='eicu' else 'patient'},
        'curves':[],'interpretation':'unadjusted_recorded_event_CIF_conditional_on_observability_not_physiological_recurrence_probability'}
    for level in range(4):
        mask=group==level; sample=proc.filter(pl.Series(mask))
        if not mask.any(): continue
        point=aj_curve(time[mask],status[mask],np.ones(mask.sum()),grid)
        simulated=np.array([aj_curve(time[mask],status[mask],w[mask],grid) for w in weights if w[mask].sum()>0])
        lo,hi=np.quantile(simulated,[.025,.975],axis=0)
        check=CumIncidenceRight(time[mask],status[mask],freq_weights=np.ones(mask.sum()))
        for k,curve in enumerate(check.cinc):
            locate=np.searchsorted(check.times,grid,side='right')-1
            ref=np.zeros(len(grid)); ok=locate>=0; ref[ok]=curve[locate[ok]]
            assert np.allclose(point[:,k],ref,atol=1e-8)
        result['curves'].append({'historical_group':level,**count(sample),
            'points':[{'hour':float(t+24),'recurrence_CIF':float(v[0]),'recurrence_CI95':[float(l[0]),float(u[0])],
            'death_CIF':float(v[1]),'alive_ICU_exit_CIF':float(v[2]),'at_risk':int((time[mask]>=t).sum())}
            for t,v,l,u in zip(grid,point,lo,hi)]})
    result['statsmodels_point_estimate_agreement']=True
    return result


def save(name, obj):
    (ROOT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=float), encoding='utf-8')

def run(db):
    out={'date':'2026-10-16','database':db,'stage':'exploratory_course_extension',
        'complete':False,'models':[],'failures':[],'query_log':[],
        'patient_rows_exported':False,'ECG_model_used':False,'primary_definitions_or_scores_changed':False}
    def record(info):
        out['models'].append(info); save(f'164_{db}_Q04_course_checkpoint.json',out)
        print(db,info['id'],'aggregate model completed',flush=True)
    def attempt(name,fn):
        try: record(fn())
        except Exception as err:
            out['failures'].append({'id':name,'error_class':type(err).__name__,'message':str(err)[:180]})
            print(db,name,'failed',type(err).__name__,flush=True)
    try:
        with p.screen.probe.audit.connect(db) as conn:
            assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'; out['read_only']=True
            conn.execute("SET statement_timeout='600s'")
            d,h=q.cohort(conn,db,out['query_log'])
            for tag,sql in [('neuro',q.neuro_sql(db)),('drug',q.drugs_sql(db)),('support',q.support_sql(db))]:
                if db=='eicu' and tag=='neuro': sql=sql.replace("FROM '^-?[0-9]+([.][0-9]+)?'","FROM '^-?[0-9.]+'")
                block=p.timed_read(conn,sql,db+'_course_'+tag,out['query_log']); d=d.join(block,on='id',how='left',validate='1:1')
            d=q.encode(d).join(historical_runs(h),on='id',how='left',validate='1:1')
            assert d['observed_early_hours'].min()>=12
            assert np.allclose(d['early_above24_fraction'].to_numpy()/.25,d[p.comp.EXP].to_numpy())


            out['primary_cohort']=count(d)
            x,names=basic_design(d)
            rep=fit(d,x,names,db,'primary_reproduction')
            record(rep)
            group=label_bins(d[st.MEAN].to_numpy()*5)
            out['clinical_groups']=[]
            for level in range(4):
                sub=d.filter(pl.Series(group==level)); row={'level':level,**count(sub)}
                row['hourly_profile']={col:{'mean':sub[col].mean(),'median':sub[col].median()} for col in
                    ['early_low_fraction','early_above20_fraction','early_above24_fraction','longest_high_run','observed_early_hours']}
                out['clinical_groups'].append(row)
            keep=[j for j,n in enumerate(names) if n!=st.MEAN]
            xx,nn,ii=add_groups(x[:,keep],[names[j] for j in keep],group,1,range(4),'history_group_')
            attempt('clinical_history_groups',lambda:fit(d,xx,nn,db,'clinical_history_groups',groups=out['clinical_groups'],indices=ii))
            for extra in [False,True]:
                xx=np.column_stack([x,d[p.comp.EXP].to_numpy()]); nn=names+[p.comp.EXP]
                targets=[p.comp.EXP]
                if extra:
                    xx=np.column_stack([xx,d['longest_high_run2'].to_numpy()]); nn+=['longest_high_run2']; targets+=['longest_high_run2']
                name='pattern_with_run' if extra else 'pattern_mean_and_burden'
                attempt(name,lambda xx=xx,nn=nn,name=name,targets=targets:fit(d,xx,nn,db,name,targets))
            exits=p.timed_read(conn,p.exit_sql(db),db+'_course_exit_times',out['query_log'])
            d=d.join(exits,on='id',how='left',validate='1:1').with_columns(
                pl.min_horizontal(pl.col('unit_exit_hour'),pl.col('known_death_hour').fill_null(float('inf')),pl.lit(72.)).alias('observation_end'))
            d=d.with_columns(pl.when((pl.col('known_death_hour')<=pl.col('unit_exit_hour'))&(pl.col('known_death_hour')<=72)).then(pl.lit('known_death'))
                .when(pl.col('unit_exit_hour')<72).then(pl.lit('ICU_exit_before_known_death')).otherwise(pl.lit('administrative72')).alias('end_type'))
            try: out['competing_CIF']=cif(d,h,db)
            except Exception as err: out['failures'].append({'id':'competing_CIF','error_class':type(err).__name__,'message':str(err)[:180]})
            counts48=h.filter(pl.col('hour')>=24,pl.col('hour')<48,pl.col('rr').is_not_null()).group_by('id').agg(pl.len().alias('observed24_48'))
            c48=d.join(counts48,on='id',how='left',validate='1:1').filter(pl.col('unit_exit_hour')>48,
                pl.col('known_death_hour').is_null()|(pl.col('known_death_hour')>48),pl.col('observed24_48')>=18)
            _,first,_=p.recurrence(h,c48)
            c48=c48.join(first,on='id',how='left',validate='1:1').with_columns((pl.col('rr_recurrence_hour')<=48).fill_null(False).cast(pl.Int32).alias('recurrence_by48'))
            out['bridge48_original']=count(c48)


            xx,nn=basic_design(c48)
            attempt('bridge48_original_reproduction',lambda:fit(c48,xx,nn,db,'bridge48_original_reproduction'))
            uv=p.timed_read(conn,updated_vitals_sql(db),db+'_course_updated_vitals42_48',out['query_log'])
            uv=uv.group_by('id').agg(*[pl.col(v).median().alias('updated_'+v) for v in ['rr','hr','map','spo2','temp']],
                pl.col('rr').drop_nulls().len().alias('updated_RR_hours'))
            for tag,sql in [('neuro',q.neuro_sql(db)),('drug',q.drugs_sql(db)),('support',q.support_sql(db))]:
                if db=='eicu' and tag=='neuro': sql=sql.replace("FROM '^-?[0-9]+([.][0-9]+)?'","FROM '^-?[0-9.]+'")
                block=p.timed_read(conn,update_sql(db,sql),db+'_course_updated_'+tag,out['query_log'])
                uv=uv.join(block,on='id',how='left',validate='1:1')
            uv=q.encode(uv)
            renamed={col:'updated_'+col for col in q.CONTEXT+['eye','motor','support_class']}
            uv=uv.rename(renamed)
            uv=uv.select(['id','updated_RR_hours','updated_rr','updated_hr','updated_map','updated_spo2','updated_temp']+
                ['updated_'+v for v in q.CONTEXT])
            u=joint(c48.join(uv,on='id',how='left',validate='1:1').filter(pl.col('updated_RR_hours')>=4).drop_nulls(
                ['updated_rr','updated_hr','updated_map','updated_spo2','updated_temp']))
            out['bridge48_updated_eligible']=count(u)
            out['bridge48_four_groups']=[{'group':level,**count(u.filter(pl.col('course_group')==level))} for level in range(4)]
            out['updated_context_missing']={col:int(u['updated_'+col].sum()) for col in ['eye_missing','motor_missing']}
            for updated in [False,True]:
                for added in [False,True]:
                    if updated: xx,nn,constant=updated_matrix(u)
                    else: xx,nn=basic_design(u); constant=[]
                    ii=[]
                    if added: xx,nn,ii=add_groups(xx,nn,u['course_group'].to_numpy(),0,range(4),'course_group_')
                    name='bridge48_paired_'+('updated' if updated else 'baseline24')+('_course' if added else '')
                    def action(xx=xx,nn=nn,ii=ii,name=name,constant=constant,added=added):
                        result=fit(u,xx,nn,db,name,groups=out['bridge48_four_groups'] if added else None,indices=ii)
                        result['structurally_redundant_updated_terms']=constant
                        result['48h_auxiliary_not_original24h_population']=True
                        return result
                    attempt(name,action)
            sepsis=p.timed_read(conn,sepsis_sql(db),db+'_course_timequalified_sepsis_context',out['query_log'])
            sd=d.join(sepsis,on='id',how='left',validate='1:1')
            out['sepsis_definition']={'early_time_qualified':True,'equivalent_Sepsis3_between_databases':False,
                'meaning':'MIMIC strict early Sepsis3 with both infection confirmation times available by24; eICU admission diagnostic entry by24',
                'groups':[{'recorded_early_sepsis':i,**count(sd.filter(pl.col('sepsis_early_record')==i))} for i in [0,1]],
                'with_source_record':int((sd['sepsis_source_records']>0).sum()),'not_detected_does_not_prove_absent':True}
            if db=='mimiciv': out['sepsis_definition']['early_suspicion_not_all_confirmed_by24']=int(((sd['early_suspicion_any_confirmation']==1)&(sd['sepsis_early_record']==0)).sum())
            xx,nn=basic_design(sd); indicator=sd['sepsis_early_record'].to_numpy()
            xx=np.column_stack([xx,indicator,indicator*sd[st.MEAN].to_numpy()]); nn+=['sepsis_early_record','history_x_sepsis']
            def sepsis_model():
                info,beta,cov=b.fit(sd,xx,nn,db,'early_sepsis_interaction')
                j=nn.index('history_x_sepsis'); info['interaction']=b.wald(beta,cov,[j]); info['strata']=[]
                for level in [0,1]:
                    g=np.zeros(len(nn)); g[nn.index(st.MEAN)]=1; g[j]=level
                    info['strata'].append({'early_record':level,**b.contrast(beta,cov,g)})
                return info
            attempt('early_sepsis_interaction',sepsis_model)
        out['actual_fits']=len(out['models']); out['planned_GLM_slots']=10

        out['complete']=len(out['models'])==10 and not out['failures']
    except Exception as err:
        out['failures'].append({'id':'run','error_class':type(err).__name__,'message':str(err)[:200]})
        print(db,'run failed',type(err).__name__,flush=True)
    save(f'164_{db}_Q04_course_results.json',out)
    print(db,'finished',out['complete'],'models',len(out['models']),'failures',out['failures'],flush=True)
