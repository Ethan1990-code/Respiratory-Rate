import sys,time,runpy,json,hashlib,inspect,warnings,os
from pathlib import Path
import polars as pl,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import expit
from scipy.stats import norm
from patsy import dmatrix
R=Path(__file__).resolve().parent; P=R; db=sys.argv[1] if len(sys.argv)>1 else None
m=runpy.run_path(str(P/'635_Q04_followup.py'));q=m['q'];old=m['old'];st=q.st
c=runpy.run_path(str(P/'161_Q04_course_extension.py'));mi=runpy.run_path(str(P/'26_Q04_missingness.py'))

def save(tag,data):
 (R/(tag+'_'+db+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=float),'utf8')
def say(*a):print(db,*a,flush=True)
def get():
 s=inspect.getsource(q.cohort)
 s=s.replace("d=p.screen.subset(d,q).drop_nulls(st.FULL+[st.MEAN,p.comp.EXP])","d=p.screen.subset(d,q)").replace("assert d.height==prior['n'] and int(d['hospital_death'].sum())==prior['deaths']","assert d['id'].n_unique()==d.height")
 s=s.replace('r.rr_sql(db)',"""r.rr_sql(db).replace('SELECT id,hour,percentile_cont','SELECT id,hour,count(rr) as rr_n,percentile_cont')""")
 env=vars(q).copy();exec(s,env)
 log=[]
 with q.p.screen.probe.audit.connect(db) as conn:
  assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'
  conn.execute("SET statement_timeout='600s'")
  d,h=env['cohort'](conn,db,log)
  say('RR eligible',d.height)
  assert d.height==dict(eicu=41925,mimiciv=39037)[db]
  minimal=d.drop_nulls(mi['MINIMUM']+[mi['EXP'],st.MEAN])
  neuro=q.neuro_sql(db).replace("FROM '^-?[0-9]+([.][0-9]+)?'", "FROM '^-?[0-9.]+'")
  for key,sql in [('neurologic',neuro),('drug',q.drugs_sql(db)),('support',q.support_sql(db))]:
   aux=q.p.timed_read(conn,sql,db+'_'+key,log)
   minimal=minimal.join(aux,on='id',how='left',validate='1:1')
   say(key)
 late=h.filter(pl.col('hour').is_between(18,23)&pl.col('rr').is_not_null()).group_by('id').agg(pl.col('rr_n').sum().alias('rr_records'),pl.col('rr').n_unique().alias('rr_levels'))
 minimal=q.encode(minimal).join(late,on='id',how='left',validate='1:1').sort('id')
 complete=minimal.drop_nulls(st.FULL)



 assert complete['rr_records'].min()>=4
 save('flow',dict(log=log,read_only=True,eligible=d.height,missing_eligible=d.select(mi['MINIMUM']+mi['TARGETS']+[mi['EXP'],st.MEAN]).null_count().to_dicts()[0],minimal=mi['profile'](minimal),complete=mi['profile'](complete),casehash=old['case_hash'](complete)))
 say('cohort verified')
 return minimal,complete,h

Z=R/'extensions'

base_sql=q.r.rr_sql
def sql(db):
 stamp='v.charttime' if db=='mimiciv' else 'v.chartoffset'
 s=base_sql(db).replace('AS hour,','AS hour,'+stamp+' AS stamp,')
 s=s.replace(') rr FROM raw GROUP BY',""") rr,
 (array_agg(rr ORDER BY stamp,rr) filter(where rr is not null))[1] as fst,
 (array_agg(stamp ORDER BY stamp) filter(where rr is not null))[1]=(array_agg(stamp ORDER BY stamp) filter(where rr is not null))[2] as tie
 FROM raw GROUP BY""")
 assert 'AS stamp' in s and 'as fst' in s
 return s
q.r.rr_sql=sql

def step(name):
    path=Z/(name+'.py')
    exec(compile(path.read_text('utf8'),str(path),'exec'),globals())
if __name__=='__main__':
    assert db in ('eicu','mimiciv') and len(sys.argv)==3
    a=runpy.run_path(str(P/'184_Q04_48h_discordance.py'))
    with threadpool_limits(limits=2):
        task=sys.argv[2]
        if task=='groups48':
            q.r.rr_sql=base_sql
            u,report=a['run'](db,return_data=True)
            step('groups48')
        else:
            minimal,complete,h=get()
            d=complete
            if task=='support':
                for stepname in ('sources','audit','site','states','evolution','oxy','cv'):
                    step(stepname)
            elif task=='observation':
                step('analysis')
                step('compare')
            elif task in ('impute','six_window'):
                step(task)
            else:
                raise ValueError(task)
