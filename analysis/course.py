"""Breslow partial likelihood with a history slope changing at ICU hour 36.
All records in memory. Only aggregate results and diagnostics are written.
"""
from pathlib import Path
import sys, json, runpy
import numpy as np
import polars as pl
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT
old=runpy.run_path(str(ROOT/'97_Q04_story_strengthening.py'))
q=old['q']

class Period:
    def __init__(self, x, time, event, ids):
        order=np.argsort(time)
        self.x=x[order]
        self.event=event[order]
        self.ids=ids[order]
        self.t,self.idx,self.inverse=np.unique(time[order],return_index=True,return_inverse=True)
        self.d=np.add.reduceat(self.event,self.idx)
    def evaluate(self, beta, residuals=False):
        x=self.x
        eta=x@beta
        w=np.exp(eta)
        risk=np.add.reduceat(w,self.idx)[::-1].cumsum()[::-1]
        mu=np.add.reduceat(w[:,None]*x,self.idx,axis=0)[::-1].cumsum(axis=0)[::-1]/risk[:,None]
        hazard=self.d/risk
        expected=w*hazard.cumsum()[self.inverse]
        information=x.T@(expected[:,None]*x)-mu.T@(self.d[:,None]*mu)
        score=x.T@self.event-self.d@mu
        loglik=self.event@eta-self.d@np.log(risk)
        if residuals:
            s=self.event[:,None]*(x-mu[self.inverse])-expected[:,None]*x
            s+=w[:,None]*np.cumsum(hazard[:,None]*mu,axis=0)[self.inverse]
            np.testing.assert_allclose(s.sum(axis=0),score,atol=2e-7)
            return s
        return loglik,score,information

def fit(periods, people, hospitals=None):
    beta=np.zeros(periods[0].x.shape[1])
    for it in range(25):
        terms=[p.evaluate(beta) for p in periods]
        score=sum(t[1] for t in terms)
        info=sum(t[2] for t in terms)
        if np.abs(score).max()<1e-6: break
        beta+=np.linalg.solve(info,score)
    else: raise ValueError('Newton iterations did not converge')
    score_rows=np.zeros((len(people),len(beta)))
    for p in periods:
        score_rows[p.ids]+=p.evaluate(beta,True)
    meat=q.r.cluster_meat(score_rows, np.unique(people,return_inverse=True)[1])
    if hospitals is not None:
        meat+=q.r.cluster_meat(score_rows,np.unique(hospitals,return_inverse=True)[1])
        pairs=np.column_stack([np.unique(people,return_inverse=True)[1],hospitals])
        meat-=q.r.cluster_meat(score_rows,np.unique(pairs,axis=0,return_inverse=True)[1])
    bread=np.linalg.inv(info)
    cov=bread@meat@bread.T
    return beta,cov,float(np.max(np.abs(score)))

def periods(x,t,y,j,cut,interaction):
    ids=np.arange(len(y))
    x0=x
    x1=x[t>cut]
    if interaction:
        x0=np.column_stack([x0,np.zeros(len(y))])
        x1=np.column_stack([x1,x1[:,j]])
    return [Period(x0,np.minimum(t,cut),y*(t<=cut),ids),Period(x1,t[t>cut]-cut,y[t>cut],ids[t>cut])]

def test():
    rng=np.random.default_rng(710)
    t=rng.integers(2,49,700)
    x=rng.normal(size=(len(t),3))
    y=rng.binomial(1,.45,len(t))
    ids=np.arange(len(t))
    a,b,_=fit([Period(x,t,y,ids)],ids)
    r=PHReg(t,x,status=y,ties='breslow').fit(groups=ids,disp=False)
    np.testing.assert_allclose(a,r.params,atol=1e-8)
    np.testing.assert_allclose(b,r.cov_params(),atol=1e-8)
    a2,b2,_=fit(periods(x,t,y,0,12,False),ids)
    np.testing.assert_allclose(a2,a,atol=1e-8)
    np.testing.assert_allclose(b2,b,atol=1e-8)
    ps=periods(x,t,y,0,12,True)
    a3,b3,_=fit(ps,ids)
    xx=np.vstack([np.column_stack([x,np.zeros(len(y))]),np.column_stack([x[t>12],x[t>12,0]])])
    stop=np.r_[np.minimum(t,12),t[t>12]]
    status=np.r_[y*(t<=12),y[t>12]]
    entry=np.r_[np.zeros(len(t)),np.full((t>12).sum(),12.00000001)]
    model=PHReg(stop,xx,status=status,entry=entry,ties='breslow')
    np.testing.assert_allclose(a3,model.fit(disp=False).params,atol=1e-7)
    assert np.all(np.diag(b3)>0)

def estimate(beta,cov,g):
    val=g@beta
    se=np.sqrt(g@cov@g)
    return {'HR':float(np.exp(val)),'CI95':np.exp(val+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(val/se)))}

def run(db):
    log=[]
    with q.p.screen.probe.audit.connect(db) as conn:
        assert conn.execute('show transaction_read_only').fetchone()[0]=='on'
        conn.execute("SET statement_timeout='600s'")
        d,h=q.cohort(conn,db,log)
        neuro=q.neuro_sql(db).replace("FROM '^-?[0-9]+([.][0-9]+)?'","FROM '^-?[0-9.]+'")
        for tag,sql in [('neuro',neuro),('drug',q.drugs_sql(db)),('support',q.support_sql(db)),('exit',q.p.exit_sql(db))]:
            d=d.join(q.p.timed_read(conn,sql,tag,log),on='id',how='left',validate='1:1')
    d=q.encode(d).with_columns(pl.min_horizontal(pl.col('unit_exit_hour'),pl.col('known_death_hour').fill_null(float('inf')),pl.lit(72.)).alias('observation_end'))
    d=d.with_columns(pl.when((pl.col('known_death_hour')<=pl.col('unit_exit_hour')) & (pl.col('known_death_hour')<=72))
        .then(pl.lit('known_death')).when(pl.col('unit_exit_hour')<72).then(pl.lit('ICU_exit_before_known_death'))
        .otherwise(pl.lit('administrative72')).alias('end_type'))
    d=old['process_data'](d,h)


    x,names,_=q.design(d,True,cox=True)
    t=d['followup_hours'].to_numpy()
    y=d['documented_event'].to_numpy()
    ix=names.index(old['st'].MEAN)
    people=d['patient_cluster'].to_numpy()
    hospitals=d['hospital_cluster'].to_numpy() if db=='eicu' else None
    ids=np.arange(len(y))
    beta,cov,gr=fit([Period(x,t,y,ids)],people,hospitals)
    g=np.eye(len(beta))[ix]
    check=estimate(beta,cov,g)
    be,co,_=fit(periods(x,t,y,ix,12,False),people,hospitals)
    np.testing.assert_allclose(be,beta,atol=1e-7)
    np.testing.assert_allclose(co,cov,atol=1e-7)

    bb,vv,gradient=fit(periods(x,t,y,ix,12,True),people,hospitals)
    early=np.eye(len(bb))[ix]
    diff=np.eye(len(bb))[-1]
    res={'database':db,'n':len(y),'events':int(y.sum()),'case_hash_reproduced':True,'old_average':check,'split_null_covariance_reproduced':True,'max_abs_score':gradient,
         'windows':[],'late_over_early':estimate(bb,vv,diff),'adjustment':names,'queries':log}
    for a,b,g in [(0,12,early),(12,48,early+diff)]:
        row={'start_hour':24+a,'end_hour':24+b,'at_start':int((t>a).sum()),'events':int(((t>a)&(t<=b)&(y==1)).sum()),
             'censored_or_competing':int(((t>a)&(t<=b)&(y==0)).sum()),**estimate(bb,vv,g)}
        res['windows'].append(row)
    assert sum(k['events'] for k in res['windows'])==y.sum()
    (OUT/f'{db}_PH.json').write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(db,check,res['windows'],res['late_over_early'],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        test()
        if len(sys.argv)>1: run(sys.argv[1])
