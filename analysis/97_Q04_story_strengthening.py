import hashlib

import json

import platform

import sys

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import scipy

import statsmodels

import statsmodels.api as sm

from patsy import build_design_matrices, dmatrix

from scipy.special import expit

from scipy.stats import chi2, norm

from statsmodels.duration.hazard_regression import PHReg

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent

spec=spec_from_file_location('q04current',ROOT/'88_Q04_current_context.py')

q=module_from_spec(spec)

spec.loader.exec_module(q)

p, st=q.p,q.st

def case_hash(d):
    return hashlib.sha256(d.sort('id')['id'].to_numpy().tobytes()).hexdigest()

def rcs(v,knots):
    v=np.asarray(v,dtype=float); t=np.asarray(knots,dtype=float)
    assert len(t)==4 and np.all(np.diff(t)>0)
    cols=[v]
    for knot in t[:-2]:
        value=(np.maximum(v-knot,0)**3
            -np.maximum(v-t[-2],0)**3*(t[-1]-knot)/(t[-1]-t[-2])
            +np.maximum(v-t[-1],0)**3*(t[-2]-knot)/(t[-1]-t[-2]))/(t[-1]-t[0])**2
        cols.append(value)
    return np.column_stack(cols)

def wald(beta,cov,indices):
    indices=np.asarray(indices,dtype=int)
    b=beta[indices]; v=cov[np.ix_(indices,indices)]
    assert np.isfinite(v).all() and np.linalg.eigvalsh(v).min()>0
    value=float(b@np.linalg.solve(v,b))
    return {'chi2':value,'df':len(indices),'p':float(chi2.sf(value,len(indices)))}

def contrast(beta,cov,g):
    value=float(g@beta); variance=float(g@cov@g)
    assert variance>0 and np.isfinite(variance)
    se=float(np.sqrt(variance))
    return {'beta':value,'robust_se':se,'effect':float(np.exp(value)),
        'CI95':np.exp(value+np.array([-1,1])*1.96*se).tolist(),
        'p':float(2*norm.sf(abs(value/se)))}

def fit(d,x,names,db,name,outcome='hospital_death',cox=False,entry=None):
    assert np.isfinite(x).all() and np.linalg.matrix_rank(x)==x.shape[1]
    y=d[outcome].to_numpy().astype(int)
    assert len(np.unique(y))==2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if cox:
            model=PHReg(d['followup_hours'].to_numpy(),x,status=y,entry=entry,ties='breslow')
            raw=super(PHReg,model).fit(method='newton',disp=False,maxiter=100)
            converged=bool(raw.mle_retvals.get('converged',False))
            cov,undefined=q.r.covariance(model,raw.params,d)
            beta=raw.params
            gradient=float(np.max(np.abs(model.score(beta))))
        else:
            raw=sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=100)
            converged=bool(raw.converged); beta=raw.params; undefined=0
            people=np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
            hospitals=np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
            cov=cov_cluster_2groups(raw,hospitals,people)[0] if db=='eicu' else cov_cluster(raw,people)
            gradient=float(np.max(np.abs(raw.model.score(beta))))
    assert np.isfinite(beta).all() and np.isfinite(cov).all()
    info={'id':name,'database':db,'endpoint':outcome,'n_admissions':d['id'].n_unique(),
        'risk_rows':d.height,'people':d['patient_cluster'].n_unique(),'hospitals':d['hospital_cluster'].n_unique(),
        'events':int(y.sum()),'case_set_sha256':case_hash(d.unique('id')),
        'parameters':names,'rank':x.shape[1],'converged':converged,'max_score_gradient':gradient,
        'warning_classes':sorted(set(type(w.message).__name__ for w in caught)),
        'undefined_pre_event_score_rows':undefined,
        'qualified_for_bounded_interpretation':converged and gradient<1e-3 and not caught,
        'effect_measure':'HR' if cox else 'OR',
        'statistical_stage':'exploratory_not_independent_or_frozen'}
    if st.MEAN in names:
        g=np.zeros(len(names)); g[names.index(st.MEAN)]=1
        info['history_linear']=contrast(beta,cov,g)
    return info,beta,cov

def current_info(d):
    return dmatrix('bs(v,df=4,degree=3,include_intercept=False,lower_bound=12,upper_bound=20)-1',
        {'v':d['rr_late'].to_numpy()}).design_info

def fix_current(x,names,info,value):
    xx=x.copy()
    basis=np.asarray(build_design_matrices([info],{'v':np.full(len(x),value)})[0])
    for j in range(4): xx[:,names.index('current_rr_bs'+str(j))]=basis[:,j]
    return xx

def risk(x,beta,cov):
    pred=expit(x@beta); mean=float(pred.mean())
    g=np.mean(pred[:,None]*(1-pred[:,None])*x,axis=0)
    variance=float(g@cov@g); assert variance>=0
    se=np.sqrt(variance)/(mean*(1-mean))
    return {'probability':mean,'CI95':expit(np.log(mean/(1-mean))+np.array([-1,1])*1.96*se).tolist()},g

def shape(d,db,cohort_name,adjusted,knots,common_support):
    x,names,absent=q.design(d,adjusted)
    history=rcs(d[st.MEAN].to_numpy(),np.array(knots)/5)
    x=np.column_stack([x[:,:2],history[:,1:],x[:,2:]])
    names=names[:2]+['history_rcs_nl1','history_rcs_nl2']+names[2:]
    name='RCS_'+cohort_name+('_clinical' if adjusted else '_original')
    info,beta,cov=fit(d,x,names,db,name)
    indices=[names.index(t) for t in [st.MEAN,'history_rcs_nl1','history_rcs_nl2']]
    info['overall']=wald(beta,cov,indices); info['nonlinear']=wald(beta,cov,indices[1:])
    info['clinical_adjusted']=adjusted; info['knots_RR']=knots; info['reference_RR']=18
    info['structurally_constant_context_not_estimated']=absent
    info['history_linear_is_not_global_per5_OR_under_RCS']=True
    info['curve_data']=[]; info['same_current_absolute_risks']=[]
    own_bounds=np.quantile(d[st.MEAN].to_numpy()*5,[.01,.99])
    bounds=[max(common_support[0],float(own_bounds[0])),min(common_support[1],float(own_bounds[1]))]
    info['display_support_P1_P99_intersection']=bounds
    ref=rcs([18/5],np.array(knots)/5)[0]
    points=sorted(set(np.linspace(bounds[0],bounds[1],31).tolist()+[v for v in [15.,18.,20.,24.] if bounds[0]<=v<=bounds[1]]))
    for value in points:
        g=np.zeros(len(names)); g[indices]=rcs([value/5],np.array(knots)/5)[0]-ref
        if value==18: result={'effect':1.,'CI95':[1.,1.],'p':None}
        else: result=contrast(beta,cov,g)
        info['curve_data'].append({'prior_RR':value,**result})
    c_info=current_info(d)
    for current in [15.,17.,19.]:
        xx=fix_current(x,names,c_info,current)
        gradients={}
        for value in [15.,18.,20.,24.]:
            if not bounds[0]<=value<=bounds[1]: continue
            xx[:,indices]=rcs([value/5],np.array(knots)/5)[0]
            pred,g=risk(xx,beta,cov); gradients[value]=(pred['probability'],g)
            info['same_current_absolute_risks'].append({'current_RR':current,'prior_RR':value,**pred})
        if 15. in gradients and 20. in gradients:
            p0,g0=gradients[15.]; p1,g1=gradients[20.]; gg=g1-g0
            se=float(np.sqrt(gg@cov@gg))
            info['same_current_absolute_risks'].append({'current_RR':current,'contrast':'prior20_minus15',
                'risk_difference':p1-p0,'CI95':(p1-p0+np.array([-1,1])*1.96*se).tolist(),
                'interpretation':'standardized_conditional_association_not_intervention'})
    return info

def subgroup(d,db,modifier):
    if modifier=='max_eye_motor':
        sample=d.drop_nulls(['eye','motor']).with_columns(((pl.col('eye')==4)&(pl.col('motor')==6)).cast(pl.Int32).alias(modifier))
    else: sample=d
    levels=[]
    for level in [0,1]:
        group=sample.filter(pl.col(modifier)==level)
        levels.append({'level':level,'n':group.height,'deaths':int(group['hospital_death'].sum())})
    if any(g['n']<1000 or min(g['deaths'],g['n']-g['deaths'])<100 for g in levels):
        return {'id':'interaction_'+modifier,'database':db,'qualified_for_bounded_interpretation':False,
            'status':'insufficient_by_existing_auxiliary_rule','levels':levels,'interaction':{'p':1.}}
    x,names,absent=q.design(sample,True)
    group=sample[modifier].to_numpy()
    main_spanned=False
    if modifier not in names:
        test=np.column_stack([x,group])
        if np.linalg.matrix_rank(test)>x.shape[1]: x,names=test,names+[modifier]
        else: main_spanned=True
    x=np.column_stack([x,sample[st.MEAN].to_numpy()*group]); names+=['history_x_'+modifier]
    info,beta,cov=fit(sample,x,names,db,'interaction_'+modifier)
    j,k=names.index(st.MEAN),names.index('history_x_'+modifier)
    info['interaction']=wald(beta,cov,[k]); info['levels']=levels; info['stratum_estimates']=[]
    info['main_effect_already_spanned']=main_spanned
    for level in [0,1]:
        g=np.zeros(len(names)); g[j]=1; g[k]=level
        info['stratum_estimates'].append({'level':level,**contrast(beta,cov,g)})
    info['level_meaning']={
        'support_invasive':'1=18to24hrecorded invasive support',
        'sedative_record':'1=18to24hrecorded sedation',
        'max_eye_motor':'maximal recorded responses'}[modifier]
    return info

def process_data(d,h):
    future,first,ties=p.recurrence(h,d)
    pairs=future.sort('id','hour').with_columns(pl.col('hour').shift(1).over('id').alias('previous_hour')).filter(pl.col('hour')==pl.col('previous_hour')+1)
    last=pairs.group_by('id').agg((pl.col('hour').max()+1).cast(pl.Float64).alias('last_pair_end'))
    counts=future.group_by('id').agg(pl.len().alias('future_valid_hours'))
    out=d.join(last,on='id',how='left',validate='1:1').join(first,on='id',how='left',validate='1:1').join(counts,on='id',how='left',validate='1:1')
    out=out.filter(pl.col('last_pair_end').is_not_null()).with_columns(
        pl.col('rr_recurrence_hour').is_not_null().cast(pl.Int32).alias('documented_event'),
        (pl.coalesce('rr_recurrence_hour','last_pair_end')-24).alias('followup_hours'),
        (pl.col('observation_end').floor()-24).alias('expected_future_hours'))
    out=out.with_columns((pl.col('future_valid_hours')/pl.col('expected_future_hours')).alias('future_coverage'))
    assert out['future_coverage'].min()>0 and out['future_coverage'].max()<=1
    return out

def split_risk(d,cut=12.):
    early=d.with_columns(pl.min_horizontal(pl.col('followup_hours'),pl.lit(cut)).alias('followup_hours'),
        ((pl.col('documented_event')==1)&(pl.col('followup_hours')<=cut)).cast(pl.Int32).alias('documented_event'),
        pl.lit(0.).alias('entry_hour'),pl.lit(0).alias('late_period'))
    late=d.filter(pl.col('followup_hours')>cut).with_columns(
        pl.lit(float(np.nextafter(cut,np.inf))).alias('entry_hour'),pl.lit(1).alias('late_period'))
    return pl.concat([early,late],how='diagonal_relaxed')
