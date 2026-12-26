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

import sklearn

import statsmodels

import statsmodels.api as sm

from patsy import dmatrix

from scipy.stats import norm

from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from sklearn.model_selection import GroupKFold

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location('extension',ROOT/'12_Q04_bounded_extension.py')

ext = module_from_spec(spec)

spec.loader.exec_module(ext)

screen, FULL, EXP = ext.screen, ext.FULL, ext.EXP

KINDS = ['clinical_current_only','burden_refined','mean_only','joint_linear','joint_flexible_mean']

CV_KINDS = KINDS[:4]

VENT_SQL = screen.E_BASE + """, flags AS (
 SELECT c.id,1 src_ett,0 src_careplan,0 src_treatment FROM c JOIN respiratorycare v
 ON v.patientunitstayid=c.id AND v.respcarestatusoffset>=0 AND v.respcarestatusoffset<1440
 WHERE lower(trim(v.airwaytype)) IN ('oral ett','nasal ett')
 UNION ALL
 SELECT c.id,0,1,0 FROM c JOIN careplangeneral v ON v.patientunitstayid=c.id
 AND v.cplitemoffset>=0 AND v.cplitemoffset<1440
 WHERE (v.cplgroup='Airway' AND v.cplitemvalue IN ('Intubated/oral ETT','Intubated/nasal ETT',
 'Intubated/oral ETT - difficult','Intubated/nasal ETT - difficult'))
 OR (v.cplgroup='Ventilation' AND v.cplitemvalue IN ('Ventilated - with daily extubation evaluation',
 'Ventilated - with no daily extubation trial','Ventilated - rapid wean/extubation','Ventilated - chronic dependency'))
 UNION ALL
 SELECT c.id,0,0,1 FROM c JOIN treatment v ON v.patientunitstayid=c.id
 AND v.treatmentoffset>=0 AND v.treatmentoffset<1440
 WHERE lower(v.treatmentstring) LIKE '%|mechanical ventilation%'
 AND lower(v.treatmentstring) !~ '(non-invasive|noninvasive)'
), v AS (SELECT id,max(src_ett) src_ett,max(src_careplan) src_careplan,
max(src_treatment) src_treatment,1 mv_refined FROM flags GROUP BY id)
SELECT c.id,coalesce(v.src_ett,0) src_ett,coalesce(v.src_careplan,0) src_careplan,
coalesce(v.src_treatment,0) src_treatment,coalesce(v.mv_refined,0) mv_refined FROM c LEFT JOIN v USING(id)"""

def matrix(d,kind):
    cols, names = [np.ones(d.height)], ['intercept']
    for name in FULL:
        cols.append(d[name].to_numpy().astype(float)); names.append(name)
    if kind in ['burden_refined','joint_linear','joint_flexible_mean']:
        cols.append(d[EXP].to_numpy()); names.append(EXP)
    if kind in ['mean_only','joint_linear']:
        cols.append(d['rr_early_mean5'].to_numpy()); names.append('rr_early_mean5')
    if kind=='joint_flexible_mean':
        basis = np.asarray(dmatrix('bs(v,df=4,degree=3,include_intercept=False)-1',
                                   {'v':d['rr_early_mean5'].to_numpy()}))
        cols.extend(basis.T); names.extend(['mean_bs'+str(i) for i in range(4)])
    return np.column_stack(cols),names

def inference(d,kind,db):
    x,names = matrix(d,kind); y = d['hospital_death'].to_numpy().astype(float)
    rank = int(np.linalg.matrix_rank(x))
    assert rank==x.shape[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=100)
    assert model.converged
    p = np.unique(d['patient_cluster'].to_numpy(),return_inverse=True)[1]
    if db=='eicu':
        h = np.unique(d['hospital_cluster'].to_numpy(),return_inverse=True)[1]
        cov = cov_cluster_2groups(model,h,p)[0]
    else:
        cov = cov_cluster(model,p)
    terms = {}
    for term in [EXP,'rr_early_mean5']:
        if term not in names: continue
        j = names.index(term); beta = float(model.params[j]); variance = float(cov[j,j])
        assert variance>0 and np.isfinite(variance)
        se = float(np.sqrt(variance))
        yy = x[:,j]; residual = yy-np.delete(x,j,axis=1) @ np.linalg.lstsq(np.delete(x,j,axis=1),yy,rcond=None)[0]
        terms[term] = {'beta':beta,'robust_se':se,'OR':float(np.exp(beta)),
            'CI95':np.exp(beta+np.array([-1,1])*1.96*se).tolist(),'p':float(2*norm.sf(abs(beta/se))),
            'vif':float(((yy-yy.mean())**2).sum()/(residual**2).sum())}
    return {'id':kind,'n':d.height,'people':d['patient_cluster'].n_unique(),
        'hospitals':d['hospital_cluster'].n_unique(),'deaths':int(y.sum()),'rank':rank,'parameters':names,
        'status':'estimated','converged':True,'history_terms':terms,
        'warning_classes':sorted(set(type(w.message).__name__ for w in caught))}

def grouped_splits(d,db):
    people = d['patient_cluster'].to_numpy()
    groups = d['hospital_cluster'].to_numpy() if db=='eicu' else people
    folds = []
    for tr,va in GroupKFold(5).split(np.zeros(d.height),groups=groups):
        original_n = len(tr)
        tr = tr[~np.isin(people[tr],people[va])]
        assert not np.intersect1d(people[tr],people[va]).size
        assert not np.intersect1d(groups[tr],groups[va]).size
        folds.append((tr,va,original_n-len(tr)))
    assert np.array_equal(np.sort(np.concatenate([v for _,v,_ in folds])),np.arange(d.height))
    return folds

def fast_auc(y,prob):
    order = np.argsort(-prob,kind='stable'); yy = y[order]
    ends = np.r_[np.flatnonzero(np.diff(prob[order])),len(y)-1]
    def evaluate(weights):
        w = weights[order]; tp = np.cumsum(w*yy)[ends]; fp = np.cumsum(w*(1-yy))[ends]
        return float(np.trapezoid(np.r_[0,tp/tp[-1]],np.r_[0,fp/fp[-1]]))
    return evaluate

def cross_validate(d,db):
    y = d['hospital_death'].to_numpy().astype(float)
    folds = grouped_splits(d,db); predictions = {}
    fold_info = [{'fold':i+1,'train':len(tr),'validation':len(va),
                  'validation_deaths':int(y[va].sum()),'purged_train_rows':purged,
                  'patient_overlap':0,'group_overlap':0} for i,(tr,va,purged) in enumerate(folds)]
    result = {'type':'discovery_data_grouped_holdout_not_untouched_external_validation',
              'same_patient_same_fold_same_GLM':True,'folds':fold_info,'metrics':{}}
    for kind in CV_KINDS:
        x,_ = matrix(d,kind); pred = np.empty(len(y))
        for tr,va,_ in folds:
            model = sm.GLM(y[tr],x[tr],family=sm.families.Binomial()).fit(maxiter=100)
            assert model.converged and np.linalg.matrix_rank(x[tr])==x.shape[1]
            pred[va] = model.predict(x[va])
        assert np.all(np.isfinite(pred)) and np.all((pred>0)&(pred<1))
        predictions[kind] = pred
        logits = np.log(pred/(1-pred))
        calibration = sm.GLM(y,sm.add_constant(logits),family=sm.families.Binomial()).fit(maxiter=100)
        assert calibration.converged
        result['metrics'][kind] = {'AUC':float(roc_auc_score(y,pred)),
            'AP':float(average_precision_score(y,pred)),'Brier':float(np.mean((y-pred)**2)),
            'log_loss':float(log_loss(y,pred)),'calibration_intercept':float(calibration.params[0]),
            'calibration_slope':float(calibration.params[1])}
        print(db,kind,'all fixed holdout folds completed',flush=True)
    groups = d['hospital_cluster'].to_numpy() if db=='eicu' else d['patient_cluster'].to_numpy()
    group_count,codes = np.unique(groups,return_inverse=True)
    auc = {k:fast_auc(y,v) for k,v in predictions.items()}
    for kind in CV_KINDS:
        assert np.isclose(auc[kind](np.ones(len(y))),result['metrics'][kind]['AUC'])
    comparisons = [('clinical_current_only','mean_only'),('clinical_current_only','burden_refined'),
                   ('mean_only','joint_linear')]
    samples = {a+'__'+b:[] for a,b in comparisons}
    rng = np.random.default_rng(20261012)
    for _ in range(200):
        counts = rng.multinomial(len(group_count),np.full(len(group_count),1/len(group_count)))
        w = counts[codes]; weight = float(w.sum())
        score = {k:(auc[k](w),float(np.sum(w*(y-predictions[k])**2)/weight)) for k in CV_KINDS}
        for a,b in comparisons:
            samples[a+'__'+b].append([score[b][0]-score[a][0],score[a][1]-score[b][1]])
    result['paired_comparisons'] = []
    for a,b in comparisons:
        bounds = np.quantile(np.asarray(samples[a+'__'+b]),[.025,.975],axis=0)
        result['paired_comparisons'].append({'baseline':a,'addition':b,
            'delta_AUC':result['metrics'][b]['AUC']-result['metrics'][a]['AUC'],
            'delta_AUC_CI95':bounds[:,0].tolist(),
            'Brier_improvement':result['metrics'][a]['Brier']-result['metrics'][b]['Brier'],
            'Brier_improvement_CI95':bounds[:,1].tolist()})
    result['uncertainty'] = '200 cluster bootstraps of fixed holdout predictions, conditional on fitted folds; not full refit or selection uncertainty'
    result['cv_fits'] = 20; result['calibration_fits'] = 4
    return result
