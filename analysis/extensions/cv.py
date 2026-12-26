from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def cross(z,ep):
 pc=z['patient_cluster'].to_numpy();hc=z['hospital_cluster'].to_numpy()
 y=z[ep].to_numpy().astype(int)
 names=st.FULL+q.CONTEXT+['s0','n0']
 x=np.column_stack([z[n].to_numpy() for n in names if n!='rr_late']+[old['rcs'](z['rr_late'].to_numpy(),[12,14,18,20])]+[(z['now'].to_numpy()==i)*1. for i in [1,2,3]])
 x=np.column_stack([x,z[st.MEAN].to_numpy()])
 assert np.isfinite(x).all()
 fold=np.array([int(hashlib.sha256(('648-'+str(a)).encode()).hexdigest()[:12],16)%5 for a in (hc if db=='eicu' else pc)])
 pred=np.full((len(y),2),np.nan);out={'n':len(y),'events':int(y.sum()),'folds':[],'metrics':[],'y':ep}
 for f in range(5):
  te=fold==f;tr=~te&~np.isin(pc,pc[te]);assert not len(np.intersect1d(pc[tr],pc[te]))
  if db=='eicu':assert not len(np.intersect1d(hc[tr],hc[te]))
  out['folds'].append(dict(test=int(te.sum()),train=int(tr.sum()),excluded=int((~te&~tr).sum()),test_events=int(y[te].sum()),test_sites=int(len(np.unique(hc[te])))))
  for i,v in enumerate([x[:,:-1],x]):
   scaler=StandardScaler().fit(v[tr])
   clf=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(scaler.transform(v[tr]),y[tr])
   assert clf.n_iter_.max()<2000
   pred[te,i]=clf.predict_proba(scaler.transform(v[te]))[:,1]
 assert np.isfinite(pred).all()
 order=np.argsort(-pred,axis=0,kind='stable')
 def get(w):
  vals=[];target=int(sum(w)//5)
  for col in order.T:
   ww=w[col];cum=np.cumsum(ww);used=np.minimum(ww,np.maximum(0,target-cum+ww))
   vals.append(int(used@y[col]))
  return vals
 one=np.ones(len(y),dtype=int)
 obs1=get(one);out['budget']=len(y)//5
 for i in [0,1]:
  pi=pred[:,i];logit=np.log(pi/(1-pi))
  cal=sm.GLM(y,sm.add_constant(logit),family=sm.families.Binomial()).fit()
  assert cal.converged
  out['metrics'].append(dict(auc=roc_auc_score(y,pi),ap=average_precision_score(y,pi),brier=brier_score_loss(y,pi),mean=pi.mean(),slope=cal.params[1],intercept=cal.params[0],detected=obs1[i]))
 rng=np.random.default_rng(648);ixs=[np.unique(dv,return_inverse=True)[1] for dv in ([pc,hc] if db=='eicu' else [pc])]
 boot=[]
 for rep in range(500):
  wt=one.copy()
  for ids in ixs:
   nclus=int(ids.max()+1)
   wt*=np.bincount(rng.integers(0,nclus,nclus),minlength=nclus)[ids]
  if wt.sum()>0:
   va,vb=get(wt);boot.append(1000*(vb-va)/sum(wt))
 out['increase_per1000']=1000*(obs1[1]-obs1[0])/len(y);out['CI95']=np.percentile(boot,[2.5,97.5]).tolist()
 out['shared_slots']=int(len(np.intersect1d(*order[:out['budget']].T)))
 return out
cvres=cross(ocases,'low')
save('budget',cvres)
say('clinical simulation',cvres['increase_per1000'],cvres['CI95'])
