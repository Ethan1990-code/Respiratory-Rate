from statsmodels.imputation.mice import MICEData
# M4 regression uses the exact published design. The internal knot is common to both samples.
def estimate(a,check=False):
 x,n,_=q.design(a,True)
 info,b,cov=old['fit'](a,x,n,db,'M4')
 assert info['qualified_for_bounded_interpretation']
 j=n.index(st.MEAN);g=info['history_linear']
 return dict(n=a.height,deaths=info['events'],beta=b[j],variance=cov[j,j],OR=g['effect'],CI95=g['CI95'],converged=info['converged'],max_score=info['max_score_gradient'],rank=info['rank'])
base=estimate(complete,True)
targets=mi['TARGETS']
frame=minimal.with_columns([pl.col(k).fill_null(pl.col(k).median()) for k in targets])
X,n,_=q.design(frame,True)
assert minimal['rr_late'].median()==complete['rr_late'].median()==17
df=pd.DataFrame(X[:,1:],columns=n[1:])
for k in targets+['hospital_death','n_late_rr',mi['EXP']]:df[k]=minimal[k].to_numpy().astype(float)
mask={k:df[k].isna().to_numpy() for k in targets}
hosp=np.unique(minimal['hospital_cluster'].to_numpy(),return_inverse=True)[1]
out=dict(base=base,imputation_design=list(df.columns),draws=[],seed=[],site_effect='hospital indicators, weighted-center known hospitals; entirely unmeasured site at overall center',knots=17,donors=20,chains=2,warmup=10,spacing=2,warning_classes=[])
# Gaussian perturbation for conditional OLS and nearest-20 predictive mean matching.
# Partial out hospital indicators algebraically, restoring their posterior uncertainty.
def avg(A,code,N):
 sums=np.zeros((len(N),A.shape[1]));np.add.at(sums,code,A)
 return sums/np.maximum(N[:,None],1)
def fill(a,key,rng):
 msk=mask[key];vals=a[key].to_numpy().copy();j=~msk;v=vals[j]
 B=a.drop(columns=key).to_numpy(dtype=float)
 H=hosp[j];N=np.bincount(H,minlength=hosp.max()+1);cnt=(N>0).sum()
 by=avg(np.column_stack((B[j],v)),H,N)
 bx,vy=by[:,:-1],by[:,-1]
 xx=B[j]-bx[H]; yy=v-vy[H]
 sd=xx.std(axis=0)
 assert sd.min()>0
 xx/=sd
 xtx=xx.T@xx
 assert np.linalg.matrix_rank(xtx)==len(sd)
 chol=np.linalg.cholesky(xtx)
 beta=np.linalg.solve(xtx,xx.T@yy)
 err=yy-xx@beta
 sigma=np.sqrt((err@err)/(len(v)-len(beta)-cnt))
 theta=(beta+np.linalg.solve(chol.T,rng.normal(size=len(beta)))*sigma)/sd
 alpha=vy-bx@theta+rng.normal(size=len(N))*sigma/np.sqrt(N.clip(1))
 alpha[N==0]=np.average(alpha,weights=N)
 pred=B@theta+alpha[hosp]
 order=np.argsort(pred[j],kind='stable')
 p0=pred[j][order];p1=pred[msk];idx=np.searchsorted(p0,p1)
 near=np.minimum(np.maximum(idx-20,0),len(order)-40)[:,None]+np.arange(40)
 best=np.argpartition(abs(p0[near]-p1[:,None]),19,axis=1)[:,:20]
 donor=near[np.arange(len(idx)),best[np.arange(len(idx)),rng.integers(20,size=len(idx))]]
 vals[msk]=v[order[donor]];a[key]=vals
 assert np.isfinite(vals).all() and np.isin(vals[msk],v).all() and np.array_equal(vals[j],df[key].to_numpy()[j])
keys=sorted([k for k in targets if mask[k].sum()],key=lambda k:mask[k].sum())
for chain in range(2):
 seed=20261217+1000*chain+100*(db=='eicu');rng=np.random.default_rng(seed);out['seed'].append(seed)
 a=df.copy()
 for k in keys:
  vals=a[k].dropna();a[k]=a[k].fillna(vals.iloc[int(np.argmin(abs(vals-vals.mean())))])
 for it in range(1,31):
  for k in keys:fill(a,k,rng)
  if it<=10 or it%2:continue
  sample=minimal.with_columns([pl.Series(k,a[k].to_numpy()) for k in targets])
  draw=estimate(sample)
  draw.update(chain=chain+1,cycle=it,means={k:float(a.loc[mask[k],k].mean()) for k in keys})
  out['draws'].append(draw)
  if it%10==0:say('M4 MI',chain+1,it)
out['pooled']=mi['pool'](out['draws'],minimal['hospital_cluster' if db=='eicu' else 'patient_cluster'].n_unique()-1)
out['chain_mean_beta']=[np.mean([b['beta'] for b in out['draws'] if b['chain']==t]) for t in [1,2]]
out['mean_knot']=minimal['rr_late'].median()
save('impute',out)
