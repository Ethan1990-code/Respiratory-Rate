import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.sandwich_covariance import cov_cluster
def simplefit(z,endpoint='hospital_death',extra=None,lab='M4'):
 x,names,_=q.design(z,True)
 removed=[]
 for term,vec in (extra or {}).items():
  test=np.column_stack([x,vec])
  if np.linalg.matrix_rank(test)==test.shape[1]:
   x=test;names.append(term)
  else:removed.append(term)
 info,b,V=old['fit'](z,x,names,db,lab,outcome=endpoint)
 info['redundant']=removed
 return info,b,V,x,names
main,b0,V0,X0,N0=simplefit(dd)
pass
siteout={'main':main}
def era_model(z,endpoint):
 z=z.join(era,on='id',how='left',validate='1:1')
 assert not z['era'].null_count()
 ls=sorted(z['era'].unique().to_list());mods={};hist=z[st.MEAN].to_numpy()
 for l in ls[1:]:
  g=1.*(z['era'].to_numpy()==l)
  mods['period_'+l]=g;mods['slope_'+l]=g*(hist-3.5)
 info,b,V,x,names=simplefit(z,endpoint,mods,'anchor_groups')
 info['interaction']=old['wald'](b,V,[names.index('slope_'+l) for l in ls[1:]])
 info['periods']=[]
 for l in ls:
  vec=np.eye(len(b))[names.index(st.MEAN)]
  if l!=ls[0]:vec[names.index('slope_'+l)]=1
  t=z.filter(pl.col('era')==l)
  info['periods'].append(dict(era=l,n=t.height,events=int(t[endpoint].sum()),OR=old['contrast'](b,V,vec)))
 return info
def within_model(z,endpoint,loo=True):
 hs=z['hospital_cluster'].to_numpy();y=z[endpoint].to_numpy().astype(float)
 x,names,absent=q.design(z,True);j=names.index(st.MEAN)
 ix=np.unique(hs);counts=np.array([[sum(hs==i),y[hs==i].sum()] for i in ix])
 keep=(counts[:,1]>0)&(counts[:,1]<counts[:,0])
 use=np.isin(hs,ix[keep]);za=z.filter(pl.Series(use))
 out={'distinct':len(ix),'invariant_sites':int(sum(~keep)),'excluded_n':int(sum(~use))}
 sel=ix[keep]
 inf,_,_,_,_=simplefit(za,endpoint,None,'same_mix')
 out['same_sample']=inf
 # Absorb hospital baseline with binary indicators; drop terms without independent variation within sites
 v=(hs[use,None]==sel[None,:]).astype(float); ns=['site'+str(i) for i in range(len(sel))];omit=[]
 for nm,vec in zip(names[1:],x[use,1:].T):
  if np.linalg.norm(vec-v@np.linalg.lstsq(v,vec,rcond=None)[0])>1e-7:v=np.column_stack([v,vec]);ns.append(nm)
  else:omit.append(nm)
 info,b,V=old['fit'](za,v,ns,db,'hospital_intercepts',outcome=endpoint)
 info['parameters']=ns[len(sel):];info['absorbed_terms']=omit
 out['within']=info
 if loo:
  vals=[];bad=0;mx=0
  for hh in ix:
   mask=hs!=hh
   # refit each pooled primary estimate by Newton iteration from verified M4
   xb=x[mask];yb=y[mask];coef=b0.copy()
   for stepn in range(30):
    mu=expit(xb@coef);grad=xb.T@(yb-mu)
    if max(abs(grad))<1.e-6:break
    coef+=np.linalg.solve((xb.T*(mu*(1-mu)))@xb,grad)
   if max(abs(grad))>=1.e-6 or not np.isfinite(coef).all():bad+=1;continue
   mx=max(mx,float(max(abs(grad))));vals.append(float(np.exp(coef[j])))
  out['leave_one_hospital_out']={'n':len(vals),'failed':bad,'OR_range':[min(vals),max(vals)],'max_gradient':mx}
 # Site slopes using common M4 nuisance coefficients as fixed offsets; exploratory heterogeneity not independent fits
 off=v@b-v[:,ns.index(st.MEAN)]*b[ns.index(st.MEAN)]
 rows=[];held=0
 for hh in sel:
  ixh=hs[use]==hh; yh=y[use][ixh];xh=x[use,j][ixh]
  if min(sum(yh),sum(1-yh))<10 or max(xh)==min(xh):continue
  with warnings.catch_warnings(record=True) as msgs:
   fit=sm.GLM(yh,sm.add_constant(xh),offset=off[ixh],family=sm.families.Binomial()).fit()
   vr=cov_cluster(fit,za['patient_cluster'].to_numpy()[ixh])[1,1]
  if not fit.converged or msgs or not np.isfinite(vr) or vr<=0:held+=1;continue
  rows.append([fit.params[1],vr,len(yh),sum(yh)])
 if len(rows)>=3:
  th,var,nv,ev=np.array(rows).T;wt=1/var
  avg=np.average(th,weights=wt);Q=sum(wt*(th-avg)**2);df=len(th)-1
  tau2=max(0,(Q-df)/(sum(wt)-sum(wt**2)/sum(wt)));wt2=1/(var+tau2)
  mu=np.average(th,weights=wt2);se=1/np.sqrt(sum(wt2))
  out['conditional_heterogeneity']=dict(eligible=len(th),fail=held,n=sum(nv),events=sum(ev),Q=Q,p=chi2.sf(Q,df),I2=max(0,1-df/Q),tau2=tau2,pooled=np.exp(mu),rough_PI=np.exp(mu+np.array([-1,1])*1.96*np.sqrt(se**2+tau2)).tolist(),positive=int(sum(th>0)))
 return out
save('site',siteout)
siteout['mortality']=era_model(dd,'hospital_death') if db=='mimiciv' else within_model(dd,'hospital_death')
save('site',siteout)
