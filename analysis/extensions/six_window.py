import statsmodels.api as sm
d=complete.filter(pl.col('n_late_rr')==6)
pass
g=d['observed_stable'].to_numpy().astype(float)
y=d['hospital_death'].to_numpy()
v=d[st.MEAN].to_numpy()
x,names,_=q.design(d,True)
x=np.column_stack([x,g,g*v]);names+=['observed_stable','history_by_group']
info=old['current_info'](d)
xx=old['fix_current'](x,names,info,17.)
result=dict(cohort=m['counts'](d),profile=[],layers={},units='admissions; risk fraction, normal minus any abnormal, conditional on empirical distribution')
def summary(a):
 return [float(a.mean()),*np.percentile(a,[25,50,75]).tolist()]
for l in [0,1]:
 a=d.filter(pl.col('observed_stable')==bool(l))
 p={k:summary(a[k].to_numpy().astype(float)) for k in ['age','rr_late','rr_records','rr_levels','admission_severity','n_early_rr','spo2_late','hr_late','map_late']}
 p.update(early=summary(a[st.MEAN].to_numpy()*5),level=l,**m['counts'](a))
 for k in ['male','mv_recorded','pressor_recorded']+q.CONTEXT:p[k]=float(a[k].mean())
 p['eye_motor_max']=a.filter((pl.col('eye')==4)&(pl.col('motor')==6)).height
 for t in [15,20]:
  use=a.filter((pl.col('rr_late')-17).abs()<=.5,(pl.col(st.MEAN)*5-t).abs()<=1)
  p[str(t)]=[use.height,use.filter(pl.col('support_invasive')==1).height,use.filter(pl.col('support_invasive')==0).height]
  assert use.height>0
 p['repeated_same_value']=float((a['rr_levels']==1).mean())
 p['crude']=float(a['hospital_death'].mean())
 result['profile'].append(p)
# Assess multivariable overlap on the original, observed covariates.
prop=sm.GLM(g,x[:,:-2],family=sm.families.Binomial()).fit()
assert prop.converged
e=prop.predict();result['groups_overlap']=[dict(level=i,quantiles=np.percentile(e[g==i],[1,10,50,90,99]).tolist(),outside_05_95=float(np.mean((e[g==i]<.05)|(e[g==i]>.95)))) for i in [0,1]]
def diff(pr,gr,cov):
 return m['difference'](pr[1]-pr[0],gr[1]-gr[0],cov)
for k in range(1,5):
 omit=(q.CONTEXT if k<4 else [])+(['mv_recorded','pressor_recorded'] if k<3 else [])+(['admission_severity'] if k<2 else [])
 idx=[i for i,a in enumerate(names) if a not in omit];ns=[names[i] for i in idx]
 out,b,cov=old['fit'](d,x[:,idx],ns,db,f'M{k}')
 assert out['qualified_for_bounded_interpretation']
 j=ns.index(st.MEAN)
 out['slopes']=[]
 for l in [0,1]:
  vector=np.zeros(len(ns));vector[j]=1;vector[-1]=l
  est=old['contrast'](b,cov,vector);out['slopes'].append(est)
 out['interaction']=old['wald'](b,cov,[-1])
 for t in [15,20,'observed']:
  risks=[];gr=[]
  for l in [0,1]:
   mat=(x if t=='observed' else xx)[:,idx].copy()
   if t!='observed':mat[:,j]=t/5
   mat[:,-2]=l;mat[:,-1]=l*mat[:,j]
   risk,grad=old['risk'](mat,b,cov)
   risks.append(risk);gr.append(grad)
  out[str(t)]=dict(risks=risks,difference=diff([r['probability'] for r in risks],gr,cov))
 result['layers']['M'+str(k)]=out
# Non-causal descriptive overlap and prevalence of recorded support in both groups.
save('six',result)
