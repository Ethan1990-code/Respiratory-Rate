def extreme(x,n,b,y):
 return [dict(name=n[i],b=b[i],n=int(sum(x[:,i]!=0)),event=int(sum(y[x[:,i]!=0]))) for i in np.where(abs(b)>9)[0]]
def device_model(z,ep):
 # separate effects of transitions with current state held fixed
 hist=z[st.MEAN].to_numpy()-3.5;codes=z['pre'].to_numpy()*10+z['now'].to_numpy()
 extras={};counts={};basecode=22
 for i in sorted(np.unique(codes)):
  mask=codes==i;counts[str(i)]=[int(sum(mask)),int(z[ep].to_numpy()[mask].sum())]
  if i!=basecode:extras['cell'+str(i)]=1.*mask
 # no model-based cell contrasts for cells with zero events; use support direction vs stable current
 out=dict(cells=counts)
 direction=z['change'].to_numpy()
 labs={1:'down',3:'up'}
 # distinct low and high, end level 2 is reference
 mods={'room':1.*(z['now'].to_numpy()==1),'advanced':1.*(z['now'].to_numpy()==3)}
 for i,v in labs.items():mods[v]=1.*(direction==i)
 info,b,V,x,names=fitdata(z,mods,ep,'common_end')
 info['extreme']=extreme(x,names,b,z[ep].to_numpy())
 out['fit']=info
 for i,nm in labs.items():
  mask=(z['now'].to_numpy()<=2) if i==1 else (z['now'].to_numpy()>=2)
  mask&=np.isin(direction,[i,0,2])
  xx=x[mask].copy();j=names.index(nm);xx[:,j]=0.
  out[nm]=dict(OR=old['contrast'](b,V,np.eye(len(b))[j]),**rdmat(xx,xx+np.eye(len(b))[j],b,V))
 return out
def check_support(z,ep):
 marker=z['change'].to_numpy();cur=z['now'].to_numpy();history=z[st.MEAN].to_numpy()-3.5
 mods={'on_oxygen':1.*(cur==2),'advanced_device':1.*(cur==3)}
 for i in range(1,4):
  g=1.*(marker==i);mods['change'+str(i)]=g;mods['int'+str(i)]=g*history
 info,b,V,x,names=fitdata(z,mods,ep,'interaction_check')
 def highlow(l):
  v=vec(names,**{st.MEAN:1.,'int'+str(l):1.})
  tmp=x[marker==l]-(history[marker==l,None]+.5)*v
  pr0,g0=old['risk'](tmp,b,V);pr1,g1=old['risk'](tmp+v,b,V)
  return pr1['probability']-pr0['probability'],g1-g0
 l,g=highlow(0);hi,gh=highlow(2)
 return dict(extreme=extreme(x,names,b,z[ep].to_numpy()),low_minus_high_RD=m['difference'](l-hi,g-gh,V),ORratio=old['contrast'](b,V,vec(names,int2=-1)))
evo={}
for ep,frame in [('hospital_death',support),('fast',support.filter(pl.col('fast_pairs')>0))]:
 evo[ep]=device_model(frame,ep);evo[ep]['contrast']=check_support(frame,ep)
 save('transition',evo)
if db=='mimiciv':
 anc=fetch(bp+" SELECT c.id,extract(year from c.t0)::int - p.anchor_year delta FROM c JOIN mimiciv_hosp.patients p ON p.subject_id=c.patient_cluster",'anchor')
 same=dd.join(anc,on='id',validate='1:1').filter(pl.col('delta')==0)
 checkera={'matched':era_model(same,'hospital_death'),'query':log[-1]}
 def unitcheck(t):
  tt=t.join(era,on='id',validate='1:1')
  ls=sorted(tt['era'].unique().to_list());mods={};hist=tt[st.MEAN].to_numpy()-3.5
  for l in ls[1:]:
   g=1.*(tt['era'].to_numpy()==l)
   mods['period_'+l]=g;mods['slope_'+l]=g*hist
  u0=tt['unit'].to_numpy()
  # pooled small units only for nuisance adjustment
  cats=np.array([v if v in set(tt.group_by('unit').len().filter(pl.col('len')>=300)['unit'].to_list()) else 'other' for v in u0])
  refu=sorted(set(cats),key=lambda l:-int(sum(cats==l)))[0]
  for l in sorted(set(cats)-{refu}):
   mods['icu_'+l]=(cats==l)*1.;mods['icu_RR_'+l]=(cats==l)*hist
  info,b,V,x,names=simplefit(tt,'hospital_death',mods,'unit')
  info['interaction']=old['wald'](b,V,[names.index('slope_'+l) for l in ls[1:]])
  info['extreme']=extreme(x,names,b,tt['hospital_death'].to_numpy())
  return info
 checkera['same_year_icu']=unitcheck(same);checkera['full_icu']=unitcheck(dd)
 save('era',checkera)
