f=q.p.recurrence(h,d)[0]
assert f.filter(pl.col('rr_n')<1).height==0
fstproc=old['process_data'](d,h.with_columns(pl.col('fst').alias('rr'))).sort('id')
same=proc.sort('id')
assert same.select('id','last_pair_end','observation_end').equals(fstproc.select('id','last_pair_end','observation_end'))
# Reindex at the original order
alt=proc.select('id').join(fstproc.select('id','rr_recurrence_hour'),on='id',how='left',validate='1:1',maintain_order='left')
ev2=alt['rr_recurrence_hour'].is_not_null().to_numpy()
t2=np.where(ev2,alt['rr_recurrence_hour'].fill_null(0).to_numpy(),np.where(terminal,end,last))-24
s2=np.where(ev2,1,np.where(terminal,cause,0))
assert (t2>0).all() and (t2<=48).all()
v=proc.select('id').with_row_index('ix')
f=f.join(v,on='id',how='inner',validate='m:1').sort('id','hour')
# Only complete hours prior to the event or end of contribution.
ix=f['ix'].to_numpy()
hour=f['hour'].to_numpy()+1-24
valid=hour<=time0[ix]
pair=f.select((pl.col('hour').diff().over('id')==1).fill_null(False)) .to_series().to_numpy()
records=f['rr_n'].to_numpy()
rows=[]
for a1,a2 in [(0,12),(12,48)]:
 for j in range(4):
  use=(gr==j)&(time0>a1)
  poss=np.maximum(np.minimum(np.floor(time0),a2)-a1,0)
  ok=valid & use[ix] & (hour>a1)&(hour<=a2)
  within=use & (time0<=a2)
  ns=int(use.sum());pt=int(poss[use].sum());obs=int(ok.sum());pp=int((ok&pair).sum());counts=int(records[ok].sum())
  denpair=int(pt-(ns if a1==0 else 0))
  assert obs<=pt and pp<=denpair and obs<=counts
  row=dict(group=j,start=a1+24,stop=a2+24,risk=ns,eligible=pt,observed=obs,possible_pairs=denpair,pairs=pp,rows=counts,coverage=obs/pt,pair_fraction=pp/denpair,records_per_hour=counts/obs,events=int((within&event).sum()),death=int((within&(status==2)).sum()),exit=int((within&(status==3)).sum()),gap=int((within&(status==0)&(time0<48)).sum()),admin=int((within&(status==0)&(time0==48)).sum()),remaining=int((use&(time0>a2)).sum()))
  assert sum(row[fld] for fld in ['remaining','death','exit','events','gap','admin'])==ns
  rows.append(row)
for j in range(4):
 assert rows[j+4]['risk']==rows[j]['remaining']
 for ky in ['events','death','exit','gap','admin']:
  assert rows[j][ky]+rows[j+4][ky]==rr['groups'][j][dict(events='detected',death='death',exit='ICU_exit',gap='early_censor',admin='admin72')[ky]]
res=dict(casehash=rr['casehash'],groups=rr['groups'],opportunity=rows,first_tied=int(f['tie'].fill_null(False).sum()),valid_hours=f.height,comparison=[],replicates=1000,seed=20261222)
save('audit',res)
# Paired clustered resampling on both coding rules
people=np.unique(proc['patient_cluster'].to_numpy(),return_inverse=True)[1]
hospitals=np.unique(proc['hospital_cluster'].to_numpy(),return_inverse=True)[1]
rng=np.random.default_rng(res['seed']); grid=np.array([12.,48.])
cache=[]
for j in range(4):
 ii=np.flatnonzero(gr==j)
 for times,states in [(time0,status),(t2,s2)]:
  u,inv=np.unique(times[ii],return_inverse=True)
  cache.append((ii,inv,states[ii]==1,states[ii]>0,np.searchsorted(u,grid,side='right')-1))
def calc(weight):
 both=[]
 for ii,inv,ef,ex,ind in cache:
  w=weight[ii];risk=np.cumsum(np.bincount(inv,weights=w)[::-1])[::-1]
  invrisk=np.divide(1.,risk,out=np.zeros_like(risk),where=risk>0)
  surv=np.cumprod(np.maximum(0,1-np.bincount(inv,weights=w*ex)*invrisk))
  cf=np.cumsum(np.r_[1.,surv[:-1]]*np.bincount(inv,weights=w*ef)*invrisk)
  both.append(cf[ind])
 return np.array(both).reshape(4,2,2)
xx=calc(np.ones(proc.height));boot=[]
def resample(idx):
 n=idx.max()+1
 return rng.multinomial(n,np.full(n,1/n))[idx].astype(float)
for rep in range(res['replicates']):
 wt=resample(people)
 if db=='eicu': wt*=resample(hospitals)
 boot.append(calc(wt))
boot=np.asarray(boot)
def pack(x,w):
 return np.concatenate((np.array(x)[...,None],np.moveaxis(np.percentile(w,[2.5,97.5],axis=0),0,-1)),axis=-1).tolist()
def summary(x,w):
 return dict(median=pack(x[0],w[:,0]),first=pack(x[1],w[:,1]),change=pack(x[1]-x[0],w[:,1]-w[:,0]))
for j in range(4):
 mask=gr==j
 assert np.allclose(xx[j,0],np.array(rr['groups'][j]['original'])[:,0])
 assert np.allclose(xx[j,1],c['aj_curve'](t2[mask],s2[mask],np.ones(mask.sum()),grid)[:,0])
 res['comparison'].append(dict(group=j,n=int(mask.sum()),both=int((mask&event&ev2).sum()),only_median=int((mask&event&~ev2).sum()),only_first=int((mask&~event&ev2).sum()),neither=int((mask&~event&~ev2).sum()),**summary(xx[j],boot[:,j])))
res['mild_minus_reference']=summary(xx[2]-xx[1],boot[:,2]-boot[:,1])
save('results',res)
