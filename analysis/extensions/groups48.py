prev=pl.col('hr_late').is_between(60,100)&(pl.col('map_late')>=65)&pl.col('temp_late').is_between(36,37.8)
u=u.with_columns(((~pl.col('three_vital_current_target')).cast(pl.Int32)*2+(~prev).cast(pl.Int32)).alias('four'))
assert u.filter(pl.col('four')==1).height==u.filter(pl.col('three_vital_recovery')).height
zz={'interaction':None}
out48={'old_three_group_all_RR_bins':zz['interaction'],'sets':{}}
def compare48(uu,lab):
 info={'counts':uu.group_by('four','rr48_group').agg(pl.len(),pl.col('hospital_death').sum()).sort('four','rr48_group').to_dicts()}
 x,names,removed=a['matrix'](uu)
 for level in (1,2,3):
  g=(uu['four'].to_numpy()==level)*1.
  x=np.column_stack([x,g]);names.append('state'+str(level))
  for rcat in [0,2,3]:
   z=g*(uu['rr48_group'].to_numpy()==rcat)
   if z.sum()==0:continue
   x=np.column_stack([x,z]);names.append(f'inter{level}_{rcat}')
 info['removed']=removed
 if any(t['hospital_death']==0 or t['hospital_death']==t['len'] for t in info['counts']):
  info['held']='empty outcome cell(s), report counts only';return info
 fit,b,cov=old['fit'](uu,x,names,db,lab)
 info['model']=fit
 if not fit['qualified_for_bounded_interpretation']:return info
 ji=[names.index(f'inter{l}_3') for l in [1,2,3]]
 info['high_interaction']=old['wald'](b,cov,ji)
 info['rows']=[]
 for level in range(4):
  zs=uu['four'].to_numpy()==level
  xx=x[zs].copy()
  idx=[j for j,n in enumerate(names) if n.startswith(('RR48_group','inter1_','inter2_','inter3_'))]
  xx[:,idx]=0.
  r0,g0=old['risk'](xx,b,cov)
  e=np.zeros(len(b));e[names.index('RR48_group_3')]=1
  if level:e[ji[level-1]]=1
  r1,g1=old['risk'](xx+e,b,cov)
  info['rows'].append(dict(state=level,n=int(zs.sum()),normal=r0,high=r1,rd=m['difference'](r1['probability']-r0['probability'],g1-g0,cov),OR=old['contrast'](b,cov,e)))
 info['new_vs_always_target']=old['contrast'](b,cov,np.eye(len(b))[ji[0]])
 return info
for lab,uu in [('all',u),('early_over20',u.filter(pl.col(st.MEAN)>4))]:
 out48['sets'][lab]=compare48(uu,lab);save('four',out48)
 say(lab,out48['sets'][lab].get('high_interaction'))
