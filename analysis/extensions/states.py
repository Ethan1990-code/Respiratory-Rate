def design_keep(z,extras):
 # Original 24h M4, rank reduction for structural constants or exact aliases in restricted sets
 x,names=st.design(z,'all_flexible_current');rm=[]
 for name,vec in [(n,z[n].to_numpy()) for n in q.CONTEXT]+list(extras.items()):
  v=np.column_stack([x,vec])
  if np.linalg.matrix_rank(v)==v.shape[1]:x=v;names.append(name)
  else:rm.append(name)
 assert np.isfinite(x).all() and np.linalg.matrix_rank(x)==x.shape[1]
 return x,names,rm
def fitdata(z,extras,endpoint,lab):
 x,names,rm=design_keep(z,extras)
 info,b,V=old['fit'](z,x,names,db,lab,outcome=endpoint)
 info['removed']=rm
 info['events_per_term']=info['events']/info['rank']
 info['max_abs_b']=np.max(np.abs(b))
 return info,b,V,x,names
def rdmat(x0,x1,b,V):
 r0,g0=old['risk'](x0,b,V);r1,g1=old['risk'](x1,b,V)
 return dict(r0=r0,r1=r1,rd=m['difference'](r1['probability']-r0['probability'],g1-g0,V))
def vec(names,**kw):return np.array([kw.get(n,0.) for n in names])
def states(z,endpoint):
 marker=z['change'].to_numpy();cur=z['now'].to_numpy();history=z[st.MEAN].to_numpy()-3.5
 mods={'on_oxygen':1.*(cur==2),'advanced_device':1.*(cur==3)}
 for i in range(1,4):
  g=1.*(marker==i);mods['change'+str(i)]=g;mods['int'+str(i)]=g*history
 out,b,V,x,names=fitdata(z,mods,endpoint,'support_interaction')
 out['strata']=[]
 if not out['qualified_for_bounded_interpretation']:return out
 out['interaction']=old['wald'](b,V,[names.index('int'+str(i)) for i in [1,2,3]])
 for l in range(4):
  ix=marker==l
  v=vec(names,**{st.MEAN:1.,'int'+str(l):1.})
  tmp=x[ix]-(history[ix,None]+.5)*v
  out['strata'].append(dict(level=l,n=int(sum(ix)),events=int(z[endpoint].to_numpy()[ix].sum()),OR=old['contrast'](b,V,v),**rdmat(tmp,tmp+v,b,V)))
 return out
support=dd.filter(pl.col('change')>=0)
so={'direct':summary(support),'changes':groups(support,'change'),'mortality':states(support,'hospital_death')}
save('states',so)
so['fast']=states(support.filter(pl.col('fast_pairs')>=1),'fast')
save('states',so)
say('interaction',so['mortality'].get('interaction'),so['fast'].get('interaction'))
