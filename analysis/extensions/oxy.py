def oximetry(z,endpoint='low',strict=False):
 mods={'last_sat':z['s0'].to_numpy(),'measured_hours':z['n0'].to_numpy()}
 for i in [1,2,3]:mods['device'+str(i)]=(z['now'].to_numpy()==i)*1.
 info,b,V,x,names=fitdata(z,mods,endpoint,'O2')
 info['extreme']=extreme(x,names,b,z[endpoint].to_numpy())
 if info['qualified_for_bounded_interpretation']:
  tmp=x.copy();j=names.index(st.MEAN);tmp[:,j]=3.
  info.update(rdmat(tmp,tmp+np.eye(len(b))[j],b,V))
 return info
def fdev_pair():
 # require a direct device reading in the same hour as each low; no backfill
 src=latest.filter(pl.col('tm')>=1440).with_columns((pl.col('tm')//60).cast(pl.Int32).alias('dh'))
 last=src.group_by('id','dh').agg(pl.col('lvl').last())
 el=elig.filter(pl.col('low')==1,pl.col('now').is_in([1,2]))
 for back in [0,1]:
  el=el.join(last.select('id',(pl.col('dh')+back).cast(pl.Int32).alias('low_t'),pl.col('lvl').alias(f'l{back}')),on=['id','low_t'],how='left',validate='1:1')
 ok=el.filter(pl.col('l0')>=1,pl.col('l1')>=1)
 return dict(total=el.height,both=ok.height,both_not_lower=ok.filter(pl.col('l0')>=pl.col('now'),pl.col('l1')>=pl.col('now')).height,one_known=el.filter((pl.col('l0')>=1)|(pl.col('l1')>=1)).height)
def obsflow(t):
 death=(pl.col('known_death_hour')<=36)&(pl.col('known_death_hour')<=pl.col('unit_exit_hour'))
 return dict(**summary(t),no_pair=t.filter(pl.col('low_pairs')<1).height,death_no_prior_low=t.filter(death,pl.col('low').fill_null(0)==0).height,exit_no_prior_low=t.filter(pl.col('unit_exit_hour')<36,~death.fill_null(False),pl.col('low').fill_null(0)==0).height,observed_alive36_no_low=t.filter(pl.col('end36')>=36,pl.col('low_pairs')>0,pl.col('low')==0,~death.fill_null(False)).height)
oout={'concurrent_device':fdev_pair(),'flows':{},'models':{}}
low=elig.filter(pl.col('now').is_in([1,2]))
assert not low.filter(pl.col('now_t')>=1440).height
withobs=pl.col('low_pairs')>0;cov75=pl.col('low_n')>=.75*(pl.col('end36').floor()-24)
ocases=elig.filter(withobs)
lcase=low.filter(withobs)
for name,t in [('target',elig),('low',low),('low_no_high_trace',low.filter(pl.col('support_class')<3)),('low75',low.filter(cov75)),('all75',elig.filter(cov75)),('known',elig.filter(pl.col('now')>0))]:
 l=t.filter(withobs)
 oout['flows'][name]=dict(flow=obsflow(t),early=groups(l.with_columns(pl.Series('g',c['label_bins'](l[st.MEAN].to_numpy()*5))),'g'))
 if l['low'].sum()>=50:
  oout['models'][name]=oximetry(l)
 save('oxy',oout)
say('o2 done',oout['concurrent_device'])
oout['generalizability']=era_model(ocases,'low') if db=='mimiciv' else within_model(ocases,'low',False)
save('oxy',oout)
