if db=='eicu':
 more=fetch(bp+',dev AS ('+rawdev+""") SELECT id,tm::float8,et::float8,src,6 tier FROM dev WHERE val IN('ventilator','vent','vented','mechanical ventilation','mech vent','ventilator/ett','mechanical ventilator','ventilator - adult')""",'explicitvent')
 devx=dev.join(more.select('id','tm','et','src'),on=['id','tm','et','src'],how='anti').vstack(more) if False else dev.join(more.unique(['id','tm','et','src']),on=['id','tm','et','src'],how='left',suffix='_vent').with_columns(pl.when((pl.col('tier')==0)&pl.col('tier_vent').is_not_null()).then(6).otherwise(pl.col('tier')).alias('tier')).drop('tier_vent')
else:devx=dev
def getdev(devx):
 # Explicit "none" on device field in MIMIC vs room air in eICU. Airway/ventilator and NIV/HFNC pooled.
 obs=devx.with_columns(pl.when((pl.col('tier')==5)&pl.lit(db=='mimiciv')).then(1).when(pl.col('tier').is_in([3,4,6])).then(3).when(pl.col('tier')==5).then(0).otherwise(pl.col('tier')).alias('level'))
 obs=obs.with_columns(((pl.col('tm')//360).cast(pl.Int32)).alias('win'))
 valid=obs.filter(pl.col('et')>=pl.col('tm'),pl.col('et')<360*(pl.col('win')+1))
 # last evaluation, unknown remains unknown; concurrent conflicting categories not assigned
 latest=valid.group_by('id','win','tm').agg(pl.when(pl.col('level').n_unique()==1).then(pl.col('level').first()).otherwise(-1).alias('lvl')).sort('id','tm')
 both=latest.group_by('id','win').agg(pl.col('lvl').last(),pl.col('tm').last(),pl.col('lvl').n_unique().alias('distinct_levels'))
 return obs,valid,latest,both
obs,valid,latest,both=getdev(devx)
def stage(win,label):
 return both.filter(pl.col('win')==win).select('id',pl.col('lvl').alias(label),pl.col('tm').alias(label+'_t'),pl.col('distinct_levels').alias(label+'_n'))
s0=sat.filter(pl.col('hour')<24).sort('id','hour').group_by('id').agg(pl.len().alias('n0'),pl.col('sat').median().alias('med0'),pl.col('sat').last().alias('s0'),pl.col('hour').last().alias('sh0'))
dd=d.join(ex,on='id',how='left',validate='1:1').join(s0,on='id',how='left',validate='1:1')
assert dd.filter(pl.col('spo2_late')!=pl.col('med0')).height==0 and dd['med0'].null_count()==0
dd=dd.with_columns(pl.min_horizontal('unit_exit_hour',pl.col('known_death_hour').fill_null(1e5),pl.lit(36.)).alias('end36'),((pl.col('s0')>=94)&(pl.col('n0')>=4)&(pl.col('med0')>=94)).alias('target'))
assert dd['end36'].min()>24
for win,l in [(2,'pre'),(3,'now')]:dd=dd.join(stage(win,l),on='id',how='left',validate='1:1').with_columns(pl.col(l).fill_null(-2))
def post(v,col,name,low):
 values=v.select('id','hour',col).filter(pl.col('hour').is_between(24,35),pl.col(col).is_not_null()).join(dd.select('id','end36'),on='id',validate='m:1').filter(pl.col('hour')+1<=pl.col('end36')).sort('id','hour')
 assert values.unique(['id','hour']).height==values.height
 pair=values.with_columns((pl.col('hour')-pl.col('hour').shift(1).over('id')==1).alias('pair'),low.alias('abnormal'))
 pair=pair.with_columns((pl.col('pair')&pl.col('abnormal')&pl.col('abnormal').shift(1).over('id')).alias('event'))
 return pair.group_by('id').agg(pl.col('hour').filter(pl.col('event')).min().alias(name+'_t'),pl.col('pair').sum().alias(name+'_pairs'),pl.len().alias(name+'_n'),pl.col('event').any().cast(pl.Int32).alias(name))
for au in [post(sat,'sat','low',pl.col('sat')<92),post(h,'rr','fast',pl.col('rr')>24)]:
 dd=dd.join(au,on='id',how='left',validate='1:1')
dd=dd.with_columns(pl.col('low_n','low_pairs','fast_n','fast_pairs').fill_null(0),pl.when((pl.col('pre')<1)|(pl.col('now')<1)).then(-1).when(pl.col('pre')>pl.col('now')).then(1).when(pl.col('pre')<pl.col('now')).then(3).when(pl.col('now')==3).then(2).otherwise(0).alias('change'))
def summary(t):
 return dict(n=t.height,hosp=t['hospital_cluster'].n_unique(),deaths=int(t['hospital_death'].sum()),fastpair=t.filter(pl.col('fast_pairs')>0).height,fast=int(t['fast'].sum()),opportunity=t.filter(pl.col('low_pairs')>0).height,low=int(t['low'].sum()),by36=t.filter(pl.col('end36')<36).height)
def groups(t,group):
 return {str(ix[0]):summary(sub) for ix,sub in t.group_by(group)}
elig=dd.filter(pl.col('target'))
audit=dict(log=log,pre=groups(dd,'pre'),now=groups(dd,'now'),changes=groups(dd,'change'),target=groups(elig,'now'),paired=dd.group_by('pre','now').agg(pl.len(),pl.col('hospital_death').sum(),pl.col('low').sum()).sort('pre','now').to_dicts(),chart=obs.group_by('src','level').len().to_dicts(),ontime=valid.group_by('src','level').len().to_dicts(),before24=summary(dd),sats=summary(elig))
save('audit',audit);say('target',audit['target'])
