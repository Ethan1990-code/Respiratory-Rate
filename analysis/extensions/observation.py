log=[]
with q.p.screen.probe.audit.connect(db) as conn:
 assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'
 conn.execute("SET statement_timeout='600s'")
 exits=q.p.timed_read(conn,q.p.exit_sql(db),db+'_647_exit',log)
d=complete.join(exits,on='id',how='left',validate='1:1').with_columns(
 pl.min_horizontal(pl.col('unit_exit_hour'),pl.col('known_death_hour').fill_null(float('inf')),pl.lit(72.)).alias('observation_end'))
d=d.with_columns(pl.when((pl.col('known_death_hour')<=pl.col('unit_exit_hour'))&(pl.col('known_death_hour')<=72)).then(pl.lit('known_death'))
 .when(pl.col('unit_exit_hour')<72).then(pl.lit('ICU_exit_before_known_death')).otherwise(pl.lit('administrative72')).alias('end_type'))
proc=old['process_data'](d,h)
pass
last=proc['last_pair_end'].to_numpy();end=proc['observation_end'].to_numpy().astype(float)
event=proc['documented_event'].to_numpy().astype(bool)
cause=np.where(proc['end_type'].to_numpy()=='known_death',2,3)
term=proc['end_type'].to_numpy()!='administrative72'
terminal=term&(last>=np.floor(end))
time0=np.where(event,proc['rr_recurrence_hour'].fill_null(0).to_numpy(),np.where(terminal,end,last))-24
status=np.where(event,1,np.where(terminal,cause,0))
time1=np.where(event,time0,np.where(term,end-24,time0))
status1=np.where(event,1,np.where(term,cause,0))
assert min(time0)>0 and max(time0)<=48
gr=c['label_bins'](proc[st.MEAN].to_numpy()*5);allg=c['label_bins'](d[st.MEAN].to_numpy()*5)
cov75=proc['future_coverage'].to_numpy()>=.75
assert sum(cov75)==dict(eicu=23549,mimiciv=32458)[db]
assert np.bincount(status).tolist()==dict(eicu=[14683,5555,177,7187],mimiciv=[15724,6721,239,11578])[db]
rr=dict(query=log,at_risk=proc.height,without_pair=d.height-proc.height,groups=[],casehash=old['case_hash'](proc))
for i in range(4):
 mask=gr==i;n=int(mask.sum());N=int((allg==i).sum())
 def est(t,s):return c['aj_curve'](t[mask],s[mask],np.ones(n),np.array([12.,48.])).tolist()
 z=est(time0,status)
 target=dict(eicu=[9.5,20.7,39,58.6],mimiciv=[6.8,18.6,41.2,57.5])[db][i]
 assert abs(z[1][0]*100-target)<.051
 a=dict(group=i,N=N,observable=n,no_pair=N-n,detected=int(event[mask].sum()),death=int((status[mask]==2).sum()),ICU_exit=int((status[mask]==3).sum()),early_censor=int(((status[mask]==0)&(time0[mask]<48)).sum()),admin72=int(((status[mask]==0)&(time0[mask]==48)).sum()),adequate75=int(cov75[mask].sum()),known_terminal_in_gap=int((status[mask]!=status1[mask]).sum()),original=z,terminal_extended=est(time1,status1),observed_pair_yield=float(event[mask].mean()),all_admissions_yield=float(event[mask].sum()/N))
 assert sum(a[v] for v in ['no_pair','detected','death','ICU_exit','early_censor','admin72'])==N
 rr['groups'].append(a)
save('observation',rr)
