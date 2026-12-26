bp=q.p.screen.M_BASE if db=='mimiciv' else q.p.screen.E_BASE
log=[]
def fetch(sql,tag):
 with q.p.screen.probe.audit.connect(db) as conn:
  assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'
  conn.execute("SET statement_timeout='600s'")
  return q.p.timed_read(conn,sql,db+'_648_'+tag,log)
ex=fetch(q.p.exit_sql(db),'exits')
if db=='mimiciv':
 era=fetch(bp+" SELECT c.id,p.anchor_year_group era,i.first_careunit unit FROM c JOIN mimiciv_hosp.patients p ON p.subject_id=c.patient_cluster JOIN mimiciv_icu.icustays i ON i.stay_id=c.id",'era')
 rawdev="""SELECT c.id,extract(epoch from (x.charttime-c.t0))/60.0 AS tm,extract(epoch from (x.storetime-c.t0))/60.0 et,lower(trim(x.value)) val,'chart' src
 FROM c JOIN mimiciv_icu.chartevents x ON x.stay_id=c.id AND x.itemid=226732
 AND x.charttime>=c.t0+interval '12 hour' AND x.charttime<c.t0+interval '36 hour'"""
 rawsat="""SELECT c.id,floor(extract(epoch from (v.charttime-c.t0))/3600)::int AS hour,v.spo2
 FROM c JOIN mimiciv_derived.vitalsign v ON v.stay_id=c.id AND v.charttime>=c.t0+interval '18 hour' AND v.charttime<c.t0+interval '36 hour'"""
else:
 rawdev="""SELECT c.id,x.nursingchartoffset tm,x.nursingchartentryoffset et,lower(trim(x.nursingchartvalue)) val,'nurse' src
 FROM c JOIN nursecharting x ON x.patientunitstayid=c.id AND x.nursingchartoffset>=720 AND x.nursingchartoffset<2160
 WHERE x.nursingchartcelltypevallabel='O2 Admin Device'
 UNION ALL SELECT c.id,x.respchartoffset,x.respchartentryoffset,lower(trim(x.respchartvalue)),'resp'
 FROM c JOIN respiratorycharting x ON x.patientunitstayid=c.id AND x.respchartoffset>=720 AND x.respchartoffset<2160
 WHERE x.respchartvaluelabel IN('O2 Device','Oxygen Delivery Method','Respiratory Device')"""
 rawsat="""SELECT c.id,floor(v.chartoffset/60.0)::int AS hour,v.spo2 FROM c JOIN pivoted_vital v ON v.patientunitstayid=c.id AND v.chartoffset>=1080 AND v.chartoffset<2160"""
dev=fetch(bp+',dev AS ('+rawdev+""") SELECT id,tm::float8,et::float8,src, CASE
 WHEN val IN('room air','roomair','ra','r/a','rm air','ambient air') THEN 1
 WHEN val IN('none') THEN 5
 WHEN val ~ '(endotracheal|(^|[^a-z])ett([^a-z]|$)|tracheostomy tube|oral ett|nasal ett)' THEN 4
 WHEN val ~ '(bipap|bi-pap|cpap|high.?flow|hi.?flow|hfnc|non.?invasive|(^|[^a-z])niv([^a-z]|$))' THEN 3
 WHEN val IN('nasal cannula','nc','nasal cannula with humidification','nasal cannula with reservoir','venturi mask','venti mask','cool aerosol mask','non-rebreather','non rebreather','nonrebreather mask','non-rebreather mask','oxymizer','oximizer','oxymizer cannula','oxymask','face tent','simple mask','face mask','aerosol mask','medium conc mask','o2 face tent','o2 mask','o2 cannula') THEN 2 ELSE 0 END AS tier FROM dev""",'devices')
sat=fetch(bp+',s AS ('+rawsat+""") SELECT id,hour,percentile_cont(0.5) WITHIN GROUP(ORDER BY spo2::float8) AS sat FROM s WHERE spo2 BETWEEN 50 AND 100 GROUP BY id,hour""",'saturation')
save('sources',dict(log=log,devices=dev.group_by('src','tier').len().sort('src','tier').to_dicts(),terms=st.FULL,cols=d.columns))
say('device counts',dev.group_by('tier').len().to_dicts())
