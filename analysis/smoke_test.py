'''No database or real observations are used.'''
import runpy
from primary import ROOT, q, st, layers, np, pl, api, course, compare, knots, bounds
for module in ROOT.glob('*.py'):
    if module.name!='smoke_test.py':
        runpy.run_path(str(module))
rng=np.random.default_rng(420)
n=3200
data={k:rng.normal(size=n) for k in st.FULL}
data.update({k:rng.binomial(1,0.3,n) for k in q.CONTEXT})
data.update(id=np.arange(n),patient_cluster=np.arange(n)//2,hospital_cluster=rng.integers(1,32,n),
            hospital_death=rng.binomial(1,0.15,n),rr_late=rng.uniform(12,20,n),observed_stable=rng.integers(0,2,n))
data[st.MEAN]=rng.uniform(11,27,n)/5
frame=pl.DataFrame(data)
for db in ('mimiciv','eicu'):
    f=layers(frame,db)
    assert list(f)==['M1','M2','M3','M4']
    assert len(set(row['admissions'] for row in f.values()))==1
    assert 'admission_severity' not in f['M1']['terms'] and 'admission_severity' in f['M2']['terms']
    assert 'mv_recorded' not in f['M2']['terms'] and 'mv_recorded' in f['M3']['terms']
    assert 'eye_missing' in f['M4']['terms']
    assert compare(frame,db,'observed_stable')['strata']
    assert api['shape'](frame,db,'all',True,knots,bounds)
    for fn in [q.neuro_sql,q.drugs_sql,q.support_sql,q.r.rr_sql,q.p.screen.hourly_sql]:
        assert 'select' in fn(db).lower()
assert course['label_bins']([11.9,12,20,20.5,24,24.1]).tolist()==[0,1,1,2,2,3]
runpy.run_path(str(ROOT/'course.py'))['test']()
print('PASS: synthetic nested models, clustering, splines, six-hour interaction, analysis imports, SQL construction, category boundaries and survival solver')
