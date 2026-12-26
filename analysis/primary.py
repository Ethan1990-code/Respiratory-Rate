'''First-day respiratory history. Use a credentialed local database only.'''
import json
import runpy
from pathlib import Path
import polars as pl
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT/'97_Q04_story_strengthening.py'))
q = api['q']
st = q.st
compare = runpy.run_path(str(ROOT/'635_Q04_followup.py'))['comparison']
course = runpy.run_path(str(ROOT/'161_Q04_course_extension.py'))
knots = [13.61111111111111,16.36111111111111,18.294117647058822,22.166666666666668]
bounds = [12.219131944444445,25.194444444444443]

def layers(frame, db):
    # All four models use the same complete-case cohort.
    fits = {}
    for label, omit in [('M1', {'admission_severity','pressor_recorded','mv_recorded'}),
                        ('M2', {'pressor_recorded','mv_recorded'}), ('M3',set()), ('M4',set())]:
        x, names, constants = q.design(frame, label=='M4')
        cols = [i for i, name in enumerate(names) if name not in omit]
        used = [names[i] for i in cols]
        info, beta, cov = api['fit'](frame,x[:,cols],used,db,label)
        if not info['qualified_for_bounded_interpretation']:
            raise RuntimeError(f'{label}: check warnings, rank and convergence')
        fits[label] = dict(info['history_linear'], terms=used, structural_constants=constants,
                           admissions=frame.height, deaths=int(frame['hospital_death'].sum()))
    return fits

def main(db):
    with q.p.screen.probe.audit.connect(db) as conn:
        assert conn.execute('show transaction_read_only').fetchone()[0]=='on'
        log = []
        d,h = q.cohort(conn,db,log)
        for name,sql in [('neurology',q.neuro_sql),('drugs',q.drugs_sql),('support',q.support_sql)]:
            d=d.join(q.p.timed_read(conn,sql(db),name,log),on='id',how='left',validate='1:1')
        d=q.encode(d)
    measured=d.drop_nulls(['eye','motor']).with_columns(
        ((pl.col('eye')==4)&(pl.col('motor')==6)).cast(pl.Int32).alias('max_eye_motor'))
    all6=d.filter(pl.col('n_late_rr')==6).with_columns(pl.col('observed_stable').cast(pl.Int32))
    results={'models':layers(d,db),'clinical_response':compare(measured,db,'max_eye_motor'),
             'six_observed':compare(all6,db,'observed_stable'),
             'spline':api['shape'](d,db,'all',True,knots,bounds),
             'all_observed_normal':layers(d.filter(pl.col('observed_stable')),db)['M4']}
    (ROOT/f'primary_{db}.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=float))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('database',choices=['mimiciv','eicu'])
    parser.add_argument('task',choices=['primary','course','diseases','hour48','organs','time'])
    args=parser.parse_args()
    programs={'course':'161_Q04_course_extension','diseases':'271_Q04_systematic_disease_subgroups',
              'hour48':'184_Q04_48h_discordance','organs':'198_Q04_organ_support','time':'course'}
    with threadpool_limits(2):
        if args.task=='primary':
            main(args.database)
        else:
            runpy.run_path(str(ROOT/(programs[args.task]+'.py')))['run'](args.database)
