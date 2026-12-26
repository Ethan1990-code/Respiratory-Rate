import hashlib

import json

import sys

import time

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

def module(label, name):
    spec = spec_from_file_location(label, ROOT / name)
    value = module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

c = module('q04_course_reuse', '161_Q04_course_extension.py')

cv = module('q04_cv_reuse', '145b_Q04_CV_source_completion.py')

b, q, p, st = c.b, c.q, c.p, c.st

SCENARIOS = ['three_vital_recovery', 'lactate_MAP_recovery', 'fever_resolution', 'low_support_stable']

def base(db):
    old = p.screen.M_BASE if db == 'mimiciv' else p.screen.E_BASE
    return old.replace("'24 hour'", "'48 hour'") if db == 'mimiciv' else old.replace('1440', '2880')

def on48(db, sql):
    old = p.screen.M_BASE if db == 'mimiciv' else p.screen.E_BASE
    assert sql.startswith(old)
    return base(db) + sql[len(old):]

def profile(d):
    return {'n': d.height, 'deaths': int(d['hospital_death'].sum()),
        'people': d['patient_cluster'].n_unique(), 'hospitals': d['hospital_cluster'].n_unique(),
        'case_set_sha256': b.case_hash(d)}

def vitals_summary(h, prefix):
    return h.group_by('id').agg(
        *[pl.col(v).median().alias(prefix + v) for v in ['rr', 'hr', 'map', 'spo2', 'temp']],
        *[pl.col(v).drop_nulls().len().alias(prefix + v + '_hours') for v in ['rr', 'temp']],
        pl.col('temp').min().alias(prefix + 'temp_min'),
        pl.col('temp').max().alias(prefix + 'temp_max'))

def lab_sql(db):
    if db == 'mimiciv':
        raw = """SELECT c.id,extract(epoch FROM(x.charttime-c.t0))/3600.0 AS hour,
          'lactate'::text label,x.lactate value FROM c JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id
          JOIN mimiciv_derived.bg x ON x.hadm_id=i.hadm_id AND x.charttime>=c.t0 AND x.charttime<c.t0+interval '48 hour'
          UNION ALL SELECT c.id,extract(epoch FROM(x.charttime-c.t0))/3600.0,'ph',x.ph FROM c
          JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id JOIN mimiciv_derived.bg x ON x.hadm_id=i.hadm_id
          AND x.charttime>=c.t0 AND x.charttime<c.t0+interval '48 hour'
          UNION ALL SELECT c.id,extract(epoch FROM(x.charttime-c.t0))/3600.0,'creatinine',x.creatinine FROM c
          JOIN mimiciv_derived.icustay_detail i ON i.stay_id=c.id JOIN mimiciv_derived.chemistry x ON x.hadm_id=i.hadm_id
          AND x.charttime>=c.t0 AND x.charttime<c.t0+interval '48 hour'"""
    else:
        raw = """SELECT c.id,x.labresultoffset/60.0 AS hour,lower(trim(x.labname)) label,x.labresult value
          FROM c JOIN lab x ON x.patientunitstayid=c.id AND x.labresultoffset>=0 AND x.labresultoffset<2880
          AND coalesce(x.labresultrevisedoffset,x.labresultoffset)<2880
          WHERE lower(trim(x.labname)) IN('lactate','ph','creatinine')"""
    return base(db) + ', raw AS (' + raw + """), valid AS (
      SELECT id,hour,label,percentile_cont(.5) WITHIN GROUP(ORDER BY value) value FROM raw
      WHERE (label='lactate' AND value BETWEEN .1 AND 30) OR (label='ph' AND value BETWEEN 6.5 AND 8)
      OR (label='creatinine' AND value BETWEEN .1 AND 20) GROUP BY id,hour,label)
      SELECT id,hour,label,value FROM valid"""

def labs_features(labs):
    first = labs.filter(pl.col('label') == 'lactate', pl.col('hour') < 24).group_by('id').agg(
        pl.col('value').max().alias('initial_lactate_max'))
    late = labs.filter(pl.col('hour') >= 36).sort('id', 'label', 'hour').group_by('id', 'label').agg(
        pl.col('value').last(), pl.col('hour').last().alias('sample_hour'))
    for label in ['lactate', 'ph', 'creatinine']:
        values = late.filter(pl.col('label') == label).select('id',
            pl.col('value').alias('latest_' + label), pl.col('sample_hour').alias('latest_' + label + '_hour'))
        first = first.join(values, on='id', how='full', coalesce=True, validate='1:1')
    return first

def recovery(d):
    previous = pl.col('hr_late').is_between(60, 100) & (pl.col('map_late') >= 65) & pl.col('temp_late').is_between(36, 37.8)
    current = pl.col('updated_hr').is_between(60, 100) & (pl.col('updated_map') >= 65) & pl.col('updated_temp').is_between(36, 37.8)
    return d.with_columns(
        current.alias('three_vital_current_target'),
        (current & ~previous).alias('three_vital_recovery'),
        pl.when(~current).then(2).when(previous).then(0).otherwise(1).alias('recovery_stratum'),
        ((pl.col('initial_lactate_max') > 2) & (pl.col('latest_lactate') <= 2) &
         (pl.col('updated_map') >= 65)).fill_null(False).alias('lactate_MAP_recovery'),
        ((pl.col('initial_temp_max') > 38) & (pl.col('updated_temp_hours') >= 2) &
         (pl.col('updated_temp_min') >= 36) & (pl.col('updated_temp_max') <= 37.8)).fill_null(False).alias('fever_resolution'),
        (current & (pl.col('updated_spo2') >= 94) & (pl.col('eye') == 4) & (pl.col('motor') == 6) &
         pl.col('support_class').is_in([1, 2])).fill_null(False).alias('low_support_stable'))

def matrix(d, updated=True, mode='categories'):
    columns = {'intercept': np.ones(d.height)}
    if mode == 'linear': columns['RR48_per5'] = d['updated_rr'].to_numpy() / 5
    elif mode == 'rcs':
        rr = b.rcs(d['updated_rr'].to_numpy(), [10, 16, 22, 30])
        columns.update({f'RR48_rcs{j}': rr[:, j] for j in range(3)})
    else:
        columns.update({f'RR48_group_{v}': (d['rr48_group'].to_numpy() == v).astype(float) for v in [0, 2, 3]})
    for name in st.FULL + [st.MEAN]: columns[name] = d[name].to_numpy()
    if updated:
        for name in ['hr', 'map', 'spo2', 'temp']: columns['updated_' + name] = d['updated_' + name].to_numpy()
        for name in q.CONTEXT: columns[name] = d[name].to_numpy()
        columns['updated_pressor_recorded'] = d['updated_pressor_recorded'].to_numpy()
    x = np.empty((d.height, 0)); names = []; removed = []
    for name, values in columns.items():
        candidate = np.column_stack([x, values])
        if np.linalg.matrix_rank(candidate) == candidate.shape[1]: x = candidate; names.append(name)
        else: removed.append(name)
    return x, names, removed

def result(d, db, name, mode='categories', updated=True, extra=None):
    x, names, removed = matrix(d, updated, mode)
    if extra:
        for col in extra:
            values = d[col].to_numpy()
            candidate = np.column_stack([x, values])
            if np.linalg.matrix_rank(candidate) == candidate.shape[1]: x = candidate; names.append(col)
            else: removed.append(col)
    info, beta, covar = b.fit(d, x, names, db, name)
    info['structurally_constant_or_redundant_terms'] = removed
    info['baseline_SOFA_or_APS_retained'] = 'admission_severity' in names
    info['events_per_parameter'] = float(info['events'] / len(names))
    info['terms'] = {}
    targets = ['RR48_per5'] if mode == 'linear' else [n for n in names if n.startswith('RR48_group_')]
    for target in targets:
        g = np.zeros(len(names)); g[names.index(target)] = 1
        info['terms'][target] = b.contrast(beta, covar, g)
    ii = [j for j, n in enumerate(names) if n.startswith('RR48_')]
    info['overall_RR'] = b.wald(beta, covar, ii)
    if mode == 'rcs': info['nonlinear_RR'] = b.wald(beta, covar, ii[1:])
    if mode == 'categories' and 'RR48_group_3' in names:
        xx = x.copy(); xx[:, ii] = 0
        r0, g0 = b.risk(xx, beta, covar)
        xx[:, names.index('RR48_group_3')] = 1
        r1, g1 = b.risk(xx, beta, covar)
        delta = g1 - g0; se = np.sqrt(delta @ covar @ delta)
        info['standardized_high_vs_normal'] = {'normal': r0, 'above24': r1,
            'risk_difference': r1['probability'] - r0['probability'],
            'CI95': (r1['probability'] - r0['probability'] + np.array([-1, 1]) * 1.96 * se).tolist(),
            'interpretation': 'associated_risk_not_RR_lowering_benefit_or_decision_tool'}
    return info

def interaction(d, db, modifier):
    missing_source = d[modifier].null_count()
    d = d.drop_nulls([modifier])
    x, names, removed = matrix(d)
    levels = sorted(d[modifier].unique().to_list())
    assert len(levels) >= 2
    cross = []
    for level in levels[1:]:
        indicator = (d[modifier].to_numpy() == level).astype(float)
        for term, value in [(f'{modifier}_{level}', indicator)] + [
                (f'RR48_group_{g}_x_{modifier}_{level}', indicator * (d['rr48_group'].to_numpy() == g)) for g in [0, 2, 3]]:
            candidate = np.column_stack([x, value])
            if np.linalg.matrix_rank(candidate) == candidate.shape[1]:
                if '_x_' in term: cross.append(len(names))
                x = candidate; names.append(term)
            else: removed.append(term)
    info, beta, covar = b.fit(d, x, names, db, 'interaction_' + modifier)
    info['interaction'] = b.wald(beta, covar, cross)
    info['missing_modifier_source_excluded_not_assumed_absent'] = missing_source
    info['strata'] = []
    for level in levels:
        g = np.zeros(len(names)); g[names.index('RR48_group_3')] = 1
        term = f'RR48_group_3_x_{modifier}_{level}'
        if level != levels[0] and term in names: g[names.index(term)] = 1
        part = d.filter(pl.col(modifier) == level)
        info['strata'].append({'level': level, **profile(part), 'high_vs_normal': b.contrast(beta, covar, g)})
    info['structurally_constant_or_redundant_terms'] = removed
    return info


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False, default=float), encoding='utf-8')

def run(db, only=None, return_data=False):
    started = time.monotonic()
    out = {'database': db, 'date': '2026-10-16', 'exploratory_nonconfirmatory': True,
        'read_only': True, 'patient_rows_written_printed_uploaded': False,
        'original_primary_changed': False, 'ECG_used': False, 'query_log': [], 'models': [], 'held': [], 'failures': [], 'complete': False,
        'only_requested_model': only}
    suffix = '_cardiac_repair' if only else ''
    def record(info):
        out['models'].append(info)
        save(f'187_{db}_Q04_48h{suffix}_checkpoint.json', out)
        print(db, info['id'], 'completed', flush=True)
    def attempt(name, fn):
        if only and name != only: return
        try: record(fn())
        except Exception as error:
            out['failures'].append({'id': name, 'error_class': type(error).__name__, 'message': str(error)[:150]})
            save(f'187_{db}_Q04_48h{suffix}_checkpoint.json', out)
            print(db, name, 'failed', type(error).__name__, flush=True)
    try:
        with p.screen.probe.audit.connect(db) as conn:
            assert conn.execute('SHOW transaction_read_only').fetchone()[0] == 'on'
            conn.execute("SET statement_timeout='600s'")
            def read(sql, tag): return p.timed_read(conn, on48(db, sql), db + '_48h_' + tag, out['query_log'])
            d = p.timed_read(conn, base(db) + ' SELECT * FROM c', db + '_48h_cohort', out['query_log'])
            out['landmark48_base'] = profile(d)
            h = read(p.screen.hourly_sql(db), 'early_vitals')
            f = p.screen.features(h.with_columns(pl.lit(None, dtype=pl.Float64).alias('fio2')))
            early = h.group_by('id').agg((pl.col('rr').filter(pl.col('hour') < 18).mean() / 5).alias(st.MEAN),
                pl.col('temp').max().alias('initial_temp_max'))
            for block in [f, early, read(p.screen.support_sql(db), 'firstday_score_support'),
                    vitals_summary(read(c.updated_vitals_sql(db), 'updated_vitals'), 'updated_')]:
                d = d.join(block, on='id', how='left', validate='1:1')
            out['before_complete_case'] = profile(d)
            need = st.FULL + [st.MEAN, 'updated_rr', 'updated_hr', 'updated_map', 'updated_spo2', 'updated_temp']
            out['missing_counts'] = {name: int(d[name].null_count()) for name in need}
            d = d.filter(pl.col('n_early_rr') >= 12, pl.col('n_late_rr') >= 4,
                pl.col('updated_rr_hours') >= 4).drop_nulls(need)
            for tag, sql in [('neuro', q.neuro_sql(db)), ('drug', q.drugs_sql(db)), ('support', q.support_sql(db))]:
                if db == 'eicu' and tag == 'neuro': sql = sql.replace("FROM '^-?[0-9]+([.][0-9]+)?'", "FROM '^-?[0-9.]+'")
                d = d.join(read(c.update_sql(db, sql), tag), on='id', how='left', validate='1:1')
            # Positive infusion charting is not proof that no record means the drug was stopped.
            pressor = p.screen.support_sql(db)
            old = p.screen.M_BASE if db == 'mimiciv' else p.screen.E_BASE
            tail = pressor[len(old):]
            if db == 'mimiciv': tail = tail.replace("'24 hour'", "'48 hour'").replace('v.endtime>c.t0', "v.endtime>c.t0+interval '42 hour'")
            else: tail = tail.replace('v.infusionoffset>=0', 'v.infusionoffset>=2520').replace('v.infusionoffset<1440', 'v.infusionoffset<2880')
            ps = read(old + tail, 'updated_pressor').select('id', pl.col('pressor_recorded').alias('updated_pressor_recorded'))
            d = q.encode(d).join(ps, on='id', how='left', validate='1:1')
            labs = p.timed_read(conn, lab_sql(db), db + '_48h_labs', out['query_log'])
            d = d.join(labs_features(labs), on='id', how='left', validate='1:1')
            sepsis = read(c.sepsis_sql(db), 'early_sepsis').select('id', 'sepsis_early_record')
            cardiac = read(cv.source_sql(db), 'CV_background').select('id',
                (pl.max_horizontal('episode_hf', 'known_hf', 'episode_ihd', 'known_ihd') > 0).cast(pl.Int32).alias('cardiac_any'))
            d = d.join(sepsis, on='id', how='left', validate='1:1').join(cardiac, on='id', how='left', validate='1:1')
            d = recovery(d).with_columns(pl.Series('rr48_group', c.label_bins(d['updated_rr'].to_numpy())),
                (pl.col('age') >= 65).cast(pl.Int32).alias('older65'))
            severity_cut = float(d['admission_severity'].median())
            d = d.with_columns((pl.col('admission_severity') >= severity_cut).cast(pl.Int32).alias('higher_initial_severity'))
            d = d.sort('id'); assert d['id'].n_unique() == d.height
            out['eligible'] = profile(d); out['severity_cut'] = severity_cut
            out['original_Q04_current_normal_subset'] = profile(d.filter(pl.col('rr_late').is_between(12, 20)))
            out['lab_coverage'] = {name: d[name].drop_nulls().len() for name in ['initial_lactate_max', 'latest_lactate', 'latest_ph', 'latest_creatinine']}
            out['RR48_categories'] = [{'group': v, **profile(d.filter(pl.col('rr48_group') == v))} for v in range(4)]
            out['RR48_quantiles'] = np.quantile(d['updated_rr'].to_numpy(), [.01, .25, .5, .75, .99]).tolist()
            out['context_counts'] = {name: int(d[name].sum()) for name in q.CONTEXT}
            out['support_classes'] = {str(i): d.filter(pl.col('support_class') == i).height for i in range(5)}
            if return_data:
                return d, out
            for mode, updated, name in [('linear', False, 'RR48_initial_adjustment'), ('linear', True, 'RR48_updated_adjustment'),
                    ('categories', True, 'RR48_clinical_categories'), ('rcs', True, 'RR48_RCS')]:
                attempt(name, lambda mode=mode, updated=updated, name=name: result(d, db, name, mode, updated))
            part = d.filter(pl.col('rr_late').is_between(12, 20))
            attempt('RR48_original_Q04_subset', lambda: result(part, db, 'RR48_original_Q04_subset', 'linear'))
            out['scenario_profiles'] = {}
            for scenario in SCENARIOS:
                subsets = [(scenario, d.filter(pl.col(scenario)))]
                if scenario != 'low_support_stable': subsets.append((scenario + '_prior_RR_above20', d.filter(pl.col(scenario), pl.col(st.MEAN) > 4)))
                for name, part in subsets:
                    groups = [{'group': v, **profile(part.filter(pl.col('rr48_group') == v))} for v in range(4)]
                    out['scenario_profiles'][name] = {'overall': profile(part), 'RR_groups': groups}
                    critical = [part.filter(pl.col('rr48_group') == v) for v in [1, 3]]
                    if part.height < 200 or min(int(part['hospital_death'].sum()), part.height - int(part['hospital_death'].sum())) < 50 or any(g.height < 50 or int(g['hospital_death'].sum()) < 10 for g in critical):
                        out['held'].append({'id': name, 'reason': 'fixed_preliminary_information_floor_not_a_negative_result'})
                        continue
                    attempt(name, lambda part=part, name=name: result(part, db, name))
            for modifier in ['recovery_stratum', 'older65', 'higher_initial_severity', 'sepsis_early_record', 'cardiac_any', 'advanced_support']:
                part = d
                if modifier == 'advanced_support':
                    part = d.filter(pl.col('support_class') > 0).with_columns((pl.col('support_class') >= 3).cast(pl.Int32).alias(modifier))
                attempt('interaction_' + modifier, lambda part=part, modifier=modifier: interaction(part, db, modifier))
            paired = d.drop_nulls(['latest_lactate', 'latest_ph', 'latest_creatinine'])
            out['lab_complete_case'] = profile(paired)
            for added in [False, True]:
                name = 'RR48_lab_paired_' + ('with_labs' if added else 'without_labs')
                extra = ['latest_lactate', 'latest_ph', 'latest_creatinine'] if added else None
                attempt(name, lambda name=name, extra=extra: result(paired, db, name, 'linear', extra=extra))
            out['complete'] = True
    except Exception as error:
        if return_data:
            raise
        out['failures'].append({'id': 'pipeline', 'error_class': type(error).__name__, 'message': str(error)[:180]})
        print(db, 'pipeline failed', type(error).__name__, flush=True)
    out['seconds'] = time.monotonic() - started
    out['actual_fits'] = len(out['models'])

    save(f'187_{db}_Q04_48h{suffix}_results.json', out)
    print(db, 'finished', out['actual_fits'], 'models; complete', out['complete'], flush=True)
