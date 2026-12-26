import hashlib

import json

import sys

import time

import traceback

from importlib.util import module_from_spec,spec_from_file_location

from pathlib import Path

import polars as pl

from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent

spec=spec_from_file_location('cv_source_completion',ROOT/'145_Q04_CV_disease_prognosis.py')

a=module_from_spec(spec)

spec.loader.exec_module(a)

q,p,st=a.q,a.p,a.st

def source_sql(db):
    if db=='mimiciv':
        return a.disease_sql(db)
    expressions=','.join(f'({condition}) AS {name}' for name,condition in a.flags().items())
    dict_agg=','.join(f'max({name}::int) {name}' for name in a.DISEASES)
    diag_agg=','.join(f'max(m.{name}) episode_{name},coalesce(max(m.{name}) FILTER(WHERE x.diagnosisoffset<1440),0) known_{name}' for name in a.DISEASES)
    history_agg=','.join(f'max({name}::int) known_{name}' for name in a.DISEASES)
    final=','.join(f'coalesce(d.episode_{name},0) episode_{name},greatest(coalesce(d.known_{name},0),coalesce(h.known_{name},0)) known_{name}' for name in a.DISEASES)
    return p.screen.E_BASE+f""", pairs AS (
        SELECT DISTINCT diagnosisstring,coalesce(icd9code,'') icd9code FROM diagnosis
        WHERE lower(diagnosisstring) !~ '(suspected|rule[ -]?out|ruled[ -]?out)'), tokens AS (
        SELECT diagnosisstring,icd9code,upper(replace(trim(token),'.','')) code,lower(diagnosisstring) path
        FROM pairs CROSS JOIN LATERAL regexp_split_to_table(icd9code,'[,;[:space:]]+') token), raw_dict AS (
        SELECT *,CASE WHEN code ~ '^[0-9VE]' THEN 9 WHEN code<>'' THEN 10 ELSE 0 END version FROM tokens), marked_dict AS (
        SELECT *,{expressions} FROM raw_dict), dictionary AS (
        SELECT diagnosisstring,icd9code,{dict_agg} FROM marked_dict GROUP BY diagnosisstring,icd9code), diag AS (
        SELECT c.id,{diag_agg},count(*) episode_code_rows,count(*) FILTER(WHERE x.diagnosisoffset<1440) known_code_rows
        FROM c JOIN patient e ON e.patientunitstayid=c.id JOIN diagnosis x ON x.patientunitstayid=c.id
        AND x.diagnosisoffset<=e.unitdischargeoffset JOIN dictionary m ON m.diagnosisstring=x.diagnosisstring
        AND m.icd9code=coalesce(x.icd9code,'') GROUP BY c.id), hist_raw AS (
        SELECT c.id,0 version,''::text code,lower(x.pasthistorypath) path FROM c JOIN pasthistory x ON x.patientunitstayid=c.id
        AND x.pasthistoryoffset<1440 AND x.pasthistoryenteredoffset<1440
        WHERE coalesce(nullif(lower(trim(x.pasthistoryvalue)),''),nullif(lower(trim(x.pasthistoryvaluetext)),''),'') NOT IN
        ('','not performed','not obtainable','unknown','unable to obtain','unable to assess')), hist_marked AS (
        SELECT *,{expressions} FROM hist_raw), history AS (SELECT id,{history_agg},count(*) known_code_rows FROM hist_marked GROUP BY id)
        SELECT c.id,{final},coalesce(d.episode_code_rows,0) episode_code_rows,
        coalesce(d.known_code_rows,0)+coalesce(h.known_code_rows,0) known_code_rows
        FROM c LEFT JOIN diag d USING(id) LEFT JOIN history h USING(id)"""
