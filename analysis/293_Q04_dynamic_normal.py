import hashlib

import json

import sys

import time

import warnings

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

import statsmodels.api as sm

from scipy.special import expit

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

sp = spec_from_file_location("recovery_reuse", ROOT / "198_Q04_organ_support.py")

organ = module_from_spec(sp)

sp.loader.exec_module(organ)

a = organ.a

b, q, p, st = a.b, a.q, a.p, a.st

LANDMARKS = [24, 36, 48, 60]

def run_length_features(hours, landmark):
    z = hours.filter(pl.col("hour") >= landmark - 24, pl.col("hour") < landmark).sort("id", "hour")
    valid = z.filter(pl.col("rr").is_not_null())
    history = valid.group_by("id").agg(
        pl.col("rr").filter(pl.col("hour") < landmark - 6).mean().truediv(5).alias("recent_history5"),
        (pl.col("rr") > 24).filter(pl.col("hour") < landmark - 6).mean().alias("recent_high_fraction"),
        pl.col("rr").filter(pl.col("hour") < landmark - 6).len().alias("recent_history_hours"))
    good = valid.filter(pl.col("rr").is_between(12, 20))
    good = good.with_columns(pl.col("hour").diff().over("id").fill_null(99).alias("gap"))
    good = good.with_columns((pl.col("gap") != 1).cast(pl.Int32).cum_sum().over("id").alias("segment"))
    runs = good.group_by("id", "segment").agg(pl.col("hour").max().alias("last_hour"), pl.len().alias("normal_hours"))
    runs = runs.filter(pl.col("last_hour") == landmark - 1).select("id", "normal_hours")
    return history.join(runs, on="id", how="left", validate="1:1")

def independent_columns(columns):
    matrix = np.empty((len(next(iter(columns.values()))), 0))
    names, removed = [], []
    for name, values in columns.items():
        candidate = np.column_stack([matrix, np.asarray(values, float)])
        assert np.isfinite(candidate).all()
        if np.linalg.matrix_rank(candidate) == candidate.shape[1]:
            matrix = candidate
            names.append(name)
        else:
            removed.append(name)
    return matrix, names, removed
