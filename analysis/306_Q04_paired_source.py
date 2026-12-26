import hashlib

import json

import time

import traceback

from importlib.util import module_from_spec, spec_from_file_location

from pathlib import Path

import numpy as np

import polars as pl

from statsmodels.stats.multitest import multipletests

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location("source_reuse", ROOT / "293_Q04_dynamic_normal.py")

r = module_from_spec(spec)

spec.loader.exec_module(r)

p, q, b, st = r.p, r.q, r.b, r.st

OUT = ROOT / "307_eicu_Q04_paired_source_results.json"

def summarize_pairs(pairs):
    delta = pairs["monitor_rr"].to_numpy() - pairs["rr"].to_numpy()
    return {"paired_hours": pairs.height, "admissions": pairs["id"].n_unique(),
        "monitor_minus_chart_mean": float(delta.mean()),
        "difference_quantiles_025_25_50_75_975": np.quantile(delta, [.025,.25,.5,.75,.975]).tolist(),
        "fraction_abs_difference_over3": float((np.abs(delta) > 3).mean()),
        "fraction_exact_equal": float((delta == 0).mean()),
        "chart_hour_normal_monitor_over24": pairs.filter(pl.col("rr").is_between(12,20), pl.col("monitor_rr") > 24).height,
        "chart_hour_normal_denominator": pairs.filter(pl.col("rr").is_between(12,20)).height,
        "weighting": "descriptive_hour_weighted_no_independence_claim"}
