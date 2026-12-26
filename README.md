# Respiratory rate in the first ICU day

Study analysis code for MIMIC-IV v3.1 and eICU-CRD v2.0. The question is whether earlier breathing patterns distinguish admissions with a median respiratory rate of 12–20 breaths/min at hours 18–24. Each database contributed to development. Neither serves as a previously untouched validation set.

## Access and privacy

Obtain the data directly from [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [eICU](https://physionet.org/content/eicu-crd/2.0/) under their individual access conditions. No data, derived patient files, database credentials or fitted models are distributed here. Maintain the same access controls on local results. Do not commit outputs.

## Setup

Use Python 3.13 in a virtual environment. The dependency versions in requirements.txt describe the packaging environment. Install the PostgreSQL client library for psycopg or use its binary distribution. From the repository root run

    python -m pip install -r requirements.txt
    python analysis/smoke_test.py

The smoke test uses generated values only. It checks both clustering branches, model nesting, spline and subgroup fitting, threshold boundaries and the time-varying survival solver. It does not establish reproduction of clinical results.

## Running with authorized data

Configure local libpq service names mimiciv and eicu using a read-only account. The connection adapter sets default_transaction_read_only. Prepare MIMIC-IV hospital, ICU and derived schemas, including the derived vital signs, ventilation and severity tables, and eICU tables with the pivoted vital signs view on its search path. Check the table inventory in SCHEMA.md, column definitions, units, time offsets and local derivations against your installation before running. These files do not provision PostgreSQL. Use a secure working copy with sufficient memory. Never disable Python assertions.

    python analysis/primary.py mimiciv primary
    python analysis/primary.py eicu primary

Use either database name with these further commands

    python analysis/primary.py eicu course
    python analysis/primary.py eicu time
    python analysis/primary.py eicu diseases
    python analysis/primary.py eicu hour48
    python analysis/primary.py eicu organs
    python analysis/sensitivity.py eicu six_window
    python analysis/sensitivity.py eicu impute
    python analysis/sensitivity.py eicu observation
    python analysis/sensitivity.py eicu support
    python analysis/sensitivity.py eicu groups48

Outputs are written next to the scripts. Some include clustered estimates, small cells, internal case fingerprints and fit diagnostics. Keep them in the protected environment. Inspect convergence, failed or held terms, eligibility, counts and uncertainty before interpretation. The sensitivity scripts preserve several version-specific sample checks and can stop on other releases. Do not suppress discrepancies.

## Analysis map

- primary.py runs the four nested hospital mortality models on the same admissions within each database, spline models and hourly and neurological contrasts. The M1 model includes recent vital signs and recording coverage. M2 adds SOFA or APS. M3 adds first-day vasopressors and invasive ventilation. M4 adds recorded neurological responses, medications and recent respiratory support.
- Modules 05, 12, 20, 41, 72, 80 and 88 contain cohort queries, hourly summaries, coverage criteria, observation rules and covariate construction. Exposure is the average of available hourly medians during hours 0–18. At least 12 early and four recent hours are required. Missing hours interrupt consecutive episodes.
- Modules 97, 161, 635 and course.py cover restricted cubic splines, risk contrasts, clinical categories, competing events, later episodes and time-specific hazards. The four clinical categories use unrounded means. Module 56 contains a separate exploratory quantile analysis.
- Modules 125, 145, 145b and 271 contain overlapping diagnosis groups. Modules 184 and 198 address concurrent rate at 48 hours, treatment limitations, organ function and support. These analyses have distinct eligibility rules.
- sensitivity.py supplies the shared execution context for the extensions. Its observation task includes the eICU APS comparison. Its support task runs the oxygenation and fixed-capacity review analyses. Extension fragments are not standalone programs.

## Figures and scope

After extracting the aggregate Source_data folder from Additional file 2, run

    python plot.py path/to/Source_data local_figures

This creates eight analytical plots. Figure 1 and Figure S1 have simplified layouts. Typesetting and the editorial assembly of tables and Word files are outside this repository.

This is a portable adaptation of study scripts. Historical module numbers preserve the analysis lineage. Local credentials, private audit files, cross-run comparisons against private logs, unrelated experiments and authoring automation have been removed. The packaged code was tested with synthetic inputs and the plot script with aggregate figure sources. The adapted release has not been rerun against credentialed records. Reproducing exact results requires compatible database versions and derived definitions.
