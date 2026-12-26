# Local PostgreSQL dependencies

MIMIC-IV relations referenced by the SQL

- mimiciv_derived.bg
- mimiciv_derived.chemistry
- mimiciv_derived.first_day_sofa
- mimiciv_derived.gcs
- mimiciv_derived.icustay_detail
- mimiciv_derived.oxygen_delivery
- mimiciv_derived.sepsis3
- mimiciv_derived.sofa
- mimiciv_derived.vasoactive_agent
- mimiciv_derived.ventilation
- mimiciv_derived.ventilator_setting
- mimiciv_derived.vitalsign
- mimiciv_hosp.admissions
- mimiciv_hosp.diagnoses_icd
- mimiciv_hosp.patients
- mimiciv_icu.chartevents
- mimiciv_icu.icustays
- mimiciv_icu.inputevents
- mimiciv_icu.procedureevents

eICU relations resolved through the service search path

- patient
- apachepatientresult
- pivoted_vital
- respiratorycare
- respiratorycharting
- careplangeneral
- nursecharting
- infusiondrug
- treatment
- diagnosis
- admissiondx
- pasthistory
- lab

Time origin is ICU entry. MIMIC-IV uses timestamps and eICU uses minute offsets. Check site-specific pivoted vital definitions and any additional aliases in the SQL before running.
