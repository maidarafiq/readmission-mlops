"""Plain-language names and value formats for the model's inputs.

The database and the model use short column names (los_days, pu_IP_365d ...). Nothing in the app
shows them: every screen goes through humanize() and fmt_value(). The 24 fields staff can edit
are described in EDIT_FIELDS.
"""
import math
import re

import pandas as pd

# --------------------------------------------------------------------------- exact names
NAMES = {
    "age": "Age (years)", "los_days": "Length of stay (days)", "admit_hour": "Hour of admission",
    "admit_dow": "Day of week admitted", "dc_dow": "Day of week discharged", "dc_hour": "Hour of discharge",
    "dc_weekend": "Discharged on a weekend", "admit_month": "Month of admission", "sex": "Sex",
    "race": "Race / ethnicity", "language": "Preferred language", "marital": "Marital status",
    "insurance": "Insurance type", "deprivation": "Neighbourhood deprivation index",
    "admission_type": "Admission type", "admission_source": "Admission source",
    "discharge_disposition": "Discharged to", "service_line": "Clinical service",
    "att_specialty": "Attending doctor's specialty", "weight_kg": "Weight at admission (kg)",
    "weight_recorded": "Weight recorded at admission", "hosp_bed": "Hospital size (beds)",
    "hosp_teaching": "Teaching hospital", "hosp_urban": "Hospital setting (urban / rural)",
    "hosp_owner": "Hospital ownership", "hospital_id": "Hospital",
    "dx_n": "Number of diagnoses", "dx_n_chronic": "Number of chronic conditions",
    "dx_n_chapters": "Number of diagnosis categories", "dx_n_poa_N": "Diagnoses not present on admission",
    "dx_poa_unknown": "Diagnoses with unknown admission status", "dx_primary": "Primary diagnosis",
    "dx_primary_chapter": "Primary diagnosis category", "proc_n": "Number of procedures",
    "proc_code": "Main procedure code", "proc_any": "Had a procedure",
    "med_n": "Number of medications", "med_n_classes": "Number of medication classes",
    "med_n_cont": "Medications continued at discharge",
    "med_n_cont_po": "Oral medications continued at discharge", "med_n_iv": "IV medications given",
    "med_n_stopped": "Medications stopped before discharge", "med_any": "Medication record available",
    "ut_n": "Number of unit transfers", "ut_icu_any": "Spent time in intensive care",
    "ut_stepdown_any": "Spent time in step-down unit", "ut_h_total": "Total hours in hospital units",
    "ut_ward_frac": "Share of time on a general ward", "ut_last_unit": "Last unit before discharge",
    "ut_ed_los_h": "Hours in the emergency department", "ut_icu_then_step": "Intensive-care / step-down transfers",
    "ut_h_ED": "Hours in the emergency department", "ut_h_WARD": "Hours on a general ward",
    "ut_h_ICU": "Hours in intensive care", "ut_h_STEPDOWN": "Hours in step-down unit",
    "pu_n_hosp": "Different hospitals visited before admission",
    "pu_same_hosp_frac": "Share of earlier visits at this hospital",
    "pu_hosp_missing": "Earlier visits with unknown hospital",
    "pu_ip_ed_365": "Inpatient + emergency visits in the past year",
    "pu_total_730": "All hospital visits in the past 2 years",
    "pu_any_days_since": "Days since last hospital visit",
    "dp_row_missing": "No discharge-planning record", "dp_followup_days": "Days until follow-up appointment",
    "dp_followup_missing": "No follow-up appointment booked", "dp_followup_le7": "Follow-up within 7 days",
    "dp_home_health": "Home-health referral made", "dp_medrec": "Medication reconciliation done",
    "dp_edu": "Patient education completed", "lab_n_total": "Number of lab results",
    "lab_n_types": "Number of different lab tests", "lab_egfr_proxy": "Kidney function index (1 / creatinine)",
    "lab_bun_creat_ratio": "Urea-to-creatinine ratio", "lab_anemia_dc": "Anaemia at discharge (haemoglobin < 10)",
    "lab_hypona_dc": "Low sodium at discharge", "lab_alb_low_dc": "Low albumin at discharge",
}
VISIT = {"IP": "Inpatient", "ED": "Emergency", "OP": "Outpatient"}
LABS = {"Sodium": "Sodium", "Potassium": "Potassium", "Creatinine": "Creatinine", "Glucose": "Glucose",
        "Hemoglobin": "Haemoglobin", "Albumin": "Albumin", "Bun": "Blood urea nitrogen",
        "Wbc": "White blood cell count", "Inr": "INR (clotting)", "Lactate": "Lactate",
        "Hba1C": "HbA1c", "Bnp": "BNP (heart strain marker)", "Troponin_I": "Troponin I"}
VITALS = {"HR": "Heart rate", "SBP": "Systolic blood pressure", "DBP": "Diastolic blood pressure",
          "SPO2": "Oxygen saturation", "TEMP": "Temperature", "RR": "Breathing rate"}
STATS = {"first": "first reading", "last": "at discharge", "min": "lowest", "max": "highest",
         "mean": "average", "std": "variation", "count": "number of readings", "delta": "change during stay",
         "hrs_last_to_dc": "hours from last test to discharge"}
COMORB = {"hf": "Heart failure", "copd": "COPD", "ckd": "Chronic kidney disease", "dm": "Diabetes",
          "cancer": "Cancer", "dementia": "Dementia", "afib": "Atrial fibrillation",
          "noncompliance": "Non-adherence to treatment", "aki": "Acute kidney injury", "sepsis": "Sepsis"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
YESNO = {"dc_weekend", "weight_recorded", "hosp_teaching", "proc_any", "med_any", "ut_icu_any",
         "ut_stepdown_any", "dp_row_missing", "dp_followup_missing", "dp_followup_le7", "dp_home_health",
         "dp_medrec", "dp_edu", "lab_anemia_dc", "lab_hypona_dc", "lab_alb_low_dc"}
WINDOW = {30: "30 days", 90: "90 days", 180: "6 months", 365: "year", 730: "2 years"}


def _window(d: int) -> str:
    return WINDOW.get(d, f"{d} days")


def humanize(feature: str) -> str:
    """Readable name for any model input, e.g. pu_ED_180d -> 'Emergency visits in the past 6 months'."""
    if feature in NAMES:
        return NAMES[feature]
    m = re.fullmatch(r"pu_(IP|ED|OP)_(\d+)d", feature)
    if m:
        return f"{VISIT[m[1]]} visits in the past {_window(int(m[2]))}"
    m = re.fullmatch(r"pu_(IP|ED|OP)_days_since", feature)
    if m:
        return f"Days since last {VISIT[m[1]].lower()} visit"
    m = re.fullmatch(r"lab_(.+)_(first|last|min|max|mean|count|delta|hrs_last_to_dc)", feature)
    if m and m[1] in LABS:
        return f"{LABS[m[1]]} ({STATS[m[2]]})"
    m = re.fullmatch(r"vit_([A-Z0-9]+)_d24_(mean|min|max)", feature)
    if m and m[1] in VITALS:
        return f"{VITALS[m[1]]} ({STATS[m[2]]}, last 24 hours)"
    m = re.fullmatch(r"vit_([A-Z0-9]+)_abn24", feature)
    if m and m[1] in VITALS:
        return f"Abnormal {VITALS[m[1]].lower()} readings in last 24 hours"
    m = re.fullmatch(r"vit_([A-Z0-9]+)_(first|last|min|max|mean|std|count|delta)", feature)
    if m and m[1] in VITALS:
        return f"{VITALS[m[1]]} ({STATS[m[2]]})"
    m = re.fullmatch(r"cm_(.+)", feature)
    if m:
        return f"History of {COMORB.get(m[1], m[1]).lower()}" if m[1] != "sepsis" else "Sepsis diagnosis"
    m = re.fullmatch(r"sec_(.+)", feature)
    if m:
        return f"Secondary diagnosis {m[1]}"
    m = re.fullmatch(r"dxch_(.+)", feature)
    if m:
        return f"Diagnosis category: {m[1].replace('_', ' ')}"
    m = re.fullmatch(r"medcont_(.+)", feature)
    if m:
        return f"{m[1].replace('_', ' ').title()} medication continued at discharge"
    m = re.fullmatch(r"medc_(.+)", feature)
    if m:
        return f"{m[1].replace('_', ' ').title()} medication given"
    return feature.replace("_", " ").strip().capitalize()


def is_yesno(feature: str) -> bool:
    return feature in YESNO or feature.startswith(("cm_", "sec_", "dxch_", "medcont_", "medc_"))


def _isnull(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA


def fmt_value(feature: str, v) -> str:
    """A value as a person would read it: Yes / No, day names, rounded numbers."""
    if _isnull(v):
        return "not recorded"
    if is_yesno(feature):
        try:
            return "Yes" if float(v) > 0 else "No"
        except (TypeError, ValueError):
            return str(v)
    if feature in ("admit_dow", "dc_dow"):
        return DAYS[int(v) % 7]
    if feature == "admit_month":
        return MONTHS[(int(v) - 1) % 12]
    if isinstance(v, str):
        return v.replace("_", " ")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x == int(x) and abs(x) < 1e6:
        return f"{int(x)}"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def sentence(reason: dict) -> str:
    """'Length of stay (days) = 2.1 raises the risk' for one explanation item."""
    f = reason["feature"]
    direction = "raises" if reason.get("impact", 0) > 0 else "lowers"
    return f"**{humanize(f)}**: {fmt_value(f, reason.get('value'))} {direction} the risk"


# --------------------------------------------------------------------------- editable fields
# kind: int | float | cat | yesno.  group decides where the field sits on the form.
EDIT_FIELDS = [
    # patient and admission
    dict(f="age", group="Patient and admission", kind="int", lo=0, hi=130, step=1, unit="years"),
    dict(f="sex", group="Patient and admission", kind="cat"),
    dict(f="insurance", group="Patient and admission", kind="cat"),
    dict(f="admission_type", group="Patient and admission", kind="cat"),
    dict(f="admission_source", group="Patient and admission", kind="cat"),
    dict(f="service_line", group="Patient and admission", kind="cat"),
    dict(f="los_days", group="Patient and admission", kind="float", lo=0.0, hi=365.0, step=0.5, unit="days"),
    dict(f="discharge_disposition", group="Patient and admission", kind="cat"),
    # clinical picture
    dict(f="dx_n", group="Clinical picture", kind="int", lo=0, hi=60, step=1),
    dict(f="dx_n_chronic", group="Clinical picture", kind="int", lo=0, hi=60, step=1),
    dict(f="proc_n", group="Clinical picture", kind="int", lo=0, hi=60, step=1),
    dict(f="med_n_cont", group="Clinical picture", kind="int", lo=0, hi=80, step=1),
    dict(f="ut_icu_any", group="Clinical picture", kind="yesno"),
    # care before and after the stay
    dict(f="pu_IP_365d", group="Care before and after the stay", kind="int", lo=0, hi=50, step=1),
    dict(f="pu_ED_365d", group="Care before and after the stay", kind="int", lo=0, hi=50, step=1),
    dict(f="dp_followup_days", group="Care before and after the stay", kind="float", lo=0.0, hi=180.0, step=1.0, unit="days"),
    dict(f="dp_home_health", group="Care before and after the stay", kind="yesno"),
    # labs and vitals at discharge
    dict(f="lab_Sodium_last", group="Labs and vitals at discharge", kind="float", lo=100.0, hi=170.0, step=1.0, unit="mmol/L"),
    dict(f="lab_Hemoglobin_last", group="Labs and vitals at discharge", kind="float", lo=3.0, hi=22.0, step=0.1, unit="g/dL"),
    dict(f="lab_Creatinine_last", group="Labs and vitals at discharge", kind="float", lo=0.2, hi=20.0, step=0.1, unit="mg/dL"),
    dict(f="lab_Albumin_last", group="Labs and vitals at discharge", kind="float", lo=1.0, hi=6.0, step=0.1, unit="g/dL"),
    dict(f="vit_SBP_last", group="Labs and vitals at discharge", kind="float", lo=50.0, hi=260.0, step=1.0, unit="mmHg"),
    dict(f="vit_HR_last", group="Labs and vitals at discharge", kind="float", lo=20.0, hi=220.0, step=1.0, unit="beats/min"),
    dict(f="vit_SPO2_last", group="Labs and vitals at discharge", kind="float", lo=50.0, hi=100.0, step=1.0, unit="%"),
]
GROUPS = list(dict.fromkeys(f["group"] for f in EDIT_FIELDS))

# typical adult reference ranges, used only to draw the "labs and vitals" chart
REFERENCE = {
    "lab_Sodium_last": (135, 145), "lab_Hemoglobin_last": (12, 17.5), "lab_Creatinine_last": (0.6, 1.3),
    "lab_Albumin_last": (3.5, 5.0), "vit_SBP_last": (90, 140), "vit_HR_last": (60, 100),
    "vit_SPO2_last": (95, 100),
}


def field_label(spec: dict) -> str:
    """Label on the form, with the unit where it helps: 'Sodium at discharge (mmol/L)'."""
    f = spec["f"]
    m = re.fullmatch(r"lab_(.+)_last", f) or re.fullmatch(r"vit_(.+)_last", f)
    if m:
        base = f"{(LABS if f.startswith('lab_') else VITALS).get(m[1], m[1])} at discharge"
    else:
        base = humanize(f)
    unit = spec.get("unit")
    if unit and unit.lower() not in base.lower():
        return f"{base} ({unit})"
    return base
