"""Feature engineering: 16 raw CSVs -> one parquet per partition. Owner: Person 1.

Ported from 01_ReadmitOps_Training_Pipeline.ipynb (cells 9-16), which in turn
builds on 06_Final_Pipeline_Experiment.ipynb. Compared with the original, the
ReadmitOps version:

  * keeps only the 76,975 labelled encounters (those in split.csv);
  * drops lab and vital measurements taken after discharge;
  * keeps only prior-utilisation visits before admission (db > 0);
  * learns everything data-dependent from the TRAINING partition only:
    categorical levels, the per-hospital lab-unit fill (lab_unit_mapping.csv),
    and which one-hot columns exist (all-zero-in-train columns are dropped).

Outputs (data/processed/)
    train.parquet, validation.parquet, future_dev.parquet, future_demo.parquet, test.parquet
    <split>_labels.parquet   readmit_30d, discharge_dt, label_available_dt
    feature_schema.json      column order, dtypes, categorical levels, dropped columns
    lab_unit_mapping.csv     unit fill learned from training encounters

Known data issue, kept as in the notebook (team decision pending):
    patients.csv uses birth_year 1900 as a placeholder for "unknown" (about 180
    encounters; real birth years start at 1921). They become ages of 119-123.

Run:  python -m src.make_split && python -m src.features
"""
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd

from src.config import (
    CAT_COLS, DROP_COLS, FEATURE_SCHEMA_PATH, ID_COLUMN, LAB_UNIT_MAPPING_PATH, PROCESSED_DIR,
    RAW_DIR, SPLIT_COUNTS, SPLIT_PATH, TARGET, TIME_COLUMN, features_path, labels_path,
)

warnings.filterwarnings("ignore")

T0 = time.time()


def P(filename: str):
    """Path to a raw CSV (replaces the notebook's DATA_DIR-based helper)."""
    return RAW_DIR / filename


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


def norm_icd(s: pd.Series) -> pd.Series:
    """Upper-case ICD-10 codes and strip dots/spaces so 'e11.9' and 'E119' match."""
    return s.str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


# ---------------------------------------------------------------------------
# Notebook cells 11, 13, 15 (ReadmitOps version)
# ---------------------------------------------------------------------------

def build_base(all_ids):
    """patients + encounters + hospitals: cleaning of sentinels, age, LOS, timing, missing-weight flag."""
    enc = pd.read_csv(P("index_encounters.csv"), parse_dates=["admit_dt", "discharge_dt"])
    enc = enc[enc["encounter_id"].isin(all_ids)].copy()  # ReadmitOps: labelled encounters only
    pt, hp = pd.read_csv(P("patients.csv")), pd.read_csv(P("hospitals.csv"))
    d = enc.merge(pt, on="patient_id", how="left").merge(hp, on="hospital_id", how="left")
    B = pd.DataFrame({"encounter_id": d.encounter_id})
    B["age"] = d.admit_dt.dt.year - d.birth_year
    B["los_days"] = (d.discharge_dt - d.admit_dt).dt.total_seconds() / 86400
    B["admit_hour"], B["admit_dow"] = d.admit_dt.dt.hour, d.admit_dt.dt.dayofweek
    B["dc_dow"], B["dc_hour"] = d.discharge_dt.dt.dayofweek, d.discharge_dt.dt.hour
    B["dc_weekend"] = (B.dc_dow >= 5).astype(int)
    B["admit_month"] = d.admit_dt.dt.month
    B["sex"] = d.sex.replace({"U": np.nan})
    B["race"] = d.race_ethnicity.replace({"?": np.nan, "Unknown": np.nan})
    B["language"], B["marital"] = d.language, d.marital_status
    B["insurance"] = d.insurance_type.str.title().str.replace("-", "_")       # MEDICARE / Medicare -> one level
    B["deprivation"], B["zip3"] = d.deprivation_index, d.zip3
    for c in ["admission_type", "admission_source", "discharge_disposition"]:
        B[c] = d[c].replace({"Not Available": np.nan, "Not Mapped": np.nan})
    B["service_line"], B["att_specialty"] = d.service_line, d.attending_specialty
    B["weight_kg"], B["weight_recorded"] = d.admit_weight_kg, d.admit_weight_kg.notna().astype(int)
    B["hosp_bed"], B["hosp_teaching"] = d.bed_size, d.teaching_flag
    B["hosp_urban"], B["hosp_owner"] = d.urban_rural, d.ownership
    B["hospital_id"], B["attending_id"], B["patient_id"], B["discharge_dt"] = d.hospital_id, d.attending_id, d.patient_id, d.discharge_dt
    return B.set_index("encounter_id"), enc


def build_clinical_tables(enc):
    ids = enc[["encounter_id"]].set_index("encounter_id")
    out = {}
    # ---- diagnoses: normalise ICD codes (case / dots), drop duplicate positions, join lookup
    dx = pd.read_csv(P("diagnoses.csv")).drop_duplicates(["encounter_id", "seq"])
    dx = dx[dx.encounter_id.isin(ids.index)].copy()
    lk = pd.read_csv(P("icd10_lookup.csv")); lk["cn"] = norm_icd(lk.icd10_code)
    dx["cn"] = norm_icd(dx.icd10_code)
    dx = dx.merge(lk[["cn", "chapter", "chronic_flag"]], on="cn", how="left")
    F = pd.DataFrame(index=ids.index)
    F["dx_n"] = dx.groupby("encounter_id").size()
    F["dx_n_chronic"] = dx.groupby("encounter_id").chronic_flag.sum()
    F["dx_n_chapters"] = dx.groupby("encounter_id").chapter.nunique()
    F["dx_n_poa_N"] = dx[dx.present_on_admission == "N"].groupby("encounter_id").size()
    F["dx_poa_unknown"] = dx[dx.present_on_admission.isna() | dx.present_on_admission.isin(["U", "W"])].groupby("encounter_id").size()
    F = F.fillna({"dx_n_poa_N": 0, "dx_poa_unknown": 0})
    prim = dx.sort_values("seq").drop_duplicates("encounter_id")[["encounter_id", "cn", "chapter"]].set_index("encounter_id")
    F["dx_primary"], F["dx_primary_chapter"] = prim.cn, prim.chapter
    sec = dx[dx.seq > 1]
    F = F.join(pd.crosstab(sec.encounter_id, sec.cn).clip(upper=1).add_prefix("sec_"))
    F = F.join(pd.crosstab(dx.encounter_id, dx.chapter).add_prefix("dxch_"))
    grp = {"hf": ["I509", "I5022", "I5023", "I5032", "I5033", "I110"], "copd": ["J441", "J440", "J449"],
           "ckd": ["N1830", "N184", "N189", "E1122"], "dm": ["E1165", "E1110", "E1169", "E119", "E1122", "Z794"],
           "cancer": ["C3490", "C50919", "C189", "C259", "C801", "C799"], "dementia": ["F0390"],
           "afib": ["I4891", "I4820", "I480"], "noncompliance": ["Z9119"], "aki": ["N179"], "sepsis": ["A419"]}
    cnt = dx.groupby("encounter_id").cn.apply(set)
    for k, v in grp.items(): F[f"cm_{k}"] = cnt.apply(lambda s: len(s & set(v)))
    out["dx"] = F.reindex(ids.index)

    # ---- procedures
    pr = pd.read_csv(P("procedures.csv"))
    pr = pr[pr.encounter_id.isin(ids.index)].copy()
    Pr = pd.DataFrame(index=ids.index)
    Pr["proc_n"] = pr.groupby("encounter_id").size(); Pr["proc_n"] = Pr.proc_n.fillna(0)
    Pr["proc_code"] = pr.sort_values("proc_dt").drop_duplicates("encounter_id").set_index("encounter_id").code.astype("float")
    Pr["proc_any"] = (Pr.proc_n > 0).astype(int)
    out["proc"] = Pr

    # ---- medications: blank stop date == continued at discharge (95.9%); use it to rebuild missing flags
    md = pd.read_csv(P("medications.csv"), dtype=str).drop_duplicates()
    md = md[md.encounter_id.isin(ids.index)].copy()
    md["cont"] = np.where(md.continued_at_discharge.notna(), md.continued_at_discharge.astype(float), np.where(md.stop_dt.isna(), 1.0, 0.0))
    M = pd.DataFrame(index=ids.index)
    M["med_n"] = md.groupby("encounter_id").size()
    M["med_n_classes"] = md.groupby("encounter_id").drug_class.nunique()
    M["med_n_cont"] = md.groupby("encounter_id").cont.sum()
    M["med_n_cont_po"] = md[md.route == "PO"].groupby("encounter_id").cont.sum()
    M["med_n_iv"] = md[md.route == "IV"].groupby("encounter_id").size()
    M["med_n_stopped"] = M.med_n - M.med_n_cont
    M = M.join(pd.crosstab(md.encounter_id, md.drug_class).add_prefix("medc_"))
    cd = md[md.cont == 1]
    M = M.join(pd.crosstab(cd.encounter_id, cd.drug_class).add_prefix("medcont_"))
    M = M.reindex(ids.index); M["med_any"] = M.med_n.notna().astype(int)
    out["med"] = M.fillna(0)

    # ---- unit transfers
    ut = pd.read_csv(P("unit_transfers.csv"), parse_dates=["in_dt", "out_dt"])
    ut = ut[ut.encounter_id.isin(ids.index)].copy()
    ut["h"] = (ut.out_dt - ut.in_dt).dt.total_seconds() / 3600
    U = pd.DataFrame(index=ids.index); U["ut_n"] = ut.groupby("encounter_id").size()
    for u in ["ED", "WARD", "ICU", "STEPDOWN"]: U[f"ut_h_{u}"] = ut[ut.unit == u].groupby("encounter_id").h.sum()
    U = U.fillna(0)
    U["ut_icu_any"], U["ut_stepdown_any"] = (U.ut_h_ICU > 0).astype(int), (U.ut_h_STEPDOWN > 0).astype(int)
    U["ut_h_total"] = U[[f"ut_h_{u}" for u in ["ED", "WARD", "ICU", "STEPDOWN"]]].sum(axis=1)
    U["ut_ward_frac"] = U.ut_h_WARD / U.ut_h_total
    U["ut_last_unit"] = ut.sort_values("out_dt").drop_duplicates("encounter_id", keep="last").set_index("encounter_id").unit
    U["ut_ed_los_h"] = U.ut_h_ED
    U["ut_icu_then_step"] = ut.assign(x=ut.unit.isin(["ICU", "STEPDOWN"])).groupby("encounter_id").x.sum()
    out["ut"] = U.reindex(ids.index)

    # ---- prior utilisation: windows anchored on ADMISSION date (all visits precede admission -> no leakage)
    pu = pd.read_csv(P("prior_utilization.csv")).drop_duplicates()
    pu["v"] = pd.to_datetime(pu.visit_dt)
    m = pu.merge(enc[["patient_id", "encounter_id", "admit_dt", "hospital_id"]].rename(columns={"hospital_id": "idx_hosp"}), on="patient_id")
    m["db"] = (m.admit_dt - m.v).dt.total_seconds() / 86400
    m = m[m.db > 0].copy()  # ReadmitOps: only visits before admission
    R = pd.DataFrame(index=ids.index)
    for vt in ["IP", "ED", "OP"]:
        for w in [30, 90, 180, 365, 730]:
            R[f"pu_{vt}_{w}d"] = m[(m.visit_type == vt) & (m.db <= w)].groupby("encounter_id").size()
        R[f"pu_{vt}_days_since"] = m[m.visit_type == vt].groupby("encounter_id").db.min()
    R["pu_any_days_since"] = m.groupby("encounter_id").db.min()
    R["pu_n_hosp"] = m.groupby("encounter_id").hospital_id.nunique()
    R["pu_same_hosp_frac"] = m.assign(s=(m.hospital_id == m.idx_hosp)).groupby("encounter_id").s.mean()
    R["pu_hosp_missing"] = m.assign(s=m.hospital_id.isna()).groupby("encounter_id").s.sum()
    cnt_cols = [c for c in R.columns if c.endswith("d") and "since" not in c]; R[cnt_cols] = R[cnt_cols].fillna(0)
    R["pu_ip_ed_365"] = R.pu_IP_365d + R.pu_ED_365d
    R["pu_total_730"] = R.pu_IP_730d + R.pu_ED_730d + R.pu_OP_730d
    R["pu_n_hosp"] = R.pu_n_hosp.fillna(0)
    out["pu"] = R.reindex(ids.index)

    # ---- discharge planning: a blank follow-up means "no follow-up scheduled" (higher risk) -> indicator, not imputation
    dp = pd.read_csv(P("discharge_planning.csv")).set_index("encounter_id").reindex(ids.index)
    D = pd.DataFrame(index=ids.index)
    D["dp_row_missing"] = dp.home_health_referral.isna().astype(int)
    D["dp_followup_days"] = dp.followup_scheduled_days
    D["dp_followup_missing"] = dp.followup_scheduled_days.isna().astype(int)
    D["dp_followup_le7"] = (dp.followup_scheduled_days <= 7).astype(float).where(dp.followup_scheduled_days.notna())
    D["dp_home_health"] = dp.home_health_referral.map({"Y": 1, "N": 0})
    D["dp_medrec"] = dp.med_reconciliation_done
    D["dp_edu"] = dp.education_done.map({"Yes": 1, "No": 0})
    out["dp"] = D
    return out


def build_labs_vitals(enc, train_ids):
    e = enc[["encounter_id", "hospital_id", "admit_dt", "discharge_dt"]]
    # ---------------- labs
    lb = pd.read_csv(P("lab_results.csv")).drop_duplicates()
    lb = lb.merge(e[["encounter_id", "hospital_id", "discharge_dt"]], on="encounter_id")
    lb["t"] = pd.to_datetime(lb.collected_dt)
    lb = lb[lb.t <= lb.discharge_dt].copy()  # ReadmitOps: nothing measured after discharge
    # 1) fill missing units with the hospital's own convention for that lab, learned from TRAINING encounters only
    mode = lb[lb.encounter_id.isin(train_ids)].dropna(subset=["unit"]).groupby(["hospital_id", "lab_name"]).unit.agg(lambda s: s.mode().iloc[0]).rename("unit_h").reset_index()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    mode.to_csv(LAB_UNIT_MAPPING_PATH, index=False)
    lb = lb.merge(mode, on=["hospital_id", "lab_name"], how="left"); lb["unit"] = lb.unit.fillna(lb.unit_h)
    # 2) convert everything to one unit system
    v = lb.value.values.copy()
    for lab, unit, f in [("Creatinine", "umol/L", 1 / 88.4), ("Glucose", "mmol/L", 18.016), ("Hemoglobin", "g/L", 0.1), ("Albumin", "g/L", 0.1)]:
        mk = ((lb.lab_name == lab) & (lb.unit == unit)).values; v[mk] = v[mk] * f
    lb["v"] = v
    # 3) fix x10 decimal-shift typos (525 cases), blank anything still implausible
    rng = {"Sodium": (100, 170), "Potassium": (2, 8), "Creatinine": (0.2, 20), "Glucose": (30, 1000), "Hemoglobin": (3, 22),
           "Albumin": (1, 6), "Bun": (3, 300), "Wbc": (0.5, 100), "Inr": (0.5, 12), "Lactate": (0.2, 30), "Hba1C": (3, 20),
           "Bnp": (5, 40000), "Troponin_I": (0, 100)}
    lo = lb.lab_name.map(lambda k: rng[k][0]).values; hi = lb.lab_name.map(lambda k: rng[k][1]).values
    x = lb.v.values; shift = (x > hi) & (x / 10 >= lo) & (x / 10 <= hi); x = np.where(shift, x / 10, x)
    x = np.where((x < lo) | (x > hi), np.nan, x); lb["v"] = x
    log("labs: decimal-shift fixes", int(shift.sum()))
    lb = lb.dropna(subset=["v"]).sort_values(["encounter_id", "lab_name", "t"])
    lb["hrs_to_dc"] = (lb.discharge_dt - lb.t).dt.total_seconds() / 3600
    g = lb.groupby(["encounter_id", "lab_name"])
    a = g.v.agg(["first", "last", "min", "max", "mean", "count"]); a["delta"] = a["last"] - a["first"]; a["hrs_last_to_dc"] = g.hrs_to_dc.min()
    w = a.unstack("lab_name"); w.columns = [f"lab_{n}_{s}" for s, n in w.columns]
    L = lambda n: w.get(f"lab_{n}_last")
    w["lab_n_total"] = lb.groupby("encounter_id").size(); w["lab_n_types"] = lb.groupby("encounter_id").lab_name.nunique()
    w["lab_egfr_proxy"] = 1 / L("Creatinine"); w["lab_bun_creat_ratio"] = L("Bun") / L("Creatinine")
    w["lab_anemia_dc"] = (L("Hemoglobin") < 10).astype(float).where(L("Hemoglobin").notna())
    w["lab_hypona_dc"] = (L("Sodium") < 135).astype(float).where(L("Sodium").notna())
    w["lab_alb_low_dc"] = (L("Albumin") < 3.0).astype(float).where(L("Albumin").notna())
    labs = w.reindex(e.encounter_id)
    del lb

    # ---------------- vitals
    vt = pd.read_csv(P("vitals.csv")).drop_duplicates()
    vt["t"] = pd.to_datetime(vt.charttime, format="%m/%d/%Y %H:%M")        # different date format from the other tables
    vt = vt.merge(e[["encounter_id", "discharge_dt"]], on="encounter_id")
    vt = vt[vt.t <= vt.discharge_dt].copy()  # ReadmitOps: nothing measured after discharge
    f = (vt.vital_type == "TEMP") & (vt.value > 45)                          # Fahrenheit hospitals (no unit column)
    vt.loc[f, "value"] = (vt.loc[f, "value"] - 32) * 5 / 9
    vt.loc[(vt.vital_type == "SPO2") & (vt.value < 50), "value"] = np.nan   # sensor failures recorded as 0
    vt.loc[(vt.vital_type == "HR") & (vt.value > 220), "value"] = np.nan
    vt = vt.dropna(subset=["value"]).sort_values(["encounter_id", "vital_type", "t"])
    vt["hrs_to_dc"] = (vt.discharge_dt - vt.t).dt.total_seconds() / 3600
    a = vt.groupby(["encounter_id", "vital_type"]).value.agg(["first", "last", "min", "max", "mean", "std", "count"])
    a["delta"] = a["last"] - a["first"]
    a = a.join(vt[vt.hrs_to_dc <= 24].groupby(["encounter_id", "vital_type"]).value.agg(["mean", "min", "max"]).add_prefix("d24_"))
    w = a.unstack("vital_type"); w.columns = [f"vit_{n}_{s}" for s, n in w.columns]
    for k, (op, c) in {"HR": (">", 100), "SBP": ("<", 100), "SPO2": ("<", 92), "TEMP": (">", 38.0), "RR": (">", 24)}.items():
        s = vt[(vt.vital_type == k) & (vt.hrs_to_dc <= 24)]
        flag = (s.value > c) if op == ">" else (s.value < c)
        w[f"vit_{k}_abn24"] = flag.groupby(s.encounter_id).sum()
    vitals = w.reindex(e.encounter_id)
    return labs, vitals


# ---------------------------------------------------------------------------
# Assembly and entry point
# ---------------------------------------------------------------------------

def build_features(split_df: pd.DataFrame) -> pd.DataFrame:
    """Join all feature blocks into one encounter-level table for the labelled encounters.

    split_df is the manifest from make_split (encounter_id, split, ...).
    """
    all_ids = set(split_df[ID_COLUMN])
    train_ids = set(split_df.loc[split_df["split"] == "train", ID_COLUMN])
    log("building base"); base, enc = build_base(all_ids)
    log("building clinical tables"); T = build_clinical_tables(enc)
    log("building labs + vitals"); labs, vitals = build_labs_vitals(enc, train_ids)
    X = base
    for k in ["dx", "proc", "med", "ut", "pu", "dp"]:
        X = X.join(T[k])
    X = X.join(labs).join(vitals)
    # Categorical levels come from the training partition only.
    for c in CAT_COLS:
        levels = X.loc[X.index.isin(train_ids), c].dropna().unique()
        X[c] = pd.Categorical(X[c], categories=levels)
    return X


def dataset_sha256() -> str:
    """Fingerprint of the raw data (hash of every raw CSV, so no zip is needed)."""
    h = hashlib.sha256()
    for p in sorted(RAW_DIR.glob("*.csv")):
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def finalise(X: pd.DataFrame, split_df: pd.DataFrame):
    """Drop excluded and train-empty columns; return (X_final, schema dict)."""
    train_ids = split_df.loc[split_df["split"] == "train", ID_COLUMN]
    X = X.drop(columns=DROP_COLS)
    ref = X.loc[train_ids]
    unseen = [c for c in ref.columns
              if c.startswith(("sec_", "dxch_", "medc_", "medcont_")) and not ref[c].fillna(0).ne(0).any()]
    X = X.drop(columns=unseen)
    cols = X.columns.tolist()
    assert TARGET not in cols and ID_COLUMN not in cols
    schema = {
        "n_features": len(cols),
        "feature_columns": cols,
        "dtypes": {c: str(X[c].dtype) for c in cols},
        "categorical_levels": {c: X[c].cat.categories.tolist() for c in cols
                               if isinstance(X[c].dtype, pd.CategoricalDtype)},
        "excluded_columns": DROP_COLS,
        "unseen_dynamic_columns": unseen,
    }
    return X, schema


def main():
    split_df = pd.read_csv(SPLIT_PATH, parse_dates=[TIME_COLUMN, "label_available_dt"])
    X = build_features(split_df)
    assert X.index.is_unique and X.columns.is_unique
    assert set(X.index) == set(split_df[ID_COLUMN]), "features do not cover exactly the labelled encounters"
    X_final, schema = finalise(X, split_df)
    schema["dataset_sha256"] = dataset_sha256()

    FEATURE_SCHEMA_PATH.write_text(json.dumps(schema, indent=2, default=str))
    manifest = split_df.set_index(ID_COLUMN)
    for name, n in SPLIT_COUNTS.items():
        ids = manifest.index[manifest["split"] == name]
        feats = X_final.loc[ids]
        labs = manifest.loc[ids, [TARGET, TIME_COLUMN, "label_available_dt"]]
        assert len(feats) == n and feats.columns.tolist() == schema["feature_columns"]
        feats.to_parquet(features_path(name))
        labs.to_parquet(labels_path(name))
        log(f"saved {name}: {feats.shape}, readmission {labs[TARGET].mean():.2%}")
    log(f"{schema['n_features']} predictors; dropped train-empty columns: {schema['unseen_dynamic_columns']}")


if __name__ == "__main__":
    main()
