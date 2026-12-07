"""Chronological split of the labelled encounters by discharge date. Owner: Person 1.

Only encounters in train.csv are used (Kaggle's test.csv has no labels). They are
sorted by discharge_dt, oldest first, and cut into five partitions with the fixed
counts in config.SPLIT_COUNTS (same as 01_ReadmitOps_Training_Pipeline.ipynb):

    train, validation, future_dev, future_demo, test

Ties on discharge_dt are broken by encounter_id, so the split is identical on
every machine and every run. A label becomes available 30 days after discharge
(label_available_dt); the monitoring simulator uses this to release labels late.

Outputs
    data/processed/split.csv           encounter_id, discharge_dt, readmit_30d, split, label_available_dt
    data/processed/split_summary.json  rows, date range and readmission rate per split

Run:  python -m src.make_split
"""
import json

import pandas as pd

from src.config import (
    EXPECTED_TOTAL, ID_COLUMN, LABEL_DELAY_DAYS, PROCESSED_DIR, RAW_DIR, SPLIT_COUNTS,
    SPLIT_PATH, SPLIT_SUMMARY_PATH, TARGET, TIME_COLUMN,
)

SPLIT_ORDER = list(SPLIT_COUNTS)


def assign_splits(df: pd.DataFrame, counts: dict = SPLIT_COUNTS,
                  label_delay_days: int = LABEL_DELAY_DAYS) -> pd.DataFrame:
    """Return df sorted by discharge_dt with 'split' and 'label_available_dt' columns.

    df needs columns: encounter_id, discharge_dt. len(df) must equal sum(counts).
    """
    if len(df) != sum(counts.values()):
        raise ValueError(f"expected {sum(counts.values())} rows, got {len(df)}")
    if df[TIME_COLUMN].isna().any():
        raise ValueError("some encounters have no discharge_dt")
    if not df[ID_COLUMN].is_unique:
        raise ValueError("encounter_id is not unique")

    out = df.sort_values([TIME_COLUMN, ID_COLUMN]).reset_index(drop=True)
    out["split"] = pd.Series(
        [name for name, n in counts.items() for _ in range(n)], dtype="string"
    ).values
    out["label_available_dt"] = out[TIME_COLUMN] + pd.Timedelta(days=label_delay_days)
    return out


def summarise(split_df: pd.DataFrame) -> dict:
    summary = {"total_rows": int(len(split_df)), "split_on": TIME_COLUMN,
               "label_delay_days": LABEL_DELAY_DAYS, "splits": {}}
    for name in SPLIT_ORDER:
        part = split_df[split_df["split"] == name]
        summary["splits"][name] = {
            "rows": int(len(part)),
            "share": round(len(part) / len(split_df), 6),
            "discharge_from": str(part[TIME_COLUMN].min()),
            "discharge_to": str(part[TIME_COLUMN].max()),
            "readmission_rate": round(float(part[TARGET].mean()), 6) if TARGET in part else None,
            "last_label_available": str(part["label_available_dt"].max()),
        }
    return summary


def main():
    labels = pd.read_csv(RAW_DIR / "train.csv")
    enc = pd.read_csv(RAW_DIR / "index_encounters.csv",
                      usecols=[ID_COLUMN, TIME_COLUMN], parse_dates=[TIME_COLUMN])
    df = labels.merge(enc, on=ID_COLUMN, how="left", validate="one_to_one")
    if df[TIME_COLUMN].isna().any():
        raise ValueError("some labelled encounters are missing from index_encounters.csv")
    if len(df) != EXPECTED_TOTAL:
        raise ValueError(f"expected {EXPECTED_TOTAL} labelled encounters, got {len(df)}")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("labels must be 0/1")

    split_df = assign_splits(df[[ID_COLUMN, TIME_COLUMN, TARGET]])
    summary = summarise(split_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(SPLIT_PATH, index=False)
    SPLIT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"Split {summary['total_rows']:,} labelled encounters by discharge date\n")
    print(f"{'split':<12}{'rows':>8}{'share':>8}   {'discharged from':<18}{'to':<18}{'readmit':>8}")
    for name, s in summary["splits"].items():
        print(f"{name:<12}{s['rows']:>8,}{s['share']:>8.1%}   {s['discharge_from'][:16]:<18}"
              f"{s['discharge_to'][:16]:<18}{s['readmission_rate']:>8.2%}")
    print(f"\nSaved {SPLIT_PATH.name} and {SPLIT_SUMMARY_PATH.name} in data/processed/")


if __name__ == "__main__":
    main()
