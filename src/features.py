"""Feature engineering. Owner: Person 1.

Move notebook cells 3 and 5-8 here (build_base, build_clinical_tables,
build_labs_vitals, build_features and the helpers P, log, norm_icd).
Replace P("file.csv") with RAW_DIR / "file.csv" and save to Parquet.
See the implementation guide, Person 1, Step 2.
"""
from src.config import FEATURES_PATH, PROCESSED_DIR


def build_features():
    raise NotImplementedError("Person 1: copy the notebook feature code here")


def main():
    X = build_features()
    assert X.index.is_unique
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X.to_parquet(FEATURES_PATH)
    print("features:", X.shape)  # expect (109787, 382)


if __name__ == "__main__":
    main()
