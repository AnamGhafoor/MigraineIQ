# src/merge_datasets.py
from __future__ import annotations

import re
from typing import List, Tuple

import pandas as pd

from src.config import (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    SURVEY_FILE,
    ENV_FILE,
    MERGED_FILE,
)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names:
    - lower case
    - trim spaces
    - replace non-alphanum with underscore
    - collapse multiple underscores
    """
    new_cols = []
    for c in df.columns:
        c2 = str(c).strip().lower()
        c2 = re.sub(r"\s+", " ", c2)
        c2 = re.sub(r"[^a-z0-9]+", "_", c2)
        c2 = re.sub(r"_+", "_", c2).strip("_")
        new_cols.append(c2)
    out = df.copy()
    out.columns = new_cols
    return out


def find_best_merge_keys(df1: pd.DataFrame, df2: pd.DataFrame) -> List[str]:
    """
    Try to detect strong merge keys.
    If none exist, we will NOT merge on weak keys like 'age' directly.
    """
    preferred_keys = [
        "id",
        "user_id",
        "participant_id",
        "patient_id",
        "subject_id",
        "date",
        "day",
        "timestamp",
        "time",
    ]
    common = set(df1.columns).intersection(set(df2.columns))
    return [k for k in preferred_keys if k in common]


def _aggregate_to_unique(df: pd.DataFrame, group_keys: List[str]) -> pd.DataFrame:
    """
    If df has duplicates for group_keys, aggregate into one row per key.
    - Numeric columns: mean
    - Categorical columns: mode
    """
    if not df.duplicated(group_keys).any():
        return df

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and c not in group_keys]

    agg = {}
    for c in num_cols:
        if c not in group_keys:
            agg[c] = "mean"
    for c in cat_cols:
        # mode (most frequent non-null). If no mode exists, return None.
        agg[c] = lambda x: x.dropna().mode().iloc[0] if not x.dropna().mode().empty else None

    return df.groupby(group_keys, as_index=False).agg(agg)


def safe_merge(survey: pd.DataFrame, env: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Safe merge strategy:
    1) If strong keys exist (id/date/time...), merge on them AFTER de-dup aggregation.
    2) If no strong keys, DO NOT merge on raw 'age' (causes many-to-many explosion).
       Instead:
       - create age_bin (5-year bins)
       - aggregate env per age_bin
       - merge survey with env_agg on age_bin
    3) Last resort: concat by index (fallback, not ideal but prevents crashing)
    """
    # 1) Strong-key merge
    keys = find_best_merge_keys(survey, env)
    if keys:
        use_keys = keys[:2]  # keep up to 2 keys (e.g., id + date)

        survey_u = _aggregate_to_unique(survey, use_keys)
        env_u = _aggregate_to_unique(env, use_keys)

        merged = pd.merge(
            survey_u,
            env_u,
            on=use_keys,
            how="outer",
            suffixes=("_survey", "_env"),
        )
        return merged, f"Merged on keys: {use_keys} after de-dup aggregation (outer join)"

    # 2) No strong keys: safe age-bin merge (instead of raw age)
    if "age" in survey.columns and "age" in env.columns:
        survey2 = survey.copy()
        env2 = env.copy()

        # Ensure numeric age
        survey2["age"] = pd.to_numeric(survey2["age"], errors="coerce")
        env2["age"] = pd.to_numeric(env2["age"], errors="coerce")

        # Create 5-year bins
        bin_size = 5
        survey2["age_bin"] = (survey2["age"] // bin_size) * bin_size
        env2["age_bin"] = (env2["age"] // bin_size) * bin_size

        # Aggregate env by age_bin -> one row per bin
        num_cols = env2.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in env2.columns if c not in num_cols and c not in ["age", "age_bin"]]

        agg = {}
        for c in num_cols:
            if c not in ["age"]:
                agg[c] = "mean"
        for c in cat_cols:
            agg[c] = lambda x: x.dropna().mode().iloc[0] if not x.dropna().mode().empty else None

        env_agg = env2.groupby("age_bin", as_index=False).agg(agg)

        merged = pd.merge(
            survey2,
            env_agg,
            on="age_bin",
            how="left",
            suffixes=("_survey", "_env"),
        )

        return merged, "No strong keys found — merged via age_bin (5-year bins) with env aggregated per bin"

    # 3) Last resort fallback: combine by row index
    survey_i = survey.copy().reset_index(drop=True)
    env_i = env.copy().reset_index(drop=True)
    max_len = max(len(survey_i), len(env_i))
    survey_i = survey_i.reindex(range(max_len))
    env_i = env_i.reindex(range(max_len))

    merged = pd.concat([survey_i.add_suffix("_survey"), env_i.add_suffix("_env")], axis=1)
    return merged, "No reliable merge keys found — combined by row index (fallback)"


def main() -> int:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    survey_path = DATA_RAW_DIR / SURVEY_FILE
    env_path = DATA_RAW_DIR / ENV_FILE

    if not survey_path.exists():
        print(f"ERROR: Missing file: {survey_path}")
        return 1
    if not env_path.exists():
        print(f"ERROR: Missing file: {env_path}")
        return 1

    print(f"Loading:\n- {survey_path}\n- {env_path}\n")

    survey = pd.read_csv(survey_path)
    env = pd.read_csv(env_path)

    # Clean columns for consistency
    survey = clean_columns(survey)
    env = clean_columns(env)

    merged, merge_note = safe_merge(survey, env)

    out_path = DATA_PROCESSED_DIR / MERGED_FILE
    merged.to_csv(out_path, index=False)

    print("✅ Merge complete")
    print(f"➡ {merge_note}")
    print(f"Saved to: {out_path}")
    print(f"Survey shape: {survey.shape}")
    print(f"Env shape: {env.shape}")
    print(f"Merged shape: {merged.shape}")

    print("\nTop 20 merged columns:")
    print(list(merged.columns[:20]))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())