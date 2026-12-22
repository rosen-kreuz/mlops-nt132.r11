from math import ceil

import numpy as np
import pandas as pd

from churn.config import test_size

VALUE_RANGES = {
    "Age": (0, 120),
    "Tenure": (0, np.inf),
    "Usage Frequency": (0, np.inf),
    "Support Calls": (0, np.inf),
    "Payment Delay": (0, np.inf),
    "Total Spend": (0, np.inf),
    "Last Interaction": (0, np.inf),
}
ALLOWED_VALUES = {
    "Subscription Type": ["Basic", "Standard", "Premium"],
    "Contract Length": ["Monthly", "Quarterly", "Annual"],
    "Churn": [0, 1],
}
# Keep the original CSV order, including for models trained before validation.
COLUMNS = [
    "CustomerID", "Age", "Gender", "Tenure", "Usage Frequency", "Support Calls",
    "Payment Delay", "Subscription Type", "Contract Length", "Total Spend",
    "Last Interaction", "Churn",
]
REQUIRED_COLUMNS = [column for column in COLUMNS if column != "Gender"]
MAX_REMOVED_RATIO = 0.1


class DataValidationError(ValueError):
    pass


def validate_data(df, name, *, for_training=True):
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing columns {missing}")
    if df.empty:
        raise DataValidationError(f"{name}: no rows")

    # Unknown columns would otherwise become model features
    df = df[[column for column in COLUMNS if column in df.columns]].copy()

    for column in [*VALUE_RANGES, "Churn"]:
        numeric = pd.to_numeric(df[column], errors="coerce")
        wrong_type = int((numeric.isna() & df[column].notna()).sum())
        if wrong_type:
            raise DataValidationError(f"{name}: {wrong_type} non-numeric values in {column}")
        df[column] = numeric.replace([np.inf, -np.inf], np.nan)

    empty = df[REQUIRED_COLUMNS].isna().any(axis=1)

    out_of_range = pd.Series(False, index=df.index)
    for column, (low, high) in VALUE_RANGES.items():
        out_of_range |= ~df[column].between(low, high)
    for column, allowed in ALLOWED_VALUES.items():
        out_of_range |= ~df[column].isin(allowed)
    out_of_range &= ~empty

    valid = df[~empty & ~out_of_range]
    duplicated = valid.duplicated(subset=[*VALUE_RANGES, *ALLOWED_VALUES])
    clean = valid[~duplicated].reset_index(drop=True)

    removed = len(df) - len(clean)
    print(f"{name}: {len(df)} rows, removed {empty.sum()} empty, {out_of_range.sum()} out of range, {duplicated.sum()} duplicated")

    if removed > MAX_REMOVED_RATIO * len(df):
        raise DataValidationError(f"{name}: {removed}/{len(df)} rows are invalid, limit is {MAX_REMOVED_RATIO:.0%}")
    counts = clean["Churn"].value_counts()
    if len(counts) < 2:
        raise DataValidationError(f"{name}: Churn has only one class")
    if for_training and (counts.min() < 2 or ceil(len(clean) * test_size) < 2):
        raise DataValidationError(f"{name}: too few samples for a stratified train/test split")

    return clean
