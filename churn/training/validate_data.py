import numpy as np
import pandas as pd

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
REQUIRED_COLUMNS = ["CustomerID", *VALUE_RANGES, *ALLOWED_VALUES]
MAX_REMOVED_RATIO = 0.1


class DataValidationError(ValueError):
    pass


def validate_data(df, name):
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing columns {missing}")
    if df.empty:
        raise DataValidationError(f"{name}: no rows")

    # Unknown columns would otherwise become model features
    df = df[[column for column in df.columns if column in [*REQUIRED_COLUMNS, "Gender"]]].copy()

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
    duplicated = valid.duplicated(subset=valid.columns.drop("CustomerID"))
    clean = valid[~duplicated].reset_index(drop=True)

    removed = len(df) - len(clean)
    print(f"{name}: {len(df)} rows, removed {empty.sum()} empty, {out_of_range.sum()} out of range, {duplicated.sum()} duplicated")

    if removed > MAX_REMOVED_RATIO * len(df):
        raise DataValidationError(f"{name}: {removed}/{len(df)} rows are invalid, limit is {MAX_REMOVED_RATIO:.0%}")
    if clean["Churn"].nunique() < 2:
        raise DataValidationError(f"{name}: Churn has only one class")

    return clean
