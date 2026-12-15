"""Reproducible data preparation script for the PetFinder.my Cat Adoption dataset.

Reads raw_data/train.csv, raw_data/breed_labels.csv, and raw_data/color_labels.csv,
filters to cats only (Type == 2), maps coded categories to human-readable labels,
groups rare Breed1/Color1 categories outside the top 8 into "Other", constructs the
binary classification target AdoptedWithin30Days, drops identifier/leakage/free-text
columns, and saves the clean dataset to data/petfinder_cats.csv.
"""

from pathlib import Path
import pandas as pd


RAW_DATA_DIR = Path("raw_data")
OUTPUT_PATH = Path("data") / "petfinder_cats.csv"

TOP_K_CATEGORIES = 8

GENDER_MAP = {
    1: "Male",
    2: "Female",
    3: "Mixed/Group",
}

MATURITY_SIZE_MAP = {
    0: "Not Specified",
    1: "Small",
    2: "Medium",
    3: "Large",
    4: "Extra Large",
}

FUR_LENGTH_MAP = {
    0: "Not Specified",
    1: "Short",
    2: "Medium",
    3: "Long",
}

MEDICAL_STATUS_MAP = {
    1: "Yes",
    2: "No",
    3: "Not Sure",
}

HEALTH_MAP = {
    0: "Not Specified",
    1: "Healthy",
    2: "Minor Injury",
    3: "Serious Injury",
}

ADOPTION_TARGET_MAP = {
    0: "Fast (<=30 Days)",
    1: "Fast (<=30 Days)",
    2: "Fast (<=30 Days)",
    3: "Slow / Not Adopted (>30 Days)",
    4: "Slow / Not Adopted (>30 Days)",
}

DROP_COLUMNS = [
    "PetID",
    "RescuerID",
    "Name",
    "Description",
    "Type",
    "Breed2",
    "Color2",
    "Color3",
    "State",
    "AdoptionSpeed",
]

NUMERIC_COLUMNS = ["Age", "Fee", "PhotoAmt", "VideoAmt", "Quantity"]
CATEGORICAL_COLUMNS = [
    "Breed1",
    "Color1",
    "Gender",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
]
TARGET_COLUMN = "AdoptedWithin30Days"


def group_rare_categories(
    series: pd.Series, top_k: int = TOP_K_CATEGORIES, other_label: str = "Other"
) -> pd.Series:
    """Keep the top_k most frequent valid categories and group all others into other_label."""
    top_categories = series.dropna().value_counts().head(top_k).index
    return series.where(series.isin(top_categories), other_label)


def prepare_cat_dataset(
    raw_dir: Path = RAW_DATA_DIR, output_path: Path = OUTPUT_PATH
) -> pd.DataFrame:
    """Build and persist the cleaned PetFinder.my cat-only classification dataset."""
    train_df = pd.read_csv(raw_dir / "train.csv")
    breed_labels = pd.read_csv(raw_dir / "breed_labels.csv")
    color_labels = pd.read_csv(raw_dir / "color_labels.csv")

    # 1. Filter to cats only (Type == 2)
    cats_df = train_df.loc[train_df["Type"] == 2].copy()

    # 2. Map Breed1 (using cat breeds from breed_labels.csv) and Color1 (from color_labels.csv)
    cat_breed_map = (
        breed_labels.loc[breed_labels["Type"] == 2]
        .set_index("BreedID")["BreedName"]
        .to_dict()
    )
    color_map = color_labels.set_index("ColorID")["ColorName"].to_dict()

    cats_df["Breed1"] = group_rare_categories(
        cats_df["Breed1"].map(cat_breed_map), top_k=TOP_K_CATEGORIES
    )
    cats_df["Color1"] = group_rare_categories(
        cats_df["Color1"].map(color_map), top_k=TOP_K_CATEGORIES
    )

    # 3. Map encoded integer categorical features to human-readable strings
    mapping_specs = {
        "Gender": GENDER_MAP,
        "MaturitySize": MATURITY_SIZE_MAP,
        "FurLength": FUR_LENGTH_MAP,
        "Vaccinated": MEDICAL_STATUS_MAP,
        "Dewormed": MEDICAL_STATUS_MAP,
        "Sterilized": MEDICAL_STATUS_MAP,
        "Health": HEALTH_MAP,
    }
    for col, mapping in mapping_specs.items():
        mapped = cats_df[col].map(mapping)
        if mapped.isna().any():
            unmapped_vals = sorted(cats_df.loc[mapped.isna(), col].unique().tolist())
            raise ValueError(f"Unmapped values found in '{col}': {unmapped_vals}")
        cats_df[col] = mapped

    # 4. Create binary classification target from AdoptionSpeed
    target = cats_df["AdoptionSpeed"].map(ADOPTION_TARGET_MAP)
    if target.isna().any():
        unmapped_vals = sorted(
            cats_df.loc[target.isna(), "AdoptionSpeed"].unique().tolist()
        )
        raise ValueError(f"Unmapped values found in 'AdoptionSpeed': {unmapped_vals}")
    cats_df[TARGET_COLUMN] = target

    # 5. Drop identifier, leakage, constant, and free-text columns (including AdoptionSpeed)
    cats_df = cats_df.drop(columns=DROP_COLUMNS)

    # 6. Ensure clean numeric types (PhotoAmt is stored as float like 1.0 in raw CSV)
    for col in NUMERIC_COLUMNS:
        if (cats_df[col] % 1 == 0).all():
            cats_df[col] = cats_df[col].astype("int64")

    # 7. Order columns cleanly: numeric predictors, categorical predictors, then target
    ordered_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN]
    cats_df = cats_df[ordered_columns].reset_index(drop=True)

    # 8. Save to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cats_df.to_csv(output_path, index=False)
    return cats_df


if __name__ == "__main__":
    df = prepare_cat_dataset()
    print(f"Saved cleaned cat dataset to {OUTPUT_PATH} with shape {df.shape[0]} rows x {df.shape[1]} columns.")
