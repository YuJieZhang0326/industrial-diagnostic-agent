
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_dataset(file_path: Path) -> None:
    df = pd.read_csv(file_path)

    print("\n" + "=" * 70)
    print(f"Dataset: {file_path.name}")
    print("=" * 70)

    print("\n[1] Dataset Shape")
    print(df.shape)

    print("\n[2] Column Names")
    print(df.columns.tolist())

    print("\n[3] Data Types")
    print(df.dtypes)

    print("\n[4] First 5 Rows")
    print(df.head().to_string(index=False))

    print("\n[5] Missing Values")
    print(df.isna().sum())

    print("\n[6] Duplicate Rows")
    print(df.duplicated().sum())

    print("\n[7] Descriptive Statistics")
    print(df.describe().T.to_string())

    if "battery_id" in df.columns:
        print("\n[8] Battery Distribution")
        print(df["battery_id"].value_counts())

    if "soh" in df.columns:
        print("\n[9] SOH Range")
        print("Minimum:", df["soh"].min())
        print("Maximum:", df["soh"].max())


if __name__ == "__main__":
    for file_path in sorted(DATA_DIR.glob("*.csv")):
        inspect_dataset(file_path)

