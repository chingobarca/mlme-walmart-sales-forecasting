"""Step 1 sanity check: confirm the four raw CSVs are present and have the expected schema.

Run from the repository root:
    python -m src.check_data
"""
import sys

import pandas as pd

from src.config import EXPECTED_COLUMNS, RAW_FILES


def check() -> bool:
    ok = True
    for name, path in RAW_FILES.items():
        if not path.exists():
            print(f"[MISSING] {name}: expected at {path}")
            ok = False
            continue
        df = pd.read_csv(path)
        missing = sorted(set(EXPECTED_COLUMNS[name]) - set(df.columns))
        if missing:
            print(f"[SCHEMA ERROR] {name}: missing columns {missing}")
            ok = False
            continue
        msg = f"[OK] {name:<9} {len(df):>8,} rows  {len(df.columns)} columns"
        if "Date" in df.columns:
            dates = pd.to_datetime(df["Date"])
            msg += f"  {dates.min().date()} to {dates.max().date()}"
        print(msg)
    print("All files present and valid." if ok else "Fix the problems above, then re-run.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
