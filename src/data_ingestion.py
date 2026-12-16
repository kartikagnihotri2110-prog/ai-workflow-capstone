import numpy as np
import pandas as pd
from pathlib import Path

def ingest_csv(source_path, output_path):
    """Validate and normalize source transactions into date/country/revenue rows."""
    df = pd.read_csv(source_path)
    required = {"date", "country", "revenue"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    df["country"] = df["country"].astype(str).str.strip()
    df = df.dropna(subset=["date", "country", "revenue"])
    df = df[df["country"] != ""]
    df = df[df["revenue"] >= 0]
    result = (df.groupby([df["date"].dt.strftime("%Y-%m-%d"), "country"], as_index=False)["revenue"]
                .sum().rename(columns={"date": "date"}))
    result.columns = ["date", "country", "revenue"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/revenue.csv")
    args = parser.parse_args()
    cleaned = ingest_csv(args.input, args.output)
    print(f"Saved {len(cleaned)} rows to {args.output}")
