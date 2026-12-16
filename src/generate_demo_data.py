import numpy as np
import pandas as pd
from pathlib import Path

def generate(path="data/revenue.csv", seed=42):
    """Create reproducible DEMONSTRATION data; replace with course data for final submission."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    countries = {"United States": 1200, "United Kingdom": 760, "Canada": 590,
                 "Australia": 480, "India": 410}
    rows = []
    for country, base in countries.items():
        for date in dates:
            weekly = 1 + 0.12 * np.sin(2 * np.pi * date.dayofweek / 7)
            yearly = 1 + 0.18 * np.sin(2 * np.pi * date.dayofyear / 365.25)
            trend = 1 + 0.00035 * (date - dates[0]).days
            noise = rng.normal(1, 0.12)
            revenue = max(0, base * weekly * yearly * trend * noise)
            rows.append((date.strftime("%Y-%m-%d"), country, round(float(revenue), 2)))
    df = pd.DataFrame(rows, columns=["date", "country", "revenue"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df

if __name__ == "__main__":
    df = generate()
    print(f"Generated {len(df)} demonstration rows.")
