import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def create_eda(data_path="data/revenue.csv", output_dir="reports/figures"):
    df = pd.read_csv(data_path, parse_dates=["date"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    df.groupby("date")["revenue"].sum().plot()
    plt.title("Total Daily Revenue Over Time")
    plt.xlabel("Date"); plt.ylabel("Revenue")
    plt.tight_layout(); plt.savefig(out / "revenue_over_time.png"); plt.close()

    plt.figure(figsize=(9, 5))
    df.groupby("country")["revenue"].mean().sort_values().plot(kind="bar")
    plt.title("Average Daily Revenue by Country")
    plt.xlabel("Country"); plt.ylabel("Average revenue")
    plt.tight_layout(); plt.savefig(out / "revenue_by_country.png"); plt.close()

    df["dayofweek"] = df["date"].dt.day_name()
    plt.figure(figsize=(9, 5))
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    df.groupby("dayofweek")["revenue"].mean().reindex(order).plot(kind="bar")
    plt.title("Average Revenue by Day of Week")
    plt.xlabel("Day"); plt.ylabel("Average revenue")
    plt.tight_layout(); plt.savefig(out / "revenue_by_weekday.png"); plt.close()
    print(f"EDA charts saved to {out}")

if __name__ == "__main__":
    create_eda()
