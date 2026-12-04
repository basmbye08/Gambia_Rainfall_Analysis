"""Shared functions used by the notebook, the download script and the dashboard."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

DATA_DIR = Path(__file__).parent / "data"
API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Approximate (latitude, longitude). Dibba Kunda is NOT listed because its
# coordinates have not been confirmed: enter them yourself as a custom location.
LOCATIONS = {
    "Central Gambia (default)": (13.50, -15.00),
    "Banjul (coast)": (13.45, -16.58),
    "Basse (east)": (13.31, -14.22),
}
DEFAULT_LOCATION = "Central Gambia (default)"

FEATURES = ["month_sin", "month_cos", "rain_lag_1", "rain_lag_2",
            "rain_lag_3", "rain_roll_3", "rain_lag_12"]


# ---------- Stage 1: data collection ----------
def download_rainfall(lat, lon, start="19810101", end=None):
    """Download daily rainfall (mm/day) for one point from NASA POWER."""
    end = end or (date.today() - timedelta(days=7)).strftime("%Y%m%d")
    params = {"parameters": "PRECTOTCORR", "community": "AG",
              "latitude": lat, "longitude": lon,
              "start": start, "end": end, "format": "JSON"}
    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    values = payload["properties"]["parameter"]["PRECTOTCORR"]
    fill_value = payload.get("header", {}).get("fill_value", -999)
    df = pd.DataFrame({"date": list(values.keys()),
                       "rainfall_mm": list(values.values())})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    # The fill value means "no data". It must not be treated as rainfall.
    df["rainfall_mm"] = df["rainfall_mm"].replace(fill_value, np.nan)
    return df


def data_path(lat, lon):
    return DATA_DIR / f"rainfall_{lat:.2f}_{lon:.2f}.csv"


def read_rainfall_csv(path):
    """Read either our own CSV or a CSV downloaded by hand from NASA POWER."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    # NASA files start with a text header that ends with "-END HEADER-".
    skip = next((i + 1 for i, line in enumerate(lines) if line.strip() == "-END HEADER-"), 0)
    df = pd.read_csv(path, skiprows=skip, encoding="utf-8-sig")
    if "PRECTOTCORR" in df.columns:
        if {"YEAR", "MO", "DY"} <= set(df.columns):
            text = df["YEAR"] * 10000 + df["MO"] * 100 + df["DY"]
            dates = pd.to_datetime(text.astype(str), format="%Y%m%d")
        else:  # YEAR and DOY (day of year)
            text = df["YEAR"] * 1000 + df["DOY"]
            dates = pd.to_datetime(text.astype(str), format="%Y%j")
        rain = df["PRECTOTCORR"].replace(-999, np.nan)
        return pd.DataFrame({"date": dates, "rainfall_mm": rain})
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_or_download(lat, lon):
    """Use the saved CSV if there is one, otherwise download and save it."""
    path = data_path(lat, lon)
    if path.exists():
        return read_rainfall_csv(path)
    df = download_rainfall(lat, lon)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------- Stage 2: cleaning ----------
def clean_daily(df):
    """Sort, de-duplicate, drop impossible values and fill calendar gaps with NaN."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date"]).drop_duplicates(subset="date").sort_values("date")
    df.loc[df["rainfall_mm"] < 0, "rainfall_mm"] = np.nan
    # Trim the empty tail: the newest days are often not published yet.
    last_valid = df.loc[df["rainfall_mm"].notna(), "date"].max()
    df = df[df["date"] <= last_valid]
    calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    return df.set_index("date").reindex(calendar).rename_axis("date").reset_index()


# ---------- Stage 3: analysis ----------
def monthly_totals(daily):
    """Monthly rainfall. A month with any missing day becomes NaN."""
    series = daily.set_index("date")["rainfall_mm"].resample("MS")
    total = series.sum()
    complete = series.count() == total.index.days_in_month
    return total.where(complete).rename("rainfall_mm").reset_index()


def yearly_totals(monthly):
    """Totals for years with all 12 months, with a dry / normal / wet label."""
    grouped = monthly.groupby(monthly["date"].dt.year)["rainfall_mm"]
    yearly = grouped.sum()[grouped.count() == 12].rename("rainfall_mm")
    yearly = yearly.rename_axis("year").reset_index()
    z = (yearly["rainfall_mm"] - yearly["rainfall_mm"].mean()) / yearly["rainfall_mm"].std()
    yearly["z_score"] = z
    yearly["category"] = np.select([z <= -1, z >= 1], ["Unusually dry", "Unusually wet"], "Normal")
    return yearly


def season_onsets(daily, wet_mm=20.0, dry_days=7, watch_days=30):
    """Find the first rains each year and check for a long dry spell afterwards.

    Onset: first day from 1 May on which the last 3 days total at least wet_mm.
    False start: dry_days or more consecutive days under 1 mm within the
    watch_days after onset.
    """
    series = daily.set_index("date")["rainfall_mm"]
    rows = []
    for year in sorted(series.index.year.unique()):
        season = series[f"{year}-05-01":f"{year}-10-31"]
        three_day = season.rolling(3).sum()
        hits = three_day[three_day >= wet_mm]
        if hits.empty:
            continue
        onset = hits.index[0]
        # Skip years where data before the onset is missing.
        if season[:onset].isna().any():
            continue
        after = series[onset + pd.Timedelta(days=1): onset + pd.Timedelta(days=watch_days)]
        if len(after) < watch_days or after.isna().any():
            continue
        longest = run = 0
        for value in after:
            run = run + 1 if value < 1 else 0
            longest = max(longest, run)
        rows.append({"year": int(year), "onset_date": onset,
                     "onset_day_of_year": onset.dayofyear,
                     "longest_dry_spell": longest,
                     "false_start": longest >= dry_days})
    columns = ["year", "onset_date", "onset_day_of_year", "longest_dry_spell", "false_start"]
    return pd.DataFrame(rows, columns=columns)


# ---------- Stage 4: features ----------
def make_features(monthly):
    """Every rainfall feature uses PAST months only, to avoid data leakage."""
    df = monthly.copy()
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    for lag in (1, 2, 3, 12):
        df[f"rain_lag_{lag}"] = df["rainfall_mm"].shift(lag)
    df["rain_roll_3"] = df["rainfall_mm"].shift(1).rolling(3).mean()
    return df.dropna(subset=FEATURES + ["rainfall_mm"]).reset_index(drop=True)


# ---------- Stages 5 and 6: modelling and evaluation ----------
def train_and_evaluate(monthly, test_years=8):
    """Train on earlier years, test on the latest years, compare with a baseline."""
    data = make_features(monthly)
    first_test_year = data["date"].dt.year.max() - test_years + 1
    train = data[data["date"].dt.year < first_test_year]
    test = data[data["date"].dt.year >= first_test_year]
    if len(train) < 60 or len(test) < 12:
        raise ValueError("Not enough data for a time-based train/test split.")

    predictions = test[["date", "rainfall_mm"]].copy()
    # Baseline: the average for that calendar month, using training years only.
    month_average = train.groupby(train["date"].dt.month)["rainfall_mm"].mean()
    predictions["Baseline"] = test["date"].dt.month.map(month_average)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
    }
    for name, model in models.items():
        model.fit(train[FEATURES], train["rainfall_mm"])
        # Rainfall cannot be negative.
        predictions[name] = np.clip(model.predict(test[FEATURES]), 0, None)

    rows = []
    for name in ["Baseline", *models]:
        actual, guess = predictions["rainfall_mm"], predictions[name]
        rows.append({"model": name,
                     "MAE_mm": mean_absolute_error(actual, guess),
                     "RMSE_mm": float(np.sqrt(mean_squared_error(actual, guess))),
                     "R2": r2_score(actual, guess)})
    return pd.DataFrame(rows), predictions, first_test_year


def verdict(scores):
    """One honest sentence comparing the best model with the baseline."""
    table = scores.set_index("model")["MAE_mm"]
    base = table["Baseline"]
    best = table.drop("Baseline").idxmin()
    gain = (base - table[best]) / base * 100
    if gain <= 0:
        return f"No model beat the baseline (baseline MAE {base:.1f} mm)."
    size = "only slightly " if gain < 10 else ""
    return (f"{best} was {size}better than the baseline: MAE {table[best]:.1f} mm "
            f"against {base:.1f} mm ({gain:.1f}% lower).")
