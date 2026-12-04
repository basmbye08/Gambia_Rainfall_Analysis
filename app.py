"""Streamlit dashboard.  Run with:  streamlit run app.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

import rainfall as rf

st.set_page_config(page_title="Gambian Rainfall Analysis", layout="wide")
sns.set_theme(style="whitegrid")

st.title("Gambian Rainfall Analysis")
st.caption("An educational research project. It is NOT a forecast and must not be "
           "used to decide when to plant.")

# ---------- sidebar ----------
choice = st.sidebar.selectbox("Location", [*rf.LOCATIONS, "Custom coordinates"])
if choice == "Custom coordinates":
    lat = st.sidebar.number_input("Latitude", 13.0, 13.9, 13.50, 0.01)
    lon = st.sidebar.number_input("Longitude", -16.9, -13.7, -15.00, 0.01)
else:
    lat, lon = rf.LOCATIONS[choice]
st.sidebar.write(f"Latitude {lat:.2f}, longitude {lon:.2f}")


@st.cache_data(ttl=24 * 3600, show_spinner="Getting rainfall data...")
def get_data(lat, lon):
    return rf.clean_daily(rf.load_or_download(lat, lon))


try:
    daily = get_data(round(lat, 2), round(lon, 2))
except Exception as error:
    st.error(f"Could not load the data. Check your internet connection and try again.\n\n{error}")
    st.stop()

monthly = rf.monthly_totals(daily)
yearly = rf.yearly_totals(monthly)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


overview, patterns, planting, model_tab, about = st.tabs(
    ["Yearly rainfall", "Monthly patterns", "First rains", "Prediction model", "About the data"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Average yearly rainfall", f"{yearly['rainfall_mm'].mean():.0f} mm")
    driest = yearly.loc[yearly["rainfall_mm"].idxmin()]
    wettest = yearly.loc[yearly["rainfall_mm"].idxmax()]
    b.metric("Driest complete year", int(driest["year"]), f"{driest['rainfall_mm']:.0f} mm", delta_color="off")
    c.metric("Wettest complete year", int(wettest["year"]), f"{wettest['rainfall_mm']:.0f} mm", delta_color="off")

    colours = yearly["category"].map(
        {"Unusually dry": "#c26a00", "Normal": "#a8a8a8", "Unusually wet": "#1f6fb2"})
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(yearly["year"], yearly["rainfall_mm"], color=colours)
    ax.plot(yearly["year"], yearly["rainfall_mm"].rolling(5).mean(), color="black", label="5-year average")
    ax.set(title="Yearly rainfall (orange = unusually dry, blue = unusually wet)", ylabel="mm")
    ax.legend()
    show(fig)
    st.write("'Unusually' means at least one standard deviation from the average of all complete years.")
    st.dataframe(yearly[yearly["category"] != "Normal"], hide_index=True)

with patterns:
    table = monthly.dropna().assign(year=lambda d: d["date"].dt.year, month=lambda d: d["date"].dt.month)
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.boxplot(data=table, x="month", y="rainfall_mm", color="#7fb0d8", ax=ax)
    ax.set(title="Spread of rainfall in each month, across years", xlabel="Month", ylabel="mm")
    show(fig)
    pivot = table.pivot(index="year", columns="month", values="rainfall_mm")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(pivot, cmap="Blues", cbar_kws={"label": "mm"}, ax=ax)
    ax.set(title="Every month of every year (darker = wetter)")
    show(fig)

with planting:
    st.write("How often did the first rains come, followed by a long dry spell?")
    left, middle = st.columns(2)
    wet_mm = left.slider("Rain over 3 days that counts as the first rains (mm)", 10, 40, 20)
    dry_days = middle.slider("Dry days in a row that count as a false start", 5, 15, 7)
    onsets = rf.season_onsets(daily, wet_mm=wet_mm, dry_days=dry_days)
    if onsets.empty:
        st.info("No season matches these settings.")
    else:
        count = int(onsets["false_start"].sum())
        st.metric("Seasons with a false start", f"{count} of {len(onsets)}")
        colours = onsets["false_start"].map({True: "#c26a00", False: "#1f6fb2"})
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(onsets["year"], onsets["longest_dry_spell"], color=colours)
        ax.axhline(dry_days, color="black", linestyle="--")
        ax.set(title="Longest dry spell in the 30 days after the first rains", ylabel="days")
        show(fig)
        st.dataframe(onsets.assign(onset_date=onsets["onset_date"].dt.strftime("%d %b %Y"))
                     .drop(columns="onset_day_of_year"), hide_index=True)
    st.caption("A dry day has under 1 mm. These thresholds are choices, not facts: "
               "change them and compare with what farmers remember.")

with model_tab:
    st.write("Task: estimate one month's total rainfall using only earlier months.")
    try:
        scores, predictions, first_test_year = rf.train_and_evaluate(monthly)
    except ValueError as error:
        st.warning(str(error))
    else:
        st.write(f"Trained on years before {first_test_year}; tested on {first_test_year} onwards.")
        st.dataframe(scores.round(2), hide_index=True)
        st.info(rf.verdict(scores))
        name = st.selectbox("Model to plot", scores["model"].tolist())
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(predictions["date"], predictions["rainfall_mm"], color="black", label="Actual")
        ax.plot(predictions["date"], predictions[name], color="#c26a00", label=name)
        ax.set(ylabel="mm")
        ax.legend()
        show(fig)
        st.caption("MAE is the typical size of the miss in mm (lower is better). RMSE punishes "
                   "big misses more. R2 near 1 is better, but the seasons alone make it look high, "
                   "so always compare with the baseline.")

with about:
    st.markdown(
        "**Source:** [NASA POWER](https://power.larc.nasa.gov/) daily `PRECTOTCORR` "
        "(corrected precipitation, mm/day).\n\n"
        "**Limitations:** these are model-based estimates for a large grid cell, not a rain "
        "gauge in a village. Local storms can be missed or smoothed, and nearby places may "
        "show identical values.")
    st.write(f"{len(daily)} days from {daily['date'].min():%d %b %Y} to {daily['date'].max():%d %b %Y}; "
             f"{int(daily['rainfall_mm'].isna().sum())} missing.")
    st.download_button("Download daily data (CSV)", daily.to_csv(index=False), "rainfall_daily.csv", "text/csv")
