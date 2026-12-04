# Gambian Rainfall Analysis: Understanding Rainfall Patterns and Predicting Rainfall

Farmers in The Gambia depend on seasonal rain. Sometimes the first rains arrive, planting starts,
and then the rain stops for weeks. This project explores that pattern with data.

> Educational research project. It is not a forecast and not planting advice.

## What it does
- Monthly and yearly rainfall trends, with unusually dry and wet years
- "False start" analysis: first rains followed by a long dry spell
- Monthly rainfall prediction compared with a simple baseline
- Streamlit dashboard

## Run it
Needs Python 3.10 or newer and an internet connection for the first data download.

Windows:
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```
macOS / Linux:
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```
Notebook (use `.venv/bin/python` on macOS / Linux):
```
.venv\Scripts\python -m pip install -r requirements-notebook.txt
.venv\Scripts\python -m notebook notebooks/gambia_rainfall_analysis.ipynb
```

## Data
[NASA POWER](https://power.larc.nasa.gov/) Daily API, parameter `PRECTOTCORR` (mm/day), from 1981.
See the [API documentation](https://power.larc.nasa.gov/docs/services/api/temporal/daily/).
These are model-based estimates for a large grid cell, not village rain-gauge readings.
Please credit the NASA Langley Research Center POWER Project.

### Manual download
Open this link in a browser, then save the file as `data/rainfall_13.50_-15.00.csv`:

https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR&community=AG&latitude=13.50&longitude=-15.00&start=19810101&end=20261127&format=CSV

## Method
- Missing values are never filled with zero; incomplete months and years are excluded.
- Unusually dry / wet year: at least one standard deviation below / above the mean.
- First rains: 20 mm over 3 days from 1 May. False start: 7+ days under 1 mm within the next 30 days.
- Models: Linear Regression, Decision Tree, Random Forest, against a monthly-average baseline.
- Time-based split (last 8 years of data for testing); features use past months only.

## Findings
Run the notebook; it writes `reports/final_report.md` from your results. Copy the key points here.

## Project structure
```
app.py              dashboard
rainfall.py         data, cleaning, analysis and model functions
download_data.py    optional command-line download
notebooks/          step-by-step analysis (Stages 1-7)
reports/            final report and charts
data/               downloaded CSV files (not committed)
```
