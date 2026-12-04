"""Download daily rainfall.  Examples:
    python download_data.py
    python download_data.py --lat 13.31 --lon -14.22
"""
import argparse

from rainfall import DEFAULT_LOCATION, LOCATIONS, data_path, load_or_download

lat, lon = LOCATIONS[DEFAULT_LOCATION]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lat", type=float, default=lat)
parser.add_argument("--lon", type=float, default=lon)
args = parser.parse_args()

df = load_or_download(args.lat, args.lon)
print(f"Saved at: {data_path(args.lat, args.lon)}")
print(f"{len(df)} days, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
print(df.head())
