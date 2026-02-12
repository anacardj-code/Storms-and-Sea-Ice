#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 19:33:02 2025

@author: cardoso
"""




# ============================================================
# SCRIPT 1 — Prepare cyclone CSVs for PIOMAS data by removing Feb 29 (align to 365-day PIOMAS years)
# ------------------------------------------------------------
# Purpose:
#   PIOMAS daily binary files are typically stored as 365 days per year in this workflow.
#   This script creates a PIOMAS-ready copy of the ERA5 grid-cell cyclone CSVs by removing
#   every Feb 29 entry, ensuring each year matches a 365-day calendar.
#
# Inputs:
#   - input_path:
#       Cyclone_hbCell_{cell_id}_FILLED.csv (3-hourly time series with year/month/day/hour)
#
# Processing:
#   - For each grid cell (0..5158):
#       • Read the filled ERA5 cyclone CSV
#       • Drop rows where month==2 and day==29 (leap day)
#
# Outputs:
#   - output_path:
#       Cyclone_hbCell_{cell_id}_FILLED.csv
#     Same structure as input, but with Feb 29 removed everywhere.
# ============================================================




#################### CSV FILES FOR PIOMAS 


import os
import pandas as pd

input_path = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"
output_path = "/Volumes/WeatherData/Cyclone_CSV_For_PIOMAS"

for cell_id in range(5159):
    input_file = os.path.join(input_path, f"Cyclone_hbCell_{cell_id}_FILLED.csv")

    # Read the CSV file
    df = pd.read_csv(input_file)

    # Remove all rows corresponding to February 29
    df = df[~((df['month'] == 2) & (df['day'] == 29))]

    # Save the cleaned DataFrame to the output path
    output_file = os.path.join(output_path, f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    df.to_csv(output_file, index=False)

    print(f"Processed cell_id {cell_id}")







# ============================================================
# SCRIPT 2 — Prepare cyclone CSVs for PIOMAS data: remove Feb 29 and convert calendar day -> 365-day DOY
# ------------------------------------------------------------
# Purpose:
#   Convert the ERA5-style date columns (year/month/day) into a PIOMAS-compatible 365-day
#   day-of-year (DOY) index, after removing Feb 29. This ensures DOY runs 1..365 for every
#   year, including leap years (dates after Feb 28 in leap years are shifted back by 1).
#
# Inputs:
#   - input_path:
#       Cyclone_hbCell_{cell_id}_FILLED.csv (3-hourly time series with year/month/day/hour)
#
# Processing:
#   1) Remove Feb 29 rows (month==2 and day==29).
#   2) Build a temporary datetime from (year, month, day).
#   3) Compute day-of-year (dt.dayofyear).
#   4) For leap years AFTER Feb 28, subtract 1 so the DOY matches a 365-day calendar.
#   5) Rename the original 'day' column to 'doy' and overwrite it with the computed DOY.
#      (month is kept; 'doy' becomes the day counter used later by PIOMAS workflows.)
#   6) Drop temporary columns and save.
#
# Outputs:
#   - output_path:
#       Cyclone_hbCell_{cell_id}_FILLED.csv
#     Same as input, but:
#       • no Feb 29 rows
#       • 'day' column is replaced by 'doy' (1..365 every year, leap-safe)
# ============================================================




import os
import pandas as pd

input_path = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"
output_path = "/Volumes/WeatherData/Cyclone_CSV_For_PIOMAS"

for cell_id in range(5159):
    input_file = os.path.join(input_path, f"Cyclone_hbCell_{cell_id}_FILLED.csv")

    # Read the CSV file
    df = pd.read_csv(input_file)

    # Remove all rows corresponding to February 29
    df = df[~((df['month'] == 2) & (df['day'] == 29))]

    # Create a temporary datetime column
    df['temp_date'] = pd.to_datetime(df[['year', 'month', 'day']])

    # Compute day-of-year in a temporary column
    df['temp_doy'] = df['temp_date'].dt.dayofyear

    # For leap years, all dates after Feb 28 are off by +1, so subtract 1
    leap_mask = df['temp_date'].dt.is_leap_year & (df['temp_date'].dt.month > 2)
    df.loc[leap_mask, 'temp_doy'] -= 1

    # Rename 'day' to 'doy' **in place**, preserving column order
    df.rename(columns={'day': 'doy'}, inplace=True)

    # Overwrite the newly renamed 'doy' column with our computed day-of-year
    df['doy'] = df['temp_doy']

    # Drop the temporary columns
    df.drop(columns=['temp_date', 'temp_doy'], inplace=True)

    # Save the cleaned DataFrame to the output path
    output_file = os.path.join(output_path, f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    df.to_csv(output_file, index=False)

    print(f"Processed cell_id {cell_id}")
