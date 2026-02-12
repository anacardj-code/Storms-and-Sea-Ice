#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 12:24:56 2024

@author: cardoso
"""






# ============================================================
# SCRIPT 1 — Build cyclone-direction flags per Hudson Bay grid cell (ALL GRID CELLS)
# ------------------------------------------------------------
# Purpose:
#   Create one cyclone-flag CSV per Hudson Bay EASE2 grid cell, indicating whether each
#   cyclone timestamp falls North/East/South/West of that specific HB cell (within the
#   precomputed 3D mask). Output only includes times where a cyclone is present in any
#   of the four directions (no “no-cyclone” rows yet).
#
# Inputs:
#   - mask_file (EASE2_HB_3D_Mask.nc):
#       • mask(hb_cells, y, x): directional classification relative to each HB cell
#         (0=None, 1=North, 2=East, 3=South, 4=West)
#       • lat(y,x), lon(y,x): 2D coordinate grids used to match cyclone positions
#       • hb_grid_cells: list/index of HB grid-cell IDs (e.g., 0..5158 or similar)
#   - inpath (BBoxHB1000_2):
#       • Folder tree with yearly/monthly CSVs containing cyclone track points, including:
#         year, month, day, hour, lat, lon, p_grad
#
# Outputs:
#   - One CSV per HB cell:
#       Cyclone_hbCell_{hb_grid_cell}.csv
#     stored in output_dir, containing (for cyclone-present times only):
#       hb_grid_cell, year, month, day, hour,
#       North/East/South/West flags (0/1),
#       region-specific p_grad columns (value only for the region where the cyclone falls,
#       otherwise empty string '').
#
# Method (high-level):
#   1) Read the EASE2 mask and round lat/lon to 2 decimals to match cyclone CSV precision.
#   2) Build a lookup dict mapping (lat,lon) -> (y,x) indices for fast grid location.
#   3) For each HB grid cell:
#       a) Extract its 2D directional mask (y,x).
#       b) Loop all cyclone CSV files in the year/month directory tree.
#       c) For each cyclone row, map its rounded (lat,lon) to (y,x), read directional value
#          from cell_mask, and convert it to North/East/South/West flags.
#       d) Save only rows where at least one region flag is 1, then sort by time and write CSV.
# ============================================================





import os
import pandas as pd
import xarray as xr
import numpy as np
import glob


mask_file = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
inpath = "/Volumes/WeatherData/BBoxHB1000_2"
output_dir = "/Volumes/WeatherData/Cyclone_Files_Per_GridCell_ERA5"


ds = xr.open_dataset(mask_file)  # Open the mask file
mask = ds['mask']  # Load the 3D mask data
lat_grid = ds['lat'].round(2)  # Latitude grid rounded to 2 decimals
lon_grid = ds['lon'].round(2)  # Longitude grid rounded to 2 decimals
hb_grid_cells = ds['hb_grid_cells']  # Grid cell indices

# Create a lookup table for (lat, lon) -> (y, x) grid indices
coordinate_to_grid = {}
for y in range(lat_grid.shape[0]):  # Loop through latitude rows
    for x in range(lon_grid.shape[1]):  # Loop through longitude columns
        coordinate_to_grid[(lat_grid.values[y, x], lon_grid.values[y, x])] = (y, x)

# Loop through each grid cell
for cell_index in range(hb_grid_cells.size):  # Iterate over all 5159 grid cells
    cell_mask = mask[cell_index, :, :]  # Extract the mask for this specific cell
    grid_output_data = []

    # Loop through years, months, and CSV files
    for year_folder in glob.glob(inpath + "/*"):  # Loop through years
        for month_folder in glob.glob(year_folder + "/*"):  # Loop through months
            for csv_file in glob.glob(month_folder + "/*.csv"):  # Loop through CSV files
                # Read the CSV file
                sample_data = pd.read_csv(csv_file)

                # Process each cyclone in the file
                for _, row in sample_data.iterrows():
                    cyclone_lat = round(row['lat'], 2)  # Round latitude to match grid
                    cyclone_lon = round(row['lon'], 2)  # Round longitude to match grid

                    # Check if cyclone lat/lon matches a region in the mask
                    if (cyclone_lat, cyclone_lon) in coordinate_to_grid:
                        y_index, x_index = coordinate_to_grid[(cyclone_lat, cyclone_lon)]
                        location = cell_mask[y_index, x_index]
                    else:
                        location = 0  # Cyclone not in the mask

                    # Assign North, East, South, West based on mask values
                    north = 1 if location == 1 else 0
                    east = 1 if location == 2 else 0
                    south = 1 if location == 3 else 0
                    west = 1 if location == 4 else 0

                    # Extract p_grad values for each region, leave empty ('') if no cyclone
                    north_p_grad = row['p_grad'] if north == 1 else ''
                    east_p_grad = row['p_grad'] if east == 1 else ''
                    south_p_grad = row['p_grad'] if south == 1 else ''
                    west_p_grad = row['p_grad'] if west == 1 else ''

                    # Only include rows where there is a cyclone in any region
                    if north == 1 or east == 1 or south == 1 or west == 1:
                        grid_output_data.append({
                            'hb_grid_cell': hb_grid_cells[cell_index].item(),  # Include grid cell index
                            'year': row['year'],  # Cyclone year
                            'month': row['month'],  # Cyclone month
                            'day': row['day'],  # Cyclone day
                            'hour': row['hour'],  # Cyclone hour
                            'North': north,  # North presence (1 or 0)
                            'East': east,  # East presence (1 or 0)
                            'South': south,  # South presence (1 or 0)
                            'West': west,  # West presence (1 or 0)
                            'North_p_grad': north_p_grad,  # p_grad for North (empty if no cyclone)
                            'East_p_grad': east_p_grad,  # p_grad for East (empty if no cyclone)
                            'South_p_grad': south_p_grad,  # p_grad for South (empty if no cyclone)
                            'West_p_grad': west_p_grad  # p_grad for West (empty if no cyclone)
                        })

   
    output_file = os.path.join(output_dir, f"Cyclone_hbCell_{hb_grid_cells[cell_index].item()}.csv")
    grid_df = pd.DataFrame(grid_output_data)

   
    grid_df = grid_df.sort_values(by=['year', 'month', 'day', 'hour'])
    grid_df.to_csv(output_file, index=False)








# ============================================================
# SCRIPT 2 — Fill each grid-cell cyclone CSV with ALL 3-hourly timestamps (add “no-cyclone” times)
# ------------------------------------------------------------
# Purpose:
#   Take each per-grid-cell cyclone CSV created by Script 1 (which only contains times
#   when a cyclone exists somewhere in the directional mask), and expand it to a complete
#   3-hourly time series from 1979-01-01 00:00 to 2023-12-31 21:00.
#   Missing timestamps are inserted and labeled as “no cyclone” (North/East/South/West = 0).
#
# Inputs:
#   - input_dir:
#       Cyclone_hbCell_{cell_id}.csv for each grid cell (if present)
#   - A defined full_time_index:
#       3-hourly DateTimeIndex covering the full study period (1979–2023)
#
# Outputs:
#   - One “filled” CSV per grid cell:
#       Cyclone_hbCell_{cell_id}_FILLED.csv
#     stored in output_dir, containing every 3-hour timestamp and:
#       • time (datetime)
#       • year/month/day/hour rebuilt from time
#       • hb_grid_cell filled if missing
#       • North/East/South/West flags filled with 0 for missing times
#       • (optional) p_grad filled with 0 if present in the original file
#
# Method (high-level):
#   1) Build the complete 3-hourly index for the full period.
#   2) For each grid cell:
#       a) Read its CSV and create a datetime index from (year, month, day, hour).
#       b) Left-join onto the full index so every missing time becomes NaN.
#       c) Fill directional flag columns with 0 for missing times (no cyclone).
#       d) Recreate year/month/day/hour from the datetime column and save to a new CSV.
# ============================================================



###################################### CSV FILES FOR THE GRID CELL FILLED WITH MISSING TIMES (NO CYCLONES)


import os
import pandas as pd


input_dir = "/Volumes/WeatherData/Cyclone_Files_Per_GridCell_ERA5"
output_dir = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"

# --------------------------------------------------------------------
# 2) Define the 3-hourly time range
# --------------------------------------------------------------------
start_date = "1979-01-01 00:00:00"
end_date   = "2023-12-31 21:00:00"
time_freq  = "3H"

# Create a DateTimeIndex with all possible 3-hour steps
full_time_index = pd.date_range(start=start_date, end=end_date, freq=time_freq)

# --------------------------------------------------------------------
# 3) Loop Over All Grid Cells (0..5158)
# --------------------------------------------------------------------
for cell_id in range(5159):
    input_file = os.path.join(input_dir, f"Cyclone_hbCell_{cell_id}.csv")

    # Skip if file doesn't exist
    if not os.path.isfile(input_file):
        continue

    # Read original CSV
    df = pd.read_csv(input_file)
    # Typically includes columns: [hb_grid_cell, year, month, day, hour, North, East, South, West, p_grad, ...]

    # 4) Convert (year, month, day, hour) to a datetime index
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df.set_index("time", inplace=True)

    # 5) Create DataFrame of the full time range
    all_times_df = pd.DataFrame(index=full_time_index)

    # 6) Join => any missing time from df becomes NaN in 'merged'
    merged = all_times_df.join(df, how="left")

    # 7) Fill region columns with 0 where missing
    for col in ["North", "East", "South", "West"]:
        if col not in merged.columns:
            merged[col] = 0
        else:
            merged[col] = merged[col].fillna(0)

    # Fill other numeric columns (e.g. p_grad) with 0 if present
    if "p_grad" in merged.columns:
        merged["p_grad"] = merged["p_grad"].fillna(0)

    # 8) Rebuild (year, month, day, hour) from the new time index
    merged.reset_index(inplace=True)
    merged.rename(columns={"index": "time"}, inplace=True)

    merged["year"]  = merged["time"].dt.year
    merged["month"] = merged["time"].dt.month
    merged["day"]   = merged["time"].dt.day
    merged["hour"]  = merged["time"].dt.hour

    # Ensure hb_grid_cell column is present
    if "hb_grid_cell" not in merged.columns:
        merged["hb_grid_cell"] = cell_id
    else:
        merged["hb_grid_cell"] = merged["hb_grid_cell"].fillna(cell_id)

    # Sort chronologically (optional)
    merged.sort_values(by="time", inplace=True)

    # 9) Save filled CSV in the new folder
    output_file = os.path.join(output_dir, f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    merged.to_csv(output_file, index=False)
    print(f"Saved filled CSV => {output_file}")



