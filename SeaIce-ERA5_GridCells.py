#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  3 11:34:13 2025

@author: cardoso
"""




        

########################################################### SIC ERA5

# ============================================================
# 
# (1) ERA5 SIC 3-hourly  → regridded to EASE2 → daily mean → SICdiff (tomorrow minus today)
# (2) NSIDC SIC daily     → already on EASE2   → SICdiff (tomorrow − today)
# ------------------------------------------------------------
# Purpose:
#   For each year and season, compute daily sea-ice concentration tendency
#   (SICdiff = day[t] − day[t-1]) on the EASE2 N0 25 km grid, then split (“route”)
#   those SICdiff values into separate outputs depending on cyclone position flags
#   (North/East/South/West/None) for each Hudson Bay grid cell.
#
# Inputs (common to both ERA5 and NSIDC):
#   1) EASE2 Hudson Bay 3D mask:
#        - mask_file = EASE2_HB_3D_Mask.nc
#        - provides:
#            lat(y,x), lon(y,x)               : 2D coordinates on EASE2 grid
#            landseamask(hb_grid_cells)       : identifies ocean vs land HB cells (1=ocean)
#            mask(hb_cells,y,x)               : directional mask (0/1/2/3/4) per HB cell
#   2) Cyclone CSVs (one per HB grid cell):
#        - Cyclone_hbCell_{cell_id}_FILLED.csv
#        - provides time columns (year,month,day,hour) and cyclone flags:
#            North, East, South, West (0/1)
#
# ERA5 workflow:
#   A) Set up xESMF regridding
#      - Open the EASE2 mask file to define the target grid (lat(y,x), lon(y,x)).
#      - Open ONE example ERA5 SIC file to define the source grid (lat/lon).
#      - Create a bilinear xESMF regridder: ERA5 grid → EASE2 grid.
#
#   B) Load cyclone CSVs for all HB grid cells
#      - Keep only ocean HB cells (landseamask == 1).
#      - For each ocean HB cell, load its CSV, build a datetime column “time”,
#        and keep only needed cyclone-flag columns.
#
#   C) For each year and season (Nov–Dec, Jan–Apr, May–Jul):
#      1) Load ERA5 SIC 3-hourly files for all months in the season (open_mfdataset).
#      2) Regrid ERA5 SIC to EASE2 grid using the pre-built regridder.
#      3) Replace SIC==0 with NaN (avoid contaminating means).
#      4) Compute DAILY MEAN SIC from all 3-hourly values per day (nanmean).
#      5) Compute SICdiff = daily_mean[t] − daily_mean[t−1] grid cell by grid cell.
#         (Time coordinate corresponds to the later day: days 2..N.)
#
#   D) Route SICdiff into cyclone-conditioned arrays (common logic)
#      - Pre-allocate 5 arrays (time,y,x), filled with NaN:
#          0: with cyclone North
#          1: with cyclone East
#          2: with cyclone South
#          3: with cyclone West
#          4: none (no cyclone flags)
#      - For each HB ocean cell:
#          • filter cyclone CSV to the season’s time window
#          • get the 2D directional mask for that HB cell
#          • select one representative (y,x) “anchor” pixel for that HB cell
#          • extract the SICdiff time series at that pixel
#          • write SICdiff values into the appropriate region array for flagged days
#            (and into “none” when all flags are 0)
#
#   E) Save one NetCDF per (year, season)
#      - Output vars



# Import clock:
import time
# Start script stopwatch. The clock starts running when time is imported
start = time.perf_counter()

import xarray as xr
import pandas as pd
import numpy as np
import os
import xesmf as xe

mask_file   = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
era5_root   = "/Volumes/Theseus/SIC"  
output_dir  = "/Volumes/Theseus/SeaIce_ERA5_SICDIFF"
csvpath     = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"

years   = range(1979, 2024)

seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}

regions = ["North", "East", "South", "West"]

### SET UP REGRIDDER ###

# EASE DS has dims: y=720, x=720
ease_ds = xr.open_dataset(mask_file)  # contains ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open an example ERA5 SIC file (just to define the regridder)
example_sic_file = os.path.join(era5_root, "ERA5_SIC_3h_197901.nc")
era5_example = xr.open_dataset(example_sic_file)

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print('Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- Finished Set-up -- Start loading CSVs')

# LOAD & PREPARE CYCLONE CSVs

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # Skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(os.path.join(csvpath, f"Cyclone_hbCell_{cell_id}_FILLED.csv"))
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    # Drop unneeded columns (adjust the list to match your CSV structure)
    csvlist.append(
        df.drop(
            columns=[
                'year', 'month', 'day', 'hour',
                'North_p_grad', 'South_p_grad', 'East_p_grad', 'South_p_grad'
            ]
        )
    )

del df
print('Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- Finished loading CSVs')

# MAIN ANALYSIS LOOP

for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA ###
        # Open ERA5 3-hourly files for the chosen months
        era5_files = []
        for m in months:
            fname = f"ERA5_SIC_3h_{year}{str(m).zfill(2)}.nc"
            era5_files.append(os.path.join(era5_root, fname))
        
        era5_3hr_ds = xr.open_mfdataset(era5_files, combine="by_coords")
        
        # Regrid the ERA5 data onto the EASE grid;
        # the resulting array has shape (time, y, x)
        era5_ease_3hr = np.array(regridder(era5_3hr_ds)['siconc'])
        
        
        ########## Replace any zero values with NaN
        era5_ease_3hr = np.where(era5_ease_3hr == 0, np.nan, era5_ease_3hr)
        
        # -------------------------------------------------------------------------------------------
        # Compute the new variable 'sicdiff' to substitute siconc
        # using the full set of 3-hourly values for each day
        #
        # 1. Group all 3-hourly values for each day to compute a daily mean.
        # 2. Compute the daily difference (tomorrow minus today) grid cell by grid cell
        #
        # Floor the 3-hourly times to the day:
        time_floor = pd.to_datetime(era5_3hr_ds.time.values).floor('D').values
        unique_days = np.unique(time_floor)  # All unique days in the dataset.
        
        ######## DAILY MEAN
        
        # Initialize an array to hold the daily mean (using all 3-hourly values per day)
        daily_mean = np.empty((len(unique_days), era5_ease_3hr.shape[1], era5_ease_3hr.shape[2]), dtype=np.float32)
        for j, day in enumerate(unique_days):
            mask = (time_floor == day)
            daily_mean[j, :, :] = np.nanmean(era5_ease_3hr[mask, :, :], axis=0)
        
        # Compute the daily difference (tomorrow minus today)
        sicdiff = daily_mean[1:, :, :] - daily_mean[:-1, :, :]
        # The time coordinate for 'sicdiff' corresponds to days 2...N
        daily_time_array_diff = unique_days[1:]
        # -------------------------------------------------------------------------------------------
        
        ### PREP OUTPUT ARRAYS ###
        # Prepare output arrays for each region (+ "none") using the daily difference time coordinate.
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array_diff)
        region_data = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32) for _ in range(5)]
        
        # Define the overall time range from the ERA5 dataset for filtering.
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter the cyclone CSV for times within the ERA5 period.
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id).values

            # Identify one representative pixel for the cell.
            # Replace this snippet with your actual method for selecting a pixel
            idy, idx = np.where(
                (mask_2d == 0) &
                (np.concatenate((mask_2d[1:,:], mask_2d[:1,:])) == 2)
            )
            idy, idx = idy[0], idx[0]
            
            # Extract the daily difference (sicdiff) time series for this pixel.
            sicdiff_at_cell = sicdiff[:, idy, idx]  # Length equals N_time_daily
            
            # For each cyclone region, use the cyclone CSV flags (after flooring to day)
            # to select the corresponding day from the daily difference time series.
            for ri, region in enumerate(regions):
                flagged_days = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                for day in flagged_days:
                    # Because sicdiff is computed as (tomorrow minus today),
                    # its time coordinate corresponds to the later day.
                    match_idx = np.where(daily_time_array_diff == np.datetime64(day))[0]
                    if match_idx.size > 0:
                        region_data[ri][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
            
            # For the "none" category (days with no cyclone region flagged)
            flagged_days_none = df_season.loc[
                (df_season["North"] == 0) &
                (df_season["East"] == 0) &
                (df_season["South"] == 0) &
                (df_season["West"] == 0),
                "time"
            ].dt.floor('D').unique()
            for day in flagged_days_none:
                match_idx = np.where(daily_time_array_diff == np.datetime64(day))[0]
                if match_idx.size > 0:
                    region_data[-1][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
        
        # Combine the region arrays into a single Dataset.
        ds_out = xr.Dataset(
            {
                "SICdiff_with_cyclone_North": (("time", "y", "x"), region_data[0]),
                "SICdiff_with_cyclone_East":  (("time", "y", "x"), region_data[1]),
                "SICdiff_with_cyclone_South": (("time", "y", "x"), region_data[2]),
                "SICdiff_with_cyclone_West":  (("time", "y", "x"), region_data[3]),
                "SICdiff_none":               (("time", "y", "x"), region_data[-1]),
            },
            coords={
                "time": daily_time_array_diff,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon auxiliary coordinates.
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Set variable attributes.
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "fraction per day"
        
        # Global metadata.
        ds_out.attrs["description"] = (
            f"Daily sea ice tendency (difference between consecutive days computed from full 3-hourly means) on EASE grid "
            f"for year={year}, season={season_name}. Each value is computed grid cell by grid cell as (tomorrow minus today). "
            "Cyclone CSV flags are used to select the relevant days. "
            "Dims: (time, y=720, x=720). lat/lon are 2D auxiliary coordinates."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        # Write the output to a NetCDF file.
        out_file = os.path.join(output_dir, f"SIC_DIFF_{year}_{season_name}_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print('Elapsed time:',
              round(time.perf_counter() - start, 2),
              'seconds -- completed', str(year), '-', season_name)





################################################ NSIDC  - SICDIFF 



import time
start = time.perf_counter()

import xarray as xr
import pandas as pd
import numpy as np
import os
import re
import calendar

mask_file   = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
nsidc_root  = "/Volumes/Theseus/Daily_EASE2_N0_25km"
output_dir  = "/Volumes/Theseus/SeaIce_NSIDC_SICDIFF"
csvpath     = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"

years   = range(1979, 2024)

seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}

regions = ["North", "East", "South", "West"]

# Load the EASE grid mask (assumed to include auxiliary coordinates "lat" and "lon")
ease_ds = xr.open_dataset(mask_file)

# LOAD & PREPARE CYCLONE CSVs (same as in your ERA5 code)
csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    # Skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue

    oceancells.append(cell_id)
    df = pd.read_csv(os.path.join(csvpath, f"Cyclone_hbCell_{cell_id}_FILLED.csv"))
    # Combine date/time columns into a single datetime column
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    # Drop unneeded columns (adjust as necessary)
    csvlist.append(
        df.drop(
            columns=[
                'year', 'month', 'day', 'hour',
                'North_p_grad', 'South_p_grad', 'East_p_grad', 'South_p_grad'
            ]
        )
    )
del df

print('Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- Finished Set-up & CSV Loading')


# Function to load NSIDC files with proper time coordinate handling, skipping missing files
def load_nsidc_files(nsidc_files):
    ds_list = []
    for file in nsidc_files:
        if not os.path.exists(file):
            print(f"Warning: File {file} not found. Skipping.")
            continue
        # Extract date (expected pattern: ..._YYYYMMDD.nc)
        m = re.search(r'(\d{8})\.nc$', file)
        if m:
            date_str = m.group(1)
            date = pd.to_datetime(date_str, format='%Y%m%d')
       
        ds = xr.open_dataset(file)
        # Assign the extracted date as the time coordinate
        ds = ds.assign_coords(time=[date])
        # Rename 'tdim' to 'time' if needed
        if 'tdim' in ds.dims:
            ds = ds.rename({'tdim': 'time'})
        # Set the 'time' coordinate as an index
        ds = ds.set_index(time='time')
        ds_list.append(ds)
    if not ds_list:
        return None
    return xr.concat(ds_list, dim="time")


# MAIN ANALYSIS LOOP FOR NSIDC DAILY DATA
for year in years:
    for season_name, months in seasons.items():
        ### LOAD NSIDC DATA ###
        # Define the start and end dates for the season
        start_date = pd.Timestamp(year, min(months), 1)
        end_day = calendar.monthrange(year, max(months))[1]
        end_date = pd.Timestamp(year, max(months), end_day)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        # Build a list of file paths for each day
        nsidc_files = [
            os.path.join(nsidc_root, str(year),
                         f"G02202_V4_DailySIC_EASE2_N0_25km_{date:%Y%m%d}.nc")
            for date in dates
        ]
        
        # Load and concatenate the datasets with proper time coordinates
        nsidc_ds = load_nsidc_files(nsidc_files)
        if nsidc_ds is None or nsidc_ds.time.size == 0:
            print(f"No NSIDC files found for year {year} season {season_name}. Skipping.")
            continue
       
        # Extract the daily sea ice concentration variable (dims: (time, y, x))
        nsidc_daily = nsidc_ds['cdr_seaice_conc']
       
        
       ########## Replace any zero values with NaN 
        nsidc_daily = nsidc_daily.where(nsidc_daily != 0, np.nan)
        
        # Floor the NSIDC times to the day
        time_floor = pd.to_datetime(nsidc_ds.time.values).floor('D').values
        unique_days = np.unique(time_floor)  # All unique days in the dataset
        
        # Initialize an array to hold the daily data (directly assign the single observation per day)
        daily_data = np.empty((len(unique_days), nsidc_daily.shape[1], nsidc_daily.shape[2]), dtype=np.float32)
        for j, day in enumerate(unique_days):
            mask = (time_floor == day)
            daily_data[j, :, :] = nsidc_daily.values[mask, :, :][0]
        
        # Compute the daily difference (tomorrow minus today)
        sicdiff = daily_data[1:, :, :] - daily_data[:-1, :, :]
        # The time coordinate for 'sicdiff' corresponds to days 2...N
        daily_time_array_diff = unique_days[1:]


        # -------------------------------------------------------------------------------------------
        
        ### PREP OUTPUT ARRAYS ###
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array_diff)
        # Prepare an output array for each cyclone region plus a "none" category.
        region_data = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32) for _ in range(5)]
        
        # Define the overall time range from the NSIDC dataset for filtering the cyclone CSVs.
        time_min = nsidc_ds['time'].values[0]
        time_max = nsidc_ds['time'].values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter the cyclone CSV for times within the NSIDC period.
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # Get the EASE2 mask for this hb_cell (shape: [y, x]).
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id).values

            # Identify a representative pixel for the cell.
            # (Replace this snippet with your actual method for selecting a pixel.)
            idy, idx = np.where(
                (mask_2d == 0) &
                (np.concatenate((mask_2d[1:,:], mask_2d[:1,:])) == 2)
            )
            idy, idx = idy[0], idx[0]
            
            # Extract the daily difference time series for this pixel.
            sicdiff_at_cell = sicdiff[:, idy, idx]
            
            # For each cyclone region, use the cyclone CSV flags (after flooring to day)
            # to select the corresponding day from the daily difference time series.
            for ri, region in enumerate(regions):
                flagged_days = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                for day in flagged_days:
                    # Because sicdiff is computed as (tomorrow minus today),
                    # its time coordinate corresponds to the later day.
                    match_idx = np.where(daily_time_array_diff == np.datetime64(day))[0]
                    if match_idx.size > 0:
                        region_data[ri][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
            
            # For the "none" category (days with no cyclone region flagged)
            flagged_days_none = df_season.loc[
                (df_season["North"] == 0) &
                (df_season["East"] == 0) &
                (df_season["South"] == 0) &
                (df_season["West"] == 0),
                "time"
            ].dt.floor('D').unique()
            for day in flagged_days_none:
                match_idx = np.where(daily_time_array_diff == np.datetime64(day))[0]
                if match_idx.size > 0:
                    region_data[-1][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
        
        # Combine the region arrays into a single Dataset.
        ds_out = xr.Dataset(
            {
                "SICdiff_with_cyclone_North": (("time", "y", "x"), region_data[0]),
                "SICdiff_with_cyclone_East":  (("time", "y", "x"), region_data[1]),
                "SICdiff_with_cyclone_South": (("time", "y", "x"), region_data[2]),
                "SICdiff_with_cyclone_West":  (("time", "y", "x"), region_data[3]),
                "SICdiff_none":               (("time", "y", "x"), region_data[-1]),
            },
            coords={
                "time": daily_time_array_diff,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon auxiliary coordinates.
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Set variable attributes.
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "fraction per day"
        
        # Global metadata.
        ds_out.attrs["description"] = (
            f"Daily sea ice tendency (difference between consecutive days computed from NSIDC daily values using np.nanmean) on EASE grid "
            f"for year={year}, season={season_name}. Each value is computed grid cell by grid cell as (tomorrow minus today). "
            "Cyclone CSV flags are used to select the relevant days. "
            "Dims: (time, y=720, x=720). lat/lon are 2D auxiliary coordinates."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        # Write the output to a NetCDF file.
        out_file = os.path.join(output_dir, f"SIC_DIFF_{year}_{season_name}_NSIDC.nc")
        ds_out.to_netcdf(out_file)
        
        print('Elapsed time:', round(time.perf_counter() - start, 2),
              'seconds -- completed', str(year), '-', season_name)


