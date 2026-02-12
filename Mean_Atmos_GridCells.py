#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 15 14:09:13 2025

@author: cardoso
"""


        


# ============================================================
# Daily Mean Atmospheric Variables on EASE2 Grid (ERA5)
# Applies to: 925 hPa Temperature (T), 925 hPa Horizontal Wind (U/V),
#             Longwave Radiation (STRD, STR), Shortwave Radiation (SSRD), etc.
# ------------------------------------------------------------
# Purpose:
#   For each year and season, compute DAILY MEAN values of an ERA5 variable
#   on the EASE2 N0 25 km grid (via xESMF bilinear regridding), then split (“route”)
#   those daily means into separate outputs based on cyclone position flags
#   (North/East/South/West/None) for each Hudson Bay grid cell.
#
# Common Inputs:
#   1) EASE2 Hudson Bay 3D mask file:
#        - mask_file = EASE2_HB_3D_Mask.nc
#        - provides:
#            lat(y,x), lon(y,x)                : 2D coordinates on EASE2 grid
#            landseamask(hb_grid_cells)        : identifies ocean vs land HB cells (1=ocean)
#            mask(hb_cells,y,x)                : directional mask per HB cell (0/1/2/3/4)
#
#   2) Cyclone CSVs (one per HB grid cell):
#        - Cyclone_hbCell_{cell_id}_FILLED.csv
#        - provides time columns (year,month,day,hour) and cyclone flags:
#            North, East, South, West (0/1)
#
#   3) ERA5 variable files:
#        - Either monthly files (e.g., ERA5_*_3h_YYYYMM.nc, ERA5_*_Hourly_YYYYMM.nc)
#        - Or yearly files (e.g., SSRD_3hr_YYYY.nc) that are subset by months for each season
#
# High-level workflow (same structure for all variables):
#   A) Timer + imports
#      - Start a stopwatch with time.perf_counter() to monitor runtime.
#
#   B) Regridding set-up (xESMF)
#      - Open the EASE2 mask dataset to define the target grid (lat(y,x), lon(y,x)).
#      - Open ONE example ERA5 file to define the source grid (latitude/longitude).
#      - Rename ERA5 coords (latitude→lat, longitude→lon) to match xESMF requirements.
#      - Create a bilinear xESMF regridder: ERA5 grid → EASE2 grid.
#
#   C) Load cyclone CSVs once
#      - Loop through hb_grid_cells and keep only ocean cells (landseamask == 1).
#      - Read the cyclone CSV for each ocean HB cell and build a datetime column “time”
#        from (year, month, day, hour).
#      - Store the cleaned cyclone tables in a list (csvlist), aligned with oceancells.
#
#   D) Main loop: year × season
#      For each (year, season):
#        1) Load ERA5 data for the requested months
#           - Monthly-variable scripts: open_mfdataset over the season months
#           - Yearly-variable script (SSRD): open the year file once, then subset months
#
#        2) Variable-specific preprocessing (ONLY difference between scripts)
#           Examples:
#             - Temperature (t): convert Kelvin → Celsius (t - 273.15)
#             - Radiation fluxes (strd/str/ssrd):
#                 convert J m^-2 per hour → W m^-2 by dividing by 3600
#             - Wind (u, v): no unit conversion (already m s^-1)
#
#        3) Regrid ERA5 variable(s) onto the EASE2 grid (bilinear)
#           - Resulting array(s) have shape: (time, y=720, x=720)
#           - Wind has TWO arrays (u and v); other variables typically have one.
#
#        4) Build daily time coordinate
#           - Keep the full sub-daily ERA5 time array for indexing (time_array_3hr).
#           - Define daily_time_array by selecting only timesteps at 00 UTC
#             (one daily reference timestamp per day in the season).
#
#        5) Allocate output arrays (daily, per region)
#           - Create 5 arrays filled with NaN, shape: (Ndaily, y, x)
#             for: North, East, South, West, None
#           - For wind, allocate TWO sets: region_data_u and region_data_v.
#
#        6) Loop through HB ocean cells and “route” daily means by cyclone category
#           For each HB cell:
#             - Filter the cyclone CSV rows to the ERA5 time window for the season.
#             - Use the 3D directional mask to locate one representative (y,x) anchor pixel
#               for this HB cell (idy, idx).
#             - Extract the sub-daily ERA5 time series at that pixel.
#             - For each region (North/East/South/West):
#                 • select sub-daily timestamps where region flag == 1
#                 • group those sub-daily values by day and compute a daily mean
#                 • write the daily mean into the corresponding region output array
#             - For “None”:
#                 • select timestamps where all 4 flags are 0
#                 • group by day, compute daily mean, and write into the None array
#
#        7) Save seasonal output NetCDF
#           - Create an xarray.Dataset with one (or two) variables per cyclone category:
#               Temperature:  Temperature_with_cyclone_*, Temperature_none
#               Wind:         U_with_cyclone_*, U_none, V_with_cyclone_*, V_none
#               Radiation:    STRD/STR/SSRD_with_cyclone_*, *_none
#           - Attach lat(y,x) and lon(y,x) as auxiliary coordinates.
#           - Add units + global metadata (year/season/months/regions/cell_ids).
#           - Write one file per (year, season) into output_dir.
#
# Key idea (same across all variables):
#   Daily means are not computed from all sub-daily data indiscriminately.
#   Instead, for each cyclone category, only the sub-daily times flagged by that
#   category are used to compute that category’s daily mean at each HB cell anchor pixel.
#   The output grids store values only where the HB cell anchor pixel is written;
#   all other grid points remain NaN.
# ============================================================


########################################################### MEAN TEMPERATURE - ERA5 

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
era5_root   = "/Volumes/WeatherData/Temperature_925"
output_dir  = "/Volumes/Theseus/Mean_Temperatures_925hPa"
csvpath = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"

# mask_file   = "/Volumes/Priam/Projections/EASE2_HB_3D_Mask.nc"
# era5_root   = "/Volumes/Priam/ERA5/Temperature_925"
# output_dir  = "/Volumes/Priam/Mean_Temperatures_925hPa"
# csvpath = "/Volumes/Priam/Cyclone_CSV_GridCells_ERA5"

years   = range(1979, 2024)


seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}

regions = ["North", "East", "South", "West"]

### SET UP REGRIDDER ###

# EASE DS has dims: y=720, x=720
ease_ds = xr.open_dataset(mask_file)  # includes ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
# This DS has lat/lon on a 2D grid of shape (720, 720)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open example era5 file
era5_example = xr.open_dataset(era5_root+"/ERA5_Temperature_925_3h_197901.nc")

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished Set-up -- Start loading CSVs')

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(csvpath+"/"+f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    csvlist.append( df.drop(columns=['year','month','day','hour','North_p_grad','South_p_grad','East_p_grad','South_p_grad']) )

del df
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished loading CSVs - ')

### MAIN ANALYSIS LOOP ###
for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA ###
        # Open ERA5 3-hourly files 
        era5_files = []
        for m in months:
            fname = f"ERA5_Temperature_925_3h_{year}{str(m).zfill(2)}.nc"
            era5_files.append(os.path.join(era5_root, fname))
        
        era5_3hr_ds = xr.open_mfdataset(era5_files, combine="by_coords")
       
        era5_3hr_ds["t"] = era5_3hr_ds["t"] - 273.15

        # Regrid onto the EASE grid
        # Shape -> (time, y=720, x=720)
        era5_ease_3hr = np.array(regridder(era5_3hr_ds)['t'])       
        
        ### PREP OUTPUTS ###
        # Keep the 3-hourly time dimension
        time_array_3hr = era5_3hr_ds.time.values
        
        # Create a daily time coordinate for the entire season by subsetting to just 0 UTC
        daily_time_array = era5_3hr_ds.isel({'time':(era5_3hr_ds.time.dt.hour == 0)})['time'].values
        
        # Prepare empty DataArrays for each region + "none"
        # dims: (time=Ndaily, y=720, x=720)
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array)
        
        region_data = [np.zeros((N_time_daily, N_y, N_x),dtype=np.float32)*np.nan for i in range(5)]
        
        # Keep track of ERA5 data’s min/max times for filtering the cyclone CSV
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter to relevant months + within ERA5 time range
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id)  .values          
            idy, idx = np.where((mask_2d == 0) & (np.concatenate((mask_2d[1:,:],mask_2d[:1,:]))==2))
            idy, idx = idy[0], idx[0]
            era5_at_cell = era5_ease_3hr[:,idy,idx]

            # For each region, subset times flagged = 1 for that region
            for ri, region in enumerate(regions):
                times_with = df_season.loc[df_season[region] == 1, "time"].unique()
                days_with = [str(tt)[5:10] for tt in times_with]
                days_with_unique = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                if len(times_with) == 0:
                    continue
                
                # Extract sub-daily (3 hours data) ERA5 temps for these times
                era5_at_time = era5_at_cell[np.in1d(time_array_3hr,times_with)]
                # era5_at_time = era5_at_cell.sel(time=times_with)
                
                # Group by daily (floor each time to midnight), then mean
                daily_with = pd.DataFrame({'var':era5_at_time,'time':days_with}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_with_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[ri][day_idx, idy, idx] = daily_with[ti]
            
            
            # "none": times with no region flagged
           
            times_none = df_season.loc[
                (df_season["North"] == 0)
                & (df_season["East"] == 0)
                & (df_season["South"] == 0)
                & (df_season["West"] == 0),
                "time"
            ]
            days_none = [str(tt)[5:10] for tt in times_none]
            days_none_unique = times_none.dt.floor('D').unique()
            
            if len(times_none) > 0:
                # Sub-daily (3hr data) data for times_none
                era5_none_time = era5_at_cell[np.in1d(time_array_3hr, np.unique(times_none))]
                
                # group by daily
                daily_none = pd.DataFrame({'var':era5_none_time,'time':days_none}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_none_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[-1][day_idx, idy, idx] = daily_none[ti]
        
        # Combine region DataArrays into a single Dataset
        
        ds_out = xr.Dataset(
            {
                "Temperature_with_cyclone_North": (
                    ("time", "y", "x"), region_data[0]
                ),
                "Temperature_with_cyclone_East": (
                    ("time", "y", "x"), region_data[1]
                ),
                "Temperature_with_cyclone_South": (
                    ("time", "y", "x"), region_data[2]
                ),
                "Temperature_with_cyclone_West": (
                    ("time", "y", "x"), region_data[3]
                ),
                "Temperature_none": (
                    ("time", "y", "x"), region_data[-1]
                ),
            },
            coords={
                "time": daily_time_array,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon as auxiliary (non-dimension) coordinates
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Add variable attributes
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "Celsius"
        
        # Add global metadata
        ds_out.attrs["description"] = (
            f"Daily mean ERA5 T on EASE grid for year={year}, season={season_name}. "
            "Dims: (time, y=720, x=720). "
            "Each region excludes sub-daily times not flagged. "
            "lat/lon are 2D auxiliary coordinates for the EASE grid."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        
        out_file = os.path.join(output_dir, f"temperature_mean_{year}_{season_name}_EASE_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- completed ' + str(year) + ' - ' + season_name)

  
        
  
    


#################################### MEAN WIND - ERA5 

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
era5_root   = "/Volumes/WeatherData/HorizontalWind_925"  
output_dir  = "/Volumes/Theseus/Mean_HorizontalWind"
csvpath     = "/Volumes/WeatherData/Cyclone_CSV_GridCells_ERA5"

# mask_file   = "/Volumes/Priam/Projections/EASE2_HB_3D_Mask.nc"
# era5_root   = "/Volumes/Priam/ERA5/HorizontalWind_925"
# output_dir  = "/Volumes/Priam/Mean_HorizontalWinds"
# csvpath    = "/Volumes/Priam/Cyclone_CSV_GridCells_ERA5"

years   = range(1979, 2024)

seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}

regions = ["North", "East", "South", "West"]

### SET UP REGRIDDER ###

# EASE DS has dims: y=720, x=720
ease_ds = xr.open_dataset(mask_file)  # includes ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
# This DS has lat/lon on a 2D grid of shape (720, 720)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open example era5 file
era5_example = xr.open_dataset(era5_root + "/ERA5_HorizontalWind_925_3h_197901.nc")

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print(' Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- Finished Set-up -- Start loading CSVs')

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(csvpath + "/" + f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    csvlist.append(
        df.drop(
            columns=['year', 'month', 'day', 'hour', 'North_p_grad', 'South_p_grad', 'East_p_grad', 'South_p_grad']
        )
    )

del df
print(' Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- Finished loading CSVs - ')

### MAIN ANALYSIS LOOP ###
for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA ###
        # Open ERA5 3-hourly files
        era5_files = []
        for m in months:
            fname = f"ERA5_HorizontalWind_925_3h_{year}{str(m).zfill(2)}.nc"
            era5_files.append(os.path.join(era5_root, fname))
        
        era5_3hr_ds = xr.open_mfdataset(era5_files, combine="by_coords")
        
        # NOTE: For temperature we subtracted 273.15, but here it's wind (u, v); not needed.
        # Keeping the line structure but commenting it out to avoid changing code flow:
        # era5_3hr_ds["u"] = era5_3hr_ds["u"] - 273.15
        
        # Regrid onto the EASE grid
        # Shape -> (time, y=720, x=720)
        era5_ease_3hr_u = np.array(regridder(era5_3hr_ds)['u'])
        era5_ease_3hr_v = np.array(regridder(era5_3hr_ds)['v'])
        
        ### PREP OUTPUTS ###
        # Keep the 3-hourly time dimension
        time_array_3hr = era5_3hr_ds.time.values
        
        # Create a daily time coordinate for the entire season by subsetting to just 0 UTC
        daily_time_array = era5_3hr_ds.isel({'time': (era5_3hr_ds.time.dt.hour == 0)})['time'].values
        
        # Prepare empty DataArrays for each region + "none"
        # dims: (time=Ndaily, y=720, x=720)
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array)
        
        region_data_u = [np.zeros((N_time_daily, N_y, N_x), dtype=np.float32) * np.nan for i in range(5)]
        region_data_v = [np.zeros((N_time_daily, N_y, N_x), dtype=np.float32) * np.nan for i in range(5)]
        
        # Keep track of ERA5 data’s min/max times for filtering the cyclone CSV
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter to relevant months + within ERA5 time range
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id).values          
            idy, idx = np.where((mask_2d == 0) & (np.concatenate((mask_2d[1:,:],mask_2d[:1,:]))==2))
            idy, idx = idy[0], idx[0]
            
            era5_at_cell_u = era5_ease_3hr_u[:, idy, idx]
            era5_at_cell_v = era5_ease_3hr_v[:, idy, idx]

            # For each region, subset times flagged = 1 for that region
            for ri, region in enumerate(regions):
                times_with = df_season.loc[df_season[region] == 1, "time"].unique()
                days_with = [str(tt)[5:10] for tt in times_with]
                days_with_unique = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                if len(times_with) == 0:
                    continue
                
                # Extract sub-daily (3 hours data) for u, v at these times
                era5_at_time_u = era5_at_cell_u[np.in1d(time_array_3hr, times_with)]
                era5_at_time_v = era5_at_cell_v[np.in1d(time_array_3hr, times_with)]
                
                # Group by daily (floor each time to midnight), then mean
                daily_with_u = pd.DataFrame({'var': era5_at_time_u, 'time': days_with}).groupby('time').mean()['var'].values
                daily_with_v = pd.DataFrame({'var': era5_at_time_v, 'time': days_with}).groupby('time').mean()['var'].values
                
                # Fill the region_data arrays for those days
                for ti, t_daily in enumerate(days_with_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data_u[ri][day_idx, idy, idx] = daily_with_u[ti]
                    region_data_v[ri][day_idx, idy, idx] = daily_with_v[ti]
            
            # "none": times with no region flagged
            times_none = df_season.loc[
                (df_season["North"] == 0)
                & (df_season["East"] == 0)
                & (df_season["South"] == 0)
                & (df_season["West"] == 0),
                "time"
            ]
            days_none = [str(tt)[5:10] for tt in times_none]
            days_none_unique = times_none.dt.floor('D').unique()
            
            if len(times_none) > 0:
                # Sub-daily (3hr data) data for times_none
                era5_none_time_u = era5_at_cell_u[np.in1d(time_array_3hr, np.unique(times_none))]
                era5_none_time_v = era5_at_cell_v[np.in1d(time_array_3hr, np.unique(times_none))]
                
                # group by daily
                daily_none_u = pd.DataFrame({'var': era5_none_time_u, 'time': days_none}).groupby('time').mean()['var'].values
                daily_none_v = pd.DataFrame({'var': era5_none_time_v, 'time': days_none}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_none_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data_u[-1][day_idx, idy, idx] = daily_none_u[ti]
                    region_data_v[-1][day_idx, idy, idx] = daily_none_v[ti]
        
        # Combine region DataArrays into a single Dataset
        ds_out = xr.Dataset(
            {
                "U_with_cyclone_North": (("time", "y", "x"), region_data_u[0]),
                "U_with_cyclone_East":  (("time", "y", "x"), region_data_u[1]),
                "U_with_cyclone_South": (("time", "y", "x"), region_data_u[2]),
                "U_with_cyclone_West":  (("time", "y", "x"), region_data_u[3]),
                "U_none":               (("time", "y", "x"), region_data_u[-1]),

                "V_with_cyclone_North": (("time", "y", "x"), region_data_v[0]),
                "V_with_cyclone_East":  (("time", "y", "x"), region_data_v[1]),
                "V_with_cyclone_South": (("time", "y", "x"), region_data_v[2]),
                "V_with_cyclone_West":  (("time", "y", "x"), region_data_v[3]),
                "V_none":               (("time", "y", "x"), region_data_v[-1]),
            },
            coords={
                "time": daily_time_array,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon as auxiliary (non-dimension) coordinates
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Add variable attributes
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "m s^-1"  
        
        # Add global metadata
        ds_out.attrs["description"] = (
            f"Daily mean ERA5 horizontal wind on EASE grid for year={year}, season={season_name}. "
            "Dims: (time, y=720, x=720). "
            "Each region excludes sub-daily times not flagged. "
            "lat/lon are 2D auxiliary coordinates for the EASE grid."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        out_file = os.path.join(output_dir, f"horizontalwind_mean_{year}_{season_name}_EASE_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print(' Elapsed time:', round(time.perf_counter() - start, 2),
              'seconds -- completed ' + str(year) + ' - ' + season_name)



############################# MEAN - STRD (LONG WAVE)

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
era5_root   = "/Volumes/WeatherData/Radiation_LW_Surface"
output_dir  = "/Volumes/Theseus/Mean_STRD(long_wave)"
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
ease_ds = xr.open_dataset(mask_file)  # includes ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
# This DS has lat/lon on a 2D grid of shape (720, 720)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open example ERA5 LW file
era5_example = xr.open_dataset(era5_root + "/ERA5_Radiation_LW_Surface_Hourly_197901.nc")

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished Set-up -- Start loading CSVs')

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(csvpath+"/"+f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    csvlist.append( df.drop(columns=['year','month','day','hour','North_p_grad','South_p_grad','East_p_grad','South_p_grad']) )

del df
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished loading CSVs - ')

### MAIN ANALYSIS LOOP ###
for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA ###
        # Open ERA5 hourly files 
        era5_files = []
        for m in months:
            fname = f"ERA5_Radiation_LW_Surface_Hourly_{year}{str(m).zfill(2)}.nc"
            era5_files.append(os.path.join(era5_root, fname))
        
        era5_3hr_ds = xr.open_mfdataset(era5_files, combine="by_coords")
       
        # Convert hourly accumulations (J m^-2) to hourly mean flux (W m^-2)
        era5_3hr_ds["strd"] = (era5_3hr_ds["strd"] / 3600.0)

        # Regrid onto the EASE grid
        # Shape -> (time, y=720, x=720)
        era5_ease_3hr = np.array(regridder(era5_3hr_ds)['strd'])       
        
        ### PREP OUTPUTS ###
        # Keep the hourly time dimension
        time_array_3hr = era5_3hr_ds.time.values
        
        # Create a daily time coordinate for the entire season by subsetting to just 0 UTC
        daily_time_array = era5_3hr_ds.isel({'time':(era5_3hr_ds.time.dt.hour == 0)})['time'].values
        
        # Prepare empty DataArrays for each region + "none"
        # dims: (time=Ndaily, y=720, x=720)
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array)
        
        region_data = [np.zeros((N_time_daily, N_y, N_x),dtype=np.float32)*np.nan for i in range(5)]
        
        # Keep track of ERA5 data’s min/max times for filtering the cyclone CSV
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter to relevant months + within ERA5 time range
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id)  .values          
            idy, idx = np.where((mask_2d == 0) & (np.concatenate((mask_2d[1:,:],mask_2d[:1,:]))==2))
            idy, idx = idy[0], idx[0]
            era5_at_cell = era5_ease_3hr[:,idy,idx]

            # For each region, subset times flagged = 1 for that region
            for ri, region in enumerate(regions):
                times_with = df_season.loc[df_season[region] == 1, "time"].unique()
                days_with = [str(tt)[5:10] for tt in times_with]
                days_with_unique = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                if len(times_with) == 0:
                    continue
                
                # Extract sub-daily (hourly) STRD for these times
                era5_at_time = era5_at_cell[np.in1d(time_array_3hr,times_with)]
                
                # Group by daily (floor each time to midnight), then mean
                daily_with = pd.DataFrame({'var':era5_at_time,'time':days_with}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_with_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[ri][day_idx, idy, idx] = daily_with[ti]
            
            
            # "none": times with no region flagged
           
            times_none = df_season.loc[
                (df_season["North"] == 0)
                & (df_season["East"] == 0)
                & (df_season["South"] == 0)
                & (df_season["West"] == 0),
                "time"
            ]
            days_none = [str(tt)[5:10] for tt in times_none]
            days_none_unique = times_none.dt.floor('D').unique()
            
            if len(times_none) > 0:
                # Sub-daily (hourly) data for times_none
                era5_none_time = era5_at_cell[np.in1d(time_array_3hr, np.unique(times_none))]
                
                # group by daily
                daily_none = pd.DataFrame({'var':era5_none_time,'time':days_none}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_none_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[-1][day_idx, idy, idx] = daily_none[ti]
        
        # Combine region DataArrays into a single Dataset
        
        ds_out = xr.Dataset(
            {
                "STRD_with_cyclone_North": (
                    ("time", "y", "x"), region_data[0]
                ),
                "STRD_with_cyclone_East": (
                    ("time", "y", "x"), region_data[1]
                ),
                "STRD_with_cyclone_South": (
                    ("time", "y", "x"), region_data[2]
                ),
                "STRD_with_cyclone_West": (
                    ("time", "y", "x"), region_data[3]
                ),
                "STRD_none": (
                    ("time", "y", "x"), region_data[-1]
                ),
            },
            coords={
                "time": daily_time_array,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon as auxiliary (non-dimension) coordinates
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Add variable attributes
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "W m-2"
        
        # Add global metadata
        ds_out.attrs["description"] = (
            f"Daily mean ERA5 STRD (LW down, W m-2) on EASE grid for year={year}, season={season_name}. "
            "Dims: (time, y=720, x=720). "
            "Each region excludes sub-daily times not flagged. "
            "lat/lon are 2D auxiliary coordinates for the EASE grid."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        
        out_file = os.path.join(output_dir, f"strd_mean_{year}_{season_name}_EASE_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- completed ' + str(year) + ' - ' + season_name)




############################# MEAN - STR (NET LONG WAVE)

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
era5_root   = "/Volumes/WeatherData/Radiation_LW_Surface"
output_dir  = "/Volumes/Theseus/Mean_STR(net_long_wave)"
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
ease_ds = xr.open_dataset(mask_file)  # includes ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
# This DS has lat/lon on a 2D grid of shape (720, 720)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open example ERA5 LW file
era5_example = xr.open_dataset(era5_root + "/ERA5_Radiation_LW_Surface_Hourly_197901.nc")

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished Set-up -- Start loading CSVs')

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(csvpath+"/"+f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    csvlist.append( df.drop(columns=['year','month','day','hour','North_p_grad','South_p_grad','East_p_grad','South_p_grad']) )

del df
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished loading CSVs - ')

### MAIN ANALYSIS LOOP ###
for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA ###
        # Open ERA5 hourly files 
        era5_files = []
        for m in months:
            fname = f"ERA5_Radiation_LW_Surface_Hourly_{year}{str(m).zfill(2)}.nc"
            era5_files.append(os.path.join(era5_root, fname))
        
        era5_3hr_ds = xr.open_mfdataset(era5_files, combine="by_coords")
       
        # Convert hourly accumulations (J m^-2) to hourly mean flux (W m^-2)
        era5_3hr_ds["str"] = (era5_3hr_ds["str"] / 3600.0)

        # Regrid onto the EASE grid
        # Shape -> (time, y=720, x=720)
        era5_ease_3hr = np.array(regridder(era5_3hr_ds)['str'])       
        
        ### PREP OUTPUTS ###
        # Keep the hourly time dimension
        time_array_3hr = era5_3hr_ds.time.values
        
        # Create a daily time coordinate for the entire season by subsetting to just 0 UTC
        daily_time_array = era5_3hr_ds.isel({'time':(era5_3hr_ds.time.dt.hour == 0)})['time'].values
        
        # Prepare empty DataArrays for each region + "none"
        # dims: (time=Ndaily, y=720, x=720)
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array)
        
        region_data = [np.zeros((N_time_daily, N_y, N_x),dtype=np.float32)*np.nan for i in range(5)]
        
        # Keep track of ERA5 data’s min/max times for filtering the cyclone CSV
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter to relevant months + within ERA5 time range
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id)  .values          
            idy, idx = np.where((mask_2d == 0) & (np.concatenate((mask_2d[1:,:],mask_2d[:1,:]))==2))
            idy, idx = idy[0], idx[0]
            era5_at_cell = era5_ease_3hr[:,idy,idx]

            # For each region, subset times flagged = 1 for that region
            for ri, region in enumerate(regions):
                times_with = df_season.loc[df_season[region] == 1, "time"].unique()
                days_with = [str(tt)[5:10] for tt in times_with]
                days_with_unique = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                if len(times_with) == 0:
                    continue
                
                # Extract sub-daily (hourly) STRD for these times
                era5_at_time = era5_at_cell[np.in1d(time_array_3hr,times_with)]
                
                # Group by daily (floor each time to midnight), then mean
                daily_with = pd.DataFrame({'var':era5_at_time,'time':days_with}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_with_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[ri][day_idx, idy, idx] = daily_with[ti]
            
            
            # "none": times with no region flagged
           
            times_none = df_season.loc[
                (df_season["North"] == 0)
                & (df_season["East"] == 0)
                & (df_season["South"] == 0)
                & (df_season["West"] == 0),
                "time"
            ]
            days_none = [str(tt)[5:10] for tt in times_none]
            days_none_unique = times_none.dt.floor('D').unique()
            
            if len(times_none) > 0:
                # Sub-daily (hourly) data for times_none
                era5_none_time = era5_at_cell[np.in1d(time_array_3hr, np.unique(times_none))]
                
                # group by daily
                daily_none = pd.DataFrame({'var':era5_none_time,'time':days_none}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_none_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[-1][day_idx, idy, idx] = daily_none[ti]
        
        # Combine region DataArrays into a single Dataset
        
        ds_out = xr.Dataset(
            {
                "STR_with_cyclone_North": (
                    ("time", "y", "x"), region_data[0]
                ),
                "STR_with_cyclone_East": (
                    ("time", "y", "x"), region_data[1]
                ),
                "STR_with_cyclone_South": (
                    ("time", "y", "x"), region_data[2]
                ),
                "STR_with_cyclone_West": (
                    ("time", "y", "x"), region_data[3]
                ),
                "STR_none": (
                    ("time", "y", "x"), region_data[-1]
                ),
            },
            coords={
                "time": daily_time_array,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon as auxiliary (non-dimension) coordinates
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Add variable attributes
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "W m-2"
        
        # Add global metadata
        ds_out.attrs["description"] = (
            f"Daily mean ERA5 STR (LW net, W m-2) on EASE grid for year={year}, season={season_name}. "
            "Dims: (time, y=720, x=720). "
            "Each region excludes sub-daily times not flagged. "
            "lat/lon are 2D auxiliary coordinates for the EASE grid."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        
        out_file = os.path.join(output_dir, f"str_mean_{year}_{season_name}_EASE_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- completed ' + str(year) + ' - ' + season_name)





############################# SSRD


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
era5_root   = "/Volumes/WeatherData/SSRD"
output_dir  = "/Volumes/Theseus/Mean_SSRD_short_wave"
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
ease_ds = xr.open_dataset(mask_file)  # includes ease_ds["lat"], ease_ds["lon"], ease_ds["mask"], etc.

# Prepare a target EASE grid for xESMF (bilinear interpolation)
# This DS has lat/lon on a 2D grid of shape (720, 720)
ds_out_grid = xr.Dataset(
    {
        "lat": (("y", "x"), ease_ds["lat"].values),
        "lon": (("y", "x"), ease_ds["lon"].values),
    }
)

# Open example SSRD file (yearly file)
era5_example = xr.open_dataset(era5_root + "/SSRD_3hr_1979.nc")

# Rename lat/lon to match XESMF expectations
ds_in_3hr = era5_example.rename({"latitude": "lat", "longitude": "lon"})

# Create the XESMF regridder (bilinear)
regridder = xe.Regridder(ds_in_3hr, ds_out_grid, "bilinear", reuse_weights=False)

del era5_example, ds_in_3hr
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished Set-up -- Start loading CSVs')

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    
    # skip land: only cells over the ocean
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    
    oceancells.append(cell_id)      
    
    df = pd.read_csv(csvpath+"/"+f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    # Combine date/time columns
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    
    csvlist.append( df.drop(columns=['year','month','day','hour','North_p_grad','South_p_grad','East_p_grad','South_p_grad']) )

del df
print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- Finished loading CSVs - ')

### MAIN ANALYSIS LOOP ###
for year in years:

    # ---- OPEN THE YEARLY SSRD FILE ONCE ----
    year_file = os.path.join(era5_root, f"SSRD_3hr_{year}.nc")
    era5_year_ds = xr.open_dataset(year_file)

    # Ensure lat/lon names match xESMF expectations if needed
    if "latitude" in era5_year_ds and "longitude" in era5_year_ds:
        era5_year_ds = era5_year_ds.rename({"latitude": "lat", "longitude": "lon"})

    for season_name, months in seasons.items():
        
        ### LOAD DATA (subset from the yearly file) ###
        era5_3hr_ds = era5_year_ds.sel(time=era5_year_ds.time.dt.month.isin(months))
        if era5_3hr_ds.sizes.get("time", 0) == 0:
            print(f"  NOTE: No data for {year} {season_name}; skipping.")
            continue
       
        # Convert accumulations (J m^-2) to mean flux (W m^-2)
        era5_3hr_ds["ssrd"] = (era5_3hr_ds["ssrd"] / 3600.0)

        # Regrid onto the EASE grid
        # Shape -> (time, y=720, x=720)
        era5_ease_3hr = np.array(regridder(era5_3hr_ds)['ssrd'])       
        
        ### PREP OUTPUTS ###
        # Keep the hourly time dimension
        time_array_3hr = era5_3hr_ds.time.values
        
        # Create a daily time coordinate for the entire season by subsetting to just 0 UTC
        daily_time_array = era5_3hr_ds.isel({'time':(era5_3hr_ds.time.dt.hour == 0)})['time'].values
        
        # Prepare empty DataArrays for each region + "none"
        # dims: (time=Ndaily, y=720, x=720)
        N_y = ease_ds.dims["y"]
        N_x = ease_ds.dims["x"]
        N_time_daily = len(daily_time_array)
        
        region_data = [np.zeros((N_time_daily, N_y, N_x),dtype=np.float32)*np.nan for i in range(5)]
        
        # Keep track of ERA5 data’s min/max times for filtering the cyclone CSV
        time_min = era5_3hr_ds.time.values[0]
        time_max = era5_3hr_ds.time.values[-1]
        
        ### LOOP THROUGH HB CELLS ###
        for i, cell_id in enumerate(oceancells):
            # Filter to relevant months + within ERA5 time range
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            
            # EASE2 mask for this hb_cell -> shape (y=720, x=720)
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id)  .values          
            idy, idx = np.where((mask_2d == 0) & (np.concatenate((mask_2d[1:,:],mask_2d[:1,:]))==2))
            idy, idx = idy[0], idx[0]
            era5_at_cell = era5_ease_3hr[:,idy,idx]

            # For each region, subset times flagged = 1 for that region
            for ri, region in enumerate(regions):
                times_with = df_season.loc[df_season[region] == 1, "time"].unique()
                days_with = [str(tt)[5:10] for tt in times_with]
                days_with_unique = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                if len(times_with) == 0:
                    continue
                
                # Extract sub-daily SSRD for these times
                era5_at_time = era5_at_cell[np.in1d(time_array_3hr,times_with)]
                
                # Group by daily (floor each time to midnight), then mean
                daily_with = pd.DataFrame({'var':era5_at_time,'time':days_with}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_with_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[ri][day_idx, idy, idx] = daily_with[ti]
            
            
            # "none": times with no region flagged
            times_none = df_season.loc[
                (df_season["North"] == 0)
                & (df_season["East"] == 0)
                & (df_season["South"] == 0)
                & (df_season["West"] == 0),
                "time"
            ]
            days_none = [str(tt)[5:10] for tt in times_none]
            days_none_unique = times_none.dt.floor('D').unique()
            
            if len(times_none) > 0:
                # Sub-daily data for times_none
                era5_none_time = era5_at_cell[np.in1d(time_array_3hr, np.unique(times_none))]
                
                # group by daily
                daily_none = pd.DataFrame({'var':era5_none_time,'time':days_none}).groupby('time').mean()['var'].values
                
                # Fill the region_data array for those days
                for ti, t_daily in enumerate(days_none_unique):
                    day_idx = np.where(daily_time_array == np.datetime64(t_daily))[0][0]
                    region_data[-1][day_idx, idy, idx] = daily_none[ti]
        
        # Combine region DataArrays into a single Dataset
        
        ds_out = xr.Dataset(
            {
                "SSRD_with_cyclone_North": (
                    ("time", "y", "x"), region_data[0]
                ),
                "SSRD_with_cyclone_East": (
                    ("time", "y", "x"), region_data[1]
                ),
                "SSRD_with_cyclone_South": (
                    ("time", "y", "x"), region_data[2]
                ),
                "SSRD_with_cyclone_West": (
                    ("time", "y", "x"), region_data[3]
                ),
                "SSRD_none": (
                    ("time", "y", "x"), region_data[-1]
                ),
            },
            coords={
                "time": daily_time_array,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon as auxiliary (non-dimension) coordinates
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Add variable attributes
        for var_name in ds_out.data_vars:
            ds_out[var_name].attrs["units"] = "W m-2"
        
        # Add global metadata
        ds_out.attrs["description"] = (
            f"Daily mean ERA5 SSRD (shortwave downward, W m-2) on EASE grid for year={year}, season={season_name}. "
            "Dims: (time, y=720, x=720). "
            "Each region excludes sub-daily times not flagged. "
            "lat/lon are 2D auxiliary coordinates for the EASE grid."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        
        out_file = os.path.join(output_dir, f"ssrd_mean_{year}_{season_name}_EASE_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print(' Elapsed time:',round(time.perf_counter()-start,2),'seconds -- completed ' + str(year) + ' - ' + season_name)





