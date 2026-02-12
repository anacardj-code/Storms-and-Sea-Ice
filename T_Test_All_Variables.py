#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 15:49:32 2025

@author: anacardosodejesus
"""




# =====================================================================================
# T-TEST applies to ERA5, NSIDC, PIOMAS
# -------------------------------------------------------------------------------------
# Goal (common to all scripts below):
#   For each season (JanApr, MayJunJul, NovDec), aggregate daily (or daily-difference)
#   fields from 1979–2023, compute the seasonal mean for each cyclone group, and run a
#   two-sample t-test (unequal variance) comparing:
#       NONE (no cyclone flagged)  vs  each cyclone-position group (North/South/East/West).
#
# Core workflow (same structure in every script):
#   1) Define input/output paths and create output_dir.
#   2) Define helper functions:
#        - perform_t_test(): drops NaNs, checks sample size, runs ttest_ind(equal_var=False),
#          returns (t-stat, p-value, meanA, meanB).
#        - ttest_p_only(): wrapper that returns only p-value (used with xr.apply_ufunc).
#   3) For each season:
#        a) Loop through years (1979..2023), open the per-year NetCDF, and collect DataArrays
#           for NONE and each cyclone region (they all have a 'time' dimension).
#        b) Concatenate across all years along 'time' => one long time series per group.
#        c) Compute mean over time => seasonal climatological mean per group.
#        d) Compute p-values gridcell-by-gridcell using xr.apply_ufunc(ttest_p_only),
#           broadcasting over (y,x) or (lat,lon) while treating 'time' as the core dimension.
#        e) Save one seasonal NetCDF containing:
#            - mean_* fields for NONE and cyclone groups
#            - p_* fields for NONE vs each cyclone group
#
# What differs between datasets (ERA5 vs NSIDC vs PIOMAS):
#   - Input file naming and directory:
#       • ERA5 sea-ice/atmos outputs: e.g., SIC_DIFF_{year}_{season}_Reprojected.nc,
#         temperature_mean_{year}_{season}_EASE_Reprojected.nc, etc.
#       • NSIDC SIC outputs: e.g., SIC_DIFF_{year}_{season}_NSIDC.nc
#       • PIOMAS outputs: PIOMAS_ALL_VAR_{year}_{season}_Reprojected.nc
#   - Variable names inside files:
#       • ERA5 and NSIDC SICDIFF use the same group logic (NONE + cyclone_N/E/S/W), but
#         the exact variable names may differ slightly by prefix/suffix.
#       • PIOMAS can include multiple variables (SICdiff, Thickdiff, Adv, Conv,
#         Thermo, u_motion, v_motion), each stored as {var}_{group}.
#   - Interpretation (important for your write-up):
#       • ERA5 and NSIDC sections are highly comparable because they both represent
#         SIC tendency/difference fields on the same cyclone-group logic; the analysis is
#         identical, only the data source and filenames differ.
#       • PIOMAS follows the same statistical pipeline, but it can be repeated for any
#         PIOMAS-derived variable family (including dynamic/thermo terms and ice motion).
#
# Outputs (common convention):
#   One NetCDF per season containing seasonal means and Welch t-test p-values:
#     - means: mean_none, mean_north/east/south/west (or mean_{var}_{group} for PIOMAS)
#     - pvals: p_none_* (or p_{var}_none_vs_{group})
# =====================================================================================





################################## NSIDC 

import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

#input_dir = "/Volumes/Theseus/SeaIce_NSIDC_SICDIFF"
input_dir = "/Volumes/Theseus/SeaIce_NSIDC_SICDIFF"

output_dir = "/Volumes/Theseus/T_TEST_SICDIFF_NSIDC"
os.makedirs(output_dir, exist_ok=True)

# This function performs the t-test on two one-dimensional arrays,
# returning the t-statistic, p-value, and the means of each group
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

# Helper function to extract only the p-value from the t-test
def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

seasons = ["JanApr", "MayJunJul", "NovDec"]

years = range(1979, 2024)  

# Process one season at a time
for season in seasons:
    print(f"Aggregating data for season: {season}")
    
    # Initialize lists to hold the DataArrays for each variable across all years
    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []
    
    # Loop over all years and load the corresponding files
    for year in years:
        # Construct the filename using the updated naming pattern
        nc_file = f"SIC_DIFF_{year}_{season}_NSIDC.nc"
        path = os.path.join(input_dir, nc_file)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)
        
        # Append the DataArrays (with the 'time' dimension) to the lists
        list_none.append(ds["SICdiff_none"])
        list_north.append(ds["SICdiff_with_cyclone_North"])
        list_south.append(ds["SICdiff_with_cyclone_South"])
        list_east.append(ds["SICdiff_with_cyclone_East"])
        list_west.append(ds["SICdiff_with_cyclone_West"])
    
    # Concatenate all years along the 'time' dimension
    da_none  = xr.concat(list_none, dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east, dim="time")
    da_west  = xr.concat(list_west, dim="time")
    
    # Compute the mean for each variable over the combined time dimension
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")
    
    # Compute the t-test p-values using xr.apply_ufunc
    p_none_north = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_south = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_east = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_west = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    # Create a dataset that holds the computed means and p-values
    ds_out = xr.Dataset(
        {
            "mean_none":  mean_none,
            "mean_north": mean_north,
            "mean_south": mean_south,
            "mean_east":  mean_east,
            "mean_west":  mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )
    
    out_file = os.path.join(output_dir, f"TT_SIC_DIFF_NSIDC_MEAN_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")




######################################### SEA ICE FROM ERA5

import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

input_dir = "/Volumes/Theseus/SeaIce_ERA5_SICDIFF"
output_dir = "/Volumes/Theseus/T_TEST_SICDIFF_ERA5"
os.makedirs(output_dir, exist_ok=True)

# This function performs the t-test on two one-dimensional arrays,
# returning the t-statistic, p-value, and the means of each group
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

# Helper function to extract only the p-value from the t-test
def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# Define the seasons and years to process
seasons = ["JanApr", "MayJunJul", "NovDec"]
years = range(1979, 2024)  

# Process one season at a time.
for season in seasons:
    print(f"Aggregating data for season: {season}")
    
    # Initialize lists to hold the DataArrays for each variable across all years
    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []
    
    # Loop over all years and load the corresponding files
    for year in years:
        # Construct the filename using the updated naming pattern
        nc_file = f"SIC_DIFF_{year}_{season}_Reprojected.nc"
        path = os.path.join(input_dir, nc_file)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)
        
        # Append the DataArrays (with the 'time' dimension) to the lists
        list_none.append(ds["SICdiff_none"])
        list_north.append(ds["SICdiff_with_cyclone_North"])
        list_south.append(ds["SICdiff_with_cyclone_South"])
        list_east.append(ds["SICdiff_with_cyclone_East"])
        list_west.append(ds["SICdiff_with_cyclone_West"])
    
    # Concatenate all years along the 'time' dimension
    da_none  = xr.concat(list_none, dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east, dim="time")
    da_west  = xr.concat(list_west, dim="time")
    
    # Compute the mean for each variable over the combined time dimension
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")
    
    # Compute the t-test p-values using xr.apply_ufunc
    p_none_north = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_south = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_east = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_west = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    # Create a dataset that holds the computed means and p-values
    ds_out = xr.Dataset(
        {
            "mean_none":  mean_none,
            "mean_north": mean_north,
            "mean_south": mean_south,
            "mean_east":  mean_east,
            "mean_west":  mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )
    
    out_file = os.path.join(output_dir, f"T_TEST_SIC_DIFF_ERA5_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")






##################################################### TEMPERATURE
import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

input_dir = "/Volumes/Theseus/Mean_Temperatures_925hPa"
output_dir = "/Volumes/Theseus/T_TEST_Temperature"
os.makedirs(output_dir, exist_ok=True)

# This function performs the t-test on two one-dimensional arrays,
# returning the t-statistic, p-value, and the means of each group.
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

# Helper function to extract only the p-value from the t-test
def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# Define the seasons and years to process
seasons = ["JanApr", "MayJunJul", "NovDec"]
years = range(1979, 2024)  # Includes years 1979 up to 2023

# Process one season at a time.
for season in seasons:
    print(f"Aggregating data for season: {season}")
    
    # Lists to collect the DataArrays for each temperature variable across all years
    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []
    
    # Loop over all years and load the corresponding files
    for year in years:
        nc_file = f"temperature_mean_{year}_{season}_EASE_Reprojected.nc"
        path = os.path.join(input_dir, nc_file)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)
        
        # Append the DataArrays (which have a 'time' dimension) to the lists
        list_none.append(ds["Temperature_none"])
        list_north.append(ds["Temperature_with_cyclone_North"])
        list_south.append(ds["Temperature_with_cyclone_South"])
        list_east.append(ds["Temperature_with_cyclone_East"])
        list_west.append(ds["Temperature_with_cyclone_West"])
    
    # Concatenate all years along the 'time' dimension
    da_none  = xr.concat(list_none, dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east,  dim="time")
    da_west  = xr.concat(list_west,  dim="time")
    
    # Compute the mean for each variable over the combined time dimension
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")
    
    # Compute the t-test p-values using xr.apply_ufunc
    p_none_north = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_south = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_east = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    p_none_west = xr.apply_ufunc(
        ttest_p_only,
        da_none,
        da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    
    # Create a dataset that holds the computed means and p-values
    ds_out = xr.Dataset(
        {
            "mean_none":  mean_none,
            "mean_north": mean_north,
            "mean_south": mean_south,
            "mean_east":  mean_east,
            "mean_west":  mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )
    
    out_file = os.path.join(output_dir, f"TT_Temperature_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")




##################################### HORIZONTAL WIND


import os
import xarray as xr
import numpy as np
from scipy.stats import ttest_ind

input_dir = "/Volumes/Theseus/Mean_HorizontalWind"
output_dir = "/Volumes/Theseus/T_TEST_Horizontal_Wind"


# This function performs the t-test on two one-dimensional arrays,
# returning the t-statistic, p-value, and the means of each group.
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

# Helper function to extract only the p-value from the t-test.
def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# Define the seasons and years to process.
seasons = ["JanApr", "MayJunJul", "NovDec"]
years = range(1979, 2024)  # Includes years 1979 up to 2023

# Process one season at a time.
for season in seasons:
    print(f"Aggregating data for season: {season}")

    # Lists for U variables:
    list_U_none  = []
    list_U_north = []
    list_U_south = []
    list_U_east  = []
    list_U_west  = []
    # Lists for V variables:
    list_V_none  = []
    list_V_north = []
    list_V_south = []
    list_V_east  = []
    list_V_west  = []

    # Loop over all years and load the corresponding files.
    for year in years:
        nc_file = f"horizontalwind_mean_{year}_{season}_EASE_Reprojected.nc"
        path = os.path.join(input_dir, nc_file)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)
        
        # Append U variables.
        list_U_none.append(ds["U_none"])
        list_U_north.append(ds["U_with_cyclone_North"])
        list_U_south.append(ds["U_with_cyclone_South"])
        list_U_east.append(ds["U_with_cyclone_East"])
        list_U_west.append(ds["U_with_cyclone_West"])
        # Append V variables.
        list_V_none.append(ds["V_none"])
        list_V_north.append(ds["V_with_cyclone_North"])
        list_V_south.append(ds["V_with_cyclone_South"])
        list_V_east.append(ds["V_with_cyclone_East"])
        list_V_west.append(ds["V_with_cyclone_West"])
    
    # Concatenate all years along the 'time' dimension.
    da_U_none  = xr.concat(list_U_none, dim="time")
    da_U_north = xr.concat(list_U_north, dim="time")
    da_U_south = xr.concat(list_U_south, dim="time")
    da_U_east  = xr.concat(list_U_east, dim="time")
    da_U_west  = xr.concat(list_U_west, dim="time")

    da_V_none  = xr.concat(list_V_none, dim="time")
    da_V_north = xr.concat(list_V_north, dim="time")
    da_V_south = xr.concat(list_V_south, dim="time")
    da_V_east  = xr.concat(list_V_east, dim="time")
    da_V_west  = xr.concat(list_V_west, dim="time")

    # Compute the mean for each variable over the combined time dimension.
    mean_U_none  = da_U_none.mean(dim="time")
    mean_U_north = da_U_north.mean(dim="time")
    mean_U_south = da_U_south.mean(dim="time")
    mean_U_east  = da_U_east.mean(dim="time")
    mean_U_west  = da_U_west.mean(dim="time")

    mean_V_none  = da_V_none.mean(dim="time")
    mean_V_north = da_V_north.mean(dim="time")
    mean_V_south = da_V_south.mean(dim="time")
    mean_V_east  = da_V_east.mean(dim="time")
    mean_V_west  = da_V_west.mean(dim="time")

    # Compute the t-test p-values using xr.apply_ufunc.
    p_U_none_north = xr.apply_ufunc(
        ttest_p_only,
        da_U_none,
        da_U_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_U_none_south = xr.apply_ufunc(
        ttest_p_only,
        da_U_none,
        da_U_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_U_none_east = xr.apply_ufunc(
        ttest_p_only,
        da_U_none,
        da_U_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_U_none_west = xr.apply_ufunc(
        ttest_p_only,
        da_U_none,
        da_U_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    p_V_none_north = xr.apply_ufunc(
        ttest_p_only,
        da_V_none,
        da_V_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_V_none_south = xr.apply_ufunc(
        ttest_p_only,
        da_V_none,
        da_V_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_V_none_east = xr.apply_ufunc(
        ttest_p_only,
        da_V_none,
        da_V_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    p_V_none_west = xr.apply_ufunc(
        ttest_p_only,
        da_V_none,
        da_V_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    # Create a dataset that holds the computed means and p-values for both U and V variables.
    ds_out = xr.Dataset(
        {
            # U variables
            "mean_U_none":  mean_U_none,
            "mean_U_north": mean_U_north,
            "mean_U_south": mean_U_south,
            "mean_U_east":  mean_U_east,
            "mean_U_west":  mean_U_west,
            "p_U_none_north": p_U_none_north,
            "p_U_none_south": p_U_none_south,
            "p_U_none_east":  p_U_none_east,
            "p_U_none_west":  p_U_none_west,
            # V variables
            "mean_V_none":  mean_V_none,
            "mean_V_north": mean_V_north,
            "mean_V_south": mean_V_south,
            "mean_V_east":  mean_V_east,
            "mean_V_west":  mean_V_west,
            "p_V_none_north": p_V_none_north,
            "p_V_none_south": p_V_none_south,
            "p_V_none_east":  p_V_none_east,
            "p_V_none_west":  p_V_none_west,
        }
    )

    out_file = os.path.join(output_dir, f"T_TEST_HorizontalWind_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")




############################# STRD (LONG WAVE)



import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

# ===== PATHS =====
input_dir  = "/Volumes/Theseus/Mean_STRD(long_wave)"
output_dir = "/Volumes/Theseus/T_TEST_STRD(LONG_WAVE)"


# ===== VARIABLES (from your STRD generation script) =====
V_NONE  = "STRD_none"
V_NORTH = "STRD_with_cyclone_North"
V_SOUTH = "STRD_with_cyclone_South"
V_EAST  = "STRD_with_cyclone_East"
V_WEST  = "STRD_with_cyclone_West"

# ===== T-test helpers (same structure as your temperature code) =====
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# ===== SEASONS / YEARS =====
seasons = ["JanApr", "MayJunJul", "NovDec"]
years   = range(1979, 2024)  # 1979..2023

for season in seasons:
    print(f"Aggregating STRD for season: {season}")

    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []

    # ----- Load all years for this season -----
    for year in years:
        fname = f"strd_mean_{year}_{season}_EASE_Reprojected.nc"
        path  = os.path.join(input_dir, fname)
        print(f"  Loading {path} ...")

        ds = xr.open_dataset(path)

        # Collect DataArrays (each has a 'time' dimension)
        list_none.append(ds[V_NONE])
        list_north.append(ds[V_NORTH])
        list_south.append(ds[V_SOUTH])
        list_east.append(ds[V_EAST])
        list_west.append(ds[V_WEST])

    # ----- Concatenate along time -----
    da_none  = xr.concat(list_none,  dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east,  dim="time")
    da_west  = xr.concat(list_west,  dim="time")

    # ----- Seasonal means (over combined time) -----
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")

    # ----- T-test p-values vs NONE -----
    # Using xr.apply_ufunc so it broadcasts across (y,x)
    p_none_north = xr.apply_ufunc(
        ttest_p_only, da_none, da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_south = xr.apply_ufunc(
        ttest_p_only, da_none, da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_east = xr.apply_ufunc(
        ttest_p_only, da_none, da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_west = xr.apply_ufunc(
        ttest_p_only, da_none, da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )

    # ----- Output dataset -----
    ds_out = xr.Dataset(
        {
            "mean_none":   mean_none,
            "mean_north":  mean_north,
            "mean_south":  mean_south,
            "mean_east":   mean_east,
            "mean_west":   mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )

    # Set attrs (units etc.)
    for v in ["mean_none","mean_north","mean_south","mean_east","mean_west"]:
        ds_out[v].attrs["units"] = "W m-2"
        ds_out[v].attrs["long_name"] = "Seasonal mean longwave down (STRD)"
    for v in ["p_none_north","p_none_south","p_none_east","p_none_west"]:
        ds_out[v].attrs["description"] = "Two-sample Welch t-test p-value vs NONE case (over time at each grid cell)"

    ds_out.attrs["description"] = (
        f"Seasonal STRD means and t-test p-values (NONE vs regional cyclone) for {season}; "
        "inputs: strd_mean_{year}_{season}_EASE_Reprojected.nc, years 1979–2023. "
        "Units for means: W m-2."
    )

    # Save
    out_file = os.path.join(output_dir, f"TT_STRD_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")



############################# STR (NET LONG WAVE)

import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

# ===== PATHS =====
input_dir  = "/Volumes/Theseus/Mean_STR(net_long_wave)"
output_dir = "/Volumes/Theseus/T_TEST_STR(NET_LONG_WAVE)"
os.makedirs(output_dir, exist_ok=True)

# ===== VARIABLES (from your STR generation script) =====
V_NONE  = "STR_none"
V_NORTH = "STR_with_cyclone_North"
V_SOUTH = "STR_with_cyclone_South"
V_EAST  = "STR_with_cyclone_East"
V_WEST  = "STR_with_cyclone_West"

# ===== T-test helpers (same structure as your temperature code) =====
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# ===== SEASONS / YEARS =====
seasons = ["JanApr", "MayJunJul", "NovDec"]
years   = range(1979, 2024)  # 1979..2023

for season in seasons:
    print(f"Aggregating STR (net longwave) for season: {season}")

    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []

    # ----- Load all years for this season -----
    for year in years:
        fname = f"str_mean_{year}_{season}_EASE_Reprojected.nc"
        path  = os.path.join(input_dir, fname)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)

        # Collect DataArrays (each has a 'time' dimension)
        list_none.append(ds[V_NONE])
        list_north.append(ds[V_NORTH])
        list_south.append(ds[V_SOUTH])
        list_east.append(ds[V_EAST])
        list_west.append(ds[V_WEST])

    # ----- Concatenate along time -----
    da_none  = xr.concat(list_none,  dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east,  dim="time")
    da_west  = xr.concat(list_west,  dim="time")

    # ----- Seasonal means (over combined time) -----
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")

    # ----- T-test p-values vs NONE -----
    p_none_north = xr.apply_ufunc(
        ttest_p_only, da_none, da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_south = xr.apply_ufunc(
        ttest_p_only, da_none, da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_east = xr.apply_ufunc(
        ttest_p_only, da_none, da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_west = xr.apply_ufunc(
        ttest_p_only, da_none, da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )

    # ----- Output dataset -----
    ds_out = xr.Dataset(
        {
            "mean_none":   mean_none,
            "mean_north":  mean_north,
            "mean_south":  mean_south,
            "mean_east":   mean_east,
            "mean_west":   mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )

    # Set attrs (units etc.)
    for v in ["mean_none","mean_north","mean_south","mean_east","mean_west"]:
        ds_out[v].attrs["units"] = "W m-2"
        ds_out[v].attrs["long_name"] = "Seasonal mean net longwave (STR)"
    for v in ["p_none_north","p_none_south","p_none_east","p_none_west"]:
        ds_out[v].attrs["description"] = "Two-sample Welch t-test p-value vs NONE case (over time at each grid cell)"

    ds_out.attrs["description"] = (
        f"Seasonal STR (net longwave) means and t-test p-values (NONE vs regional cyclone) for {season}; "
        "inputs: str_mean_{year}_{season}_EASE_Reprojected.nc, years 1979–2023. "
        "Units for means: W m-2."
    )

    # Save
    out_file = os.path.join(output_dir, f"TT_STR_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")




################## SSRD

import xarray as xr
import numpy as np
import os
from scipy.stats import ttest_ind

# ===== PATHS =====
input_dir  = "/Volumes/Theseus/Mean_SSRD_short_wave"
output_dir = "/Volumes/Theseus/T_TEST_SSRD(SHORT_WAVE)"

# ===== VARIABLES (from your SSRD generation script) =====
V_NONE  = "SSRD_none"
V_NORTH = "SSRD_with_cyclone_North"
V_SOUTH = "SSRD_with_cyclone_South"
V_EAST  = "SSRD_with_cyclone_East"
V_WEST  = "SSRD_with_cyclone_West"

# ===== T-test helpers (same structure as your code) =====
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# ===== SEASONS / YEARS =====
seasons = ["JanApr", "MayJunJul", "NovDec"]
years   = range(1979, 2024)  # 1979..2023

os.makedirs(output_dir, exist_ok=True)

for season in seasons:
    print(f"Aggregating SSRD for season: {season}")

    list_none  = []
    list_north = []
    list_south = []
    list_east  = []
    list_west  = []

    # ----- Load all years for this season -----
    for year in years:
        fname = f"ssrd_mean_{year}_{season}_EASE_Reprojected.nc"
        path  = os.path.join(input_dir, fname)
        print(f"  Loading {path} ...")

        ds = xr.open_dataset(path)

        # Collect DataArrays (each has a 'time' dimension)
        list_none.append(ds[V_NONE])
        list_north.append(ds[V_NORTH])
        list_south.append(ds[V_SOUTH])
        list_east.append(ds[V_EAST])
        list_west.append(ds[V_WEST])

    # ----- Concatenate along time -----
    da_none  = xr.concat(list_none,  dim="time")
    da_north = xr.concat(list_north, dim="time")
    da_south = xr.concat(list_south, dim="time")
    da_east  = xr.concat(list_east,  dim="time")
    da_west  = xr.concat(list_west,  dim="time")

    # ----- Seasonal means (over combined time) -----
    mean_none  = da_none.mean(dim="time")
    mean_north = da_north.mean(dim="time")
    mean_south = da_south.mean(dim="time")
    mean_east  = da_east.mean(dim="time")
    mean_west  = da_west.mean(dim="time")

    # ----- T-test p-values vs NONE -----
    p_none_north = xr.apply_ufunc(
        ttest_p_only, da_none, da_north,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_south = xr.apply_ufunc(
        ttest_p_only, da_none, da_south,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_east = xr.apply_ufunc(
        ttest_p_only, da_none, da_east,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )
    p_none_west = xr.apply_ufunc(
        ttest_p_only, da_none, da_west,
        input_core_dims=[["time"], ["time"]],
        vectorize=True, dask="parallelized",
        output_dtypes=[float],
    )

    # ----- Output dataset -----
    ds_out = xr.Dataset(
        {
            "mean_none":    mean_none,
            "mean_north":   mean_north,
            "mean_south":   mean_south,
            "mean_east":    mean_east,
            "mean_west":    mean_west,
            "p_none_north": p_none_north,
            "p_none_south": p_none_south,
            "p_none_east":  p_none_east,
            "p_none_west":  p_none_west,
        }
    )

    # Set attrs (units etc.)
    for v in ["mean_none","mean_north","mean_south","mean_east","mean_west"]:
        ds_out[v].attrs["units"] = "W m-2"
        ds_out[v].attrs["long_name"] = "Seasonal mean shortwave down (SSRD)"
    for v in ["p_none_north","p_none_south","p_none_east","p_none_west"]:
        ds_out[v].attrs["description"] = "Two-sample Welch t-test p-value vs NONE case (over time at each grid cell)"

    ds_out.attrs["description"] = (
        f"Seasonal SSRD means and t-test p-values (NONE vs regional cyclone) for {season}; "
        "inputs: ssrd_mean_{year}_{season}_EASE_Reprojected.nc, years 1979–2023. "
        "Units for means: W m-2."
    )

    # Save
    out_file = os.path.join(output_dir, f"TT_SSRD_{season}.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")




############################ PIOMAS - ALL VARIABLES


import os
import xarray as xr
import numpy as np
from scipy.stats import ttest_ind

# Define input and output directories for PIOMAS variables
input_dir = "/Volumes/Theseus/PIOMAS_EASEGrid"
output_dir = "/Volumes/Theseus/T_TEST_PIOMAS"
os.makedirs(output_dir, exist_ok=True)

# This function performs the t-test on two 1D arrays,
# returning the t-statistic, p-value, and the means of each group.
def perform_t_test(a, b):
    a_clean = a[~np.isnan(a)]
    b_clean = b[~np.isnan(b)]
    if len(a_clean) < 2 or len(b_clean) < 2:
        return np.nan, np.nan, np.nan, np.nan
    stat, p = ttest_ind(a_clean, b_clean, equal_var=False)
    mean_a = np.mean(a_clean)
    mean_b = np.mean(b_clean)
    return stat, p, mean_a, mean_b

# Helper function to extract only the p-value from the t-test.
def ttest_p_only(x, y):
    _, p, _, _ = perform_t_test(x, y)
    return p

# Define the seasons and years to process.
seasons = ["JanApr", "MayJunJul", "NovDec"]
years = range(1979, 2024)

# Define variable types and region labels.
# For each variable type we expect variables of the form:
#   {var}_{group} where group is one of: "none", "cyclone_North", "cyclone_East", "cyclone_South", "cyclone_West"





#variable_types = ["SICdiff", "Thickdiff"]


#variable_types = ["Adv", "Conv", "Thermo"]


variable_types = ["u_motion", "v_motion"]



regions = ["none", "cyclone_West", "cyclone_East", "cyclone_North", "cyclone_South"]

# Process one season at a time.
for season in seasons:
    print(f"Aggregating data for season: {season}")
    
    # Initialize a dictionary to store lists for each variable type and region.
    # Structure: data_dict[var_type][region] = list of DataArrays (from different years)
    data_dict = {var: {reg: [] for reg in regions} for var in variable_types}
    
    # Loop over all years and load the corresponding files.
    for year in years:
        nc_file = f"PIOMAS_ALL_VAR_{year}_{season}_Reprojected.nc"
        path = os.path.join(input_dir, nc_file)
        print(f"  Loading {path} ...")
        ds = xr.open_dataset(path)
        # For each variable type and region, append the DataArray if it exists.
        for var in variable_types:
            for reg in regions:
                var_name = f"{var}_{reg}"
                if var_name in ds:
                    data_dict[var][reg].append(ds[var_name])
    
    # Concatenate the DataArrays along the "time" dimension for each variable and region.
    concatenated = {var: {} for var in variable_types}
    for var in variable_types:
        for reg in regions:
            if data_dict[var][reg]:
                concatenated[var][reg] = xr.concat(data_dict[var][reg], dim="time")
            else:
                concatenated[var][reg] = None
    
    # Create dictionaries to store means and t-test p-values for each variable type.
    means = {}
    p_values = {}
    for var in variable_types:
        means[var] = {}
        p_values[var] = {}
        # Use the "none" group as reference.
        da_none = concatenated[var]["none"]
        means[var]["none"] = da_none.mean(dim="time")
        for reg in regions:
            if reg == "none":
                continue
            da_reg = concatenated[var][reg]
            means[var][reg] = da_reg.mean(dim="time")
            # Compute the t-test p-value comparing "none" vs. this cyclone group.
            p_val = xr.apply_ufunc(
                ttest_p_only,
                da_none,
                da_reg,
                input_core_dims=[["time"], ["time"]],
                vectorize=True,
                dask="parallelized",
                output_dtypes=[float],
            )
            p_values[var][reg] = p_val
    
    # Build an output dataset containing the means and p-values for each variable type.
    ds_out = xr.Dataset()
    for var in variable_types:
        ds_out[f"mean_{var}_none"] = means[var]["none"]
        for reg in regions:
            if reg == "none":
                continue
            ds_out[f"mean_{var}_{reg}"] = means[var][reg]
            ds_out[f"p_{var}_none_vs_{reg}"] = p_values[var][reg]
    
    out_file = os.path.join(output_dir, f"T_TEST_PIOMAS_{season}_UV_MOTION.nc")
    ds_out.to_netcdf(out_file)
    print(f"[Saved aggregated NetCDF for season {season} => {out_file}]")






