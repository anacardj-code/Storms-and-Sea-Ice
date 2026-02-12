#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 14:26:59 2025

@author: cardoso
"""


# ============================================================
# PIOMAS 
# ------------------------------------------------------------
# Purpose:
#   For each year and season, compute multiple PIOMAS sea-ice variables on the
#   EASE2 N0 25 km grid (Hudson Bay domain), including:
#     - SIC tendency (SICdiff = tomorrow minus today)
#     - Effective thickness change (Thickdiff / dHeff)
#     - Ice-motion components (u, v) on the EASE2 grid (rotated to Earth coords)
#     - Motion-derived terms from thickness:
#         • Advection
#         • Convergence  (= −H * divergence(u,v))
#         • Thermodynamic growth/residual  (= dHeff − adv − conv)
#   Then split (“route”) each variable into separate arrays according to cyclone
#   position flags (North/East/South/West/None) for each Hudson Bay grid cell.
#
# Inputs:
#   1) EASE2 Hudson Bay 3D mask:
#        - mask_file = EASE2_HB_3D_Mask.nc
#        - provides:
#            lat(y,x), lon(y,x)                 : 2D coordinates on EASE2 grid
#            landseamask(hb_grid_cells)         : ocean/land flag for HB cells (1=ocean)
#            mask(hb_cells,y,x)                 : directional mask per HB cell (0/1/2/3/4)
#
#   2) PIOMAS binary daily fields (native PIOMAS grid 120×360):
#        - SIC:        aiday.H{year}        → (365,120,360)
#        - Thickness:  hiday.H{year}        → (365,120,360)
#        - Motion:     uiday.H{year}        → (365,2,120,360)  [two components]
#      NOTE: This script assumes 365 days (non-leap years), matching your “NO_FEB_29” workflow.
#
#   3) PIOMAS grid definition files (needed for xESMF):
#        - piomas_grid.dat                  : lon/lat for scalar fields (2×120×360)
#        - piomas_grid_vector.dat.pop       : lon/lat + rotation info for vectors (7×120×360)
#
#   4) Cyclone CSVs for PIOMAS (one per HB cell):
#        - Cyclone_hbCell_{cell_id}_FILLED.csv
#        - provides cyclone flags: North/East/South/West (0/1)
#        - time is reconstructed from (year, doy, hour) into a datetime column “time”
#
# Outputs:
#   - One NetCDF per (year, season) containing cyclone-conditioned arrays for ALL variables:
#       PIOMAS_ALL_VAR_{year}_{season_name}_Reprojected.nc
#     with dims (time, y=720, x=720) and 2D lat/lon attached.
#
# High-level workflow:
#   A) Timer + imports
#      - Start a stopwatch with time.perf_counter().
#      - Import xESMF for interpolation and MetPy for advection/divergence calculations.
#      - Import your custom rotation helper (CycloneModule_13_2.rotateCoordsAroundOrigin).
#
#   B) Set up EASE2 target grid + two regridders
#      - Open the EASE2 mask dataset to define the target grid (lat(y,x), lon(y,x)).
#      - Build regridder_piomas (bilinear) for scalar PIOMAS fields (SIC, thickness).
#      - Build regridder_motion (bilinear) for PIOMAS motion fields using the vector-grid lon/lat.
#
#   C) Load cyclone CSVs once (ocean HB cells only)
#      - Keep only ocean HB grid cells (landseamask == 1).
#      - For each HB cell, read its CSV and build “time” from year + (doy-1) days + hour.
#      - Drop unused columns and store the cleaned dataframe in csvlist aligned to oceancells.
#
#   D) Main loop: year × season
#      For each (year, season):
#        1) Load PIOMAS daily fields (binary) and reshape to (365,120,360) (or motion: (365,2,120,360)).
#        2) Build a daily time array for the year (365 days) and subset to the season months.
#        3) Regrid to EASE2:
#             - SIC → sic_ease (season_days,720,720), replace 0 with NaN
#             - Thickness → thick_ease, replace 0 with NaN, convert m → cm with units
#        4) Compute daily tendencies:
#             - SICdiff = sic_ease[t] − sic_ease[t−1]  (tomorrow minus today)
#             - Thickdiff (effective thickness change) using “previous day” thickness
#               carried across season/year boundaries via heff0_thick.
#           The resulting tendency time coordinate is season_time_diff (drops the first day).
#
#        5) Process motion:
#             - Rotate PIOMAS native u/v using the PIOMAS grid rotation angle (from prj2).
#             - Regrid rotated motion to EASE2: u_motion, v_motion, replace 0 with NaN
#             - Apply an additional coordinate rotation about lon0 via md.rotateCoordsAroundOrigin
#               to get urot, vrot in Earth-referenced directions (units m/s).
#
#        6) Compute motion-derived terms (MetPy, daily fields):
#             - adv  = advection(thickness, u, v) scaled to per-day (×86400 s/day)
#             - div  = divergence(u, v) scaled to per-day
#             - conv = −thickness * div
#             - thermo = (dHeff − adv − conv)
#           These are kept as daily values, then aligned with the tendency timeline by
#           dropping the first day (adv_mean, conv_mean, thermo_mean) to match SICdiff time.
#
#        7) Allocate cyclone-conditioned output arrays
#           - For each variable, allocate 5 arrays (time,y,x) filled with NaN:
#               North, East, South, West, None
#           - Variables stored:
#               SICdiff, Thickdiff, Adv, Conv, Thermo, and daily mean urot/vrot
#
#        8) Loop through HB cells and “route” values based on cyclone flags
#           - Filter the cyclone CSV to the season time window.
#           - Find one representative (y,x) anchor pixel for the HB cell using mask_2d.
#           - Extract each variable’s daily time series at that anchor pixel.
#           - For each region:
#               • identify flagged days (region==1), floor to day
#               • match to season_time_diff indices
#               • write values into that region’s output array at (time, idy, idx)
#           - For None:
#               • days where all four flags are 0
#               • write into “none” arrays similarly
#
#        9) Save one NetCDF per (year, season)
#           - Create ds_out with all cyclone-conditioned variables, attach lat/lon,
#             set units per variable, and write to output_dir.
#
# Key idea:
#   This script produces many variables in one run, but the cyclone conditioning
#   follows the same pattern for every variable: only days flagged for a cyclone
#   direction are written into that direction’s output; other days remain NaN.
# ============================================================


################################ PIOMAS


################################## ALL VARIABLES 


# Import clock:
import time
# Start script stopwatch. The clock starts running when time is imported
start = time.perf_counter()

import xarray as xr
import pandas as pd
import numpy as np
import os
import xesmf as xe

# For motion calculations:
import CycloneModule_13_2 as md
from metpy.units import units
from metpy.calc import advection, divergence

#########################################
# 1) Define file paths and parameters
#########################################
mask_file         = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
piomas_SIC_root   = "/Volumes/Theseus/PIOMAS/SeaIceConcentration"    # e.g., aiday.H{year}
piomas_thick_root = "/Volumes/Theseus/PIOMAS/SeaIceThickness"         # e.g., hiday.H{year}
piomas_motion_root= "/Volumes/Theseus/PIOMAS/SeaIceMotion"            # e.g., uiday.H{year}
piomas_grid_path  = "/Volumes/Theseus/PIOMAS/piomas_grid.dat"           # 2 x 120 x 360
piomas_vector_path= "/Volumes/Theseus/PIOMAS/piomas_grid_vector.dat.pop"  # 7 fields per cell
csvpath           = "/Volumes/WeatherData/Cyclone_CSV_For_PIOMAS"        # CSVs with cyclone flags (3-hourly)
output_dir        = "/Volumes/Theseus/PIOMAS_EASEGrid"              # Output directory

years   = range(1979, 2024)
seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}
regions = ["North", "East", "South", "West"]

lon0 = -45  # rotation constant

#########################################
# 2) SET UP TARGET EASE2 GRID & REGRIDDERS
#########################################

# Open the EASE2 mask file (dims: y=720, x=720)
ease_ds = xr.open_dataset(mask_file)  # Contains "lat", "lon", "mask", "landseamask", etc.

# Prepare a target EASE grid for xESMF interpolation.
ds_out_grid = xr.Dataset({
    "lat": (("y", "x"), ease_ds["lat"].values),
    "lon": (("y", "x"), ease_ds["lon"].values),
})

# ---- PIOMAS grid (for SIC, thickness, etc.) ----
# The file is assumed to contain 174960 float32 values arranged as 2 x 120 x 360.
piomas_grid = np.genfromtxt(piomas_grid_path, dtype=np.float32)
prj1 = piomas_grid.reshape(2, 120, 360)
piomas_lon = prj1[0, :, :]
piomas_lat = prj1[1, :, :]

ds_in_piomas = xr.Dataset({
    "lat": (("y_piomas", "x_piomas"), piomas_lat),
    "lon": (("y_piomas", "x_piomas"), piomas_lon),
})
regridder_piomas = xe.Regridder(ds_in_piomas, ds_out_grid, "bilinear", reuse_weights=False)
del ds_in_piomas

# ---- PIOMAS vector grid (for motion) ----
prj2 = np.genfromtxt(piomas_vector_path, dtype=np.float32).reshape(7, 120, 360)
ds_motion_in = xr.Dataset({
    "lat": (("y_piomas", "x_piomas"), prj2[0, :, :]),
    "lon": (("y_piomas", "x_piomas"), prj2[1, :, :]),
})
regridder_motion = xe.Regridder(ds_motion_in, ds_out_grid, "bilinear", reuse_weights=False)
del ds_motion_in

print('Elapsed time:', round(time.perf_counter()-start, 2),
      'seconds -- Finished Set-up -- Start loading CSVs')

#########################################
# 3) LOAD & PREPARE CYCLONE CSVs
#########################################

csvlist, oceancells = [], []
for cell_id in ease_ds['hb_grid_cells'].data:
    # Skip land: only process cells with landseamask == 1.
    if ease_ds["landseamask"].isel(hb_grid_cells=cell_id).values != 1:
        continue
    oceancells.append(cell_id)
    
    csv_file = os.path.join(csvpath, f"Cyclone_hbCell_{cell_id}_FILLED.csv")
    df = pd.read_csv(csv_file)
    
    # Construct datetime using vectorized arithmetic from "year", "doy", and "hour"
    df["time"] = pd.to_datetime(df["year"], format="%Y") \
                 + pd.to_timedelta(df["doy"] - 1, unit="D") \
                 + pd.to_timedelta(df["hour"], unit="h")
    
    # Drop unneeded columns.
    df = df.drop(columns=["year", "month", "doy", "hour",
                          "North_p_grad", "South_p_grad", "East_p_grad", "West_p_grad"],
                 errors="ignore")
    csvlist.append(df)

del df
print('Elapsed time:', round(time.perf_counter()-start, 2),
      'seconds -- Finished loading CSVs')

#########################################
# 4) MAIN ANALYSIS LOOP (Calculating Variables)
#########################################

# Initialize previous day's thickness for effective thickness change.
heff0_thick = None

for year in years:
    for season_name, months in seasons.items():
        
        ### LOAD DATA: SIC, Thickness, and Motion
        sic_file = os.path.join(piomas_SIC_root, f"aiday.H{year}")
        sic_daily = np.fromfile(sic_file, dtype='float32').reshape(365, 120, 360)
        
        thick_file = os.path.join(piomas_thick_root, f"hiday.H{year}")
        thick_daily = np.fromfile(thick_file, dtype='float32').reshape(365, 120, 360)
        
        motion_file = os.path.join(piomas_motion_root, f"uiday.H{year}")
        motion_daily = np.fromfile(motion_file, dtype='float32').reshape(365, 2, 120, 360)
        
        # Create daily time array (assume 365 days, non-leap year)
        time_array = pd.date_range(f"{year}-01-01", periods=365, freq="D").values
        
        # Subset data for the current season.
        mask_season = pd.to_datetime(time_array).month.isin(months)
        sic_season = sic_daily[mask_season, :, :]         # (n_season_days, 120, 360)
        thick_season = thick_daily[mask_season, :, :]       # (n_season_days, 120, 360)
        season_time = time_array[mask_season]
        motion_season = motion_daily[mask_season, :, :, :]  # (n_season_days, 2, 120, 360)
        
        ### REGRID DATA TO EASE2 GRID ###
        # Regrid SIC and replace zeros with NaN.
        sic_ease = regridder_piomas(sic_season)            # (n_season_days, 720, 720)
        
        
        
        
        
        
        
        
        # ------------------------------------------------------------------------------------------
        sic_ease = xr.where(sic_ease == 0, np.nan, sic_ease)  # Replace 0 with NaN for SIC
        
        # Regrid thickness, replace zeros with NaN, then convert from m to cm.
        thick_ease = regridder_piomas(thick_season)
        thick_ease = xr.where(thick_ease == 0, np.nan, thick_ease)  # Replace 0 with NaN for thickness
        thick_ease = thick_ease * 100 * units("cm")
        # ------------------------------------------------------------------------------------------
        
        
        
        ### COMPUTE DAILY DIFFERENCES for SIC & Thickness
        sicdiff = sic_ease[1:, :, :] - sic_ease[:-1, :, :]  # (tomorrow minus today)
        if heff0_thick is None:
            heff0_thick = thick_ease[-1:, :, :].copy()
        dheff = thick_ease - np.concatenate((heff0_thick, thick_ease[:-1, :, :]), axis=0)
        heff0_thick = thick_ease[-1:, :, :].copy()
        Thickdiff = dheff  # effective thickness change (tomorrow minus today)
        season_time_diff = season_time[1:]
        
        ### PROCESS MOTION DATA: Regrid and Rotate
        inu = motion_season[:, 0, :, :] * np.cos(-np.pi * prj2[-1, :, :] / 180) \
              + motion_season[:, 1, :, :] * np.sin(-np.pi * prj2[-1, :, :] / 180)
        inv = motion_season[:, 1, :, :] * np.cos(-np.pi * prj2[-1, :, :] / 180) \
              - motion_season[:, 0, :, :] * np.sin(-np.pi * prj2[-1, :, :] / 180)
        u_motion = regridder_motion(inu)  # (n_season_days, 720, 720)
        v_motion = regridder_motion(inv)  # (n_season_days, 720, 720)
        # Replace zeros with NaN for motion fields.
        u_motion = xr.where(u_motion == 0, np.nan, u_motion)
        v_motion = xr.where(v_motion == 0, np.nan, v_motion)
        urot, vrot = md.rotateCoordsAroundOrigin(u_motion, v_motion,
                                                  (ease_ds["lon"].values - lon0) * np.pi / -180)
        # Attach proper units to rotated vectors.
        urot = urot * units('m/s')
        vrot = vrot * units('m/s')
        
        ### COMPUTE MOTION-DERIVED VARIABLES (DAILY MEANS)
        adv = advection(thick_ease, urot, vrot,
                        dx=25000 * units('m'), dy=-25000 * units('m')) * 86400 * units('s/day')
        div = divergence(urot, vrot,
                         dx=25000 * units('m'), dy=-25000 * units('m')) * 86400 * units('s/day')
        conv = -thick_ease * div
        # We do not difference these; we take daily means. Drop first day to match sicdiff time.
        adv_mean = adv[1:, :, :]
        conv_mean = conv[1:, :, :]
        thermo_mean = (dheff * units("1/day") - adv - conv)[1:, :, :]
        
        ### PREPARE OUTPUT ARRAYS FOR CYCLONE REGIONS
        N_y = ease_ds.dims["y"]  # 720
        N_x = ease_ds.dims["x"]  # 720
        N_time_daily = len(season_time_diff)
        region_data_SIC = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                           for _ in range(5)]
        region_data_Thick = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                             for _ in range(5)]
        region_data_adv = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                           for _ in range(5)]
        region_data_conv = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                            for _ in range(5)]
        region_data_thermo = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                              for _ in range(5)]
        # Prepare output arrays for u and v motion (daily means)
        region_data_u = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                         for _ in range(5)]
        region_data_v = [np.full((N_time_daily, N_y, N_x), np.nan, dtype=np.float32)
                         for _ in range(5)]
        
        time_min = season_time[0]
        time_max = season_time[-1]
        
        ### LOOP THROUGH HB CELLS (Assign values based on cyclone CSV flags)
        for i, cell_id in enumerate(oceancells):
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id).values
            idy, idx = np.where(
                (mask_2d == 0) &
                (np.concatenate((mask_2d[1:, :], mask_2d[:1, :])) == 2)
            )
            if len(idy) == 0:
                continue
            idy, idx = idy[0], idx[0]
            
            # Extract daily time series at this pixel.
            sicdiff_at_cell = sicdiff[:, idy, idx]
            # IMPORTANT: Convert thickness difference to float by taking magnitude.
            thickdiff_at_cell = Thickdiff[1:, :, :][:, idy, idx].magnitude
            adv_at_cell = adv_mean[:, idy, idx].magnitude
            conv_at_cell = conv_mean[:, idy, idx].magnitude
            thermo_at_cell = thermo_mean[:, idy, idx].magnitude
            # NEW: Extract daily u and v motion at this pixel.
            u_at_cell = urot[:, idy, idx].magnitude
            v_at_cell = vrot[:, idy, idx].magnitude
            
            for ri, region in enumerate(regions):
                flagged_days = df_season.loc[df_season[region] == 1, "time"].dt.floor('D').unique()
                for day in flagged_days:
                    match_idx = np.where(season_time_diff == np.datetime64(day))[0]
                    if match_idx.size > 0:
                        region_data_SIC[ri][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
                        region_data_Thick[ri][match_idx[0], idy, idx] = thickdiff_at_cell[match_idx[0]]
                        region_data_adv[ri][match_idx[0], idy, idx] = adv_at_cell[match_idx[0]]
                        region_data_conv[ri][match_idx[0], idy, idx] = conv_at_cell[match_idx[0]]
                        region_data_thermo[ri][match_idx[0], idy, idx] = thermo_at_cell[match_idx[0]]
                        # NEW: assign u and v motion values
                        region_data_u[ri][match_idx[0], idy, idx] = u_at_cell[match_idx[0]]
                        region_data_v[ri][match_idx[0], idy, idx] = v_at_cell[match_idx[0]]
            
            flagged_days_none = df_season.loc[
                (df_season["North"] == 0) &
                (df_season["East"] == 0) &
                (df_season["South"] == 0) &
                (df_season["West"] == 0),
                "time"
            ].dt.floor('D').unique()
            for day in flagged_days_none:
                match_idx = np.where(season_time_diff == np.datetime64(day))[0]
                if match_idx.size > 0:
                    region_data_SIC[-1][match_idx[0], idy, idx] = sicdiff_at_cell[match_idx[0]]
                    region_data_Thick[-1][match_idx[0], idy, idx] = thickdiff_at_cell[match_idx[0]]
                    region_data_adv[-1][match_idx[0], idy, idx] = adv_at_cell[match_idx[0]]
                    region_data_conv[-1][match_idx[0], idy, idx] = conv_at_cell[match_idx[0]]
                    region_data_thermo[-1][match_idx[0], idy, idx] = thermo_at_cell[match_idx[0]]
                    # NEW: assign u and v motion values for 'none'
                    region_data_u[-1][match_idx[0], idy, idx] = u_at_cell[match_idx[0]]
                    region_data_v[-1][match_idx[0], idy, idx] = v_at_cell[match_idx[0]]
        
        ### COMBINE OUTPUT ARRAYS INTO A SINGLE DATASET ###
        ds_out = xr.Dataset(
            {
                "SICdiff_cyclone_North": (("time", "y", "x"), region_data_SIC[0]),
                "SICdiff_cyclone_East":  (("time", "y", "x"), region_data_SIC[1]),
                "SICdiff_cyclone_South": (("time", "y", "x"), region_data_SIC[2]),
                "SICdiff_cyclone_West":  (("time", "y", "x"), region_data_SIC[3]),
                "SICdiff_none":               (("time", "y", "x"), region_data_SIC[-1]),
                "Thickdiff_cyclone_North": (("time", "y", "x"), region_data_Thick[0]),
                "Thickdiff_cyclone_East":  (("time", "y", "x"), region_data_Thick[1]),
                "Thickdiff_cyclone_South": (("time", "y", "x"), region_data_Thick[2]),
                "Thickdiff_cyclone_West":  (("time", "y", "x"), region_data_Thick[3]),
                "Thickdiff_none":               (("time", "y", "x"), region_data_Thick[-1]),
                "Adv_cyclone_North": (("time", "y", "x"), region_data_adv[0]),
                "Adv_cyclone_East":  (("time", "y", "x"), region_data_adv[1]),
                "Adv_cyclone_South": (("time", "y", "x"), region_data_adv[2]),
                "Adv_cyclone_West":  (("time", "y", "x"), region_data_adv[3]),
                "Adv_none":               (("time", "y", "x"), region_data_adv[-1]),
                "Conv_cyclone_North": (("time", "y", "x"), region_data_conv[0]),
                "Conv_cyclone_East":  (("time", "y", "x"), region_data_conv[1]),
                "Conv_cyclone_South": (("time", "y", "x"), region_data_conv[2]),
                "Conv_cyclone_West":  (("time", "y", "x"), region_data_conv[3]),
                "Conv_none":               (("time", "y", "x"), region_data_conv[-1]),
                "Thermo_cyclone_North": (("time", "y", "x"), region_data_thermo[0]),
                "Thermo_cyclone_East":  (("time", "y", "x"), region_data_thermo[1]),
                "Thermo_cyclone_South": (("time", "y", "x"), region_data_thermo[2]),
                "Thermo_cyclone_West":  (("time", "y", "x"), region_data_thermo[3]),
                "Thermo_none":               (("time", "y", "x"), region_data_thermo[-1]),
                "u_motion_cyclone_North": (("time", "y", "x"), region_data_u[0]),
                "u_motion_cyclone_East":  (("time", "y", "x"), region_data_u[1]),
                "u_motion_cyclone_South": (("time", "y", "x"), region_data_u[2]),
                "u_motion_cyclone_West":  (("time", "y", "x"), region_data_u[3]),
                "u_motion_none":               (("time", "y", "x"), region_data_u[-1]),
                "v_motion_cyclone_North": (("time", "y", "x"), region_data_v[0]),
                "v_motion_cyclone_East":  (("time", "y", "x"), region_data_v[1]),
                "v_motion_cyclone_South": (("time", "y", "x"), region_data_v[2]),
                "v_motion_cyclone_West":  (("time", "y", "x"), region_data_v[3]),
                "v_motion_none":               (("time", "y", "x"), region_data_v[-1]),
            },
            coords={
                "time": season_time_diff,
                "y": np.arange(N_y),
                "x": np.arange(N_x),
            },
        )
        
        # Attach 2D lat/lon auxiliary coordinates.
        ds_out["lat"] = (("y", "x"), ease_ds["lat"].values)
        ds_out["lon"] = (("y", "x"), ease_ds["lon"].values)
        
        # Set variable attributes.
        ds_out["SICdiff_cyclone_North"].attrs["units"] = "fraction per day"
        ds_out["SICdiff_cyclone_East"].attrs["units"] = "fraction per day"
        ds_out["SICdiff_cyclone_South"].attrs["units"] = "fraction per day"
        ds_out["SICdiff_cyclone_West"].attrs["units"] = "fraction per day"
        ds_out["SICdiff_none"].attrs["units"] = "fraction per day"
        ds_out["Thickdiff_cyclone_North"].attrs["units"] = "cm per day"
        ds_out["Thickdiff_cyclone_East"].attrs["units"] = "cm per day"
        ds_out["Thickdiff_cyclone_South"].attrs["units"] = "cm per day"
        ds_out["Thickdiff_cyclone_West"].attrs["units"] = "cm per day"
        ds_out["Thickdiff_none"].attrs["units"] = "cm per day"
        ds_out["Adv_cyclone_North"].attrs["units"] = "cm per day"
        ds_out["Adv_cyclone_East"].attrs["units"] = "cm per day"
        ds_out["Adv_cyclone_South"].attrs["units"] = "cm per day"
        ds_out["Adv_cyclone_West"].attrs["units"] = "cm per day"
        ds_out["Adv_none"].attrs["units"] = "cm per day"
        ds_out["Conv_cyclone_North"].attrs["units"] = "cm per day"
        ds_out["Conv_cyclone_East"].attrs["units"] = "cm per day"
        ds_out["Conv_cyclone_South"].attrs["units"] = "cm per day"
        ds_out["Conv_cyclone_West"].attrs["units"] = "cm per day"
        ds_out["Conv_none"].attrs["units"] = "cm per day"
        ds_out["Thermo_cyclone_North"].attrs["units"] = "cm per day"
        ds_out["Thermo_cyclone_East"].attrs["units"] = "cm per day"
        ds_out["Thermo_cyclone_South"].attrs["units"] = "cm per day"
        ds_out["Thermo_cyclone_West"].attrs["units"] = "cm per day"
        ds_out["Thermo_none"].attrs["units"] = "cm per day"
        ds_out["u_motion_cyclone_North"].attrs["units"] = "m/s"
        ds_out["u_motion_cyclone_East"].attrs["units"] = "m/s"
        ds_out["u_motion_cyclone_South"].attrs["units"] = "m/s"
        ds_out["u_motion_cyclone_West"].attrs["units"] = "m/s"
        ds_out["u_motion_none"].attrs["units"] = "m/s"
        ds_out["v_motion_cyclone_North"].attrs["units"] = "m/s"
        ds_out["v_motion_cyclone_East"].attrs["units"] = "m/s"
        ds_out["v_motion_cyclone_South"].attrs["units"] = "m/s"
        ds_out["v_motion_cyclone_West"].attrs["units"] = "m/s"
        ds_out["v_motion_none"].attrs["units"] = "m/s"
        
        ds_out.attrs["description"] = (
            f"Daily sea ice concentration and thickness tendencies (tomorrow minus today) and daily motion-derived tendencies on EASE grid "
            f"for year={year}, season={season_name}. SIC and thickness tendencies are computed as (tomorrow minus today), "
            "while motion-derived variables (advection, convergence, thermodynamic change) are the daily mean. "
            "Cyclone CSV flags are used to select relevant days. "
            "Dims: (time, y=720, x=720). lat/lon are 2D auxiliary coordinates. "
            "Included are also the daily mean u and v motion (m/s)."
        )
        ds_out.attrs["year"]   = str(year)
        ds_out.attrs["season"] = season_name
        ds_out.attrs["months"] = str(months)
        ds_out.attrs["regions"] = ", ".join(regions)
        ds_out.attrs["cell_ids"] = str(list(oceancells))
        
        out_file = os.path.join(output_dir, f"PIOMAS_ALL_VAR_{year}_{season_name}_Reprojected.nc")
        ds_out.to_netcdf(out_file)
        
        print('Elapsed time:', round(time.perf_counter() - start, 2),
              'seconds -- completed', str(year), '-', season_name)
        
        
        