#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 22:54:31 2025

@author: anacardosodejesus
"""



# =====================================================================================
# STEP 1 — BUILD DAILY THICKNESS-DIFF FIELDS FOR “CYCLONE PRESENT” VS “NO CYCLONE”
# -------------------------------------------------------------------------------------
# Purpose:
#   For each season (NovDec, JanApr, MayJunJul) and each year (1979–2023), compute daily
#   effective sea-ice thickness change from PIOMAS (tomorrow − today), regrid to the EASE2
#   Hudson Bay grid, then write values ONLY at each HB cell’s representative pixel:
#     - Thickdiff_cyclone_present: on days when ANY of [North, East, South, West] cyclone
#       flags are 1 (union of NESW)
#     - Thickdiff_no_cyclone: on days when ALL of [North, East, South, West] flags are 0
#
# Inputs:
#   - EASE2 mask/grid: /Volumes/WeatherData/EASE2_HB_3D_Mask.nc
#       provides: lat(y,x), lon(y,x), mask per hb cell, landseamask, hb_grid_cells list
#   - PIOMAS thickness binaries: /Volumes/Theseus/PIOMAS/SeaIceThickness/hiday.H{year}
#       daily effective thickness [m], assumed 365 days (non-leap)
#   - Cyclone flags CSVs (3-hourly): /Volumes/WeatherData/Cyclone_CSV_For_PIOMAS/
#       Cyclone_hbCell_{cell_id}_FILLED.csv with columns: year, doy, hour, and flags
#       in regions = [North, East, South, West]
#   - PIOMAS grid file: /Volumes/Theseus/PIOMAS/piomas_grid.dat (lon/lat on 120×360)
#
# Key processing:
#   - Build PIOMAS→EASE2 xESMF bilinear regridder
#   - Convert thickness to cm and compute thickdiff = diff(time) (cm/day)
#   - Align cyclone days by flooring to daily timestamps
#   - Write per-day values at representative EASE2 pixel for each HB cell
#   - Divide by 45 in this script (val = thickdiff_at_cell / 45.0) as currently coded
#
# Output:
#   - One NetCDF per season, daily time concatenated across all years:
#       Effective_Thick_DIFF_{season}_1979-2023_PIOMAS_Total_Mean.nc
#     containing:
#       Thickdiff_cyclone_present(time,y,x), Thickdiff_no_cyclone(time,y,x), lat(y,x), lon(y,x)
# =====================================================================================


############################################### STEP 1: ALL CYCLONES AND NO CYCLONES CASES PER SEASON

# Import clock:
import time
start = time.perf_counter()

import xarray as xr
import pandas as pd
import numpy as np
import os
import xesmf as xe

#########################################
# 1) Define file paths and parameters
#########################################
mask_file         = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
piomas_thick_root = "/Volumes/Theseus/PIOMAS/SeaIceThickness"         # e.g., hiday.H{year}
csvpath           = "/Volumes/WeatherData/Cyclone_CSV_For_PIOMAS"     # CSVs with cyclone flags (3-hourly)
output_dir        = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"          # final 3 files here
piomas_grid_path  = "/Volumes/Theseus/PIOMAS/piomas_grid.dat"          # 2 x 120 x 360 (lon, lat)

os.makedirs(output_dir, exist_ok=True)

# Years & seasons
years   = range(1979, 2024)
seasons = {
    "JanApr": [1, 2, 3, 4],
    "MayJunJul": [5, 6, 7],
    "NovDec": [11, 12],
}

# Cyclone region columns present in the CSVs
regions = ["North", "East", "South", "West"]

#########################################
# 2) SET UP TARGET EASE2 GRID & REGRIDDER
#########################################

ease_ds = xr.open_dataset(mask_file)  # dims: y=720, x=720

# Prepare a target EASE grid for xESMF interpolation.
ds_out_grid = xr.Dataset({
    "lat": (("y", "x"), ease_ds["lat"].values),
    "lon": (("y", "x"), ease_ds["lon"].values),
})

# ---- PIOMAS grid (for thickness) ----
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

    # Drop unneeded columns
    df = df.drop(columns=["year", "month", "doy", "hour",
                          "North_p_grad", "South_p_grad", "East_p_grad", "West_p_grad"],
                 errors="ignore")
    csvlist.append(df)

del df
print('Elapsed time:', round(time.perf_counter()-start, 2),
      'seconds -- Finished loading CSVs')

#########################################
# 4) MAIN ANALYSIS LOOP — build 3 big season files with DAILY time across all years
#    Variables per file:
#      - Thickdiff_cyclone_present  (time, y, x)  [cm/day]
#      - Thickdiff_no_cyclone       (time, y, x)  [cm/day]
#    Coordinates: time, y, x, plus 2D lat/lon
#########################################

Ny, Nx = ease_ds.dims["y"], ease_ds.dims["x"]

# Accumulators (lists of 3D chunks) for each season
chunks_present = {sn: [] for sn in seasons}
chunks_none    = {sn: [] for sn in seasons}
chunks_time    = {sn: [] for sn in seasons}

for year in years:
    for season_name, months in seasons.items():

        # ---- LOAD PIOMAS THICKNESS ----
        thick_file = os.path.join(piomas_thick_root, f"hiday.H{year}")
        # Shape: (365, 120, 360) — PIOMAS daily effective thickness [m]
        thick_daily = np.fromfile(thick_file, dtype='float32').reshape(365, 120, 360)

        # Create daily time array (assume 365 days, non-leap year)
        time_array = pd.date_range(f"{year}-01-01", periods=365, freq="D").values

        # Subset data for the current season.
        mask_season = pd.to_datetime(time_array).month.isin(months)
        thick_season = thick_daily[mask_season, :, :]  # (n_season_days, 120, 360)
        season_time = time_array[mask_season]

        if thick_season.shape[0] < 2:
            # Need at least 2 days to form a diff
            continue

        # Wrap as DataArray with explicit spatial dim names matching the regridder.
        thick_da = xr.DataArray(thick_season, dims=("time", "y_piomas", "x_piomas"))

        # Regrid to EASE2, replace 0 with NaN, convert from m to cm.
        thick_ease = regridder_piomas(thick_da)                 # (time, 720, 720)
        thick_ease = xr.where(thick_ease == 0, np.nan, thick_ease) * 100.0  # cm

        # Day-to-day effective thickness change: (tomorrow - today)
        thickdiff = thick_ease.diff(dim="time")                 # (time-1, y, x)
        season_time_diff = season_time[1:]                       # align with .diff result

        # ---- ARRAYS TO HOLD DAILY VALUES FOR THIS YEAR-SEASON ----
        N_time_daily = len(season_time_diff)
        if N_time_daily == 0:
            continue
        thick_present = np.full((N_time_daily, Ny, Nx), np.nan, dtype=np.float32)
        thick_none    = np.full((N_time_daily, Ny, Nx), np.nan, dtype=np.float32)

        time_min = season_time[0]
        time_max = season_time[-1]

        # ---- LOOP THROUGH HB CELLS (assign values based on cyclone CSV flags) ----
        for i, cell_id in enumerate(oceancells):
            df_season = csvlist[i].loc[
                (csvlist[i]["time"] >= time_min) &
                (csvlist[i]["time"] <= time_max)
            ]

            # Representative pixel for this HB cell on the EASE grid
            mask_2d = ease_ds["mask"].isel(hb_cells=cell_id).values
            idy, idx = np.where(
                (mask_2d == 0) &
                (np.concatenate((mask_2d[1:, :], mask_2d[:1, :])) == 2)
            )
            if len(idy) == 0:
                continue
            idy, idx = idy[0], idx[0]

            # Extract time series at this pixel (length = N_time_daily)
            thickdiff_at_cell = thickdiff[:, idy, idx].values

            # === Cyclones present anywhere (union of NESW) ===
            present_days = df_season.loc[df_season[regions].any(axis=1), "time"].dt.floor('D').unique()
            for day in present_days:
                match_idx = np.where(season_time_diff == np.datetime64(day))[0]
                if match_idx.size > 0:
                    val = thickdiff_at_cell[match_idx[0]] / 45.0
                    if np.isfinite(val):
                        thick_present[match_idx[0], idy, idx] = np.float32(val)

            # === No cyclones (all four zero) ===
            none_days = df_season.loc[~df_season[regions].any(axis=1), "time"].dt.floor('D').unique()
            for day in none_days:
                match_idx = np.where(season_time_diff == np.datetime64(day))[0]
                if match_idx.size > 0:
                    val = thickdiff_at_cell[match_idx[0]] / 45.0
                    if np.isfinite(val):
                        thick_none[match_idx[0], idy, idx] = np.float32(val)

        # ---- ACCUMULATE THIS YEAR-SEASON CHUNK ----
        chunks_present[season_name].append(thick_present)
        chunks_none[season_name].append(thick_none)
        chunks_time[season_name].append(season_time_diff)

        print(f"Accumulated {year} - {season_name}: {N_time_daily} days")

#########################################
# 5) WRITE 3 SEASON FILES WITH FULL DAILY TIME (ACROSS ALL YEARS)
#########################################

for season_name in seasons:
    if len(chunks_time[season_name]) == 0:
        print(f"No data accumulated for {season_name}")
        continue

    time_concat = np.concatenate(chunks_time[season_name])
    present_concat = np.concatenate(chunks_present[season_name], axis=0)
    none_concat    = np.concatenate(chunks_none[season_name],    axis=0)

    ds_out = xr.Dataset(
        {
            "Thickdiff_cyclone_present": (("time", "y", "x"), present_concat),
            "Thickdiff_no_cyclone":      (("time", "y", "x"), none_concat),
            "lat": (("y", "x"), ease_ds["lat"].values),
            "lon": (("y", "x"), ease_ds["lon"].values),
        },
        coords={
            "time": time_concat,
            "y": np.arange(Ny),
            "x": np.arange(Nx),
        },
    )

    # Attributes
    ds_out.attrs["description"] = (
            f"Effective-thickness change (cm/day, tomorrow minus today), divided by 45 (years), "
            f"for season {season_name} across all years; values written only at each HB cell's representative "
            "pixel on days with cyclone-present (any NESW=1) and on no-cyclone days (all NESW=0)."
        )
    ds_out.attrs["season"] = season_name
    ds_out.attrs["years"]  = f"{years.start}-{years.stop-1}"
    ds_out.attrs["cell_ids"] = str(list(oceancells))

    # Filename mirrors the example naming
    out_file = os.path.join(output_dir, f"Effective_Thick_DIFF_{season_name}_{years.start}-{years.stop-1}_PIOMAS_Total_Mean.nc")
    ds_out.to_netcdf(out_file)

    print(f"Wrote: {out_file}  |  time length = {len(time_concat)}")

print('Elapsed time:', round(time.perf_counter() - start, 2), 'seconds -- ALL DONE')






# =====================================================================================
# STEP 2 — SEASONAL MEANS, TOTALS, COUNTS + WELCH T-TEST + (CYCLONES − NO CYCLONES)
# -------------------------------------------------------------------------------------
# Purpose:
#   Read the season-wide daily outputs from STEP 1 and compute:
#     - mean_Thickdiff_*   (cm/day)
#     - total_Thickdiff_*  (cm)
#     - count_*_days       (days)
#   for cyclone-present and no-cyclone cases, plus Welch two-sided t-test p-values
#   comparing cyclone vs no-cyclone (based on YEARLY series).
#
# Inputs:
#   - NetCDF from STEP 1 (picked via INPUT_PATTERNS) in:
#       /Volumes/Theseus/PIOMAS_OVERALL_IMPACT
#     variables:
#       Thickdiff_cyclone_present(time,y,x)
#       Thickdiff_no_cyclone(time,y,x)
#
# Method:
#   - Group by time.year to build yearly:
#       counts (days), totals (cm), means (cm/day)
#   - Aggregate across years to make:
#       overall means, totals, counts
#   - t-test on the YEARLY series for:
#       means, totals, counts → pvalues
#
# Display rescaling (DATA ONLY, NOT p-values):
#   - mean_* multiplied by YEARS_FACTOR (=45)
#   - count_* divided by YEARS_FACTOR (=45)
#   - totals unchanged
#
# Output:
#   - One NetCDF per season:
#       Thick_DIFF_{season}_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc
#     containing:
#       mean_Thickdiff_cyclone, mean_Thickdiff_no_cyclone,
#       total_Thickdiff_cyclone, total_Thickdiff_no_cyclone,
#       count_cyclone_days, count_no_cyclone_days,
#       pvalue_mean_cyc_vs_nocyc, pvalue_total_cyc_vs_nocyc, pvalue_count_cyc_vs_nocyc
# =====================================================================================



############################## STEP 2: MEAN; T-TEST; CYCLONES MINUS NO CYCLONES 


    

import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t  # Welch t-test

# -------------------- SETTINGS --------------------
IN_DIR = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"   # season-wide daily inputs
OUT_DIR = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"  # outputs
os.makedirs(OUT_DIR, exist_ok=True)

SEASONS = ["JanApr", "MayJunJul", "NovDec"]
YEARS_SPAN = "1979-2023"

# If your season-daily inputs were divided by 45 earlier, set this to 45
NORMALIZATION_FACTOR = 1

# Scale factor you requested (data-only; NEVER for p-values)
YEARS_FACTOR = 45  # 1979–2023 inclusive

# Recognized input filename patterns (first found is used)
INPUT_PATTERNS = [
    "Effective_Thick_DIFF_{season}_" + YEARS_SPAN + "_PIOMAS_Total_Mean.nc",
    "Thick_DIFF_{season}_" + YEARS_SPAN + "_PIOMAS_Total_Mean.nc",
    "Thick_DIFF_{season}_" + YEARS_SPAN + "_PIOMAS_mean.nc",
]

VAR_PRESENT = "Thickdiff_cyclone_present"  # (time,y,x)
VAR_NONE    = "Thickdiff_no_cyclone"       # (time,y,x)

# -------------------- HELPERS --------------------
def pick_input_file(season: str):
    for pat in INPUT_PATTERNS:
        p = os.path.join(IN_DIR, pat.format(season=season))
        if os.path.exists(p):
            return p
    return None  # skip gracefully

def welch_p(mean1, var1, n1, mean2, var2, n2):
    """Vectorized Welch t-test (two-sided) p-values; no explicit dtype casting."""
    a_mean = np.asarray(mean1)
    a_var  = np.asarray(var1)
    a_n    = np.asarray(n1)
    b_mean = np.asarray(mean2)
    b_var  = np.asarray(var2)
    b_n    = np.asarray(n2)

    with np.errstate(divide="ignore", invalid="ignore"):
        s1 = a_var / a_n
        s2 = b_var / b_n
        denom = np.sqrt(s1 + s2)
        tstat = (a_mean - b_mean) / denom
        df = (s1 + s2) ** 2 / ((s1 ** 2) / (a_n - 1) + (s2 ** 2) / (b_n - 1))
        invalid = (a_n < 2) | (b_n < 2) | ~np.isfinite(tstat) | ~np.isfinite(df) | (df <= 0)
        p = 2 * t.sf(np.abs(tstat), df)
        p = np.where(invalid, np.nan, p)
    return p

# -------------------- CORE --------------------
def summarize_one_season(season: str):
    in_path = pick_input_file(season)
    if not in_path:
        print(f"[skip] No input file found for season {season} in {IN_DIR}")
        return

    ds = xr.open_dataset(in_path)

    if VAR_PRESENT not in ds or VAR_NONE not in ds or "time" not in ds.dims:
        print(f"[skip] Missing required variables or 'time' dim in {in_path}")
        return

    # Daily cm/day arrays (rescale if earlier step divided by 45)
    cyc = ds[VAR_PRESENT] * NORMALIZATION_FACTOR  # (time,y,x)
    noc = ds[VAR_NONE]     * NORMALIZATION_FACTOR

    # Finite masks
    cyc_fin = cyc.notnull()
    noc_fin = noc.notnull()

    # Per-year counts (days)
    cyc_year_count = cyc_fin.groupby("time.year").sum("time")          # (year,y,x)
    noc_year_count = noc_fin.groupby("time.year").sum("time")          # (year,y,x)

    # Per-year totals (cm)
    cyc_year_total = xr.where(cyc_fin, cyc, 0).groupby("time.year").sum("time")
    noc_year_total = xr.where(noc_fin, noc, 0).groupby("time.year").sum("time")
    cyc_year_total = cyc_year_total.where(cyc_year_count > 0)
    noc_year_total = noc_year_total.where(noc_year_count > 0)

    # Per-year means (cm/day)
    cyc_year_mean = xr.where(cyc_fin, cyc, np.nan).groupby("time.year").mean("time")
    noc_year_mean = xr.where(noc_fin, noc, np.nan).groupby("time.year").mean("time")

    # Aggregate across years
    count_cyc_all = cyc_year_count.sum("year")
    count_noc_all = noc_year_count.sum("year")

    total_cyc_all = cyc_year_total.sum("year", skipna=True)
    total_noc_all = noc_year_total.sum("year", skipna=True)

    mean_cyc_all = total_cyc_all / xr.where(count_cyc_all > 0, count_cyc_all, np.nan)
    mean_noc_all = total_noc_all / xr.where(count_noc_all > 0, count_noc_all, np.nan)

    # Welch t-tests on yearly series (means, totals, counts)
    p_mean = xr.apply_ufunc(
        welch_p,
        cyc_year_mean.mean("year", skipna=True),
        cyc_year_mean.var("year", ddof=1, skipna=True),
        cyc_year_mean.count("year"),
        noc_year_mean.mean("year", skipna=True),
        noc_year_mean.var("year", ddof=1, skipna=True),
        noc_year_mean.count("year"),
        input_core_dims=[[], [], [], [], [], []],
        output_core_dims=[[]],
        vectorize=True,
    )
    p_total = xr.apply_ufunc(
        welch_p,
        cyc_year_total.mean("year", skipna=True),
        cyc_year_total.var("year", ddof=1, skipna=True),
        cyc_year_total.count("year"),
        noc_year_total.mean("year", skipna=True),
        noc_year_total.var("year", ddof=1, skipna=True),
        noc_year_total.count("year"),
        input_core_dims=[[], [], [], [], [], []],
        output_core_dims=[[]],
        vectorize=True,
    )
    p_count = xr.apply_ufunc(
        welch_p,
        cyc_year_count.mean("year", skipna=True),
        cyc_year_count.var("year", ddof=1, skipna=True),
        cyc_year_count.count("year"),
        noc_year_count.mean("year", skipna=True),
        noc_year_count.var("year", ddof=1, skipna=True),
        noc_year_count.count("year"),
        input_core_dims=[[], [], [], [], [], []],
        output_core_dims=[[]],
        vectorize=True,
    )

    # Clip p-values to [0,1] range for safety
    p_mean  = xr.apply_ufunc(np.clip, p_mean, 0.0, 1.0)
    p_total = xr.apply_ufunc(np.clip, p_total, 0.0, 1.0)
    p_count = xr.apply_ufunc(np.clip, p_count, 0.0, 1.0)

    # Build output
    out = xr.Dataset(
        {
            "mean_Thickdiff_cyclone":    mean_cyc_all,   # cm/day
            "mean_Thickdiff_no_cyclone": mean_noc_all,   # cm/day
            "count_cyclone_days":        count_cyc_all,  # days
            "count_no_cyclone_days":     count_noc_all,  # days
            "total_Thickdiff_cyclone":   total_cyc_all,  # cm
            "total_Thickdiff_no_cyclone":total_noc_all,  # cm
            "pvalue_count_cyc_vs_nocyc": p_count,        # UNscaled p-values
            "pvalue_mean_cyc_vs_nocyc":  p_mean,         # UNscaled p-values
            "pvalue_total_cyc_vs_nocyc": p_total,        # UNscaled p-values
        }
    )

    # --------- RESCALING BY 45 YEARS (DATA ONLY; NOT P-VALUES) ----------
    # Multiply means by 45 (your display choice)
    out["mean_Thickdiff_cyclone"]    = out["mean_Thickdiff_cyclone"] * YEARS_FACTOR
    out["mean_Thickdiff_no_cyclone"] = out["mean_Thickdiff_no_cyclone"] * YEARS_FACTOR

    # Divide counts by 45 (your display choice)
    out["count_cyclone_days"]        = out["count_cyclone_days"] / YEARS_FACTOR
    out["count_no_cyclone_days"]     = out["count_no_cyclone_days"] / YEARS_FACTOR
    # Totals unchanged; all p-values unchanged
    # --------------------------------------------------------------------

    # Minimal attrs
    out.attrs["description"] = (
        f"Thickdiff stats (means, counts, totals, and t-test p-values) for season {season}, {YEARS_SPAN}. "
        f"Means * {YEARS_FACTOR}; counts / {YEARS_FACTOR}; totals unchanged; p-values unscaled."
    )
    out.attrs["source_file"] = in_path

    # Write
    out_name = f"Thick_DIFF_{season}_{YEARS_SPAN}_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"
    out_path = os.path.join(OUT_DIR, out_name)
    out.to_netcdf(out_path)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    for s in SEASONS:
        summarize_one_season(s)
    print("All seasons done.")




    

# =====================================================================================
# PLOT 1 — 3 SEASONS × 9 PANELS: MEANS, TOTALS, COUNTS + DIFFERENCES + SIGNIFICANCE
# -------------------------------------------------------------------------------------
# Purpose:
#   Create a 3-row (seasons) × 9-column map figure from STEP 2 outputs showing:
#     Columns 1–3:  Mean no-cyclone, Mean cyclone, Mean diff (cycl−no)
#     Columns 4–6:  Total no-cyclone, Total cyclone, Total diff (cycl−no)
#     Columns 7–9:  Cyclone-day count, No-cyclone-day count, Count diff (cycl−no)
#
# Inputs:
#   - STEP 2 NetCDFs per season:
#       Thick_DIFF_{season}_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc
#
# Plot rules:
#   - Crop to finite data using mean no-cyclone bbox
#   - Mask background where (count_cyc + count_no) == 0 (set to NaN)
#   - Diff panels have stippling where p < 0.05 using:
#       P_MEAN on mean-diff (col 3)
#       P_TOT  on total-diff (col 6)
#       P_CNT  on count-diff (col 9)
#  
#
# Output:
#   - PNG saved as:
#       Map_All_Seasons_Thickdiff_OVERALL_IMPACT.png
# =====================================================================================


####################### PLOT: ALL 9 PANELS


import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ================== PATHS ==================
data_dir = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"
files = {
    "NovDec":    os.path.join(data_dir, "Thick_DIFF_NovDec_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "JanApr":    os.path.join(data_dir, "Thick_DIFF_JanApr_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "MayJunJul": os.path.join(data_dir, "Thick_DIFF_MayJunJul_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
}

# ================== VARIABLE KEYS (PIOMAS 9V) ==================
V_MEAN_NO   = "mean_Thickdiff_no_cyclone"
V_MEAN_CYC  = "mean_Thickdiff_cyclone"
V_TOT_NO    = "total_Thickdiff_no_cyclone"
V_TOT_CYC   = "total_Thickdiff_cyclone"
V_CNT_NO    = "count_no_cyclone_days"
V_CNT_CYC   = "count_cyclone_days"

P_MEAN = "pvalue_mean_cyc_vs_nocyc"
P_TOT  = "pvalue_total_cyc_vs_nocyc"
P_CNT  = "pvalue_count_cyc_vs_nocyc"

# ================== TITLES ==================
row_titles = {
    "NovDec":    "Freeze-up Season (Nov–Dec)",
    "JanApr":    "Ice-Covered Season (Jan–Apr)",
    "MayJunJul": "Break-up Season (May–Jul)",
}
col_titles = [
    "Mean Thickness (No Cyclones)",
    "Mean Thickness (With Cyclones)",
    "Thickness diff (Cyclones − No Cyclones)",
    "Total Thickness (No Cyclones)",
    "Total Thickness (With Cyclones)",
    "Total thickness diff (Cyclones − No Cyclones)",
    "Days with Cyclones",
    "Days without Cyclones",
    "Count diff (Cyclones − No Cyclones)",
]

# ================== FIXED COLOR LIMITS ==================
MEAN_ABS_LIM  = (-3.0, 3.0)      # cm/day
MEAN_DIFF_LIM = (-1.0, 1.0)      # cm/day
TOT_ABS_LIM   = (-150.0, 150.0)  # cm
TOT_DIFF_LIM  = (-50.0, 50.0)    # cm
CNT_ABS_LIM   = (0.0, 120.0)     # days
CNT_DIFF_LIM  = (-20.0, 20.0)    # days

# Match example hatch styling
hatch_color = "slategrey"

# ================== SEASON TITLE OFFSET (GLOBAL) ==================
# Horizontal shift for all season titles in *figure coordinates*.
# Positive = right, Negative = left (try ±0.01 ~ ±0.04)
SEASON_LABEL_DX = -0.05

# ================== HELPERS ==================
def crop_bbox(da):
    """Tight crop around finite data for faster, cleaner plotting."""
    mask = np.isfinite(da.values)
    if not mask.any():
        Ny, Nx = da.shape
        return 0, Nx-1, 0, Ny-1
    yy, xx = np.where(mask)
    return xx.min(), xx.max(), yy.min(), yy.max()

def draw_field(ax, arr2d, x_range, y_range, vmin, vmax, cmap="RdBu_r", levels=17, extend="both"):
    """Apply transpose + vertical flip to match the map orientation."""
    x0, x1 = x_range; y0, y1 = y_range
    A = arr2d[y0:y1+1, x0:x1+1].T
    A = np.flipud(A)
    new_x = np.arange(x0, x1+1)[::-1]  # vertical axis in the plot
    new_y = np.arange(y0, y1+1)        # horizontal axis in the plot
    levs = np.linspace(vmin, vmax, levels)
    im = ax.contourf(new_y, new_x, A, levels=levs, cmap=cmap, extend=extend)
    ax.set_aspect("equal"); ax.axis("off")
    return im, new_x, new_y

def overlay_stipple(ax, pval2d, x_range, y_range, new_x, new_y, thresh=0.05, step=2):
    """Stippling overlay (p<thresh) using contourf hatches."""
    x0, x1 = x_range; y0, y1 = y_range
    sub = pval2d[y0:y1+1, x0:x1+1].T
    sub = np.flipud(sub)

    ov = ax.contourf(
        new_y, new_x, sub,
        levels=[-np.inf, thresh],
        colors=["none"],
        hatches=["."],
        alpha=1
    )
    if hasattr(ov, "collections"):
        for coll in ov.collections:
            coll.set_facecolor("none")
            coll.set_edgecolor(hatch_color)
            coll.set_linewidth(1)
    else:
        ov.set_facecolor("none")
        ov.set_edgecolor(hatch_color)
        ov.set_linewidth(1)

# ================== FIGURE LAYOUT ==================
row_order = ["NovDec", "JanApr", "MayJunJul"]
fig, axes = plt.subplots(nrows=3, ncols=9, figsize=(36, 18), constrained_layout=True)
letter_code = ord("a")

# store one mappable per column (from the first row) for shared colorbars
col_im = [None] * 9

for r, season in enumerate(row_order):
    ds = xr.open_dataset(files[season])

    # Crop extent from mean no-cyclone
    x_min, x_max, y_min, y_max = crop_bbox(ds[V_MEAN_NO])

    # ---------- Build a background mask once per season ----------
    cnt_cyc_all = ds[V_CNT_CYC].values.astype(float)
    cnt_no_all  = ds[V_CNT_NO].values.astype(float)
    cnt_sum_all = cnt_cyc_all + cnt_no_all
    bg_mask = (cnt_sum_all == 0)  # True where we want background (set to NaN)

    # ---------- Mean triplet ----------
    ax0, ax1, ax2 = axes[r, 0], axes[r, 1], axes[r, 2]
    im0, new_x0, new_y0 = draw_field(ax0, ds[V_MEAN_NO].values, (x_min, x_max), (y_min, y_max), *MEAN_ABS_LIM, cmap="RdBu_r")
    im1, new_x1, new_y1 = draw_field(ax1, ds[V_MEAN_CYC].values, (x_min, x_max), (y_min, y_max), *MEAN_ABS_LIM, cmap="RdBu_r")
    mean_diff = (ds[V_MEAN_CYC] - ds[V_MEAN_NO]).values
    im2, new_x2, new_y2 = draw_field(ax2, mean_diff, (x_min, x_max), (y_min, y_max), *MEAN_DIFF_LIM, cmap="RdBu_r")
    if P_MEAN in ds:
        overlay_stipple(ax2, ds[P_MEAN].values, (x_min, x_max), (y_min, y_max), new_x2, new_y2, thresh=0.05, step=2)

    # ---------- Total triplet (MASKED) ----------
    ax3, ax4, ax5 = axes[r, 3], axes[r, 4], axes[r, 5]

    tot_no_arr  = ds[V_TOT_NO].values.astype(float)
    tot_cyc_arr = ds[V_TOT_CYC].values.astype(float)

    tot_no_masked  = tot_no_arr.copy()
    tot_cyc_masked = tot_cyc_arr.copy()
    tot_no_masked[bg_mask]  = np.nan
    tot_cyc_masked[bg_mask] = np.nan

    im3, _, _ = draw_field(ax3, tot_no_masked,  (x_min, x_max), (y_min, y_max), *TOT_ABS_LIM, cmap="RdBu_r")
    im4, _, _ = draw_field(ax4, tot_cyc_masked, (x_min, x_max), (y_min, y_max), *TOT_ABS_LIM, cmap="RdBu_r")

    tot_diff = (tot_cyc_arr - tot_no_arr).astype(float)
    tot_diff[bg_mask] = np.nan  # mask background on the diff panel
    im5, new_x5, new_y5 = draw_field(ax5, tot_diff, (x_min, x_max), (y_min, y_max), *TOT_DIFF_LIM, cmap="RdBu_r")
    if P_TOT in ds:
        overlay_stipple(ax5, ds[P_TOT].values, (x_min, x_max), (y_min, y_max), new_x5, new_y5, thresh=0.05, step=2)

    # ---------- Count triplet (already masked) ----------
    ax6, ax7, ax8 = axes[r, 6], axes[r, 7], axes[r, 8]

    cnt_cyc_masked = cnt_cyc_all.copy()
    cnt_no_masked  = cnt_no_all.copy()
    cnt_cyc_masked[bg_mask] = np.nan
    cnt_no_masked[bg_mask]  = np.nan

    im6, _, _ = draw_field(ax6, cnt_cyc_masked, (x_min, x_max), (y_min, y_max), *CNT_ABS_LIM, cmap="Reds", extend="max")
    im7, _, _ = draw_field(ax7, cnt_no_masked,  (x_min, x_max), (y_min, y_max), *CNT_ABS_LIM, cmap="Reds", extend="max")

    cnt_diff = (cnt_cyc_all - cnt_no_all).astype(float)
    cnt_diff[bg_mask] = np.nan
    im8, new_x8, new_y8 = draw_field(ax8, cnt_diff, (x_min, x_max), (y_min, y_max), *CNT_DIFF_LIM, cmap="RdBu_r")
    if P_CNT in ds:
        overlay_stipple(ax8, ds[P_CNT].values, (x_min, x_max), (y_min, y_max), new_x8, new_y8, thresh=0.05, step=2)

    # ---------- Column titles (top row) ----------
    if r == 0:
        for c, title in enumerate(col_titles):
            axes[0, c].set_title(title, fontsize=16, pad=12)

        # keep the first-row mappables for shared colorbars
        col_im[0] = im0; col_im[1] = im1; col_im[2] = im2
        col_im[3] = im3; col_im[4] = im4; col_im[5] = im5
        col_im[6] = im6; col_im[7] = im7; col_im[8] = im8

    # ---------- Row label (season title with global adjustable horizontal offset) ----------
    pos = axes[r, 0].get_position()
    base_x = pos.x0 - 0.08  # original anchor
    fig.text(base_x + SEASON_LABEL_DX, pos.y0 + pos.height/2,
             row_titles[season],
             rotation=90, fontsize=18, va="center", ha="center")

    # ---------- Panel letters ----------
    for c in range(9):
        axes[r, c].text(0.97, 0.05, f"{chr(letter_code)})",
                        transform=axes[r, c].transAxes,
                        fontsize=14, fontweight="bold",
                        ha="right", va="bottom", color="black")
        letter_code += 1

# ================== SHARED COLORBARS (one per column) ==================
labels = [
    "Mean thickness (cm/day) — No Cyclones",
    "Mean thickness (cm/day) — With Cyclones",
    "Thickness diff (cm/day)",
    "Total thickness (cm) — No Cyclones",
    "Total thickness (cm) — With Cyclones",
    "Total thickness diff (cm)",
    "Days with Cyclones",
    "Days without Cyclones",
    "Count diff (days)",
]
fmt_str = {
    0: '%.1f', 1: '%.1f', 2: '%.1f',
    3: '%.0f', 4: '%.0f', 5: '%.0f',
    6: '%.0f', 7: '%.0f', 8: '%.0f',
}
for c in range(9):
    mappable = col_im[c]
    if mappable is None:
        continue
    col_axes = [axes[r, c] for r in range(3)]
    cb = fig.colorbar(
        mappable,
        ax=col_axes,
        orientation="vertical",
        fraction=0.025,
        pad=0.01,
        shrink=0.9
    )
    cb.set_label(labels[c], fontsize=12)
    cb.ax.tick_params(labelleft=False, labelright=True, labelsize=11)
    cb.ax.yaxis.set_label_position('right')
    cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt_str[c]))

# ================== SAVE ==================
out_png = os.path.join(data_dir, "Map_All_Seasons_Thickdiff_OVERALL_IMPACT.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.show()











# =====================================================================================
# PLOT 3 — 3 SEASONS × 4 PANELS: BASELINE MEAN, MEAN DIFF, TOTAL BASELINE, TOTAL DIFF (%)
# -------------------------------------------------------------------------------------
# Purpose:
#   Same layout as PLOT 2, but Column 4 is expressed as a percentage contribution:
#     Col 1: A = mean no-cyclone (cm/day)
#     Col 2: C = mean diff (cycl−no) (cm/day) + stippling with P_MEAN
#     Col 3: A × (G+H) = total baseline (cm)
#     Col 4: Percent = 100 * (C×G) / [(C×G) + (A×(G+H))]  (%)
#          + stippling using P_TOT (same test you already computed for totals)
#
# Inputs:
#   - Same STEP 2 NetCDFs as above

# Output:
#   - PNG saved as:
#       Map_All_Seasons_Thickdiff_OVERALL_IMPACT_4cols_PCT_with_PTOT.png
# =====================================================================================


############## LAST STEP: MEAN NO CYCLONES, THICK DIFF, TOTAL BASELINE, TOTAL DIFF



import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ================== SETTINGS ==================
hatch_color = "slategrey"

# ================== PATHS ==================
data_dir = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"
files = {
    "NovDec":    os.path.join(data_dir, "Thick_DIFF_NovDec_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "JanApr":    os.path.join(data_dir, "Thick_DIFF_JanApr_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "MayJunJul": os.path.join(data_dir, "Thick_DIFF_MayJunJul_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
}

# ================== VARIABLE KEYS ==================
V_MEAN_NO   = "mean_Thickdiff_no_cyclone"      # cm/day (A)
V_MEAN_CYC  = "mean_Thickdiff_cyclone"         # cm/day
V_TOT_NO    = "total_Thickdiff_no_cyclone"     # cm
V_TOT_CYC   = "total_Thickdiff_cyclone"        # cm
V_CNT_NO    = "count_no_cyclone_days"          # days (H)
V_CNT_CYC   = "count_cyclone_days"             # days (G)

P_MEAN = "pvalue_mean_cyc_vs_nocyc"            # used on Column 2 (C)
P_TOT  = "pvalue_total_cyc_vs_nocyc"           # used on Column 4 (C × G)

# ================== TITLES ==================
row_titles = {
    "NovDec":    "Freeze-up Season (Nov–Dec)",
    "JanApr":    "Ice-Covered Season (Jan–Apr)",
    "MayJunJul": "Break-up Season (May–Jul)",
}


col_titles = [
    "Mean thickness (no Cyclones)",   # Col 1
    "Thickness difference (cyclones minus no cyclones", # Col 2
    "Total baseline (mean x all days)",                 # Col 3
    "Total difference (difference x cyclone days",     # Col 4
]



# ================== COLOR LIMITS ==================
# Col 1–2 are cm/day; Col 3–4 are cm
MEAN_ABS_LIM  = (-3.0, 3.0)      # cm/day (A)
MEAN_DIFF_LIM = (-1.0, 1.0)      # cm/day (C)
TOT_ABS_LIM   = (-220.0, 220.0)  # cm (A × (G+H))
TOT_DIFF_LIM  = (-50.0, 50.0)    # cm (C × G)

# ================== SEASON LABEL OFFSET ==================
SEASON_LABEL_DX = -0.05  # figure coords; +right, -left

# ================== HELPERS ==================
def cmap_with_transparent_bad(name="RdBu_r"):
    """Return a copy of the colormap with transparent color for NaNs."""
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad((1, 1, 1, 0))  # transparent NaNs; use (1,1,1,1) for solid white
    return cmap

def crop_bbox(da):
    """Tight crop around finite data for faster, cleaner plotting."""
    mask = np.isfinite(da.values)
    if not mask.any():
        Ny, Nx = da.shape
        return 0, Nx-1, 0, Ny-1
    yy, xx = np.where(mask)
    return xx.min(), xx.max(), yy.min(), yy.max()

def draw_field(ax, arr2d, x_range, y_range, vmin, vmax, cmap, levels=17, extend="both"):
    """Apply transpose + vertical flip to match the map orientation."""
    x0, x1 = x_range; y0, y1 = y_range
    A = arr2d[y0:y1+1, x0:x1+1].T
    A = np.flipud(A)
    new_x = np.arange(x0, x1+1)[::-1]  # vertical axis in the plot
    new_y = np.arange(y0, y1+1)        # horizontal axis in the plot
    levs = np.linspace(vmin, vmax, levels)
    im = ax.contourf(new_y, new_x, A, levels=levs, cmap=cmap, extend=extend, zorder=1)
    ax.set_aspect("equal"); ax.axis("off")
    return im, new_x, new_y

def overlay_stipple_exact(ax, pval2d, x_range, y_range, new_x, new_y):
    """
    Match your example exactly:
      levels=[-inf, 0.05], colors=['none'], hatches=['.'], alpha=1
      then set facecolor='none', edgecolor=hatch_color, linewidth=1 on collections
    """
    x0, x1 = x_range; y0, y1 = y_range
    sub = pval2d[y0:y1+1, x0:x1+1].T
    sub = np.flipud(sub)

    ov = ax.contourf(
        new_y, new_x, sub,
        levels=[-np.inf, 0.05],
        colors=["none"],
        hatches=["."],
        alpha=1
    )
    if hasattr(ov, "collections"):
        for coll in ov.collections:
            coll.set_facecolor("none")
            coll.set_edgecolor(hatch_color)
            coll.set_linewidth(1)
    else:
        ov.set_facecolor("none")
        ov.set_edgecolor(hatch_color)
        ov.set_linewidth(1)

# ================== FIGURE LAYOUT (3 rows × 4 cols) ==================
row_order = ["NovDec", "JanApr", "MayJunJul"]
fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 16), constrained_layout=True)
letter_code = ord("a")

# keep one mappable per column for shared colorbars
col_im = [None] * 4

# Use cmap with transparent NaNs
base_cmap = cmap_with_transparent_bad("RdBu_r")

for r, season in enumerate(row_order):
    ds = xr.open_dataset(files[season])

    # Crop on mean no-cyclone
    x_min, x_max, y_min, y_max = crop_bbox(ds[V_MEAN_NO])

    # ---------- Background mask ----------
    cnt_cyc_all = ds[V_CNT_CYC].values.astype(float)  # G
    cnt_no_all  = ds[V_CNT_NO].values.astype(float)   # H
    cnt_sum_all = cnt_cyc_all + cnt_no_all            # G + H
    bg_mask = (cnt_sum_all == 0)

    # ---------- Column 1: A (cm/day) ----------
    A = ds[V_MEAN_NO].values.astype(float)
    A[bg_mask] = np.nan
    ax0 = axes[r, 0]
    im0, new_x0, new_y0 = draw_field(ax0, A, (x_min, x_max), (y_min, y_max), *MEAN_ABS_LIM, cmap=base_cmap)

    # ---------- Column 2: C (cm/day) ----------
    C = (ds[V_MEAN_CYC] - ds[V_MEAN_NO]).values.astype(float)
    C[bg_mask] = np.nan  # ensure background is transparent
    ax1 = axes[r, 1]
    im1, new_x1, new_y1 = draw_field(ax1, C, (x_min, x_max), (y_min, y_max), *MEAN_DIFF_LIM, cmap=base_cmap)
    # p-value hatching for Column 2
    if P_MEAN in ds:
        overlay_stipple_exact(ax1, ds[P_MEAN].values, (x_min, x_max), (y_min, y_max), new_x1, new_y1)

    # ---------- Column 3: A × (G + H) → cm ----------
    A_scaled = (A * cnt_sum_all).astype(float)
    A_scaled[bg_mask] = np.nan
    ax2 = axes[r, 2]
    im2, new_x2, new_y2 = draw_field(ax2, A_scaled, (x_min, x_max), (y_min, y_max), *TOT_ABS_LIM, cmap=base_cmap)

    # ---------- Column 4: C × G → cm ----------
    C_scaled = (C * cnt_cyc_all).astype(float)
    C_scaled[bg_mask] = np.nan
    ax3 = axes[r, 3]
    im3, new_x3, new_y3 = draw_field(ax3, C_scaled, (x_min, x_max), (y_min, y_max), *TOT_DIFF_LIM, cmap=base_cmap)
    # NEW: p-value hatching for Column 4 using P_TOT
    if P_TOT in ds:
        overlay_stipple_exact(ax3, ds[P_TOT].values, (x_min, x_max), (y_min, y_max), new_x3, new_y3)

    # ---------- Top titles & keep first-row mappables ----------
    if r == 0:
        for c, title in enumerate(col_titles):
            axes[0, c].set_title(title, fontsize=16, pad=12)
        col_im[0] = im0
        col_im[1] = im1
        col_im[2] = im2
        col_im[3] = im3

    # ---------- Row label (season) ----------
    pos = axes[r, 0].get_position()
    base_x = pos.x0 - 0.08
    fig.text(base_x + SEASON_LABEL_DX, pos.y0 + pos.height/2,
             row_titles[season],
             rotation=90, fontsize=18, va="center", ha="center")

    # ---------- Panel letters ----------
    for c in range(4):
        axes[r, c].text(0.97, 0.05, f"{chr(letter_code)})",
                        transform=axes[r, c].transAxes,
                        fontsize=14, fontweight="bold",
                        ha="right", va="bottom", color="black")
        letter_code += 1

# ================== SHARED COLORBARS (one per column) ==================
labels = [
    "Mean thickness (no Cyclones)",   # Col 1
    "Thickness difference (cyclones minus no cyclones)",                 # Col 2
    "Total baseline (mean x all days)",                        # Col 3
    "Total difference (difference x cyclone days)",                              # Col 4
]


labels = [
    "Mean (cm/day)",   # Col 1
    "Diff (cm/day)",                 # Col 2
    "Total (cm)",                        # Col 3
    "Total diff (cm)",                   # Col 4 
]


fmt_str = {0: '%.1f', 1: '%.1f', 2: '%.0f', 3: '%.0f'}

for c in range(4):
    mappable = col_im[c]
    if mappable is None:
        continue
    col_axes = [axes[r, c] for r in range(3)]
    cb = fig.colorbar(
        mappable,
        ax=col_axes,
        orientation="vertical",
        fraction=0.035,
        pad=0.02,
        shrink=0.95
    )
    cb.set_label(labels[c], fontsize=12)
    cb.ax.tick_params(labelleft=False, labelright=True, labelsize=11)
    cb.ax.yaxis.set_label_position('right')
    cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt_str[c]))


out_png = os.path.join(data_dir, "Map_All_Seasons_Thickdiff_OVERALL_IMPACT_4cols_with_PTOT.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.show()





############################ TOTAL CUMULATIVE IN PERCENTAGE



import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ================== SETTINGS ==================
hatch_color = "slategrey"

# ================== PATHS ==================
data_dir = "/Volumes/Theseus/PIOMAS_OVERALL_IMPACT"
files = {
    "NovDec":    os.path.join(data_dir, "Thick_DIFF_NovDec_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "JanApr":    os.path.join(data_dir, "Thick_DIFF_JanApr_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
    "MayJunJul": os.path.join(data_dir, "Thick_DIFF_MayJunJul_1979-2023_mean_and_P-Value_OVERALL_IMPACT_TEST.nc"),
}

# ================== VARIABLE KEYS ==================
V_MEAN_NO   = "mean_Thickdiff_no_cyclone"      # cm/day (A)
V_MEAN_CYC  = "mean_Thickdiff_cyclone"         # cm/day
V_TOT_NO    = "total_Thickdiff_no_cyclone"     # cm
V_TOT_CYC   = "total_Thickdiff_cyclone"        # cm
V_CNT_NO    = "count_no_cyclone_days"          # days (H)
V_CNT_CYC   = "count_cyclone_days"             # days (G)

P_MEAN = "pvalue_mean_cyc_vs_nocyc"            # used on Column 2 (C)
P_TOT  = "pvalue_total_cyc_vs_nocyc"           # used on last column (same C×G test you already have)

# ================== TITLES ==================
row_titles = {
    "NovDec":    "Freeze-up Season (Nov–Dec)",
    "JanApr":    "Ice-Covered Season (Jan–Apr)",
    "MayJunJul": "Break-up Season (May–Jul)",
}




col_titles = [
    "Mean thickness (no Cyclones)",   # Col 1
    "Thickness difference (cyclones minus no cyclones)",                 # Col 2
    "Total baseline (mean x all days)",                        # Col 3
    "Total difference in % (difference x cyclone days)",                              # Col 4
]



# ================== COLOR LIMITS ==================
# Col 1–2 are cm/day; Col 3 is cm; Col 4 is %
MEAN_ABS_LIM  = (-3.0, 3.0)      # cm/day (A)
MEAN_DIFF_LIM = (-1.0, 1.0)      # cm/day (C)
TOT_ABS_LIM   = (-220.0, 220.0)  # cm (A × (G+H))
PCT_LIM       = (-100.0, 100.0)  # % (NEW)

# ================== SEASON LABEL OFFSET ==================
SEASON_LABEL_DX = -0.05  # figure coords; +right, -left

# ================== HELPERS ==================
def cmap_with_transparent_bad(name="RdBu_r"):
    """Return a copy of the colormap with transparent color for NaNs."""
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad((1, 1, 1, 0))  # transparent NaNs
    return cmap

def crop_bbox(da):
    """Tight crop around finite data for faster, cleaner plotting."""
    mask = np.isfinite(da.values)
    if not mask.any():
        Ny, Nx = da.shape
        return 0, Nx-1, 0, Ny-1
    yy, xx = np.where(mask)
    return xx.min(), xx.max(), yy.min(), yy.max()

def draw_field(ax, arr2d, x_range, y_range, vmin, vmax, cmap, levels=17, extend="both"):
    """Apply transpose + vertical flip to match the map orientation."""
    x0, x1 = x_range; y0, y1 = y_range
    A = arr2d[y0:y1+1, x0:x1+1].T
    A = np.flipud(A)
    new_x = np.arange(x0, x1+1)[::-1]
    new_y = np.arange(y0, y1+1)
    levs = np.linspace(vmin, vmax, levels)
    im = ax.contourf(new_y, new_x, A, levels=levs, cmap=cmap, extend=extend, zorder=1)
    ax.set_aspect("equal"); ax.axis("off")
    return im, new_x, new_y

def overlay_stipple_exact(ax, pval2d, x_range, y_range, new_x, new_y):
    x0, x1 = x_range; y0, y1 = y_range
    sub = pval2d[y0:y1+1, x0:x1+1].T
    sub = np.flipud(sub)

    ov = ax.contourf(
        new_y, new_x, sub,
        levels=[-np.inf, 0.05],
        colors=["none"],
        hatches=["."],
        alpha=1
    )
    if hasattr(ov, "collections"):
        for coll in ov.collections:
            coll.set_facecolor("none")
            coll.set_edgecolor(hatch_color)
            coll.set_linewidth(1)
    else:
        ov.set_facecolor("none")
        ov.set_edgecolor(hatch_color)
        ov.set_linewidth(1)

# ================== FIGURE LAYOUT (3 rows × 4 cols) ==================
row_order = ["NovDec", "JanApr", "MayJunJul"]
fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 16), constrained_layout=True)
letter_code = ord("a")

# keep one mappable per column for shared colorbars
col_im = [None] * 4

# Use cmap with transparent NaNs
base_cmap = cmap_with_transparent_bad("RdBu_r")

for r, season in enumerate(row_order):
    ds = xr.open_dataset(files[season])

    # Crop on mean no-cyclone
    x_min, x_max, y_min, y_max = crop_bbox(ds[V_MEAN_NO])

    # ---------- Background mask ----------
    cnt_cyc_all = ds[V_CNT_CYC].values.astype(float)  # G
    cnt_no_all  = ds[V_CNT_NO].values.astype(float)   # H
    cnt_sum_all = cnt_cyc_all + cnt_no_all            # G + H
    bg_mask = (cnt_sum_all == 0)

    # ---------- Column 1: A (cm/day) ----------
    A = ds[V_MEAN_NO].values.astype(float)
    A[bg_mask] = np.nan
    ax0 = axes[r, 0]
    im0, new_x0, new_y0 = draw_field(ax0, A, (x_min, x_max), (y_min, y_max), *MEAN_ABS_LIM, cmap=base_cmap)

    # ---------- Column 2: C (cm/day) ----------
    C = (ds[V_MEAN_CYC] - ds[V_MEAN_NO]).values.astype(float)
    C[bg_mask] = np.nan
    ax1 = axes[r, 1]
    im1, new_x1, new_y1 = draw_field(ax1, C, (x_min, x_max), (y_min, y_max), *MEAN_DIFF_LIM, cmap=base_cmap)
    if P_MEAN in ds:
        overlay_stipple_exact(ax1, ds[P_MEAN].values, (x_min, x_max), (y_min, y_max), new_x1, new_y1)

    # ---------- Column 3: A × (G + H) → cm ----------
    A_scaled = (A * cnt_sum_all).astype(float)
    A_scaled[bg_mask] = np.nan
    ax2 = axes[r, 2]
    im2, new_x2, new_y2 = draw_field(ax2, A_scaled, (x_min, x_max), (y_min, y_max), *TOT_ABS_LIM, cmap=base_cmap)

   



    # ---------- Column 4: 100 * (C×G) / [(C×G) + (A×(G+H))] → % ----------
    C_scaled = (C * cnt_cyc_all).astype(float)   # C×G (cm)
    C_scaled[bg_mask] = np.nan

    denom = (C_scaled + A_scaled).astype(float)
    pct = np.full_like(denom, np.nan, dtype=float)
    valid = np.isfinite(denom) & (denom != 0) & np.isfinite(C_scaled)
    pct[valid] = 100.0 * C_scaled[valid] / denom[valid]
    pct[bg_mask] = np.nan





   

    ax3 = axes[r, 3]
    im3, new_x3, new_y3 = draw_field(ax3, pct, (x_min, x_max), (y_min, y_max), *PCT_LIM, cmap=base_cmap)
    if P_TOT in ds:
        overlay_stipple_exact(ax3, ds[P_TOT].values, (x_min, x_max), (y_min, y_max), new_x3, new_y3)

    # ---------- Top titles & keep first-row mappables ----------
    if r == 0:
        for c, title in enumerate(col_titles):
            axes[0, c].set_title(title, fontsize=16, pad=12)
        col_im[0] = im0
        col_im[1] = im1
        col_im[2] = im2
        col_im[3] = im3

    # ---------- Row label (season) ----------
    pos = axes[r, 0].get_position()
    base_x = pos.x0 - 0.09
    fig.text(base_x + SEASON_LABEL_DX, pos.y0 + pos.height/2,
             row_titles[season],
             rotation=90, fontsize=18, va="center", ha="center")

    # ---------- Panel letters ----------
    for c in range(4):
        axes[r, c].text(0.97, 0.05, f"{chr(letter_code)})",
                        transform=axes[r, c].transAxes,
                        fontsize=14, fontweight="bold",
                        ha="right", va="bottom", color="black")
        letter_code += 1

# ================== SHARED COLORBARS (one per column) ==================
labels = [
    "Mean (cm/day)",   # Col 1
    "Diff (cm/day)",                 # Col 2
    "Total (cm)",                        # Col 3
    "Total diff (%)",                   # Col 4 
]
fmt_str = {0: '%.1f', 1: '%.1f', 2: '%.0f', 3: '%.0f'}

for c in range(4):
    mappable = col_im[c]
    if mappable is None:
        continue
    col_axes = [axes[r, c] for r in range(3)]
    cb = fig.colorbar(
        mappable,
        ax=col_axes,
        orientation="vertical",
        fraction=0.035,
        pad=0.02,
        shrink=0.95
    )
    cb.set_label(labels[c], fontsize=12)
    cb.ax.tick_params(labelleft=False, labelright=True, labelsize=11)
    cb.ax.yaxis.set_label_position('right')
    cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt_str[c]))


out_png = os.path.join(data_dir, "Map_All_Seasons_Thickdiff_OVERALL_IMPACT_4cols_PCT_with_PTOT.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.show()
