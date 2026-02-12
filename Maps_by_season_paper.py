#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 28 14:08:18 2025

@author: anacardosodejesus
"""






# =====================================================================================
# FIGURE SCRIPT 1 — SIC (NSIDC) + Temperature (925 hPa) + 10 m Wind + SSHF + SSRD
# -------------------------------------------------------------------------------------
# Purpose:
#   Create ONE multi-row, multi-column figure PER SEASON (NovDec, JanApr, MayJunJul)
#   showing:
#     Row 1: SIC tendency (NSIDC)  [No Cyclones, Cyclones West−None, Cyclones East−None]
#     Row 2: Temperature (925 hPa) + 10 m wind vectors overlay (ERA5)
#     Row 3: SSHF (ERA5)
#     Row 4: SSRD (ERA5)
#
# Inputs (seasonal aggregated NetCDFs; years 1979–2023 already combined in these files):
#   - SIC (NSIDC):  TT_SIC_DIFF_NSIDC_MEAN_{season}.nc
#       variables: mean_none, mean_west, mean_east, p_none_west, p_none_east
#   - Temperature: TT_Temperature_{season}.nc
#       variables: mean_none, mean_west, mean_east, p_none_west, p_none_east
#   - Wind:        T_TEST_HorizontalWind_{season}.nc
#       variables: mean_U_none/west/east, mean_V_none/west/east
#   - SSHF:        TT_SSHF_MEAN_{season}.nc
#       variables: mean_none, mean_west, mean_east, p_none_west, p_none_east
#   - SSRD:        TT_SSRD_MEAN_{season}.nc
#       variables: mean_none, mean_west, mean_east, p_none_west, p_none_east
#
# Display logic:
#   - Columns = [No Cyclones, Cyclones West, Cyclones East]
#   - For cyclone columns, plot (group_mean − mean_none); for No Cyclones plot absolute mean.
#   - SIC is converted to %/day by multiplying by 100.
#   - P-value hatching: where p < 0.05 (t-test), overlay "..." hatches with hatch_color.
#   - Wind vectors are overlaid ONLY on the Temperature row using seasonal mean U/V.
#
# 
# Outputs:
#   Saves one PNG per season in sic_dir with filename:
#     SIC_row1__TempWind_row2__SSHF_row3__SSRD_row4__{season}.png
# =====================================================================================





################ SIC - TEMP - SSHF - SSRD


import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

hatch_color = "slategrey"


SEASON_LABEL_DY = -0.01   # Add to centered vertical position of season label (figure coords). +up, -down.
QUIVERKEY_X  = 0.25       # Horizontal position of the 10 m/s quiver key (axes coords, 0..1). Left/right only.
QUIVER_SCALE = 58.0       # quiver scale


# SIC
sic_dir = "/Volumes/Theseus/T_TEST_SICDIFF_NSIDC"
sic_files = {
    "JanApr":    os.path.join(sic_dir, "TT_SIC_DIFF_NSIDC_MEAN_JanApr.nc"),
    "MayJunJul": os.path.join(sic_dir, "TT_SIC_DIFF_NSIDC_MEAN_MayJunJul.nc"),
    "NovDec":    os.path.join(sic_dir, "TT_SIC_DIFF_NSIDC_MEAN_NovDec.nc"),
}
# Temperature
temp_dir = "/Volumes/Theseus/T_TEST_Temperature"
temp_files = {
    "JanApr":    os.path.join(temp_dir, "TT_Temperature_JanApr.nc"),
    "MayJunJul": os.path.join(temp_dir, "TT_Temperature_MayJunJul.nc"),
    "NovDec":    os.path.join(temp_dir, "TT_Temperature_NovDec.nc"),
}
# Wind
wind_dir = "/Volumes/Theseus/T_TEST_Horizontal_Wind"
wind_files = {
    "JanApr":    os.path.join(wind_dir, "T_TEST_HorizontalWind_JanApr.nc"),
    "MayJunJul": os.path.join(wind_dir, "T_TEST_HorizontalWind_MayJunJul.nc"),
    "NovDec":    os.path.join(wind_dir, "T_TEST_HorizontalWind_NovDec.nc"),
}
# SSHF
sshf_dir = "/Volumes/Theseus/T_TEST_SSHF_W_m"
sshf_files = {
    "JanApr":    os.path.join(sshf_dir, "TT_SSHF_MEAN_JanApr.nc"),
    "MayJunJul": os.path.join(sshf_dir, "TT_SSHF_MEAN_MayJunJul.nc"),
    "NovDec":    os.path.join(sshf_dir, "TT_SSHF_MEAN_NovDec.nc"),
}




# SSRD 
ssrd_dir = "/Volumes/Theseus/T_TEST_SSRD" 
ssrd_files = { "JanApr": os.path.join(ssrd_dir, "TT_SSRD_MEAN_JanApr.nc"), 
              "MayJunJul": os.path.join(ssrd_dir, "TT_SSRD_MEAN_MayJunJul.nc"), 
              "NovDec": os.path.join(ssrd_dir, "TT_SSRD_MEAN_NovDec.nc"), }

# ====== PANEL CONFIG ======
mean_vars = ["mean_none", "mean_west", "mean_east"]

p_value_mapping = {
    "mean_west": "p_none_west",
    "mean_east": "p_none_east",
}

custom_titles_v = {
    "mean_none": "No Cyclones",
    "mean_west": "Cyclones West",
    "mean_east": "Cyclones East",
}

figure_titles = {
    "JanApr":    "Ice-Covered Season (Jan–Apr)",
    "MayJunJul": "Break-up Season (May–Jul)",
    "NovDec":    "Freeze-up Season (Nov–Dec)",
}

# ====== COLOR LIMITS ======
# SIC (%/day)
sic_common_vmin_max = {"vmin": -3, "vmax": 3}
sic_diff_vmin, sic_diff_vmax = -1, 1

# Temperature (°C)
temp_common_vmin_max = {"vmin": -20, "vmax": 20}
temp_diff_vmin, temp_diff_vmax = -3, 3

# SSHF (W m^-2)
sshf_common_vmin_max = {"vmin": -12, "vmax": 12}
sshf_diff_vmin, sshf_diff_vmax = -6, 6

# SSRD (W m^-2) — absolute uses Reds with dynamic vmin up to fixed vmax; diffs use RdBu_r
ssrd_common_vmax = 95
ssrd_diff_vmin, ssrd_diff_vmax = -8, 8

# ====== QUIVER SETTINGS ======
arrow_step   = 6
quiver_width = 0.004
headlength   = 4.0
headwidth    = 4.5
key_speed    = 10.0  # m/s

# ====== SEASON LABEL OFFSETS (left offset style only) ======
season_offsets = {"NovDec": 0.03, "JanApr": -0.02, "MayJunJul": -0.05}

# ====== ORDER: separate figure per season ======
season_order = ["NovDec", "JanApr", "MayJunJul"]

for season in season_order:
    # Open datasets
    ds_sic  = xr.open_dataset(sic_files[season])   # SIC
    ds_temp = xr.open_dataset(temp_files[season])  # Temperature
    ds_wind = xr.open_dataset(wind_files[season])  # Wind
    ds_sshf = xr.open_dataset(sshf_files[season])  # SSHF
    ds_ssrd = xr.open_dataset(ssrd_files[season])  # SSRD

    # Bounding box from SIC mean_none
    mask = np.isfinite(ds_sic["mean_none"].values)
    y_idx, x_idx = np.where(mask)
    x_min, x_max = x_idx.min(), x_idx.max()
    y_min, y_max = y_idx.min(), y_idx.max()

    nrows, ncols = 4, len(mean_vars)  # 4 rows: SIC, Temp+Wind, SSHF, SSRD
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(7.5, 8.5), constrained_layout=True)

    # Row mappables (No Cyclones + Cyclone panels) for colorbars
    row0_im_none = row0_im_regions = None  # SIC
    row1_im_none = row1_im_regions = None  # Temperature
    row2_im_none = row2_im_regions = None  # SSHF
    row3_im_none = row3_im_regions = None  # SSRD

    for i, var in enumerate(mean_vars):
        # Shared coords per panel
        new_x = ds_sic["x"][x_min:x_max+1][::-1]
        new_y = ds_sic["y"][y_min:y_max+1]

        # =========================
        # ROW 1: SIC (filled)
        # =========================
        ax_sic = axes[0, i]
        if var != "mean_none":
            sic_da = (ds_sic[var] - ds_sic["mean_none"]) * 100.0
            vmin_s, vmax_s = sic_diff_vmin, sic_diff_vmax
        else:
            sic_da = ds_sic[var] * 100.0
            vmin_s, vmax_s = sic_common_vmin_max["vmin"], sic_common_vmin_max["vmax"]

        sic_data = sic_da.values[y_min:y_max+1, x_min:x_max+1].T
        sic_data = np.flipud(sic_data)

        levels_sic = np.linspace(vmin_s, vmax_s, 17)
        im_sic = ax_sic.contourf(new_y, new_x, sic_data, levels=levels_sic, cmap="RdBu_r", extend="both")

        if var == "mean_none":
            row0_im_none = im_sic
        elif row0_im_regions is None:
            row0_im_regions = im_sic

        # p<0.05 hatching for SIC diffs
        pkey = p_value_mapping.get(var)
        if pkey in ds_sic:
            pdat = ds_sic[pkey].values[y_min:y_max+1, x_min:x_max+1].T
            pdat = np.flipud(pdat)
            ov = ax_sic.contourf(
                new_y, new_x, pdat,
                levels=[-np.inf, 0.05],
                colors=["none"],
                hatches=["..."],
                alpha=0.4
            )
            if hasattr(ov, "collections"):
                for coll in ov.collections:
                    coll.set_facecolor("none")
                    coll.set_edgecolor(hatch_color)
                    coll.set_linewidth(0.8)
            else:
                ov.set_facecolor("none")
                ov.set_edgecolor(hatch_color)
                ov.set_linewidth(0.8)

        ax_sic.set_aspect('equal')
        ax_sic.axis("off")

        # Titles on top row (column headers)
        title = custom_titles_v[var]
        if var != "mean_none":
            title += "\n minus No Cyclones"
        ax_sic.set_title(title, fontsize=10, pad=60)

        # Panel letter (Row 1 → a,b,c)
        letter = chr(ord('a') + 0*len(mean_vars) + i)
        ax_sic.text(0.95, 0.05, f"{letter})", transform=ax_sic.transAxes,
                    fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

        # =========================
        # ROW 2: Temperature + Wind
        # =========================
        ax_tw = axes[1, i]
        if var != "mean_none":
            t_da = ds_temp[var] - ds_temp["mean_none"]
            vmin_t, vmax_t = temp_diff_vmin, temp_diff_vmax
        else:
            t_da = ds_temp[var]
            vmin_t, vmax_t = temp_common_vmin_max["vmin"], temp_common_vmin_max["vmax"]

        t_data = t_da.values[y_min:y_max+1, x_min:x_max+1].T
        t_data = np.flipud(t_data)

        levels_t = np.linspace(vmin_t, vmax_t, 17)
        im_temp = ax_tw.contourf(new_y, new_x, t_data, levels=levels_t, cmap="RdBu_r", extend="both")

        if var == "mean_none":
            row1_im_none = im_temp
        elif row1_im_regions is None:
            row1_im_regions = im_temp

        # p<0.05 hatching for Temperature diffs (if present)
        if var != "mean_none":
            pkey_t = p_value_mapping.get(var)  # "p_none_west" or "p_none_east"
            if pkey_t in ds_temp:
                pdat_t = ds_temp[pkey_t].values[y_min:y_max+1, x_min:x_max+1].T
                pdat_t = np.flipud(pdat_t)
                ovt = ax_tw.contourf(
                    new_y, new_x, pdat_t,
                    levels=[-np.inf, 0.05],
                    colors=["none"],
                    hatches=["..."],
                    alpha=0.4
                )
                if hasattr(ovt, "collections"):
                    for coll in ovt.collections:
                        coll.set_facecolor("none")
                        coll.set_edgecolor(hatch_color)
                        coll.set_linewidth(0.8)
                else:
                    ovt.set_facecolor("none")
                    ovt.set_edgecolor(hatch_color)
                    ovt.set_linewidth(0.8)

        # Wind overlay
        suffix = {"mean_none": "none", "mean_west": "west", "mean_east": "east"}.get(var, "none")
        U = ds_wind[f"mean_U_{suffix}"].values[y_min:y_max+1, x_min:x_max+1].T
        V = ds_wind[f"mean_V_{suffix}"].values[y_min:y_max+1, x_min:x_max+1].T
        U = np.flipud(U); V = np.flipud(V)

        Q = ax_tw.quiver(
            new_y.values[::arrow_step], new_x.values[::arrow_step],
            U[::arrow_step, ::arrow_step], V[::arrow_step, ::arrow_step],
            scale=QUIVER_SCALE,
            scale_units='width',
            width=quiver_width, headwidth=headwidth, headlength=headlength, pivot='middle'
        )
        if i == 0:
            ax_tw.quiverkey(Q, QUIVERKEY_X, 0.10, key_speed, f"{key_speed:.0f} m/s",
                            labelpos='E', coordinates='axes', fontproperties={'size': 5})

        ax_tw.set_aspect('equal')
        ax_tw.axis("off")

        # Panel letter (Row 2 → d,e,f)
        letter = chr(ord('a') + 1*len(mean_vars) + i)
        ax_tw.text(0.95, 0.05, f"{letter})", transform=ax_tw.transAxes,
                   fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

        # =========================
        # ROW 3: SSHF (filled)
        # =========================
        ax_ss = axes[2, i]
        if var != "mean_none":
            f_da = ds_sshf[var] - ds_sshf["mean_none"]
            vmin_f, vmax_f = sshf_diff_vmin, sshf_diff_vmax
        else:
            f_da = ds_sshf[var]
            vmin_f, vmax_f = sshf_common_vmin_max["vmin"], sshf_common_vmin_max["vmax"]

        f_data = f_da.values[y_min:y_max+1, x_min:x_max+1].T
        f_data = np.flipud(f_data)

        levels_f = np.linspace(vmin_f, vmax_f, 17)
        im_f = ax_ss.contourf(new_y, new_x, f_data, levels=levels_f, cmap="RdBu_r", extend="both")

        if var == "mean_none":
            row2_im_none = im_f
        elif row2_im_regions is None:
            row2_im_regions = im_f

        # p<0.05 hatching for SSHF diffs (if present)
        pkey_f = p_value_mapping.get(var)
        if pkey_f in ds_sshf:
            pdat_f = ds_sshf[pkey_f].values[y_min:y_max+1, x_min:x_max+1].T
            pdat_f = np.flipud(pdat_f)
            ovf = ax_ss.contourf(
                new_y, new_x, pdat_f,
                levels=[-np.inf, 0.05],
                colors=["none"],
                hatches=["..."],
                alpha=0.4
            )
            if hasattr(ovf, "collections"):
                for coll in ovf.collections:
                    coll.set_facecolor("none")
                    coll.set_edgecolor(hatch_color)
                    coll.set_linewidth(0.8)
            else:
                ovf.set_facecolor("none")
                ovf.set_edgecolor(hatch_color)
                ovf.set_linewidth(0.8)

        ax_ss.set_aspect('equal')
        ax_ss.axis("off")

        # Panel letter (Row 3 → g,h,i)
        letter = chr(ord('a') + 2*len(mean_vars) + i)
        ax_ss.text(0.95, 0.05, f"{letter})", transform=ax_ss.transAxes,
                   fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

        # =========================
        # ROW 4: SSRD 
        # =========================
        ax_sr = axes[3, i]
        if var != "mean_none":
            sr_da = ds_ssrd[var] - ds_ssrd["mean_none"]
            vmin_sr, vmax_sr = ssrd_diff_vmin, ssrd_diff_vmax
            cmap_sr = "RdBu_r"
            levels_sr = np.linspace(vmin_sr, vmax_sr, 17)
        else:
            sr_da = ds_ssrd[var]
            cmap_sr = "Reds"
            # dynamic lower bound up to a fixed common_vmax
            sr_data_tmp = sr_da.values[y_min:y_max+1, x_min:x_max+1].T
            sr_data_tmp = np.flipud(sr_data_tmp)
            vmin_eff = np.nanmin(sr_data_tmp)
            if not np.isfinite(vmin_eff):
                vmin_eff = ssrd_common_vmax - 1.0
            if vmin_eff >= ssrd_common_vmax:
                vmin_eff = ssrd_common_vmax - 1e-6
            levels_sr = np.linspace(vmin_eff, ssrd_common_vmax, 17)

        sr_data = sr_da.values[y_min:y_max+1, x_min:x_max+1].T
        sr_data = np.flipud(sr_data)

        im_sr = ax_sr.contourf(new_y, new_x, sr_data, levels=levels_sr, cmap=cmap_sr, extend="both")

        if var == "mean_none":
            row3_im_none = im_sr
        elif row3_im_regions is None:
            row3_im_regions = im_sr

        # p<0.05 hatching for SSRD diffs (if present)
        pkey_sr = p_value_mapping.get(var)
        if pkey_sr in ds_ssrd:
            pdat_sr = ds_ssrd[pkey_sr].values[y_min:y_max+1, x_min:x_max+1].T
            pdat_sr = np.flipud(pdat_sr)
            ovsr = ax_sr.contourf(
                new_y, new_x, pdat_sr,
                levels=[-np.inf, 0.05],
                colors=["none"],
                hatches=["..."],
                alpha=0.4
            )
            if hasattr(ovsr, "collections"):
                for coll in ovsr.collections:
                    coll.set_facecolor("none")
                    coll.set_edgecolor(hatch_color)
                    coll.set_linewidth(0.8)
            else:
                ovsr.set_facecolor("none")
                ovsr.set_edgecolor(hatch_color)
                ovsr.set_linewidth(0.8)

        ax_sr.set_aspect('equal')
        ax_sr.axis("off")

        # Panel letter (Row 4 → j,k,l)
        letter = chr(ord('a') + 3*len(mean_vars) + i)
        ax_sr.text(0.95, 0.05, f"{letter})", transform=ax_sr.transAxes,
                   fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

    # ====== COLORBARS — SAME PATTERN PER ROW ======
    # Row 1: SIC
    cbar_none_row1 = plt.colorbar(row0_im_none, ax=axes[0, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row1.set_label("SIC Tendency (%/day)", fontsize=10)
    cbar_none_row1.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row1.ax.yaxis.set_label_position('right')
    cbar_none_row1.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row1 = plt.colorbar(row0_im_regions, ax=axes[0, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row1.set_label("SIC Tendency (%/day)", fontsize=10)
    cbar_regions_row1.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row1.ax.yaxis.set_label_position('right')
    cbar_regions_row1.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 2: Temperature
    cbar_none_row2 = plt.colorbar(row1_im_none, ax=axes[1, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row2.set_label("Temperature (925 hPa) (°C)", fontsize=10)
    cbar_none_row2.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row2.ax.yaxis.set_label_position('right')
    cbar_none_row2.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row2 = plt.colorbar(row1_im_regions, ax=axes[1, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row2.set_label("Temperature (925 hPa) (°C)", fontsize=10)
    cbar_regions_row2.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row2.ax.yaxis.set_label_position('right')
    cbar_regions_row2.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 3: SSHF
    cbar_none_row3 = plt.colorbar(row2_im_none, ax=axes[2, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row3.set_label("SSHF (W m$^{-2}$)", fontsize=10)
    cbar_none_row3.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row3.ax.yaxis.set_label_position('right')
    cbar_none_row3.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row3 = plt.colorbar(row2_im_regions, ax=axes[2, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row3.set_label("SSHF (W m$^{-2}$)", fontsize=10)
    cbar_regions_row3.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row3.ax.yaxis.set_label_position('right')
    cbar_regions_row3.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 4: SSRD
    cbar_none_row4 = plt.colorbar(row3_im_none, ax=axes[3, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row4.set_label("SSRD (W m$^{-2}$)", fontsize=10)
    cbar_none_row4.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row4.ax.yaxis.set_label_position('right')
    cbar_none_row4.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row4 = plt.colorbar(row3_im_regions, ax=axes[3, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row4.set_label("SSRD (W m$^{-2}$)", fontsize=10)
    cbar_regions_row4.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row4.ax.yaxis.set_label_position('right')
    cbar_regions_row4.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # ====== SEASON LABEL — VERTICAL, CENTERED ON LEFT WITH ADJUST ======
    pos_top = axes[0, 0].get_position()
    pos_bottom = axes[-1, 0].get_position()
    y_top = pos_top.y0 + pos_top.height
    y_bottom = pos_bottom.y0
    y_center = 0.5 * (y_top + y_bottom) + SEASON_LABEL_DY

    x_left = pos_top.x0 - 0.14
    plt.gcf().text(
        x_left,
        y_center,
        figure_titles[season],
        rotation=90,
        fontsize=10,
        va='center',
        ha='center'
    )

    # Save one figure per season
    out_name = f"SIC_row1__TempWind_row2__SSHF_row3__SSRD_row4__{season}.png"
    output_file = os.path.join(sic_dir, out_name)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    ds_sic.close(); ds_temp.close(); ds_wind.close(); ds_sshf.close(); ds_ssrd.close()







# =====================================================================================
# FIGURE SCRIPT 2 — PIOMAS SIT Tendency + Advection + Convergence + Thermodynamic Term
# -------------------------------------------------------------------------------------
# Purpose:
#   Create ONE multi-row, multi-column figure PER SEASON (NovDec, JanApr, MayJunJul)
#   showing PIOMAS-derived thickness tendency and dynamic/thermo terms on the EASE grid:
#     Row 1: SIT tendency (Thickdiff; cm/day)
#     Row 2: Advection (cm/day)   + ice-motion vectors (u_motion, v_motion; m/s)
#     Row 3: Convergence (cm/day) + ice-motion vectors (u_motion, v_motion; m/s)
#     Row 4: Thermodynamic residual (cm/day)
#
# Inputs (seasonal aggregated NetCDFs; years 1979–2023 already combined):
#   - SIT tendency means/p-values:
#       T_TEST_PIOMAS_{season}_SICDIFF_THICKDIFF.nc
#         variables: mean_Thickdiff_none, mean_Thickdiff_cyclone_West/East,
#                    p_Thickdiff_none_vs_cyclone_West/East
#   - ADV/CONV/THERMO means/p-values:
#       T_TEST_PIOMAS_{season}_ADV_CONV_THERMO.nc
#         variables: mean_Adv_none/ cyclones, mean_Conv_none/ cyclones, mean_Thermo_none/ cyclones
#                    p_Adv_none_vs_*, p_Conv_none_vs_*, p_Thermo_none_vs_*
#   - Ice-motion vectors (for vector overlays in Rows 2–3):
#       T_TEST_PIOMAS_{season}_UV_MOTION.nc
#         variables: mean_u_motion_{group}, mean_v_motion_{group}
#         groups used here: none, cyclone_West, cyclone_East (plus North/South supported by helper)
#
# Display logic:
#   - Columns = [No Cyclones, Cyclones West, Cyclones East]
#   - For cyclone columns, plot (group_mean − mean_none); for No Cyclones plot absolute mean.
#   - P-value hatching: where p < 0.05 (Welch t-test), overlay "..." hatches with hatch_color.
#   - Ice-motion vectors are overlaid on Rows 2–3 using the matching group mean_u_motion/mean_v_motion.
# Outputs:
#   Saves one PNG per season in piomas_dir with filename:
#     SIT_row1__ADVplusUV_row2__ConvUV_row3__Thermo_row4__{season}.png
# =====================================================================================





######################### SIT - ADV - CONV - THERMO




import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

hatch_color = "slategrey"


SEASON_LABEL_DY = -0.01   # Add to centered vertical position of season label (figure coords). +up, -down.
QUIVERKEY_X     = 0.20    # Horizontal position of the quiver key (axes coords, 0..1). Left/right only.
QUIVER_SCALE    = 0.6     # smaller => longer arrows


piomas_dir = "/Volumes/Theseus/T_TEST_PIOMAS"

# SIT (thickness tendency)
sit_files = {
    "JanApr":    os.path.join(piomas_dir, "T_TEST_PIOMAS_JanApr_SICDIFF_THICKDIFF.nc"),
    "MayJunJul": os.path.join(piomas_dir, "T_TEST_PIOMAS_MayJunJul_SICDIFF_THICKDIFF.nc"),
    "NovDec":    os.path.join(piomas_dir, "T_TEST_PIOMAS_NovDec_SICDIFF_THICKDIFF.nc"),
}

# Advection + CONV + THERMO
adv_files = {
    "JanApr":    os.path.join(piomas_dir, "T_TEST_PIOMAS_JanApr_ADV_CONV_THERMO.nc"),
    "MayJunJul": os.path.join(piomas_dir, "T_TEST_PIOMAS_MayJunJul_ADV_CONV_THERMO.nc"),
    "NovDec":    os.path.join(piomas_dir, "T_TEST_PIOMAS_NovDec_ADV_CONV_THERMO.nc"),
}

# UV ice-motion vectors (for ADV & CONV rows)
motion_files = {
    "JanApr":    os.path.join(piomas_dir, "T_TEST_PIOMAS_JanApr_UV_MOTION.nc"),
    "MayJunJul": os.path.join(piomas_dir, "T_TEST_PIOMAS_MayJunJul_UV_MOTION.nc"),
    "NovDec":    os.path.join(piomas_dir, "T_TEST_PIOMAS_NovDec_UV_MOTION.nc"),
}

# ====== PANEL CONFIG ======
mean_vars_sit   = ["mean_Thickdiff_none", "mean_Thickdiff_cyclone_West", "mean_Thickdiff_cyclone_East"]
mean_vars_adv   = ["mean_Adv_none", "mean_Adv_cyclone_West", "mean_Adv_cyclone_East"]
mean_vars_conv  = ["mean_Conv_none", "mean_Conv_cyclone_West", "mean_Conv_cyclone_East"]
mean_vars_therm = ["mean_Thermo_none", "mean_Thermo_cyclone_West", "mean_Thermo_cyclone_East"]

p_value_mapping_sit = {
    "mean_Thickdiff_cyclone_West": "p_Thickdiff_none_vs_cyclone_West",
    "mean_Thickdiff_cyclone_East": "p_Thickdiff_none_vs_cyclone_East",
}
p_value_mapping_adv = {
    "mean_Adv_cyclone_West": "p_Adv_none_vs_cyclone_West",
    "mean_Adv_cyclone_East": "p_Adv_none_vs_cyclone_East",
}
p_value_mapping_conv = {
    "mean_Conv_cyclone_West": "p_Conv_none_vs_cyclone_West",
    "mean_Conv_cyclone_East": "p_Conv_none_vs_cyclone_East",
}
p_value_mapping_therm = {
    "mean_Thermo_cyclone_West": "p_Thermo_none_vs_cyclone_West",
    "mean_Thermo_cyclone_East": "p_Thermo_none_vs_cyclone_East",
}

custom_titles_v = {
    "mean_Thickdiff_none": "No Cyclones",
    "mean_Thickdiff_cyclone_West": "Cyclones West",
    "mean_Thickdiff_cyclone_East": "Cyclones East",
}

figure_titles = {
    "JanApr":    "Ice-Covered Season (Jan–Apr)",
    "MayJunJul": "Break-up Season (May–Jul)",
    "NovDec":    "Freeze-up Season (Nov–Dec)",
}

# ====== COLOR LIMITS ======
# SIT (cm/day)
sit_common_vmin_max = {"vmin": -3, "vmax": 3}
sit_diff_vmin, sit_diff_vmax = -1, 1

# Advection (cm/day)
adv_common_vmin_max = {"vmin": -1.5, "vmax": 1.5}
adv_diff_vmin, adv_diff_vmax = -1, 1

# CONV (cm/day)
conv_common_vmin_max = {"vmin": -3, "vmax": 3}
conv_diff_vmin, conv_diff_vmax = -2, 2

# THERMO (cm/day)
thermo_common_vmin_max = {"vmin": -3, "vmax": 3}
thermo_diff_vmin, thermo_diff_vmax = -2, 2

# ====== QUIVER SETTINGS (ice motion; ABSOLUTE) ======
arrow_step   = 6
quiver_width = 0.004
headlength   = 6.0
headwidth    = 4.5
key_speed    = 0.10  # m/s reference for UV key (choose what’s appropriate for your data)

def adv_var_to_motion_suffix(var: str) -> str:
    if "cyclone_West" in var:  return "cyclone_West"
    if "cyclone_East" in var:  return "cyclone_East"
    if "cyclone_North" in var: return "cyclone_North"
    if "cyclone_South" in var: return "cyclone_South"
    return "none"

def conv_var_to_motion_suffix(var: str) -> str:
    if "none" in var:         return "none"
    if "cyclone_West" in var: return "cyclone_West"
    if "cyclone_East" in var: return "cyclone_East"
    if "cyclone_North" in var:return "cyclone_North"
    if "cyclone_South" in var:return "cyclone_South"
    return "none"

# ====== ORDER: separate figure per season ======
season_order = ["NovDec", "JanApr", "MayJunJul"]

for season in season_order:
    # Open datasets
    ds_sit = xr.open_dataset(sit_files[season])    # SIT tendency
    ds_adv = xr.open_dataset(adv_files[season])    # Advection + CONV + THERMO
    ds_mot = xr.open_dataset(motion_files[season]) # Ice motion UV

    # Bounding box from SIT mean_none
    mask = np.isfinite(ds_sit["mean_Thickdiff_none"].values)
    y_idx, x_idx = np.where(mask)
    x_min, x_max = x_idx.min(), x_idx.max()
    y_min, y_max = y_idx.min(), y_idx.max()

    nrows, ncols = 4, 3  # Row 1: SIT ; Row 2: ADV+UV ; Row 3: CONV+UV ; Row 4: THERMO
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(7.5, 8.5), constrained_layout=True)
    letter_counter = 0

    # Row mappables (No Cyclones + Cyclone panels) for colorbars
    row0_im_none = row0_im_regions = None  # SIT
    row1_im_none = row1_im_regions = None  # ADV
    row2_im_none = row2_im_regions = None  # CONV
    row3_im_none = row3_im_regions = None  # THERMO

    # Shared coords per panel
    new_x = ds_sit["x"][x_min:x_max+1][::-1]
    new_y = ds_sit["y"][y_min:y_max+1]

    # =========================
    # ROW 1: SIT 
    # =========================
    for i, var in enumerate(mean_vars_sit):
        ax_sit = axes[0, i]

        if var != "mean_Thickdiff_none":
            da = ds_sit[var] - ds_sit["mean_Thickdiff_none"]
            vmin_s, vmax_s = sit_diff_vmin, sit_diff_vmax
        else:
            da = ds_sit[var]
            vmin_s, vmax_s = sit_common_vmin_max["vmin"], sit_common_vmin_max["vmax"]

        data = da.values[y_min:y_max+1, x_min:x_max+1].T
        data = np.flipud(data)

        levels = np.linspace(vmin_s, vmax_s, 17)
        im = ax_sit.contourf(new_y, new_x, data, levels=levels, cmap="RdBu_r", extend="both")

        if var == "mean_Thickdiff_none":
            row0_im_none = im
        elif row0_im_regions is None:
            row0_im_regions = im

        # p<0.05 hatching
        pkey = p_value_mapping_sit.get(var)
        if pkey in ds_sit:
            pdat = ds_sit[pkey].values[y_min:y_max+1, x_min:x_max+1].T
            pdat = np.flipud(pdat)
            ov = ax_sit.contourf(new_y, new_x, pdat,
                                 levels=[-np.inf, 0.05], colors=["none"], hatches=["..."], alpha=0.4)
            if hasattr(ov, "collections"):
                for coll in ov.collections:
                    coll.set_facecolor("none"); coll.set_edgecolor(hatch_color); coll.set_linewidth(0.8)
            else:
                ov.set_facecolor("none"); ov.set_edgecolor(hatch_color); ov.set_linewidth(0.8)

        ax_sit.set_aspect('equal'); ax_sit.axis("off")

        # Titles on top row (column headers)
        title = custom_titles_v.get(var, var)
        if var != "mean_Thickdiff_none":
            title += "\n minus No Cyclones"
        ax_sit.set_title(title, fontsize=10, pad=60)

        # Panel letter
        letter = chr(ord('a') + letter_counter); letter_counter += 1
        ax_sit.text(0.95, 0.05, f"{letter})", transform=ax_sit.transAxes,
                    fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

    # =========================
    # ROW 2: Advection (filled) + Ice Motion Vectors
    # =========================
    for i, var in enumerate(mean_vars_adv):
        ax_adv = axes[1, i]

        if var != "mean_Adv_none":
            da = ds_adv[var] - ds_adv["mean_Adv_none"]
            vmin_a, vmax_a = adv_diff_vmin, adv_diff_vmax
        else:
            da = ds_adv[var]
            vmin_a, vmax_a = adv_common_vmin_max["vmin"], adv_common_vmin_max["vmax"]

        data = da.values[y_min:y_max+1, x_min:x_max+1].T
        data = np.flipud(data)

        levels = np.linspace(vmin_a, vmax_a, 17)
        im = ax_adv.contourf(new_y, new_x, data, levels=levels, cmap="RdBu_r", extend="both")

        if var == "mean_Adv_none":
            row1_im_none = im
        elif row1_im_regions is None:
            row1_im_regions = im

        # p<0.05 hatching
        pkey2 = p_value_mapping_adv.get(var)
        if pkey2 in ds_adv:
            pdat2 = ds_adv[pkey2].values[y_min:y_max+1, x_min:x_max+1].T
            pdat2 = np.flipud(pdat2)
            ov2 = ax_adv.contourf(new_y, new_x, pdat2,
                                  levels=[-np.inf, 0.05], colors=["none"], hatches=["..."], alpha=0.4)
            if hasattr(ov2, "collections"):
                for coll in ov2.collections:
                    coll.set_facecolor("none"); coll.set_edgecolor(hatch_color); coll.set_linewidth(0.8)
            else:
                ov2.set_facecolor("none"); ov2.set_edgecolor(hatch_color); ov2.set_linewidth(0.8)

        # === UV ice-motion vectors (absolute) — SAME STRUCTURE AS WIND ===
        msuf = adv_var_to_motion_suffix(var)
        U = ds_mot[f"mean_u_motion_{msuf}"].values[y_min:y_max+1, x_min:x_max+1].T
        V = ds_mot[f"mean_v_motion_{msuf}"].values[y_min:y_max+1, x_min:x_max+1].T
        U = np.flipud(U); V = np.flipud(V)

        Q = ax_adv.quiver(
            new_y.values[::arrow_step], new_x.values[::arrow_step],
            U[::arrow_step, ::arrow_step], V[::arrow_step, ::arrow_step],
            scale=QUIVER_SCALE,              # << fixed scale like wind
            scale_units='width',             # << same normalization as wind
            width=quiver_width,
            headwidth=headwidth,
            headlength=headlength,
            pivot='middle'
        )
        if i == 0:
            ax_adv.quiverkey(
                Q, QUIVERKEY_X, 0.10, key_speed, f"{key_speed:.2f} m/s",
                labelpos='E', coordinates='axes', fontproperties={'size': 5}
            )

        ax_adv.set_aspect('equal'); ax_adv.axis("off")

        # Panel letter
        letter = chr(ord('a') + letter_counter); letter_counter += 1
        ax_adv.text(0.95, 0.05, f"{letter})", transform=ax_adv.transAxes,
                    fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

    # =========================
    # ROW 3: CONV (filled) + Ice Motion Vectors
    # =========================
    for i, var in enumerate(mean_vars_conv):
        ax_cv = axes[2, i]

        if var != "mean_Conv_none":
            c_da = ds_adv[var] - ds_adv["mean_Conv_none"]
            vmin_c, vmax_c = conv_diff_vmin, conv_diff_vmax
        else:
            c_da = ds_adv[var]
            vmin_c, vmax_c = conv_common_vmin_max["vmin"], conv_common_vmin_max["vmax"]

        c_data = c_da.values[y_min:y_max+1, x_min:x_max+1].T
        c_data = np.flipud(c_data)

        levels_c = np.linspace(vmin_c, vmax_c, 17)
        im_conv = ax_cv.contourf(new_y, new_x, c_data, levels=levels_c, cmap="RdBu_r", extend="both")

        if var == "mean_Conv_none":
            row2_im_none = im_conv
        elif row2_im_regions is None:
            row2_im_regions = im_conv

        # p<0.05 hatching
        pkey_c = p_value_mapping_conv.get(var)
        if pkey_c in ds_adv:
            pdat_c = ds_adv[pkey_c].values[y_min:y_max+1, x_min:x_max+1].T
            pdat_c = np.flipud(pdat_c)
            ovc = ax_cv.contourf(new_y, new_x, pdat_c,
                                 levels=[-np.inf, 0.05], colors=["none"], hatches=["..."], alpha=0.4)
            if hasattr(ovc, "collections"):
                for coll in ovc.collections:
                    coll.set_facecolor("none"); coll.set_edgecolor(hatch_color); coll.set_linewidth(0.8)
            else:
                ovc.set_facecolor("none"); ovc.set_edgecolor(hatch_color); ovc.set_linewidth(0.8)

        # === UV ice-motion vectors 
        msuf = conv_var_to_motion_suffix(var)
        U_i = ds_mot[f"mean_u_motion_{msuf}"].values[y_min:y_max+1, x_min:x_max+1].T
        V_i = ds_mot[f"mean_v_motion_{msuf}"].values[y_min:y_max+1, x_min:x_max+1].T
        U_i = np.flipud(U_i); V_i = np.flipud(V_i)

        Qi = ax_cv.quiver(
            new_y.values[::arrow_step], new_x.values[::arrow_step],
            U_i[::arrow_step, ::arrow_step], V_i[::arrow_step, ::arrow_step],
            scale=QUIVER_SCALE,              # << fixed scale like wind
            scale_units='width',             # << same normalization as wind
            width=quiver_width,
            headwidth=headwidth,
            headlength=headlength,
            pivot='middle'
        )
        if i == 0:
            ax_cv.quiverkey(
                Qi, QUIVERKEY_X, 0.10, key_speed, f"{key_speed:.2f} m/s",
                labelpos='E', coordinates='axes', fontproperties={'size': 5}
            )

        ax_cv.set_aspect('equal'); ax_cv.axis("off")

        # Panel letter
        letter = chr(ord('a') + letter_counter); letter_counter += 1
        ax_cv.text(0.95, 0.05, f"{letter})", transform=ax_cv.transAxes,
                   fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

    # =========================
    # ROW 4: THERMO (filled)
    # =========================
    for i, var in enumerate(mean_vars_therm):
        ax_th = axes[3, i]

        if var != "mean_Thermo_none":
            t_da = ds_adv[var] - ds_adv["mean_Thermo_none"]
            vmin_t, vmax_t = thermo_diff_vmin, thermo_diff_vmax
        else:
            t_da = ds_adv[var]
            vmin_t, vmax_t = thermo_common_vmin_max["vmin"], thermo_common_vmin_max["vmax"]

        t_data = t_da.values[y_min:y_max+1, x_min:x_max+1].T
        t_data = np.flipud(t_data)

        levels_t = np.linspace(vmin_t, vmax_t, 17)
        im_th = ax_th.contourf(new_y, new_x, t_data, levels=levels_t, cmap="RdBu_r", extend="both")

        if var == "mean_Thermo_none":
            row3_im_none = im_th
        elif row3_im_regions is None:
            row3_im_regions = im_th

        # p<0.05 hatching
        pkey_t = p_value_mapping_therm.get(var)
        if pkey_t in ds_adv:
            pdat_t = ds_adv[pkey_t].values[y_min:y_max+1, x_min:x_max+1].T
            pdat_t = np.flipud(pdat_t)
            ovt = ax_th.contourf(new_y, new_x, pdat_t,
                                 levels=[-np.inf, 0.05], colors=["none"], hatches=["..."], alpha=0.4)
            if hasattr(ovt, "collections"):
                for coll in ovt.collections:
                    coll.set_facecolor("none"); coll.set_edgecolor(hatch_color); coll.set_linewidth(0.8)
            else:
                ovt.set_facecolor("none"); ovt.set_edgecolor(hatch_color); ovt.set_linewidth(0.8)

        ax_th.set_aspect('equal'); ax_th.axis("off")

        # Panel letter
        letter = chr(ord('a') + letter_counter); letter_counter += 1
        ax_th.text(0.95, 0.05, f"{letter})", transform=ax_th.transAxes,
                   fontsize=10, fontweight="bold", ha="right", va="bottom", color="black")

    # ====== COLORBARS — SAME PATTERN PER ROW ======
    # Row 1: SIT
    cbar_none_row1 = plt.colorbar(row0_im_none, ax=axes[0, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row1.set_label("SIT Tendency (cm/day)", fontsize=10)
    cbar_none_row1.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row1.ax.yaxis.set_label_position('right')
    cbar_none_row1.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row1 = plt.colorbar(row0_im_regions, ax=axes[0, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row1.set_label("SIT Tendency (cm/day)", fontsize=10)
    cbar_regions_row1.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row1.ax.yaxis.set_label_position('right')
    cbar_regions_row1.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 2: Advection
    cbar_none_row2 = plt.colorbar(row1_im_none, ax=axes[1, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row2.set_label("Advection (cm/day)", fontsize=10)
    cbar_none_row2.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row2.ax.yaxis.set_label_position('right')
    cbar_none_row2.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row2 = plt.colorbar(row1_im_regions, ax=axes[1, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row2.set_label("Advection (cm/day)", fontsize=10)
    cbar_regions_row2.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row2.ax.yaxis.set_label_position('right')
    cbar_regions_row2.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 3: CONV
    cbar_none_row3 = plt.colorbar(row2_im_none, ax=axes[2, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row3.set_label("Convergence (cm/day)", fontsize=10)
    cbar_none_row3.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row3.ax.yaxis.set_label_position('right')
    cbar_none_row3.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row3 = plt.colorbar(row2_im_regions, ax=axes[2, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row3.set_label("Convergence (cm/day)", fontsize=10)
    cbar_regions_row3.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row3.ax.yaxis.set_label_position('right')
    cbar_regions_row3.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Row 4: THERMO
    cbar_none_row4 = plt.colorbar(row3_im_none, ax=axes[3, 0], orientation="vertical",
                                  fraction=0.05, pad=0.02, shrink=0.6, extend='both')
    cbar_none_row4.set_label("Thermo (cm/day)", fontsize=10)
    cbar_none_row4.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_none_row4.ax.yaxis.set_label_position('right')
    cbar_none_row4.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    cbar_regions_row4 = plt.colorbar(row3_im_regions, ax=axes[3, 1:], orientation="vertical",
                                     fraction=0.05, pad=0.01, shrink=0.6, extend='both')
    cbar_regions_row4.set_label("Thermo (cm/day)", fontsize=10)
    cbar_regions_row4.ax.tick_params(labelleft=False, labelright=True, labelsize=10)
    cbar_regions_row4.ax.yaxis.set_label_position('right')
    cbar_regions_row4.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # ====== SEASON LABEL — VERTICAL, CENTERED ON LEFT WITH ADJUST ======
    pos_top = axes[0, 0].get_position()
    pos_bottom = axes[-1, 0].get_position()
    y_top = pos_top.y0 + pos_top.height
    y_bottom = pos_bottom.y0
    y_center = 0.5 * (y_top + y_bottom) + SEASON_LABEL_DY

    x_left = pos_top.x0 - 0.14
    plt.gcf().text(
        x_left,
        y_center,
        figure_titles[season],
        rotation=90,
        fontsize=10,
        va='center',
        ha='center'
    )

    # Save one figure per season
    out_name = f"SIT_row1__ADVplusUV_row2__ConvUV_row3__Thermo_row4__{season}.png"
    output_file = os.path.join(piomas_dir, out_name)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

   
    ds_sit.close(); ds_adv.close(); ds_mot.close()
