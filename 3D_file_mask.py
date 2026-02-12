#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 27 11:39:18 2024

@author: cardoso
"""



################################################################## 3D file - ERA5

# ============================================================
# 3D file – ERA5 (HB_3D_file_mask_ERA5.nc)
# ------------------------------------------------------------
# Purpose:
#   Build a 3D directional classification mask for Hudson Bay ERA5 grid cells.
#
# What this code does:
#   1) Loads an ERA5 projection NetCDF containing:
#        - regHB : 2D region mask
#        - lat   : 2D latitude grid (same shape as regHB)
#        - lon   : 2D longitude grid (same shape as regHB)
#
#   2) Selects the Hudson Bay “target” grid cells where regHB == 40.
#      Each selected cell becomes a reference (origin) point.
#
#   3) For each reference Hudson Bay cell, computes distances from that cell
#      to ALL grid points in the full 2D domain using the haversine formula:
#        - distance  : full great-circle distance to every (lat,lon) grid point
#        - ydistance : distance due to latitude change only (same lon as ref)
#        - xdistance : distance due to longitude change only (same lat as ref)
#
#   4) Within max_distance (1,200 km), classifies each grid point as:
#        1 = North, 2 = East, 3 = South, 4 = West, 0 = None/Outside
#      using relative lat/lon compared to the reference cell AND whether
#      the lat-only distance dominates (north/south) or lon-only dominates (east/west).
#
#   5) Stores results in a 3D array:
#        mask[hb_grid_cell_index, lat_index, lon_index]
#      and writes it to a NetCDF output file.
#
# Output:
#   /Volumes/WeatherData/HB_3D_file_mask_ERA5.nc
#   Variable: mask (int8) with values {0,1,2,3,4}
# ============================================================




import numpy as np
import xarray as xr


'''###########################
Calculate the Distance Between Two (Lat,Long) Locations
###########################'''
def haversine(lats1, lats2, longs1, longs2, units="meters", R = 6371000):
    '''This function uses the haversine formula to calculate the distance between
    two points on the Earth's surface when given the latitude and longitude (in decimal 
    degrees). It returns a distance in the units specified (default is meters). If 
    concerned with motion, (lats1,longs1) is the initial position and (lats2,longs2)
    is the final position.
    
    R = Radius of the Earth in meters
    '''
    
    #import numpy as np
    
    # Convert to radians:
    lat1, lat2 = lats1*np.pi/180, lats2*np.pi/180
    long1, long2 = longs1*np.pi/180, longs2*np.pi/180
    
    # Perform distance calculation:
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((long2-long1)/2)**2
    c = 2*np.arctan2(np.sqrt(a),np.sqrt(1-a))
    d = R*c
    
    # Conversions:
    if units.lower() in ["m","meters","metres","meter","metre"]:
        d = d
    elif units.lower() in ["km","kms","kilometer","kilometre","kilometers","kilometres"]:
        d = d/1000
    elif units.lower() in ["ft","feet"]:
        d = d*3.28084
    elif units.lower() in ["mi","miles"]:
        d = d*0.000621371
    
    return d

max_distance = 1200000


proj_file_path = '/Volumes/WeatherData/ERA5_Projection.nc'



#EASE2_N0_25km_Projection.nc



projection_file = xr.open_dataset(proj_file_path)

#Hudson Bay region mask (regHB), latitude (lat), and longitude (lon) grids
D1_regHB = projection_file['regHB'].values  #The mask identifies grid cells belonging to specific regions
D2_lat = projection_file['lat'].values  #Latitude grid for ERA5
D3_lon = projection_file['lon'].values  #Longitude grid for ERA5

#Find the indices of the grid cells where regHB == 40 (Hudson Bay region of interest)
hb_indices = np.where(D1_regHB == 40)  #This returns row and column indices for the grid cells
num_hb_cells = len(hb_indices[0])  #Number of grid cells where regHB == 40 (size of the first dimension)

# 3D mask array full of zeros
# Dimensions: (num_hb_cells, number of latitude points, number of longitude points)
### *dimensions unpacks the tuple (361, 1440) so that 361 is passed as lat and 1440 as lon.
mask = np.zeros((num_hb_cells, *D1_regHB.shape), dtype=np.int8) ## D1 and D2 (same shape)




################################PRVIOUS LOOP - THE CODE TAKES MORE THAN 24 HOURS TO RUN
# # Create the 3D classification mask
# for i in range(num_hb_cells):  # Loop over all Hudson Bay grid cells of interest
#     row = hb_indices[0][i]  # Latitude index of the current Hudson Bay grid cell
#     col = hb_indices[1][i]  # Longitude index of the current Hudson Bay grid cell

### i  = D1; j = D2; k = D3

    #Loop over all grid cells in the latitude and longitude dimensions
    
    # for j in range(D1_regHB.shape[0]):  # Process over all latitude indices (361 points for ERA5)
    #     for k in range(D1_regHB.shape[1]):  # Process over all longitude indices (1440 points for ERA5)
        
    #         distance = haversine(D2_lat[row, col], D2_lat[j, k], D3_lon[row,col], D3_lon[j, k])
    #         xdistance = haversine(D2_lat[row, col], D2_lat[row, k], D3_lon[row,col], D3_lon[row, k])
    #         ydistance = haversine(D2_lat[row, col], D2_lat[j, col], D3_lon[row,col], D3_lon[j, col])
        
    #         if distance < max_distance:
                    
    #     #### For each Hudson Bay grid cell (row, col), it compares all grid cells in the regHB grid 
    #     ### to determine their relative position (north, south, east, west, or the same)
    

    #         # Classify each grid cell relative to the current Hudson Bay grid cell:
                
                
    #       ##### North:If the latitude index j is less than the latitude index row of the Hudson Bay grid cell, 
    #       ### the grid cell is classified as north.
                
    #             if D2_lat[row,col] < D2_lat[j,k] and ydistance > xdistance:  # The grid cell is north of the current Hudson Bay grid cell
    #                 mask[i, j, k] = 1
    #             elif D2_lat[row,col] > D2_lat[j,k] and ydistance > xdistance:  # The grid cell is south of the current Hudson Bay grid cell
    #                 mask[i, j, k] = 3
    #             elif D3_lon[row,col] > D3_lon[j,k] and ydistance < xdistance:  # The grid cell is west of the current Hudson Bay grid cell
    #                 mask[i, j, k] = 4
    #             elif D3_lon[row,col] < D3_lon[j,k] and ydistance > xdistance: # The grid cell is east of the current Hudson Bay grid cell
    #                 mask[i, j, k] = 2




########################## NEW VERSION - RUNS FASTER


# Creating the 3D classification mask
for i in range(num_hb_cells):  # Loop over all grid cells in the Hudson Bay region

    # Identify the current Hudson Bay grid cell and pre-compute its reference latitude and longitude
    # This section sets up the reference point (lat_ref, lon_ref) for distance calculations
    row = hb_indices[0][i]
    col = hb_indices[1][i]
    
    
    
# Ref: to classify all other grid points (in the entire domain) as being
#  "north", "south", "east", or "west" relative to the current grid cell
# To do this, we need to know the geographical location of the current grid cell
#  (its latitude and longitude), which are stored as lat_ref and lon_ref
# These reference points act as the "origin" for distance calculations
#  and help us compare whether other points are above, below, left, or right of the current cell
    
  
    
  # lon and lar ref: determined systematically based on the specific grid cell being analyzed in the Hudson Bay region
    
    lat_ref = D2_lat[row, col]
    lon_ref = D3_lon[row, col]

    # Compute distances from the reference grid cell to all other grid points.
    # This includes the full 2D distance and separate latitude-only and longitude-only distances
    distance = haversine(lat_ref, D2_lat, lon_ref, D3_lon)
    ydistance = haversine(lat_ref, D2_lat, lon_ref, lon_ref)
    xdistance = haversine(lat_ref, lat_ref, lon_ref, D3_lon)

    # Creating conditions for determining whether grid points fall into north, south, east, or west directions
    # Each condition checks the relative position, the type of distance dominance, and the maximum allowed distance
    north_condition = (D2_lat > lat_ref) & (ydistance > xdistance) & (distance < max_distance)
    south_condition = (D2_lat < lat_ref) & (ydistance > xdistance) & (distance < max_distance)
    east_condition = (D3_lon > lon_ref) & (xdistance > ydistance) & (distance < max_distance)
    west_condition = (D3_lon < lon_ref) & (xdistance > ydistance) & (distance < max_distance)

    # Update the 3D mask with the classified directional values for each grid cell
    # Values: 1 = North, 2 = East, 3 = South, 4 = West.
    mask[i, north_condition] = 1
    mask[i, south_condition] = 3
    mask[i, east_condition] = 2
    mask[i, west_condition] = 4



# Saving the 3D mask as a NetCDF file
ds = xr.Dataset(
    {
        "mask": (("hb_grid_cells", "lat", "lon"), mask)  #Store the mask variable with dimensions (hb_grid_cells, lat, lon)
    },
    coords={
        
        ###The function np.arange generates an array of evenly spaced integers
        "hb_grid_cells": np.arange(num_hb_cells),  # Create an index for Hudson Bay grid cells
        ### Extracts the unique latitude values (one per row) by taking all rows but only the first column
        "lat": D2_lat[:, 0],  #Latitude values (assuming consistent across columns for ERA5)
        "lon": D3_lon[0, :]  #Longitude values (assuming consistent across rows for ERA5)
    }
)


ds["mask"].attrs["name"] = "Spatial mask"  #Name of the variable
ds["mask"].attrs["description"] = "Values: 0=None, 1=North, 2=East, 3=South, 4=West"  #Description of the classification


output_file_path = '/Volumes/WeatherData/HB_3D_file_mask_ERA5.nc'
ds.to_netcdf(output_file_path) 






################################## 3D file - EASE FILE


# ============================================================
# 3D file – EASE2 (EASE2_HB_3D_Mask.nc)
# ------------------------------------------------------------
# Purpose:
#   Build a 3D directional classification mask for Hudson Bay grid cells
#   on the EASE2 N0 25 km grid.
#
# What this code does:
#   1) Loads an EASE2 projection NetCDF containing:
#        - regHB : 2D Hudson Bay region mask
#        - lat   : 2D latitude grid
#        - lon   : 2D longitude grid
#
#   2) Selects ALL Hudson Bay grid cells where regHB > 0.
#      Each selected cell becomes a reference (origin) point.
#
#   3) For each reference Hudson Bay cell, computes distances from that cell
#      to ALL grid points in the full 2D domain using haversine:
#        - distance  : full great-circle distance to every (lat,lon) grid point
#        - ydistance : distance due to latitude change only (same lon as ref)
#        - xdistance : distance due to longitude change only (same lat as ref)
#
#   4) Within max_distance (1,200 km), classifies each grid point as:
#        1 = North, 2 = East, 3 = South, 4 = West, 0 = None/Outside
#      based on whether points are above/below (lat) or left/right (lon)
#      of the reference cell, and whether ydistance dominates (N/S) or
#      xdistance dominates (E/W).
#
#   5) Stores results in a 3D array:
#        mask[hb_cell_index, y, x]
#      and writes it to a NetCDF file, keeping lat/lon as 2D coordinates.
#
# Output:
#   /Volumes/WeatherData/EASE2_HB_3D_Mask.nc
#   Variable: mask (int8) with values {0,1,2,3,4}
# ============================================================






import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


'''###########################
Calculate the Distance Between Two (Lat,Long) Locations
###########################'''
def haversine(lats1, lats2, longs1, longs2, units="meters", R = 6371000):
    '''This function uses the haversine formula to calculate the distance between
    two points on the Earth's surface when given the latitude and longitude (in decimal 
    degrees). It returns a distance in the units specified (default is meters). If 
    concerned with motion, (lats1,longs1) is the initial position and (lats2,longs2)
    is the final position.
    
    R = Radius of the Earth in meters
    '''
    
    #import numpy as np
    
    # Convert to radians:
    lat1, lat2 = lats1*np.pi/180, lats2*np.pi/180
    long1, long2 = longs1*np.pi/180, longs2*np.pi/180
    
    # Perform distance calculation:
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((long2-long1)/2)**2
    c = 2*np.arctan2(np.sqrt(a),np.sqrt(1-a))
    d = R*c
    
    # Conversions:
    if units.lower() in ["m","meters","metres","meter","metre"]:
        d = d
    elif units.lower() in ["km","kms","kilometer","kilometre","kilometers","kilometres"]:
        d = d/1000
    elif units.lower() in ["ft","feet"]:
        d = d*3.28084
    elif units.lower() in ["mi","miles"]:
        d = d*0.000621371
    
    return d


max_distance = 1200000  
proj_file_path = '/Volumes/WeatherData/EASE2_N0_25km_Projection.nc'


projection_file = xr.open_dataset(proj_file_path)


regHB = projection_file['regHB'].values  # Hudson Bay region mask
D2_lat = projection_file['lat'].values  # Latitude grid
D3_lon = projection_file['lon'].values  # Longitude grid

#Initialize the mask array
num_hb_cells = np.count_nonzero(regHB > 0)
lat_dim, lon_dim = D2_lat.shape
mask = np.zeros((num_hb_cells, lat_dim, lon_dim), dtype=np.int8)

#Identify grid points within the Hudson Bay region
hb_indices = np.where(regHB > 0)

#Creating the 3D classification mask
for i in range(num_hb_cells):  # Loop over all Hudson Bay grid cells of interest
    row = hb_indices[0][i]  # Latitude index of the current Hudson Bay grid cell
    col = hb_indices[1][i]  # Longitude index of the current Hudson Bay grid cell
    
    #Pre-compute reference latitude and longitude
    lat_ref = D2_lat[row, col]
    lon_ref = D3_lon[row, col]
    
    #full-grid distances
    distance = haversine(lat_ref, D2_lat, lon_ref, D3_lon)  # Full 2D grid distance
    ydistance = haversine(lat_ref, D2_lat, lon_ref, lon_ref)  # Latitude-only distance
    xdistance = haversine(lat_ref, lat_ref, lon_ref, D3_lon)  # Longitude-only distance

    #conditions for north, south, east, west
    north_condition = (D2_lat > lat_ref) & (ydistance > xdistance) & (distance < max_distance)
    south_condition = (D2_lat < lat_ref) & (ydistance > xdistance) & (distance < max_distance)
    east_condition = (D3_lon > lon_ref) & (xdistance > ydistance) & (distance < max_distance)
    west_condition = (D3_lon < lon_ref) & (xdistance > ydistance) & (distance < max_distance)

    #Updating mask based on the conditions
    mask[i, north_condition] = 1  # North
    mask[i, south_condition] = 3  # South
    mask[i, east_condition] = 2  # East
    mask[i, west_condition] = 4  # West
    



# Creating the dataset 

# y dimension: Latitude index (rows of the grid)
# x dimension: Longitude index (columns of the grid)
ds = xr.Dataset(
    {
        "mask": (("hb_cells", "y", "x"), mask)  # Store the mask variable with dimensions (hb_cells, y, x)
    },
    coords={
        "lat": (("y", "x"), D2_lat),  # Latitude values
        "lon": (("y", "x"), D3_lon),  # Longitude values
        ###The function np.arange generates an array of evenly spaced integers
        "hb_grid_cells": np.arange(num_hb_cells),  # Create an index for Hudson Bay grid cells
    }
)

ds["mask"].attrs["name"] = "Spatial mask"
ds["mask"].attrs["description"] = "Values: 0=None, 1=North, 2=East, 3=South, 4=West"


output_file_path = "/Volumes/WeatherData/EASE2_HB_3D_Mask.nc"
ds.to_netcdf(output_file_path)





