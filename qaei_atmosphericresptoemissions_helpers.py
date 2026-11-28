# qaei_atmosphericresptoemissions_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 2: atmospheric response to aircraft emissions).
# Import into main.py with: from  qaei_atmosphericresptoemissions_helpers import ...

import numpy as np

# Tutorial 2: dividing emissions along a track and creating the grid

def calc_waypoints(start, end, N):
    """Return vector of N latitude, longitude pairs of evenly-spaced waypoints (latitude, longitude) for emissions spacing"""
    

    lat1, lon1 = np.radians(start)                                                                           # getting start (lat, lon) and converting deg to rad
    lat2, lon2 = np.radians(end)                                                                             # getting end (lat, lon) and converting deg to rad
    delta = np.arccos(np.cos(lat1) * np.cos(lat2) * np.cos(lon1 - lon2) + np.sin(lat1) * np.sin(lat2))       # finding central angle [rad]
    f = np.linspace(0, 1, N)                                                                                 # creating equally spaced fractions along route
    A = np.sin((1 - f) * delta) / np.sin(delta)                                                              # assigning the start point weight
    B = np.sin(f * delta) / np.sin(delta)                                                                    # assigning the end point weight
    x = A * np.cos(lat1) * np.cos(lon1) + B * np.cos(lat2) * np.cos(lon2)                                    # x-component: weighted sum of start and end unit vectors
    y = A * np.cos(lat1) * np.sin(lon1) + B * np.cos(lat2) * np.sin(lon2)                                    # y-component: weighted sum of start and end unit vectors
    z = A * np.sin(lat1) + B * np.sin(lat2)                                                                  # z/polar-component: weighted sum of start and end unit vectors
    lat = np.arctan2(z, np.sqrt(x**2 + y**2))                                                                # converting back to latitude [rad]
    lon = np.arctan2(y, x)                                                                                   # converting back to longitude [rad]
    return np.column_stack((np.degrees(lat), np.degrees(lon)))  # (N, 2) [deg]

def grid_mission(start, end, E_total, N, dlat=1.0, dlon=1.0):
    """Return (lat centres [deg], lon centres [deg], (n_lat, n_lon) grid of emission per cell [units of E_total]) for a flight from start to end
    (lat, lon) tuples [deg]. E_total is shared equally between the N-1 great-circle segments, each binned at its midpoint onto a lat-lon grid."""

    waypoints = calc_waypoints(start, end, N)                                                                # (N, 2) great-circle waypoints (lat, lon) [deg]
    lat_c = np.arange(-90 + dlat / 2, 90, dlat)                                                              # cell-centre latitudes, -89.5 ... 89.5 [deg]
    lon_c = np.arange(-180 + dlon / 2, 180, dlon)                                                            # cell-centre longitudes, -179.5 ... 179.5 [deg]
    grid = np.zeros((lat_c.size, lon_c.size))                                                                # empty emissions grid [units of E_total]
    lat_mid = 0.5 * (waypoints[:-1, 0] + waypoints[1:, 0])                                                   # segment midpoint latitudes [deg]
    lon_mid = 0.5 * (waypoints[:-1, 1] + waypoints[1:, 1])                                                   # segment midpoint longitudes [deg]
    E_seg = E_total / (N - 1)                                                                                # equal share of emission per segment [units of E_total]
    i = np.floor((lat_mid + 90) / dlat).astype(int)                                                          # row index of the cell holding each midpoint
    j = np.floor((lon_mid + 180) / dlon).astype(int)                                                         # column index of the cell holding each midpoint
    np.add.at(grid, (i, j), E_seg)                                                                           # adding each segment share to its cell (handles repeats)
    return lat_c, lon_c, grid                                                                                # grid centres [deg] and emission per cell

# Tutorial 2: scaling the model response

def calc_area(lat, lon):
    """Return (n_lat, n_lon) array of grid cell areas [m^2] for a regular lat-lon grid, given cell-centre lat and lon [deg]."""

    R_E = 6371e3                                                                                             # mean Earth radius [m]
    lat = np.asarray(lat, dtype=float)                                                                       # cell-centre latitudes [deg] (accepts xarray coords)
    lon = np.asarray(lon, dtype=float)                                                                       # cell-centre longitudes [deg]
    dlat = np.radians(lat[1] - lat[0])                                                                       # latitude spacing [rad] (regular grid)
    dlon = np.radians(lon[1] - lon[0])                                                                       # longitude spacing [rad] (regular grid)
    lat_s = np.radians(lat) - dlat / 2                                                                       # southern edge of each cell row [rad]
    lat_n = np.radians(lat) + dlat / 2                                                                       # northern edge of each cell row [rad]
    area_row = R_E**2 * dlon * (np.sin(lat_n) - np.sin(lat_s))                                               # area of one cell in each row [m^2]
    return np.outer(area_row, np.ones(lon.size))                                                             # same area across every longitude in a row [m^2]

    