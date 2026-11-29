# qaei_atmosphericresptoemissions_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 2: atmospheric response to aircraft emissions).
# Import into main.py with: from  qaei_atmosphericresptoemissions_helpers import ...

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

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

# Tutorial 2: scaling the model response, running ctm and processing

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

def run_ctm(emis_file, gc_pert_file, gc_base_file, nox_annual):
    """Stand-in for running the CTM: load the pre-run GEOS-Chem outputs and linearly scale the response to the airline.
    emis_file = emissions file the CTM was run with (.nc, nox in kg/m2/s), gc_pert_file / gc_base_file = GC outputs with / without
    that perturbation (.npz), nox_annual = airline NOx emitted per year [kg/yr].
    Returns (scale [-], dict of scaled changes (perturbed - base) for every GC field, dict of base fields)."""

    with xr.open_dataset(emis_file) as ds:
        area = calc_area(ds["lat"], ds["lon"])                                                               # 1x1 deg cell areas [m^2] (CODE FROM T2)
        nox_2d = np.sum(ds["nox"].values[0], axis=0)                                                         # sum over levels [kg/m2/s] (CODE FROM T2)
    nox_sim = np.sum(nox_2d * area) * 365.25 * 24 * 3600                                                     # total NOx the CTM was run with [kg/yr] (CODE FROM T2)
    scale = nox_annual / nox_sim                                                                             # finding a linear scaling factor for the NOxemissions

    pert = np.load(gc_pert_file)                                                                             # GC output with the perturbation
    base = np.load(gc_base_file)                                                                             # GC output without the perturbation
    delta = {k: scale * (pert[k] - base[k]) for k in base.files}                                             # scaled change in every field
    base = {k: base[k] for k in base.files}                                                                  # copy base fields out of the npz file
    return scale, delta, base

def calc_burden(vv, air_mass, mol_mass, M_air=28.97):
    """Return the total global burden [kg] of a species from its mixing ratio vv [mol/mol] and the air mass in each cell [kg],
    given the species molar mass mol_mass [g/mol]. Burden = sum over all cells of vv * air_mass * (mol_mass / M_air)."""

    species_mass = vv * air_mass * (mol_mass / M_air)                                                        # mass of species in each cell [kg]
    return np.sum(species_mass)                                                                              # total over every cell = global burden [kg]

def calc_column(vv, air_mass, area, M_air=28.97e-3):
    """Return (6, 48, 48) map of column amount [DU] from 3-D mixing ratio vv [mol/mol] and air mass per cell [kg] on (lev, nf, Y, X),
    with area = surface area of each column [m^2]. 1 DU = 4.4615e-4 mol/m^2."""

    species_mol = vv * air_mass / M_air                                                                      # moles of species in each cell [mol] (moles of air x mixing ratio)
    mol_per_m2 = np.sum(species_mol, axis=0) / area                                                          # sum up each vertical column, divide by its area [mol/m^2]
    return mol_per_m2 / 4.4615e-4                                                                            # fixed conversion to Dobson units [DU]

def calc_exposure(concentration, population):
    """Return population-weighted mean exposure [units of concentration] = sum(P * C) / sum(P), given surface concentration
    and population maps on the same grid."""

    return np.sum(population * concentration) / np.sum(population)                                           # weight each cell by the people living in it

def process_atmos(delta, base, pop_file, M_species=48.0, M_air=28.97):
    """Return dict of the four Tutorial 2 impacts from run_ctm outputs (delta = airline changes, base = baseline fields):
    global O3 burden change [kg], mean and max column O3 change [DU], surface O3 exposure change [ppbv], surface PM2.5 exposure change [ug/m3].
    The GC files supply 3-D O3 as mass [kg], so it is converted to a mixing ratio first to use the slide-form routines."""

    air_mass = base["mean_global_air_mass"]                                                                  # air mass per cell [kg]
    area = base["cs_area"]                                                                                   # area of each column [m^2]
    dO3_vv = delta["mean_global_O3"] / air_mass * (M_air / M_species)                                        # change in O3 mixing ratio per cell [mol/mol]
    with xr.open_dataset(pop_file) as ds:
        pop = ds["pop"].values[0]                                                                            # population per cell [people] on (6, 48, 48)

    dcol = calc_column(dO3_vv, air_mass, area)                                                               # change in column O3 map [DU]
    impacts = {
        "dO3_burden_kg": calc_burden(dO3_vv, air_mass, M_species),                                           # global O3 burden change [kg]
        "dO3_column_mean_DU": np.sum(dcol * area) / np.sum(area),                                            # area-weighted mean column change [DU]
        "dO3_column_max_DU": np.max(dcol),                                                                   # largest column change [DU]
        "dO3_sfc_exposure_ppbv": calc_exposure(delta["mean_sfc_O3"] * 1e9, pop),                             # surface O3 exposure change [ppbv]
        "dPM_sfc_exposure_ugm3": calc_exposure(delta["mean_sfc_PM"], pop),                                   # surface PM2.5 exposure change [ug/m3]
    }
    return impacts

# Tutorial 2: simplified climate impact (RF) slides

def calc_co2eq(fuel_flight, NOx_flight, flights_per_year, EI_CO2=3.16, GWP100_NOx=34.7):
    """Return annual fuel, CO2, NOx, NOx as CO2-equivalent and total CO2-equivalent [kg/yr] for a route, given whole-flight
    fuel [kg] and NOx [kg] per flight. Simplified climate metric: CO2e = CO2 + GWP100_NOx * NOx (Lee et al., 2020)."""

    fuel_annual = fuel_flight * flights_per_year                                                             # annual fuel burn [kg/yr]
    CO2_annual = EI_CO2 * fuel_annual                                                                        # annual CO2 [kg/yr]
    NOx_annual = NOx_flight * flights_per_year                                                               # annual NOx [kg/yr]
    NOx_CO2eq = GWP100_NOx * NOx_annual                                                                      # NOx expressed as CO2-equivalent [kg CO2e/yr]
    CO2eq_total = CO2_annual + NOx_CO2eq                                                                     # total CO2-equivalent [kg CO2e/yr]
    return fuel_annual, CO2_annual, NOx_annual, NOx_CO2eq, CO2eq_total

# Tutorial 2: plotting the fuel burn map (need for the coursework: Fuelburn.png), change in surface ozone mixing ratios (global map, pptv) (Ozone.png) and Change in surface PM2.5 concentrations (global map, ng m-3) as (PM.png)

def plot_grid_map(lat_c, lon_c, grid, filename, label, title, extent=None):
    """Save a map of a gridded field on a lat-lon grid (e.g. output of grid_mission) to filename (e.g. Fuelburn.png).
    Empty cells are left blank; extent = [lon_min, lon_max, lat_min, lat_max] [deg] zooms the map (None = whole globe)."""

    blues = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]                    # one-hue sequential ramp, light = low
    cmap = LinearSegmentedColormap.from_list("seq_blue", blues)                                              # continuous colour map from the ramp
    field = np.ma.masked_equal(grid, 0.0)                                                                    # hide cells with no emissions

    fig = plt.figure(figsize=(10, 5.5))                                                                        # new figure [in]
    ax = plt.axes(projection=ccrs.PlateCarree())                                                             # map axes on a plain lat-lon projection
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())                                                        # zoom to the route
    else:
        ax.set_global()                                                                                      # whole globe (coursework spec)
    ax.add_feature(cfeature.LAND, facecolor="#f2f2f2")                                                       # light grey land
    ax.coastlines(linewidth=0.5, color="#8c8c8c")                                                            # thin grey coastlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#d9d9d9")                                      # faint lat/lon grid with labels
    gl.top_labels = gl.right_labels = False                                                                  # labels on left and bottom only
    mesh = ax.pcolormesh(lon_c, lat_c, field, cmap=cmap, shading="nearest", transform=ccrs.PlateCarree())    # one coloured block per grid cell
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.08, shrink=0.6)                           # colour bar under the map
    cb.set_label(label)                                                                                      # colour bar units
    ax.set_title(title, loc="left")
    fig.savefig(filename, dpi=200, bbox_inches="tight")                                                      # save figure for the report
    plt.close(fig)

def plot_sfc_cs(grid_data,plot_data,label: str = 'Data',title: str = None):                   # EDIT: optional title argument
    # grid_data should be an xarray dataset, and can be created by running 
    #    grid_data = xr.open_dataset('GC_Output/c48_grid.nc4') 
    # plot_data must have dimensions [6, N, N] where N is the resolution of 
    # the cubed-sphere grid (usually 48, a.k.a. a C48 grid) 
    # label is optional 
    # (Provided in Appendix of QAEI coursework specification; minor edits marked EDIT)
    cs_lons = grid_data['lon'].values 
    cs_lats = grid_data['lat'].values 
    # Generate a set of axes using a geographical projection 
    f, ax = plt.subplots(1,1,figsize=(10,5.5),subplot_kw={'projection': ccrs.PlateCarree()})   # EDIT: figsize fits a 2:1 map (was (8,8))
    # Prepare to store the result of plotting each of the six faces 
    im_vec = [] 
    clim = [np.inf,-np.inf] 
    # Iterate over the six faces 
    for i_f in range(6): 
        # Plot just the data on this face, using this face's lat/lon data 
        im = ax.pcolormesh(cs_lons[i_f,...],cs_lats[i_f,...],plot_data[i_f,...],transform=ccrs.PlateCarree(),cmap='RdBu_r')   # EDIT: transform + cmap so dateline cells are split and coloured correctly
        im_vec.append(im) 
        # If necessary, expand the color bar limits based on what was on this face 
        im_clim = im.get_clim() 
        clim[0] = min(clim[0],im_clim[0]) 
        clim[1] = max(clim[1],im_clim[1]) 
    # Make the color limits symmetrical 
    clim = np.array([-1,1]) * np.max(np.abs(clim)) 
    # Update the color limits (and colormap) on each of the six faces 
    for im in im_vec: 
        im.set_cmap('RdBu_r') 
        im.set_clim(clim) 
    cb = plt.colorbar(im,ax=ax,orientation='horizontal',pad=0.08,shrink=0.6)                    # EDIT: pad/shrink close the gap under the map
    cb.set_label(label) 
    ax.set_global()                                                                              # EDIT: show the whole globe (spec asks for global maps)
    ax.coastlines() 
    gl = ax.gridlines(draw_labels=True,linewidth=0.3,color='#d9d9d9')                            # EDIT: lat/lon axis labels with faint grid
    gl.top_labels = gl.right_labels = False                                                      # EDIT: labels on left and bottom only
    if title is not None:                                                                        # EDIT: optional title
        ax.set_title(title,loc='left')
    return f, ax, im_vec, cb