# main.py
# QAEI coursework - main script
# Chosen Scenario: Legacy airline, Airbus A321neo, 2 x Pratt & Whitney PW1100G, LHR -> BOS

# Importing required packages
import numpy as np
import xarray as xr

from qaei_missionandemissions_helpers import (dms_to_deg, isa, calc_LTO, cruise_mission, calc_mass_end, cruise_fuel, calc_fuel_emissions, NOx_EI_BFFM2, nvPM_EI_BFFM2)
from qaei_ADVANCEDmissionandemissions_helpers import (nvPM_EI_MEEM, load_ps_params, ps_cruise_performance, ps_cruise_fuel)
from qaei_atmosphericresptoemissions_helpers import (calc_waypoints, grid_mission, calc_area, run_ctm, calc_burden, calc_column, calc_exposure, process_atmos, calc_co2eq, plot_grid_map)

# ---------------- Scenario ----------------
airline = "Legacy"
data_name = "ATLANTIC"        # name used in the QAEI dataset files
load_factor = 0.80
flights_per_day = 2           # one round trip per day
days_per_year = 365

# ---------------- Aircraft: Airbus A321neo ----------------
aircraft = "Airbus A321neo"
MTOW = 97.0e3                 # maximum takeoff weight [kg]
fuel_capacity = 26.3e3        # [kg]
mach_cruise = 0.78
range_max = 7400.0                  # [km]
h_ceiling_ft = 40000.0              # cruise ceiling [ft]
h_cruise_ft = 36000.0               # chosen cruise altitude [ft]
h_cruise_m = h_cruise_ft * 0.3048     # chosen avg cruise altitude [m]
T_cruise, p_cruise = isa(h_cruise_m)     # ISA static temperature [K] and pressure [Pa] at cruise
seats = 206                   # 16J + 190Y (useful for defining ASK later for calculating cost impact)
L_over_D = 20.0               # estimated cruise L/D
wingspan = 35.80              # [m]

# ---------------- Engine: Pratt & Whitney PW1100G ----------------
engine = "Pratt & Whitney PW1130G-JM (TALON X, Block-D)"
n_engines = 2
EEDB_UID = "01P22PW165"
bypass_ratio = 11.6
OPR = 38.1
rated_thrust = 147.3          # F00 [kN]

# LTO data per engine, order: [Takeoff, Climb-out, Approach, Idle]
fuel_flow_LTO = np.array([1.023, 0.839, 0.279, 0.099])        # [kg/s]
EI_NOx_LTO = np.array([28.88, 22.01, 10.79, 5.74])            # [g/kg]
EI_nvPM_mass_LTO = np.array([37.7, 31.4, 0.4, 2.7])           # [mg/kg]
EI_nvPM_num_LTO = np.array([3.12e14, 4.01e14, 4.07e13, 3.25e14])  # [#/kg]

# ---------------- Planned flight: LHR -> BOS (using values from data cards on tutorial 1) ----------------
origin = "LHR"                                          # London Heathrow
origin_lat = dms_to_deg(51, 28, 39, "N")                # 51 28'39"N  [deg]
origin_lon = dms_to_deg(0, 27, 41, "W")                 # 000 27'41"W [deg]

destination = "BOS"                                     # Boston Logan
destination_lat = dms_to_deg(42, 21, 47, "N")           # 42 21'47"N  [deg]
destination_lon = dms_to_deg(71, 0, 23, "W")            # 071 00'23"W [deg]

origin_coords = (origin_lat, origin_lon)                # (lat, lon) tuple for cruise_mission [deg]
destination_coords = (destination_lat, destination_lon)

# ---------------- Quick check ----------------
print("Scenario:", airline, "-", aircraft, "with", n_engines, "x", engine)
print("Route:", origin, (round(origin_lat, 4), round(origin_lon, 4)),
      "->", destination, (round(destination_lat, 4), round(destination_lon, 4)))

# ---------------- Tutorial 1 ------------------

# Characterising the mission: LTO
fuel_LTO, NOx_LTO = calc_LTO(EI_NOx_LTO, fuel_flow_LTO)   # LTO fuel & NOx emissions (g) per engine: [kg], [g]
print("LTO fuel (per engine):", fuel_LTO, "kg")
print("LTO NOx (per engine):", NOx_LTO, "g")
_, nvPM_mass_LTO = calc_LTO(EI_nvPM_mass_LTO, fuel_flow_LTO)   # LTO fuel & nvPM emissions (mg) per engine: [kg], [mg]
print("LTO nvPM (by mass)  (per engine):", nvPM_mass_LTO, "mg")
_, nvPM_num_LTO = calc_LTO(EI_nvPM_num_LTO, fuel_flow_LTO)   # LTO fuel & nvPM emissions (#) per engine: [kg], [#]
print("LTO nvPM (by number)  (per engine):", nvPM_num_LTO, "#")
print("Therefore for both engines on the aircraft the following fuel burn and emissions are observed: ")
fuel_LTO_tot = fuel_LTO * n_engines
print("LTO Fuel Burn (mass) (total):", fuel_LTO_tot, "kg")
NOx_LTO_tot = NOx_LTO * n_engines
print("LTO NOx (mass) (total):", NOx_LTO_tot, "g")
nvPM_mass_LTO_tot = nvPM_mass_LTO * n_engines
print("LTO nvPM (mass) (total):", nvPM_mass_LTO_tot, "mg")
nvPM_num_LTO_tot = nvPM_num_LTO * n_engines
print("LTO nvPM (number) (total):", nvPM_num_LTO_tot, "#")

# Characterising the mission: time and distance
flight_dist_total, flight_time = cruise_mission(origin_coords, destination_coords, mach_cruise, h_cruise_m)
print("Cruise distance:", flight_dist_total / 1e3, "km")
print("Cruise time:", flight_time / 3600, "h")

# Calculating mean cruise fuel flow
mass_end = calc_mass_end(MTOW, fuel_capacity, seats, load_factor)                 
fuel_cruise = cruise_fuel(L_over_D, flight_dist_total, mass_end)                 
print("Mass at end of cruise:", mass_end, "kg")
print("Cruise fuel (total):", fuel_cruise, "kg")
mean_fuel_flowrate_cruise_per_engine = (fuel_cruise / flight_time) / n_engines
print("Mean fuel mass flow rate (per engine):", mean_fuel_flowrate_cruise_per_engine, "kg/s")

# Cruise emissions: CO2, H2O, SOx, etc. 
CO2_cruise, H2O_cruise, SO2_cruise, H2SO4_cruise = calc_fuel_emissions(fuel_cruise)   # whole aircraft [kg]
print("Cruise CO2 (total):", CO2_cruise, "kg")
print("Cruise H2O (total):", H2O_cruise, "kg")
print("Cruise SO2 (total):", SO2_cruise, "kg")
print("Cruise H2SO4 (total):", H2SO4_cruise, "kg")

# Cruise emissions: NOx (BFFM2)
EI_NOx_cruise = NOx_EI_BFFM2(np.array([fuel_flow_LTO, EI_NOx_LTO]), mach_cruise, T_cruise, p_cruise, mean_fuel_flowrate_cruise_per_engine)       # [g/kg]
NOx_cruise = EI_NOx_cruise * fuel_cruise / 1000                    # whole aircraft [kg]
print("Cruise EI NOx:", EI_NOx_cruise, "g/kg")
print("Cruise NOx (total):", NOx_cruise, "kg")

# Cruise emissions: nvPM (BFFM2)
EI_nvPM_mass_cruise, EI_nvPM_num_cruise = nvPM_EI_BFFM2(
    np.array([fuel_flow_LTO, EI_nvPM_mass_LTO, EI_nvPM_num_LTO]), mach_cruise, T_cruise, p_cruise, mean_fuel_flowrate_cruise_per_engine) #[mg/kg], [#/kg]
nvPM_mass_cruise = EI_nvPM_mass_cruise * fuel_cruise / 1e6       # whole aircraft [kg]
nvPM_num_cruise = EI_nvPM_num_cruise * fuel_cruise               # whole aircraft [#]
print("Cruise EI nvPM mass:", EI_nvPM_mass_cruise, "mg/kg")
print("Cruise EI nvPM number:", EI_nvPM_num_cruise, "#/kg")
print("Cruise nvPM mass (total):", nvPM_mass_cruise, "kg")
print("Cruise nvPM number (total):", nvPM_num_cruise, "#")

# ------------------ ADVANCED METHOOOOOD! ------------------------

# ---------------- ADVANCED: Poll-Schumann (PS) fuel burn ----------------
ps = load_ps_params("A21N")                                             # PS aircraft parameters (Part 3, Tables 1-2)
mass_end_PS = ps["OEM_i_kg"] + seats * 100.0 * load_factor              # end-of-cruise mass using PS-table empty mass [kg]
mass_end_card = mass_end                                                # end-of-cruise mass using data-card estimate [kg]

# PS performance snapshot at end of cruise (single point)
ps_out = ps_cruise_performance(mass_end_PS, mach_cruise, T_cruise, p_cruise, ps)
print("\nPS performance at end of cruise (PS-table mass):")
print("  CL:", ps_out["CL"], "| CD:", ps_out["CD"], "| L/D:", ps_out["L_over_D"])
print("  eta:", ps_out["eta"], "| CT/CT_etaB:", ps_out["x"])
print("  Fuel flow (total):", ps_out["ff"], "kg/s | per engine:", ps_out["ff"] / n_engines, "kg/s")

# PS cruise fuel burn, 1-minute backward stepping, for both mass cases
print("\nPS cruise fuel burn (1-minute steps):")
for label, m_end in [("PS-table mass", mass_end_PS), ("Data-card mass", mass_end_card)]:
    fuel_PS, time_PS, hist_PS = ps_cruise_fuel(m_end, flight_dist_total, mach_cruise, h_cruise_m, ps)
    print(f"  {label}: fuel = {fuel_PS:.1f} kg | time = {time_PS / 3600:.3f} h | "
          f"start mass = {m_end + fuel_PS:.0f} kg | mean fuel flow per engine = "
          f"{fuel_PS / time_PS / n_engines:.4f} kg/s")
print("  Basic (Breguet, L/D = 20, eta = 0.3):", fuel_cruise, "kg")

# ---------------- Tutorial 2 ---------------- (and associated checks, to be cleaned later!)

# Dividing the mission up along a track: great-circle waypoints
N_waypoints = 100                                                       # number of waypoints (incl. both endpoints)
waypoints = calc_waypoints(origin_coords, destination_coords, N_waypoints)   # (N, 2) array of (lat, lon) [deg]
print("\nWaypoints array shape:", waypoints.shape)
print("First waypoint:", waypoints[0], "| LHR:", origin_coords)
print("Last waypoint:", waypoints[-1], "| BOS:", destination_coords)

# Check 1: track arcs north of both endpoints
i_max = np.argmax(waypoints[:, 0])                                      # index of most northerly waypoint
print("Max latitude:", waypoints[i_max, 0], "deg at waypoint", i_max, "of", N_waypoints - 1)

# Check 2: segment lengths are equal and sum to the great-circle distance
lat_r, lon_r = np.radians(waypoints[:, 0]), np.radians(waypoints[:, 1])      # [rad]
seg = 6371e3 * np.arccos(np.clip(np.cos(lat_r[:-1]) * np.cos(lat_r[1:]) * np.cos(lon_r[:-1] - lon_r[1:])
                                 + np.sin(lat_r[:-1]) * np.sin(lat_r[1:]), -1, 1))   # segment lengths [m]
print("Segment length: min", seg.min() / 1e3, "km | max", seg.max() / 1e3, "km")
print("Sum of segments:", seg.sum() / 1e3, "km | Great-circle distance:", flight_dist_total / 1e3, "km")

# Gridding the mission: cruise NOx onto the 1x1 deg emissions grid (grid_mission calls calc_waypoints internally)
N_grid = 1000                                                           # waypoints for gridding (~5 km segments, so no cells are skipped)
lat_c, lon_c, NOx_grid = grid_mission(origin_coords, destination_coords, NOx_cruise, N_grid)   # cruise NOx per cell, per flight [kg]
print("\nGridded NOx: total", NOx_grid.sum(), "kg | cruise NOx", NOx_cruise, "kg")
print("Cells with emissions:", np.count_nonzero(NOx_grid))

# Check 3: footprint matches the course ATLANTIC emissions file
with xr.open_dataset("Emissions/ATLANTIC.nc") as ds:
    ref = ds["nox"].values[0, -1] > 0                                  # cells emitting in the course file (top level)
print("Overlap with ATLANTIC.nc:", np.count_nonzero((NOx_grid > 0) & ref), "of", np.count_nonzero(ref), "cells")

# Check 4: cell areas sum to Earth's surface, and ATLANTIC.nc integrates to its simulated total
with xr.open_dataset("Emissions/ATLANTIC.nc") as ds:
    area = calc_area(ds["lat"], ds["lon"])                              # 1x1 deg cell areas [m^2]
    nox_2d = np.sum(ds["nox"].values[0], axis=0)                        # sum over levels, first (only) time [kg/m2/s]
total_nox_sim = np.sum(nox_2d * area) * 365.25 * 24 * 3600              # total simulated NOx [kg/yr]
print("\nSum of cell areas:", area.sum(), "m^2 | 4*pi*R^2:", 4 * np.pi * 6371e3**2, "m^2")
print("Total NOx in ATLANTIC.nc:", total_nox_sim / 1e6, "Gg/yr")

# Running the CTM (basic: linear scaling of pre-run GEOS-Chem response)
NOx_flight = NOx_LTO_tot / 1e3 + NOx_cruise                             # whole-flight NOx, LTO + cruise [kg]
NOx_annual = NOx_flight * flights_per_day * days_per_year              # airline NOx per year [kg/yr]
scale, delta, base = run_ctm("Emissions/ATLANTIC.nc", "GC_Output/atlantic_data_v2.npz",
                             "GC_Output/base_data_v2.npz", NOx_annual)
print("\nNOx per flight:", NOx_flight, "kg | per year:", NOx_annual / 1e3, "t/yr")
print("Scale factor:", scale)
print("Change in air mass (should be 0):", np.abs(delta["mean_global_air_mass"]).max())
print("Change in global O3 mass:", delta["mean_global_O3"].sum() / 1e3, "t")

# Ozone burden change (slide form): rebuild 3-D vv from the O3 mass supplied, then calc_burden
M_O3, M_air = 48.0, 28.97                                               # molar masses [g/mol]
air_mass = base["mean_global_air_mass"]                                 # air mass per cell [kg]
dO3_vv = delta["mean_global_O3"] / air_mass * (M_air / M_O3)            # change in O3 mixing ratio per cell [mol/mol]
dO3_burden = calc_burden(dO3_vv, air_mass, M_O3)                        # change in global O3 burden [kg]
print("\nO3 burden change (slide form):", dO3_burden / 1e3, "t")
print("O3 burden change (direct mass sum):", delta["mean_global_O3"].sum() / 1e3, "t")
print("Max change in O3 mixing ratio:", np.abs(dO3_vv).max() * 1e12, "pptv")

    # Column ozone change (slide form, reuses dO3_vv from calc_burden check)
cs_area = base["cs_area"]                                               # area of each cubed-sphere column [m^2]
O3_vv_base = base["mean_global_O3"] / air_mass * (M_air / M_O3)         # baseline O3 mixing ratio [mol/mol]
col_base = calc_column(O3_vv_base, air_mass, cs_area)                   # baseline column [DU]
dcol = calc_column(dO3_vv, air_mass, cs_area)                           # change in column [DU]
print("\nBaseline mean O3 column:", np.sum(col_base * cs_area) / cs_area.sum(), "DU")
print("Change in mean O3 column:", np.sum(dcol * cs_area) / cs_area.sum(), "DU | max", dcol.max(), "DU")

# Surface exposure changes (population-weighted)
with xr.open_dataset("GC_Output/Population_2015_c48.nc") as ds:
    pop = ds["pop"].values[0]                                           # population per cell [people] on (6, 48, 48)
dO3_exp = calc_exposure(delta["mean_sfc_O3"] * 1e9, pop)               # change in surface O3 exposure [ppbv]
dPM_exp = calc_exposure(delta["mean_sfc_PM"], pop)                     # change in surface PM2.5 exposure [ug/m3]
print("Change in surface O3 exposure:", dO3_exp, "ppbv")
print("Change in surface PM2.5 exposure:", dPM_exp, "ug/m3")

# Processing the atmospheric response: the four Tutorial 2 impacts in one call
impacts = process_atmos(delta, base, "GC_Output/Population_2015_c48.nc")
print("\nTutorial 2 impacts (twice-daily LHR-BOS):")
for name, value in impacts.items():
    print(f"  {name}: {value:.4e}")

# Simplified climate impact: CO2 and NOx as CO2-equivalent (GWP100, Lee et al., 2020)
fuel_flight = fuel_LTO_tot + fuel_cruise                                # whole-flight fuel, LTO + cruise [kg]
fuel_yr, CO2_yr, NOx_yr, NOx_CO2eq, CO2eq_total = calc_co2eq(fuel_flight, NOx_flight, flights_per_day * days_per_year)
print("\nAnnual fuel:", fuel_yr / 1e3, "t | CO2:", CO2_yr / 1e3, "t | NOx:", NOx_yr / 1e3, "t")
print("NOx as CO2e:", NOx_CO2eq / 1e3, "t | Total CO2e:", CO2eq_total / 1e3, "t")
print("NOx share of CO2e:", 100 * NOx_CO2eq / CO2eq_total, "%")

# Fuelburn.png: annual cruise fuel per unit area on the global 1x1 deg grid (spec: global map, kg km-2)
fuel_cruise_annual = fuel_cruise * flights_per_day * days_per_year      # annual cruise fuel [kg/yr]
lat_c, lon_c, fuel_grid = grid_mission(origin_coords, destination_coords, fuel_cruise_annual, N_grid)   # [kg/yr per cell]
fuel_density = fuel_grid / (calc_area(lat_c, lon_c) / 1e6)              # fuel per unit area [kg km-2 yr-1]
print("\nGridded annual cruise fuel:", fuel_grid.sum() / 1e3, "t/yr | expected:", fuel_cruise_annual / 1e3, "t/yr")
print("Fuel density: max", fuel_density.max(), "kg/km^2/yr")
plot_grid_map(lat_c, lon_c, fuel_density, "Fuelburn.png", "Annual cruise fuel burned [kg km$^{-2}$ yr$^{-1}$]",
              "Cruise fuel burn, LHR-BOS (A321neo, 2 flights/day)")
print("Saved Fuelburn.png")