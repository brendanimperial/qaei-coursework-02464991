# main.py
# QAEI coursework - main script
# Chosen Scenario: Legacy airline, Airbus A321neo, 2 x Pratt & Whitney PW1130G-JM, LHR -> BOS

# Importing required packages
import numpy as np
import xarray as xr
import os
import sys

from qaei_missionandemissions_helpers import (dms_to_deg, isa, calc_LTO, cruise_mission, calc_mass_end, cruise_fuel, calc_fuel_emissions, NOx_EI_BFFM2, nvPM_EI_BFFM2)
from qaei_ADVANCEDmissionandemissions_helpers import (nvPM_EI_MEEM, load_ps_params, ps_cruise_performance, ps_cruise_fuel, gc_positions, grid_trajectory, NOx_EI_P3T3,calc_NOx_trajectory)
from qaei_atmosphericresptoemissions_helpers import (calc_waypoints, grid_mission, calc_area, run_ctm, calc_burden, calc_column, calc_exposure, process_atmos, calc_co2eq, plot_grid_map, plot_sfc_cs)
from qaei_contrailmodelling_helpers import (p_sat_liquid, p_sat_ice, mixing_line, estimate_critical_temperature, survival_fraction, predict_contrail, load_contrails, contrail_co2eq, plot_monthly_ef)
from qaei_output_helpers import (make_results_dir, write_numerical)
from qaei_impactquantification_helpers import (pm25_to_morts, o3_to_morts, health_impact,aggregate_co2e, fred_annual, calc_us_vsl, deaths_to_usd, co2e_to_usd, monetize_impacts, fuel_cost_usd, contrail_ice_scaling,JET_PRICE, KG_PER_GAL)
#from pw1130g_pycycle import run_pw1130g_cached

# ---------------- Scenario ----------------
airline = "Legacy"
data_name = "ATLANTIC"        # name used in the QAEI dataset files
load_factor = 0.80            # load factor as defined in the brief
flights_per_day = 2           # one round trip per day
days_per_year = 365           # defined no. of days as 365.

# ---------------- Paths (python3 main.py path/to/data as given in Dr. Eastham spec) ----------------
data_dir = sys.argv[1] if len(sys.argv) > 1 else "."                    # folder holding Emissions, GC_Output, QAEI_Contrails
results_basic = make_results_dir("Results_Basic")                       # basic-method outputs (spec: numerical.dat + 3 maps)
figures_dir = make_results_dir("Figures")                               # extra figures for the report and reference checks for marker (not spec outputs)

# ---------------- Aircraft: Airbus A321neo ----------------
aircraft = "Airbus A321neo"
MTOW = 97.0e3                           # maximum takeoff weight [kg]
fuel_capacity = 26.3e3                  # fuel capacity [kg]
mach_cruise = 0.78                      # mach number at cruise altitude and setting 
range_max = 7400.0                      # maximum range of aircraft [km]
h_ceiling_ft = 40000.0                  # cruise ceiling [ft]
h_cruise_ft = 36000.0                   # chosen cruise altitude [ft]
h_cruise_m = h_cruise_ft * 0.3048       # chosen cruise altitude converted to [m]
T_cruise, p_cruise = isa(h_cruise_m)    # ISA static temperature [K] and pressure [Pa] at cruise using isa helper
seats = 206                             # 16J + 190Y (useful for defining ASK)
L_over_D = 20.0                         # estimated cruise L/D
wingspan = 35.80                        # wingspan of aircraft [m]

# ---------------- Engine: Pratt & Whitney PW1130G-JM ----------------
engine = "Pratt & Whitney PW1130G-JM"   # defining name for clean outpus
n_engines = 2                           # no. of engines in use on aircraft
EEDB_UID = "01P22PW165"                 # engine emissions database ID
bypass_ratio = 11.6                     # defining BPR
OPR = 38.1                              # defining overall pressure ratio
rated_thrust = 147.3                    # rated thrust of our engine F00 [kN]

# LTO data per engine, order: [Takeoff, Climb-out, Approach, Idle], from the specifciation and given
fuel_flow_LTO = np.array([1.023, 0.839, 0.279, 0.099])            # [kg/s]
EI_NOx_LTO = np.array([28.88, 22.01, 10.79, 5.74])                # [g/kg]
EI_nvPM_mass_LTO = np.array([37.7, 31.4, 0.4, 2.7])               # [mg/kg]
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

# ---------------- Scenario and route printing for outputs ------------------
print("Scenario:", airline, "-", aircraft, "with", n_engines, "x", engine)
print("Route:", origin, (round(origin_lat, 4), round(origin_lon, 4)),
      "->", destination, (round(destination_lat, 4), round(destination_lon, 4)))

# ----------------------------------------------
# ---------------- Tutorial 1 ------------------
# ----------------------------------------------

print("")
print("TUTORIAL 1:")
print("")

# Characterising the mission: LTO
fuel_LTO, NOx_LTO = calc_LTO(EI_NOx_LTO, fuel_flow_LTO)   # LTO fuel & NOx emissions (g) per engine: [kg], [g]
print("LTO fuel (per engine):", fuel_LTO, "kg")
print("LTO NOx (per engine):", NOx_LTO, "g")
_, nvPM_mass_LTO = calc_LTO(EI_nvPM_mass_LTO, fuel_flow_LTO)                                                # LTO fuel & nvPM emissions (mg) per engine: [kg], [mg]
print("LTO nvPM (by mass)  (per engine):", nvPM_mass_LTO, "mg")
_, nvPM_num_LTO = calc_LTO(EI_nvPM_num_LTO, fuel_flow_LTO)                                                  # LTO fuel & nvPM emissions (#) per engine: [kg], [#]
print("LTO nvPM (by number)  (per engine):", nvPM_num_LTO, "#")
print("Therefore for both engines on the aircraft the following fuel burn and emissions are observed: ")
fuel_LTO_tot = fuel_LTO * n_engines                                                                         # calculating total LTO fuel [kg]
print("LTO Fuel Burn (mass) (total):", fuel_LTO_tot, "kg")
NOx_LTO_tot = NOx_LTO * n_engines                                                                           # calculating NOx emissions (basic method) for LTO [g]
print("LTO NOx (mass) (total):", NOx_LTO_tot, "g")
nvPM_mass_LTO_tot = nvPM_mass_LTO * n_engines                                                               # calculating nvPM emissions (by mass) (basic method) for LTO [mg]
print("LTO nvPM (mass) (total):", nvPM_mass_LTO_tot, "mg")
nvPM_num_LTO_tot = nvPM_num_LTO * n_engines                                                                 # calculating nvPM emissions (by number) (basic method) for LTO [#]
print("LTO nvPM (number) (total):", nvPM_num_LTO_tot, "#")

# Characterising the mission: time and distance
flight_dist_total, flight_time = cruise_mission(origin_coords, destination_coords, mach_cruise, h_cruise_m)      # calculating great circle distance with helper [m]
print("Cruise distance:", flight_dist_total / 1e3, "km")
print("Cruise time:", flight_time / 3600, "h")

# Calculating mean cruise fuel flow
mass_end = calc_mass_end(MTOW, fuel_capacity, seats, load_factor)                                           # calculating mass at end of flight [kg]
fuel_cruise = cruise_fuel(L_over_D, flight_dist_total, mass_end)                                            # calculating cruise fuel utilisation [kg]
print("Mass at end of cruise:", mass_end, "kg")
print("Cruise fuel (total):", fuel_cruise, "kg")
mean_fuel_flowrate_cruise_per_engine = (fuel_cruise / flight_time) / n_engines                              # subsequently finding hte mean fuel flow rate [kg/s]
print("Mean fuel mass flow rate (per engine):", mean_fuel_flowrate_cruise_per_engine, "kg/s")

# Cruise emissions: CO2, H2O, SOx, etc. 
CO2_cruise, H2O_cruise, SO2_cruise, H2SO4_cruise = calc_fuel_emissions(fuel_cruise)   # whole aircraft emissions calculations (helpers) [kg] 
print("Cruise CO2 (total):", CO2_cruise, "kg")
print("Cruise H2O (total):", H2O_cruise, "kg")
print("Cruise SO2 (total):", SO2_cruise, "kg")
print("Cruise H2SO4 (total):", H2SO4_cruise, "kg")

# Cruise emissions: NOx (BFFM2)
EI_NOx_cruise = NOx_EI_BFFM2(np.array([fuel_flow_LTO, EI_NOx_LTO]), mach_cruise, T_cruise, p_cruise, mean_fuel_flowrate_cruise_per_engine)       # finding emissions index of NOx (cruise) [g/kg]
NOx_cruise = EI_NOx_cruise * fuel_cruise / 1000                                                                                                  # whole aircraft NOx by mass [kg]
print("Cruise EI NOx:", EI_NOx_cruise, "g/kg")
print("Cruise NOx (total):", NOx_cruise, "kg")

# Cruise emissions: nvPM (BFFM2)
EI_nvPM_mass_cruise, EI_nvPM_num_cruise = nvPM_EI_BFFM2(
    np.array([fuel_flow_LTO, EI_nvPM_mass_LTO, EI_nvPM_num_LTO]), mach_cruise, T_cruise, p_cruise, mean_fuel_flowrate_cruise_per_engine)         #finding EI of nvPM (cruise) [mg/kg], [#/kg]
nvPM_mass_cruise = EI_nvPM_mass_cruise * fuel_cruise / 1e6                                                                                       # whole aircraft nvPM by mass [kg]
nvPM_num_cruise = EI_nvPM_num_cruise * fuel_cruise                                                                                               # whole aircraft nvPM by number [#]
print("Cruise EI nvPM mass:", EI_nvPM_mass_cruise, "mg/kg")
print("Cruise EI nvPM number:", EI_nvPM_num_cruise, "#/kg")
print("Cruise nvPM mass (total):", nvPM_mass_cruise, "kg")
print("Cruise nvPM number (total):", nvPM_num_cruise, "#")

# ----------------------------------------------
# ---------------- Tutorial 2 ------------------
# ----------------------------------------------

print("")
print("TUTORIAL 2:")

# Annual operations
flights_per_year = flights_per_day * days_per_year                      # calculating number of flights per year
NOx_annual = NOx_cruise * flights_per_year                              # cruise-only NOx per year (spec) [kg/yr]
print("\nFlights per year:", flights_per_year)
print("NOx (cruise, annual):", NOx_annual / 1e3, "t/yr")

# Dividing emissions up along a track: gridding annual cruise fuel (grid_mission calls calc_waypoints)
N_grid = 1000                                                                                                               # defining number of waypoints (~5 km segments, so no cells are skipped)
fuel_cruise_annual = fuel_cruise * flights_per_year                                                                         # calculating vectors of lat and lon gridded cells [kg/yr]
lat_c, lon_c, fuel_grid = grid_mission(origin_coords, destination_coords, fuel_cruise_annual, N_grid)                       # calculating fuel densities along grid[kg/yr per cell]
fuel_density = fuel_grid / (calc_area(lat_c, lon_c) / 1e6)                                                                  # [kg km-2 yr-1]
print("Gridded cruise fuel (annual):", fuel_grid.sum() / 1e3, "t/yr")
plot_grid_map(lat_c, lon_c, fuel_density, os.path.join(results_basic, "Fuelburn.png"),
              "Annual cruise fuel burned [kg km$^{-2}$ yr$^{-1}$]", "Cruise fuel burn, LHR-BOS (A321neo, 2 flights/day)")   # Plotting Fuelburn.png
print("Saved Fuelburn.png")

# Running the CTM: linear scaling of the pre-run GEOS-Chem response
scale, delta, base = run_ctm(os.path.join(data_dir, "Emissions", f"{data_name}.nc"), os.path.join(data_dir, "GC_Output", "atlantic_data_v2.npz"), os.path.join(data_dir, "GC_Output", "base_data_v2.npz"), NOx_annual)                                                                   
print("Scale factor (airline NOx / simulated NOx):", scale)

# Processing the atmospheric response: burden, column and exposure
impacts = process_atmos(delta, base, os.path.join(data_dir, "GC_Output", "Population_2015_c48.nc"))         # calculating burden, column O3, and surface exposures
print("Change in global O3 burden:", impacts["dO3_burden_kg"] / 1e3, "t")
print("Change in column O3 (mean):", impacts["dO3_column_mean_DU"], "DU")
print("Change in column O3 (max):", impacts["dO3_column_max_DU"], "DU")
print("Change in surface O3 exposure:", impacts["dO3_sfc_exposure_ppbv"] * 1e3, "pptv")
print("Change in surface PM2.5 exposure:", impacts["dPM_sfc_exposure_ugm3"] * 1e3, "ng/m3")

# Simplified climate impact: CO2 and NOx as CO2-equivalent (GWP100, Lee et al., 2020)
fuel_yr, CO2_yr, NOx_yr, NOx_CO2eq, CO2eq_total = calc_co2eq(fuel_cruise, NOx_cruise, flights_per_year)  # calculating fuel in year, CO2, NOX, NOXCO2eq and CO2eq total [kg/yr]
print("Fuel (cruise, annual):", fuel_yr / 1e3, "t/yr")
print("CO2 (cruise, annual):", CO2_yr / 1e3, "t/yr")
print("NOx as CO2e:", NOx_CO2eq / 1e3, "t/yr")
print("Total CO2e (CO2 + NOx):", CO2eq_total / 1e3, "t/yr")
print("CO2 share of CO2 + NOx:", CO2_yr / CO2eq_total * 100, "%")

# Ozone.png and PM.png: surface changes on the cubed-sphere grid (spec: global maps, pptv and ng m-3)
grid_data = xr.open_dataset(os.path.join(data_dir, "GC_Output", "c48_grid.nc4"))                                # cubed-sphere lat/lon for plotting from data
f, ax, _, _ = plot_sfc_cs(grid_data, delta["mean_sfc_O3"] * 1e12, "Change in surface O$_3$ [pptv]",             # plotting Ozone.png for changes in surface ozone on plot
                          "Change in annual mean surface ozone, LHR-BOS (A321neo, 2 flights/day)")
f.savefig(os.path.join(results_basic, "Ozone.png"), dpi=200, bbox_inches="tight")
f, ax, _, _ = plot_sfc_cs(grid_data, delta["mean_sfc_PM"] * 1e3, "Change in surface PM$_{2.5}$ [ng m$^{-3}$]",  # plotting PM.png for changes in surface PM on plot
                          "Change in annual mean surface PM$_{2.5}$, LHR-BOS (A321neo, 2 flights/day)")
f.savefig(os.path.join(results_basic, "PM.png"), dpi=200, bbox_inches="tight")
print("Saved Ozone.png and PM.png")

# ----------------------------------------------
# ---------------- Tutorial 3 ------------------
# ----------------------------------------------

print("")
print("TUTORIAL 3:")
print("")

t0_UTC = 9.0                                                            # simulated take-off time [h UTC] (from brief)

# Contrail formation at cruise: saturation vapour pressures (WMO approximations)
e_sl_cruise = p_sat_liquid(T_cruise)                                      # saturation over liquid water at cruise [Pa]
e_si_cruise = p_sat_ice(T_cruise)                                         # saturation over ice at cruise [Pa]
print("\nCruise saturation vapour pressure (liquid):", e_sl_cruise, "Pa")
print("Cruise saturation vapour pressure (ice):", e_si_cruise, "Pa")
# Mixing line gradient (Q = 44 MJ/kg, overall efficiency as Breguet)
eta_basic = 0.3                                        # overall propulsion efficiency assumed [-]
G_cruise = mixing_line(p_cruise, eta_basic)            # mixing line calculation[Pa/K]
print("Mixing line gradient G:", G_cruise, "Pa/K")
# Schmidt-Appleman criterion at cruise for a representative ice-supersaturated region 
RHi_cruise = 1.10                                                                # assumed ambient RHi = 110% in the ice supersaturated region
p_h2o_cruise = RHi_cruise * e_si_cruise                                          # ambient water partial pressure [Pa]
T_LM_cruise, T_LC_cruise = estimate_critical_temperature(G_cruise, p_h2o_cruise) # Gierens (2021) [K]
dT_SAC_cruise = T_cruise - T_LC_cruise                                           # < 0 means a contrail forms [K]
_, T_min_cruise = estimate_critical_temperature(G_cruise, 0.0)                   # dry-air threshold from Gierens 2021 Eq. 22 [K]
print("SAC maximum threshold temperature T_LM:", T_LM_cruise, "K")
print("SAC threshold temperature T_LC (RHi = 110%):", T_LC_cruise, "K")
print("SAC dry-air threshold temperature T_min:", T_min_cruise, "K")
print("dT_SAC at cruise (RHi = 110%):", dT_SAC_cruise, "K")

# Early plume model: activation (Brauer 2021 / Teoh 2022) and vortex survival (LU2025 Supplement code)
V_cruise = flight_dist_total / flight_time                                                                          # true airspeed [m/s]
fuel_flow_cruise = fuel_cruise / flight_time                                                                        # whole aircraft [kg/s]
mass_mid = mass_end + fuel_cruise / 2                                                                               # mid-cruise mass (assumption) [kg]
f_a, f_Ns, f_surv = survival_fraction(dT_SAC_cruise, T_cruise, p_cruise, RHi_cruise, fuel_flow_cruise, V_cruise,
                                      mass_mid, wingspan, EI_nvPM_num_cruise)                                       # calcualting survival fraction
N_ice_cruise, _ = predict_contrail(T_cruise, p_cruise, RHi_cruise, eta_basic, fuel_flow_cruise, V_cruise, mass_mid,
                                   wingspan, EI_nvPM_num_cruise)                                                    # and thus surviving ice crystals [#/m]
print("Activation fraction f_a:", f_a)
print("Vortex survival fraction f_Ns:", f_Ns)
print("Surviving ice crystals per metre (RHi = 110%):", float(N_ice_cruise), "#/m")

# SAF scenario (50% fewer particles) applied to surviving ice crystals relative to business as usual case
N_ice_SAF, _ = predict_contrail(T_cruise, p_cruise, RHi_cruise, eta_basic, fuel_flow_cruise, V_cruise, mass_mid,
                                wingspan, 0.5 * EI_nvPM_num_cruise)                                              # calculating number of ice crystals surviving with 50% less particulates [#/m]
print("SAF / BAU surviving ice crystals (RHi = 110%):", float(N_ice_SAF / N_ice_cruise)) 

# Contrail climate impact: pre-calculated CoCiP data (basic method), return leg assumed same as outbound
ef_flights, t_flights, dist_contrail_km = load_contrails(os.path.join(data_dir, "QAEI_Contrails"), data_name)             # loading the contrail data...[J], [datetime64], [km]
contrails = contrail_co2eq(ef_flights, flights_per_year)                                                                  # finding co2eq based on the data
print("\nContrail flights simulated (LHR-BOS outbound, 1 per day; return leg assumed equal):", contrails["n_flights_sim"])
print("Contrail energy forcing per flight (mean):", contrails["ef_mean_J"], "J")
print("Contrail energy forcing per flight (std):", contrails["ef_std_J"], "J")
print("Flights with net warming contrail:", contrails["frac_warming_pct"], "%")
print("Flights with net cooling contrail:", contrails["frac_cooling_pct"], "%")
print("Flights with no persistent contrail:", contrails["frac_none_pct"], "%")
print("Contrail climate impact (annual):", contrails["co2eq_annual_t"], "tCO2eq/yr")
print("Contrail climate impact (1 standard error):", contrails["co2eq_annual_se_t"], "tCO2eq/yr")
print("Local solar time, take-off -> end of cruise:", t0_UTC + origin_lon / 15, "->", t0_UTC + flight_time / 3600 + destination_lon / 15, "h")
# Monthly contrail EF figure
plot_monthly_ef(ef_flights, t_flights, dist_contrail_km, os.path.join(figures_dir, "Contrails_monthly.png"))
print("Saved Contrails_monthly.png")

# ----------------------------------------------------------------
# ------------------------ Tutorial 4 ----------------------------
# ----------------------------------------------------------------

print("")
print("TUTORIAL 4:")
print("")

# Tutorial 4: Estimating mortalities due to pm2.5 and O3, also aggregating total emissions for reference
morts_o3, morts_pm = health_impact(impacts["dO3_sfc_exposure_ppbv"], impacts["dPM_sfc_exposure_ugm3"])    # running helpers to calculate mortalities
print("O3 mortalities:", morts_o3, "deaths/yr")                          
print("PM2.5 mortalities:", morts_pm, "deaths/yr")
co2e_total, co2e_shares = aggregate_co2e(CO2_yr / 1e3, NOx_CO2eq / 1e3, contrails["co2eq_annual_t"])      # calculating the CO2e totals...
print("Total climate impact (CO2 + NOx + contrails):", co2e_total, "tCO2eq/yr")
# Tutorial 4: Estimating the value/cost of mortality
vsl = calc_us_vsl(2024)                                                                                         # calculating vsl in 2024 since the SSC was quoted for 2024 in the tutorial and so was chosen for the basis of my coursework.  
print("US VSL (2024):", vsl / 1e6, "million USD2024")
costs = monetize_impacts(morts_o3, morts_pm, CO2_yr / 1e3, NOx_CO2eq / 1e3, contrails["co2eq_annual_t"], vsl)   # using monetize_impacts to calculate mortalities costs as well as climate
print("Monetised impacts (USD2024/yr):")
for k, v in costs.items():
    print(f"  {k}: {v / 1e6:.3f} million")

# ---------------- Results_Basic/numerical.dat ----------------\
# this code was made to attach all of the above calulated metrics into the results_basic file required by the brief.
numerical_basic = [
    ("Annual cruise fuel burn",                                  fuel_yr,                                "kg/yr"),
    ("Annual cruise CO2 emissions",                              CO2_yr,                                 "kg CO2/yr"),
    ("Annual cruise NOx emissions",                              NOx_annual,                             "kg NOx/yr (NO2 basis)"),
    ("Annual cruise nvPM emissions (number)",                    nvPM_num_cruise * flights_per_year,     "particles/yr"),
    ("Total change in global ozone burden",                      impacts["dO3_burden_kg"] / 1e9,         "Tg"),
    ("Ozone mortalities worldwide",                              morts_o3,                                   "deaths/yr"),
    ("PM2.5 mortalities worldwide",                              morts_pm,                                   "deaths/yr"),
    ("Climate impact, CO2",                                      CO2_yr / 1e3,                           "tCO2eq/yr"),
    ("Climate impact, NOx",                                      NOx_CO2eq / 1e3,                        "tCO2eq/yr"),
    ("Climate impact, CO2 + NOx",                                CO2eq_total / 1e3,                      "tCO2eq/yr"),
    ("Climate impact, contrails",                                contrails["co2eq_annual_t"],            "tCO2eq/yr"),
    ("Fraction of flight distance producing no contrail",        contrails["frac_none_pct"],             "%"),
    ("Fraction of flight distance producing net cooling contrail", contrails["frac_cooling_pct"],        "%"),
    ("Fraction of flight distance producing net warming contrail", contrails["frac_warming_pct"],        "%"),
    ("Monetary value, climate: CO2",                             costs["CO2"],                                   "USD2024/yr"),
    ("Monetary value, climate: NOx",                             costs["NOx"],                                   "USD2024/yr"),
    ("Monetary value, climate: contrails",                       costs["contrails"],                                   "USD2024/yr"),
    ("Monetary value, air quality: ozone",                       costs["O3"],                                   "USD2024/yr"),
    ("Monetary value, air quality: PM2.5",                       costs["PM2.5"],                                   "USD2024/yr"),
    ("Monetary value, total",                                    costs["total"],                                   "USD2024/yr"),
]
header_basic = (f"QAEI coursework - BASIC methods\n"
                f"{airline} airline, {aircraft}, {n_engines} x {engine}, {origin}-{destination}, "
                f"{flights_per_year} flights/yr (one round trip per day), cruise emissions only\n"
                f"Contrails: pre-calculated CoCiP (LHR-BOS, 365 flights, 2019); return leg assumed equal to outbound\n"
                f"Contrail distance fractions: each flight's route distance is classified by the sign of its net EF (the data only gave one EF per flight)\n"
                f"Valuation: VSL {vsl/1e6:.2f} M USD2024 (US EPA, scaled with FRED data) and SCC 226 USD2024/tCO2 as in the final tutorial.")
write_numerical(os.path.join(results_basic, "numerical.dat"), numerical_basic, header_basic)
print(f"\nSaved {os.path.join(results_basic, 'numerical.dat')}")

# ----------------------------------------------------------------
# ------------- Part B: SAF scenario (basic methods) -------------
# ----------------------------------------------------------------

print("")
print("SAF SCENARIO:")
print("")

# SAF (CW brief): 5% less NOx, 50% fewer nvPM particles, sulphur-free, double the fuel price.
f_NOx_SAF = 0.95                                                        # NOx scaling, applied to the linear CTM response
n_ratio_SAF = float(N_ice_SAF / N_ice_cruise)                           # surviving ice crystal ratio from Tutorial 3
extra_cost_SAF = fuel_cost_usd(fuel_yr / 1e3)                           # SAF at 2x price [USD2024/yr]

morts_o3_SAF, morts_pm_SAF = health_impact(f_NOx_SAF * impacts["dO3_sfc_exposure_ppbv"],
                                           f_NOx_SAF * impacts["dPM_sfc_exposure_ugm3"])   # [deaths/yr]

costs_SAF, f_ctr_SAF = {}, {}                                                                                  # central case and Burkhardt et al. (2018) 90% range
for case in ["mean", "low", "high"]:
    f_ctr_SAF[case] = contrail_ice_scaling(n_ratio_SAF, case)                                                  # contrail EF scaling [-]
    costs_SAF[case] = monetize_impacts(morts_o3_SAF, morts_pm_SAF, CO2_yr / 1e3, f_NOx_SAF * NOx_CO2eq / 1e3,
                                       f_ctr_SAF[case] * contrails["co2eq_annual_t"], vsl)                     # [USD2024/yr]
avoided_SAF = {case: costs["total"] - costs_SAF[case]["total"] for case in costs_SAF}                          # damage avoided [USD2024/yr]

print("SAF / BAU surviving ice crystals:", n_ratio_SAF)
print("SAF contrail EF factor (mean, low, high):", f_ctr_SAF["mean"], f_ctr_SAF["low"], f_ctr_SAF["high"])
print("SAF O3 mortalities:", morts_o3_SAF, "deaths/yr")
print("SAF PM2.5 mortalities:", morts_pm_SAF, "deaths/yr")
print("Jet fuel price:", JET_PRICE / KG_PER_GAL * 1e3, "USD2024/t")
print("SAF NOx (cruise, annual):", f_NOx_SAF * NOx_yr / 1e3, "t/yr")
print("SAF nvPM number (cruise, annual):", 0.5 * nvPM_num_cruise * flights_per_year, "particles/yr")
print("SAF CO2 + NOx CO2e:", (CO2_yr + f_NOx_SAF * NOx_CO2eq) / 1e3, "t/yr")
print("SAF contrail climate impact:", f_ctr_SAF["mean"] * contrails["co2eq_annual_t"], "tCO2eq/yr")
print(f"\n{'':12s} {'BAU':>8s} {'SAF':>8s}   (million USD2024/yr)")
for k in costs:
    print(f"{k:12s} {costs[k] / 1e6:8.2f} {costs_SAF['mean'][k] / 1e6:8.2f}")
print("\nAdditional SAF fuel cost:", extra_cost_SAF / 1e6, "million USD2024/yr")
for case in ["mean", "low", "high"]:
    print(f"Damage avoided ({case}): {avoided_SAF[case] / 1e6:.2f}, net benefit: "
          f"{(avoided_SAF[case] - extra_cost_SAF) / 1e6:.2f} million USD2024/yr")

# Cost-benefit metrics for the report
share_AQ = costs["air_quality"] / costs["total"]                         # air-quality share of BAU damage 
breakeven_premium = avoided_SAF["mean"] / extra_cost_SAF                 # max SAF price premium for net zero (fraction of fuel price) 
breakeven_LCA = (extra_cost_SAF - avoided_SAF["mean"]) / costs["CO2"]    # min life-cycle CO2 credit for net zero 

# NOx uncertainty (Appendix B, sensitivity_advanced.py): scales the NOx-driven part of the avoided damage linearly
NOx_range = [-0.113, 0.063]                                                        # NOx uncertainty range 
avoided_NOx = sum(costs[k] - costs_SAF["mean"][k] for k in ["O3", "PM2.5", "NOx"]) # NOx-driven avoided damage [USD2024/yr]
avoided_ctr = costs["contrails"] - costs_SAF["mean"]["contrails"]                  # contrail avoided damage [USD2024/yr]
avoided_NOx_range = [avoided_NOx * (1 + r) + avoided_ctr for r in NOx_range]       # avoided damage over NOx range [USD2024/yr]

print("\nAir-quality share of BAU damage:", share_AQ * 100, "%")
print("Break-even SAF price premium:", breakeven_premium * 100, "%")
print("Break-even life-cycle CO2 credit:", breakeven_LCA * 100, "%")
print("Damage avoided over NOx range:", avoided_NOx_range[0] / 1e6, "to", avoided_NOx_range[1] / 1e6, "million USD2024/yr")
print("Net benefit over NOx range:", (avoided_NOx_range[0] - extra_cost_SAF) / 1e6, "to",
      (avoided_NOx_range[1] - extra_cost_SAF) / 1e6, "million USD2024/yr")

# ----------------------------------------------------------------
# ------------------ ADVANCED Method (Set 1) ---------------------
# ----------------------------------------------------------------

# ADVANCED: Poll-Schumann (PS) fuel burn 
ps = load_ps_params("A21N")                                             # PS aircraft parameters (Part 3, Tables 1-2)
mass_end_PS = ps["OEM_i_kg"] + seats * 100.0 * load_factor              # end-of-cruise mass using PS-table empty mass [kg]
mass_end_card = mass_end                                                # end-of-cruise mass using data-card estimate [kg]

traj_PS = {}                                                                                                   # PS trajectory for each mass case
fuel_PS = {}                                                                                                   # PS total cruise fuel for each mass case [kg]
print("\nADVANCED")
for key, label, m_end in [("table", "PS-table mass", mass_end_PS), ("card", "Data-card mass", mass_end_card)]: # looping over the two end-of-cruise mass cases [kg]
    fuel_PS[key], time_PS, tr = ps_cruise_fuel(m_end, flight_dist_total, mach_cruise, h_cruise_m, ps)          # stepping back from end mass: cruise fuel [kg], time [s] and step-by-step trajectory
    pos = gc_positions(origin_coords, destination_coords, tr["s_mid"] / flight_dist_total)                     # step midpoint positions along the great circle [deg]
    tr["lat"], tr["lon"] = pos[:, 0], pos[:, 1]                                                                # attaching lat/lon to each step for gridding [deg]
    traj_PS[key] = tr                                                                                          # storing the trajectory for this mass case
    print(f"PS cruise fuel ({label}):", fuel_PS[key], "kg")

# ADVANCED: NOx emissions using pyCycle
# pyCycle engine model: run it if OpenMDAO/pyCycle work, otherwise load the committed results
pycycle_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pycycle_results.npz")   # saved results from my latest pyCycle run
try:
    from pw1130g_pycycle import run_pw1130g
    res = run_pw1130g()                                                    # P3 [kPa], T3 [K], thrust [kN] at LTO and cruise points
except ImportError:                                                        # pyCycle/OpenMDAO not installed
    with np.load(pycycle_file) as d:
        res = {k: d[k] for k in d.files}
    print("pyCycle not installed: loaded pycycle_results.npz")
except Exception as err:                                                   # pyCycle installed but failed (e.g. 4.4.0 with NumPy 2.x!!!)
    with np.load(pycycle_file) as d:
        res = {k: d[k] for k in d.files}
    print(f"pyCycle failed ({type(err).__name__}): loaded pycycle_results.npz")
EI_cr = NOx_EI_P3T3(res['P3_CR'], res['T3_CR'], res['P3_LTO'], res['T3_LTO'], EI_NOx_LTO)         # P3T3 method: LTO EI NOx corrected to cruise combustor conditions [g/kg]

NOx_step_PS, NOx_PS, EI_NOx_PS = {}, {}, {}                                                       # NOx per step [kg], total [kg] and mean EI [g/kg] for each mass case
for key, label in [("table", "PS-table mass"), ("card", "Data-card mass")]:                       # looping over the two mass cases
    tr = traj_PS[key]                                                                             # PS trajectory for this mass case
    NOx_step_PS[key], NOx_PS[key], EI_NOx_PS[key] = calc_NOx_trajectory(
        tr["thrust"] / n_engines / 1e3, tr["fuel"], res['Fn_CR'], EI_cr)                          # EI matched to each step's thrust per engine [kN], times step fuel [kg]
    print(f"Cruise EI NOx ({label}):", EI_NOx_PS[key], "g/kg")                                  
    print(f"Cruise NOx ({label}):", NOx_PS[key], "kg")

# ADVANCED: nvPM emissions (kg and #) using MEEM along the PS trajectory:
EI_nvPM_mass_MEEM, EI_nvPM_num_MEEM = nvPM_EI_MEEM(np.array([EI_nvPM_mass_LTO, EI_nvPM_num_LTO]),
                                                   mach_cruise, T_cruise, p_cruise, OPR)          # MEEM: LTO nvPM EIs scaled to cruise T, p and Mach via OPR [mg/kg], [#/kg]
print("Cruise EI nvPM mass:", EI_nvPM_mass_MEEM, "mg/kg")
print("Cruise EI nvPM number:", EI_nvPM_num_MEEM, "#/kg")                                         
nvPM_mass_PS, nvPM_num_PS = {}, {}                                                                # cruise nvPM mass [kg] and number [#] for each mass case
for key, label in [("table", "PS-table mass"), ("card", "Data-card mass")]:                       # looping over the two mass cases
    nvPM_mass_PS[key] = EI_nvPM_mass_MEEM * traj_PS[key]["fuel"].sum() / 1e6                      # EI x total PS cruise fuel [kg]
    nvPM_num_PS[key] = EI_nvPM_num_MEEM * traj_PS[key]["fuel"].sum()                              # EI x total PS cruise fuel [#]
    print(f"Cruise nvPM number ({label}):", nvPM_num_PS[key], "#")

# ADVANCED: composition, climate and outputs\
results_adv = make_results_dir("Results_Advanced")
case = "table"                                                          # main advanced case: PS-table mass ("card" = sensitivity)
fuel_adv = traj_PS[case]["fuel"].sum()                                  # cruise fuel per flight [kg]
NOx_adv = NOx_PS[case]                                                  # cruise NOx per flight [kg]
NOx_annual_adv = NOx_adv * flights_per_year                             # [kg/yr]
nvPM_num_annual_adv = nvPM_num_PS[case] * flights_per_year              # [#/yr]
print("NOx (cruise, annual):", NOx_annual_adv / 1e3, "t/yr")

# Fuelburn.png from the PS trajectory (gridded along the route)
tr = traj_PS[case]                                                                                                             # PS trajectory for the chosen mass case
lat_c, lon_c, fuel_grid_adv = grid_trajectory(origin_coords, destination_coords, tr["s_mid"] / flight_dist_total,
                                              tr["fuel"] * flights_per_year)                                                   # binning each step's annual fuel at its midpoint [kg/yr per cell]
plot_grid_map(lat_c, lon_c, fuel_grid_adv / (calc_area(lat_c, lon_c) / 1e6), os.path.join(results_adv, "Fuelburn.png"),
              "Annual cruise fuel burned [kg km$^{-2}$ yr$^{-1}$]", "PS cruise fuel burn, LHR-BOS (A321neo, 2 flights/day)")   # plotting fuel per unit area [kg km-2 yr-1]
print("Saved Fuelburn.png")

# CTM scaled by advanced NOx
scale_adv, delta_adv, base_adv = run_ctm(os.path.join(data_dir, "Emissions", f"{data_name}.nc"),
                                         os.path.join(data_dir, "GC_Output", "atlantic_data_v2.npz"),
                                         os.path.join(data_dir, "GC_Output", "base_data_v2.npz"), NOx_annual_adv)              # same linear scaling as Tutorial 2, using the advanced annual NOx [kg/yr]
impacts_adv = process_atmos(delta_adv, base_adv, os.path.join(data_dir, "GC_Output", "Population_2015_c48.nc"))                # burden, column and surface exposures (advanced)
print("Change in global O3 burden:", impacts_adv["dO3_burden_kg"] / 1e3, "t")
print("Change in surface O3 exposure:", impacts_adv["dO3_sfc_exposure_ppbv"] * 1e3, "pptv")
print("Change in surface PM2.5 exposure:", impacts_adv["dPM_sfc_exposure_ugm3"] * 1e3, "ng/m3")

# CO2 + NOx climate impact
fuel_yr_adv, CO2_yr_adv, NOx_yr_adv, NOx_CO2eq_adv, CO2eq_total_adv = calc_co2eq(fuel_adv, NOx_adv, flights_per_year)          # annual fuel, CO2, NOx and CO2e using PS fuel and P3T3 NOx [kg/yr]
print("Total CO2e (CO2 + NOx):", CO2eq_total_adv / 1e3, "t/yr")

# Ozone.png and PM.png
f, ax, _, _ = plot_sfc_cs(grid_data, delta_adv["mean_sfc_O3"] * 1e12, "Change in surface O$_3$ [pptv]",
                          "Change in annual mean surface ozone, LHR-BOS (advanced)")                                     # plotting change in surface ozone, mol/mol -> pptv
f.savefig(os.path.join(results_adv, "Ozone.png"), dpi=200, bbox_inches="tight")
f, ax, _, _ = plot_sfc_cs(grid_data, delta_adv["mean_sfc_PM"] * 1e3, "Change in surface PM$_{2.5}$ [ng m$^{-3}$]",
                          "Change in annual mean surface PM$_{2.5}$, LHR-BOS (advanced)")                                # plotting change in surface PM2.5, ug m-3 -> ng m-3
f.savefig(os.path.join(results_adv, "PM.png"), dpi=200, bbox_inches="tight")
print("Saved Ozone.png and PM.png")
# Health and monetised impacts (Tutorial 4 routines, advanced inputs)
morts_o3_adv, morts_pm_adv = health_impact(impacts_adv["dO3_sfc_exposure_ppbv"], impacts_adv["dPM_sfc_exposure_ugm3"])   # O3 and PM2.5 mortalities from advanced exposures [deaths/yr]
costs_adv = monetize_impacts(morts_o3_adv, morts_pm_adv, CO2_yr_adv / 1e3, NOx_CO2eq_adv / 1e3,
                             contrails["co2eq_annual_t"], vsl)                                                           # monetised impacts [USD2024/yr]; contrails kept from the basic CoCiP data
print("O3 mortalities:", morts_o3_adv, "deaths/yr")
print("PM2.5 mortalities:", morts_pm_adv, "deaths/yr")
print("Monetised impacts, total:", costs_adv["total"] / 1e6, "million USD2024/yr")

# Results_Advanced/numerical.dat (contrails unchanged: advanced set is Emissions)
numerical_adv = [
    ("Annual cruise fuel burn",                                  fuel_yr_adv,                            "kg/yr"),
    ("Annual cruise CO2 emissions",                              CO2_yr_adv,                             "kg CO2/yr"),
    ("Annual cruise NOx emissions",                              NOx_annual_adv,                         "kg NOx/yr (NO2 basis)"),
    ("Annual cruise nvPM emissions (number)",                    nvPM_num_annual_adv,                    "particles/yr"),
    ("Total change in global ozone burden",                      impacts_adv["dO3_burden_kg"] / 1e9,     "Tg"),
    ("Ozone mortalities worldwide",                              morts_o3_adv,                           "deaths/yr"),
    ("PM2.5 mortalities worldwide",                              morts_pm_adv,                           "deaths/yr"),
    ("Climate impact, CO2",                                      CO2_yr_adv / 1e3,                       "tCO2eq/yr"),
    ("Climate impact, NOx",                                      NOx_CO2eq_adv / 1e3,                    "tCO2eq/yr"),
    ("Climate impact, CO2 + NOx",                                CO2eq_total_adv / 1e3,                  "tCO2eq/yr"),
    ("Climate impact, contrails",                                contrails["co2eq_annual_t"],            "tCO2eq/yr"),
    ("Fraction of flight distance producing no contrail",        contrails["frac_none_pct"],             "%"),
    ("Fraction of flight distance producing net cooling contrail", contrails["frac_cooling_pct"],        "%"),
    ("Fraction of flight distance producing net warming contrail", contrails["frac_warming_pct"],        "%"),
    ("Monetary value, climate: CO2",                             costs_adv["CO2"],                       "USD2024/yr"),
    ("Monetary value, climate: NOx",                             costs_adv["NOx"],                       "USD2024/yr"),
    ("Monetary value, climate: contrails",                       costs_adv["contrails"],                 "USD2024/yr"),
    ("Monetary value, air quality: ozone",                       costs_adv["O3"],                        "USD2024/yr"),
    ("Monetary value, air quality: PM2.5",                       costs_adv["PM2.5"],                     "USD2024/yr"),
    ("Monetary value, total",                                    costs_adv["total"],                     "USD2024/yr"),
]
header_adv = (f"QAEI coursework - ADVANCED method (Set 1: Emissions)\n"
              f"{airline} airline, {aircraft}, {n_engines} x {engine}, {origin}-{destination}, "
              f"{flights_per_year} flights/yr (one round trip per day), cruise emissions only\n"
              f"Fuel: Poll-Schumann (PS-table mass); NOx: pyCycle PW1130G + P3T3; nvPM: MEEM\n"
              f"Contrails: pre-calculated CoCiP (as basic)\n"
              f"Contrail distance fractions: each flight's route distance is classified by the sign of its net EF (the data only gave one EF per flight)\n"
              f"Valuation: VSL {vsl/1e6:.2f} M USD2024 (US EPA, scaled with FRED data) and SCC 226 USD2024/tCO2 as in the final tutorial.")
write_numerical(os.path.join(results_adv, "numerical.dat"), numerical_adv, header_adv)
print(f"Saved {os.path.join(results_adv, 'numerical.dat')} and maps")