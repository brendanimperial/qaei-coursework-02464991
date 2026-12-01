# main.py
# QAEI coursework - main script
# Chosen Scenario: Legacy airline, Airbus A321neo, 2 x Pratt & Whitney PW1100G, LHR -> BOS

# Importing required packages
import numpy as np
import xarray as xr
import os
import sys

from qaei_missionandemissions_helpers import (dms_to_deg, isa, calc_LTO, cruise_mission, calc_mass_end, cruise_fuel, calc_fuel_emissions, NOx_EI_BFFM2, nvPM_EI_BFFM2)
from qaei_ADVANCEDmissionandemissions_helpers import (nvPM_EI_MEEM, load_ps_params, ps_cruise_performance, ps_cruise_fuel,
                                                      gc_positions, grid_trajectory)
from qaei_atmosphericresptoemissions_helpers import (calc_waypoints, grid_mission, calc_area, run_ctm, calc_burden, calc_column, calc_exposure, process_atmos, calc_co2eq, plot_grid_map, plot_sfc_cs)
from qaei_contrailmodelling_helpers import (p_sat_liquid, p_sat_ice, mixing_line, estimate_critical_temperature, survival_fraction, predict_contrail, load_contrails, contrail_co2eq, plot_monthly_ef)
from qaei_output_helpers import (make_results_dir, write_numerical)

# ---------------- Scenario ----------------
airline = "Legacy"
data_name = "ATLANTIC"        # name used in the QAEI dataset files
load_factor = 0.80
flights_per_day = 2           # one round trip per day
days_per_year = 365

# ---------------- Paths (python3 main.py path/to/data as given in Dr. Eastham spec) ----------------
data_dir = sys.argv[1] if len(sys.argv) > 1 else "."                    # folder holding Emissions, GC_Output, QAEI_Contrails
results_basic = make_results_dir("Results_Basic")                       # basic-method outputs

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

# ----------------------------------------------
# ---------------- Tutorial 1 ------------------
# ----------------------------------------------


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

# ----------------------------------------------
# ---------------- Tutorial 2 ------------------
# ----------------------------------------------


# Annual operations
flights_per_year = flights_per_day * days_per_year                      # [-]
NOx_annual = NOx_cruise * flights_per_year                              # cruise-only NOx per year (spec) [kg/yr]
print("\nFlights per year:", flights_per_year)
print("NOx (cruise, annual):", NOx_annual / 1e3, "t/yr")

# Dividing emissions up along a track: gridding annual cruise fuel (grid_mission calls calc_waypoints)
N_grid = 1000                                                           # waypoints (~5 km segments, so no cells are skipped)
fuel_cruise_annual = fuel_cruise * flights_per_year                     # [kg/yr]
lat_c, lon_c, fuel_grid = grid_mission(origin_coords, destination_coords, fuel_cruise_annual, N_grid)  # [kg/yr per cell]
fuel_density = fuel_grid / (calc_area(lat_c, lon_c) / 1e6)              # [kg km-2 yr-1]
print("Gridded cruise fuel (annual):", fuel_grid.sum() / 1e3, "t/yr")
plot_grid_map(lat_c, lon_c, fuel_density, os.path.join(results_basic, "Fuelburn.png"),
              "Annual cruise fuel burned [kg km$^{-2}$ yr$^{-1}$]", "Cruise fuel burn, LHR-BOS (A321neo, 2 flights/day)")
print("Saved Fuelburn.png")

# Running the CTM: linear scaling of the pre-run GEOS-Chem response
scale, delta, base = run_ctm(os.path.join(data_dir, "Emissions", f"{data_name}.nc"), os.path.join(data_dir, "GC_Output", "atlantic_data_v2.npz"), os.path.join(data_dir, "GC_Output", "base_data_v2.npz"), NOx_annual)
print("Scale factor (airline NOx / simulated NOx):", scale)

# Processing the atmospheric response: burden, column and exposure
impacts = process_atmos(delta, base, os.path.join(data_dir, "GC_Output", "Population_2015_c48.nc"))
print("Change in global O3 burden:", impacts["dO3_burden_kg"] / 1e3, "t")
print("Change in column O3 (mean):", impacts["dO3_column_mean_DU"], "DU")
print("Change in column O3 (max):", impacts["dO3_column_max_DU"], "DU")
print("Change in surface O3 exposure:", impacts["dO3_sfc_exposure_ppbv"] * 1e3, "pptv")
print("Change in surface PM2.5 exposure:", impacts["dPM_sfc_exposure_ugm3"] * 1e3, "ng/m3")

# Simplified climate impact: CO2 and NOx as CO2-equivalent (GWP100, Lee et al., 2020)
fuel_yr, CO2_yr, NOx_yr, NOx_CO2eq, CO2eq_total = calc_co2eq(fuel_cruise, NOx_cruise, flights_per_year)  # [kg/yr]
print("Fuel (cruise, annual):", fuel_yr / 1e3, "t/yr")
print("CO2 (cruise, annual):", CO2_yr / 1e3, "t/yr")
print("NOx as CO2e:", NOx_CO2eq / 1e3, "t/yr")
print("Total CO2e (CO2 + NOx):", CO2eq_total / 1e3, "t/yr")

# Ozone.png and PM.png: surface changes on the cubed-sphere grid (spec: global maps, pptv and ng m-3)
grid_data = xr.open_dataset(os.path.join(data_dir, "GC_Output", "c48_grid.nc4"))                   # cubed-sphere lat/lon for plotting
f, ax, _, _ = plot_sfc_cs(grid_data, delta["mean_sfc_O3"] * 1e12, "Change in surface O$_3$ [pptv]",
                          "Change in annual mean surface ozone, LHR-BOS (A321neo, 2 flights/day)")
f.savefig(os.path.join(results_basic, "Ozone.png"), dpi=200, bbox_inches="tight")
f, ax, _, _ = plot_sfc_cs(grid_data, delta["mean_sfc_PM"] * 1e3, "Change in surface PM$_{2.5}$ [ng m$^{-3}$]",
                          "Change in annual mean surface PM$_{2.5}$, LHR-BOS (A321neo, 2 flights/day)")
f.savefig(os.path.join(results_basic, "PM.png"), dpi=200, bbox_inches="tight")
print("Saved Ozone.png and PM.png")

# ----------------------------------------------
# ---------------- Tutorial 3 ------------------
# ----------------------------------------------

# Saturation vapour pressures (WMO approximations): check against hand-calculated values
print("\nSaturation vapour pressure check:")
T_test = np.array([220.0, 230.0, 240.0, 273.15])                        # [K]
e_sl_expected = np.array([4.418, 13.64, 37.85, 611.21])                 # [Pa]
e_si_expected = np.array([2.655, 8.955, 27.29, 611.31])                 # [Pa]
for T, el, ei, el_x, ei_x in zip(T_test, p_sat_liquid(T_test), p_sat_ice(T_test), e_sl_expected, e_si_expected):
    print(f"  T = {T:.2f} K | e_s,l = {el:.3f} Pa (expect {el_x}) | e_s,i = {ei:.3f} Pa (expect {ei_x}) | ratio l/i = {el / ei:.3f}")

# At cruise (ISA, 36,000 ft)
print(f"  Cruise T = {T_cruise:.2f} K: e_s,l = {p_sat_liquid(T_cruise):.3f} Pa, e_s,i = {p_sat_ice(T_cruise):.3f} Pa")

# Mixing line gradient: check against hand-calculated values (Q = 44 MJ/kg)
print("\nMixing line gradient check:")
eta_basic = 0.3                                                         # overall efficiency, same as Breguet [-]
G_cruise = mixing_line(p_cruise, eta_basic)                             # [Pa/K]
print(f"  Cruise (p = {p_cruise:.0f} Pa, eta = {eta_basic}): G = {G_cruise:.4f} Pa/K (expect 1.4772)")
print(f"  Cruise (eta = 0.336, PS end-of-cruise): G = {mixing_line(p_cruise, 0.336):.4f} Pa/K (expect 1.5572)")
p_test = np.array([20000.0, 30000.0])                                   # [Pa]
print("  p = 20000, 30000 Pa:", mixing_line(p_test, eta_basic), "Pa/K (expect 1.2997, 1.9496)")
print("  G <= 2 Pa/K (Gierens 2021 fit valid)?", G_cruise <= 2.0)

# SAC threshold temperature: reproduce the "Some examples" slide table + cruise case (eta = 0.3, Q = 44 MJ/kg)
print("\nSAC check (dT_SAC = T_amb - T_LC; < 0 means a contrail forms):")
T_amb = np.array([220.0, 230.0, 240.0, T_cruise])                       # [K]
p_amb = np.array([200e2, 300e2, 250e2, p_cruise])                       # [Pa]
RHi = np.array([0.99, 1.10, 1.05, 1.10])                                # [-]
dT_expected = [-1.60, 1.55, 0.71, -5.25]                                # [K] (slide handwritten: -1.5, +1.6, +0.6)

p_h2o = RHi * p_sat_ice(T_amb)                                          # ambient water partial pressure [Pa]
G = mixing_line(p_amb, eta_basic)                                       # [Pa/K]
T_LM, T_LC = estimate_critical_temperature(G, p_h2o)                    # [K]
dT_SAC = T_amb - T_LC                                                   # [K]
for i in range(len(T_amb)):
    print(f"  T = {T_amb[i]:.2f} K, p = {p_amb[i] / 100:.0f} hPa, RHi = {RHi[i] * 100:.0f}% | G = {G[i]:.4f} Pa/K | "
          f"p_h2o = {p_h2o[i]:.3f} Pa | T_LM = {T_LM[i]:.2f} K | T_LC = {T_LC[i]:.2f} K | "
          f"dT_SAC = {dT_SAC[i]:+.2f} K (expect {dT_expected[i]:+.2f}) | forms: {dT_SAC[i] < 0} | ISSR: {RHi[i] > 1}")

# Dry-air limit (Gierens 2021 Eq. 22): T_min = T_LM - e_s,l(T_LM)/G
_, T_min_cruise = estimate_critical_temperature(G_cruise, 0.0)
print(f"  Cruise dry-air threshold T_min = {T_min_cruise:.2f} K (expect 220.76)")

# Activation and vortex survival (LU2025): cruise conditions, three humidity/SAC cases
print("\nSurvival fraction check (cruise T and p, basic-method inputs):")
V_cruise = flight_dist_total / flight_time                              # true airspeed, same as cruise_mission [m/s]
fuel_flow_cruise = fuel_cruise / flight_time                            # whole aircraft [kg/s]
mass_mid = mass_end + fuel_cruise / 2                                   # mid-cruise mass (assumption) [kg]
print(f"  V = {V_cruise:.2f} m/s | fuel flow = {fuel_flow_cruise:.4f} kg/s | mid-cruise mass = {mass_mid:.0f} kg")

RHi_sf = np.array([1.10, 1.00, 1.20])                                   # [-]
dT_sf = np.array([-5.25, -5.25, -1.0])                                  # [K]
expected = [(0.9965, 0.3277, 0.3266), (0.9965, 0.0041, 0.0041), (0.7568, 0.7605, 0.5755)]   # LU2025 Supplement code (version 3)
f_a, f_Ns, f_surv = survival_fraction(dT_sf, T_cruise, p_cruise, RHi_sf, fuel_flow_cruise, V_cruise, mass_mid,
                                      wingspan, EI_nvPM_num_cruise)
for i in range(len(RHi_sf)):
    print(f"  RHi = {RHi_sf[i] * 100:.0f}%, dT_SAC = {dT_sf[i]:+.2f} K | f_a = {f_a[i]:.4f} | f_Ns = {f_Ns[i]:.4f} | "
          f"f_a*f_Ns = {f_surv[i]:.4f} (expect {expected[i]})")
N_ice = fuel_flow_cruise / V_cruise * EI_nvPM_num_cruise * f_surv[0]    # surviving ice crystals per metre (RHi 110%) [#/m]
print(f"  Surviving ice crystals (RHi 110%): {N_ice:.3e} per m (expect ~1.418e11)")

# Simple EPM: form + persist checks and surviving crystal count
print("\npredict_contrail check (eta = 0.3, cruise aircraft inputs):")
T_pc = np.array([T_cruise, T_cruise, T_cruise, 220.0, 230.0, 225.0])    # [K]
p_pc = np.array([p_cruise, p_cruise, p_cruise, 20000.0, 30000.0, 25000.0])   # [Pa]
RHi_pc = np.array([1.10, 1.20, 1.00, 0.99, 1.10, 1.15])                 # [-]
N_expected = [1.4165e11, 3.1532e11, 0.0, 0.0, 0.0, 1.1054e11]           # [#/m] (LU2025 Supplement code, version 3)
N_ice, dT_pc = predict_contrail(T_pc, p_pc, RHi_pc, eta_basic, fuel_flow_cruise, V_cruise, mass_mid,
                                wingspan, EI_nvPM_num_cruise)
for i in range(len(T_pc)):
    print(f"  T = {T_pc[i]:.2f} K, p = {p_pc[i]:.0f} Pa, RHi = {RHi_pc[i] * 100:.0f}% | dT_SAC = {dT_pc[i]:+.2f} K | "
          f"forms: {dT_pc[i] < 0} | persists: {RHi_pc[i] > 1} | N_ice = {N_ice[i]:.4e} /m (expect {N_expected[i]:.4e})")

# SAF scenario preview (spec: 50% fewer particles): halve EI_nvPM_num
N_ice_SAF, _ = predict_contrail(T_pc[:2], p_pc[:2], RHi_pc[:2], eta_basic, fuel_flow_cruise, V_cruise, mass_mid,
                                wingspan, 0.5 * EI_nvPM_num_cruise)
print(f"  SAF / BAU surviving crystals: RHi 110% = {N_ice_SAF[0] / N_ice[0]:.3f} (expect 0.657), "
      f"RHi 120% = {N_ice_SAF[1] / N_ice[1]:.3f} (expect 0.550)")

# ---------------- Contrails: basic method (pre-calculated CoCiP data) ----------------
ef_flights, t_flights, dist_contrail_km = load_contrails(os.path.join(data_dir, "QAEI_Contrails"), data_name)   # [J], [datetime64], [km]
contrails = contrail_co2eq(ef_flights, flights_per_year)                # return leg assumed same as outbound
print("\nContrails (pre-calculated CoCiP, basic method; return leg assumed same as outbound):")
print(f"  Flights simulated: {contrails['n_flights_sim']} ({t_flights[0]} to {t_flights[-1]}) (expect 365)")
print(f"  EF per flight: mean {contrails['ef_mean_J']:.4e} J, std {contrails['ef_std_J']:.4e} J "
      f"(expect -6.6712e+12, 1.3373e+14)")
print(f"  Warming {contrails['frac_warming_pct']:.2f}% | cooling {contrails['frac_cooling_pct']:.2f}% | "
      f"none {contrails['frac_none_pct']:.2f}% (expect 41.64, 52.05, 6.30)")
print(f"  Per flight: {contrails['co2eq_per_flight_t']:.2f} +/- {contrails['co2eq_per_flight_std_t']:.1f} tCO2eq "
      f"(expect -1.98 +/- 39.7)")
print(f"  Annual ({flights_per_year} flights): {contrails['co2eq_annual_t']:.1f} +/- {contrails['co2eq_annual_se_t']:.1f} "
      f"tCO2eq/yr (expect -1445.2 +/- 1516.3)")
_, _, ef_mon_mean, ef_mon_std = plot_monthly_ef(ef_flights, t_flights, dist_contrail_km, os.path.join(results_basic, "Contrails_monthly.png"))
print("  Monthly mean EF [GJ/km]:", np.round(ef_mon_mean, 2))    # expect [14.15 -14.17 -6.31 -6.59 3.4 10.08 8.18 3.13 -2.08 -10.56 -13.21 -2.98]
print("  Monthly std  EF [GJ/km]:", np.round(ef_mon_std, 1))     # expect [36. 26.2 20.7 23.4 30.9 22.5 17.3 20. 28.7 19.1 24.6 20.]
print("Saved Contrails_monthly.png")

# ---------------- Results_Basic/numerical.dat ----------------
numerical_basic = [
    ("Annual cruise fuel burn",                                  fuel_yr,                                "kg/yr"),
    ("Annual cruise CO2 emissions",                              CO2_yr,                                 "kg CO2/yr"),
    ("Annual cruise NOx emissions",                              NOx_annual,                             "kg NOx/yr (NO2 basis)"),
    ("Annual cruise nvPM emissions (number)",                    nvPM_num_cruise * flights_per_year,     "particles/yr"),
    ("Total change in global ozone burden",                      impacts["dO3_burden_kg"] / 1e9,         "Tg"),
    ("Ozone mortalities worldwide",                              None,                                   "deaths/yr"),
    ("PM2.5 mortalities worldwide",                              None,                                   "deaths/yr"),
    ("Climate impact, CO2 + NOx (GWP100)",                       CO2eq_total / 1e3,                      "tCO2eq/yr"),
    ("Climate impact, contrails (GWP100, Teoh et al. 2020)",     contrails["co2eq_annual_t"],            "tCO2eq/yr"),
    ("  1 standard error of contrail climate impact",            contrails["co2eq_annual_se_t"],         "tCO2eq/yr"),
    ("Fraction of annual flights with net cooling contrail",     contrails["frac_cooling_pct"],          "%"),
    ("Fraction of annual flights with net warming contrail",     contrails["frac_warming_pct"],          "%"),
    ("Fraction of annual flights with no persistent contrail",   contrails["frac_none_pct"],             "%"),
    ("Monetary value, climate: CO2",                             None,                                   "GBP/yr"),
    ("Monetary value, climate: NOx",                             None,                                   "GBP/yr"),
    ("Monetary value, climate: contrails",                       None,                                   "GBP/yr"),
    ("Monetary value, air quality: ozone",                       None,                                   "GBP/yr"),
    ("Monetary value, air quality: PM2.5",                       None,                                   "GBP/yr"),
    ("Monetary value, total",                                    None,                                   "GBP/yr"),
]
header_basic = (f"QAEI coursework - BASIC methods\n"
                f"{airline} airline, {aircraft}, {n_engines} x {engine}, {origin}-{destination}, "
                f"{flights_per_year} flights/yr (one round trip per day), cruise emissions only\n"
                f"Contrails: pre-calculated CoCiP (LHR-BOS, 365 flights, 2019); return leg assumed equal to outbound\n"
                f"TBD = computed in Tutorial 4 (impact)")
write_numerical(os.path.join(results_basic, "numerical.dat"), numerical_basic, header_basic)
print(f"\nSaved {os.path.join(results_basic, 'numerical.dat')}")

# ----------------------------------------------------------------
# ------------------ ADVANCED METHOOOOOD! ------------------------
# ----------------------------------------------------------------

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

# PS cruise fuel burn, 1-minute backward stepping, for both mass cases (trajectories kept for emissions and gridding)
traj_PS = {}                                                            # PS trajectory for each mass case
fuel_PS = {}                                                            # PS total cruise fuel for each mass case [kg]
print("\nPS cruise fuel burn (1-minute steps):")
for key, label, m_end in [("table", "PS-table mass", mass_end_PS), ("card", "Data-card mass", mass_end_card)]:
    fuel_PS[key], time_PS, tr = ps_cruise_fuel(m_end, flight_dist_total, mach_cruise, h_cruise_m, ps)
    pos = gc_positions(origin_coords, destination_coords, tr["s_mid"] / flight_dist_total)         # step midpoint positions [deg]
    tr["lat"], tr["lon"] = pos[:, 0], pos[:, 1]
    traj_PS[key] = tr
    print(f"  {label}: fuel = {fuel_PS[key]:.1f} kg | time = {time_PS / 3600:.3f} h | steps = {len(tr['t'])} | "
          f"start mass = {m_end + fuel_PS[key]:.0f} kg")
    print(f"    sum of step fuel = {tr['fuel'].sum():.1f} kg | final distance = {tr['s'][-1] / 1e3:.1f} km | "
          f"first step = {tr['dt'][0]:.0f} s")
    print(f"    thrust per engine: start {tr['thrust'][0] / n_engines / 1e3:.2f} kN, "
          f"end {tr['thrust'][-1] / n_engines / 1e3:.2f} kN")
    print(f"    first midpoint ({tr['lat'][0]:.2f}, {tr['lon'][0]:.2f}) | last midpoint ({tr['lat'][-1]:.2f}, {tr['lon'][-1]:.2f})")
print("  Basic (Breguet, L/D = 20, eta = 0.3):", fuel_cruise, "kg")

# Gridding the PS annual cruise fuel (test - moves to Results_Advanced later)
tr = traj_PS["table"]
lat_c, lon_c, fuel_grid_PS = grid_trajectory(origin_coords, destination_coords, tr["s_mid"] / flight_dist_total,
                                             tr["fuel"] * flights_per_year)                     # [kg/yr per cell]
print("Gridded PS cruise fuel (annual):", fuel_grid_PS.sum() / 1e3, "t/yr | cells:", np.count_nonzero(fuel_grid_PS),
      "| basic cells:", np.count_nonzero(fuel_grid))
plot_grid_map(lat_c, lon_c, fuel_grid_PS / (calc_area(lat_c, lon_c) / 1e6), "Fuelburn_PS_test.png",
              "Annual cruise fuel burned [kg km$^{-2}$ yr$^{-1}$]", "PS cruise fuel burn, LHR-BOS (A321neo, 2 flights/day)")
