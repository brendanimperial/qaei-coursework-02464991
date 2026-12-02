# sensitivity_advanced.py
# QAEI coursework - ADVANCED method (Set 1): sensitivity / uncertainty cases for the report.
# Not part of the spec outputs: run separately with  python sensitivity_advanced.py
# Uses the cached pyCycle results (pycycle_cache.npz), so it runs in seconds.
# Scenario constants below must match main.py.

import numpy as np

from qaei_missionandemissions_helpers import isa, cruise_mission, calc_mass_end, dms_to_deg
from qaei_ADVANCEDmissionandemissions_helpers import (load_ps_params, ps_cruise_fuel, NOx_EI_P3T3,
                                                      calc_NOx_trajectory, nvPM_EI_MEEM)
from pw1130g_pycycle import run_pw1130g_cached

# ---------------- Scenario (as main.py) ----------------
load_factor = 0.80
seats = 206
MTOW = 97.0e3                                                           # [kg]
fuel_capacity = 26.3e3                                                  # [kg]
mach_cruise = 0.78
h_cruise_m = 36000.0 * 0.3048                                           # [m]
T_cruise, p_cruise = isa(h_cruise_m)                                    # [K], [Pa]
n_engines = 2
OPR = 38.1
flights_per_year = 730
fuel_flow_LTO_EEDB = np.array([1.023, 0.839, 0.279, 0.099])             # [kg/s] per engine
EI_NOx_LTO = np.array([28.88, 22.01, 10.79, 5.74])                      # [g/kg]
EI_nvPM_mass_LTO = np.array([37.7, 31.4, 0.4, 2.7])                     # [mg/kg]
EI_nvPM_num_LTO = np.array([3.12e14, 4.01e14, 4.07e13, 3.25e14])        # [#/kg]
origin_coords = (dms_to_deg(51, 28, 39, "N"), dms_to_deg(0, 27, 41, "W"))
destination_coords = (dms_to_deg(42, 21, 47, "N"), dms_to_deg(71, 0, 23, "W"))

flight_dist_total, _ = cruise_mission(origin_coords, destination_coords, mach_cruise, h_cruise_m)   # [m]
ps = load_ps_params("A21N")
mass_end_PS = ps["OEM_i_kg"] + seats * 100.0 * load_factor              # main case [kg]
mass_end_card = calc_mass_end(MTOW, fuel_capacity, seats, load_factor)  # data-card mass [kg]
reserve_fuel = 2500.0                                                   # assumed descent + reserve fuel at end of cruise [kg]

res = run_pw1130g_cached()                                              # pyCycle P3, T3, Wf (ICAO SLS points + cruise sweep)
EI_nvPM_mass, EI_nvPM_num = nvPM_EI_MEEM(np.array([EI_nvPM_mass_LTO, EI_nvPM_num_LTO]),
                                         mach_cruise, T_cruise, p_cruise, OPR)   # [mg/kg], [#/kg]


def run_case(m_end, n=0.4, q_cr=0.0):
    """Annual cruise fuel [kg], NOx [kg] and nvPM number [#] for one sensitivity case."""
    _, _, tr = ps_cruise_fuel(m_end, flight_dist_total, mach_cruise, h_cruise_m, ps)
    EI_cr = NOx_EI_P3T3(res['P3_CR'], res['T3_CR'], res['P3_LTO'], res['T3_LTO'], EI_NOx_LTO, n=n, q_cr=q_cr)
    _, NOx, _ = calc_NOx_trajectory(tr["thrust"] / n_engines / 1e3, tr["fuel"], res['Fn_CR'], EI_cr)
    fuel = tr["fuel"].sum()
    return fuel * flights_per_year, NOx * flights_per_year, EI_nvPM_num * fuel * flights_per_year, tr


cases = [("Main case (PS-table mass, n = 0.4, humidity)", dict(m_end=mass_end_PS)),
         ("Data-card mass",                                dict(m_end=mass_end_card)),
         (f"+{reserve_fuel/1e3:.1f} t descent/reserve fuel", dict(m_end=mass_end_PS + reserve_fuel)),
         ("P3 exponent n = 0.3",                           dict(m_end=mass_end_PS, n=0.3)),
         ("P3 exponent n = 0.5",                           dict(m_end=mass_end_PS, n=0.5)),
         ("No humidity correction",                        dict(m_end=mass_end_PS, q_cr=0.0063))]

results = {name: run_case(**kw) for name, kw in cases}
fuel0, NOx0, nvPM0, tr0 = results[cases[0][0]]

print("\nADVANCED METHOD - SENSITIVITY (annual, cruise only)")
print(f"{'Case':48s} {'Fuel [t]':>10s} {'dFuel':>7s} {'NOx [t]':>9s} {'dNOx':>7s} {'nvPM [#]':>10s} {'dnvPM':>7s}")
for name, _ in cases:
    fuel, NOx, nvPM, _ = results[name]
    print(f"{name:48s} {fuel/1e3:10.1f} {100*(fuel/fuel0-1):+6.1f}% {NOx/1e3:9.2f} {100*(NOx/NOx0-1):+6.1f}% "
          f"{nvPM:10.3e} {100*(nvPM/nvPM0-1):+6.1f}%")

dNOx = [100 * (results[name][1] / NOx0 - 1) for name, _ in cases[1:]]
print(f"\nNOx range across cases: {min(dNOx):+.1f}% to {max(dNOx):+.1f}% of the main case")

EF_lo, EF_hi = 1.0, 1.2                                                 # range for MEEM EF (source: Ahrens et. al.)
for EF in (EF_lo, EF_hi):
    _, EI_num_EF = nvPM_EI_MEEM(np.array([EI_nvPM_mass_LTO, EI_nvPM_num_LTO]),
                                mach_cruise, T_cruise, p_cruise, OPR, EF=EF)
    print(f"MEEM EF = {EF}: nvPM number {100*(EI_num_EF/EI_nvPM_num - 1):+.1f}% vs main case")

# ---------------- pyCycle validation (for the appendix) ----------------
print("\nPYCYCLE VALIDATION")
print("ICAO LTO fuel flow, pyCycle / EEDB [T/O, C/O, App, Idle]:", (res['Wf_LTO'] / fuel_flow_LTO_EEDB).round(3))
order = np.argsort(res['Fn_CR'])
for label, i in [("start", 0), ("end", -1)]:
    F = tr0["thrust"][i] / n_engines / 1e3                              # PS thrust per engine [kN]
    TSFC_PS = tr0["ff"][i] / n_engines / F * 1e3                        # [g/(kN s)]
    Wf_pc = np.interp(F, res['Fn_CR'][order], res['Wf_CR'][order])      # pyCycle fuel flow at same thrust [kg/s]
    TSFC_pc = Wf_pc / F * 1e3                                           # [g/(kN s)]
    print(f"Cruise {label}: Fn = {F:.2f} kN | TSFC PS = {TSFC_PS:.2f}, pyCycle = {TSFC_pc:.2f} g/(kN s) "
          f"| pyCycle/PS = {TSFC_pc/TSFC_PS:.3f}")
