# qaei_ADVANCEDmissionandemissions_helpers.py
# QAEI coursework - ADVANCED method routines for Set 1 (Emissions).
# Used only for the Results_Advanced outputs; the basic methods live in qaei_missionandemissions_helpers.py.


import warnings
import numpy as np
import os
import pandas as pd
from qaei_missionandemissions_helpers import isa

# Part 1: Using the Poll-Schumann performance model to get a better estimate of the mission performance (specifically the fuel burn for a more accurate estimate to help build up the 3D 1degx1degx100m grid)

# Poll-Schumann aircraft parameters for the Airbus A321neo (ICAO type A21N).
# Source: pycontrails ps-aircraft-params-20250328.csv (A21N row) which is located in (on my computer): C:\Users\Brendan\miniconda3\envs\contrails\Lib\site-packages\pycontrails\models\ps_model\static. This is hard coded for the sake of the coursework but I will add an option that can just read from the correct data file appropriately such that any aircraft can be selected!
A21N_PS = {"ICAO": "A21N", "Manufacturer": "Airbus", "Type": "A321-NEO", "Year_of_first_flight": 2016, "n_engine": 2, "winglets": "yes", "WV": 52, "MTOM_kg": 93500.0, "MLM_kg": 77809.0, "MZFM_kg": 73982.0, "OEM_i_kg": 48482.0, "MPM_i_kg": 25500.0, "MZFM_MTOM": 0.780748663, "OEM_i_MTOM": 0.513368984, "MPM_i_MTOM": 0.267379679, "Sref_m2": 122.4, "span_m": 35.27, "bf_m": 3.95, "delta_2": 0.025084952, "cos_sweep": 0.906307767, "AR": 10.16317729, "psi_0": 8.080988052, "Xo": 0.973612104, "wing_constant": 0.776932809, "j_2": 0.873049689, "j_1": 0.077052255, "CL_do": 0.626442739, "etaL_D_do": 6.502543201, "nominal_F00_ISA_kn": 255.7834783, "mf_max_T_O_SLS_kg_s": 1.771291826, "mf_idle_SLS_kg_s": 0.179714609, "M_des": 0.7527, "CT_des": 0.032774858, "eta_1": 0.379556514, "eta_2": 0.38526913, "Mec": 0.787080092, "Tec": 6.202228431, "FL_max": 391.0104987, "MMO": 0.82, "pi_max_pa": 20882.78822, "pinf_co_pa": 37618.41516, "nominal_opr": 34.13434783, "nominal_bpr": 11.63652174, "nominal_fpr": 1.65}

def load_ps_params(icao, csv_path=None):
    """Return the Poll-Schumann parameters for aircraft type `icao` as a dict.

    Reads the parameter table shipped with pycontrails unless a custom csv_path is provided (added this to test some values but is not necessarily needed for the coursework)
    
    Raises ValueError if the aircraft type is not in the table in pycontrails (or the one specified by user)
    
        Important note to Dr. Eastham, this reader may not work if the date for the aircraft parameters located in pycontrails changes (at the time of writing it was ps-aircraft-params-20250328.csv, however this can easily be changed by going into this code and copying the name of the csv ported with pycontrails and putting it below. Hopefully this should not be a problem at the time of marking."""
    
    if csv_path is None:
        import pycontrails                                      # only needed to locate the table
        csv_path = os.path.join(os.path.dirname(pycontrails.__file__),
                                "models", "ps_model", "static", "ps-aircraft-params-20250328.csv")
    table = pd.read_csv(csv_path, index_col="ICAO")
    if icao not in table.index:
        raise ValueError(f"Aircraft type '{icao}' not in Poll-Schumann table ({csv_path}).")
    params = table.loc[icao].to_dict()
    params["ICAO"] = icao
    return params

def ps_cruise_performance(m, M, T, p, ps, j3=40.0, deterioration=0.975, LCV=43.13e6):
    """Return Poll-Schumann cruise performance for steady, level, unaccelerated flight.
    Follows the computational scheme of Poll & Schumann (2025) on page 24.
    m = aircraft mass [kg], M = Mach number, T = static temperature [K], p = static pressure [Pa],
    ps = PS parameter dict (e.g. A21N_PS or load_ps_params('A21N')).
    j3 = drag-rise constant (As in Poll-Schuman Method: "currently set to 40"), deterioration = eta multiplier (0.975, Eq. 66),
    LCV = fuel lower calorific value [J/kg], change if fuel type is different.
    Returns a dict of intermediate and final quantities; 'ff' is total aircraft fuel flow [kg/s]."""
    gamma, R, g = 1.4, 287.05, 9.80665                                  # air properties, [J/(kg K)], gravity [m/s^2]
    # Extracting the relevant parameters extracted using the above helper (run in main!) this is for all blocks below updated sequentially
    S = ps["Sref_m2"]                                                   # wing reference area [m^2]
    AR = ps["AR"]                                                       # wing aspect ratio [-]
    cos_sw = ps["cos_sweep"]                                            # cosine of quarter-chord sweep angle [-]
    psi_0 = ps["psi_0"]                                                 # parameter dependent on aircraft geometry [-]
    delta_2 = ps["delta_2"]                                             # delta_2 parameter for specific aircraft [-]
    M_TF = ps["wing_constant"]                                          # wing technology/thickness constant (M_TF)_ac [-]
    j_1 = ps["j_1"]                                                     # wave drag constant 1 [-]
    j_2 = ps["j_2"]                                                     # wave drag constant 2 (drag creep onset) [-]
    X_DO = ps["Xo"]                                                     # design-optimum value of X, Eq. 43 [-]
    eta_1 = ps["eta_1"]                                                 # efficiency multiplier, eta_1 = eta_DO / M_DO^eta_2 [-]
    eta_2 = ps["eta_2"]                                                 # efficiency Mach exponent, Eq. 29 [-]
    M_DO = ps["M_des"]                                                  # design-optimum Mach number [-]
    CT_DO = ps["CT_des"]                                                # design-optimum thrust coefficient [-]

    # 1. Lift coefficient and aircraft Reynolds number (Eqns. 16 and 34)
    q = (gamma / 2) * p * M**2                                          # dynamic pressure, = 0.5*rho*V^2 [Pa]
    CL = (m * g) / (q * S)                                              # lift coefficient, lift = weight, Eqn. 16 [-]
    mu = 1.458e-6 * T**1.5 / (T + 110.4)                                # dynamic viscosity, Sutherland's law [Pa s]
    Re_ac = np.sqrt(S) * M * (p / mu) * np.sqrt(gamma / (R * T))        # aircraft reynolds number on l = sqrt(S), Eqn. 34 [-]

    # 2. Zero-lift drag (Eqns. 32-33)
    CF = 0.0269 / (Re_ac**0.14)                                         # meanskin friction coefficient [-] 
    CD0 = psi_0 * CF                                                    # parasitic/zero lfit drag coefficient [-]                  

    # 3. Lift-dependent drag (Eqns. 35-38)
    k1 = 0.80*(1-0.53*cos_sw)*CD0                                       # k1 for calculating oswald (eqn. 37)
    e_LS = 1 / (1.03 + delta_2 + (np.pi*AR*k1))                         # subsequently e_LS (eqn. 35)
    K = 1 / (np.pi*AR*e_LS)                                             # subsequently K (eqn. 38)

    # 4. Wave drag (Eqns. 40-44)
    M_CC = M_TF - 0.10 * CL / cos_sw**2                                 # crest-critical Mach number, Eq. 41 [-]
    X = M * cos_sw / M_CC                                               # variable controlling wave drag, Eq. 40 [-]
    CDw_creep = cos_sw**3 * j_1 * np.maximum(X - j_2, 0)**2             # drag creep term, Eq. 42 [-]
    CDw_rise = j3 * np.maximum(X - X_DO, 0)**4                          # additional drag rise beyond X_DO, Eq. 44 [-]
    CDw = CDw_creep + CDw_rise                                          # wave drag coefficient, Eq. 44 [-]
    
    # 5. Total drag and L/D (Eqns. 39, 45)
    CD = CD0 + K * CL**2 + CDw                                          # total drag coefficient: zero-lift + induced + wave, Eq. 39 [-]
    L_over_D = CL / CD                                                  # lift-to-drag ratio, Eq. 45 [-]
    
    # 6. Thrust coefficient (Eqns. 17-18)
    # Since we will assume a steady, level cruise at constant speed: theta, dV/dt = 0 so Eq. 18 is just CT = CD = CL / (L/D)
    # CT = CL / (L/D) = CD, i.e. total thrust equals drag.
    CT = CL / L_over_D                                                  # total thrust coefficient, Eqns. 17-18 [-]
    
    # 7. Engine overall efficiency (Eqns. 24, 27-29, 66)
    eta_B = eta_1 * M**eta_2                                            # best overall efficiency at this Mach, Eqn. 27 [-]
    h2 = ((1 + 0.55 * M) / (1 + 0.55 * M_DO)) * (M_DO / M)**2           # Eq. 28 [-]
    CT_etaB = h2 * CT_DO                                                # thrust coefficient at best efficiency, Eqn. 28 [-]
    x = CT / CT_etaB                                                    # normalised thrust coefficient [-]
    if np.any((x < 0.3) | (x >= 1.8)) or np.any(M <= 0.4):
        warnings.warn("PS: CT/CT_etaB outside 0.3-1.8 or M <= 0.4; Eq. 24 (M > 0.4 form) not valid here.")
    eta = eta_B * (1 - 0.43 * (x - 1)**2) * deterioration               # overall efficiency, Eq. 24, with in-service factor, Eqn. 66 [-]

    # 8. Fuel flow (Eqn. 19)
    a = np.sqrt(gamma * R * T)                                          # speed of sound [m/s]
    ff = (gamma / 2) * p * a * S * CT * M**3 / (eta * LCV)              # total aircraft fuel mass flow rate, Eqn. 19 [kg/s]
    ff_engine = ff / ps['n_engine']                                     # fuel flow rate per engine [kg/s]

    return {"CL": CL, "Re_ac": Re_ac, "CD0": CD0, "k1": k1, "e_LS": e_LS, "K": K,
            "M_CC": M_CC, "X": X, "CDw_creep": CDw_creep, "CDw_rise": CDw_rise, "CDw": CDw,
            "CD": CD, "L_over_D": L_over_D, "CT": CT,
            "eta_B": eta_B, "CT_etaB": CT_etaB, "x": x, "eta": eta, "ff": ff}

def ps_cruise_fuel(mass_end, distance, M, h, ps, dt=60.0, **ps_kwargs):
    """Return total cruise fuel burn [kg] using Poll-Schumann, stepping backwards in time from end of cruise.
    mass_end = aircraft mass at end of cruise [kg], distance = cruise distance [m], M = cruise Mach [-],
    h = cruise altitude [m], ps = PS parameter dict, dt = time step [s].
    ps_kwargs are passed to ps_cruise_performance (e.g. j3, deterioration, LCV).
    Returns (fuel_total [kg], flight_time [s], trajectory dict of arrays ordered from start to end of cruise).
    Each trajectory row describes one time step; t, s, m are at the END of the step, t_mid and s_mid at its midpoint."""
    gamma, R, g = 1.4, 287.05, 9.80665                                  # air properties [-], [J/(kg K)], gravity [m/s2]

    # 1. Atmosphere and speed (constant: fixed altitude and Mach)
    T, p = isa(h)                                                       # ISA static temperature [K] and pressure [Pa]
    V = M * np.sqrt(gamma * R * T)                                      # true airspeed [m/s]

    # 2. Initialise at END of cruise
    m = mass_end                                                        # current mass [kg]
    s = distance                                                        # distance from start of cruise [m]
    t = 0.0                                                             # time elapsed, counted backwards from end of cruise [s]
    hist = {"t": [], "s": [], "m": [], "ff": [], "dt": [], "L_over_D": [], "thrust": []}  # filled end -> start

    # 3. Step backwards in time until the start of cruise is reached
    while s > 0:
        step = min(dt, s / V)                                           # time step; last step shortened to land on s = 0 [s]
        perf = ps_cruise_performance(m, M, T, p, ps, **ps_kwargs)       # PS performance at current mass
        ff = perf["ff"]                                                 # total fuel flow [kg/s]
        hist["t"].append(t); hist["s"].append(s); hist["m"].append(m)
        hist["ff"].append(ff); hist["dt"].append(step)
        hist["L_over_D"].append(perf["L_over_D"])
        hist["thrust"].append(m * g / perf["L_over_D"])                 # total thrust = drag in steady level cruise [N]
        m += ff * step                                                  # earlier in time the aircraft was heavier [kg]
        s -= V * step                                                   # move back towards start of cruise [m]
        t += step                                                       # [s]

    # 4. Outputs (history reversed so it runs from start to end of cruise)
    fuel_total = m - mass_end                                           # total cruise fuel burn [kg]
    traj = {k: np.array(v[::-1]) for k, v in hist.items()}
    traj["t"] = t - traj["t"]                                           # time from start of cruise, end of step [s]
    traj["fuel"] = traj["ff"] * traj["dt"]                              # fuel burned in each step [kg]
    traj["t_mid"] = traj["t"] - 0.5 * traj["dt"]                        # time at step midpoint [s]
    traj["s_mid"] = traj["s"] - 0.5 * V * traj["dt"]                    # distance at step midpoint [m] (use for gridding)
    n = len(traj["t"])
    traj["M"] = np.full(n, M); traj["h"] = np.full(n, h)               # flight condition at each step (for pyCycle)
    traj["T"] = np.full(n, T); traj["p"] = np.full(n, p)
    return fuel_total, t, traj

def gc_positions(start, end, frac):
    """Return (n, 2) array of (latitude, longitude) [deg] at fractions frac (0 = start, 1 = end) of the great-circle
    distance from start to end (lat, lon) tuples [deg]. Same spherical interpolation as calc_waypoints (Tutorial 2),
    but at arbitrary fractions so points can follow a trajectory rather than being evenly spaced."""

    lat1, lon1 = np.radians(start)                                                                           # start (lat, lon) [rad]
    lat2, lon2 = np.radians(end)                                                                             # end (lat, lon) [rad]
    delta = np.arccos(np.cos(lat1) * np.cos(lat2) * np.cos(lon1 - lon2) + np.sin(lat1) * np.sin(lat2))       # central angle [rad]
    f = np.asarray(frac, dtype=float)                                                                        # fractions along route [-]
    A = np.sin((1 - f) * delta) / np.sin(delta)                                                              # start point weight
    B = np.sin(f * delta) / np.sin(delta)                                                                    # end point weight
    x = A * np.cos(lat1) * np.cos(lon1) + B * np.cos(lat2) * np.cos(lon2)                                    # x-component of unit vector
    y = A * np.cos(lat1) * np.sin(lon1) + B * np.cos(lat2) * np.sin(lon2)                                    # y-component of unit vector
    z = A * np.sin(lat1) + B * np.sin(lat2)                                                                  # z-component of unit vector
    lat = np.arctan2(z, np.sqrt(x**2 + y**2))                                                                # latitude [rad]
    lon = np.arctan2(y, x)                                                                                   # longitude [rad]
    return np.column_stack((np.degrees(lat), np.degrees(lon)))                                               # (n, 2) [deg]

def grid_trajectory(start, end, frac, E_step, dlat=1.0, dlon=1.0):
    """Return (lat centres [deg], lon centres [deg], (n_lat, n_lon) grid of emission per cell [units of E_step]) for a trajectory
    along the great circle from start to end (lat, lon) [deg]. frac = fraction of route distance at each step midpoint [-],
    E_step = emission in each step (e.g. PS fuel per step x flights per year). Each step is binned at its midpoint.
    Advanced counterpart to grid_mission (Tutorial 2), which shares the emission equally between segments."""

    pos = gc_positions(start, end, frac)                                                                     # (n, 2) step midpoint positions [deg]
    lat_c = np.arange(-90 + dlat / 2, 90, dlat)                                                              # cell-centre latitudes [deg]
    lon_c = np.arange(-180 + dlon / 2, 180, dlon)                                                            # cell-centre longitudes [deg]
    grid = np.zeros((lat_c.size, lon_c.size))                                                                # empty emissions grid
    i = np.floor((pos[:, 0] + 90) / dlat).astype(int)                                                        # row index of each midpoint's cell
    j = np.floor((pos[:, 1] + 180) / dlon).astype(int)                                                       # column index of each midpoint's cell
    np.add.at(grid, (i, j), E_step)                                                                          # add each step's emission to its cell
    return lat_c, lon_c, grid

# --------------------------------------
# Part 2: NOx calculations using pyCycle 
# --------------------------------------

def NOx_EI_P3T3(P3_cr, T3_cr, P3_LTO, T3_LTO, EI_NOx_LTO, n=0.4, q_cr=0.0, q_gr=0.0063):
    """Cruise NOx EI [g/kg] by the P3T3 method.
    Ground EI and P3 are interpolated at the cruise T3, corrected for pressure (P3_cr/P3_gr)**n,
    then for humidity exp(-19*(q_cr - q_gr)), as in basic BFFM2 (q_cr = 0: dry cruise air; q_gr: EEDB reference humidity).
    P3 in any consistent units; T3 in K; LTO arrays in any order (sorted by T3 here)."""
    order = np.argsort(T3_LTO)                         # np.interp needs increasing x
    T3_gr = np.asarray(T3_LTO)[order]
    P3_gr_pts = np.asarray(P3_LTO)[order]
    EI_gr_pts = np.asarray(EI_NOx_LTO)[order]

    EI_gr = np.exp(np.interp(T3_cr, T3_gr, np.log(EI_gr_pts)))   # ground EI at same T3 (log-linear)
    P3_gr = np.interp(T3_cr, T3_gr, P3_gr_pts)                   # ground P3 at same T3

    H_corr = np.exp(-19.0 * (q_cr - q_gr))                       # humidity correction as in BFFM2

    return EI_gr * (np.asarray(P3_cr) / P3_gr)**n * H_corr

def calc_NOx_trajectory(thrust_step, fuel_step, Fn_CR, EI_CR):
    """Cruise NOx along the PS trajectory using the pyCycle/P3T3 EI.
    thrust_step: PS thrust per engine at each step [kN]; fuel_step: fuel burned in each step, both engines [kg];
    Fn_CR, EI_CR: pyCycle cruise sweep thrusts [kN] and P3T3 EIs [g/kg].
    Returns NOx per step [kg], total NOx [kg] and fuel-weighted mean EI [g/kg]."""
    Fn_CR = np.asarray(Fn_CR); EI_CR = np.asarray(EI_CR)
    order = np.argsort(Fn_CR)                                       # np.interp needs increasing x
    EI_step = np.interp(thrust_step, Fn_CR[order], EI_CR[order])    # EI at each step's thrust [g/kg]

    NOx_step = EI_step * np.asarray(fuel_step) / 1000.              # [kg]
    NOx_total = np.sum(NOx_step)                                    # [kg]
    EI_mean = NOx_total / np.sum(fuel_step) * 1000.                 # fuel-weighted mean EI [g/kg]
    return NOx_step, NOx_total, EI_mean

# ------------------
# Part 3: MEEM nvPM
# -----------------

def nvPM_EI_MEEM(ei_mat, M, T, p, OPR, EF=1.1):
    """Return cruise nvPM EIs (mass [mg/kg], number [#/kg]) using MEEM (Ahrens et al., 2023).
    ei_mat = [[LTO EI mass [mg/kg]], [LTO EI number [#/kg]]], order [T/O, C/O, APP, IDLE].
    LTO EIs must be the system-loss-corrected values from the ICAO EEDB (MEEM Step 0)."""
    gamma, eta_comp, Pi_alt = 1.4, 0.88, 0.95                    # cruise values (Table 3, Eq. 14)
    k = (gamma - 1) / gamma
    EI_mass_LTO, EI_num_LTO = (np.asarray(x, dtype=float) for x in ei_mat)
    F_LTO = np.array([1.00, 0.85, 0.30, 0.07])                  # LTO thrust settings F/F00 [-]

    # Step 1: combustor inlet conditions at altitude
    T_t = T * (1 + 0.2 * M**2)                                  # total temperature [K]
    p_t = p * (1 + 0.2 * M**2)**3.5                             # total pressure [Pa]
    P3_alt = p_t * (1 + Pi_alt * (OPR - 1))                     # Eq. 7 [Pa]
    T3_alt = T_t * (1 + ((P3_alt / p_t)**k - 1) / eta_comp)     # Eq. 8 [K]

    # Step 2: ground reference with the same T3
    P3_GR = 101325.0 * (1 + eta_comp * (T3_alt / 288.15 - 1))**(1 / k)   # Eq. 11 [Pa]
    F_GR = (P3_GR / 101325.0 - 1) / (OPR - 1)                   # Eq. 12, F_GR/F00 [-]
    if np.any((F_GR < F_LTO.min()) | (F_GR > F_LTO.max())):
        warnings.warn(f"MEEM: F_GR/F00 = {F_GR} outside LTO range 0.07-1.00; EIs held at end values.")

    # Step 3: linear interpolation of ground EIs vs thrust (4-point method)
    i = np.argsort(F_LTO)
    EI_mass_GR = np.interp(F_GR, F_LTO[i], EI_mass_LTO[i])      # [mg/kg]
    EI_num_GR = np.interp(F_GR, F_LTO[i], EI_num_LTO[i])        # [#/kg]

    # Step 4: ground to altitude (Eq. 15, 16) - same factor for number keeps the ground N/M ratio
    corr = (P3_alt / P3_GR)**1.35 * EF**2.5                     # simplified DLR correction [-]
    EI_mass = EI_mass_GR * corr                                 # [mg/kg]
    EI_num = EI_num_GR * corr                                   # [#/kg] (avoids divide-by-zero if EI_mass_GR = 0)
    return EI_mass, EI_num
