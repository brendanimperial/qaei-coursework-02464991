# qaei_contrailmodelling_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 3: contrail modelling).
# Import into main.py with: from  qaei_contrailmodeeling_helpers import ...

import numpy as np

# Tutorial 3: Finding saturation pressure of ice and liquid based on temperature

def p_sat_liquid(T):
    """Return saturation vapour pressure over liquid water [Pa] at temperature T [K] (WMO approximation)."""
    e_sl = 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))    # [Pa]
    return e_sl

def p_sat_ice(T):
    """Return saturation vapour pressure over ice [Pa] at temperature T [K] (WMO approximation)."""
    e_si = 611.2 * np.exp((22.46 * T - 6134.9) / (T - 0.53))     # [Pa]
    return e_si

# Tutorial 3: Finding the mixing line gradient

def mixing_line(p, eta):
    """Return the mixing line gradient G [Pa/K] for ambient pressure p [Pa] and overall propulsion efficiency eta [-]."""
    # defining the non-fed constants...
    EI_H2O = 1.24       # water emission index [kg/kg]
    c_p = 1004          # specific heat of air at constant pressure [J/(kgK)]
    epsilon = 0.622     # molar mass ratio of water/air [-]
    Q = 44e6            # fuel specific combustion heat (same value chosen as Breguet LHV) [J/kg]
    G = (EI_H2O*c_p*p)/(epsilon*Q*(1-eta))    # mixing line gradient [Pa/K]
    return G

# Tutorial 3: Computing DeltaT_SAC

def estimate_critical_temperature(G, p_h2o):
    """Return T_LM and T_LC [K] for mixing line gradient G [Pa/K] and ambient partial pressure of water p_h2o [Pa].
    T_LM from Gierens (2021) Eq. 20 (valid for G <= 2 Pa/K); T_LC from tangency with the liquid saturation curve (Eq. 23 rearranged)."""
    lnG = np.log(G - 0.053)                                     # [-]
    T_LM = 226.69 + 9.43*lnG + 0.720*lnG**2                     # max threshold temperature, mixing line tangent to e_s,l [K]
    T_LC = T_LM - ((p_sat_liquid(T_LM) - p_h2o)/G)              # threshold (critical) temperature [K]
    return T_LM, T_LC

# Tutorial 3: Calculating losses in the jet and vortex regieme, two key aspects: activation and survival. Not all emitted particles will be activated. Estimates are based on observations. Vortex losses and non-soot nuclei parametrise losses as a function of vortex descent.

def survival_fraction(dT_SAC, T, p, RHi, fuel_flow, V, mass, wingspan, EI_nvPM_num, EI_H2O=1.24, N_BV=0.01):
    """Return activation fraction f_a, vortex survival fraction f_Ns and their product (post-vortex ice crystals / emitted soot).
    f_a: Teoh et al. (2022) fit to Brauer et al. (2021) (Tutorial 3 slide).
    f_Ns: Lottermoser & Unterstrasser (2025) Sect. 3.3 and App. A, following the U2016 cookbook (U2016 App. A6) as amended in LU2025 App. A2.
    Inputs: dT_SAC [K], T [K], p [Pa], RHi [-], fuel_flow (whole aircraft) [kg/s], V true airspeed [m/s], mass [kg],
    wingspan [m], EI_nvPM_num [#/kg], EI_H2O [kg/kg], N_BV Brunt-Vaisala frequency [1/s]."""
    g = 9.80665                                                         # gravitational acceleration [m/s^2]
    R = 287.05                                                          # specific gas constant for air [J/(kg K)]

    # --- Activation (Brauer et al. 2021 data, Teoh et al. 2022 fit)
    dT = np.minimum(dT_SAC, 0.0)                                        # cap at 0: no contrail forms above the SAC threshold [K]
    f_a = -0.661 * np.exp(dT) + 1.0                                     # fraction of soot particles activated to ice [-]

    # --- Inputs (U2016 cookbook, amended by LU2025 App. A2)
    m_C = fuel_flow / V                                                 # fuel burned per metre of flight path [kg/m]
    N_0 = m_C * EI_nvPM_num * f_a                                       # initial ice crystals per metre, N0 = mC * EI_iceno (LU2025 Eq. 1) [#/m]
    I_0 = m_C * EI_H2O                                                  # emitted water vapour per metre (LU2025 Eq. 2) [kg/m]
    r_p = 1.5 + 0.314 * wingspan                                        # plume radius (U2016 Eq. A6) [m]
    A_p = 2 * np.pi * r_p**2                                            # plume area (LU2025 App. A2, replaces U2016 Eq. A7) [m^2]
    rho_emit = I_0 / A_p                                                # emitted water vapour concentration (U2016 Eq. 6) [kg/m^3]

    # --- Length scales (LU2025 Sect. 3.3, App. A3)
    s_i = np.maximum(RHi - 1.0, 0.0)                                    # ice supersaturation, floored at 0 (LU2025, below Eq. 7) [-]
    z_atm = 607.46 * s_i**0.897 * (T / 205.0)**2.225                    # ambient supersaturation length scale (LU2025 Eq. A2, fit to Eq. 6) [m]
    T_205 = T - 205.0                                                   # [K]
    z_emit = (1106.6 * (rho_emit * 1e5)**(0.678 + 0.0116 * T_205)
              * np.exp(-(0.0807 + 0.000428 * T_205) * T_205))           # emitted water length scale (LU2025 Eq. A3, fit to Eq. 7); rho_emit/(10 mg/m^3) = rho_emit*1e5 [m]
    rho_air = p / (R * T)                                               # ambient air density [kg/m^3]
    b_0 = np.pi * wingspan / 4                                          # initial vortex separation (U2016 Eq. A2) [m]
    Gamma_0 = g * mass / (rho_air * b_0 * V)                            # initial vortex circulation (U2016 Eq. A1) [m^2/s]
    z_desc = np.sqrt(8 * Gamma_0 / (np.pi * N_BV))                      # vortex descent length scale (LU2025 Eq. 5) [m]

    # --- Combine (LU2025 Eqs. 9-13, App. A1)
    n_0 = N_0 / A_p                                                     # ice crystal number concentration (LU2025 Eq. A1) [#/m^3]
    n_0_ref = 3.38e12 / (2 * np.pi * (1.5 + 0.314 * 60.3)**2)           # A350 reference, N0,ref = 3.38e12 /m, b_ref = 60.3 m (LU2025 App. A1) [#/m^3]
    psi = 1.0 / (n_0 / n_0_ref)                                         # Psi = 1/n0* (LU2025 Eq. 10) [-]
    z_Delta = psi**0.16 * (1.27 * z_atm + 0.42 * z_emit) - 0.49 * z_desc    # combined length scale z1 (LU2025 Eq. 9, Eqs. 13d-g) [m]
    f_Ns = 0.42 + (1.31 / np.pi) * np.arctan(-1.00 + z_Delta / 100.0)   # vortex survival fraction (LU2025 Eqs. 11-12, Eqs. 13a-c) [-]
    f_Ns = np.clip(f_Ns, 0.0, 1.0)                                      # physical bound (arctan fit reaches 1.075 at large z_Delta) [-]

    return f_a, f_Ns, f_a * f_Ns

# Tutorial 3: simple early plume model (EPM)

def predict_contrail(T, p, RHi, eta, fuel_flow, V, mass, wingspan, EI_nvPM_num):
    """Return surviving ice crystals per metre of flight path N_ice [#/m] (0 if no persistent contrail) and dT_SAC [K].
    Simple EPM (Tutorial 3 slide): checks persistence (RHi > 1) and formation (SAC, dT_SAC < 0), then applies
    activation and vortex losses via survival_fraction. N_ice = (m_f/V) * EI_nvPM_num * f_a * f_Ns (soot-only nucleation).
    Inputs: T [K], p [Pa], RHi [-], eta [-], fuel_flow (whole aircraft) [kg/s], V [m/s], mass [kg], wingspan [m], EI_nvPM_num [#/kg]."""
    # --- Formation: Schmidt-Appleman criterion
    p_h2o = RHi * p_sat_ice(T)                                          # ambient water partial pressure [Pa]
    G = mixing_line(p, eta)                                             # mixing line gradient [Pa/K]
    _, T_LC = estimate_critical_temperature(G, p_h2o)                   # SAC threshold temperature [K]
    dT_SAC = T - T_LC                                                   # < 0 means a contrail forms [K]

    # --- Activation and vortex survival
    _, _, f_surv = survival_fraction(dT_SAC, T, p, RHi, fuel_flow, V, mass, wingspan, EI_nvPM_num)   # [-]

    # --- Surviving crystals, zeroed unless the contrail both forms and persists
    N_ice = fuel_flow / V * EI_nvPM_num * f_surv                        # fuel per metre x soot EI x survival [#/m]
    N_ice = np.where((RHi > 1.0) & (dT_SAC < 0.0), N_ice, 0.0)          # persistence (ISSR) and formation (SAC) [#/m]

    return N_ice, dT_SAC