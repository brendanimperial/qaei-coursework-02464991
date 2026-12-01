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