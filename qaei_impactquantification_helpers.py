# qaei_impactquantification_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 4: impact quantification).
# Health impacts (mortalities) and monetised climate and air-quality impacts.
# Import into main.py with: from qaei_impactquantification_helpers import ...

import numpy as np

# Tutorial 4: 

def pm25_to_morts(delta_pm):
    """Return annual mortalities [deaths/yr] from the change in population-weighted surface PM2.5 delta_pm [ug m-3]
    (Using tutorial 4 slide)."""
    RR = 1.01                       # relative risk: +1% all-cause mortality per 1 ug m-3 (US EPA)
    beta = np.log(RR)               # concentration-response coefficient [per ug m-3]
    f30 = 0.65                      # fraction of world population aged 30+ from slide [-]
    Pop = 8.2e9 * f30               # exposed population (adults 30+) [# of people]
    ACMR = 0.007                    # baseline all-cause mortality rate, adults 30+ [1/yr]
    deltaMort = Pop * ACMR * (np.exp(beta * delta_pm) - 1)     # mortalities due to PM2.5 [deaths/yr]
    return deltaMort

def o3_to_morts(delta_o3):
    """Return annual mortalities [deaths/yr] from the change in population-weighted surface O3 delta_o3 [ppbv]
    (Using tutorial 4 slide)."""
    RR = 1.14                       # relative risk: +14% respiratory mortality per 10 ppbv, need to divide by 10 for beta!!!
    beta = np.log(RR)/10            # concentration-response coefficient [per ppbv]
    f30 = 0.65                      # fraction of world population aged 30+ from slide [-]
    Pop = 8.2e9 * f30               # exposed population (adults 30+) [# of people]
    RMR = 4.9e-4                   # baseline respiratory mortality rate, ~ 490 per million as on slides[1/yr]
    deltaMort = Pop * RMR * (np.exp(beta * delta_o3) - 1)     # mortalities due to ozone [deaths/yr]
    return deltaMort