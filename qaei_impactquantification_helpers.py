# qaei_impactquantification_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 4: impact quantification).
# Health impacts (mortalities) and monetised climate and air-quality impacts.

import numpy as np
import pandas as pd
import os

# Tutorial 4: 

def pm25_to_morts(delta_pm):
    """Return annual mortalities [deaths/yr] from the change in population-weighted surface PM2.5 delta_pm [ug m-3]
    (Using tutorial 4 slide)."""
    RR = 1.01                                                  # relative risk: +1% all-cause mortality per 1 ug m-3 (US EPA)
    beta = np.log(RR)                                          # concentration-response coefficient [per ug m-3]
    f30 = 0.65                                                 # fraction of world population aged 30+ from slide 
    Pop = 8.2e9 * f30                                          # exposed population (adults 30+) [# of people]
    ACMR = 0.007                                               # baseline all-cause mortality rate, adults 30+ [1/yr]
    deltaMort = Pop * ACMR * (np.exp(beta * delta_pm) - 1)     # mortalities due to PM2.5 [deaths/yr]
    return deltaMort

def o3_to_morts(delta_o3):
    """Return annual mortalities [deaths/yr] from the change in population-weighted surface O3 delta_o3 [ppbv]
    (Using tutorial 4 slide)."""
    RR = 1.14                                               # relative risk: +14% respiratory mortality per 10 ppbv, need to divide by 10 for beta!!!
    beta = np.log(RR)/10                                    # concentration-response coefficient [per ppbv]
    f30 = 0.65                                              # fraction of world population aged 30+ from slide
    Pop = 8.2e9 * f30                                       # exposed population (adults 30+) [# of people]
    RMR = 4.9e-4                                            # baseline respiratory mortality rate, ~ 490 per million as on slides[1/yr]
    deltaMort = Pop * RMR * (np.exp(beta * delta_o3) - 1)   # mortalities due to ozone [deaths/yr]
    return deltaMort

def health_impact(delta_o3, delta_pm):
    """Return annual mortalities [deaths/yr] due to surface O3 and PM2.5, from the changes in population-weighted
    surface O3 delta_o3 [ppbv] and PM2.5 delta_pm [ug m-3]. I wrote this as it is suggested as a wrapper in the code structure"""
    morts_o3 = o3_to_morts(delta_o3)        # ozone mortalities [deaths/yr]
    morts_pm = pm25_to_morts(delta_pm)      # PM2.5 mortalities [deaths/yr]
    return morts_o3, morts_pm

def aggregate_co2e(co2_t, nox_co2e_t, contrail_co2e_t):
    """Return total annual climate impact [tCO2eq/yr] from CO2 [t/yr], NOx [tCO2eq/yr] and contrails [tCO2eq/yr],
    plus the share of each term for comparison."""
    total = co2_t + nox_co2e_t + contrail_co2e_t                    # total climate impact [tCO2eq/yr]
    shares = {"CO2": co2_t / total, "NOx": nox_co2e_t / total,
              "contrails": contrail_co2e_t / total}                 # fraction of total from each term 
    return total, shares

# Tutorial 4: Turning Mortality into Cost

FRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fredgraph.csv")
FRED_FALLBACK = {("A939RX0Q048SBEA", 2006): 54994, ("A939RX0Q048SBEA", 2024): 68789,     # real GDP per capita [2017 USD] (from online FRED read on 03/12/2026)
                 ("GDPDEF", 2006): 84.069, ("GDPDEF", 2024): 125.581}                    # GDP implicit price deflator [2017=100] (from online FRED read on 03/12/2026)

def fred_annual(series_id, year):
    """Return the annual value of a FRED series (A939RX0Q048SBEA or GDPDEF) for a given year from the stored CSV,
    or a hard-coded fallback if the file is missing."""
    if not os.path.exists(FRED_FILE):
        return FRED_FALLBACK[(series_id, year)]
    df = pd.read_csv(FRED_FILE, parse_dates=["observation_date"])
    return df.loc[df["observation_date"].dt.year == year, series_id].iloc[0] 

def calc_us_vsl(year):
    """Return the US value of a statistical life [USD of the given year], scaled from the US EPA VSL of
    7.4M USD (2006) by real GDP per capita growth (income elasticity 0.7) and the GDP deflator (Tutorial 4 slide)."""
    VSL_2006 = 7.4e6                                                                        # US EPA VSL [USD 2006]
    eps = 0.7                                                                               # US income elasticity of VSL (US EPA)
    G_ratio = fred_annual("A939RX0Q048SBEA", year) / fred_annual("A939RX0Q048SBEA", 2006)   # real GDP per capita growth 
    D_ratio = fred_annual("GDPDEF", year) / fred_annual("GDPDEF", 2006)                     # price level change 
    return VSL_2006 * G_ratio**eps * D_ratio                                                # VSL [USD of given year]

def deaths_to_usd(deaths, vsl):
    """Return the annual cost of mortalities [USD/yr] from deaths [deaths/yr] and the value of a statistical life vsl [USD]."""
    return deaths * vsl     # [USD/yr]

def co2e_to_usd(co2e_t, scc=226.0):
    """Return the annual climate cost [USD/yr] from a climate impact co2e_t [tCO2eq/yr] and the social cost of carbon
    scc [USD/tCO2] (default: US EPA 2023, 226 USD2024 per tCO2; Tutorial 4 slide)."""
    return co2e_t * scc     # [USD/yr]

def monetize_impacts(morts_o3, morts_pm, co2_t, nox_co2e_t, contrail_co2e_t, vsl, scc=226.0):
    """Return the annual monetary value of the environmental impacts [USD/yr], broken down by climate (CO2, NOx, contrails)
    and air quality (O3, PM2.5). Mortalities in [deaths/yr], climate terms in [tCO2eq/yr], vsl in [USD], scc in [USD/tCO2]."""
    costs = {"CO2": co2e_to_usd(co2_t, scc),                                # climate: CO2 [USD/yr]
             "NOx": co2e_to_usd(nox_co2e_t, scc),                           # climate: NOx [USD/yr]
             "contrails": co2e_to_usd(contrail_co2e_t, scc),                # climate: contrails [USD/yr]
             "O3": deaths_to_usd(morts_o3, vsl),                            # air quality: ozone [USD/yr]
             "PM2.5": deaths_to_usd(morts_pm, vsl)}                         # air quality: PM2.5 [USD/yr]
    costs["climate"] = costs["CO2"] + costs["NOx"] + costs["contrails"]     # total climate [USD/yr]
    costs["air_quality"] = costs["O3"] + costs["PM2.5"]                     # total air quality [USD/yr]
    costs["total"] = costs["climate"] + costs["air_quality"]                # total [USD/yr]
    return costs

# Post-Tutorials: SAF scenario (fuel cost and contrail response to fewer ice crystals)
JET_PRICE = 2.338            # jet fuel price [USD2024/gal] (EIA US Gulf Coast kerosene-type jet fuel spot, 2024 annual mean)
KG_PER_GAL = 3.785 * 0.80    # fuel mass per US gallon [kg/gal] (3.785 L/gal x 0.80 kg/L)

def fuel_cost_usd(fuel_t, price=JET_PRICE):
    """Return the annual fuel bill [USD2024/yr] from the annual fuel burn fuel_t [t/yr] and the jet fuel price
    price [USD2024/gal]."""
    return fuel_t * 1e3 / KG_PER_GAL * price     # [USD/yr]

# Burkhardt et al. (2018), Fig. 1f data: normalised post-vortex ice number vs normalised global contrail RF
N_ICE_B18 = [0.1, 0.2, 0.5, 1.0]                     # normalised initial (post-vortex) ice crystal number
RF_B18 = {"mean": [0.308, 0.493, 0.782, 1.0],        # normalised global contrail cirrus RF
          "low":  [0.292, 0.467, 0.731, 0.951],      # 90% range, lower bound
          "high": [0.322, 0.517, 0.832, 1.052]}      # 90% range, upper bound

def contrail_ice_scaling(n_ratio, case="mean"):
    """Return the factor [-] by which contrail energy forcing scales when the surviving ice crystal number falls to
    n_ratio [-] of its BAU value, interpolated from Burkhardt et al. (2018) Fig. 1f (global ECHAM5 contrail cirrus RF,
    contrails initialised after the vortex phase). case = "mean", "low" or "high" (90% range)."""
    return np.interp(n_ratio, N_ICE_B18, RF_B18[case])    # Scaling the EF based on the number of ice
    