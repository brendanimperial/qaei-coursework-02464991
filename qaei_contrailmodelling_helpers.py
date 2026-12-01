# qaei_contrailmodelling_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 3: contrail modelling).
# Import into main.py with: from  qaei_contrailmodeeling_helpers import ...

import numpy as np
from lu2025_contrail_properties import contrail_param      # LU2025 Supplement reference implementation
import matplotlib.pyplot as plt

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

# Tutorial 3: ice crystal activation and vortex-phase survival

def survival_fraction(dT_SAC, T, p, RHi, fuel_flow, V, mass, wingspan, EI_nvPM_num, EI_H2O=1.24, N_BV=0.01, iversion=3):
    """Return activation fraction f_a, vortex survival fraction f_Ns and their product (post-vortex ice crystals / emitted soot).
    f_a: Teoh et al. (2022) fit to Brauer et al. (2021) (Tutorial 3 slide).
    f_Ns: Lottermoser & Unterstrasser (2025) Supplement code, contrail_param (iversion 3 = analytical fits Eqs. A2-A3, 2 = bisection Eqs. 6-7).
    Inputs: dT_SAC [K], T [K], p [Pa], RHi [-], fuel_flow (whole aircraft) [kg/s], V true airspeed [m/s], mass [kg],
    wingspan [m], EI_nvPM_num [#/kg], EI_H2O [kg/kg], N_BV Brunt-Vaisala frequency [1/s]."""
    g = 9.80665                                                         # gravitational acceleration [m/s^2]
    R = 287.05                                                          # specific gas constant for air [J/(kg K)]

    # --- Activation (Brauer et al. 2021 data, Teoh et al. 2022 fit)
    dT = np.minimum(dT_SAC, 0.0)                                        # cap at 0: no contrail forms above the SAC threshold [K]
    f_a = -0.661 * np.exp(dT) + 1.0                                     # fraction of soot particles activated to ice [-]

    # --- Inputs to the LU2025 code
    rho_air = p / (R * T)                                               # ambient air density [kg/m^3]
    b_0 = np.pi * wingspan / 4                                          # initial vortex separation (U2016 Eq. A2) [m]
    Gamma_0 = g * mass / (rho_air * b_0 * V)                            # initial vortex circulation (U2016 Eq. A1) [m^2/s]
    e_water = fuel_flow / V * EI_H2O * 1e3                              # emitted water vapour per metre (LU2025 Eq. 2), code wants g/m [g/m]
    EI_iceno = EI_nvPM_num * f_a                                        # apparent ice crystal emission index (LU2025 Eq. 1) [#/kg]
    RHi_pct = np.maximum(RHi, 1.0) * 100.0                              # code wants %; floored at 100% as it mis-handles subsaturated input [%]

    # --- Vortex-phase survival from the LU2025 Supplement code (scalar-only, so vectorised over waypoints)
    def _f_Ns(T_i, RHi_i, EI_i, Gamma_i, e_i):
        return float(contrail_param(iversion, T_i, RHi_i, EI_i, N_BV, wingspan, e_i, Gamma_i, EI_H2O)[0])

    f_Ns = np.vectorize(_f_Ns)(T, RHi_pct, EI_iceno, Gamma_0, e_water)  # [-]
    f_Ns = np.clip(f_Ns, 0.0, 1.0)                                      # physical bound (code clips at 0 only) [-]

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

import os                                                               # add with the other imports at the top

# Processing the pre-calculated contrail data (CoCiP runs supplied on Canvas)

def load_contrails(contrail_dir, data_name):
    """Return contrail energy forcing per flight ef [J], departure times and simulated route distance [km] for all 12 monthly files
    (<data_name>_01.npz ... _12.npz; one LHR->BOS flight per day, 09:00 local, 2019)."""
    ef, time = [], []
    for month in range(1, 13):
        d = np.load(os.path.join(contrail_dir, f"{data_name}_{month:02d}.npz"))
        ef.append(d["ef"])                                              # energy forcing per flight [J]
        time.append(d["time"])                                          # departure time [datetime64]
    return np.concatenate(ef), np.concatenate(time), float(d["distance_in_km"])   # same route in every file [km]


def contrail_co2eq(ef, flights_per_year, ERF_over_RF=0.42, AGWP_CO2=8.8e-14, A_earth=5.1e14):
    """Return contrail climate metrics from per-flight energy forcing ef [J] (Teoh et al. 2020 conversion, Tutorial 3 slide):
    tCO2eq = EF * (ERF/RF) / (AGWP_CO2,100 [W m-2 yr kg-1] * A_earth [m2] * s/yr) / 1000.
    Assumes the unsimulated BOS->LHR return leg has the same EF distribution as the simulated LHR->BOS leg,
    so the annual total = mean EF x flights_per_year. Warming/cooling fractions are of simulated flights."""
    s_per_yr = 365 * 24 * 3600                                          # [s/yr]
    t_per_J = ERF_over_RF / (AGWP_CO2 * A_earth * s_per_yr) / 1e3       # tCO2eq per joule of contrail EF [t/J]

    n = ef.size                                                         # number of simulated flights [-]
    ef_mean = ef.mean()                                                 # [J/flight]
    ef_std = ef.std(ddof=1)                                             # flight-to-flight spread [J/flight]
    ef_sem = ef_std / np.sqrt(n)                                        # standard error of the mean [J/flight]

    return {
        "n_flights_sim": n,
        "ef_mean_J": ef_mean,
        "ef_std_J": ef_std,
        "frac_warming_pct": 100 * np.mean(ef > 0),                      # net warming contrail [%]
        "frac_cooling_pct": 100 * np.mean(ef < 0),                      # net cooling contrail [%]
        "frac_none_pct": 100 * np.mean(ef == 0),                        # no persistent contrail [%]
        "co2eq_per_flight_t": ef_mean * t_per_J,                        # [tCO2eq/flight]
        "co2eq_per_flight_std_t": ef_std * t_per_J,                     # [tCO2eq/flight]
        "co2eq_annual_t": ef_mean * t_per_J * flights_per_year,         # [tCO2eq/yr]
        "co2eq_annual_se_t": ef_sem * t_per_J * flights_per_year,       # 1 standard error [tCO2eq/yr]
    }

def plot_monthly_ef(ef, time, distance_km, filename):
    """Plot contrail energy forcing per flight by month: every simulated flight (grey), monthly mean (blue) and +/-1 std (band).
    Units GJ per km flown, as on the Tutorial 3 "four cases" slide. ef [J], time [datetime64], distance_km [km]."""
    ef_km = ef / distance_km / 1e9                                      # energy forcing per km flown [GJ/km]
    month = time.astype("datetime64[M]").astype(int) % 12 + 1          # calendar month 1-12 [-]
    months = np.arange(1, 13)
    mean = np.array([ef_km[month == m].mean() for m in months])         # [GJ/km]
    std = np.array([ef_km[month == m].std(ddof=1) for m in months])     # [GJ/km]

    rng = np.random.default_rng(0)                                      # fixed jitter so the figure is reproducible
    f, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="#666666", lw=1, zorder=1)                      # zero line: warming above, cooling below
    ax.scatter(month + rng.uniform(-0.2, 0.2, month.size), ef_km, s=10, color="#b3b3b3",
               label="Individual flights", zorder=2)
    ax.fill_between(months, mean - std, mean + std, color="#b6d5f8", alpha=0.6, lw=0,
                    label="± 1 std dev", zorder=3)
    ax.plot(months, mean, color="#257de0", lw=2, marker="o", ms=6, zorder=4, label="Monthly mean")
    ax.set_xticks(months)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_xlabel("Month (2019)")
    ax.set_ylabel("Contrail energy forcing [GJ km$^{-1}$ per flight]")
    ax.set_title("Contrail energy forcing, LHR-BOS (A321neo, CoCiP pre-calculated)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    f.savefig(filename, dpi=200, bbox_inches="tight")
    return f, ax, mean, std