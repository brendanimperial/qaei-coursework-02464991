# qaei_missionandemissions_helpers.py
# QAEI coursework - BASIC method routines (Tutorial 1: mission and emissions).
# Import into main.py with: from qaei_missionandemissions_helpers import ...

import numpy as np

# Conversion helpers and isa

def dms_to_deg(deg, minutes, seconds, hemisphere):
    """Convert degrees/minutes/seconds + hemisphere ('N','S','E','W') to signed decimal degrees."""
    value = deg + minutes / 60 + seconds / 3600     # conveting to decimal degrees [deg]
    if hemisphere in ("S", "W"):                    # south and west are negative by convention
        value = -value                              # changing value to negative if applicable
    return value


def isa(h):
    """Return ISA static temperature [K] and pressure [Pa] at geopotential altitude h [m] (valid 0-20 km). Done instead of just assuming since its easy implementation"""
    T0 = 288.15                                                 # sea-level temperature [K]
    p0 = 101325.0                                               # sea-level pressure [Pa]
    L = 0.0065                                                  # troposphere lapse rate [K/m]
    R = 287.05                                                  # specific gas constant for air [J/(kg K)]
    g = 9.80665                                                 # gravitational acceleration [m/s^2]
    h_trop = 11000.0                                            # tropopause altitude [m]

    if h <= h_trop:                                             # troposphere: linear temperature drop
        T = T0 - L * h                                          # find T using lapse rate [K]
        p = p0 * (T / T0) ** (g / (R * L))                      # find P using relation [Pa]
    else:                                                       # lower stratosphere (11-20 km): considered isothermal
        T_trop = T0 - L * h_trop                                # calculate tropospheric temperature at altitude
        p_trop = p0 * (T_trop / T0) ** (g / (R * L))            # as well as pressure...
        T = T_trop                                              # set T [K]
        p = p_trop * np.exp(-g * (h - h_trop) / (R * T_trop))   # set P [Pa]
    return T, p


def calc_mass_end(MTOW, fuel_capacity, seats, load_factor, m_pax=100.0):
    """Return estimated aircraft mass at end of cruise [kg] (OEW + carried payload). It assumes that the avg pax + their cargo is 100 kg."""
    m_payload_max = seats * m_pax                  # finding mass of max payload (i.e. all pax and luggage loaded) [kg]
    m_fuel_max = fuel_capacity                     # finding mass of fuel if tanks completely filled [kg]
    m_OEW = MTOW - m_payload_max - m_fuel_max      # finding operating empty weight of aircraft [kg]
    mass_end = m_OEW + (m_pax*seats*load_factor)   # therefore finding the (approximate) mass at end of cruise [kg]
    return mass_end

# Tutorial 1: mission characterisation

def calc_LTO(ei_vec, fuel_flow_vec):
    """Return LTO fuel burn and emissions for chosen species (e.g. CO2)."""
    dt = np.array([0.7, 2.2, 4.0, 26.0]) * 60       # defining the ICAO standard times for [T/O, C/O, APPROACH, IDLE/TAXI] [s]
    fuel_mode = fuel_flow_vec * dt                  # defining fuel burned in each mode [kg]
    fuel_lto = np.sum(fuel_mode)                    # calculating the total LTO fuel burn [kg]
    E_lto = np.sum(fuel_mode * ei_vec)              # calculating the total emissions sumi=1-4 mdotfuel * eilto * dtlto [EI mass unit, e.g. g for NOx, mg/# for nvPM]
    return fuel_lto, E_lto


def cruise_mission(origin, destination, mach, h_cruise):
    """Return total cruise distance [m] and flight time [s] between two (lat, lon) tuples [deg], at cruise Mach and altitude h_cruise [m]."""
    R_E = 6371e3                                                                                                                 # mean Earth radius [m]
    gamma = 1.4                                                                                                                  # ratio of specific heats for air [-]
    R_u = 8.314                                                                                                                  # universal gas constant [J/(mol K)]
    M_air = 0.02897                                                                                                              # molar mass of air [kg/mol]
    T_cruise, _ = isa(h_cruise)                                                                                                  # ISA static temperature at cruise altitude [K]

    lat_o, lon_o = np.radians(origin)                                                                                            # unpacking origin (lat, lon) and converting [deg] to [rad]
    lat_d, lon_d = np.radians(destination)                                                                                       # unpacking destination (lat, lon) and converting [deg] to [rad]

    flight_dist_total = R_E * np.arccos(np.cos(lat_o) * np.cos(lat_d) * np.cos(lon_o - lon_d) + np.sin(lat_o) * np.sin(lat_d))   # great-circle distance (spherical law of cosines) [m]

    a = np.sqrt(gamma * R_u * T_cruise / M_air)                                                                                  # speed of sound at cruise [m/s]
    V = mach * a                                                                                                                 # cruise speed [m/s]
    flight_time = flight_dist_total / V                                                                                          # cruise flight time [s]
    return flight_dist_total, flight_time


def cruise_fuel(L_over_D, distance, mass_end):
    """Return total cruise fuel burn [kg] using the Breguet range equation, m_fuel = m_end * (exp(C*d) - 1)."""
    g = 9.81                                        # gravitational acceleration [m/s^2]
    LHV = 44e6                                      # lower heating value of kerosene (Jet A-1) [J/kg]
    eta_o = 0.3                                     # overall efficiency (assumed for PW1000)
    C = g / (L_over_D * LHV * eta_o)                # Breguet constant [1/m]
    m_fuel = mass_end * (np.exp(C * distance) - 1)  # total cruise fuel burn [kg]
    return m_fuel

# Tutorial 1: emissions

def calc_fuel_emissions(fuel_mass, FSC=600e-6, eps_S=0.02):
    """Return CO2, H2O, SO2 and H2SO4 emitted [kg] for a given fuel burn [kg].
    Fuel-based EIs (Jet A-1) from Tutorial 1 / lecture slides; scale directly with fuel burned."""
    EI_CO2 = 3.16                                   # defined EI of CO2 as on slides [kg CO2 / kg fuel]
    EI_H2O = 1.24                                   # defined EI of H2O as on slides [kg H2O / kg fuel]
    M_S, M_SO2, M_H2SO4 = 32.0, 64.0, 98.0          # defining molar masses of species [g/mol]
    EI_SO2 = FSC * (M_SO2 / M_S) * (1 - eps_S)      # finding EI of SO2... [kg SO2 / kg fuel]   
    EI_H2SO4 = FSC * (M_H2SO4 / M_S) * eps_S        # finding EI of H2SO4... [kg H2SO4 / kg fuel] 
    m_CO2 = EI_CO2 * fuel_mass                      # mass of CO2 [kg]
    m_H2O = EI_H2O * fuel_mass                      # mass of H2O [kg]
    m_SO2 = EI_SO2 * fuel_mass                      # mass of SO2[kg]
    m_H2SO4 = EI_H2SO4 * fuel_mass                  # mass of H2SO4 [kg]
    return m_CO2, m_H2O, m_SO2, m_H2SO4


def NOx_EI_BFFM2(ei_vec, M, T, p, ff):
    """Return cruise EI_NOx [g/kg] using BFFM2 (basic method). ei_vec = [[LTO fuel flows [kg/s]], [LTO EI_NOx [g/kg]]]."""
    theta = T / 288.15                                                                 # defining theta for equation
    delta = p / 101325.0                                                               # defining delta for equation
    ff_LTO, EI_LTO = ei_vec                                                            # setting ff and EI from the ei_vec defined previously

    ff_SL = ff * theta**3.8 / delta * np.exp(0.2 * M**2)                               # sea-level equivalent fuel flow [kg/s]

    i = np.argsort(ff_LTO)                                                             # interp needs increasing x
    EI_SL = 10**np.interp(np.log10(ff_SL), np.log10(ff_LTO[i]), np.log10(EI_LTO[i]))   # log-log interpolation [g/kg]

    H = -19.0 * (0.0 - 0.0063)                                                         # humidity term, q = 0 (as in slides)
    return EI_SL * (delta**1.02 / theta**3.3)**0.5 * np.exp(H)                         # cruise EI_NOx (i.e. basic altitude correction) [g/kg]

def nvPM_EI_BFFM2(ei_mat, M, T, p, ff):
    """Return cruise nvPM EIs (mass [mg/kg], number [#/kg]) using BFFM2 (log-log interpolation, as in NOx_EI_BFFM2).
    ei_mat = [[LTO fuel flows [kg/s]], [LTO EI mass [mg/kg]], [LTO EI number [#/kg]]],
    order [T/O, C/O, APP, IDLE]. ff = cruise fuel flow per engine [kg/s].
    No altitude correction is applied to the interpolated sea-level EIs (basic method, confirmed with module lead)."""
    theta = T / 288.15                                                                        # defining theta for equation
    delta = p / 101325.0                                                                      # defining delta for equation
    ff_LTO, EI_mass_LTO, EI_num_LTO = ei_mat                                                  # setting ff and EI's (mass and num) from the ei_vec defined previously

    ff_SL = ff * theta**3.8 / delta * np.exp(0.2 * M**2)                                      # sea-level equivalent fuel flow [kg/s]

    i = np.argsort(ff_LTO)                                                                    # interp needs increasing x
    EI_mass = 10**np.interp(np.log10(ff_SL), np.log10(ff_LTO[i]), np.log10(EI_mass_LTO[i]))   # log-log interpolation [mg/kg]
    EI_num = 10**np.interp(np.log10(ff_SL), np.log10(ff_LTO[i]), np.log10(EI_num_LTO[i]))     # log-log interpolation [#/kg]
    return EI_mass, EI_num
