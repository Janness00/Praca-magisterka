import numpy as np
from calculations.consts import R_d, R_v, k_c_diff
from turbines.trubine_specs import TurbineSpecs

def calculate_power_output(air_density: float, wind_speed: float, turbine: TurbineSpecs) -> float:
    A = np.pi * (turbine.TURBINE_RADIUS_M ** 2)
    power = 0.5 * wind_speed * A * (air_density ** 3) * turbine.TURBINE_Cp
    return power

def calculate_wind_speed(east_wind: float, north_wind: float) -> float:
    return np.sqrt(east_wind**2 + north_wind**2)

def calculate_air_density(temp_k: float, humidity_pct: float, pressure_pa: float) -> float:
    temp_c = temp_k - k_c_diff
    p_sat = 610.78 * (10**((7.5 * temp_c) / (temp_c + 237.3)))
    p_v = p_sat * (humidity_pct / 100.0)
    p_d = pressure_pa - p_v
    rho = (p_d / (R_d * temp_k)) + (p_v / (R_v * temp_k))
    return rho

def calculate_simple_air_density(pressure_pa: float, temp_k: float) -> float:
    return pressure_pa / (R_d * temp_k)
