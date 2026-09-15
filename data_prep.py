import pandas as pd
import numpy as np
from calculations.power import calculate_power_output, calculate_simple_air_density
from turbines.trubine_specs import TurbineSpecs

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path).ffill().bfill()

def seperate_data_based_on_variables(df: pd.DataFrame, column: str) -> dict[str, pd.DataFrame]:
    """
    Separate DataFrame into multiple DataFrames based on variables:
        - air_temperature [K]
        - relative_humidity [%]
        - wind_from_direction [degree]
        - wind_speed [m s-1]
        - eastward_wind_speed [m s-1]
        - northward_wind_speed [m s-1]
        - geopotential_height [m]
        - air_relative_humidity_effective_vertical_resolution [s]
        - altitude [m]
        - pressure [Pa]
    """
    df_dict = {}
    unique_values = df[column].unique()
    for value in unique_values:
        print(f"Separating variable: {value}")
        # df_dict[value], _ = [row for _, row in df.groupby(df[column] == value)]
        df_dict[value] = df[df[column] == value].reset_index(drop=True)
    return df_dict

def join_dataframes_on_index(df_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join multiple DataFrames on their index."""
    combine_columns = []
    for key in df_dict:
        df_temp = df_dict[key][['observation_value']].copy()
        df_temp.rename(columns={'observation_value': key}, inplace=True)
        combine_columns.append(df_temp)
    return pd.concat(combine_columns, axis=1)

def create_windowed_dataset(data, window_size):
    """Creates input (X) and output (y) pairs from time series data."""
    X, y = [], []
    for i in range(len(data) - window_size):
        window = data[i:(i + window_size), :]
        X.append(window.flatten()) 

        target = data[i + window_size, :]
        y.append(target)
        
    return np.array(X), np.array(y)

def calculate_power_column(df: pd.DataFrame, turbine: TurbineSpecs) -> pd.DataFrame:
    """Calculate power output and add as a new column to the DataFrame."""
    df['air_density'] = calculate_simple_air_density(
        101325,  # Standard atmospheric pressure in Pa
        (df['temperature_2m'].values + 459.67) * (5/9)  # Convert °F to K
    )

    df['calculated_power'] = calculate_power_output(
        1.225,  # Standard air density at sea level in kg/m^3
        df['windspeed_100m'].values,
        turbine
    )

    df['calculated_power_MW'] = (df['calculated_power'] / 1e6) * 11

    # df.loc[df['windspeed_100m'] < turbine.CUT_IN_SPEED_MS, 'calculated_power_MW'] = 0
    # df.loc[df['windspeed_100m'] > turbine.CUT_OUT_SPEED_MS, 'calculated_power_MW'] = 0
    # df.loc[df['calculated_power_MW'] > turbine.RATED_POWER_MW, 'calculated_power_MW'] = turbine.RATED_POWER_MW

    return df