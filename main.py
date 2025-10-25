import keras
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from data_prep import (
    calculate_power_column,
    load_data, 
    seperate_data_based_on_variables, 
    join_dataframes_on_index
)
from model import get_ffnn_model

FEATURE_NAMES = [
    'eastward_wind_speed',
    'northward_wind_speed',
    'air_temperature',
    'pressure',
    'relative_humidity'
]
TARGET_NAME = 'calculated_power_MW'
N_FEATURES = len(FEATURE_NAMES)
FILE_PATH = './insitu-observations-gruan-reference-network.csv'
VARIABLE_NAME_COLUMN = 'observed_variable'

from turbines.turbine1 import turbine1_specs

df = load_data(FILE_PATH)
separated_data = seperate_data_based_on_variables(df, VARIABLE_NAME_COLUMN)
processed_df = join_dataframes_on_index(separated_data)
processed_df = calculate_power_column(processed_df, turbine1_specs)

X = processed_df[FEATURE_NAMES]
y = processed_df[TARGET_NAME]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=0.2, 
    shuffle=False
)

model = get_ffnn_model(X_train)

logdir="logs/fit/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(log_dir=logdir)

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1,
    callbacks=[tensorboard_callback]
)

y_pred = model.predict(X_test)

# plt.figure(figsize=(12, 6))
# plt.plot(y_test.values, label='Actual', color='blue')
# plt.plot(y_pred, label='Prediction', color='red', linestyle='--')
# plt.title('FFNN Predictions to actual power output')
# plt.xlabel('Samples (time)')
# plt.ylabel('Power [MW]')
# plt.legend()
# plt.show()
