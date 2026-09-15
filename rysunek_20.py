import matplotlib
matplotlib.use('Agg')  # Ważne, aby uniknąć błędu Tcl
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler # Potrzebujemy MinMaxScaler
from minisom import MiniSom
from sklearn.cluster import KMeans
import sys

# --- 1. Importowanie funkcji z plików projektu ---
try:
    from data_prep import load_data
    # Zakładamy, że funkcje SOM są w pliku som_clusters.py (tak jak w main.py)
    from som_clusters import create_som_instance, create_som_clusters, add_cluster_to_data
except ImportError as e:
    print(f"BŁĄD: Nie można zaimportować plików .py (data_prep.py, som_clusters.py). Błąd: {e}")
    print("Upewnij się, że ten skrypt jest w tym samym folderze co Twoje pliki projektu.")
    sys.exit()

# --- 2. Konfiguracja (taka sama jak w main.py) ---
FILE_PATH = 'Location1.csv'
FEATURE_NAMES = [
    'temperature_2m',
    'relativehumidity_2m',
    'windspeed_100m',
    'winddir_sin',  
    'winddir_cos'
]
SOM_GRID_ROW = 8
SOM_GRID_COLUMNS = 8
K_CLUSTERS = 4 # Używamy K=4, zgodnie z analizą z Rys. 10 i 11

# --- 3. Wczytanie i Pełne Przetworzenie Danych (jak w main.py) ---
print("Wczytywanie danych...")
try:
    df = load_data(FILE_PATH)
except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku danych w ścieżce: {FILE_PATH}")
    sys.exit()

print("Inżynieria cech (sin/cos)...")
wind_dir_radians = df['winddirection_100m'] * np.pi / 180.0
df['winddir_sin'] = np.sin(wind_dir_radians)
df['winddir_cos'] = np.cos(wind_dir_radians)

print("Skalowanie danych...")
X_raw_df = df[FEATURE_NAMES] 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw_df)

print("Trenowanie SOM i Klastrowanie KMeans (to może potrwać)...")
som = create_som_instance(
    x_size=SOM_GRID_ROW,
    y_size=SOM_GRID_COLUMNS,
    input_len=X_scaled.shape[1],
    sigma=3.0, 
    learning_rate=0.5
)
# Używamy tych samych funkcji co main.py
neuron_clusters = create_som_clusters(
    som=som, k_clusters=K_CLUSTERS, iterations=500, df=X_scaled
)
cluster_grid = neuron_clusters.reshape(SOM_GRID_ROW, SOM_GRID_COLUMNS)

print("Mapowanie danych do klastrów...")
# Używamy tych samych funkcji co main.py
df = add_cluster_to_data(
    df=df, data=X_scaled, som=som, cluster_grid=cluster_grid
)

# --- 4. Obliczenie profili klastrów (to, co chcemy narysować) ---
print("Obliczanie profili klastrów...")
# Przeliczamy °F na °C dla czytelności (zgodnie z Poprawką #17)
df['temperature_2m_C'] = (df['temperature_2m'] - 32) * 5/9

# Cechy, które chcemy pokazać na heatmapie
features_for_heatmap = [
    'temperature_2m_C', 
    'relativehumidity_2m', 
    'windspeed_100m', 
    'winddir_sin', 
    'winddir_cos'
]

cluster_profile = df.groupby('cluster')[features_for_heatmap].mean()

# --- 5. Normalizacja danych dla Heatmapy ---
# Heatmapy działają najlepiej na danych znormalizowanych (0-1), 
# aby kolory między różnymi cechami (np. temp. i wilgotnością) były porównywalne.
mm_scaler = MinMaxScaler()
profile_normalized = mm_scaler.fit_transform(cluster_profile)

# Konwersja z powrotem na DataFrame z etykietami
profile_normalized_df = pd.DataFrame(profile_normalized, 
                                     columns=features_for_heatmap, 
                                     index=cluster_profile.index)

# --- 6. Rysowanie Heatmapy ---
print("Generowanie heatmapy (Rysunek 20)...")
plt.figure(figsize=(12, 7))
sns.heatmap(profile_normalized_df, 
            annot=True,     # Pokaż liczby (wartości znormalizowane) w komórkach
            cmap='viridis', # Schemat kolorów (możesz zmienić na 'coolwarm', 'YlGnBu' itp.)
            fmt=".2f")      # Format liczb (dwa miejsca po przecinku)
            
plt.title('Wizualizacja profili klastrów (Heatmapa znormalizowanych cech)', fontsize=14)
plt.xlabel('Cechy meteorologiczne', fontsize=12)
plt.ylabel('Identyfikator Klastra (K)', fontsize=12)
plt.yticks(rotation=0) # Ustawia etykiety klastrów poziomo

# --- 7. Zapis do pliku ---
nazwa_pliku = 'rysunek_20.png'
plt.savefig(nazwa_pliku, dpi=300, bbox_inches='tight')
print(f"Rysunek został pomyślnie zapisany jako: {nazwa_pliku}")