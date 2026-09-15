import matplotlib
matplotlib.use('Agg') # Użyj 'Agg' backendu
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import sys


try:
    from data_prep import load_data
except ImportError:
    print("BŁĄD: Nie można znaleźć pliku data_prep.py.")
    print("Upewnij się, że ten skrypt jest w tym samym folderze co Twoje pliki projektu.")
    sys.exit()

# --- 1. Konfiguracja ---
FILE_PATH = 'Location1.csv' # Upewnij się, że ścieżka jest poprawna

# WAŻNE: Użyj tych samych cech, których używasz do trenowania SOM w main.py
FEATURE_NAMES = [
    'temperature_2m',
    'relativehumidity_2m',
    'windspeed_100m',
    'winddir_sin',  
    'winddir_cos'
]

# --- 2. Wczytanie i przygotowanie danych ---
print("Wczytywanie i przygotowywanie danych...")
try:
    df = load_data(FILE_PATH)
except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku danych w ścieżce: {FILE_PATH}")
    sys.exit()

# Stworzenie cech sin/cos (tak jak w main.py)
wind_dir_radians = df['winddirection_100m'] * np.pi / 180.0
df['winddir_sin'] = np.sin(wind_dir_radians)
df['winddir_cos'] = np.cos(wind_dir_radians)

# Sprawdzenie, czy wszystkie potrzebne kolumny istnieją
if not all(col in df.columns for col in FEATURE_NAMES):
    print("BŁĄD: W ramce danych brakuje wymaganych kolumn z FEATURE_NAMES.")
    sys.exit()

X_raw_df = df[FEATURE_NAMES]

# Skalowanie cech (KMeans jest wrażliwy na skalę)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw_df)

print("Dane gotowe. Rozpoczynanie analizy K-Means...")

# --- 3. Przeprowadzenie analizy (Metoda Łokcia i Sylwetkowa) ---
k_range = range(2, 11) # Testujemy K od 2 do 10
wcss_values = [] # Inertia (dla metody łokcia)
silhouette_values = [] # (dla analizy sylwetkowej)

for k in k_range:
    print(f"Testowanie K={k}...")
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    
    # Metoda Łokcia
    wcss_values.append(kmeans.inertia_)
    
    # Metoda Sylwetkowa
    labels = kmeans.labels_
    # Używamy próbki 10% danych do obliczenia silhouette, aby przyspieszyć
    silhouette_avg = silhouette_score(X_scaled, labels, sample_size=int(len(X_scaled)*0.1), random_state=42)
    silhouette_values.append(silhouette_avg)

print("Analiza zakończona. Generowanie wykresów...")

# --- 4. Rysowanie wykresów ---

# Wykres 1: Metoda Łokcia
plt.figure(figsize=(10, 6))
plt.plot(k_range, wcss_values, 'bo-')
plt.title('Metoda Łokcia (Elbow Method) dla wyboru K', fontsize=14)
plt.xlabel('Liczba klastrów (K)', fontsize=12)
plt.ylabel('Suma kwadratów odległości (WCSS / Inertia)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
nazwa_pliku_lokiec = 'Rysunek_Analiza_Metoda_Lokcia.png'
plt.savefig(nazwa_pliku_lokiec, dpi=300)
print(f"Zapisano wykres metody łokcia jako: {nazwa_pliku_lokiec}")
plt.close()

# Wykres 2: Analiza Sylwetkowa
plt.figure(figsize=(10, 6))
plt.plot(k_range, silhouette_values, 'ro-')
plt.title('Analiza Współczynnika Sylwetkowego (Silhouette Score) dla wyboru K', fontsize=14)
plt.xlabel('Liczba klastrów (K)', fontsize=12)
plt.ylabel('Średni Współczynnik Sylwetkowy', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
nazwa_pliku_sylwetka = 'Rysunek_Analiza_Wspolczynnik_Sylwetkowy.png'
plt.savefig(nazwa_pliku_sylwetka, dpi=300)
print(f"Zapisano wykres analizy sylwetkowej jako: {nazwa_pliku_sylwetka}")
plt.close()