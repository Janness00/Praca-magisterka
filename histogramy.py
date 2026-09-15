import matplotlib
matplotlib.use('Agg')  # Ważne, aby uniknąć błędu Tcl
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from data_prep import load_data

FILE_PATH = 'Location1.csv'
kolumny_do_analizy = ['windspeed_100m', 'temperature_2m', 'relativehumidity_2m', 'Power']

try:
    df_wide = load_data(FILE_PATH)
except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku danych w ścieżce: {FILE_PATH}")
    print("Upewnij się, że plik Location1.csv znajduje się w odpowiednim folderze.")
    exit()
except KeyError:
    print(f"BŁĄD: Plik {FILE_PATH} wydaje się być w formacie 'długim', a oczekiwano 'szerokiego'.")
    exit()


if not all(col in df_wide.columns for col in kolumny_do_analizy):
    print("BŁĄD: W pliku CSV brakuje wymaganych kolumn.")
    print(f"Wymagane: {kolumny_do_analizy}")
    print(f"Znalezione: {list(df_wide.columns)}")
    exit()

df_wide['temperature_2m_C'] = (df_wide['temperature_2m'] - 32) * 5/9

print("Dane gotowe. Generowanie histogramów...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Histogramy rozkładu dla kluczowych zmiennych wejściowych', fontsize=16)

# Wykres 1: Prędkość wiatru
sns.histplot(df_wide['windspeed_100m'], kde=True, ax=axes[0, 0], bins=50)
axes[0, 0].set_title('Rozkład prędkości wiatru (100m)')
axes[0, 0].set_xlabel('Prędkość wiatru [m/s]')
axes[0, 0].set_ylabel('Liczebność')

# Wykres 2: Temperatura (w Celsjuszach)
sns.histplot(df_wide['temperature_2m_C'], kde=True, ax=axes[0, 1], bins=50)
axes[0, 1].set_title('Rozkład temperatury (2m)')
axes[0, 1].set_xlabel('Temperatura [°C]')
axes[0, 1].set_ylabel('Liczebność')

# Wykres 3: Wilgotność
sns.histplot(df_wide['relativehumidity_2m'], kde=True, ax=axes[1, 0], bins=50)
axes[1, 0].set_title('Rozkład wilgotności względnej (2m)')
axes[1, 0].set_xlabel('Wilgotność [%]')
axes[1, 0].set_ylabel('Liczebność')

# Wykres 4: Moc Rzeczywista
sns.histplot(df_wide['Power'], kde=True, ax=axes[1, 1], bins=50)
axes[1, 1].set_title('Rozkład mocy rzeczywistej')
axes[1, 1].set_xlabel('Moc [MW]')
axes[1, 1].set_ylabel('Liczebność')

# Poprawia układ
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# --- 4. Zapis do pliku ---
nazwa_pliku = 'rysunek_5.png'
plt.savefig(nazwa_pliku, dpi=300)
