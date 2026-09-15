import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from data_prep import (
    calculate_power_column,
    load_data
)
from model import get_ffnn_model
from minisom import MiniSom
import numpy as np
import pandas as pd 
from som_clusters import * 
from turbines.turbine1 import vestas_v_164_8
from sklearn.utils import resample
import seaborn as sns
from sklearn.cluster import KMeans 
from bootstrap import predict_with_som_clusters_optimized
from sklearn.metrics import mean_absolute_error

def plot_history(history, filename, title='Historia trenowania modelu'):
    """Rysuje wykresy loss i MAE dla historii trenowania modelu Keras."""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Wykres Loss 
        ax1.plot(history.history['loss'], label='Strata treningowa')
        ax1.plot(history.history['val_loss'], label='Strata walidacyjna')
        ax1.set_title('Strata (Loss) w trakcie epok')
        ax1.set_xlabel('Epoka')
        ax1.set_ylabel('Strata')
        ax1.legend()
        ax1.grid(True)
        
        # Wykres MAE 
        mae_key = 'mae' if 'mae' in history.history else 'mean_absolute_error'
        val_mae_key = 'val_mae' if 'val_mae' in history.history else 'val_mean_absolute_error'
        
        if mae_key in history.history:
            ax2.plot(history.history[mae_key], label='MAE treningowe')
            ax2.plot(history.history[val_mae_key], label='MAE walidacyjne')
            ax2.set_title('MAE w trakcie epok')
            ax2.set_xlabel('Epoka')
            ax2.set_ylabel('MAE (MW)')
            ax2.legend()
            ax2.grid(True)
        else:
            ax2.text(0.5, 0.5, 'Metryka MAE nie znaleziona w historii', horizontalalignment='center')
            
        fig.suptitle(title, fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(filename)
        print(f"Zapisano wykres historii trenowania do: {filename}")
        plt.close(fig) 

    except Exception as e:
        print(f"Nie udało się wygenerować wykresu historii: {e}")


# -----------------------------------------------------------------------------
# SEKCJA 1: Konfiguracja globalna
# -----------------------------------------------------------------------------

FEATURE_NAMES = [
    'temperature_2m',
    'relativehumidity_2m',
    'windspeed_100m',
    'winddir_sin',  
    'winddir_cos'
]
K_CLUSTERS = 4
SOM_GRID_ROW = 8
SOM_GRID_COLUMNS = 8
N_BOOTSTRAP = 1000
TARGET_NAME_ACTUAL = 'Power'              
TARGET_NAME_CALCULATED = 'calculated_power_MW' 
N_FEATURES = len(FEATURE_NAMES)
FILE_PATH = 'Location1.csv' 



# -----------------------------------------------------------------------------
# SEKCJA 2: Wczytanie i przygotowanie danych
# -----------------------------------------------------------------------------
print("--- SEKCJA 2: Wczytanie i przygotowanie danych ---")

df = load_data(FILE_PATH) 

df = calculate_power_column(df, vestas_v_164_8)

wind_dir_radians = df['winddirection_100m'] * np.pi / 180.0
df['winddir_sin'] = np.sin(wind_dir_radians)
df['winddir_cos'] = np.cos(wind_dir_radians)

X_raw_df = df[FEATURE_NAMES] 
y_actual = df[TARGET_NAME_ACTUAL]          
y_calculated = df[TARGET_NAME_CALCULATED]  

print(f"Kształt (shape) cech wejściowych (X_raw_df): {X_raw_df.shape}\n") 

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw_df)

logdir = "logs/fit/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(log_dir=logdir)

# -----------------------------------------------------------------------------
# ETAP 1: Model ogólny (Globalny) - predykcja MOCY RZECZYWISTEJ
# -----------------------------------------------------------------------------
print("--- Rozpoczęcie Etapu 1: Model ogólny (Moc Rzeczywista) ---")

X_train_act, X_test_act, y_train_act, y_test_act = train_test_split(
    X_scaled, y_actual, test_size=0.2, shuffle=False 
)
model_general_actual = get_ffnn_model(X_train_act)
history_actual = model_general_actual.fit(
    X_train_act, y_train_act, epochs=20, batch_size=32,
    validation_data=(X_test_act, y_test_act),
    verbose=1, callbacks=[tensorboard_callback]
)
y_pred_actual = model_general_actual.predict(X_test_act)
y_pred_actual_flat = y_pred_actual.flatten()

print(f"\n--- Wyniki Etapu 1 (Moc Rzeczywista) ---")
total_rated_power = vestas_v_164_8.RATED_POWER_MW * 11 
unnorm_y_pred_farm_actual = y_pred_actual_flat * total_rated_power
unnorm_y_test_farm_actual = y_test_act.values * total_rated_power
diff_actual = unnorm_y_pred_farm_actual - unnorm_y_test_farm_actual
print(f"Średni błąd (predykcja - rzeczywista) dla farmy: {diff_actual.mean():.4f} MW")

plot_history(history_actual, 'model_actual_history.png', title='Historia trenowania (Moc Rzeczywista)')

# -----------------------------------------------------------------------------
# ETAP 2: Model ogólny (Globalny) - predykcja MOCY TEORETYCZNEJ
# -----------------------------------------------------------------------------
print("\n--- Rozpoczęcie Etapu 2: Model ogólny (Moc Teoretyczna) ---")

X_train_calc, X_test_calc, y_train_calc, y_test_calc = train_test_split(
    X_scaled, y_calculated,
    test_size=0.2,
    shuffle=True,  
    random_state=42
)

model_general_calculated = get_ffnn_model(X_train_calc)
history_calculated = model_general_calculated.fit(
    X_train_calc, y_train_calc, epochs=20, batch_size=32,
    validation_data=(X_test_calc, y_test_calc),
    verbose=1, callbacks=[tensorboard_callback]
)
y_pred_calculated = model_general_calculated.predict(X_test_calc)
y_pred_calculated_flat = y_pred_calculated.flatten()


# --- WIZUALIZACJE DLA ETAPU 2 ---
print("Generowanie wizualizacji dla Etapu 2...")

# 1. Wykres historii trenowania
plot_history(history_calculated, 'model_calculated_history.png', title='Historia trenowania (Moc Teoretyczna)')

# 2. Wykres punktowy (Scatter Plot) - Rzeczywiste vs Przewidywane
plt.figure(figsize=(10, 8))
plt.scatter(y_test_calc, y_pred_calculated_flat, alpha=0.3, s=10)
plt.plot([y_test_calc.min(), y_test_calc.max()], [y_test_calc.min(), y_test_calc.max()], 
         'r--', lw=2, label='Idealna predykcja (y=x)')
plt.title('Model Ogólny: Rzeczywiste vs Przewidywane (Moc Teoretyczna)')
plt.xlabel('Rzeczywista Moc Teoretyczna [MW]')
plt.ylabel('Przewidywana Moc [MW]')
plt.legend()
plt.grid(True)
plt.savefig('model_general_scatter.png')
print("Zapisano wykres punktowy do: model_general_scatter.png")
plt.close()

# 3. Wykres Rezydualny (Residual Plot)
residuals = y_test_calc.values - y_pred_calculated_flat
plt.figure(figsize=(10, 6))
sns.residplot(x=y_pred_calculated_flat, y=residuals, lowess=True, 
              scatter_kws={'alpha': 0.3, 's': 10}, 
              line_kws={'color': 'red', 'lw': 2})
plt.title('Wykres Rezydualny (Błędy vs Przewidywania)')
plt.xlabel('Przewidywana Moc [MW]')
plt.ylabel('Rezydua (Błędy) [MW]')
plt.grid(True)
plt.savefig('model_general_residuals.png')
print("Zapisano wykres rezydualny do: model_general_residuals.png")
plt.close()

# PRZYGOTOWANIE DANYCH TESTOWYCH DO ETAPU 4 i 5

X_raw_test = X_raw_df.loc[y_test_calc.index]
y_raw_test = y_test_calc 

# -----------------------------------------------------------------------------
# ETAP 3: Modele wyspecjalizowane (Klastry SOM) - predykcja MOCY TEORETYCZNEJ
# -----------------------------------------------------------------------------
print("\n--- Rozpoczęcie Etapu 3: Klastrowanie SOM i modele specjalistyczne ---")

# 1. Tworzenie i trenowanie SOM
som = create_som_instance(
    x_size=SOM_GRID_ROW, # 8
    y_size=SOM_GRID_COLUMNS, # 8
    input_len=X_scaled.shape[1], # 5
    sigma=3.0, 
    learning_rate=0.5
)
# 2. Klastrowanie neuronów SOM
print("Trenowanie SOM i klastrowanie neuronów (KMeans)...")
neuron_clusters = create_som_clusters(
    som=som, k_clusters=K_CLUSTERS, iterations=500, df=X_scaled # K_CLUSTERS=4
)
# 3. Przypisanie etykiet
cluster_grid = neuron_clusters.reshape(SOM_GRID_ROW, SOM_GRID_COLUMNS)

# -----------------------------------------------------------------------------
# SEKCJA 3.1: Wizualizacja SOM
# -----------------------------------------------------------------------------
print("Generowanie wizualizacji SOM...")
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 7))
fig.suptitle('Analiza Klastrów SOM', fontsize=16)

ax1.set_title('Mapa Odległości (U-Matrix)')
u_matrix = som.distance_map()
im1 = ax1.imshow(u_matrix, cmap='bone_r')
fig.colorbar(im1, ax=ax1)
ax1.set_xticks(np.arange(SOM_GRID_COLUMNS))
ax1.set_yticks(np.arange(SOM_GRID_ROW))

ax2.set_title(f'Mapa Klastrów (K={K_CLUSTERS})')
im2 = ax2.imshow(cluster_grid, cmap=plt.cm.get_cmap('viridis', K_CLUSTERS))
fig.colorbar(im2, ax=ax2, ticks=range(K_CLUSTERS))
ax2.set_xticks(np.arange(SOM_GRID_COLUMNS))
ax2.set_yticks(np.arange(SOM_GRID_ROW))

ax3.set_title('Mapa Trafień (Hit Map)')
win_map = som.win_map(X_scaled)
hit_map = np.zeros((SOM_GRID_ROW, SOM_GRID_COLUMNS))
for (r, c), samples in win_map.items():
    hit_map[r, c] = len(samples)
im3 = ax3.imshow(hit_map, cmap='hot_r')
fig.colorbar(im3, ax=ax3)
ax3.set_xticks(np.arange(SOM_GRID_COLUMNS))
ax3.set_yticks(np.arange(SOM_GRID_ROW))

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('som_plots_poprawione.png') 
print("Wizualizacje SOM zostały zapisane do pliku 'som_plots_poprawione.png'")
plt.close()

# -----------------------------------------------------------------------------
# SEKCJA 3.2: Trenowanie modeli wyspecjalizowanych 
# -----------------------------------------------------------------------------

df = add_cluster_to_data(
    df=df, data=X_scaled, som=som, cluster_grid=cluster_grid
)
print(f"Dane zostały podzielone na {K_CLUSTERS} klastrów.")

specialized_models = {} 
cluster_performance = [] 

for cluster_id in range(K_CLUSTERS):
    print(f"\n--- Trenowanie modelu dla klastra nr {cluster_id} ---")
    cluster_mask = (df['cluster'] == cluster_id)
    cluster_size = cluster_mask.sum()
    
    if not cluster_mask.any() or cluster_size < 50: 
        print(f"Klaster {cluster_id} jest zbyt mały ({cluster_size} próbek). Pomijam.")
        continue

    X_cluster = X_scaled[cluster_mask]
    y_cluster = y_calculated[cluster_mask] 

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cluster, y_cluster, test_size=0.2, shuffle=True, random_state=42
    )
    if len(X_train_c) == 0 or len(X_test_c) == 0:
        print(f"Niewystarczająca ilość danych w klastrze {cluster_id}. Pomijam.")
        continue

    model_cluster = get_ffnn_model(X_train_c)
    history_cluster = model_cluster.fit(
        X_train_c, y_train_c, validation_data=(X_test_c, y_test_c),
        epochs=20, batch_size=32, verbose=0
    )
    loss, mae = model_cluster.evaluate(X_test_c, y_test_c, verbose=0)
    print(f"Model dla klastra {cluster_id} gotowy. Błąd MAE: {mae:.6f} MW")
    specialized_models[cluster_id] = model_cluster
    

    plot_history(history_cluster, f'model_cluster_{cluster_id}_history.png', 
                 title=f'Historia trenowania (Klaster {cluster_id})')
    

    cluster_performance.append({
        'Klaster ID': cluster_id,
        'Liczba próbek': cluster_size,
        'MAE (MW)': mae,
        'Loss': loss
    })

print("\n--- Zakończono Etap 3. ---")

# --- TABELE I WIZUALIZACJE DLA ETAPU 3 ---
print("\n--- Analiza Klastrów (Etap 3) ---")

# 1. Tabela Profilu Klastrów

cluster_profile = df.groupby('cluster')[FEATURE_NAMES + [TARGET_NAME_CALCULATED]].mean()
cluster_profile['temperature_2m_C'] = (cluster_profile['temperature_2m'] - 32) * 5/9
cluster_profile['temperature_2m_K'] = (cluster_profile['temperature_2m'] + 459.67) * 5/9

print("--- Tabela 9: Profil Klastrów (Średnie wartości cech) ---")
cols_to_show = ['temperature_2m_C', 'temperature_2m_K', 'relativehumidity_2m', 'windspeed_100m', 'winddir_sin', 'winddir_cos', TARGET_NAME_CALCULATED]
print(cluster_profile[cols_to_show].to_markdown(floatfmt=".2f"))
print("\n")

# 2. Tabela Wyników Modeli Klastrów
if cluster_performance:
    performance_df = pd.DataFrame(cluster_performance).set_index('Klaster ID')
    print("--- Tabela 10: Wyniki Modeli Wyspecjalizowanych ---")
    # (ZMIANA) Poprawiamy formatowanie liczb
    print(performance_df.to_markdown(floatfmt=(".0f", ".4f", ".4f"), index=True))
    print("\n")
else:
    print("Nie wytrenowano żadnych modeli klastrów.")

# 3. Wykres Pudełkowy (Boxplot) dla profili klastrów
print("Generowanie wykresu profili klastrów...")
fig, axes = plt.subplots(1, 3, figsize=(20, 7), sharey=False)
fig.suptitle('Profile Klastrów - Rozkład Cech', fontsize=16)

# Wykres dla Prędkości Wiatru
sns.boxplot(ax=axes[0], x='cluster', y='windspeed_100m', data=df)
axes[0].set_title('Prędkość wiatru vs Klaster')

# Wykres dla Temperatury (w °C)
df['temperature_2m_C'] = (df['temperature_2m'] - 32) * 5/9
sns.boxplot(ax=axes[1], x='cluster', y='temperature_2m_C', data=df)
axes[1].set_title('Temperatura vs Klaster (°C)')

# Wykres dla Mocy
sns.boxplot(ax=axes[2], x='cluster', y=TARGET_NAME_CALCULATED, data=df)
axes[2].set_title('Moc Teoretyczna vs Klaster')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('cluster_profiles_boxplot.png')
print("Zapisano wykres profili klastrów do: cluster_profiles_boxplot.png")
plt.close()


#############################################################################
# ETAP 4: ANALIZA STABILNOŚCI GLOBALNEJ (BOOTSTRAP)
#############################################################################

print("\n--- Rozpoczęcie Etapu 4: Analiza Stabilności Globalnej (Bootstrap) ---")
X_to_sample_df = X_raw_test 
y_to_sample = y_raw_test.values

bootstrap_mean_predictions = []

for i in range(N_BOOTSTRAP):
    if (i + 1) % 100 == 0:
        print(f"Iteracja Bootstrap: {i+1}/{N_BOOTSTRAP}")
        
    X_boot_df, y_boot_actual = resample(X_to_sample_df, y_to_sample)
    
    y_boot_pred = predict_with_som_clusters_optimized(
        X_boot_df, scaler, som, cluster_grid, specialized_models, FEATURE_NAMES
    )
    
    bootstrap_mean_predictions.append(np.nanmean(y_boot_pred))

print("Zakończono pętlę bootstrap.")

# Analiza statystyczna wyników
print("\n--- Wyniki analizy stabilności (Bootstrap) ---")

bootstrap_results = np.array(bootstrap_mean_predictions)
actual_mean = np.mean(y_to_sample)

# 1. Odchylenie Standardowe
std_dev = np.std(bootstrap_results)
print(f"Odchylenie standardowe średniej predykcji (miara niepewności): {std_dev:.4f} MW")

# 2. Przedziały ufności (Confidence Interval)
ci_95 = np.percentile(bootstrap_results, [2.5, 97.5])
print(f"95% Przedział ufności dla średniej predykcji: [{ci_95[0]:.4f}, {ci_95[1]:.4f}] MW")

# 3. Porównanie z rzeczywistą średnią
mean_pred_overall = np.mean(bootstrap_results)
print(f"Średnia predykcja (ze wszystkich próbek): {mean_pred_overall:.4f} MW")
print(f"Rzeczywista średnia moc w zbiorze testowym: {actual_mean:.4f} MW")
print(f"Bias (obciążenie) modelu: {(mean_pred_overall - actual_mean):.4f} MW")

# Tabela do pracy magisterskiej:
summary_data = {
    'Metryka': ['Średnia Rzeczywista', 'Średnia Predykcja', 'Bias (Błąd systematyczny)', 
                'Odchylenie Std. (Niepewność)', '95% CI (dolna granica)', '95% CI (górna granica)'],
    'Wartość (MW)': [actual_mean, mean_pred_overall, (mean_pred_overall - actual_mean),
                   std_dev, ci_95[0], ci_95[1]]
}
summary_df = pd.DataFrame(summary_data).set_index('Metryka')
print("\n--- Tabela 11: Podsumowanie Analizy Stabilności (Bootstrap) ---")
print(summary_df.to_markdown(floatfmt=".4f"))


# 4. Histogram i Estymacja Gęstości Jądrowej (KDE)
print("\nGenerowanie wykresu analizy niepewności...")
plt.figure(figsize=(12, 7))
sns.histplot(bootstrap_results, kde=True, label="Rozkład predykcji (Bootstrap)", bins=30)

plt.axvline(actual_mean, color='red', linestyle='--', linewidth=2,
            label=f"Rzeczywista średnia ({actual_mean:.2f} MW)")
plt.axvline(mean_pred_overall, color='blue', linestyle=':', linewidth=2,
            label=f"Średnia predykcji ({mean_pred_overall:.2f} MW)")
plt.axvline(ci_95[0], color='gray', linestyle=':', linewidth=1,
            label="2.5 percentyl (95% CI)")
plt.axvline(ci_95[1], color='gray', linestyle=':', linewidth=1,
            label="97.5 percentyl (95% CI)")

plt.title('Analiza stabilności: Rozkład średnich predykcji mocy (Bootstrap)', fontsize=16)
plt.xlabel('Średnia przewidywana moc [MW] (na próbkę bootstrap)')
plt.ylabel('Gęstość / Liczebność')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('bootstrap_uncertainty_analysis_poprawiony.png') 
print("Wykres analizy niepewności zapisano do 'bootstrap_uncertainty_analysis_poprawiony.png'")
plt.close()


#############################################################################
# ETAP 5: Porównanie modeli i analiza klastrów
#############################################################################
print("\n--- Rozpoczęcie Etapu 5: Analiza porównawcza ---")

# --- Porównanie MAE na pełnym zbiorze testowym ---
print("Obliczanie MAE dla obu modeli na tym samym zbiorze testowym...")

mae_global = mean_absolute_error(y_test_calc, y_pred_calculated_flat)

# Predykcja modelu HYBRYDOWEGO (musimy ją obliczyć)
y_pred_hybrid = predict_with_som_clusters_optimized(
    X_raw_test, scaler, som, cluster_grid, specialized_models, FEATURE_NAMES
)
mae_hybrid = mean_absolute_error(y_test_calc, y_pred_hybrid)

# Obliczenie poprawy
improvement = (mae_global - mae_hybrid) / mae_global * 100

print("\n--- Tabela 12 (NOWA): Porównanie MAE ---")
print(f"MAE Model Globalny (FFNN): {mae_global:.4f} MW")
print(f"MAE Model Hybrydowy (SOM-FFNN): {mae_hybrid:.4f} MW")
print(f"Procentowa poprawa (redukcja błędu): {improvement:.2f} %")


# --- Analiza Bootstrap dla klastrów ---
print("\nObliczanie Bootstrap dla poszczególnych klastrów...")

X_test_with_clusters = X_raw_test.copy()
X_scaled_test = scaler.transform(X_raw_test[FEATURE_NAMES])
winners = [som.winner(x) for x in X_scaled_test]
X_test_with_clusters['cluster'] = [cluster_grid[w[1], w[0]] for w in winners]
X_test_with_clusters['y_true'] = y_raw_test.values
X_test_with_clusters['y_pred_hybrid'] = y_pred_hybrid
X_test_with_clusters['error'] = y_pred_hybrid - y_raw_test.values

cluster_bootstrap_results = {}

for cluster_id in range(K_CLUSTERS):
    print(f"Analiza Klastra {cluster_id}...")
    cluster_data = X_test_with_clusters[X_test_with_clusters['cluster'] == cluster_id]
    
    if len(cluster_data) < 2:
        print(f"Pominięto klaster {cluster_id} (za mało danych w zbiorze testowym)")
        continue

    bootstrap_means = []
    
    for i in range(500): 
        boot_errors = resample(cluster_data['error'].values)
        bootstrap_means.append(np.mean(boot_errors))
        
    bootstrap_means = np.array(bootstrap_means)
    
    ci_95 = np.percentile(bootstrap_means, [2.5, 97.5])
    
    cluster_bootstrap_results[cluster_id] = {
        'mean_error (Bias)': np.mean(bootstrap_means),
        'std_dev (Stability)': np.std(bootstrap_means),
        'CI_low (2.5%)': ci_95[0],
        'CI_high (97.5%)': ci_95[1]
    }

print("\n--- Tabela 13 (NOWA): Analiza Bootstrap dla Klastrów ---")
print("Klaster\tBias (MW)\tStabilność (Std) [MW]\t95% CI (dolny)\t95% CI (górny)")
for k, v in cluster_bootstrap_results.items():
    print(f"{k}\t{v['mean_error (Bias)']:.4f}\t{v['std_dev (Stability)']:.4f}\t\t{v['CI_low (2.5%)']:.4f}\t\t{v['CI_high (97.5%)']:.4f}")


print("\n--- Zakończono wszystkie etapy. ---")