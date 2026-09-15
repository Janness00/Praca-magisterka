import numpy as np
import pandas as pd
from minisom import MiniSom
from sklearn.preprocessing import StandardScaler
from typing import Dict, List
import keras 

# Definicja "Meta-Modelu"
def predict_with_som_clusters_optimized(
    X_raw_data_df: pd.DataFrame, 
    scaler: StandardScaler, 
    som: MiniSom, 
    cluster_grid: np.ndarray, 
    specialized_models: Dict[int, keras.Model], 
    feature_names: List[str]
) -> np.ndarray:
    
    # 1. Skalowanie danych
    X_s = scaler.transform(X_raw_data_df[feature_names])
    
    predictions = np.zeros(len(X_s))
    original_indices = np.arange(len(X_s))

    try:
        # som.winner()
        winners = [som.winner(x) for x in X_s]
        
        sample_cluster_ids = np.array([cluster_grid[w[1], w[0]] for w in winners])
        
    except IndexError as e:
        print(f"Błąd mapowania neuronów na klastry: {e}")
        return predictions
    except Exception as e:
        print(f"Nieoczekiwany błąd podczas znajdowania zwycięzców SOM: {e}")
        return predictions

    unique_clusters = np.unique(sample_cluster_ids)
    
    for cluster_id in unique_clusters:
        if cluster_id not in specialized_models:
            continue
            
        mask = (sample_cluster_ids == cluster_id)
        
        if np.any(mask):
            X_batch = X_s[mask]
            model = specialized_models[cluster_id]
            pred_batch = model.predict(X_batch, verbose=0).flatten()
            predictions[original_indices[mask]] = pred_batch

    return predictions