from minisom import MiniSom
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd

def create_som_instance(x_size: int, y_size: int, input_len: int, sigma: float = 3.0, learning_rate: float = 0.5, neighborhood_function: str = 'gaussian', random_seed: int = 42) -> MiniSom:
    """Create and return a MiniSom instance with given parameters."""
    som = MiniSom(x=x_size, y=y_size,
                  input_len=input_len,
                  sigma=sigma,
                  learning_rate=learning_rate,
                  neighborhood_function=neighborhood_function,
                  random_seed=random_seed)
    return som
 
def create_som_clusters(som: MiniSom, k_clusters: int, iterations: int, df: np.ndarray) -> np.ndarray:
    """Cluster SOM neuron weights using KMeans and return a grid of cluster labels."""
    som.random_weights_init(df)
    som.train_random(df, iterations, verbose=True)

    neuron_weights = som.get_weights()
    input_len = df.shape[1]
    neuron_weights_flat = neuron_weights.reshape(-1, input_len)

    kmeans = KMeans(n_clusters=k_clusters, n_init=10, random_state=42)
    neuron_clusters = kmeans.fit_predict(neuron_weights_flat)
    return neuron_clusters

def add_cluster_to_data(df: pd.DataFrame, data: np.ndarray, som: MiniSom, cluster_grid: np.ndarray) -> pd.DataFrame:
    """Add cluster labels to the original data based on the SOM mapping."""
    data_clusters = []
    for x_sample in data:
        # 1. Znajdź zwycięski neuron (BMU) dla tej próbki danych
        bmu_coords = som.winner(x_sample) # Zwraca (kolumna, wiersz) -> (x, y)

        # Rozdzielamy dla czytelności
        bmu_col = bmu_coords[0]
        bmu_row = bmu_coords[1]

        # 2. Sprawdź, do którego głównego klastra (0-5) należy ten neuron
        #    Nasza 'cluster_grid' ma wymiary [row, col]
        cluster_id = cluster_grid[bmu_row, bmu_col]

        # 3. Dodaj numer klastra do listy
        data_clusters.append(cluster_id)
    df['cluster'] = data_clusters
    return df