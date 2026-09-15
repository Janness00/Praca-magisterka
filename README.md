# Wind Power Prediction: SOM-FFNN Hybrid Architecture

## 📖 Project Overview
This repository contains the implementation of a hybrid machine learning model designed to predict wind power plant output and assess the impact of different weather scenarios[cite: 2]. The project constitutes the practical research part of a Master's thesis defended with the highest grade at the Faculty of Mechanical Engineering and Ship Technology, Gdansk University of Technology[cite: 2].

The core methodology addresses the stochastic nature of wind energy by combining Self-Organizing Maps (SOM) for unsupervised clustering of weather regimes and Feed-Forward Neural Networks (FFNN) for supervised, regime-specific power forecasting[cite: 2].

## 🔬 Methodology
The forecasting process is divided into two main stages:
1. **Weather Regime Clustering (SOM):** The model automatically identifies distinct weather patterns using a MiniSom implementation[cite: 3]. The 8x8 SOM grid is logically grouped into 4 main clusters using the KMeans algorithm[cite: 3].
2. **Regime-Specific Prediction (FFNN):** Instead of a single global model, a specialized Feed-Forward Neural Network is trained for each identified weather cluster to improve accuracy[cite: 3].

**Uncertainty Quantification:** Rather than processing raw NWP ensemble data, the statistical Bootstrap method (1000 iterations) is utilized to evaluate the model's global stability and calculate Confidence Intervals (CI) for the mean forecasted power[cite: 2, 3].

## 📊 Key Business & Research Findings
* **Risk Identification:** The SOM-FFNN approach successfully isolates high-risk operational regimes[cite: 2]. The highest prediction error (MAE = 4.94 MW) was identified in the high-production cluster (Cluster 1)[cite: 2].
* **Model Stability:** Global bootstrap analysis confirmed the hybrid model is statistically robust and unbiased, with a systemic bias of only -0.15 MW[cite: 2].
* **Operational Cost Impact:** Theoretical simulations demonstrate that forecast errors in the high-production regime can generate potential balancing costs up to 14 times higher than in low-production regimes[cite: 2].

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning & AI:** TensorFlow/Keras (FFNN)[cite: 3], Scikit-learn (KMeans, StandardScaler)[cite: 3], MiniSom (SOM)[cite: 3]
* **Data Processing:** Pandas, NumPy[cite: 3]
* **Visualization:** Matplotlib, Seaborn[cite: 3]

## 🚀 Project Structure & Execution Pipeline
The main execution script (`main.py`) processes the simulation in 5 distinct, sequential stages[cite: 3]:
1. **Stage 1:** Base Model evaluation on actual operational power data to assess real-world discrepancies[cite: 3].
2. **Stage 2:** Global Model evaluation on theoretical power to establish a baseline benchmark[cite: 3].
3. **Stage 3:** SOM clustering and training of specialized cluster models for the hybrid approach[cite: 3].
4. **Stage 4:** Global stability analysis using 1000 Bootstrap iterations[cite: 3].
5. **Stage 5:** Comparative analysis of MAE and cluster-specific uncertainties[cite: 3].

### How to Run
1. Clone the repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Execute the main pipeline: `python main.py`s