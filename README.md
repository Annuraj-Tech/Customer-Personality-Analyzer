# Customer Personality Analyzer

A **machine-learning customer segmentation** tool that preprocesses demographic and spending data, groups customers into **4 behavioral clusters** using **K-Means**, visualizes cluster separation via **2D PCA**, and exposes an interactive **Streamlit + Plotly** dashboard.

---

## Workflow

```mermaid
flowchart LR
    CSV["customer_personality.csv"] --> ENC["One-Hot Encoding<br/>(Gender, MaritalStatus)"]
    ENC --> SCALE["StandardScaler<br/>Normalization"]
    SCALE --> KM["K-Means Clustering<br/>(k = 4)"]
    KM --> OUT["customer_personality_clustered.csv"]
    KM --> PCA["PCA (2D) Scatter Plot<br/>(Matplotlib)"]
    KM --> DASH["Streamlit Dashboard<br/>(Plotly Charts + Summary Table)"]
```

---

## Key Features
- **Feature Engineering:** Encodes categorical columns (`Gender`, `MaritalStatus`) and excludes `CustomerID` and `Churn` during clustering.
- **Standardization & Clustering:** Scales numerical features with `StandardScaler` and fits `KMeans(n_clusters=4, random_state=42)`.
- **Exportable Results:** Writes cluster labels directly back to `customer_personality_clustered.csv`.
- **Interactive Dashboard:** When launched with Streamlit, renders cluster distribution histograms, `TotalSpend` (`FoodSpend + ClothesSpend + ElectronicsSpend`) vs. `Age` scatter plots with hover metrics, and a per-cluster mean summary table (`Age`, `Income`, `TotalSpend`, `Churn`).

---

## Repository Structure

```text
Customer-Personality-Analyzer/
├── codes.py                           # Clustering pipeline, PCA plot & Streamlit dashboard
├── customer_personality.csv           # Input customer dataset
├── customer_personality_clustered.csv # Generated output with Cluster column
└── README.md
```

---

## How to Run

### Install Dependencies
```bash
pip install pandas matplotlib scikit-learn streamlit plotly
```

### Run as a Script (PCA plot + clustered CSV)
```bash
python codes.py
```

### Launch the Interactive Streamlit Dashboard
```bash
streamlit run codes.py
```
