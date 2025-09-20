import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import streamlit as st
import plotly.express as px

# Loading dataset
data = pd.read_csv("customer_personality.csv")
print(data.head())

# Encode categorical columns
data_encoded = pd.get_dummies(data, columns=["Gender", "MaritalStatus"], drop_first=True)

# Features for clustering (exclude CustomerID and Churn)
features = data_encoded.drop(["CustomerID", "Churn"], axis=1)

# Standardize features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)


# Find 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42)
data_encoded["Cluster"] = kmeans.fit_predict(features_scaled)

# Cluster summary
print(data_encoded.groupby("Cluster").mean())


# Plotting
pca = PCA(n_components=2)
pca_result = pca.fit_transform(features_scaled)
plt.figure(figsize=(8,6))
plt.scatter(pca_result[:,0], pca_result[:,1], c=data_encoded["Cluster"], cmap="viridis")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Customer Clusters")
plt.show()

data_encoded.to_csv("customer_personality_clustered.csv", index=False)

# Streamlit Dashboard
if st.runtime.exists():
    # Create TotalSpend column if not exists
    if "TotalSpend" not in data_encoded.columns:
        data_encoded["TotalSpend"] = data_encoded[["FoodSpend","ClothesSpend","ElectronicsSpend"]].sum(axis=1)

    # Cluster distribution chart
    st.subheader("Customer Segments")
    st.plotly_chart(px.histogram(data_encoded, x="Cluster", color="Cluster"))

    # TotalSpend vs Age scatter plot
    st.subheader("Spending vs Age")
    st.plotly_chart(px.scatter(data_encoded, x="Age", y="TotalSpend", color="Cluster",
                               hover_data=["Income","FoodSpend","ClothesSpend","ElectronicsSpend"]))

    # Cluster summary table
    st.subheader("Cluster Summary")
    st.dataframe(data_encoded.groupby("Cluster")[["Age","Income","TotalSpend","Churn"]].mean().round(2))

