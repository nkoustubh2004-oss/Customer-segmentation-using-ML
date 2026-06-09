import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Streamlit page config
st.set_page_config(page_title="Retail Customer Segmentation", layout="wide")

# Title
st.title("🛍 Retail Customer Segmentation using RFM Analysis")

# Load dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_excel("Online Retail.xlsx", sheet_name="Online Retail")
        return df
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        return pd.DataFrame()

df = load_data()

# Show raw data for confirmation
if df.empty:
    st.warning("Data not loaded. Please check the file path and sheet name.")
    st.stop()
else:
    st.success(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    with st.expander("📂 View Raw Data"):
        st.dataframe(df.head())

# Data Cleaning
df.dropna(subset=['CustomerID'], inplace=True)
df = df[df['Quantity'] > 0]
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# RFM Calculation
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# Show RFM table
st.subheader("📊 RFM Table")
with st.expander("View RFM Data"):
    st.dataframe(rfm)

# Normalize RFM
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

# Elbow Method
def get_kmeans_score(data, max_k=10):
    sse = []
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(data)
        sse.append(model.inertia_)
    return sse

sse = get_kmeans_score(rfm_scaled)

# Elbow Plot
st.subheader("📈 Elbow Method to Choose K")
fig_elbow, ax = plt.subplots()
sns.lineplot(x=range(1, 11), y=sse, marker='o', ax=ax)
ax.set_title("Elbow Method For Optimal K")
ax.set_xlabel("Number of clusters")
ax.set_ylabel("SSE")
st.pyplot(fig_elbow)
plt.close(fig_elbow)

# Select K and run KMeans
st.subheader("🔢 Clustering")
k = st.slider("Choose number of clusters (K)", 2, 10, 4)
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Cluster Summary
cluster_summary = rfm.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean',
    'CustomerID': 'count'
}).rename(columns={'CustomerID': 'Count'}).reset_index()

st.subheader("🧾 Cluster Summary")
st.dataframe(cluster_summary)

# 3D Scatter Plot
from mpl_toolkits.mplot3d import Axes3D

fig_3d = plt.figure(figsize=(10, 6))
ax = fig_3d.add_subplot(111, projection='3d')
p = ax.scatter(
    rfm['Recency'], rfm['Frequency'], rfm['Monetary'],
    c=rfm['Cluster'], cmap='tab10', s=50
)
ax.set_xlabel("Recency")
ax.set_ylabel("Frequency")
ax.set_zlabel("Monetary")
ax.set_title("Customer Segments")
st.pyplot(fig_3d)
plt.close(fig_3d)

# Download clustered data
@st.cache_data
def convert_df(df):
    return df.to_csv(index=False).encode('utf-8')

csv = convert_df(rfm)
st.download_button(
    label="📥 Download Clustered Data as CSV",
    data=csv,
    file_name="rfm_clusters.csv",
    mime="text/csv"
)
