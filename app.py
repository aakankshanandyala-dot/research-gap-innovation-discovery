from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Research Gap Discovery System",
    page_icon="📚",
    layout="wide"
)

# Load trained project data
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "research_project_model.pkl")

project = load_model()

df = project["df"]
vectorizer = project["vectorizer"]
kmeans = project["kmeans"]
X = project["X"]
gap_analysis_df = project["gap_analysis"]

# Dashboard title
st.title("📚 Research Gap & Innovation Discovery System")
st.write("Explore research papers, publication trends and potential research gaps.")

st.divider()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Research Papers", len(df))

with col2:
    st.metric("Research Clusters", len(set(kmeans.labels_)))

with col3:
    if "year" in df.columns:
        st.metric("Years Available", df["year"].nunique())
    else:
        st.metric("Research Topics", len(set(kmeans.labels_)))

st.divider()

# Research paper dataset
st.header("📄 Research Papers")

search = st.text_input("Search research papers by title")

if search:
    results = df[
        df["title"].astype(str).str.contains(
            search, case=False, na=False
        )
    ]
    st.dataframe(results, use_container_width=True)
else:
    st.dataframe(df.head(20), use_container_width=True)

# Research gap analysis
st.header("🔍 Research Gap Analysis")

st.dataframe(gap_analysis_df, use_container_width=True)

# Publication trends
st.header("📈 Publication Trends")

if "year" in df.columns:
    year_data = df.copy()
    year_data["year"] = pd.to_numeric(
        year_data["year"], errors="coerce"
    )
    year_counts = year_data.dropna(
        subset=["year"]
    ).groupby("year").size()

    if not year_counts.empty:
        st.bar_chart(year_counts)
    else:
        st.info("Year information is unavailable.")
else:
    st.info("Publication year information is unavailable.")

# Cluster analysis
st.header("🧠 Research Cluster Analysis")

if "cluster" in df.columns:
    cluster_column = "cluster"
else:
    df["cluster"] = kmeans.labels_
    cluster_column = "cluster"

cluster_counts = df[cluster_column].value_counts().sort_index()

st.bar_chart(cluster_counts)

st.subheader("Cluster Details")

selected_cluster = st.selectbox(
    "Select a research cluster",
    sorted(df[cluster_column].dropna().unique())
)

cluster_papers = df[df[cluster_column] == selected_cluster]

st.dataframe(cluster_papers, use_container_width=True)

st.success("Research Gap Discovery Dashboard Loaded Successfully!")
