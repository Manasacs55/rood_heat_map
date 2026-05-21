import streamlit as st
import pandas as pd
import numpy as np
import folium
import folium.plugins as plugins 
from streamlit_folium import st_folium
import joblib
from sklearn.cluster import DBSCAN
import plotly.express as px

# --- UI CONFIGURATION ---
st.set_page_config(page_title="Traffic Risk Predictor", layout="wide", page_icon="🚦")

# --- MODEL LOADING ---
@st.cache_resource
def load_model():
    model = joblib.load('accident_risk_rf_model.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

rf_model, model_features = load_model()

# --- DYNAMIC CLUSTERING ENGINE ---
# Updated to accept dynamic radius and min_samples from the UI
@st.cache_data
def calculate_dynamic_black_spots(df, radius_m, min_samples_val):
    required_cols = ['Latitude', 'Longitude', 'Severity']
    if not all(col in df.columns for col in required_cols):
        return None

    coords = np.radians(df[['Latitude', 'Longitude']].values)
    
    # Converts UI meters to Haversine radians
    epsilon = radius_m / 6371000 
    db = DBSCAN(eps=epsilon, min_samples=min_samples_val, algorithm='ball_tree', metric='haversine')
    df['Cluster'] = db.fit_predict(coords)

    clustered_df = df[df['Cluster'] != -1].copy()
    if clustered_df.empty:
        return pd.DataFrame() 

    cluster_stats = []
    for cluster_id, group in clustered_df.groupby('Cluster'):
        k_count = (group['Severity'] == 'K').sum()
        gi_count = (group['Severity'] == 'GI').sum()
        mi_count = (group['Severity'] == 'MI').sum()
        
        cluster_stats.append({
            'Cluster_ID': cluster_id,
            'Center_Lat': group['Latitude'].mean(),
            'Center_Lon': group['Longitude'].mean(),
            'Total_Accidents': len(group),
            'High_Severity_Count': k_count + gi_count,
            'Minor_Severity_Count': mi_count,
            'WSI_Risk_Score': (10 * k_count) + (5 * gi_count) + (1 * mi_count)
        })

    return pd.DataFrame(cluster_stats).sort_values(by='WSI_Risk_Score', ascending=False)

# --- SIDEBAR NAVIGATION & DATA UPLOAD ---
st.sidebar.title("🚦 BS Predictor")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", ["Dashboard", "Heatmap", "Prediction Simulator"])
st.sidebar.markdown("---")

# --- NEW FEATURE: AI TUNING CONTROLS ---
st.sidebar.header("1. AI Hyperparameters")
with st.sidebar.expander("⚙️ Tune Clustering Sensitivity", expanded=True):
    scan_radius = st.slider("Scan Radius (Meters)", min_value=10, max_value=200, value=40, step=5)
    min_accidents = st.slider("Min Accidents for Black Spot", min_value=3, max_value=20, value=8, step=1)
    st.caption("Lowering radius or increasing accidents forces the AI to be stricter, breaking mega-clusters into specific intersections.")

st.sidebar.divider()

st.sidebar.header("2. Data Source")

with st.sidebar.expander("ℹ️ CSV Data Formatting Guide", expanded=False):
    st.markdown("""
    To ensure the AI pipeline processes your custom data correctly, your uploaded `.csv` file must contain these exact columns:
    
    *   **`Latitude`** *(float)*: The North/South GPS coordinate.
    *   **`Longitude`** *(float)*: The East/West GPS coordinate.
    *   **`Hour`** *(int)*: Time of the accident in 24-hour format (0 to 23).
    *   **`Weather`** *(string)*: Must be exactly **'Clear'**, **'Rain'**, or **'Fog'**.
    *   **`Traffic_Volume`** *(string)*: Must be exactly **'Low'**, **'Medium'**, or **'High'**.
    *   **`Severity`** *(string)*: The impact level. Use **'K'** (Killed), **'GI'** (Grievous Injury), or **'MI'** (Minor Injury).
    
    **Example CSV Structure:**
    """)
    st.code("""Latitude,Longitude,Hour,Weather,Traffic_Volume,Severity
13.001615,77.674069,8,Clear,Low,GI
12.918193,77.624652,18,Rain,High,K""", language="csv")
uploaded_file = st.sidebar.file_uploader("Upload CSV Data", type="csv")

# Load Data Logic (Now passes the slider variables to the engine)
if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    black_spots = calculate_dynamic_black_spots(raw_df, scan_radius, min_accidents)
    if black_spots is not None and not black_spots.empty:
        map_center = [black_spots['Center_Lat'].mean(), black_spots['Center_Lon'].mean()]
    else:
        black_spots = pd.DataFrame() 
        map_center = [12.9172, 77.6228]
else:
    raw_df = pd.read_csv('synthetic_silk_board_accidents.csv') 
    black_spots = calculate_dynamic_black_spots(raw_df, scan_radius, min_accidents)
    if black_spots is not None and not black_spots.empty:
        map_center = [black_spots['Center_Lat'].mean(), black_spots['Center_Lon'].mean()]
    else:
        map_center = [12.9172, 77.6228]

# ==========================================
# PAGE 1: THE MAIN DASHBOARD
# ==========================================
if page == "Dashboard":
    st.header("HOW THE SYSTEM PREDICTS AND OUTPUT IS GENERATED")
    
    step1, step2, step3, step4, step5 = st.columns(5)
    with step1:
        st.info("**1. Accident Data**\nGPS points, time, weather, and severity collected.")
    with step2:
        st.info("**2. DBSCAN**\nNearby locations grouped into dense clusters.")
    with step3:
        st.info("**3. WSI**\nFatal, grievous, and minor injuries weighted.")
    with step4:
        st.info("**4. Random Forest**\nInputs generate risk probability.")
    with step5:
        st.info("**5. Risk Output**\nLocations appear on live dashboard.")

    st.markdown("---")

    if not black_spots.empty:
        total_accidents = len(raw_df)
        detected_spots = len(black_spots)
        high_risk_zones = len(black_spots[black_spots['WSI_Risk_Score'] > 50])
    else:
        total_accidents = detected_spots = high_risk_zones = 0

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Total Accidents", f"{total_accidents}")
    metric2.metric("Detected Black Spots", f"{detected_spots}")
    metric3.metric("Model Accuracy", "89%") 
    metric4.metric("High Risk Zones", f"{high_risk_zones}")

    st.markdown("---")

    col_map, col_chart = st.columns([2, 1])

    with col_map:
        st.subheader("Predicted Risk Heatmap")
        
        m = folium.Map(location=map_center, zoom_start=15, tiles="OpenStreetMap")
        
        if not black_spots.empty:
            for _, row in black_spots.iterrows():
                radius_size = min((row['Total_Accidents'] / 5) + 5, 30) 
                
                if row['WSI_Risk_Score'] >= 200:
                    color = "darkred"
                elif row['WSI_Risk_Score'] >= 100:
                    color = "red"
                elif row['WSI_Risk_Score'] >= 50:
                    color = "orange"
                else:
                    color = "#faca2b"
                
                google_maps_url = f"https://www.google.com/maps/search/?api=1&query={row['Center_Lat']},{row['Center_Lon']}"
                popup_html = f"""
                <div style='width: 150px;'>
                    <b>Risk Score:</b> {row['WSI_Risk_Score']}<br>
                    <b>Total Accidents:</b> {row['Total_Accidents']}<br>
                    <hr style='margin: 8px 0px;'>
                    <a href='{google_maps_url}' target='_blank' style='color: blue; text-decoration: underline;'>
                        🗺️ Open in Google Maps
                    </a>
                </div>
                """
                
                folium.CircleMarker(
                    location=[row['Center_Lat'], row['Center_Lon']],
                    radius=radius_size,
                    color=color,
                    fill=True,
                    fill_opacity=0.6,
                    popup=folium.Popup(popup_html, max_width=300)
                ).add_to(m)

        st_folium(m, width=700, height=400, returned_objects=[])

    with col_chart:
        st.subheader("Risk Probability Distribution")
        if not black_spots.empty:
            total_high = black_spots['High_Severity_Count'].sum()
            total_minor = black_spots['Minor_Severity_Count'].sum()
            
            pie_data = pd.DataFrame({
                'Severity': ['High Risk (Fatal/Grievous)', 'Moderate/Low Risk (Minor)'],
                'Count': [total_high, total_minor]
            })
            
            fig = px.pie(
                pie_data, 
                values='Count', 
                names='Severity', 
                hole=0.6,
                color='Severity',
                color_discrete_map={'High Risk (Fatal/Grievous)':'#ff4b4b', 'Moderate/Low Risk (Minor)':'#faca2b'}
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Upload data to see distribution.")

# ==========================================
# PAGE 2: HEATMAP 
# ==========================================
elif page == "Heatmap":
    st.header("🔥 Density Heatmap Analysis")
    st.write("This thermal map visualizes the raw concentration of all historical accidents. Fatalities and grievous injuries generate higher 'heat' signatures.")
    
    m_heat = folium.Map(location=map_center, zoom_start=14, tiles="CartoDB dark_matter")
    
    if raw_df is not None and not raw_df.empty:
        weight_map = {'K': 10, 'GI': 5, 'MI': 1}
        heat_data = [
            [row['Latitude'], row['Longitude'], weight_map.get(row['Severity'], 1)] 
            for index, row in raw_df.iterrows()
        ]
        plugins.HeatMap(heat_data, radius=15, blur=20, max_zoom=1).add_to(m_heat)
    
    st_folium(m_heat, width=1000, height=550, returned_objects=[])

# ==========================================
# PAGE 3: PREDICTION SIMULATOR
# ==========================================
elif page == "Prediction Simulator":
    st.header("Real-Time AI Prediction Engine")
    st.write("Adjust the environmental factors to simulate current conditions. The map will highlight active threat zones.")
    
    col_input, col_result = st.columns([1, 2]) 
    
    with col_input:
        with st.container(border=True):
            hour = st.slider("Time of Day (Hour)", 0, 23, 18)
            weather = st.selectbox("Weather Condition", ['Clear', 'Rain', 'Fog'])
            traffic = st.selectbox("Traffic Volume", ['Low', 'Medium', 'High'])
            predict_btn = st.button("Calculate Live Risk", type="primary", width="stretch")

    with col_result:
        if predict_btn:
            input_data = pd.DataFrame({'Hour': [hour], 'Weather': [weather], 'Traffic_Volume': [traffic]})
            input_encoded = pd.get_dummies(input_data, columns=['Weather', 'Traffic_Volume'])

            for col in model_features:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
                    
            input_encoded = input_encoded[model_features] 
            prediction = rf_model.predict(input_encoded)[0]

            if prediction == 1:
                st.error("🚨 **HIGH RISK ALERT: ACTIVE THREAT ZONES DETECTED**")
                st.write("Conditions heavily correlate with severe incidents. See highlighted areas below.")
            else:
                st.success("✅ **MODERATE/LOW RISK**")
                st.write("Conditions indicate standard traffic patterns.")
            
            st.subheader("Live Impact Map")
            sim_map = folium.Map(location=map_center, zoom_start=14, tiles="CartoDB dark_matter")
            
            if not black_spots.empty:
                for _, row in black_spots.iterrows():
                    radius_size = min((row['Total_Accidents'] / 5) + 5, 30) 
                    sim_color = "#ff4b4b" if prediction == 1 else "#00CC96"
                    
                    folium.CircleMarker(
                        location=[row['Center_Lat'], row['Center_Lon']],
                        radius=radius_size,
                        color=sim_color,
                        fill=True,
                        fill_opacity=0.7,
                        popup="Predicted Impact Zone"
                    ).add_to(sim_map)

            st_folium(sim_map, width=700, height=400, returned_objects=[])
        else:
            st.info("Set the parameters on the left and click **Calculate Live Risk** to generate the AI Impact Map.")
