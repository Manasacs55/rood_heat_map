import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

# 1. Load the synthetic dataset
df = pd.read_csv('synthetic_silk_board_accidents.csv')

# 2. Extract coordinates and convert to radians for the Haversine metric
coords = np.radians(df[['Latitude', 'Longitude']].values)

# 3. Configure DBSCAN Parameters
# Earth's radius in meters is approximately 6,371,000
# We want an epsilon (radius) of roughly 50 meters for tight intersection grouping
epsilon = 50 / 6371000 

# Minimum of 3 historical accidents within 50 meters to constitute a "Black Spot"
min_samples = 3

# 4. Initialize and fit the spatial model
db = DBSCAN(eps=epsilon, min_samples=min_samples, algorithm='ball_tree', metric='haversine')
df['Cluster'] = db.fit_predict(coords)

# 5. Separate the Hot Zones from the Noise
# DBSCAN automatically labels isolated, random points as -1 (noise)
clustered_df = df[df['Cluster'] != -1].copy()
noise_df = df[df['Cluster'] == -1]

print("--- CLUSTERING RESULTS ---")
print(f"Total accidents analyzed: {len(df)}")
print(f"Accidents successfully grouped into Hot Zones: {len(clustered_df)}")
print(f"Isolated accidents filtered out as noise: {len(noise_df)}")
print("-" * 40)

# 6. Calculate the Weighted Severity Index (WSI) for each Hot Zone
def calculate_wsi(cluster_data):
    k_count = (cluster_data['Severity'] == 'K').sum()
    gi_count = (cluster_data['Severity'] == 'GI').sum()
    mi_count = (cluster_data['Severity'] == 'MI').sum()
    # Apply the risk weights: Fatal=10, Grievous=5, Minor=1
    return (10 * k_count) + (5 * gi_count) + (1 * mi_count)

# 7. Aggregate data to find the geographic center and total risk of each spot
cluster_stats = []
for cluster_id, group in clustered_df.groupby('Cluster'):
    wsi = calculate_wsi(group)
    
    # Calculate the exact center point of the Black Spot
    center_lat = group['Latitude'].mean()
    center_lon = group['Longitude'].mean()
    total_accidents = len(group)
    
    cluster_stats.append({
        'Cluster_ID': cluster_id,
        'Center_Lat': center_lat,
        'Center_Lon': center_lon,
        'Total_Accidents': total_accidents,
        'WSI_Risk_Score': wsi
    })

# Convert the results to a DataFrame and sort by the most dangerous spots
black_spots_df = pd.DataFrame(cluster_stats).sort_values(by='WSI_Risk_Score', ascending=False)

print("--- TOP IDENTIFIED BLACK SPOTS ---")
print(black_spots_df.head())

# Save the finalized Black Spot locations to a new CSV
black_spots_df.to_csv('black_spots.csv', index=False)
