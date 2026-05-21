import pandas as pd
import numpy as np

# Unique seed for Hebbal Flyover
np.random.seed(101) 

NUM_RECORDS = 500

# Central coordinates for Hebbal Flyover, Bengaluru
# Latitude: 13.0382, Longitude: 77.5919
CENTER_LAT = 13.0382
CENTER_LON = 77.5919

# Generate synthetic GPS coordinates
lats = np.random.normal(loc=CENTER_LAT, scale=0.003, size=NUM_RECORDS)
lons = np.random.normal(loc=CENTER_LON, scale=0.003, size=NUM_RECORDS)

# Time of Day (Standard Bengaluru traffic distribution)
hours = np.random.choice(
    np.arange(24), 
    size=NUM_RECORDS, 
    p=(
        [0.02] * 7 +                  # 00:00 to 06:00
        [0.07, 0.10, 0.07] +          # 07:00 to 09:00
        [0.04] * 6 +                  # 10:00 to 15:00
        [0.06, 0.08, 0.08, 0.06] +    # 16:00 to 19:00
        [0.04, 0.03, 0.02, 0.01]      # 20:00 to 23:00
    )
)

weather_conditions = ['Clear', 'Rain', 'Fog']
weather = np.random.choice(weather_conditions, size=NUM_RECORDS, p=[0.60, 0.30, 0.10])

traffic_conditions = ['Low', 'Medium', 'High']
traffic = np.random.choice(traffic_conditions, size=NUM_RECORDS, p=[0.1, 0.3, 0.6])

# --- THE CRITICAL CHANGE FOR THE PIE CHART ---
# Old Silk Board/KR Puram probabilities: [0.05 (Fatal), 0.25 (Grievous), 0.70 (Minor)]
# New Hebbal Highway probabilities: 15% Fatal, 45% Grievous, 40% Minor
severities = ['K', 'GI', 'MI']
severity = np.random.choice(severities, size=NUM_RECORDS, p=[0.15, 0.45, 0.40])

df = pd.DataFrame({
    'Latitude': lats,
    'Longitude': lons,
    'Hour': hours,
    'Weather': weather,
    'Traffic_Volume': traffic,
    'Severity': severity
})

# Save to the new CSV
df.to_csv('synthetic_hebbal_accidents.csv', index=False)
print("SUCCESS: synthetic_hebbal_accidents.csv generated with high-risk distribution.")
