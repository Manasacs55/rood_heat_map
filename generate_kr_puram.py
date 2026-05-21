import pandas as pd
import numpy as np

np.random.seed(99) # Changed seed for different randomization

NUM_RECORDS = 500

# Central coordinates for KR Puram / Tin Factory Junction
# Latitude: 13.0019, Longitude: 77.6746
CENTER_LAT = 13.0019
CENTER_LON = 77.6746

# Generate synthetic GPS coordinates
lats = np.random.normal(loc=CENTER_LAT, scale=0.002, size=NUM_RECORDS)
lons = np.random.normal(loc=CENTER_LON, scale=0.002, size=NUM_RECORDS)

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
weather = np.random.choice(weather_conditions, size=NUM_RECORDS, p=[0.70, 0.25, 0.05])

traffic_conditions = ['Low', 'Medium', 'High']
traffic = np.random.choice(traffic_conditions, size=NUM_RECORDS, p=[0.2, 0.4, 0.4])

# K: Killed, GI: Grievous Injury, MI: Minor Injury
severities = ['K', 'GI', 'MI']
severity = np.random.choice(severities, size=NUM_RECORDS, p=[0.05, 0.25, 0.70])

df = pd.DataFrame({
    'Latitude': lats,
    'Longitude': lons,
    'Hour': hours,
    'Weather': weather,
    'Traffic_Volume': traffic,
    'Severity': severity
})

# Save to the new CSV
df.to_csv('synthetic_kr_puram_accidents.csv', index=False)
print("SUCCESS: synthetic_kr_puram_accidents.csv generated.")
