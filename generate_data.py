import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of historical accident records to generate
NUM_RECORDS = 500

# Central coordinates for Silk Board Junction, Bengaluru
# Latitude: 12.9172, Longitude: 77.6228
CENTER_LAT = 12.9172
CENTER_LON = 77.6228

# Generate synthetic GPS coordinates with slight dispersion (approx ~500 meter radius)
lats = np.random.normal(loc=CENTER_LAT, scale=0.002, size=NUM_RECORDS)
lons = np.random.normal(loc=CENTER_LON, scale=0.002, size=NUM_RECORDS)

# Corrected Time of Day (24 hours, summing exactly to 1.0)
hours = np.random.choice(
    np.arange(24), 
    size=NUM_RECORDS, 
    p=(
        [0.02] * 7 +                  # 00:00 to 06:00 (7 elements)
        [0.07, 0.10, 0.07] +          # 07:00 to 09:00 (3 elements)
        [0.04] * 6 +                  # 10:00 to 15:00 (6 elements)
        [0.06, 0.08, 0.08, 0.06] +    # 16:00 to 19:00 (4 elements)
        [0.04, 0.03, 0.02, 0.01]      # 20:00 to 23:00 (4 elements)
    )
)

# Generate Weather Conditions 
weather_conditions = ['Clear', 'Rain', 'Fog']
weather = np.random.choice(weather_conditions, size=NUM_RECORDS, p=[0.70, 0.25, 0.05])

# Generate Traffic Volume
traffic_conditions = ['Low', 'Medium', 'High']
traffic = np.random.choice(traffic_conditions, size=NUM_RECORDS, p=[0.2, 0.4, 0.4])

# Generate Accident Severity
severities = ['K', 'GI', 'MI']
severity = np.random.choice(severities, size=NUM_RECORDS, p=[0.05, 0.25, 0.70])

# Compile into a Pandas DataFrame
df = pd.DataFrame({
    'Latitude': lats,
    'Longitude': lons,
    'Hour': hours,
    'Weather': weather,
    'Traffic_Volume': traffic,
    'Severity': severity
})

# Save to CSV
csv_filename = 'synthetic_silk_board_accidents.csv'
df.to_csv(csv_filename, index=False)

print(f"Dataset generated successfully: {csv_filename}")
print("-" * 40)
print(df.head())
