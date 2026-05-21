import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Load the generated dataset
df = pd.read_csv('synthetic_silk_board_accidents.csv')

# 2. Feature Engineering: Define the Target Variable
# 1 = High Risk (Killed or Grievous Injury), 0 = Low Risk (Minor Injury)
df['Is_High_Risk'] = df['Severity'].apply(lambda x: 1 if x in ['K', 'GI'] else 0)

# Define Features (X) and Target (y)
X = df[['Hour', 'Weather', 'Traffic_Volume']]
y = df['Is_High_Risk']

# 3. One-Hot Encoding for Categorical Variables
# Converts strings into binary columns (e.g., Weather_Clear, Weather_Rain)
X_encoded = pd.get_dummies(X, columns=['Weather', 'Traffic_Volume'])

# 4. Train/Test Split
# Keep 80% of data for training, 20% for testing the model's accuracy
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

# 5. Train the Random Forest Classifier
# class_weight='balanced' helps the model since Minor injuries outnumber Severe ones
rf_model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

# 6. Evaluate the Model
y_pred = rf_model.predict(X_test)

print("--- MODEL EVALUATION ---")
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Minor Risk (0)', 'High Risk (1)']))

# 7. Export the Model and Feature Columns for the Web API
joblib.dump(rf_model, 'accident_risk_rf_model.pkl')

# We must save the exact column structure so our web dashboard formats user input correctly
joblib.dump(list(X_encoded.columns), 'model_features.pkl')

print("-" * 40)
print("SUCCESS: Model saved as 'accident_risk_rf_model.pkl'")
print("SUCCESS: Features saved as 'model_features.pkl'")
