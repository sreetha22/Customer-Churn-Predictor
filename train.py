import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load the dataset
# Make sure you created 'churn_data.csv' in the same folder!
try:
    df = pd.read_csv("churn_data.csv")
    print("✅ Data loaded successfully!")
except FileNotFoundError:
    print("❌ Error: 'churn_data.csv' not found. Please create it first.")
    exit()

# 2. Separate Features (X) and Target (y)
# We use tenure, MonthlyCharges, and Contract to predict Churn
X = df[['tenure', 'MonthlyCharges', 'Contract']]
y = df['Churn']

# 3. Train the Model
# We'll use RandomForest, which is great for customer behavior
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 4. Save the "Brain"
joblib.dump(model, "churn_model.pkl")
print("🧠 Model trained and saved as 'churn_model.pkl'!")