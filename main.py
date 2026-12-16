# ============================================
# Customer Churn Prediction System
# ============================================

# ---------- Import Library ----------
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ============================================
# 1. Load Dataset
# ============================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\n========== First 5 Rows ==========")
print(df.head())


# ============================================
# 2. Basic Information
# ============================================

print("\n========== Dataset Shape ==========")
print(df.shape)

print("\n========== Column Names ==========")
print(df.columns)

print("\n========== Dataset Info ==========")
df.info()

print("\n========== Statistical Summary ==========")
print(df.describe())


# ============================================
# 3. Data Cleaning
# ============================================

# customerID prediction me useful nahi hoti
df.drop("customerID", axis=1, inplace=True)

# TotalCharges ko string se numeric me convert karo
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Missing values ko median se fill karo
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Duplicate rows remove karo
df.drop_duplicates(inplace=True)

print("\n========== Missing Values ==========")
print(df.isnull().sum())

print("\n========== Duplicate Rows ==========")
print(df.duplicated().sum())

print("\n========== Dataset Shape After Cleaning ==========")
print(df.shape)


# ============================================
# 4. Encoding (One-Hot Encoding)
# ============================================

df = pd.get_dummies(df, drop_first=True)

print("\n========== Encoded Data ==========")
print(df.head())


# ============================================
# 5. Features & Target
# ============================================

X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

print("\nX Shape :", X.shape)
print("y Shape :", y.shape)

print("\n========== Data Types ==========")
print(X.dtypes)


# ============================================
# 6. Train Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ============================================
# 7. Random Forest Model
# ============================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)


# ============================================
# 8. Prediction
# ============================================

y_pred = model.predict(X_test)


# ============================================
# 9. Accuracy
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print(f"Model Accuracy : {accuracy:.2%}")
print("===================================")


# ============================================
# 10. Save Model
# ============================================

joblib.dump(model, "models/churn_model.pkl")

# Streamlit ke liye feature names bhi save karo
joblib.dump(X.columns.tolist(), "models/features.pkl")

print("\n✅ Model Saved Successfully")
print("✅ Feature List Saved Successfully")

# ==================================
# Save Feature Importance
# ==================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})


importance = importance.sort_values(
    by="Importance",
    ascending=False
)


joblib.dump(
    importance,
    "models/feature_importance.pkl"
)


print("✅ Feature Importance Saved Successfully")

print(importance.head(10))


