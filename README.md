# task9-aiml
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

data = pd.read_csv("credit_fraud.csv")

encoder = LabelEncoder()
data["transaction_type"] = encoder.fit_transform(data["transaction_type"])

X = data.drop("isFraud", axis=1)
y = data["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

base_model = LogisticRegression(max_iter=1000)
base_model.fit(X_train, y_train)
base_pred = base_model.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Logistic Regression")
print("Precision:", precision_score(y_test, base_pred))
print("Recall:", recall_score(y_test, base_pred))
print("F1:", f1_score(y_test, base_pred))

print("\nRandom Forest")
print("Precision:", precision_score(y_test, rf_pred))
print("Recall:", recall_score(y_test, rf_pred))
print("F1:", f1_score(y_test, rf_pred))

importances = rf.feature_importances_
plt.barh(X.columns, importances)
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.show()

joblib.dump(rf, "fraud_model.pkl")
print("\nModel saved as fraud_model.pkl")
