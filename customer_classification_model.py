import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# -------------------------------
# Generate Dummy Dataset
# -------------------------------
np.random.seed(42)
n = 10000
df = pd.DataFrame({
    "fullVisitorId": np.arange(1, n+1),
    "visitId": np.random.randint(1000, 9999, n),
    "bounces": np.random.randint(0, 3, n),
    "time_on_site": np.random.randint(0, 500, n),
    "pageviews": np.random.randint(1, 20, n),
    "source": np.random.choice(["google", "bing", "referral", "direct"], n),
    "medium": np.random.choice(["organic", "cpc", "referral"], n),
    "channelGrouping": np.random.choice(["Organic Search", "Paid Search", "Direct", "Referral"], n),
    "deviceCategory": np.random.choice(["desktop", "mobile", "tablet"], n),
    "country": np.random.choice(["USA", "UK", "Germany", "India", "Canada"], n),
    "latest_ecommerce_progress": np.random.randint(0, 5, n),
    "will_buy_on_return_visit": np.random.randint(0, 2, n)
})

# -------------------------------
# Helper Function for Model Quality
# -------------------------------
def model_quality(roc_auc):
    if roc_auc > 0.9: return "good"
    elif roc_auc > 0.8: return "fair"
    elif roc_auc > 0.7: return "decent"
    elif roc_auc > 0.6: return "not great"
    else: return "poor"

# -------------------------------
# Task 1: Create customer_classification_model
# -------------------------------
X = df[["bounces", "time_on_site"]]
y = df["will_buy_on_return_visit"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_customer = LogisticRegression(max_iter=1000)
model_customer.fit(X_train, y_train)

y_pred_prob = model_customer.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_prob)
print(f"Task 1: Customer Classification Model ROC AUC: {roc_auc:.3f}")
print("Model Quality:", model_quality(roc_auc))

# -------------------------------
# Task 3: Improve model performance with Feature Engineering
# -------------------------------
features = ["bounces", "time_on_site", "pageviews", "latest_ecommerce_progress",
            "source", "medium", "channelGrouping", "deviceCategory", "country"]

X = df[features]
y = df["will_buy_on_return_visit"]
X = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_improved = LogisticRegression(max_iter=1000)
model_improved.fit(X_train, y_train)

y_pred_prob = model_improved.predict_proba(X_test)[:, 1]
roc_auc_improved = roc_auc_score(y_test, y_pred_prob)
print(f"\nTask 3: Improved Model ROC AUC: {roc_auc_improved:.3f}")
print("Model Quality:", model_quality(roc_auc_improved))

# -------------------------------
# Task 4: Predict which new visitors will come back and purchase
# -------------------------------
df["predicted_purchase_probability"] = model_improved.predict_proba(pd.get_dummies(df[features]))[:, 1]
predictions = df[["fullVisitorId", "predicted_purchase_probability"]].sort_values(by="predicted_purchase_probability", ascending=False)

print("\nTop 10 predicted visitors most likely to purchase:")
print(predictions.head(10))
