# %% [markdown]
# # Machine Learning Project Starter
# This notebook/script loads data, explores it, and trains some models.

# %%
# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

import xgboost as xgb

# %%
# Load Data
train = pd.read_csv("data/XWines_Full_21M_ratings.csv")
test = pd.read_csv("data/XWines_Full_100K_wines.csv")

print(train.head())

# %%
# Basic EDA
print(train.info())
print(train.describe())

# Example visualization
sns.histplot(train['target'], kde=False)
plt.title("Target distribution")
plt.show()

# %%
# Preprocessing (simple example)
X = train.drop("target", axis=1)
y = train["target"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# %%
# Train a baseline XGBoost model
model = xgb.XGBClassifier(
    n_estimators=200, 
    learning_rate=0.1, 
    max_depth=6,
    use_label_encoder=False,
    eval_metric="logloss"
)

model.fit(X_train, y_train)
y_pred = model.predict(X_val)

print("Accuracy:", accuracy_score(y_val, y_pred))

# %%
# Save the model
import joblib
joblib.dump(model, "xgb_model.pkl")
