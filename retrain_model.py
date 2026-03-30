import pickle

import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# Load and filter dataset exactly like the notebook flow.
crops = pd.read_csv("selected_crops_temp.csv")
potato_crop = crops[crops["CROP TYPE"] == "POTATO"].copy()
potato_crop = potato_crop.drop("CROP TYPE", axis=1)

X = potato_crop.drop("WATER REQUIREMENT", axis=1)
y = potato_crop["WATER REQUIREMENT"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

categorical_features = ["SOIL TYPE", "REGION", "WEATHER CONDITION"]

# Support both old and new sklearn parameter names.
try:
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

transformer = ColumnTransformer(
    [("one", one_hot, categorical_features)],
    remainder="passthrough",
)

transformed_X_train = transformer.fit_transform(X_train)

model = RandomForestRegressor(random_state=42)
model.fit(transformed_X_train, y_train)

# Persist artifacts expected by app.py.
with open("potato_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("crop_columns.pkl", "wb") as f:
    pickle.dump(X.columns, f)

# Keep both names for compatibility with existing repo files.
with open("potato_tranformer.pkl", "wb") as f:
    pickle.dump(transformer, f)

dump(transformer, filename="potato_transformer.joblib")

print("Rebuilt model and transformers successfully.")
