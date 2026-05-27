import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Title
st.title("🍄 Mushroom Classification App")

# Load dataset
data = pd.read_csv("data/mushrooms.csv")

# Encode categorical columns
encoder = LabelEncoder()

for column in data.columns:
    data[column] = encoder.fit_transform(data[column])

# Features and target
X = data.drop('class', axis=1)
y = data['class']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestClassifier()

model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

# Show accuracy
st.subheader("Model Accuracy")
st.write(accuracy)

# Dataset Preview
st.subheader("Dataset Preview")
st.write(data.head())

# Prediction Section
st.subheader("Prediction System")

sample = X.iloc[0:1]

prediction = model.predict(sample)

if prediction[0] == 1:
    st.error("⚠️ Poisonous Mushroom")
else:
    st.success("✅ Edible Mushroom")