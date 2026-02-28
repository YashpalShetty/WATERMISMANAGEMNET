# ======================================
# 🌾 Irrigation Prediction Streamlit App
# ======================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import altair as alt

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Irrigation Prediction System",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Smart Irrigation Prediction Dashboard")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("irrigation_dataset_1000_rows.csv")
    return data

data = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# -------------------------------
# Data Preprocessing
# -------------------------------
le = LabelEncoder()

if "Season" in data.columns:
    data["Season"] = le.fit_transform(data["Season"])

if "Irrigation_Required" in data.columns:
    target_column = "Irrigation_Required"
else:
    target_column = data.columns[-1]

X = data.drop(columns=[target_column])
y = data[target_column]

# -------------------------------
# Train Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# -------------------------------
# Model Performance
# -------------------------------
st.subheader("📈 Model Accuracy")
st.metric("Accuracy Score", f"{accuracy*100:.2f}%")

# -------------------------------
# EDA Charts
# -------------------------------
st.subheader("📊 Soil Moisture Distribution")

if "Soil_Moisture_%" in data.columns:
    chart = alt.Chart(data).mark_bar().encode(
        alt.X("Soil_Moisture_%", bin=True),
        y='count()'
    )
    st.altair_chart(chart, use_container_width=True)

# -------------------------------
# 🌦 Prediction Section
# -------------------------------
st.subheader("🔮 Predict Irrigation Requirement")

col1, col2 = st.columns(2)

with col1:
    soil = st.number_input("Soil Moisture (%)", 0, 100, 30)
    temp = st.number_input("Temperature (°C)", 0, 50, 25)
    humidity = st.number_input("Humidity (%)", 0, 100, 60)

with col2:
    rainfall = st.number_input("Rainfall (mm)", 0, 500, 10)
    wind = st.number_input("Wind Speed (m/s)", 0, 50, 5)
    season = st.selectbox("Season", ["Summer", "Winter", "Monsoon"])

season_encoded = le.transform([season])[0]

if st.button("Predict"):
    input_data = np.array([[soil, temp, humidity, rainfall, wind, season_encoded]])
    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Irrigation Required")
    else:
        st.info("❌ Irrigation Not Required")