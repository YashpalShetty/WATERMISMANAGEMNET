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
# Create label encoders for categorical columns
le_season = LabelEncoder()
le_crop = LabelEncoder()
le_growth = LabelEncoder()

# Encode Season
if "Season" in data.columns:
    data["Season"] = le_season.fit_transform(data["Season"])

# Encode Crop_Type
if "Crop_Type" in data.columns:
    data["Crop_Type"] = le_crop.fit_transform(data["Crop_Type"])

# Encode Growth_Stage
if "Growth_Stage" in data.columns:
    data["Growth_Stage"] = le_growth.fit_transform(data["Growth_Stage"])

# Encode target variable (Irrigation_Needed: YES=1, NO=0)
if "Irrigation_Needed" in data.columns:
    target_column = "Irrigation_Needed"
    # Map YES to 1 and NO to 0
    data[target_column] = data[target_column].map({'YES': 1, 'NO': 0})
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
    air_temp = st.number_input("Air Temperature (°C)", 0, 50, 25)
    humidity = st.number_input("Humidity (%)", 0, 100, 60)
    rainfall = st.number_input("Rainfall (mm)", 0, 500, 10)

with col2:
    season = st.selectbox("Season", ["Summer", "Winter", "Monsoon", "Post-Monsoon"])
    crop_type = st.selectbox("Crop Type", ["Rice", "Tomato", "Chili", "Sugarcane"])
    growth_stage = st.selectbox("Growth Stage", ["Seedling", "Vegetative", "Flowering", "Fruiting", "Early Growth"])
    days_since_irrigation = st.number_input("Days Since Irrigation", 0, 30, 1)

# Encode the categorical inputs
season_encoded = le_season.transform([season])[0]
crop_encoded = le_crop.transform([crop_type])[0]
growth_encoded = le_growth.transform([growth_stage])[0]

if st.button("Predict"):
    # Use default values for missing features (these could be made user-inputs in a more complete version)
    latitude = 13.0  # Average latitude for the region
    longitude = 74.8  # Average longitude for the region
    soil_temp = air_temp - 2  # Approximate soil temp as slightly lower than air temp
    
    # Create proper input matching X columns order
    # Training columns order (excluding target): Date_Time, Season, Latitude, Longitude, 
    # Soil_Moisture_%, Soil_Temp_C, Air_Temp_C, Humidity_%, Rainfall_mm, Crop_Type, 
    # Growth_Stage, Days_Since_Irrigation
    
    input_features = ['Date_Time', 'Season', 'Latitude', 'Longitude', 'Soil_Moisture_%', 
                      'Soil_Temp_C', 'Air_Temp_C', 'Humidity_%', 'Rainfall_mm', 
                      'Crop_Type', 'Growth_Stage', 'Days_Since_Irrigation']
    
    # We'll create a DataFrame with the correct column order
    input_df = pd.DataFrame([[0, season_encoded, latitude, longitude, soil, soil_temp, 
                              air_temp, humidity, rainfall, crop_encoded, growth_encoded, 
                              days_since_irrigation]], 
                            columns=input_features)
    
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.success("✅ Irrigation Required")
    else:
        st.info("❌ Irrigation Not Required")
