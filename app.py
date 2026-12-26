import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from scipy.spatial import cKDTree
import datetime

@st.cache_resource
def load_model():
    return joblib.load("grazing_classifier_model.pkl")

@st.cache_data
def load_fire_data():
    fire_df = pd.read_csv("fire.csv")
    return fire_df[['latitude', 'longitude']].values

model = load_model()
fire_coords = load_fire_data()
tree = cKDTree(fire_coords)


st.title("GrazeCast - Scotland Grazing Suitability")
st.markdown("""
Predict whether it is **safe and suitable to graze your herd** at a specific location and date.
""")


col1, col2, col3 = st.columns(3)
with col1:
    lat = st.number_input("Latitude", min_value=54.5, max_value=58.6, value=56.0, step=0.01)
with col2:
    lon = st.number_input("Longitude", min_value=-8.0, max_value=-1.5, value=-3.0, step=0.01)
with col3:
    selected_date = st.date_input("Select Date", datetime.date.today())


st.subheader(f"Weather Forecast for {selected_date}")
try:
    date_str = selected_date.strftime('%Y-%m-%d')
    
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&daily=temperature_2m_mean,snowfall_sum,precipitation_sum,wind_speed_10m_max"
        f"&timezone=UTC&start_date={date_str}&end_date={date_str}"
    )
    weather_res = requests.get(weather_url, timeout=10).json()
    
    daily = weather_res['daily']
    temp = daily['temperature_2m_mean'][0]
    snow = daily['snowfall_sum'][0]
    precip = daily['precipitation_sum'][0]
    wind = daily['wind_speed_10m_max'][0]
    
    st.write(f"**Forecast:** Temperature: {temp}°C | Snowfall: {snow} cm | Precipitation: {precip} mm | Wind: {wind} km/h")
except Exception as e:
    st.warning(f"Could not fetch weather for this date. It might be too far in the future. Using default values.")
    temp, snow, precip, wind = 10.0, 0.0, 0.0, 15.0


fire_dist, _ = tree.query([[lat, lon]], k=1)
fire_dist_km = fire_dist[0] * 111.0

try:
    elev_url = f"https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}"
    elevation = requests.get(elev_url, timeout=10).json()['elevation'][0]
except:
    elevation = 100.0


features = np.array([[temp, snow, precip, wind, lat, lon, fire_dist_km, elevation]])
pred_class = model.predict(features)[0]
proba = model.predict_proba(features)[0]

st.subheader(f"Grazing Suitability on {selected_date}")

if pred_class == 1:
    st.success(f"**Suitable for grazing.** Confidence: {proba[1]:.1%}")
else:
    st.error(f"**Not suitable for grazing.** Confidence: {proba[0]:.1%}")

st.caption(f"Distance to nearest fire: {fire_dist_km:.1f} km | Elevation: {elevation:.0f} m")