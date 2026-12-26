import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import datetime


@st.cache_resource
def load_model():
    return joblib.load("grazing_classifier_model.pkl")

@st.cache_data
def load_fire_data():
    fire_df = pd.read_csv("fire.csv")
    return fire_df[['latitude', 'longitude']].values

@st.cache_data
def get_grid_points():
    df = pd.read_csv("weather_with_elevation_160k_sheep.csv")
    grid = df[['latitude', 'longitude']].drop_duplicates().values
    return grid[::3]

model = load_model()
fire_coords = load_fire_data()
tree = cKDTree(fire_coords)
grid_points = get_grid_points()

st.title("GrazeCast - Future Grazing Map")
st.markdown("Select a **future date** to predict the smoothed grazing suitability map across Scotland.")

default_date = datetime.date.today() + datetime.timedelta(days=5)
selected_date = st.date_input("Select Future Date", default_date)


if st.button("Predict Map for this Date"):
    date_str = selected_date.strftime('%Y-%m-%d')
    
    with st.spinner("Fetching weather forecast and predicting..."):
        lat_str = ",".join([str(round(p[0], 2)) for p in grid_points])
        lon_str = ",".join([str(round(p[1], 2)) for p in grid_points])
        
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat_str}&longitude={lon_str}"
            f"&daily=temperature_2m_mean,snowfall_sum,precipitation_sum,wind_speed_10m_max"
            f"&timezone=UTC&start_date={date_str}&end_date={date_str}"
        )
        
        try:
            res = requests.get(url, timeout=20).json()
            all_data = []
            items = res if isinstance(res, list) else [res]
            
            for item in items:
                if "daily" in item and len(item["daily"]["time"]) > 0:
                    all_data.append({
                        'latitude': item['latitude'],
                        'longitude': item['longitude'],
                        'temperature_2m_mean': item['daily']['temperature_2m_mean'][0],
                        'snowfall_sum': item['daily']['snowfall_sum'][0],
                        'precipitation_sum': item['daily']['precipitation_sum'][0],
                        'wind_speed_10m_max': item['daily']['wind_speed_10m_max'][0]
                    })
            
            if not all_data:
                st.error("Could not fetch forecast data for this date.")
            else:
                df_future = pd.DataFrame(all_data)
                
                distances, _ = tree.query(df_future[['latitude', 'longitude']].values, k=1)
                df_future['fire_distance_km'] = distances * 111.0
                
                df_base = pd.read_csv("weather_with_elevation_160k_sheep.csv")
                df_base = df_base[['latitude', 'longitude', 'elevation']].drop_duplicates()
                df_future = df_future.merge(df_base, on=['latitude', 'longitude'], how='left')
                df_future['elevation'] = df_future['elevation'].fillna(100.0)
                
                feature_cols = [
                    'temperature_2m_mean', 'snowfall_sum', 'precipitation_sum', 
                    'wind_speed_10m_max', 'latitude', 'longitude', 
                    'fire_distance_km', 'elevation'
                ]
                X = df_future[feature_cols]
                df_future['prediction'] = model.predict(X)

                x = df_future['longitude'].values
                y = df_future['latitude'].values
                z = df_future['prediction'].values
                
                xi = np.linspace(x.min(), x.max(), 100)
                yi = np.linspace(y.min(), y.max(), 100)
                Xi, Yi = np.meshgrid(xi, yi)
                
                Zi = griddata((x, y), z, (Xi, Yi), method='cubic')
                Zi_nearest = griddata((x, y), z, (Xi, Yi), method='nearest')
                Zi = np.where(np.isnan(Zi), Zi_nearest, Zi)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                contour = ax.contourf(Xi, Yi, Zi, levels=20, cmap='RdYlGn', alpha=0.8)
                ax.scatter(x, y, c='black', s=5, alpha=0.3)
                
                ax.set_title(f"Predicted Grazing Suitability ({date_str})")
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                
                st.pyplot(fig)
                
                suitable_count = df_future['prediction'].sum()
                st.success(f"Successfully predicted {len(df_future)} locations. {suitable_count} are suitable for grazing on {date_str}.")

        except Exception as e:
            st.error(f"Error fetching forecast: {e}")