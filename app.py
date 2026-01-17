import streamlit as st
import pickle
import numpy as np

# 1. Pickle files load karne
# Hya files tumhi model train kelyavar save kelya ahet
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

st.set_page_config(page_title="Laptop Price Predictor", layout="wide")

st.title("💻 Laptop Price Predictor")
st.subheader("Fill in your laptop details and see the estimated price.!")

# 2. Layout banavne (Don columns madhe inputs ghenar)
col1, col2 = st.columns(2)

with col1:
    company = st.selectbox('Laptop Brand', df['Company'].unique())
    type = st.selectbox('TypeName', df['TypeName'].unique())
    ram = st.selectbox('RAM (in GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
    weight = st.number_input('Laptop Weight (e.g. 1.37)')
    touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
    ips = st.selectbox('IPS Panel', ['No', 'Yes'])

with col2:
    screen_size = st.number_input('Screen Size (Inches)', value=15.6)
    resolution = st.selectbox('Screen Resolution', [
        '1920x1080', '1366x768', '1600x900', '3840x2160',
        '3200x1800', '2880x1800', '2560x1600', '2560x1440', '2304x1440'
    ])
    cpu = st.selectbox('CPU Brand', df['Cpu brand'].unique())
    hdd = st.selectbox('HDD (in GB)', [0, 128, 256, 512, 1024, 2048])
    ssd = st.selectbox('SSD (in GB)', [0, 8, 128, 256, 512, 1024])
    gpu = st.selectbox('GPU Brand', df['Gpu brand'].unique())
    os = st.selectbox('Operating System', df['os'].unique())

# 3. Prediction Button
if st.button('Predict Price'):
    # Feature Engineering (User input la process karne)

    # Touchscreen ani IPS conversion
    touchscreen = 1 if touchscreen == 'Yes' else 0
    ips = 1 if ips == 'Yes' else 0

    # PPI calculation
    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res ** 2) + (Y_res ** 2)) ** 0.5 / screen_size

    # Query input (Model madhe columns cha kram asach pahije)
    # Company, TypeName, Ram, Weight, Cpu brand, HDD, SSD, Hybrid, Flash_Storage, Gpu brand, Ips, Touchscreen, ppi, os
    query = np.array([company, type, ram, weight, cpu, hdd, ssd, 0, 0, gpu, ips, touchscreen, ppi, os])
    query = query.reshape(1, 14)

    # Prediction (Log madhun Original Price madhe convert karne)
    predicted_price = int(np.exp(pipe.predict(query)[0]))

    # Display Result
    st.success(f"The predicted price of your laptop is ₹{predicted_price:,}")