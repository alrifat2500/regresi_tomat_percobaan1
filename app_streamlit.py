import pandas as pd
import streamlit as st
import joblib

st.sidebar.title("Machine Learning")
st.sidebar.success("dibuat oleh alrifat")

st.set_page_config(
    page_title="regresi penjualan tomat",
    page_icon=":tomato:"
)


st.title(":tomato: Regresi Penjualan Tomat")
st.markdown("Aplikasi machine learning regression untuk menghitung total penjualan tomat berdasarkan fitur `harga, hari, cuaca, promo`")

model_forest = joblib.load ("model_forest.joblib")

harga = st.slider ("Harga", 0, 20000, 7000)
cuaca = st.selectbox("Cuaca", ["Cerah", "Berawan", "Mendung", "Hujan"])
hari = st.selectbox("Hari", ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"])
promo = st.pills("promo", ["Ya", "Tidak"], default= "Ya")

if st.button ("Prediksi"):
	data_baru = pd.DataFrame([[harga, hari, cuaca, promo]], columns=["Harga", "Hari","Cuaca", "Promo"])
	prediksi = model_forest.predict(data_baru)[0]
	st.success(f"Model memprediksi total penjualan **{prediksi:.0f}**")
	st.balloons()