import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Konfigurasi Halaman (Mengikuti layout RF)
st.set_page_config(page_title="Prediksi Pembelian Lisensi Windows (SVM)", layout="centered")

# 2. Muat Model SVM
@st.cache_resource 
def load_model():
    try:
        # Memuat file model SVM yang baru
        # Pastikan Anda menggunakan nama file yang benar dari output svm_model.ipynb
        model = joblib.load('data.pkl') 
        return model
    except FileNotFoundError:
        # Pesan error disesuaikan dengan nama file model SVM
        st.error("File model 'data.pkl' tidak ditemukan. Harap jalankan svm_model.ipynb terlebih dahulu.")
        st.stop()

pipeline_loaded = load_model()

# 3. Judul dan Detail Kelompok (Sama Persis dengan RF)
st.title("Prediksi Pembelian Lisensi Windows")
# Ubah nama model menjadi SVM
st.subheader("Model Klasifikasi yang Digunakan: Support Vector Machine (SVM)") 
st.subheader("Kelompok 1:")
st.markdown("Yogi Ario Pratama | 2313020004")
st.markdown("Shandy P | 2313020069")
st.markdown("Achmad Fardani | 232302008")

st.markdown("---")
st.markdown("### Masukkan Data Pelanggan")

# --- BAGIAN INPUT PENGGUNA ---
PEKERJAAN_OPTIONS = ['Akuntan', 'Dokter', 'Guru', 'Karyawan Swasta', 'Pengusaha', 'Lainnya', 'Hotel Staff', 'Engineer', 'Designer', 'Content Creator'] 
col1, col2 = st.columns(2)

with col1:
    usia = st.number_input("1. Usia", min_value=18, max_value=100, value=30, step=1, help="Masukkan usia pelanggan (angka bulat)")
    
    penghasilan = st.number_input("2. Penghasilan Bulanan (Juta)", min_value=1.0, max_value=100.0, value=15.0, step=0.1, help="Contoh: 15.0")
    
with col2:
    pekerjaan = st.selectbox("3. Pekerjaan", PEKERJAAN_OPTIONS, help="Pilih jenis pekerjaan pelanggan")
    
    kemampuan_teknologi = st.number_input("4. Kemampuan Teknologi (0.0 - 1.0)", min_value=0.0, max_value=1.0, value=0.50, step=0.01, help="Nilai antara 0.0 (rendah) dan 1.0 (tinggi)")

# Input kelima di luar kolom
kebutuhan_bisnis = st.number_input("5. Kebutuhan Bisnis (0.0 - 1.0)", min_value=0.0, max_value=1.0, value=0.50, step=0.01, help="Nilai antara 0.0 (rendah) dan 1.0 (tinggi)")


if st.button("PREDIKSI HASIL", type="primary"):
    data_input = pd.DataFrame({
        'Usia': [usia],
        'Pekerjaan': [pekerjaan],
        'Penghasilan_Bulanan_Juta': [penghasilan],
        'Kemampuan_Teknologi': [kemampuan_teknologi],
        'Kebutuhan_Bisnis': [kebutuhan_bisnis]
    })
    
    # Lakukan prediksi menggunakan pipeline SVM
    hasil_prediksi = pipeline_loaded.predict(data_input)[0]
    
    st.markdown("---")
    # Ubah subheader hasil prediksi menjadi SVM
    st.subheader("Hasil Prediksi Model Support Vector Machine (SVM):")

    if hasil_prediksi == 1:
        st.success(f"**PELANGGAN DIPREDIKSI AKAN BELI LISENSI WINDOWS!**")
    else:
        st.warning(f"**PELANGGAN DIPREDIKSI TIDAK AKAN BELI LISENSI WINDOWS.**")
        
    # Ubah info menjadi SVM
    st.info("Prediksi didasarkan pada model Support Vector Machine (SVM) yang telah dilatih.")