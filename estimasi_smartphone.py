# File: estimasi_smartphone.py
# Sistem Estimasi Harga HP Berdasarkan Merek, RAM, Memori, Rating, dan Baterai
# Menggunakan Algoritma Linear Regression Berbasis Web (Streamlit)

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ================= KONFIGURASI HALAMAN =================
st.set_page_config(page_title="Estimasi Harga HP", page_icon="📱", layout="centered")
st.title("📱 Sistem Estimasi Harga HP")
st.write("Menggunakan Algoritma **Linear Regression** Berbasis Web")
st.write("Dataset: Kaggle - 2025 All Mobiles Dataset (984 data mentah -> 828 data bersih setelah cleaning)")

# ================= LOAD & TRAIN MODEL =================
# Pakai cache biar nggak training ulang tiap klik
@st.cache_resource
def load_and_train():
    # 1. Baca dataset bersih 
    try:
        df = pd.read_csv('dataset_hp_bersih.csv', encoding='latin1')
    except:
        df = pd.read_csv('2025_All_mobiles_Dataset.csv', encoding='latin1')
        df = df.drop(columns=['Unnamed: 0'], errors='ignore')
        df['merek'] = df['Name'].str.split(' ').str[0].str.strip().str.title()
        df['harga'] = df['Price'].astype(str).str.replace(',', '', regex=False).str.strip()
        df['harga'] = pd.to_numeric(df['harga'], errors='coerce')
        df = df.dropna(subset=['harga'])
        df['harga'] = (df['harga'] * 190).astype(int)  # INR -> IDR
        df['kamera_mp'] = df['Rear Camera'].astype(str).str.extract(r'(\d+)')[0]
        df['kamera_mp'] = pd.to_numeric(df['kamera_mp'], errors='coerce')
        df.loc[df['RAM(GB)'] > 32, 'RAM(GB)'] = np.nan
        df = df.dropna(subset=['harga','RAM(GB)','ROM(GB)','Rating','Battery','kamera_mp'])
        df_final = df[['merek','RAM(GB)','ROM(GB)','Rating','Battery','kamera_mp','harga']].copy()
        df_final.columns = ['merek','ram_gb','memori_gb','rating','baterai_mah','kamera_mp','harga']
        df = df_final

    # 2. Samain merek biar nggak dobel (MOTOROLA -> Motorola)
    df['merek'] = df['merek'].astype(str).str.strip().str.title()

    # 3. Bagi data & training
    X = df.drop(columns=['harga'])
    y = df['harga']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['merek'])
    ], remainder='passthrough')

    model = Pipeline([('pre', pre), ('reg', LinearRegression())])
    model.fit(X_train, y_train)

    # 4. Hitung metrik
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    return df, model, mae, r2

df, model, mae, r2 = load_and_train()

# ================= MENU =================
menu = st.sidebar.selectbox("Menu", ["Estimasi Harga", "Data & Grafik", "Tentang"])
st.sidebar.write(f"**Total Data:** {len(df)} HP")
st.sidebar.write(f"**MAE:** Rp {mae:,.0f}")
st.sidebar.write(f"**R2 Score:** {r2:.4f}")

# ================= MENU 1: ESTIMASI =================
if menu == "Estimasi Harga":
    st.subheader("Masukkan Spesifikasi HP")

    col1, col2 = st.columns(2)
    with col1:
        merek = st.selectbox("Merek", sorted(df['merek'].unique()))
        ram = st.selectbox("RAM (GB)", sorted(df['ram_gb'].unique()))
        memori = st.selectbox("Memori / ROM (GB)", sorted(df['memori_gb'].unique()))
    with col2:
        rating = st.slider("Rating", 3.0, 5.0, 4.5, step=0.1)
        baterai = st.number_input("Baterai (mAh)", 3000, 7000, 5000)
        kamera = st.number_input("Kamera Belakang (MP)", 12, 200, 50)

    if st.button("Estimasi Harga", type="primary"):
        data_baru = pd.DataFrame([{
            'merek': merek,
            'ram_gb': ram,
            'memori_gb': memori,
            'rating': rating,
            'baterai_mah': baterai,
            'kamera_mp': kamera
        }])
        hasil = model.predict(data_baru)[0]
        st.success(f"### Estimasi Harga: Rp {hasil:,.0f}")
        st.info(f"{merek} | RAM {ram}GB | {memori}GB | Rating {rating} | Baterai {baterai}mAh | Kamera {kamera}MP")

# ================= MENU 2: DATA & GRAFIK =================
elif menu == "Data & Grafik":
    st.subheader(f"Dataset Lengkap (Total {len(df)} Data)")
    st.write(f"Total HP: **{len(df)}** | Total Merek: **{df['merek'].nunique()}**")
    
    # TAMPILIN SEMUA 
    st.dataframe(df, use_container_width=True)

    st.subheader("Harga Rata-rata per Merek ")
    st.write("Grafik ini memang cuma 6 batang, karena 1 batang = 1 merek, bukan 1 HP.")
    moel = df.groupby('merek')['harga'].mean().reset_index()
    moel = moel.rename(columns={'harga': 'harga_rp'})
    moel = moel.sort_values('harga_rp')
    st.bar_chart(moel.set_index('merek'))

    st.subheader("Harga vs RAM")
    st.line_chart(df.groupby('ram_gb')['harga'].mean())

    st.subheader("Korelasi Antar Fitur")
    st.dataframe(df.select_dtypes(include='number').corr(numeric_only=True).round(2))
# ================= MENU 3: TENTANG =================
else:
    st.subheader("Tentang Sistem")
    st.write("""
    **Judul:** Sistem Estimasi Harga HP Berdasarkan Merek, RAM, Memori, Rating, dan Baterai Menggunakan Algoritma Linear Regression Berbasis Web

    **Dataset:** Kaggle - 2025 All Mobiles Dataset (984 data mentah -> 828 data bersih setelah cleaning)

    **Metode:** Linear Regression

    **Fitur Input:**
    - Merek
    - RAM (GB)
    - Memori / ROM (GB)
    - Rating
    - Baterai (mAh)
    - Kamera Belakang (MP)

    **Tools:** Python, Streamlit, Scikit-Learn, Pandas, Seaborn

    **Cara Kerja:**
    1. User input spesifikasi HP
    2. Model Linear Regression memprediksi harga berdasarkan pola dari data training
    3. Hasil ditampilkan dalam Rupiah (IDR)
    """)
    st.write(f"**Performa Model:** MAE = Rp {mae:,.0f}, R2 = {r2:.4f}")