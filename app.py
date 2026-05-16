import base64
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# =========================
# CONFIGURATION
# =========================
st.set_page_config(
    page_title="PFE Oriental",
    page_icon="🌾",
    layout="wide"
)

# =========================
# IMAGES
# =========================

def get_base64(file_path):
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

bg_img = get_base64("images/bg.jpeg")
sidebar_img = get_base64("images/sidebar.jpeg")

# =========================
# STYLE
# =========================

st.markdown(
    f"""
    <style>

    /* ===== Background principal ===== */
    .stApp {{

        background-image:
        linear-gradient(
            rgba(0,0,0,0.60),
            rgba(0,0,0,0.60)
        ),
        url("data:image/jpeg;base64,{bg_img}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    /* ===== Sidebar ===== */
    section[data-testid="stSidebar"] {{

        background-image:
        linear-gradient(
            rgba(0,0,0,0.77),
            rgba(0,0,0,0.77)
        ),
        url("data:image/jpeg;base64,{sidebar_img}");

        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}

    /* ===== Textes ===== */
    h1, h2, h3, h4, h5, h6,
    p, label, span {{

        color: white !important;
    }}

    /* ===== Main ===== */
    .main {{

        padding-top: 1rem;
    }}

    /* ===== Boutons ===== */
    .stButton button {{

        background-color: #22c55e;
        color: white;

        border-radius: 12px;

        border: none;

        font-weight: bold;
    }}

    .stButton button:hover {{

        background-color: #16a34a;
        color: white;
    }}

    </style>
    """,
    unsafe_allow_html=True
)
# =========================
# TITRE
# =========================
st.title("🌾 Prédiction des Rendements Agricoles")

st.markdown(
    "## Région de l'Oriental - Projet Fin d'Études IA"
)

# =========================
# CHARGEMENT DATASET
# =========================
df = pd.read_csv('../data/dataset_final_oriental.csv')

df = df.dropna(subset=['Yield_tons_per_hectare'])

# Nettoyage stations
df['Station'] = (
    df['Station']
    .astype(str)
    .str.split('/')
    .str[-1]
)

# =========================
# MODÈLE IA
# =========================
df_temp = df.copy()

le = LabelEncoder()

df_temp['Crop_encoded'] = le.fit_transform(
    df_temp['Crop']
)

X = df_temp[
    [
        'Rainfall_mm',
        'Temperature_C_mean',
        'Humidity_pct_mean',
        'Month',
        'Crop_encoded'
    ]
]

y = df_temp['Yield_tons_per_hectare']

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42
)

model.fit(X, y)

# =========================
# SIDEBAR
# =========================
with st.sidebar:

    st.header("Paramètres de Prédiction")

    rain = st.slider(
        "Pluie mensuelle (mm)",
        0,
        400,
        80
    )

    temp = st.slider(
        "Température moyenne (°C)",
        5.0,
        40.0,
        22.0
    )

    hum = st.slider(
        "Humidité moyenne (%)",
        10,
        100,
        65
    )

    month = st.slider(
        "Mois",
        1,
        12,
        3
    )

    crop = st.selectbox(
        "Type de Culture",
        ["Blé", "Olive", "Maïs", "Orge"]
    )

    predict_btn = st.button(
        "🌱 Prédire le Rendement",
        type="primary"
    )

# =========================
# STATISTIQUES
# =========================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""
        <div style="
            background-color:#111827;
            padding:20px;
            border-radius:12px;
        ">
            <h6 style="color:white;">Rendement Moyen</h6>
            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <h2 style="color:white;">
                    {df['Yield_tons_per_hectare'].mean():.2f} t/ha
                </h2>
                <h1>🌱</h1>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div style="
            background-color:#111827;
            padding:20px;
            border-radius:12px;
        ">
            <h6 style="color:white;">Pluie Moyenne</h6>
            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <h2 style="color:white;">
                    {df['Rainfall_mm'].mean():.1f} mm
                </h2>
                <h1>🌧️</h1>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div style="
            background-color:#111827;
            padding:20px;
            border-radius:12px;
        ">
            <h6 style="color:white;">Stations Agricoles</h6>
            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <h2 style="color:white;">
                    {df['Station'].nunique()}
                </h2>
                <h1>📍</h1>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================
# PRÉDICTION
# =========================
if predict_btn:

    crop_map = {
        "Blé": 0,
        "Olive": 1,
        "Maïs": 2,
        "Orge": 3
    }

    crop_enc = crop_map[crop]

    input_data = np.array(
        [[rain, temp, hum, month, crop_enc]]
    )

    pred = model.predict(input_data)[0]

    st.success(
        f"✅ Rendement estimé : {pred:.2f} tonnes/hectare"
    )

    if pred >= 5:
        st.info(
            "🌟 Excellent rendement attendu."
        )
# =========================
# VISUALISATIONS
# =========================
st.subheader("📊 Visualisation des Données")

id="j2t3qb"
# =========================
# GRAPHE PLUIE + TEMPÉRATURE
# =========================
col_graph1, col_graph2 = st.columns(2)

# ===== Graphique pluie =====
monthly_rain = df.groupby('Month')['Rainfall_mm'].mean()

fig1, ax1 = plt.subplots(figsize=(4, 2.5))

fig1.patch.set_alpha(0)
ax1.set_facecolor("none")

ax1.plot(
    monthly_rain.index,
    monthly_rain.values,
    marker='o',
    linewidth=2
)

ax1.set_title("Précipitations", color="white")
ax1.set_xlabel("Mois", color="white")
ax1.set_ylabel("mm", color="white")

ax1.tick_params(colors='white')

for spine in ax1.spines.values():
    spine.set_color("white")

with col_graph1:
    st.pyplot(fig1, use_container_width=False)

# ===== Graphique température =====
monthly_temp = df.groupby('Month')['Temperature_C_mean'].mean()

fig2, ax2 = plt.subplots(figsize=(4, 2.5))

fig2.patch.set_alpha(0)
ax2.set_facecolor("none")

ax2.plot(
    monthly_temp.index,
    monthly_temp.values,
    marker='o',
    linewidth=2
)

ax2.set_title("Températures", color="white")
ax2.set_xlabel("Mois", color="white")
ax2.set_ylabel("°C", color="white")

ax2.tick_params(colors='white')

for spine in ax2.spines.values():
    spine.set_color("white")

with col_graph2:
    st.pyplot(fig2, use_container_width=False)

# =========================
# LIGNE 2
# =========================
col3, col4 = st.columns(2)

# =========================
# RENDEMENT PAR CULTURE
# =========================
crop_yield = (
    df.groupby('Crop')['Yield_tons_per_hectare']
    .mean()
    .sort_values(ascending=False)
)

fig3, ax3 = plt.subplots(figsize=(4, 2.5))

fig3.patch.set_alpha(0)
ax3.set_facecolor("none")

ax3.bar(
    crop_yield.index,
    crop_yield.values,
    color="#4CAF50"
)

ax3.set_title("Rendement par Culture", color="white")
ax3.set_ylabel("t/ha", color="white")

ax3.tick_params(colors='white')

for spine in ax3.spines.values():
    spine.set_color("white")

with col3:
    st.pyplot(fig3, transparent=True)

# =========================
# PIE CHART
# =========================
crop_counts = df['Crop'].value_counts()

fig4, ax4 = plt.subplots(figsize=(4, 2.5))

fig4.patch.set_alpha(0)
ax4.set_facecolor("none")

ax4.pie(
    crop_counts.values,
    labels=crop_counts.index,
    autopct='%1.1f%%',
    textprops={'color': "white"}
)

ax4.set_title(
    "Répartition des Cultures",
    color="white"
)

with col4:
    st.pyplot(fig4, transparent=True)
# =========================
# STATIONS
# =========================
st.subheader("📍 Stations Disponibles")

stations = df['Station'].unique()

cols = st.columns(len(stations))

for i, station in enumerate(stations):

    cols[i].success(station)

# =========================
# FILTRE STATION
# =========================
st.subheader("🔎 Filtrer par Station")

selected_station = st.selectbox(
    "Choisir une station",
    stations
)

filtered_df = df[
    df['Station'] == selected_station
]

st.metric(
    "Nombre de données",
    len(filtered_df)
)

# =========================
# DATASET
# =========================
st.subheader("📁 Aperçu des Données")

st.dataframe(df)

# =========================
# FOOTER
# =========================
st.markdown("---")

st.markdown(
    """
    <center>
    <h4>Projet réalisé par : ZAYNEB MANIE</h4>
    <p>DUT Informatique Décisionnelle et Intelligence Artificielle</p>
    </center>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Poppins', sans-serif !important;
    }

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)