import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from dotenv import load_dotenv
import os
import requests

# ==============================
# LOAD ENV VARIABLES
# ==============================
load_dotenv()
LLM_API_KEY = os.getenv('LLM_API_KEY')

# ==============================
# COMPATIBILITY FUNCTION
# ==============================
def compute_compatibility_score(vata, pitta, kapha, sleep_duration, bed_time, wake_time, screen_time):
    scores = [vata, pitta, kapha]
    dominant_idx = np.argmax(scores)

    if dominant_idx == 0:  # Vata
        ideal_dur = 8
        ideal_bed = 22
        ideal_wake = 6
    elif dominant_idx == 1:  # Pitta
        ideal_dur = 7
        ideal_bed = 22
        ideal_wake = 6
    else:  # Kapha
        ideal_dur = 6
        ideal_bed = 21
        ideal_wake = 5

    score = 10 \
        - abs(sleep_duration - ideal_dur) * 0.5 \
        - abs(bed_time - ideal_bed) * 0.3 \
        - abs(wake_time - ideal_wake) * 0.3 \
        - screen_time * 0.2

    score += np.random.normal(0, 0.5)
    return np.clip(score, 0, 10)

# ==============================
# DATA GENERATION
# ==============================
np.random.seed(42)
n_records = 500

data = []
for _ in range(n_records):
    vata = np.random.uniform(1, 10)
    pitta = np.random.uniform(1, 10)
    kapha = np.random.uniform(1, 10)
    sleep_duration = np.random.uniform(4, 12)
    bed_time = np.random.uniform(20, 24)
    wake_time = np.random.uniform(4, 12)
    screen_time = np.random.uniform(0, 4)

    score = compute_compatibility_score(
        vata, pitta, kapha,
        sleep_duration, bed_time,
        wake_time, screen_time
    )

    data.append({
        'vata_score': vata,
        'pitta_score': pitta,
        'kapha_score': kapha,
        'sleep_duration': sleep_duration,
        'bed_time': bed_time,
        'wake_time': wake_time,
        'screen_time': screen_time,
        'compatibility_score': score
    })

df = pd.DataFrame(data)

# ==============================
# PREPROCESSING
# ==============================
def get_dominant_prakriti(row):
    scores = [row['vata_score'], row['pitta_score'], row['kapha_score']]
    types = ['Vata', 'Pitta', 'Kapha']
    return types[np.argmax(scores)]

df['dominant_prakriti'] = df.apply(get_dominant_prakriti, axis=1)

le = LabelEncoder()
df['dominant_prakriti_encoded'] = le.fit_transform(df['dominant_prakriti'])

features = [
    'vata_score', 'pitta_score', 'kapha_score',
    'sleep_duration', 'bed_time', 'wake_time',
    'screen_time', 'dominant_prakriti_encoded'
]

X = df[features]
y = df['compatibility_score']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================
# MODEL TRAINING
# ==============================
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_scaled, y)

kmeans = KMeans(n_clusters=2, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

# ==============================
# LLM FUNCTION
# ==============================
def get_llm_recommendation(cluster, score, api_key):
    prompt = f"""
    Based on Ayurvedic principles, a user has a sleep-productivity compatibility score of {score:.2f}
    and belongs to cluster {cluster} (0 = Aligned, 1 = Mismatched).
    Provide a personalized Ayurvedic sleep recommendation.
    """

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

    headers = {"Content-Type": "application/json"}

    data = {
        "contents": [{"parts": [{"text": prompt}]}]
    }

    try:
        response = requests.post(url, headers=headers, json=data)
        if response.status_code == 200:
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"LLM Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"LLM Error: {str(e)}"

# ==============================
# STREAMLIT UI
# ==============================
st.set_page_config(page_title="Ayurvedic Sleep AI", layout="centered")

st.title("🧘 Ayurvedic Sleep Compatibility AI")
st.markdown("Get your **sleep-health score + AI recommendation**")

st.subheader("Enter Your Details")

vata = st.slider("Vata Score", 1.0, 10.0, 5.0)
pitta = st.slider("Pitta Score", 1.0, 10.0, 5.0)
kapha = st.slider("Kapha Score", 1.0, 10.0, 5.0)

sleep_duration = st.slider("Sleep Duration (hours)", 4.0, 12.0, 7.0)
bed_time = st.slider("Bed Time (24h format)", 20.0, 24.0, 22.0)
wake_time = st.slider("Wake Time (24h format)", 4.0, 12.0, 6.0)
screen_time = st.slider("Screen Time before bed (hours)", 0.0, 4.0, 1.0)

if st.button("🔍 Analyze"):

    user_data = pd.DataFrame([{
        'vata_score': vata,
        'pitta_score': pitta,
        'kapha_score': kapha,
        'sleep_duration': sleep_duration,
        'bed_time': bed_time,
        'wake_time': wake_time,
        'screen_time': screen_time
    }])

    user_data['dominant_prakriti'] = user_data.apply(get_dominant_prakriti, axis=1)
    user_data['dominant_prakriti_encoded'] = le.transform(user_data['dominant_prakriti'])

    user_X = user_data[features]
    user_scaled = scaler.transform(user_X)

    predicted_score = rf_model.predict(user_scaled)[0]
    predicted_cluster = kmeans.predict(user_scaled)[0]

    st.success(f"✨ Compatibility Score: {predicted_score:.2f}/10")

    if predicted_cluster == 0:
        st.info("🟢 Cluster: Aligned Lifestyle")
    else:
        st.warning("🔴 Cluster: Mismatched Lifestyle")

    if LLM_API_KEY:
        with st.spinner("Generating AI Recommendation..."):
            recommendation = get_llm_recommendation(predicted_cluster, predicted_score, LLM_API_KEY)
            st.subheader("📜 Ayurvedic Recommendation")
            st.write(recommendation)
    else:
        st.error("⚠️ Add your LLM_API_KEY in .env file to get AI recommendations")
