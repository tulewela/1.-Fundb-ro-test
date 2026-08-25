import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import pandas as pd
from datetime import datetime
import os

# Tensorflow/Keras Import abfangen (kompatibel mit tf-keras / keras3)
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    HAS_TF = True
except ImportError:
    HAS_TF = False

# ==========================================
# 1. PAGE CONFIG & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="KI-Fundbüro",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS für modernes Karten-Design & Metriken
st.markdown("""
<style>
    .main {
        padding-top: 1rem;
    }
    .stMetric {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .fund-card {
        background-color: rgba(128, 128, 128, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .fund-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.1);
    }
    .badge-returned {
        background-color: #ff4b4b;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .badge-available {
        background-color: #21c354;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. SESSION STATE INITIALISIERUNG
# ==========================================
if "items_db" not in st.session_state:
    # Dummy-Beispieldaten für den Erststart
    st.session_state.items_db = [
        {
            "id": 1,
            "title": "Schwarzes Portemonnaie",
            "category": "Geldbörse",
            "confidence": 94.5,
            "location": "Hauptbahnhof Gleis 3",
            "date": "2026-03-28",
            "description": "Leder-Geldbörse mit einigen Münzen.",
            "contact": "fundbuero-hbf@beispiel.de",
            "status": "Noch da",
            "image": None
        }
    ]

# ==========================================
# 3. KI-MODELL & BILDVERARBEITUNG
# ==========================================
@st.cache_resource
def load_keras_model():
    """Lädt das Teachable Machine Keras-Modell."""
    if not HAS_TF:
        return None
    model_path = "keras_model.h5"
    if os.path.exists(model_path):
        try:
            return load_model(model_path, compile=False)
        except Exception as e:
            st.error(f"Fehler beim Laden des Modells: {e}")
            return None
    return None

@st.cache_data
def load_labels():
    """Lädt die Klassendefinitionen aus labels.txt."""
    labels_path = "labels.txt"
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            # Entfernt Index-Präfixe falls vorhanden (z. B. "0 Schlüssel" -> "Schlüssel")
            return [line.strip().split(" ", 1)[-1] if " " in line.strip() else line.strip() for line in lines]
    return ["Schlüssel", "Smartphone", "Geldbörse", "Rucksack", "Sonstiges"]

def predict_image(image: Image.Image, model, labels):
    """Verarbeitet das Bild (224x224, Normalisierung) und führt die KI-Vorhersage aus."""
    # Bildressource für Teachable Machine aufbereiten
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image_resized)
    
    # Transformation zu RGB, falls PNG/RGBA
    if image_array.shape[-1] == 4:
        image_array = image_array[..., :3]
        
    # Normalisierung: (image / 127.5) - 1
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1.0
    
    # Batch-Dimension hinzufügen (1, 224, 224, 3)
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    if model is None:
        # Fallback-Dummy, falls kein Keras-Modell gefunden wurde
        return labels[0], 88.5, {l: (100.0 if i==0 else 0.0) for i, l in enumerate(labels)}

    prediction = model.predict(data)[0]
    best_index = np.argmax(prediction)
    confidence = float(prediction[best_index]) * 100
    
    all_scores = {labels[i]: float(prob) * 100 for i, prob in enumerate(prediction) if i < len(labels)}
    return labels[best_index], confidence, all_scores

model = load_keras_model()
labels = load_labels()

# ==========================================
# 4. SIDEBAR & KPI METRICS
# ==========================================
with st.sidebar:
    st.title("🔍 KI-Fundbüro")
    st.caption("Smartes Fundsachen-Management")
    st.divider()

    total_items = len(st.session_state.items_db)
    available_items = sum(1 for item in st.session_state.items_db if item["status"] == "Noch da")
    returned_items = sum(1 for item in st.session_state.items_db if item["status"] == "Dem Besitzer zurückgegeben")

    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Verfügbar", available_items)
    col_s2.metric("Zurückgegeben", returned_items)
    
    st.divider()
    
    # Status-Hinweis bzgl. KI-Modell
    if HAS_TF and model is not None:
        st.success("🤖 KI-Modell bereit (`keras_model.h5`)", icon="✅")
    else:
        st.warning("⚠️ `keras_model.h5` nicht gefunden. Simulierter KI-Modus aktiv.", icon="💡")

# ==========================================
# 5. HAUPT-NAVIGATION (TABS)
# ==========================================
st.title("📦 Digitales Fundbüro")
st.write("Verlorene Gegenstände mithilfe automatischer Bilderkennung schnell erfassen, finden und zuordnen.")

tab_report, tab_browse, tab_match = st.tabs([
    "➕ Fundstück melden", 
    "🔎 Fundbüro durchsuchen", 
    "⚡ Smart Match (Verloren)"
])

# ------------------------------------------
# TAB 1: FUNDSTÜCK MELDEN (KI)
# ------------------------------------------
with tab_report:
    st.subheader("Neues Fundstück aufnehmen")
    
    col_img_up, col_form = st.columns([1, 1], gap="large")
    
    uploaded_image = None
    
    with col_img_up:
        st.write("### 1. Foto aufnehmen / hochladen")
        input_method = st.radio("Quelle wählen:", ["📁 Datei-Upload", "📷 Kamera benutzen"], horizontal=True)
        
        if input_method == "📁 Datei-Upload":
            img_file = st.file_uploader("Bild auswählen", type=["jpg", "jpeg", "png"])
            if img_file:
                uploaded_image = Image.open(img_file).convert("RGB")
        else:
            cam_file = st.camera_input("Foto machen")
            if cam_file:
                uploaded_image = Image.open(cam_file).convert("RGB")

        if uploaded_image:
            st.image(uploaded_image, caption="Aufgenommenes Bild", use_container_width=True)
            
            # KI Vorhersage
            detected_cat, confidence, all_scores = predict_image(uploaded_image, model, labels)
            
            st.markdown(f"### KI-Ergebnis: **{detected_cat}**")
            st.progress(int(confidence) / 100)
            st.caption(f"Konfidenz: **{confidence:.1f}%**")

    with col_form:
        st.write("### 2. Fund-Metadaten eingeben")
        
        with st.form("report_form", clear_on_submit=True):
            # Vorausgewählte Kategorie aus der KI
            default_index = labels.index(detected_cat) if (uploaded_image and detected_cat in labels) else 0
            
            item_title = st.text_input("Bezeichnung / Titel*", value=f"{detected_cat}" if uploaded_image else "")
            category = st.selectbox("Kategorie (Automatisch/Anpassbar)*", options=labels, index=default_index)
            location = st.text_input("Fundort*", placeholder="z. B. Bibliothek, 2. Stock")
            found_date = st.date_input("Funddatum", value=datetime.today())
            contact = st.text_input("Kontakt E-Mail / Telefon*", placeholder="finder@beispiel.de")
            description = st.text_area("Zusätzliche Beschreibung", placeholder="Besondere Merkmale, Kratzer, Inhalt...")
            
            submit_btn = st.form_submit_button("➡️ Fundstück im System speichern", use_container_width=True)
            
            if submit_btn:
                if not item_title or not location or not contact:
                    st.error("Bitte fülle alle Pflichtfelder (*) aus.")
                else:
                    new_entry = {
                        "id": len(st.session_state.items_db) + 1,
                        "title": item_title,
                        "category": category,
                        "confidence": round(confidence, 1) if uploaded_image else 0.0,
                        "location": location,
                        "date": str(found_date),
                        "description": description,
                        "contact": contact,
                        "status": "Noch da",
                        "image": uploaded_image
                    }
                    st.session_state.items_db.append(new_entry)
                    st.balloons()
                    st.success(f"Fundstück **'{item_title}'** erfolgreich im Fundbüro eingetragen!")

# ------------------------------------------
# TAB 2: FUNDBÜRO DURCHSUCHEN
# ------------------------------------------
with tab_browse:
    st.subheader("Alle registrierten Fundstücke")
    
    # Such- und Filterleiste
    col_filter1, col_filter2, col_filter3 = st.columns([2, 2, 1])
    
    with col_filter1:
        search_query = st.text_input("🔍 Freitextsuche", placeholder="Name, Ort, Beschreibung...")
    with col_filter2:
        category_filter = st.selectbox("Kategorie-Filter", options=["Alle"] + labels)
    with col_filter3:
        status_filter = st.selectbox("Status-Filter", options=["Alle", "Noch da", "Dem Besitzer zurückgegeben"])

    # Filter-Logik
    filtered_items = st.session_state.items_db
    if search_query:
        query = search_query.lower()
        filtered_items = [
            i for i in filtered_items 
            if query in i["title"].lower() or query in i["location"].lower() or query in i["description"].lower()
        ]
    if category_filter != "Alle":
        filtered_items = [i for i in filtered_items if i["category"] == category_filter]
    if status_filter != "Alle":
        filtered_items = [i for i in filtered_items if i["status"] == status_filter]

    st.write(f"**{len(filtered_items)}** Gegenstände gefunden:")
    st.divider()

    # Grid-Darstellung in Karten (3 Spalten)
    if filtered_items:
        cols_per_row = 3
        for idx in range(0, len(filtered_items), cols_per_row):
            cols = st.columns(cols_per_row)
            for c_idx, item in enumerate(filtered_items[idx:idx+cols_per_row]):
                with cols[c_idx]:
                    st.markdown('<div class="fund-card">', unsafe_allow_html=True)
                    
                    if item["image"]:
                        st.image(item["image"], use_container_width=True)
                    else:
                        st.info("Kein Bild vorhanden")
                    
                    # Status Badge
                    badge_class = "badge-available" if item["status"] == "Noch da" else "badge-returned"
                    st.markdown(f'<span class="{badge_class}">{item["status"]}</span>', unsafe_allow_html=True)
                    
                    st.markdown(f"### {item['title']}")
                    st.write(f"🏷️ **Kategorie:** {item['category']}")
                    st.write(f"📍 **Ort:** {item['location']}")
                    st.write(f"📅 **Datum:** {item['date']}")
                    if item['confidence'] > 0:
                        st.caption(f"🤖 KI-Erkennungsrate: {item['confidence']}%")
                    
                    with st.expander("Details & Kontakt"):
                        st.write(f"**Beschreibung:** {item['description'] or 'Keine Angabe'}")
                        st.write(f"✉️ **Kontakt:** {item['contact']}")
                    
                    # Status verwalten
                    current_status_bool = item["status"] == "Dem Besitzer zurückgegeben"
                    new_status = st.checkbox(
                        "Dem Besitzer zurückgegeben", 
                        value=current_status_bool, 
                        key=f"status_chk_{item['id']}"
                    )
                    
                    # Status Update
                    item["status"] = "Dem Besitzer zurückgegeben" if new_status else "Noch da"
                    
                    st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Keine Fundstücke gefunden, die den Filterkriterien entsprechen.")

# ------------------------------------------
# TAB 3: SMART MATCH (SUCHER-MODUS)
# ------------------------------------------
with tab_match:
    st.subheader("⚡ Smart Match: Etwas verloren?")
    st.write("Lade ein Referenzfoto des verlorenen Gegenstands hoch. Die KI vergleicht die Kategorie mit unserer Datenbank.")
    
    col_m_up, col_m_res = st.columns([1, 1], gap="large")
    
    with col_m_up:
        lost_img_file = st.file_uploader("Foto des verlorenen Gegenstands hochladen", type=["jpg", "jpeg", "png"], key="lost_search")
        if lost_img_file:
            lost_image = Image.open(lost_img_file).convert("RGB")
            st.image(lost_image, caption="Verlorener Gegenstand", width=300)
            
            lost_cat, lost_conf, _ = predict_image(lost_image, model, labels)
            st.success(f"Analysierte Kategorie: **{lost_cat}** ({lost_conf:.1f}% Sicher)")

    with col_m_res:
        if lost_img_file:
            st.write("### 🔥 Mögliche Treffer in der Datenbank:")
            
            # Matches basierend auf der erkannten KI-Kategorie filtern
            matches = [
                item for item in st.session_state.items_db 
                if item["category"] == lost_cat and item["status"] == "Noch da"
            ]
            
            if matches:
                for match in matches:
                    with st.container():
                        st.markdown(f"#### 📍 {match['title']} (Gefunden am {match['date']})")
                        c1, c2 = st.columns([1, 2])
                        with c1:
                            if match["image"]:
                                st.image(match["image"], use_container_width=True)
                        with c2:
                            st.write(f"**Ort:** {match['location']}")
                            st.write(f"**Beschreibung:** {match['description']}")
                            st.write(f"✉️ **Kontakt:** {match['contact']}")
                        st.divider()
            else:
                st.warning(f"Leider wurde aktuell kein Gegenstand der Kategorie **'{lost_cat}'** als 'Noch da' gemeldet.")
        else:
            st.info("Bitte lade links ein Bild hoch, um die automatische Suche zu starten.")
