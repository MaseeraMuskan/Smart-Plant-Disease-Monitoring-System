import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torchvision.models import resnet18
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Agri AI System", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
body {background-color: #0b132b;}
.title {font-size: 32px; font-weight: bold; color: #22c55e;}
.card {
    background: #1c2541;
    padding: 20px;
    border-radius: 15px;
    color: white;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.5);
}
.zone-green {color: #22c55e;}
.zone-yellow {color: #facc15;}
.zone-red {color: #ef4444;}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🛰 Smart Plant Disease Monitoring System</div>", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
dataset = datasets.ImageFolder("dataset/val")
classes = dataset.classes

# ---------------- LOAD MODEL ----------------
model = resnet18()
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("plant_model.pth", map_location="cpu"))
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# ---------------- HEALTH SCORE ----------------
def health_score(confidence, disease):
    if "healthy" in disease.lower():
        return 95
    else:
        return max(10, 100 - confidence)

# ---------------- SOLUTIONS ----------------
def get_solution(disease):
    disease = disease.lower()

    if "blight" in disease:
        return ["Use fungicide", "Remove infected leaves", "Avoid water on leaves"]
    elif "rust" in disease:
        return ["Apply sulfur spray", "Improve airflow"]
    elif "virus" in disease or "mosaic" in disease:
        return ["Remove infected plants", "Control insects"]
    elif "healthy" in disease:
        return ["No treatment needed"]
    else:
        return ["Consult agricultural expert"]

# ---------------- PREDICTION ----------------
def predict(img):
    img = transform(img).unsqueeze(0)
    output = model(img)

    probs = F.softmax(output, dim=1)
    top3_prob, top3_cat = torch.topk(probs, 3)

    result = classes[top3_cat[0][0]]
    plant, disease = result.split("___")
    disease = disease.replace("_", " ")

    confidence = top3_prob[0][0].item() * 100

    return plant, disease, confidence, top3_prob, top3_cat

# ---------------- SIDEBAR ----------------
st.sidebar.header("📤 Upload Leaf Image")
file = st.sidebar.file_uploader("Choose Image")

# ---------------- MAIN ----------------
if file:
    img = Image.open(file).convert("RGB")

    plant, disease, confidence, top3_prob, top3_cat = predict(img)

    col1, col2 = st.columns(2)

    # IMAGE
    with col1:
        st.image(img, width=350, caption="Leaf Image")

    # RESULT CARD
    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)

        if "healthy" in disease.lower():
            st.success(f"🌱 Plant: {plant}")
            st.success("✅ Healthy Leaf")
        else:
            st.success(f"🌱 Plant: {plant}")
            st.error(f"🦠 Disease: {disease}")

        st.info(f"📊 Confidence: {confidence:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- HEALTH INDEX ----------------
    score = health_score(confidence, disease)

    st.markdown("## 🌱 Vegetation Health Index")
    st.progress(int(score))
    st.write(f"Health Score: {score:.2f}%")

    # ---------------- ZONE ----------------
    st.markdown("## 🛰 Field Health Zone")

    if score > 75:
        st.markdown("<h3 class='zone-green'>🟢 Healthy Zone</h3>", unsafe_allow_html=True)
    elif score > 50:
        st.markdown("<h3 class='zone-yellow'>🟡 Moderate Zone</h3>", unsafe_allow_html=True)
    else:
        st.markdown("<h3 class='zone-red'>🔴 Critical Zone</h3>", unsafe_allow_html=True)

    # ---------------- GRAPH ----------------
    st.markdown("## 📊 Top Predictions")

    labels = []
    values = []

    for i in range(3):
        label = classes[top3_cat[0][i]]
        label = label.replace("___", " - ").replace("_", " ")

        # optional shorten long labels
        if len(label) > 25:
            label = label[:25] + "..."

        prob = top3_prob[0][i].item() * 100

        labels.append(label)
        values.append(prob)

    # 🎨 Colors
    colors = []
    for v in values:
        if v > 70:
            colors.append("#22c55e")
        elif v > 40:
            colors.append("#facc15")
        else:
            colors.append("#ef4444")

    # 🎞 Smooth Animation
    placeholder = st.empty()

    for step in range(1, 101, 5):
        fig, ax = plt.subplots(figsize=(8, 4))

        animated_vals = [v * step / 100 for v in values]

        ax.bar(range(len(labels)), animated_vals, color=colors)

        ax.set_ylabel("Confidence (%)", fontsize=10)
        ax.set_title("Top 3 Predictions", fontsize=12)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=0, fontsize=9)

        ax.tick_params(axis='y', labelsize=9)

        plt.tight_layout()

        placeholder.pyplot(fig)
        time.sleep(0.05)

    # ---------------- TEXT BELOW ----------------
    st.markdown("### 📋 Prediction Details")

    for i in range(3):
        st.write(f"{labels[i]} : {values[i]:.2f}%")

    # ---------------- SOLUTIONS ----------------
    st.markdown("## 💊 Recommended Actions")

    solutions = get_solution(disease)
    for sol in solutions:
        st.write(f"✔ {sol}")

else:
    st.info("👈 Upload a plant leaf image to start analysis")