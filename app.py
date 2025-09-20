import json, glob
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from src.process import preprocess_pil, preprocess_path

# تحميل النموذج وأسماء الفئات
model = tf.keras.models.load_model("model/cnn_model.h5")
try:
    with open("model/class_names.json") as f:
        class_names = json.load(f)
except Exception:
    class_names = ['airplane','automobile','bird','cat','deer',
                   'dog','frog','horse','ship','truck']

st.set_page_config(page_title="CIFAR-10 Classifier", layout="centered")
st.title("🧠 CNN Image Classifier (CIFAR-10)")
st.caption("ارفع صورة أو اختر واحدة من مجلد data/")

# --- خيار الرفع ---
uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])

# --- خيار الاختيار من data/ ---
col1, col2 = st.columns([1,1], gap="large")
with col1:
    st.subheader("اختر من data/")
    candidates = sorted(glob.glob("data/*.*"))
    choice = st.selectbox("Images in data/", ["-- none --"] + candidates)

img_for_show = None
x = None

if uploaded is not None:
    img_for_show = Image.open(uploaded).convert("RGB")
    x = preprocess_pil(img_for_show)
elif choice and choice != "-- none --":
    img_for_show = Image.open(choice).convert("RGB")
    x = preprocess_pil(img_for_show)

if img_for_show is not None:
    st.image(img_for_show, caption="Input image", use_container_width=True)
    preds = model.predict(x)
    idx = int(np.argmax(preds))
    prob = float(np.max(preds))

    st.markdown(f"### ✅ Prediction: **{class_names[idx]}**  \nConfidence: **{prob*100:.2f}%**")

    # Top-3
    top3_idx = np.argsort(preds[0])[-3:][::-1]
    st.write("Top-3:")
    for i in top3_idx:
        st.write(f"- {class_names[int(i)]}: {preds[0][i]*100:.2f}%")

st.divider()
st.subheader("📈 Training Curves")
st.image("model/accuracy.png", caption="Accuracy")
st.image("model/loss.png", caption="Loss")