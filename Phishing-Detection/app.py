import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import os
os.environ["USE_TF"] = "0"
from sentence_transformers import SentenceTransformer
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------------------------------------------------
# Paths and model configuration
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

BINARY_MODEL_PATH = MODEL_DIR / "binary_model.keras"
SECTOR_MODEL_PATH = MODEL_DIR / "sector_model.keras"
BINARY_SCALER_PATH = MODEL_DIR / "binary_scaler.joblib"
SECTOR_SCALER_PATH = MODEL_DIR / "sector_scaler.joblib"

TEXT_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
IMAGE_SIZE = (128, 128)

SECTOR_NAMES = {
    0: "Banking / Financial",
    1: "Social Media",
    2: "E-commerce",
    3: "Other Phishing",
}

# This is the selective-classification threshold used in Notebook 05.
# It is NOT an OOD detector and must be validated before making OOD claims.
SECTOR_CONFIDENCE_THRESHOLD = 0.85


st.set_page_config(
    page_title="Multimodal Phishing Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Multimodal Phishing Website Detection")
st.write(
    "Submit a website URL, its text content, a screenshot, "
    "or any combination of these inputs."
)

st.info(
    "For the most meaningful multimodal result, provide inputs from the same website. "
    "This initial deployment uses the trained classifiers and their training-time "
    "feature extractors. Unsupported-input/OOD rejection is not yet implemented."
)


@st.cache_resource
def load_models():
    required = [
        BINARY_MODEL_PATH,
        SECTOR_MODEL_PATH,
        BINARY_SCALER_PATH,
        SECTOR_SCALER_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing deployment files:\n" + "\n".join(missing)
        )

    binary_model = tf.keras.models.load_model(
        BINARY_MODEL_PATH, compile=False
    )
    sector_model = tf.keras.models.load_model(
        SECTOR_MODEL_PATH, compile=False
    )
    binary_scaler = joblib.load(BINARY_SCALER_PATH)
    sector_scaler = joblib.load(SECTOR_SCALER_PATH)

    # Verify the exact four-input architecture used in Notebook 05.
    expected = {"url": 5, "text": 768, "image": 2048, "mask": 3}
    for label, model in [
        ("Binary", binary_model),
        ("Sector", sector_model),
    ]:
        actual = {
            tensor.name.split(":")[0].split("/")[-1]: int(tensor.shape[-1])
            for tensor in model.inputs
        }
        if actual != expected:
            raise ValueError(
                f"{label} model input mismatch. Expected {expected}, got {actual}"
            )

    return (
        binary_model,
        sector_model,
        binary_scaler,
        sector_scaler,
    )


@st.cache_resource
def load_text_encoder():
    encoder = SentenceTransformer(TEXT_MODEL_NAME)
    encoder.max_seq_length = 128
    return encoder


@st.cache_resource
def load_image_encoder():
    model = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(128, 128, 3),
    )
    model.trainable = False
    return model


def extract_url_features(url: str) -> np.ndarray:
    """Notebook 04/05 URL feature order: length, digits, dots, slashes, https."""
    return np.array(
        [[
            len(url),
            sum(ch.isdigit() for ch in url),
            url.count("."),
            url.count("/"),
            int(url.lower().startswith("https://")),
        ]],
        dtype=np.float32,
    )


def build_features(url, website_text, uploaded_image, binary_scaler, sector_scaler):
    has_url = bool(url and url.strip())
    has_text = bool(website_text and website_text.strip())
    has_image = uploaded_image is not None

    if not (has_url or has_text or has_image):
        raise ValueError("Provide at least one input.")

    # Notebook training order: [has_url, has_text, has_image].
    mask = np.array(
        [[int(has_url), int(has_text), int(has_image)]],
        dtype=np.float32,
    )

    # URL numerical features: scale only when URL modality is present.
    if has_url:
        url_features = extract_url_features(url.strip())
        url_features = binary_scaler.transform(url_features).astype(np.float32)
    else:
        url_features = np.zeros((1, 5), dtype=np.float32)

    # MPNet: normalized embeddings, max sequence length 128.
    if has_text:
        text_encoder = load_text_encoder()
        text_features = text_encoder.encode(
            [website_text.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    else:
        text_features = np.zeros((1, 768), dtype=np.float32)

    # ResNet50: RGB 128x128, preprocess_input, L2-normalized embeddings.
    if has_image:
        image_encoder = load_image_encoder()
        image = Image.open(uploaded_image).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32)[None, ...]
        image_features = image_encoder.predict(
            preprocess_input(image_array), verbose=0
        ).astype(np.float32)
        image_features = image_features / np.maximum(
            np.linalg.norm(image_features, axis=1, keepdims=True), 1e-8
        )
    else:
        image_features = np.zeros((1, 2048), dtype=np.float32)

    return {
        "url": url_features,
        "text": text_features,
        "image": image_features,
        "mask": mask,
    }


def predict(model, features):
    output = model.predict(features, verbose=0)
    return np.asarray(output)[0]


# ---------------------------------------------------------
# User interface
# ---------------------------------------------------------
left, right = st.columns(2)

with left:
    url_input = st.text_input(
        "Website URL",
        placeholder="https://example.com",
        help="Enter the URL of the website you want to analyze.",
    )
    text_input = st.text_area(
        "Website text / page content",
        height=180,
        placeholder="Paste the website's visible text or page content here...",
    )

with right:
    image_input = st.file_uploader(
        "Website screenshot",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a screenshot of the same website.",
    )
    if image_input is not None:
        st.image(image_input, caption="Uploaded screenshot", use_container_width=True)

analyze = st.button("Analyze Website", type="primary", use_container_width=True)

if analyze:
    if not (
        (url_input and url_input.strip())
        or (text_input and text_input.strip())
        or image_input is not None
    ):
        st.warning("Please provide at least one input.")
        st.stop()

    # Basic URL syntax check only. This does not establish that a URL is safe or real.
    if url_input.strip() and not re.match(r"^https?://", url_input.strip(), re.I):
        st.warning("URL should start with http:// or https://. You can still analyze text or image separately.")
        st.stop()

    try:
        with st.spinner("Loading models and extracting features..."):
            (
                binary_model,
                sector_model,
                binary_scaler,
                sector_scaler,
            ) = load_models()

            features = build_features(
                url_input,
                text_input,
                image_input,
                binary_scaler,
                sector_scaler,
            )

        with st.spinner("Running binary classification..."):
            binary_prob = predict(binary_model, features)
            binary_class = int(np.argmax(binary_prob))
            binary_confidence = float(np.max(binary_prob))

        st.divider()
        st.subheader("Binary classification")

        if binary_class == 0:
            st.success("Prediction: Legitimate")
        else:
            st.error("Prediction: Phishing")

        st.metric("Binary model confidence", f"{binary_confidence:.1%}")

        with st.expander("Binary class probabilities"):
            st.write({
                "Legitimate (0)": round(float(binary_prob[0]), 4),
                "Phishing (1)": round(float(binary_prob[1]), 4),
            })

        if binary_class == 1:
            with st.spinner("Running phishing sector classification..."):
                # Sector scaler is the scaler saved alongside the selected sector model.
                # It is applied to the URL branch only, matching Notebook 05.
                # If URL is absent, the URL branch remains zeros.
                sector_features = dict(features)
                if features["mask"][0, 0] == 1:
                    raw_url = extract_url_features(url_input.strip())
                    sector_features["url"] = sector_scaler.transform(
                        raw_url
                    ).astype(np.float32)

                sector_prob = predict(sector_model, sector_features)
                sector_class = int(np.argmax(sector_prob))
                sector_confidence = float(np.max(sector_prob))

            st.subheader("Phishing sector")
            if sector_confidence >= SECTOR_CONFIDENCE_THRESHOLD:
                st.write(f"**Predicted sector:** {SECTOR_NAMES[sector_class]}")
            else:
                st.warning("Sector prediction: Uncertain")

            st.metric("Sector model confidence", f"{sector_confidence:.1%}")
            with st.expander("Sector class probabilities"):
                st.write({
                    SECTOR_NAMES[i]: round(float(sector_prob[i]), 4)
                    for i in range(4)
                })

        st.caption(
            "Research prototype: model confidence is not a guarantee. "
            "This app does not currently provide validated OOD detection, "
            "malware scanning, or a safety verdict for a website."
        )

    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
        st.exception(exc)

st.divider()
st.caption(
    "Model: masked gated-fusion ANN | Text encoder: MPNet | "
    "Image encoder: ImageNet ResNet50"
)
