from __future__ import annotations

from html import escape
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
from typing import TypedDict

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("Adam", "RMSprop", "Nadam")
MODEL_FILES = {
    "Adam": "adam_model.keras",
    "RMSprop": "rmsprop_model.keras",
    "Nadam": "nadam_model.keras",
}
CLASS_NAMES = (
    "ba", "ca", "da", "dha", "ga",
    "ha", "ja", "ka", "la", "ma",
    "na", "nga", "nya", "pa", "ra",
    "sa", "ta", "tha", "wa", "ya",
)
IMAGE_SIZE = (224, 224)
SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG", "PNG"})
ENABLE_LEGACY_MODEL_FALLBACK = False


class ModelNotFoundError(FileNotFoundError):
    """Raised when the selected optimizer's model artifact is unavailable."""


class ModelLoadingError(RuntimeError):
    """Raised when a model artifact cannot be loaded."""


class PredictionError(RuntimeError):
    """Raised when prediction fails or returns invalid output."""


class UnsupportedImageFormatError(ValueError):
    """Raised when an uploaded file is not a supported image format."""


class PredictionResult(TypedDict):
    character: str
    model: str
    softmax_score: float


def model_search_directories() -> tuple[Path, ...]:
    directories: list[Path] = []
    configured_directory = os.environ.get("JAVANESE_MODEL_DIR")
    if configured_directory:
        directories.append(Path(configured_directory).expanduser())

    directories.append(PROJECT_ROOT / "models")
    if ENABLE_LEGACY_MODEL_FALLBACK:
        directories.append(PROJECT_ROOT.parent / "TUBES" / "models")

    return tuple(dict.fromkeys(directory.resolve() for directory in directories))


def resolve_model_path(optimizer_name: str) -> Path:
    model_filename = MODEL_FILES.get(optimizer_name)
    if model_filename is None:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    for model_directory in model_search_directories():
        candidate = model_directory / model_filename
        if candidate.is_file():
            return candidate

    raise ModelNotFoundError(
        f"The {optimizer_name} model was not found. Configure "
        "JAVANESE_MODEL_DIR or place the model in the project's models folder."
    )


def metadata(name: str) -> dict:
    try:
        info = json.loads((PROJECT_ROOT / "models/active.json").read_text("utf8"))[name]
        if tuple(info["classes"]) != CLASS_NAMES or info["mode"] not in {
            "unit", "unit_pad", "mobile", "mobile_pad"
        }:
            raise ValueError
        return info
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Missing or invalid model metadata.") from error


def load_trained_model(optimizer_name: str) -> tf.keras.Model:
    model_path = resolve_model_path(optimizer_name)
    try:
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual != metadata(optimizer_name)["sha256"]:
            raise ValueError("Unexpected model version")
        return _load_version(model_path, actual)
    except (OSError, ValueError) as error:
        raise ModelLoadingError("Model verification failed.") from error


@st.cache_resource
def _load_version(model_path: Path, fingerprint: str) -> tf.keras.Model:
    try:
        return load_model(
            str(model_path),
            compile=False
        )

    except Exception as error:
        raise ModelLoadingError(
            f"The {optimizer_name} model could not be loaded. "
            "Check that the model file is valid and compatible "
            "with the installed TensorFlow version."
        ) from error


def preprocess_image(file_bytes: bytes, optimizer: str) -> tuple[Image.Image, np.ndarray, str]:
    if not file_bytes:
        raise ValueError("The uploaded image file is empty.")

    try:
        with Image.open(BytesIO(file_bytes)) as uploaded_image:
            image_format = uploaded_image.format
            if image_format not in SUPPORTED_IMAGE_FORMATS:
                raise UnsupportedImageFormatError

            rgb = uploaded_image.convert("RGB")
            resized_image = (
                ImageOps.pad(rgb, IMAGE_SIZE, color=rgb.getpixel((0, 0)))
                if metadata(optimizer)["mode"].endswith("_pad")
                else rgb.resize(IMAGE_SIZE)
            )
            resized_image.load()
            preview = uploaded_image.convert("RGB").copy()
    except UnsupportedImageFormatError as error:
        raise ValueError("Unsupported image format. Upload a JPG, JPEG, or PNG file.") from error
    except ValueError:
        raise ValueError("This file is damaged or is not a valid image.") from None
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("This file is damaged or is not a valid image.") from error

    image_array = np.asarray(resized_image, dtype=np.float32)
    if not metadata(optimizer)["embedded"]:
        image_array /= 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return preview, image_array, image_format


def predict_character(
    model: tf.keras.Model,
    image_array: np.ndarray,
    optimizer_name: str,
) -> PredictionResult:
    try:
        model_output = np.asarray(model.predict(image_array, verbose=0))
    except Exception as error:
        raise PredictionError(
            "Prediction could not be completed. Please try again or select another model."
        ) from error

    expected_shape = (1, len(CLASS_NAMES))
    if model_output.shape != expected_shape:
        raise PredictionError(
            f"The selected model returned {model_output.shape}; "
            f"the expected output has {len(CLASS_NAMES)} classes."
        )

    try:
        probabilities = np.asarray(model_output, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise PredictionError(
            "The selected model returned invalid prediction values."
        ) from error

    if not np.isfinite(probabilities).all():
        raise PredictionError(
            "The selected model returned invalid prediction values."
        )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise PredictionError(
            "Prediction scores must be between 0 and 1."
        )

    if not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5, rtol=0
    ):
        raise PredictionError(
            "The selected model returned an invalid softmax distribution."
        )

    predicted_index = int(np.argmax(probabilities[0]))
    return {
        "character": CLASS_NAMES[predicted_index],
        "model": optimizer_name,
        "softmax_score": float(probabilities[0, predicted_index]),
    }

def render_result(result: PredictionResult) -> None:
    st.markdown(
        f"""
        <section class="result-card">
          <div class="result-eyebrow">PREDICTION RESULT</div>
          <div class="result-character">{result["character"]}</div>
          <div class="result-label">Predicted character</div>
          <div class="result-details">
            <div><span>Selected model</span><strong>{result["model"]}</strong></div>
            <div><span>Softmax score</span><strong>{result["softmax_score"]:.2%}</strong></div>
          </div>
          <div class="result-note">
            Softmax score is an uncalibrated model score, not a probability guarantee.
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_additional_information() -> None:
    st.markdown(
        """
        <section class="info-grid">
          <div class="info-card"><span>MODEL ARCHITECTURE</span><strong>MobileNetV2 CNN</strong></div>
          <div class="info-card"><span>LEARNING APPROACH</span><strong>Transfer Learning</strong></div>
          <div class="info-card"><span>NUMBER OF CLASSES</span><strong>20 characters</strong></div>
          <div class="info-card"><span>AVAILABLE OPTIMIZERS</span><strong>Adam · RMSprop · Nadam</strong></div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Javanese Character Recognition",
        page_icon="J",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None

    if "prediction_signature" not in st.session_state:
        st.session_state.prediction_signature = None

    stylesheet = (PROJECT_ROOT / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)
    st.markdown(
        """
        <header class="hero">
          <div class="hero-copy">
            <div class="hero-kicker">COMPUTER VISION · DEEP LEARNING</div>
            <h1>JAVANESE CHARACTER<br />RECOGNITION</h1>
            <p class="hero-subtitle">Recognizing Javanese Script Through Deep Learning</p>
            <p class="hero-description">
              An interactive computer vision application that recognizes 20 Javanese
              character classes using MobileNetV2 and transfer learning.
            </p>
          </div>
          <div class="hero-motif" aria-hidden="true">
            <div class="motif-diamond"><span></span></div>
            <div class="motif-caption">AKSARA<br />JAWA</div>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">01 <span>Choose a model</span></div>', unsafe_allow_html=True)
    st.caption(
        "Each optimizer uses its validation-selected configuration."
    )
    optimizer_name = st.radio(
        "Available trained models",
        MODEL_NAMES,
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown('<div class="section-heading">02 <span>Upload a character</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-help">Upload one clear image of a Javanese character. '
        'Supported formats: JPG, JPEG, and PNG.</p>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=("jpg", "jpeg", "png"),
        help="For best results, use a single character with a clear, uncluttered background.",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.session_state.prediction_result = None
        st.session_state.prediction_signature = None
    else:
        try:
            preview, image_array, image_format = preprocess_image(uploaded_file.getvalue(), optimizer_name)
        except ValueError as error:
            st.session_state.prediction_result = None
            st.session_state.prediction_signature = None
            st.error(str(error))
        else:
            current_signature = (
                optimizer_name,
                metadata(optimizer_name)["sha256"],
                hashlib.sha256(uploaded_file.getvalue()).hexdigest(),
            )
            if st.session_state.prediction_signature != current_signature:
                st.session_state.prediction_result = None
                st.session_state.prediction_signature = current_signature

            st.markdown('<div class="section-heading">03 <span>Review image</span></div>', unsafe_allow_html=True)
            file_name = escape(uploaded_file.name)
            preview_column, detail_column = st.columns([1.25, 1], gap="large")
            with preview_column:
                st.image(preview, width="stretch")
            with detail_column:
                st.markdown(
                    f"""
                    <div class="file-details">
                      <div class="detail-label">FILE NAME</div>
                      <div class="detail-value">{file_name}</div>
                      <div class="detail-label">IMAGE FORMAT</div>
                      <div class="detail-value">{image_format}</div>
                      <div class="detail-label">MODEL INPUT</div>
                      <div class="detail-value">224 × 224 · RGB</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                predict_clicked = st.button(
                    "Predict Character",
                    type="primary",
                    width="stretch",
                )
                if predict_clicked:
                    st.session_state.prediction_result = None
                    try:
                        with st.spinner(
                            "Loading model and recognizing the character..."
                        ):
                            selected_model = load_trained_model(optimizer_name)
                            st.session_state.prediction_result = predict_character(
                                selected_model,
                                image_array,
                                optimizer_name,
                            )
                    except ModelNotFoundError:
                        st.error(
                            "The selected model is unavailable. Set JAVANESE_MODEL_DIR "
                            "or add the model file to the project's models folder."
                        )
                    except ModelLoadingError:
                        st.error(
                            "The selected model could not be loaded. Check the model file "
                            "and TensorFlow compatibility."
                        )
                    except PredictionError as error:
                        st.error(str(error))

                if st.session_state.prediction_result is not None:
                    st.markdown(
                        '<div class="section-heading">04 '
                        '<span>Recognition result</span></div>',
                        unsafe_allow_html=True,
                    )
                    render_result(st.session_state.prediction_result)

    st.markdown(
        '<div class="section-heading">About this model</div>',
        unsafe_allow_html=True,
    )
    render_additional_information()

    st.markdown(
        '<div class="app-footer">A focused tool for exploring Javanese script through computer vision.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
