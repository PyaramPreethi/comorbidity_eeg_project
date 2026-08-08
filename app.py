import os
import joblib
import numpy as np
import streamlit as st

from scipy.signal import butter, filtfilt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EEG Comorbidity Classifier",
    page_icon="🧠",
    layout="centered"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "Results",
    "Comorbidity",
    "best_comorbidity_model.pkl"
)


# ============================================================
# PARAMETERS
# ============================================================

FS = 173.61

LOWCUT = 0.5
HIGHCUT = 40

SEGMENT_SIZE = 512
OVERLAP = 0.5


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "Healthy",
    1: "Epilepsy",
    2: "Depression",
    3: "Synthetic Comorbidity"
}


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "Trained model not found:\n"
            + MODEL_PATH
        )

    # The trained RandomForestClassifier was saved with joblib.
    # Use joblib.load() instead of pickle.load().
    model = joblib.load(MODEL_PATH)

    return model


# ============================================================
# SIGNAL VALIDATION
# ============================================================

def validate_signal(signal):

    if signal is None:
        return False

    if len(signal) == 0:
        return False

    if np.isnan(signal).any():
        return False

    if np.isinf(signal).any():
        return False

    return True


# ============================================================
# REMOVE DC OFFSET
# ============================================================

def remove_dc(signal):

    return signal - np.mean(signal)


# ============================================================
# BANDPASS FILTER
# ============================================================

def bandpass_filter(
    signal,
    lowcut=LOWCUT,
    highcut=HIGHCUT,
    fs=FS,
    order=5
):

    nyquist = fs * 0.5

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(
        order,
        [low, high],
        btype="band"
    )

    return filtfilt(
        b,
        a,
        signal
    )


# ============================================================
# ARTIFACT SUPPRESSION
# ============================================================

def remove_artifacts(signal):

    threshold = 5 * np.std(signal)

    return np.clip(
        signal,
        -threshold,
        threshold
    )


# ============================================================
# NORMALIZATION
# ============================================================

def normalize(signal):

    return (
        signal - np.mean(signal)
    ) / (
        np.std(signal) + 1e-8
    )


# ============================================================
# SEGMENTATION
# ============================================================

def segment_signal(
    signal,
    segment_size=SEGMENT_SIZE,
    overlap=OVERLAP
):

    step = int(
        segment_size * (1 - overlap)
    )

    segments = []

    for start in range(
        0,
        len(signal) - segment_size + 1,
        step
    ):

        segment = signal[
            start:start + segment_size
        ]

        if len(segment) == segment_size:

            segments.append(
                segment
            )

    return segments


# ============================================================
# HAMMING WINDOW
# ============================================================

def apply_hamming(segment):

    return (
        segment *
        np.hamming(len(segment))
    )


# ============================================================
# FFT FEATURE EXTRACTION
# ============================================================

def extract_fft(segment):

    fft_values = np.fft.rfft(
        segment
    )

    return np.abs(
        fft_values
    )


# ============================================================
# READ TXT / CSV / NPY
# ============================================================

def load_signal_from_file(
    uploaded_file
):

    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):

        data = np.loadtxt(
            uploaded_file
        )

        return np.squeeze(data)

    elif filename.endswith(".csv"):

        data = np.loadtxt(
            uploaded_file,
            delimiter=","
        )

        return np.squeeze(data)

    elif filename.endswith(".npy"):

        data = np.load(
            uploaded_file
        )

        return np.squeeze(data)

    else:

        raise ValueError(
            "Please upload a .txt, .csv or .npy EEG file."
        )


# ============================================================
# PREPROCESS EEG
# ============================================================

def preprocess_signal(signal):

    signal = np.asarray(
        signal,
        dtype=float
    ).squeeze()

    if signal.ndim != 1:

        raise ValueError(
            "The uploaded EEG must contain a "
            "single 1-D signal."
        )

    if not validate_signal(signal):

        raise ValueError(
            "EEG signal contains invalid values."
        )

    # --------------------------------------------------------
    # REMOVE DC OFFSET
    # --------------------------------------------------------

    signal = remove_dc(
        signal
    )

    # --------------------------------------------------------
    # BANDPASS
    # --------------------------------------------------------

    signal = bandpass_filter(
        signal
    )

    # --------------------------------------------------------
    # ARTIFACT SUPPRESSION
    # --------------------------------------------------------

    signal = remove_artifacts(
        signal
    )

    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    signal = normalize(
        signal
    )

    # --------------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------------

    segments = segment_signal(
        signal
    )

    if len(segments) == 0:

        raise ValueError(
            "The uploaded EEG is too short. "
            "At least 512 samples are required."
        )

    # --------------------------------------------------------
    # FFT FEATURES
    # --------------------------------------------------------

    features = []

    for segment in segments:

        windowed_segment = (
            apply_hamming(
                segment
            )
        )

        fft_features = (
            extract_fft(
                windowed_segment
            )
        )

        features.append(
            fft_features
        )

    return np.asarray(
        features
    )


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(
    "🧠 EEG-Based Epilepsy, Depression & Comorbidity Classifier"
)

st.write(
    """
This research prototype uses a trained Random Forest model to classify
EEG signals into four experimental classes.
"""
)


# ============================================================
# INFORMATION
# ============================================================

st.info(
    """
Classes:

• Healthy  
• Epilepsy  
• Depression  
• Synthetic Epilepsy + Depression Comorbidity
"""
)


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload EEG Signal",
    type=[
        "txt",
        "csv",
        "npy"
    ]
)


# ============================================================
# PREDICTION
# ============================================================

if uploaded_file is not None:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    if st.button(
        "🔍 Predict EEG Class",
        type="primary"
    ):

        try:

            # ------------------------------------------------
            # LOAD
            # ------------------------------------------------

            signal = load_signal_from_file(
                uploaded_file
            )

            st.write(
                f"Input samples: {len(signal)}"
            )

            # ------------------------------------------------
            # PREPROCESS
            # ------------------------------------------------

            with st.spinner(
                "Preprocessing EEG signal..."
            ):

                features = preprocess_signal(
                    signal
                )

            st.write(
                f"Generated segments: {features.shape[0]}"
            )

            st.write(
                f"Features per segment: {features.shape[1]}"
            )

            # ------------------------------------------------
            # LOAD MODEL
            # ------------------------------------------------

            model = load_model()

            # ------------------------------------------------
            # MODEL COMPATIBILITY CHECK
            # ------------------------------------------------

            if not hasattr(model, "predict"):
                raise TypeError(
                    "The loaded model does not provide a predict() method."
                )

            if features.shape[1] != getattr(model, "n_features_in_", features.shape[1]):
                raise ValueError(
                    f"Feature mismatch: the app generated {features.shape[1]} "
                    f"features per segment, but the trained model expects "
                    f"{model.n_features_in_}."
                )

            # ------------------------------------------------
            # PREDICT
            # ------------------------------------------------

            predictions = model.predict(
                features
            )

            probabilities = (
                model.predict_proba(
                    features
                )
            )

            # ------------------------------------------------
            # FINAL PREDICTION
            # ------------------------------------------------

            # Majority vote across EEG segments

            counts = np.bincount(
                predictions.astype(int),
                minlength=4
            )

            final_class = int(
                np.argmax(counts)
            )

            final_name = CLASS_NAMES[
                final_class
            ]

            # Average probability

            mean_probabilities = (
                probabilities.mean(
                    axis=0
                )
            )

            confidence = (
                mean_probabilities[
                    final_class
                ] * 100
            )

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            st.subheader(
                "Prediction Result"
            )

            if final_class == 0:

                st.success(
                    f"Prediction: {final_name}"
                )

            elif final_class == 1:

                st.warning(
                    f"Prediction: {final_name}"
                )

            elif final_class == 2:

                st.warning(
                    f"Prediction: {final_name}"
                )

            else:

                st.warning(
                    f"Prediction: {final_name}"
                )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            # ------------------------------------------------
            # PROBABILITIES
            # ------------------------------------------------

            st.subheader(
                "Class Probabilities"
            )

            for class_id in range(4):

                probability = (
                    mean_probabilities[
                        class_id
                    ] * 100
                )

                st.write(
                    f"{CLASS_NAMES[class_id]}: "
                    f"{probability:.2f}%"
                )

                st.progress(
                    float(
                        mean_probabilities[
                            class_id
                        ]
                    )
                )

            # ------------------------------------------------
            # SEGMENT DISTRIBUTION
            # ------------------------------------------------

            st.subheader(
                "Segment-Level Prediction"
            )

            for class_id in range(4):

                st.write(
                    f"{CLASS_NAMES[class_id]}: "
                    f"{counts[class_id]} segments"
                )

            # ------------------------------------------------
            # WARNING
            # ------------------------------------------------

            st.warning(
                """
                Research prototype only.

                The Synthetic Comorbidity class represents
                simulated epilepsy + depression EEG data and
                does not represent clinically confirmed
                comorbidity.

                This system must not be used as a medical
                diagnostic tool.
                """
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )