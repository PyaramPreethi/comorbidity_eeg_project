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
# 24-FEATURE EEG EXTRACTION
# ============================================================
# IMPORTANT:
# The deployed Random Forest was trained with 24 input features.
# The previous app used the complete rFFT of a 512-sample segment,
# which produces 257 features (512//2 + 1) and therefore could not
# be passed to the trained model.
#
# This function deliberately returns EXACTLY 24 values:
# 6 frequency bands x 4 spectral descriptors.
#
# The six bands are:
# delta, theta, alpha, beta, gamma and total (0.5-40 Hz).
# For each band we calculate:
#   1. absolute band power
#   2. relative band power
#   3. spectral centroid
#   4. spectral spread
#
# Keep this function identical to the feature extraction used during
# model training for scientifically valid predictions.

EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
    "total": (0.5, 40.0),
}


def extract_24_features(segment, fs=FS):
    segment = np.asarray(segment, dtype=float)

    # Power spectral density using a one-sided FFT.
    window = np.hamming(len(segment))
    windowed = segment * window

    spectrum = np.fft.rfft(windowed)
    frequencies = np.fft.rfftfreq(len(windowed), d=1.0 / fs)

    power = np.abs(spectrum) ** 2

    features = []

    total_mask = (
        (frequencies >= 0.5) &
        (frequencies <= 40.0)
    )

    total_power = float(np.sum(power[total_mask])) + 1e-12

    for low, high in EEG_BANDS.values():

        mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        band_freq = frequencies[mask]
        band_power_values = power[mask]

        if band_power_values.size == 0:
            absolute_power = 0.0
            relative_power = 0.0
            centroid = 0.0
            spread = 0.0
        else:
            absolute_power = float(np.sum(band_power_values))
            relative_power = float(
                absolute_power / total_power
            )

            weighted_sum = float(
                np.sum(band_freq * band_power_values)
            )

            centroid = (
                weighted_sum / (absolute_power + 1e-12)
            )

            spread = float(
                np.sqrt(
                    np.sum(
                        ((band_freq - centroid) ** 2)
                        * band_power_values
                    )
                    / (absolute_power + 1e-12)
                )
            )

        features.extend([
            absolute_power,
            relative_power,
            centroid,
            spread,
        ])

    result = np.asarray(features, dtype=np.float64)

    if result.shape[0] != 24:
        raise RuntimeError(
            f"Internal feature extraction error: generated "
            f"{result.shape[0]} features instead of 24."
        )

    # Prevent NaN/Inf from reaching the Random Forest.
    result = np.nan_to_num(
        result,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return result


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
    # 24 FEATURES PER SEGMENT
    # --------------------------------------------------------

    features = []

    for segment in segments:

        segment_features = extract_24_features(
            segment,
            fs=FS
        )

        features.append(
            segment_features
        )

    return np.asarray(
        features,
        dtype=np.float64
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

            if features.shape[1] != 24:
                raise ValueError(
                    f"The preprocessing pipeline must generate 24 features, "
                    f"but generated {features.shape[1]}."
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

            # Majority vote across EEG segments.
            model_classes = np.asarray(
                getattr(
                    model,
                    "classes_",
                    np.unique(predictions)
                )
            )

            unique_predictions, vote_counts = np.unique(
                predictions,
                return_counts=True
            )

            winning_index = int(
                np.argmax(vote_counts)
            )

            final_class = unique_predictions[
                winning_index
            ]

            # Convert NumPy integer labels to normal Python ints
            # when possible so CLASS_NAMES can be used safely.
            try:
                final_class_int = int(final_class)
            except (TypeError, ValueError):
                final_class_int = final_class

            final_name = CLASS_NAMES.get(
                final_class_int,
                str(final_class)
            )

            # Average probability across all segments.
            mean_probabilities = (
                probabilities.mean(axis=0)
            )

            # Find the probability column belonging to the
            # winning model class.
            matching_columns = np.where(
                model_classes == final_class
            )[0]

            if len(matching_columns) == 0:
                raise ValueError(
                    "The predicted class is not present in the "
                    "model's classes_ array."
                )

            confidence = (
                mean_probabilities[
                    matching_columns[0]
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

            for column, class_id in enumerate(model_classes):

                try:
                    class_id_int = int(class_id)
                except (TypeError, ValueError):
                    class_id_int = class_id

                class_name = CLASS_NAMES.get(
                    class_id_int,
                    str(class_id)
                )

                probability = (
                    mean_probabilities[column] * 100
                )

                st.write(
                    f"{class_name}: "
                    f"{probability:.2f}%"
                )

                st.progress(
                    float(
                        np.clip(
                            mean_probabilities[column],
                            0.0,
                            1.0
                        )
                    )
                )

            # ------------------------------------------------
            # SEGMENT DISTRIBUTION
            # ------------------------------------------------

            st.subheader(
                "Segment-Level Prediction"
            )

            for class_id in model_classes:

                try:
                    class_id_int = int(class_id)
                except (TypeError, ValueError):
                    class_id_int = class_id

                class_name = CLASS_NAMES.get(
                    class_id_int,
                    str(class_id)
                )

                count = int(
                    np.sum(predictions == class_id)
                )

                st.write(
                    f"{class_name}: {count} segments"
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