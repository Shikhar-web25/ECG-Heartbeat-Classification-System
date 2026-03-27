#!/usr/bin/env python3
"""
ECG Heartbeat Prediction Script
================================

Usage:
    python predict.py --model models/cnn_model.h5 --signal test_signals.csv
"""

import sys
import argparse
import numpy as np
import joblib
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================================
# LOAD MODEL
# ==========================================================
def load_model(model_path):
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if model_path.suffix == '.h5':
        from tensorflow.keras.models import load_model
        model = load_model(model_path, compile=False)
        model_type = 'cnn'
        logger.info(f"Loaded CNN model from {model_path}")

    elif model_path.suffix == '.pkl':
        model = joblib.load(model_path)
        model_type = 'ml'
        logger.info(f"Loaded ML model from {model_path}")

    else:
        raise ValueError(f"Unsupported model format: {model_path.suffix}")

    return model, model_type


# ==========================================================
# LOAD SCALER
# ==========================================================
def load_scaler(scaler_path):
    scaler_path = Path(scaler_path)

    if not scaler_path.exists():
        logger.warning("Scaler not found — continuing without normalization")
        return None

    scaler = joblib.load(scaler_path)
    logger.info(f"Loaded scaler from {scaler_path}")
    return scaler


# ==========================================================
# LOAD ECG SIGNAL
# ==========================================================
def load_ecg_signal(signal_path):
    import pandas as pd

    signal_path = Path(signal_path)

    if not signal_path.exists():
        raise FileNotFoundError(f"Signal file not found: {signal_path}")

    df = pd.read_csv(signal_path)

    # Drop non-numeric columns automatically
    df = df.select_dtypes(include=[np.number])

    if df.shape[0] == 0:
        raise ValueError("No numeric ECG data found in file")

    # Take first row as single signal
    signal = df.iloc[0].values.astype(float)

    logger.info(f"Loaded ECG signal with length {len(signal)}")

    return signal


# ==========================================================
# PREDICTION
# ==========================================================
def predict(model, signal, model_type, scaler=None):

    # Detect expected input size automatically
    if model_type == "cnn":
        expected_length = model.input_shape[1]
    else:
        expected_length = model.n_features_in_

    current_length = len(signal)

    # Auto-fix length mismatch
    if current_length < expected_length:
        logger.warning(
            f"Signal shorter than expected ({current_length}). Padding with zeros..."
        )
        padding = np.zeros(expected_length - current_length)
        signal = np.concatenate([signal, padding])

    elif current_length > expected_length:
        logger.warning(
            f"Signal longer than expected ({current_length}). Trimming..."
        )
        signal = signal[:expected_length]

    signal = signal.reshape(1, -1)

    # Normalize if scaler exists
    if scaler is not None:
        signal = scaler.transform(signal)
        logger.info("Signal normalized")

    if model_type == "cnn":
        signal = signal.reshape(signal.shape[0], signal.shape[1], 1)
        prob = model.predict(signal, verbose=0).flatten()[0]
        pred = int(prob > 0.5)
    else:
        pred = model.predict(signal)[0]
        prob = model.predict_proba(signal)[0, 1]

    return pred, prob


# ==========================================================
# MAIN
# ==========================================================
def main():

    parser = argparse.ArgumentParser(description='Predict ECG classification')
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--signal', required=True, help='Path to ECG signal file')
    parser.add_argument('--scaler', default='models/scaler.pkl',
                        help='Path to scaler (default: models/scaler.pkl)')

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("ECG HEARTBEAT PREDICTION")
    logger.info("="*60)

    try:
        model, model_type = load_model(args.model)
        scaler = load_scaler(args.scaler)
        signal = load_ecg_signal(args.signal)

        logger.info("\nMaking prediction...")
        pred, prob = predict(model, signal, model_type, scaler)

        logger.info("\n" + "="*60)
        logger.info("PREDICTION RESULTS")
        logger.info("="*60)

        class_name = "Abnormal (Heart Failure)" if pred == 1 else "Normal"
        confidence = prob if pred == 1 else (1 - prob)

        logger.info(f"\nPrediction: {class_name}")
        logger.info(f"Confidence: {confidence*100:.2f}%")
        logger.info(f"Probability Abnormal: {prob:.4f}")
        logger.info(f"Probability Normal: {1-prob:.4f}")

        if confidence < 0.7:
            logger.warning("⚠ Low confidence prediction")
        else:
            logger.info("✓ High confidence prediction")

        logger.info("\n" + "="*60)

    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
