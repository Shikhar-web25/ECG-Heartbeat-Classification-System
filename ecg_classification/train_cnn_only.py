#!/usr/bin/env python3
"""
Continue Training - CNN Only (Safe Version)
===========================================
This script trains the 1D CNN ONLY if no saved model exists.
Otherwise it loads the saved model and runs evaluation.
"""

import sys
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import ECGDataLoader
from preprocessing import ECGPreprocessor
from models import CNN1DModel
from evaluate import ModelEvaluator
from tensorflow.keras.models import load_model
import joblib
import os

# Ensure required directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/evaluation_results", exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training_cnn.log')
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Train CNN (if needed) and evaluate all models."""

    logger.info("\n" + "="*80)
    logger.info("CNN TRAINING / LOADING PIPELINE")
    logger.info("="*80 + "\n")

    # ==========================================
    # STEP 1: LOAD DATA
    # ==========================================
    logger.info("Loading data...")
    data_loader = ECGDataLoader(data_dir='data/raw')
    train_df, test_df = data_loader.load_data()

    X_train_raw, y_train_raw = data_loader.get_features_and_labels(train_df)
    X_test_raw, y_test_raw = data_loader.get_features_and_labels(test_df)

    y_train = data_loader.convert_to_binary(y_train_raw)
    y_test = data_loader.convert_to_binary(y_test_raw)

    # ==========================================
    # STEP 2: PREPROCESSING
    # ==========================================
    logger.info("Fitting scaler...")
    preprocessor = ECGPreprocessor()

    preprocessor.scaler.fit(X_train_raw)

    X_train_scaled = preprocessor.scaler.transform(X_train_raw)
    X_test_scaled = preprocessor.scaler.transform(X_test_raw)

    preprocessor.save_scaler('models/scaler.pkl')

    X_train, X_val, y_train_split, y_val = preprocessor.create_validation_split(
        X_train_scaled, y_train, val_size=0.15
    )

    # Reshape for CNN
    X_train_cnn = preprocessor.reshape_for_cnn(X_train)
    X_val_cnn = preprocessor.reshape_for_cnn(X_val)
    X_test_cnn = preprocessor.reshape_for_cnn(X_test_scaled)

    # ==========================================
    # STEP 3: TRAIN OR LOAD CNN
    # ==========================================
    model_path = r"C:\Users\akshi\OneDrive\Desktop\ECG-main\ECG-main\ecg_classification\models\cnn_model.h5"


    history = None

    if os.path.exists(model_path):
        logger.info("\nFound existing CNN model. Loading instead of training...\n")
        model = load_model(model_path)
    else:
        logger.info("\nNo saved model found. Training CNN...\n")

        cnn_model = CNN1DModel(input_shape=(X_train_cnn.shape[1], 1))
        cnn_model.build_model()

        history = cnn_model.train(
            X_train_cnn, y_train_split,
            X_val_cnn, y_val,
            epochs=50,
            batch_size=64
        )

        cnn_model.save_model(model_path)
        model = cnn_model.model

    # ==========================================
    # STEP 4: EVALUATION
    # ==========================================
    logger.info("\nEvaluating models...\n")

    evaluator = ModelEvaluator(output_dir='outputs/evaluation_results')

    # Traditional models (if exist)
    if os.path.exists('models/logistic_regression.pkl'):
        try:
            lr_model = joblib.load('models/logistic_regression.pkl')
            evaluator.evaluate_model(lr_model, X_test_scaled, y_test, 'Logistic Regression')
        except Exception as e:
            logger.warning(f"Skipping Logistic Regression due to version mismatch: {e}")


    if os.path.exists('models/random_forest.pkl'):
        rf_model = joblib.load('models/random_forest.pkl')
        evaluator.evaluate_model(rf_model, X_test_scaled, y_test, 'Random Forest')

    # CNN evaluation
    evaluator.evaluate_model(model, X_test_cnn, y_test, '1D CNN', is_cnn=True)

    # ==========================================
    # STEP 5: REPORTS
    # ==========================================
    logger.info("Generating reports...\n")

    if history is not None:
        evaluator.plot_training_history(history, '1D CNN')

    evaluator.plot_all_confusion_matrices()

    evaluator.plot_roc_curves(y_test)
    evaluator.plot_metrics_comparison()

    comparison_df = evaluator.create_comparison_table()
    best_model_name, best_metrics = evaluator.identify_best_model()

    # ==========================================
    # FINAL SUMMARY
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*80)

    if best_model_name is not None:
        logger.info(f"Best Model: {best_model_name}")
        logger.info(f"F1-Score: {best_metrics['f1_score']:.4f}")
        logger.info(f"ROC-AUC: {best_metrics['roc_auc']:.4f}")

    logger.info("\nSaved Models:")
    logger.info("  - models/cnn_model.h5")
    logger.info("  - models/scaler.pkl")
    logger.info("\nAll outputs saved inside outputs/")
    logger.info("="*80 + "\n")


if __name__ == '__main__':
    main()
