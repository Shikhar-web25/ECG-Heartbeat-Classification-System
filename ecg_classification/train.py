#!/usr/bin/env python3
"""
ECG Heartbeat Classification - Main Training Script
====================================================

This script trains multiple machine learning models to classify ECG heartbeats
as Normal or Abnormal (Heart Failure).

Models trained:
1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. 1D Convolutional Neural Network (CNN)

Usage:
    python train.py

Requirements:
    - Dataset files should be placed in data/raw/:
      * mitbih_train.csv
      * mitbih_test.csv
"""

import sys
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import ECGDataLoader
from eda import ECGExploratoryAnalysis
from preprocessing import ECGPreprocessor
from models import TraditionalMLModels, CNN1DModel
from evaluate import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline."""
    
    logger.info("\n" + "="*80)
    logger.info("ECG HEARTBEAT CLASSIFICATION - TRAINING PIPELINE")
    logger.info("="*80 + "\n")
    
    # ==========================================
    # STEP 1: LOAD DATA
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 1: LOADING DATA")
    logger.info("="*80 + "\n")
    
    data_loader = ECGDataLoader(data_dir='data/raw')
    
    try:
        train_df, test_df = data_loader.load_data()
    except FileNotFoundError as e:
        logger.error(f"\n{e}")
        logger.error("\nPlease ensure the dataset files are in the correct location:")
        logger.error("  - data/raw/mitbih_train.csv")
        logger.error("  - data/raw/mitbih_test.csv")
        sys.exit(1)
    
    # Get features and labels
    X_train_raw, y_train_raw = data_loader.get_features_and_labels(train_df)
    X_test_raw, y_test_raw = data_loader.get_features_and_labels(test_df)
    
    # Convert to binary classification
    y_train = data_loader.convert_to_binary(y_train_raw)
    y_test = data_loader.convert_to_binary(y_test_raw)
    
    # Display dataset info
    info = data_loader.get_dataset_info()
    logger.info(f"\nDataset Information:")
    logger.info(f"  Training samples: {info['train_samples']}")
    logger.info(f"  Test samples: {info['test_samples']}")
    logger.info(f"  Signal length: {info['signal_length']} time steps")
    
    # ==========================================
    # STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 2: EXPLORATORY DATA ANALYSIS")
    logger.info("="*80 + "\n")
    
    eda = ECGExploratoryAnalysis(output_dir='outputs/eda_plots')
    eda.generate_eda_report(X_train_raw, y_train, X_test_raw, y_test)
    
    # ==========================================
    # STEP 3: DATA PREPROCESSING
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 3: DATA PREPROCESSING")
    logger.info("="*80 + "\n")
    
    preprocessor = ECGPreprocessor()
    
    # Check class balance
    preprocessor.check_class_balance(y_train)
    
    # Normalize signals
    X_train_scaled, X_test_scaled = preprocessor.normalize_signals(X_train_raw, X_test_raw)
    
    # Create validation split
    X_train, X_val, y_train_split, y_val = preprocessor.create_validation_split(
        X_train_scaled, y_train, val_size=0.15
    )
    
    # Save scaler for future use
    preprocessor.save_scaler('models/scaler.pkl')
    
    logger.info("Preprocessing complete!\n")
    
    # ==========================================
    # STEP 4: TRAIN TRADITIONAL ML MODELS
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 4: TRAINING TRADITIONAL ML MODELS")
    logger.info("="*80 + "\n")
    
    ml_models = TraditionalMLModels()
    
    # Train Logistic Regression
    lr_model = ml_models.train_logistic_regression(X_train, y_train_split, tune_hyperparams=True)
    ml_models.save_model('logistic_regression', 'models/logistic_regression.pkl')
    
    # Train Random Forest
    rf_model = ml_models.train_random_forest(X_train, y_train_split, tune_hyperparams=True)
    ml_models.save_model('random_forest', 'models/random_forest.pkl')
    
    # Train SVM
    svm_model = ml_models.train_svm(X_train, y_train_split, tune_hyperparams=True)
    ml_models.save_model('svm', 'models/svm.pkl')
    
    # ==========================================
    # STEP 5: TRAIN 1D CNN MODEL
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 5: TRAINING 1D CNN MODEL")
    logger.info("="*80 + "\n")
    
    # Reshape data for CNN (samples, timesteps, features)
    X_train_cnn = preprocessor.reshape_for_cnn(X_train)
    X_val_cnn = preprocessor.reshape_for_cnn(X_val)
    X_test_cnn = preprocessor.reshape_for_cnn(X_test_scaled)
    
    # Build and train CNN
    cnn_model = CNN1DModel(input_shape=(X_train_cnn.shape[1], 1))
    cnn_model.build_model()
    history = cnn_model.train(
        X_train_cnn, y_train_split,
        X_val_cnn, y_val,
        epochs=50,
        batch_size=64
    )
    
    # Save CNN model
    cnn_model.save_model('models/cnn_model.h5')
    
    # ==========================================
    # STEP 6: EVALUATE ALL MODELS
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 6: MODEL EVALUATION")
    logger.info("="*80 + "\n")
    
    evaluator = ModelEvaluator(output_dir='outputs/evaluation_results')
    
    # Evaluate traditional ML models
    evaluator.evaluate_model(lr_model, X_test_scaled, y_test, 'Logistic Regression')
    evaluator.evaluate_model(rf_model, X_test_scaled, y_test, 'Random Forest')
    evaluator.evaluate_model(svm_model, X_test_scaled, y_test, 'SVM')
    
    # Evaluate CNN model
    evaluator.evaluate_model(cnn_model.model, X_test_cnn, y_test, '1D CNN', is_cnn=True)
    
    # ==========================================
    # STEP 7: GENERATE COMPARISON REPORTS
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("STEP 7: GENERATING COMPARISON REPORTS")
    logger.info("="*80 + "\n")
    
    # Plot training history for CNN
    evaluator.plot_training_history(history, '1D CNN')
    
    # Generate all comparison plots
    evaluator.plot_all_confusion_matrices(y_test)
    evaluator.plot_roc_curves(X_test_scaled, y_test)
    evaluator.plot_metrics_comparison()
    
    # Create comparison table
    comparison_df = evaluator.create_comparison_table()
    
    # Identify best model
    best_model_name, best_metrics = evaluator.identify_best_model()
    
    # ==========================================
    # STEP 8: FINAL SUMMARY
    # ==========================================
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETE - FINAL SUMMARY")
    logger.info("="*80 + "\n")
    
    logger.info("Trained Models:")
    logger.info("  1. Logistic Regression")
    logger.info("  2. Random Forest")
    logger.info("  3. Support Vector Machine (SVM)")
    logger.info("  4. 1D Convolutional Neural Network")
    
    logger.info(f"\nBest Model: {best_model_name}")
    logger.info(f"  F1-Score: {best_metrics['f1_score']:.4f}")
    logger.info(f"  ROC-AUC: {best_metrics['roc_auc']:.4f}")
    
    logger.info("\nSaved Models:")
    logger.info("  - models/logistic_regression.pkl")
    logger.info("  - models/random_forest.pkl")
    logger.info("  - models/svm.pkl")
    logger.info("  - models/cnn_model.h5")
    logger.info("  - models/scaler.pkl")
    
    logger.info("\nGenerated Outputs:")
    logger.info("  - outputs/eda_plots/")
    logger.info("  - outputs/training_plots/")
    logger.info("  - outputs/evaluation_results/")
    
    logger.info("\n" + "="*80)
    logger.info("ANALYSIS EXPLANATION")
    logger.info("="*80 + "\n")
    
    logger.info(f"Best Performing Model: {best_model_name}")
    logger.info("\nWhy this model performs best:")
    
    if best_model_name == '1D CNN':
        logger.info("  - 1D CNNs are specifically designed for time-series data like ECG signals")
        logger.info("  - Convolutional layers can automatically learn relevant features from raw signals")
        logger.info("  - Multiple layers capture both low-level and high-level patterns")
        logger.info("  - Dropout and batch normalization prevent overfitting")
        logger.info("  - Can model complex non-linear relationships in ECG waveforms")
    elif best_model_name == 'Random Forest':
        logger.info("  - Ensemble method combines multiple decision trees")
        logger.info("  - Handles non-linear relationships well")
        logger.info("  - Resistant to overfitting through averaging")
        logger.info("  - Can capture complex interactions between signal features")
    elif best_model_name == 'SVM':
        logger.info("  - Effective in high-dimensional spaces (187 features)")
        logger.info("  - Robust to outliers with appropriate kernel")
        logger.info("  - Can model non-linear decision boundaries with RBF kernel")
    else:  # Logistic Regression
        logger.info("  - Simple and interpretable baseline model")
        logger.info("  - Fast training and prediction")
        logger.info("  - Works well when classes are linearly separable")
    
    logger.info("\n" + "="*80)
    logger.info("FUTURE IMPROVEMENTS")
    logger.info("="*80 + "\n")
    
    logger.info("Potential enhancements for better performance:")
    logger.info("  1. Model Architecture:")
    logger.info("     - Try deeper CNN architectures (ResNet, DenseNet)")
    logger.info("     - Experiment with LSTM or GRU for temporal dependencies")
    logger.info("     - Use attention mechanisms to focus on important signal regions")
    logger.info("  ")
    logger.info("  2. Data Augmentation:")
    logger.info("     - Add noise to training samples")
    logger.info("     - Time warping and scaling")
    logger.info("     - Use SMOTE for handling class imbalance")
    logger.info("  ")
    logger.info("  3. Feature Engineering:")
    logger.info("     - Extract frequency domain features (FFT, wavelets)")
    logger.info("     - Calculate statistical features (entropy, kurtosis)")
    logger.info("     - Use R-peak detection and heart rate variability features")
    logger.info("  ")
    logger.info("  4. Ensemble Methods:")
    logger.info("     - Combine predictions from multiple models")
    logger.info("     - Use stacking or voting classifiers")
    logger.info("  ")
    logger.info("  5. Real-time Deployment:")
    logger.info("     - Optimize model for inference speed")
    logger.info("     - Implement sliding window for continuous monitoring")
    logger.info("     - Deploy to edge devices or mobile applications")
    logger.info("  ")
    logger.info("  6. Clinical Validation:")
    logger.info("     - Test on additional ECG datasets")
    logger.info("     - Validate with medical professionals")
    logger.info("     - Ensure robustness across different patient demographics")
    
    logger.info("\n" + "="*80)
    logger.info("ALL DONE! Check the outputs/ directory for visualizations.")
    logger.info("="*80 + "\n")


if __name__ == '__main__':
    main()
