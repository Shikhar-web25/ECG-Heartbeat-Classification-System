#!/usr/bin/env python3
"""
USAGE EXAMPLES FOR ECG HEARTBEAT CLASSIFICATION
================================================

This file contains practical code examples for using the trained models.
"""

# ============================================================================
# EXAMPLE 1: Basic Training Workflow
# ============================================================================

def example_basic_training():
    """
    Run the complete training pipeline.
    """
    import subprocess
    
    # Simply run the main training script
    result = subprocess.run(['python', 'train.py'], 
                          capture_output=True, 
                          text=True)
    
    if result.returncode == 0:
        print("Training completed successfully!")
        print("Check outputs/ directory for results")
    else:
        print("Training failed:", result.stderr)


# ============================================================================
# EXAMPLE 2: Load Dataset Manually
# ============================================================================

def example_load_dataset():
    """
    Load and explore the ECG dataset.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / 'src'))
    
    from data_loader import ECGDataLoader
    
    # Initialize data loader
    loader = ECGDataLoader(data_dir='data/raw')
    
    # Load dataset
    train_df, test_df = loader.load_data()
    
    # Get features and labels
    X_train, y_train = loader.get_features_and_labels(train_df)
    X_test, y_test = loader.get_features_and_labels(test_df)
    
    # Convert to binary classification
    y_train_binary = loader.convert_to_binary(y_train)
    y_test_binary = loader.convert_to_binary(y_test)
    
    # Display info
    info = loader.get_dataset_info()
    print(f"Training samples: {info['train_samples']}")
    print(f"Test samples: {info['test_samples']}")
    print(f"Signal length: {info['signal_length']}")
    
    return X_train, y_train_binary, X_test, y_test_binary


# ============================================================================
# EXAMPLE 3: Perform EDA
# ============================================================================

def example_eda():
    """
    Perform exploratory data analysis on loaded data.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / 'src'))
    
    from data_loader import ECGDataLoader
    from eda import ECGExploratoryAnalysis
    
    # Load data
    loader = ECGDataLoader(data_dir='data/raw')
    train_df, test_df = loader.load_data()
    X_train, y_train = loader.get_features_and_labels(train_df)
    X_test, y_test = loader.get_features_and_labels(test_df)
    
    # Convert to binary
    y_train = loader.convert_to_binary(y_train)
    y_test = loader.convert_to_binary(y_test)
    
    # Perform EDA
    eda = ECGExploratoryAnalysis(output_dir='outputs/eda_plots')
    eda.generate_eda_report(X_train, y_train, X_test, y_test)
    
    print("EDA complete! Check outputs/eda_plots/")


# ============================================================================
# EXAMPLE 4: Train a Single Model
# ============================================================================

def example_train_single_model():
    """
    Train only Random Forest (not all models).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / 'src'))
    
    from data_loader import ECGDataLoader
    from preprocessing import ECGPreprocessor
    from models import TraditionalMLModels
    
    # Load and preprocess data
    loader = ECGDataLoader(data_dir='data/raw')
    train_df, _ = loader.load_data()
    X_train, y_train = loader.get_features_and_labels(train_df)
    y_train = loader.convert_to_binary(y_train)
    
    # Normalize
    preprocessor = ECGPreprocessor()
    X_train_scaled = preprocessor.scaler.fit_transform(X_train)
    
    # Train Random Forest
    ml_models = TraditionalMLModels()
    rf_model = ml_models.train_random_forest(
        X_train_scaled, 
        y_train, 
        tune_hyperparams=True
    )
    
    # Save model
    ml_models.save_model('random_forest', 'models/random_forest.pkl')
    preprocessor.save_scaler('models/scaler.pkl')
    
    print("Random Forest trained and saved!")
    return rf_model


# ============================================================================
# EXAMPLE 5: Load and Use Trained Model
# ============================================================================

def example_load_and_predict():
    """
    Load a saved model and make predictions.
    """
    import joblib
    import numpy as np
    
    # Load model and scaler
    model = joblib.load('models/random_forest.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Create a dummy ECG signal (187 time steps)
    # In practice, this would be real ECG data
    ecg_signal = np.random.randn(187)  # Replace with actual data
    ecg_signal = ecg_signal.reshape(1, -1)
    
    # Normalize
    ecg_scaled = scaler.transform(ecg_signal)
    
    # Predict
    prediction = model.predict(ecg_scaled)[0]
    probabilities = model.predict_proba(ecg_scaled)[0]
    
    # Display result
    class_name = "Abnormal (Heart Failure)" if prediction == 1 else "Normal"
    confidence = probabilities[prediction]
    
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"Probability [Normal, Abnormal]: {probabilities}")
    
    return prediction, probabilities


# ============================================================================
# EXAMPLE 6: Load and Use CNN Model
# ============================================================================

def example_cnn_prediction():
    """
    Load trained CNN and make predictions.
    """
    import joblib
    import numpy as np
    from tensorflow import keras
    
    # Load CNN model and scaler
    cnn_model = keras.models.load_model('models/cnn_model.h5')
    scaler = joblib.load('models/scaler.pkl')
    
    # Prepare ECG signal
    ecg_signal = np.random.randn(187)  # Replace with actual data
    ecg_signal = ecg_signal.reshape(1, -1)
    
    # Normalize
    ecg_scaled = scaler.transform(ecg_signal)
    
    # Reshape for CNN (samples, timesteps, features)
    ecg_3d = ecg_scaled.reshape(ecg_scaled.shape[0], ecg_scaled.shape[1], 1)
    
    # Predict
    probability = cnn_model.predict(ecg_3d, verbose=0).flatten()[0]
    prediction = int(probability > 0.5)
    
    # Display result
    class_name = "Abnormal (Heart Failure)" if prediction == 1 else "Normal"
    confidence = probability if prediction == 1 else (1 - probability)
    
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"Raw probability (Abnormal): {probability:.4f}")
    
    return prediction, probability


# ============================================================================
# EXAMPLE 7: Batch Predictions
# ============================================================================

def example_batch_predictions():
    """
    Make predictions on multiple ECG signals at once.
    """
    import joblib
    import numpy as np
    
    # Load model and scaler
    model = joblib.load('models/random_forest.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Load multiple ECG signals (N samples, 187 features each)
    # In practice, load from file or database
    n_samples = 10
    ecg_signals = np.random.randn(n_samples, 187)  # Replace with actual data
    
    # Normalize all at once
    ecg_scaled = scaler.transform(ecg_signals)
    
    # Predict all at once
    predictions = model.predict(ecg_scaled)
    probabilities = model.predict_proba(ecg_scaled)
    
    # Display results
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        class_name = "Abnormal" if pred == 1 else "Normal"
        confidence = prob[pred]
        print(f"Sample {i+1}: {class_name} ({confidence*100:.1f}% confidence)")
    
    return predictions, probabilities


# ============================================================================
# EXAMPLE 8: Compare All Models on Same Data
# ============================================================================

def example_compare_models():
    """
    Load all models and compare predictions on test data.
    """
    import joblib
    import numpy as np
    from tensorflow import keras
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / 'src'))
    
    from data_loader import ECGDataLoader
    
    # Load test data
    loader = ECGDataLoader(data_dir='data/raw')
    _, test_df = loader.load_data()
    X_test, y_test = loader.get_features_and_labels(test_df)
    y_test = loader.convert_to_binary(y_test)
    
    # Load scaler
    scaler = joblib.load('models/scaler.pkl')
    X_test_scaled = scaler.transform(X_test)
    
    # Load all models
    lr_model = joblib.load('models/logistic_regression.pkl')
    rf_model = joblib.load('models/random_forest.pkl')
    svm_model = joblib.load('models/svm.pkl')
    cnn_model = keras.models.load_model('models/cnn_model.h5')
    
    # Get predictions
    lr_pred = lr_model.predict(X_test_scaled)
    rf_pred = rf_model.predict(X_test_scaled)
    svm_pred = svm_model.predict(X_test_scaled)
    
    X_test_cnn = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)
    cnn_pred = (cnn_model.predict(X_test_cnn, verbose=0).flatten() > 0.5).astype(int)
    
    # Calculate accuracies
    from sklearn.metrics import accuracy_score, f1_score
    
    models = {
        'Logistic Regression': lr_pred,
        'Random Forest': rf_pred,
        'SVM': svm_pred,
        '1D CNN': cnn_pred
    }
    
    print("Model Comparison on Test Set:")
    print("-" * 50)
    for name, pred in models.items():
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        print(f"{name:20s} - Accuracy: {acc:.4f}, F1: {f1:.4f}")
    
    return models


# ============================================================================
# EXAMPLE 9: Custom Model Training with Different Parameters
# ============================================================================

def example_custom_training():
    """
    Train Random Forest with custom parameters (no grid search).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent / 'src'))
    
    from sklearn.ensemble import RandomForestClassifier
    from data_loader import ECGDataLoader
    from preprocessing import ECGPreprocessor
    
    # Load data
    loader = ECGDataLoader(data_dir='data/raw')
    train_df, _ = loader.load_data()
    X_train, y_train = loader.get_features_and_labels(train_df)
    y_train = loader.convert_to_binary(y_train)
    
    # Preprocess
    preprocessor = ECGPreprocessor()
    X_train_scaled = preprocessor.scaler.fit_transform(X_train)
    
    # Train with custom parameters
    custom_rf = RandomForestClassifier(
        n_estimators=150,      # Custom: 150 trees
        max_depth=25,          # Custom: max depth 25
        min_samples_split=3,   # Custom: min samples 3
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    print("Training Random Forest with custom parameters...")
    custom_rf.fit(X_train_scaled, y_train)
    print("Training complete!")
    
    # Get feature importances
    importances = custom_rf.feature_importances_
    print(f"\nTop 10 most important features (time steps):")
    top_10_idx = importances.argsort()[-10:][::-1]
    for i, idx in enumerate(top_10_idx, 1):
        print(f"  {i}. Time step {idx}: {importances[idx]:.4f}")
    
    return custom_rf


# ============================================================================
# EXAMPLE 10: Real-time Prediction with Confidence Threshold
# ============================================================================

def example_realtime_prediction_with_threshold(ecg_signal, threshold=0.8):
    """
    Make prediction with confidence threshold for real-time monitoring.
    
    Args:
        ecg_signal: ECG signal (187 time steps)
        threshold: Minimum confidence required (0-1)
    
    Returns:
        dict: Prediction result with confidence and recommendation
    """
    import joblib
    import numpy as np
    
    # Load model and scaler
    model = joblib.load('models/random_forest.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Prepare signal
    ecg_signal = np.array(ecg_signal).reshape(1, -1)
    ecg_scaled = scaler.transform(ecg_signal)
    
    # Predict
    prediction = model.predict(ecg_scaled)[0]
    probabilities = model.predict_proba(ecg_scaled)[0]
    confidence = probabilities[prediction]
    
    # Determine result
    result = {
        'prediction': 'Abnormal' if prediction == 1 else 'Normal',
        'prediction_code': int(prediction),
        'confidence': float(confidence),
        'probabilities': {
            'normal': float(probabilities[0]),
            'abnormal': float(probabilities[1])
        }
    }
    
    # Add recommendation based on confidence
    if confidence >= threshold:
        result['recommendation'] = 'High confidence - Accept result'
        result['action'] = 'automated'
    else:
        result['recommendation'] = 'Low confidence - Manual review recommended'
        result['action'] = 'review'
    
    # Add alert for abnormal cases
    if prediction == 1:
        result['alert'] = True
        result['alert_message'] = 'ABNORMAL HEARTBEAT DETECTED - Immediate attention required'
    else:
        result['alert'] = False
    
    return result


# ============================================================================
# MAIN: Run Examples
# ============================================================================

if __name__ == '__main__':
    print("ECG Heartbeat Classification - Usage Examples")
    print("=" * 60)
    print("\nThis file contains 10 practical examples.")
    print("Uncomment the example you want to run in the code.\n")
    
    # Uncomment to run specific examples:
    
    # Example 5: Load and predict (requires trained models)
    # example_load_and_predict()
    
    # Example 10: Real-time prediction with threshold
    # dummy_ecg = np.random.randn(187)
    # result = example_realtime_prediction_with_threshold(dummy_ecg, threshold=0.8)
    # print(result)
    
    print("Examples ready to use!")
    print("Edit this file and uncomment the example you want to run.")
