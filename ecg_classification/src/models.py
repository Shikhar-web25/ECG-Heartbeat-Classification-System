"""Machine Learning and Deep Learning models for ECG classification."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import logging
import joblib
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')


class TraditionalMLModels:
    """Traditional Machine Learning models for ECG classification."""
    
    def __init__(self):
        self.models = {}
        self.best_params = {}
        
    def train_logistic_regression(self, X_train, y_train, tune_hyperparams=True):
        """
        Train Logistic Regression model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparams: Whether to perform grid search
            
        Returns:
            Trained model
        """
        logger.info("\n" + "="*60)
        logger.info("Training Logistic Regression")
        logger.info("="*60)
        
        if tune_hyperparams:
            logger.info("Performing hyperparameter tuning...")
            param_grid = {
                'C': [0.01, 0.1, 1, 10],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'saga'],
                'max_iter': [1000]
            }
            
            lr = LogisticRegression(random_state=42)
            grid_search = GridSearchCV(lr, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            self.models['logistic_regression'] = grid_search.best_estimator_
            self.best_params['logistic_regression'] = grid_search.best_params_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV F1-score: {grid_search.best_score_:.4f}")
        else:
            lr = LogisticRegression(max_iter=1000, random_state=42)
            lr.fit(X_train, y_train)
            self.models['logistic_regression'] = lr
        
        logger.info("Logistic Regression training complete!")
        return self.models['logistic_regression']
    
    def train_random_forest(self, X_train, y_train, tune_hyperparams=True):
        """
        Train Random Forest model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparams: Whether to perform grid search
            
        Returns:
            Trained model
        """
        logger.info("\n" + "="*60)
        logger.info("Training Random Forest")
        logger.info("="*60)
        
        if tune_hyperparams:
            logger.info("Performing hyperparameter tuning...")
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            rf = RandomForestClassifier(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            self.models['random_forest'] = grid_search.best_estimator_
            self.best_params['random_forest'] = grid_search.best_params_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV F1-score: {grid_search.best_score_:.4f}")
        else:
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            self.models['random_forest'] = rf
        
        logger.info("Random Forest training complete!")
        return self.models['random_forest']
    
    def train_svm(self, X_train, y_train, tune_hyperparams=True):
        """
        Train Support Vector Machine model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparams: Whether to perform grid search
            
        Returns:
            Trained model
        """
        logger.info("\n" + "="*60)
        logger.info("Training Support Vector Machine (SVM)")
        logger.info("="*60)
        
        if tune_hyperparams:
            logger.info("Performing hyperparameter tuning...")
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            
            svm = SVC(random_state=42, probability=True)
            grid_search = GridSearchCV(svm, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            self.models['svm'] = grid_search.best_estimator_
            self.best_params['svm'] = grid_search.best_params_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV F1-score: {grid_search.best_score_:.4f}")
        else:
            svm = SVC(random_state=42, probability=True)
            svm.fit(X_train, y_train)
            self.models['svm'] = svm
        
        logger.info("SVM training complete!")
        return self.models['svm']
    
    def save_model(self, model_name, filepath):
        """
        Save trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filepath: Path to save the model
        """
        if model_name not in self.models:
            logger.error(f"Model '{model_name}' not found!")
            return
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.models[model_name], filepath)
        logger.info(f"Model saved to: {filepath}")


class CNN1DModel:
    """1D Convolutional Neural Network for ECG classification."""
    
    def __init__(self, input_shape):
        """
        Initialize 1D CNN model.
        
        Args:
            input_shape: Shape of input data (timesteps, features)
        """
        self.input_shape = input_shape
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build 1D CNN architecture for ECG classification.
        
        Returns:
            Compiled Keras model
        """
        logger.info("\n" + "="*60)
        logger.info("Building 1D CNN Model")
        logger.info("="*60)
        logger.info(f"Input shape: {self.input_shape}")
        
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv1D(filters=64, kernel_size=7, activation='relu', 
                         input_shape=self.input_shape, padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            # Second Convolutional Block
            layers.Conv1D(filters=128, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            # Third Convolutional Block
            layers.Conv1D(filters=256, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.4),
            
            # Fourth Convolutional Block
            layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling1D(),
            layers.Dropout(0.5),
            
            # Dense Layers
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            
            # Output Layer (Binary Classification)
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.model = model
        
        logger.info("\nModel Architecture:")
        model.summary(print_fn=logger.info)
        logger.info(f"\nTotal parameters: {model.count_params():,}")
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
        """
        Train the 1D CNN model.
        
        Args:
            X_train: Training features (3D: samples, timesteps, features)
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        logger.info("\nTraining 1D CNN...")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Epochs: {epochs}, Batch size: {batch_size}")
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        logger.info("\n1D CNN training complete!")
        
        return self.history
    
    def save_model(self, filepath='models/cnn_model.h5'):
        """
        Save trained CNN model.
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            logger.error("Model not built yet!")
            return
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(filepath)
        logger.info(f"CNN model saved to: {filepath}")
    
    def load_model(self, filepath='models/cnn_model.h5'):
        """
        Load a saved CNN model.
        
        Args:
            filepath: Path to the saved model
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = keras.models.load_model(filepath)
        logger.info(f"CNN model loaded from: {filepath}")
