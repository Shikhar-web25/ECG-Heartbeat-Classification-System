"""Data preprocessing module."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging
import joblib
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ECGPreprocessor:
    """Preprocess ECG signals for machine learning."""
    
    def __init__(self):
        """
        Initialize preprocessor with scaler.
        """
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def normalize_signals(self, X_train, X_test):
        """
        Normalize ECG signals using StandardScaler.
        Fit on training data, transform both train and test.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        logger.info("Normalizing ECG signals...")
        logger.info(f"Before normalization - Train mean: {X_train.mean():.4f}, std: {X_train.std():.4f}")
        logger.info(f"Before normalization - Test mean: {X_test.mean():.4f}, std: {X_test.std():.4f}")
        
        # Fit on training data and transform
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Transform test data using fitted scaler
        X_test_scaled = self.scaler.transform(X_test)
        
        self.is_fitted = True
        
        logger.info(f"After normalization - Train mean: {X_train_scaled.mean():.4f}, std: {X_train_scaled.std():.4f}")
        logger.info(f"After normalization - Test mean: {X_test_scaled.mean():.4f}, std: {X_test_scaled.std():.4f}")
        logger.info("Normalization complete!\n")
        
        return X_train_scaled, X_test_scaled
    
    def create_validation_split(self, X_train, y_train, val_size=0.15, random_state=42):
        """
        Split training data into train and validation sets.
        
        Args:
            X_train: Training features
            y_train: Training labels
            val_size: Proportion of data for validation (default: 0.15)
            random_state: Random seed for reproducibility
            
        Returns:
            tuple: (X_train_new, X_val, y_train_new, y_val)
        """
        logger.info(f"Creating validation split ({int(val_size*100)}% for validation)...")
        logger.info(f"Original training set size: {len(X_train)}")
        
        X_train_new, X_val, y_train_new, y_val = train_test_split(
            X_train, y_train, 
            test_size=val_size, 
            random_state=random_state,
            stratify=y_train  # Maintain class distribution
        )
        
        logger.info(f"New training set size: {len(X_train_new)}")
        logger.info(f"Validation set size: {len(X_val)}")
        logger.info(f"Train class distribution: {np.bincount(y_train_new.astype(int))}")
        logger.info(f"Validation class distribution: {np.bincount(y_val.astype(int))}\n")
        
        return X_train_new, X_val, y_train_new, y_val
    
    def reshape_for_cnn(self, X):
        """
        Reshape data for 1D CNN input.
        CNN expects shape: (samples, timesteps, features)
        
        Args:
            X: 2D array of shape (samples, timesteps)
            
        Returns:
            3D array of shape (samples, timesteps, 1)
        """
        return X.reshape(X.shape[0], X.shape[1], 1)
    
    def check_class_balance(self, y):
        """
        Check if classes are balanced and report imbalance ratio.
        
        Args:
            y: Labels
            
        Returns:
            dict: Class balance information
        """
        unique, counts = np.unique(y, return_counts=True)
        
        logger.info("\nClass Balance Analysis:")
        total = len(y)
        
        balance_info = {}
        for cls, count in zip(unique, counts):
            percentage = (count / total) * 100
            balance_info[int(cls)] = {
                'count': count,
                'percentage': percentage
            }
            logger.info(f"  Class {int(cls)}: {count} samples ({percentage:.2f}%)")
        
        # Calculate imbalance ratio
        imbalance_ratio = counts.max() / counts.min()
        logger.info(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 3:
            logger.warning("  ⚠️  High class imbalance detected! Consider using class weights.")
        else:
            logger.info("  ✓ Classes are reasonably balanced.")
        
        balance_info['imbalance_ratio'] = imbalance_ratio
        
        return balance_info
    
    def save_scaler(self, filepath='models/scaler.pkl'):
        """
        Save fitted scaler for future use.
        
        Args:
            filepath: Path to save the scaler
        """
        if not self.is_fitted:
            logger.warning("Scaler not fitted yet. Cannot save.")
            return
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.scaler, filepath)
        logger.info(f"Scaler saved to: {filepath}")
    
    def load_scaler(self, filepath='models/scaler.pkl'):
        """
        Load a previously saved scaler.
        
        Args:
            filepath: Path to the saved scaler
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Scaler file not found: {filepath}")
        
        self.scaler = joblib.load(filepath)
        self.is_fitted = True
        logger.info(f"Scaler loaded from: {filepath}")
