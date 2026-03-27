"""Data loading and initial preparation module."""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ECGDataLoader:
    """Load and prepare ECG heartbeat data."""
    
    def __init__(self, data_dir='data/raw'):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory containing the dataset files
        """
        self.data_dir = Path(data_dir)
        self.train_data = None
        self.test_data = None
        
    def load_data(self, train_file='mitbih_train.csv', test_file='mitbih_test.csv'):
        """
        Load train and test datasets.
        
        Args:
            train_file: Name of training data file
            test_file: Name of test data file
            
        Returns:
            tuple: (train_df, test_df)
        """
        logger.info(f"Loading data from {self.data_dir}...")
        
        train_path = self.data_dir / train_file
        test_path = self.data_dir / test_file
        
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training file not found: {train_path}\n"
                f"Please ensure the dataset is placed in {self.data_dir}/"
            )
        
        if not test_path.exists():
            raise FileNotFoundError(
                f"Test file not found: {test_path}\n"
                f"Please ensure the dataset is placed in {self.data_dir}/"
            )
        
        # Load datasets (no header in MIT-BIH dataset)
        self.train_data = pd.read_csv(train_path, header=None)
        self.test_data = pd.read_csv(test_path, header=None)
        
        logger.info(f"Training data shape: {self.train_data.shape}")
        logger.info(f"Test data shape: {self.test_data.shape}")
        
        return self.train_data, self.test_data
    
    def get_features_and_labels(self, df):
        """
        Split dataframe into features (X) and labels (y).
        
        Args:
            df: DataFrame with ECG data (last column is label)
            
        Returns:
            tuple: (X, y) where X is ECG signals and y is labels
        """
        # Last column is the label, rest are ECG signal values
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        return X, y
    
    def convert_to_binary(self, y):
        """
        Convert multi-class labels to binary classification.
        Class 0: Normal heartbeat
        Classes 1,2,3,4: Abnormal heartbeat (Heart Failure)
        
        Args:
            y: Original labels (0,1,2,3,4)
            
        Returns:
            Binary labels (0: Normal, 1: Abnormal)
        """
        # 0 stays 0 (Normal), everything else becomes 1 (Abnormal)
        y_binary = (y != 0).astype(int)
        
        logger.info(f"Original label distribution: {np.bincount(y.astype(int))}")
        logger.info(f"Binary label distribution: {np.bincount(y_binary)}")
        logger.info(f"  - Normal (0): {np.sum(y_binary == 0)} samples")
        logger.info(f"  - Abnormal (1): {np.sum(y_binary == 1)} samples")
        
        return y_binary
    
    def get_dataset_info(self):
        """
        Get basic information about the loaded datasets.
        
        Returns:
            dict: Dataset statistics
        """
        if self.train_data is None or self.test_data is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        X_train, y_train = self.get_features_and_labels(self.train_data)
        X_test, y_test = self.get_features_and_labels(self.test_data)
        
        info = {
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'num_features': X_train.shape[1],
            'train_classes': np.unique(y_train),
            'test_classes': np.unique(y_test),
            'signal_length': X_train.shape[1]
        }
        
        return info
