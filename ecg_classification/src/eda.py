"""Exploratory Data Analysis module."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ECGExploratoryAnalysis:
    """Perform comprehensive EDA on ECG data."""
    
    def __init__(self, output_dir='outputs/eda_plots'):
        """
        Initialize EDA module.
        
        Args:
            output_dir: Directory to save EDA plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def analyze_dataset(self, X, y, dataset_name='Dataset'):
        """
        Perform comprehensive dataset analysis.
        
        Args:
            X: Feature matrix (ECG signals)
            y: Labels
            dataset_name: Name for labeling plots
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Analyzing {dataset_name}")
        logger.info(f"{'='*60}")
        
        # Basic statistics
        logger.info(f"\nDataset Shape: {X.shape}")
        logger.info(f"Number of samples: {X.shape[0]}")
        logger.info(f"Signal length: {X.shape[1]} time steps")
        logger.info(f"Number of classes: {len(np.unique(y))}")
        
        # Class distribution
        unique, counts = np.unique(y, return_counts=True)
        logger.info(f"\nClass Distribution:")
        for cls, count in zip(unique, counts):
            percentage = (count / len(y)) * 100
            logger.info(f"  Class {int(cls)}: {count} samples ({percentage:.2f}%)")
        
        # Check for missing values
        missing = np.isnan(X).sum()
        logger.info(f"\nMissing values: {missing}")
        
        # Signal statistics
        logger.info(f"\nSignal Statistics:")
        logger.info(f"  Mean: {X.mean():.4f}")
        logger.info(f"  Std: {X.std():.4f}")
        logger.info(f"  Min: {X.min():.4f}")
        logger.info(f"  Max: {X.max():.4f}")
        
    def plot_class_distribution(self, y_train, y_test, binary=False):
        """
        Plot class distribution for training and test sets.
        
        Args:
            y_train: Training labels
            y_test: Test labels
            binary: Whether labels are binary (True) or multi-class (False)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Training set distribution
        unique_train, counts_train = np.unique(y_train, return_counts=True)
        axes[0].bar(unique_train, counts_train, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('Class', fontsize=12)
        axes[0].set_ylabel('Number of Samples', fontsize=12)
        axes[0].set_title('Training Set - Class Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add percentage labels
        for i, (cls, count) in enumerate(zip(unique_train, counts_train)):
            percentage = (count / len(y_train)) * 100
            axes[0].text(cls, count, f'{percentage:.1f}%', ha='center', va='bottom')
        
        # Test set distribution
        unique_test, counts_test = np.unique(y_test, return_counts=True)
        axes[1].bar(unique_test, counts_test, color='lightcoral', edgecolor='black')
        axes[1].set_xlabel('Class', fontsize=12)
        axes[1].set_ylabel('Number of Samples', fontsize=12)
        axes[1].set_title('Test Set - Class Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add percentage labels
        for i, (cls, count) in enumerate(zip(unique_test, counts_test)):
            percentage = (count / len(y_test)) * 100
            axes[1].text(cls, count, f'{percentage:.1f}%', ha='center', va='bottom')
        
        if binary:
            for ax in axes:
                ax.set_xticks([0, 1])
                ax.set_xticklabels(['Normal\n(0)', 'Abnormal\n(1)'])
        
        plt.tight_layout()
        filename = 'class_distribution_binary.png' if binary else 'class_distribution_multiclass.png'
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {self.output_dir / filename}")
        plt.close()
        
    def plot_sample_ecg_waveforms(self, X, y, n_samples=5):
        """
        Plot sample ECG waveforms for each class.
        
        Args:
            X: ECG signals
            y: Labels
            n_samples: Number of samples to plot per class
        """
        classes = np.unique(y)
        n_classes = len(classes)
        
        fig, axes = plt.subplots(n_classes, n_samples, figsize=(15, 3*n_classes))
        
        if n_classes == 1:
            axes = axes.reshape(1, -1)
        
        for i, cls in enumerate(classes):
            # Get samples for this class
            class_indices = np.where(y == cls)[0]
            sample_indices = np.random.choice(class_indices, n_samples, replace=False)
            
            for j, idx in enumerate(sample_indices):
                ax = axes[i, j] if n_classes > 1 else axes[j]
                ax.plot(X[idx], linewidth=1)
                
                if j == 0:
                    class_label = 'Normal' if cls == 0 else 'Abnormal'
                    ax.set_ylabel(f'{class_label}\n(Class {int(cls)})', fontsize=10, fontweight='bold')
                
                if i == 0:
                    ax.set_title(f'Sample {j+1}', fontsize=10)
                
                ax.grid(True, alpha=0.3)
                ax.set_xlim(0, len(X[idx]))
        
        fig.suptitle('Sample ECG Waveforms by Class', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'sample_ecg_waveforms.png', dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {self.output_dir / 'sample_ecg_waveforms.png'}")
        plt.close()
        
    def plot_signal_statistics(self, X, y):
        """
        Plot statistical properties of ECG signals.
        
        Args:
            X: ECG signals
            y: Labels
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        classes = np.unique(y)
        class_names = ['Normal' if c == 0 else 'Abnormal' for c in classes]
        
        # Mean signal per class
        for cls, name in zip(classes, class_names):
            class_signals = X[y == cls]
            mean_signal = class_signals.mean(axis=0)
            axes[0, 0].plot(mean_signal, label=f'{name} (Class {int(cls)})', linewidth=2)
        
        axes[0, 0].set_title('Average ECG Signal by Class', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Signal variance per class
        for cls, name in zip(classes, class_names):
            class_signals = X[y == cls]
            std_signal = class_signals.std(axis=0)
            axes[0, 1].plot(std_signal, label=f'{name} (Class {int(cls)})', linewidth=2)
        
        axes[0, 1].set_title('Signal Standard Deviation by Class', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Standard Deviation')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Distribution of signal means
        signal_means = X.mean(axis=1)
        for cls, name in zip(classes, class_names):
            class_means = signal_means[y == cls]
            axes[1, 0].hist(class_means, bins=50, alpha=0.6, label=f'{name} (Class {int(cls)})')
        
        axes[1, 0].set_title('Distribution of Signal Means', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Mean Amplitude')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Distribution of signal standard deviations
        signal_stds = X.std(axis=1)
        for cls, name in zip(classes, class_names):
            class_stds = signal_stds[y == cls]
            axes[1, 1].hist(class_stds, bins=50, alpha=0.6, label=f'{name} (Class {int(cls)})')
        
        axes[1, 1].set_title('Distribution of Signal Std Dev', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Standard Deviation')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'signal_statistics.png', dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {self.output_dir / 'signal_statistics.png'}")
        plt.close()
        
    def generate_eda_report(self, X_train, y_train, X_test, y_test):
        """
        Generate complete EDA report with all visualizations.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        logger.info("\n" + "="*60)
        logger.info("GENERATING COMPREHENSIVE EDA REPORT")
        logger.info("="*60 + "\n")
        
        # Analyze datasets
        self.analyze_dataset(X_train, y_train, 'Training Set')
        self.analyze_dataset(X_test, y_test, 'Test Set')
        
        # Generate visualizations
        logger.info("\nGenerating visualizations...")
        self.plot_class_distribution(y_train, y_test, binary=True)
        self.plot_sample_ecg_waveforms(X_train, y_train, n_samples=5)
        self.plot_signal_statistics(X_train, y_train)
        
        logger.info(f"\nEDA complete! All plots saved in: {self.output_dir}")
