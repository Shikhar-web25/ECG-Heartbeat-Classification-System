"""Model evaluation and comparison module."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ModelEvaluator:
    """Evaluate and compare multiple models."""

    def __init__(self, output_dir='outputs/evaluation_results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

    # =====================================================
    # MODEL EVALUATION
    # =====================================================
    def evaluate_model(self, model, X_test, y_test, model_name, is_cnn=False):

        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating {model_name}")
        logger.info(f"{'='*60}")

        # Predictions
        if is_cnn:
            y_pred_proba = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        logger.info("\nPerformance Metrics:")
        logger.info(f"Accuracy:  {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall:    {recall:.4f}")
        logger.info(f"F1-Score:  {f1:.4f}")
        logger.info(f"ROC-AUC:   {roc_auc:.4f}")

        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(
            y_test, y_pred,
            target_names=['Normal', 'Abnormal']
        ))

        return self.results[model_name]

    # =====================================================
    # CONFUSION MATRICES
    # =====================================================
    def plot_confusion_matrix(self, model_name):

        if model_name not in self.results:
            logger.error(f"No results for {model_name}")
            return

        cm = self.results[model_name]['confusion_matrix']

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=False,
            xticklabels=['Normal', 'Abnormal'],
            yticklabels=['Normal', 'Abnormal']
        )

        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(self.output_dir / filename, dpi=300)
        plt.close()

        logger.info(f"Saved: {self.output_dir / filename}")

    def plot_all_confusion_matrices(self):

        if not self.results:
            logger.warning("No models to plot!")
            return

        n_models = len(self.results)

        n_cols = 2 if n_models > 1 else 1
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(6 * n_cols, 5 * n_rows))

        if n_models == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for ax, (model_name, results) in zip(axes, self.results.items()):
            cm = results['confusion_matrix']

            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues',
                cbar=False,
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'],
                ax=ax
            )

            ax.set_title(f'{model_name}\nF1: {results["f1_score"]:.4f}')
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')

        # Hide empty plots
        for ax in axes[n_models:]:
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'all_confusion_matrices.png', dpi=300)
        plt.close()

        logger.info(f"Saved: {self.output_dir / 'all_confusion_matrices.png'}")

    # =====================================================
    # ROC CURVES
    # =====================================================
    def plot_roc_curves(self, y_test):

        plt.figure(figsize=(8, 6))

        for model_name, results in self.results.items():
            fpr, tpr, _ = roc_curve(y_test, results['y_pred_proba'])
            plt.plot(fpr, tpr,
                     label=f'{model_name} (AUC = {results["roc_auc"]:.4f})')

        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - All Models')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(self.output_dir / 'roc_curves.png', dpi=300)
        plt.close()

        logger.info(f"Saved: {self.output_dir / 'roc_curves.png'}")

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    def plot_metrics_comparison(self):

        if not self.results:
            logger.warning("No results to compare!")
            return

        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']

        data = []
        for model_name, results in self.results.items():
            data.append([results[m] for m in metrics])

        df = pd.DataFrame(data,
                          columns=metric_labels,
                          index=self.results.keys())

        df.plot(kind='bar', figsize=(10, 6))
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.ylim([0, 1.1])
        plt.xticks(rotation=45)
        plt.grid(axis='y')
        plt.tight_layout()

        plt.savefig(self.output_dir / 'metrics_comparison.png', dpi=300)
        plt.close()

        logger.info(f"Saved: {self.output_dir / 'metrics_comparison.png'}")

    # =====================================================
    # COMPARISON TABLE
    # =====================================================
    def create_comparison_table(self):

        if not self.results:
            logger.warning("No results available!")
            return None

        data = []
        for model_name, results in self.results.items():
            data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'ROC-AUC': results['roc_auc']
            })

        df = pd.DataFrame(data)
        df.to_csv(self.output_dir / 'model_comparison.csv', index=False)

        logger.info(f"Saved: {self.output_dir / 'model_comparison.csv'}")
        return df

    # =====================================================
    # BEST MODEL
    # =====================================================
    def identify_best_model(self):

        if not self.results:
            logger.warning("No results available!")
            return None, None

        best_model = max(self.results,
                         key=lambda x: self.results[x]['f1_score'])

        return best_model, self.results[best_model]

    # =====================================================
    # TRAINING HISTORY (CNN)
    # =====================================================
    def plot_training_history(self, history, model_name='1D CNN'):

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Loss
        axes[0, 0].plot(history.history['loss'])
        axes[0, 0].plot(history.history['val_loss'])
        axes[0, 0].set_title('Loss')

        # Accuracy
        axes[0, 1].plot(history.history['accuracy'])
        axes[0, 1].plot(history.history['val_accuracy'])
        axes[0, 1].set_title('Accuracy')

        # Precision
        if 'precision' in history.history:
            axes[1, 0].plot(history.history['precision'])
            axes[1, 0].plot(history.history['val_precision'])
        axes[1, 0].set_title('Precision')

        # Recall
        if 'recall' in history.history:
            axes[1, 1].plot(history.history['recall'])
            axes[1, 1].plot(history.history['val_recall'])
        axes[1, 1].set_title('Recall')

        plt.tight_layout()

        save_path = self.output_dir.parent / 'training_plots'
        save_path.mkdir(parents=True, exist_ok=True)

        plt.savefig(save_path / f'{model_name.lower().replace(" ", "_")}_training_history.png',
                    dpi=300)
        plt.close()

        logger.info(f"Saved training history plot.")
