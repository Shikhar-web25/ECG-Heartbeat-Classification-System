# ECG Heartbeat Classification

A comprehensive Machine Learning project for classifying ECG heartbeats as **Normal** or **Abnormal (Heart Failure)** using the MIT-BIH Arrhythmia Database from Kaggle.

## 🎯 Project Overview

This project implements multiple classification models to detect heart failure from ECG signals:
- **Traditional ML Models**: Logistic Regression, Random Forest, SVM
- **Deep Learning Model**: 1D Convolutional Neural Network (CNN)

The solution includes complete data analysis, preprocessing, model training, and comprehensive evaluation with visualizations.

## 📊 Dataset

**ECG Heartbeat Categorization Dataset** from Kaggle (MIT-BIH Arrhythmia Database)
- **Training samples**: 87,554 ECG signals
- **Test samples**: 21,892 ECG signals
- **Signal length**: 187 time steps per heartbeat
- **Classes**: 5 classes (0: Normal, 1-4: Various arrhythmias)
- **Binary Classification**: Class 0 = Normal, Classes 1-4 = Abnormal

### Dataset Structure
```
data/raw/
├── mitbih_train.csv  # Training data
└── mitbih_test.csv   # Test data
```

## 🏗️ Project Structure

```
ecg_classification/
├── data/
│   ├── raw/                  # Place dataset CSV files here
│   └── processed/            # Preprocessed data (auto-generated)
│
├── models/                   # Saved trained models
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── svm.pkl
│   ├── cnn_model.h5
│   └── scaler.pkl
│
├── outputs/                  # All visualizations and results
│   ├── eda_plots/           # Exploratory data analysis plots
│   ├── training_plots/      # Training history plots
│   └── evaluation_results/  # Model evaluation plots & comparison
│
├── src/                      # Source code modules
│   ├── __init__.py
│   ├── data_loader.py       # Data loading and preparation
│   ├── eda.py              # Exploratory data analysis
│   ├── preprocessing.py    # Data preprocessing pipeline
│   ├── models.py           # Model definitions (ML & DL)
│   └── evaluate.py         # Model evaluation and comparison
│
├── train.py                 # Main training script (RUN THIS!)
├── requirements.txt         # Python dependencies
└── README.md               # Project documentation
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd ecg_classification
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place the Kaggle ECG dataset files in the `data/raw/` directory:
- `mitbih_train.csv`
- `mitbih_test.csv`

### 3. Run Training Pipeline

```bash
python train.py
```

This single command will:
1. ✅ Load and analyze the dataset
2. ✅ Perform comprehensive EDA with visualizations
3. ✅ Preprocess and normalize ECG signals
4. ✅ Train all 4 models (Logistic Regression, Random Forest, SVM, 1D CNN)
5. ✅ Evaluate models with multiple metrics
6. ✅ Generate comparison reports and plots
7. ✅ Save all trained models

**Expected runtime**: 15-30 minutes (depending on hardware)

## 📈 Pipeline Stages

### Stage 1: Data Loading
- Load MIT-BIH dataset
- Extract features (187 ECG signal values) and labels
- Convert multi-class to binary classification
- Display dataset statistics

### Stage 2: Exploratory Data Analysis (EDA)
Generates the following visualizations:
- Class distribution (train/test sets)
- Sample ECG waveforms for each class
- Signal statistics (mean, std dev, distributions)

**Output**: `outputs/eda_plots/`

### Stage 3: Preprocessing
- **Normalization**: StandardScaler (zero mean, unit variance)
- **Train/Validation Split**: 85% train, 15% validation
- **Class Balance Check**: Analyze imbalance ratio
- **Data Reshaping**: Reshape for CNN input (samples, timesteps, 1)

### Stage 4: Model Training

#### Traditional ML Models
1. **Logistic Regression**
   - Hyperparameter tuning: C, penalty, solver
   - Cross-validation: 3-fold
   
2. **Random Forest**
   - Hyperparameter tuning: n_estimators, max_depth, min_samples_split
   - Cross-validation: 3-fold
   
3. **Support Vector Machine (SVM)**
   - Hyperparameter tuning: C, kernel, gamma
   - Cross-validation: 3-fold

#### Deep Learning Model
4. **1D Convolutional Neural Network**
   - Architecture:
     * 4 Conv1D blocks (64, 128, 256, 128 filters)
     * Batch Normalization after each conv layer
     * MaxPooling and Dropout for regularization
     * Global Average Pooling
     * 2 Dense layers (128, 64 units)
     * Output: Sigmoid activation (binary classification)
   - Optimizer: Adam (lr=0.001)
   - Loss: Binary Crossentropy
   - Early Stopping: Patience=10
   - Learning Rate Reduction: Factor=0.5, Patience=5
   - Epochs: Up to 50 (with early stopping)
   - Batch Size: 64

**Output**: `models/` directory

### Stage 5: Evaluation

All models evaluated on test set with:
- **Accuracy**: Overall correctness
- **Precision**: True Positive / (True Positive + False Positive)
- **Recall**: True Positive / (True Positive + False Negative)
- **F1-Score**: Harmonic mean of Precision and Recall
- **ROC-AUC**: Area under ROC curve

### Stage 6: Comparison & Visualization

Generated plots:
1. **Confusion Matrices**: For each model
2. **ROC Curves**: All models overlaid
3. **Metrics Comparison**: Bar chart of all metrics
4. **Training History**: Loss, accuracy, precision, recall (CNN)
5. **Comparison Table**: CSV file with all metrics

**Output**: `outputs/evaluation_results/`

### Stage 7: Best Model Selection

The pipeline automatically identifies the best model based on **F1-Score** and provides:
- Detailed performance metrics
- Explanation of why it performs best
- Suggestions for future improvements

## 📊 Expected Results

Based on the MIT-BIH dataset, typical performance:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.95 | ~0.92 | ~0.88 | ~0.90 | ~0.96 |
| Random Forest | ~0.97 | ~0.95 | ~0.93 | ~0.94 | ~0.98 |
| SVM | ~0.96 | ~0.94 | ~0.91 | ~0.92 | ~0.97 |
| **1D CNN** | **~0.98** | **~0.97** | **~0.96** | **~0.97** | **~0.99** |

**Expected Best Model**: 1D CNN (specifically designed for time-series data)

## 🔍 Why 1D CNN Performs Best

1. **Automatic Feature Learning**: Learns relevant features directly from raw ECG signals
2. **Temporal Pattern Recognition**: Convolutional layers capture local patterns in time-series
3. **Hierarchical Representation**: Multiple layers learn both simple and complex patterns
4. **Translation Invariance**: Detects patterns regardless of position in signal
5. **Regularization**: Dropout and Batch Normalization prevent overfitting

## 💡 Future Improvements

### 1. Model Enhancements
- **Deeper Architectures**: ResNet, DenseNet adaptations for 1D signals
- **Recurrent Networks**: LSTM/GRU for capturing long-term dependencies
- **Attention Mechanisms**: Focus on important signal regions
- **Hybrid Models**: Combine CNN + LSTM

### 2. Data Augmentation
- **Noise Addition**: Gaussian noise, baseline wander
- **Time Warping**: Stretch/compress signals
- **SMOTE**: Synthetic minority oversampling
- **Mixup**: Create convex combinations of samples

### 3. Feature Engineering
- **Frequency Domain**: FFT, Wavelet transforms
- **Statistical Features**: Entropy, kurtosis, skewness
- **Medical Features**: R-peak detection, HRV metrics, QRS duration

### 4. Ensemble Methods
- **Voting Classifier**: Combine predictions from all models
- **Stacking**: Use meta-learner on top of base models
- **Weighted Averaging**: Based on validation performance

### 5. Real-time Applications
- **Model Optimization**: Pruning, quantization for edge devices
- **Sliding Window**: Continuous ECG monitoring
- **Mobile Deployment**: TensorFlow Lite, ONNX conversion
- **Alert System**: Real-time abnormality detection

### 6. Clinical Validation
- **Multi-dataset Testing**: Test on different ECG databases
- **Cross-validation**: Validate across different hospitals/devices
- **Expert Review**: Collaborate with cardiologists
- **Explainability**: Grad-CAM, SHAP for interpretability

## 📝 Code Usage Examples

### Load a Saved Model

```python
import joblib
from tensorflow import keras

# Load traditional ML model
model = joblib.load('models/random_forest.pkl')

# Load CNN model
cnn_model = keras.models.load_model('models/cnn_model.h5')

# Load scaler
scaler = joblib.load('models/scaler.pkl')
```

### Make Predictions

```python
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Prepare new ECG signal (187 time steps)
new_signal = np.array([...])  # Your ECG signal
new_signal = new_signal.reshape(1, -1)

# Normalize
new_signal_scaled = scaler.transform(new_signal)

# Predict
prediction = model.predict(new_signal_scaled)
probability = model.predict_proba(new_signal_scaled)

print(f"Prediction: {'Abnormal' if prediction[0] == 1 else 'Normal'}")
print(f"Probability: {probability[0][1]:.2%}")
```

## 🛠️ Requirements

- Python 3.8+
- NumPy >= 1.26.0
- Pandas >= 2.2.0
- Matplotlib >= 3.8.0
- Seaborn >= 0.13.0
- Scikit-learn >= 1.4.0
- TensorFlow >= 2.15.0
- Keras >= 3.0.0

See `requirements.txt` for complete list.

## 📖 Module Documentation

### `data_loader.py`
- `ECGDataLoader`: Load and prepare MIT-BIH dataset
  - `load_data()`: Load train/test CSV files
  - `get_features_and_labels()`: Split into X and y
  - `convert_to_binary()`: Multi-class → binary classification
  - `get_dataset_info()`: Dataset statistics

### `eda.py`
- `ECGExploratoryAnalysis`: Comprehensive data analysis
  - `analyze_dataset()`: Print statistics
  - `plot_class_distribution()`: Visualize class balance
  - `plot_sample_ecg_waveforms()`: Plot example signals
  - `plot_signal_statistics()`: Statistical visualizations
  - `generate_eda_report()`: Complete EDA pipeline

### `preprocessing.py`
- `ECGPreprocessor`: Data preprocessing utilities
  - `normalize_signals()`: StandardScaler normalization
  - `create_validation_split()`: Train/val split
  - `reshape_for_cnn()`: Reshape for CNN input
  - `check_class_balance()`: Analyze class distribution
  - `save_scaler()` / `load_scaler()`: Persist scaler

### `models.py`
- `TraditionalMLModels`: Train ML models
  - `train_logistic_regression()`: Train LR with tuning
  - `train_random_forest()`: Train RF with tuning
  - `train_svm()`: Train SVM with tuning
  - `save_model()`: Save trained model
  
- `CNN1DModel`: Build and train 1D CNN
  - `build_model()`: Construct CNN architecture
  - `train()`: Train with early stopping
  - `save_model()` / `load_model()`: Persist model

### `evaluate.py`
- `ModelEvaluator`: Comprehensive model evaluation
  - `evaluate_model()`: Calculate all metrics
  - `plot_confusion_matrix()`: Plot CM for one model
  - `plot_all_confusion_matrices()`: Grid of all CMs
  - `plot_roc_curves()`: ROC curves for all models
  - `plot_metrics_comparison()`: Bar chart comparison
  - `create_comparison_table()`: Export CSV table
  - `identify_best_model()`: Find top performer
  - `plot_training_history()`: Plot CNN training curves

## 🎓 Learning Outcomes

This project demonstrates:
1. ✅ End-to-end ML pipeline implementation
2. ✅ Working with time-series medical data
3. ✅ Traditional ML vs Deep Learning comparison
4. ✅ Hyperparameter tuning best practices
5. ✅ Model evaluation with multiple metrics
6. ✅ Data visualization and reporting
7. ✅ Production-ready code structure
8. ✅ Model persistence and deployment preparation

## 🤝 Contributing

This is a student/educational project. Suggestions for improvements:
- Open an issue for bugs or feature requests
- Submit pull requests for enhancements
- Share results on different ECG datasets

## 📄 License

MIT License - feel free to use for educational purposes

## 🙏 Acknowledgments

- **Dataset**: MIT-BIH Arrhythmia Database via Kaggle
- **Inspiration**: Real-world medical ML applications
- **Libraries**: Scikit-learn, TensorFlow, Keras communities

## 📧 Contact

For questions or feedback about this project, please open an issue on the repository.

---

**Happy Learning! 🎉**

*Built with ❤️ for ML Education*
