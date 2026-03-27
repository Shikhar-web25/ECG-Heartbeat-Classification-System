# How to Extract and Use Trained Models in Your Project

## 📦 **Files You Need to Download**

Once training is complete, download these files from `/app/ecg_classification/models/`:

### **Essential Files:**
1. **`scaler.pkl`** - Preprocessor for normalizing ECG data (REQUIRED)
2. **`logistic_regression.pkl`** - Logistic Regression model
3. **`random_forest.pkl`** - Random Forest model (55 MB)
4. **`svm.pkl`** - Support Vector Machine model (will be created)
5. **`cnn_model.h5`** - 1D CNN deep learning model (will be created)

### **Which Model to Use?**
- **Best Overall Performance:** `cnn_model.h5` (1D CNN)
- **Fast Predictions:** `logistic_regression.pkl`
- **Good Balance:** `random_forest.pkl`
- **High Accuracy:** `svm.pkl`

---

## 📥 **How to Download the Models**

### **Option 1: Download Individual Files**
You can download each file directly from this interface once training is complete.

### **Option 2: Download All at Once (Zip)**
I can create a ZIP file with all models for easy download.

### **Option 3: Copy to Your Project**
If you have access to the file system, copy the entire `models/` folder.

---

## 💻 **How to Use the Models in Your Project**

### **Step 1: Install Required Libraries**

```bash
pip install numpy scikit-learn tensorflow
```

Or install all dependencies:
```bash
pip install -r requirements.txt
```

---

### **Step 2: Load a Traditional ML Model (Logistic Regression, Random Forest, SVM)**

```python
import joblib
import numpy as np

# Load the model and scaler
model = joblib.load('path/to/random_forest.pkl')
scaler = joblib.load('path/to/scaler.pkl')

# Prepare your ECG signal (187 time steps)
ecg_signal = np.array([...])  # Your 187-point ECG data
ecg_signal = ecg_signal.reshape(1, -1)  # Shape: (1, 187)

# IMPORTANT: Normalize the signal using the scaler
ecg_normalized = scaler.transform(ecg_signal)

# Make prediction
prediction = model.predict(ecg_normalized)[0]
probability = model.predict_proba(ecg_normalized)[0]

# Interpret result
if prediction == 0:
    print(f"Normal heartbeat (Confidence: {probability[0]*100:.1f}%)")
else:
    print(f"Abnormal heartbeat - Heart Failure detected! (Confidence: {probability[1]*100:.1f}%)")
```

---

### **Step 3: Load the CNN Model (Deep Learning)**

```python
import joblib
import numpy as np
from tensorflow import keras

# Load CNN model and scaler
cnn_model = keras.models.load_model('path/to/cnn_model.h5')
scaler = joblib.load('path/to/scaler.pkl')

# Prepare ECG signal (187 time steps)
ecg_signal = np.array([...])  # Your 187-point ECG data
ecg_signal = ecg_signal.reshape(1, -1)  # Shape: (1, 187)

# Normalize
ecg_normalized = scaler.transform(ecg_signal)

# Reshape for CNN: (samples, timesteps, features)
ecg_3d = ecg_normalized.reshape(1, 187, 1)

# Make prediction
probability = cnn_model.predict(ecg_3d, verbose=0)[0][0]
prediction = 1 if probability > 0.5 else 0

# Interpret result
if prediction == 0:
    print(f"Normal heartbeat (Confidence: {(1-probability)*100:.1f}%)")
else:
    print(f"Abnormal heartbeat - Heart Failure! (Confidence: {probability*100:.1f}%)")
```

---

## 🚀 **Complete Example: Real-time ECG Monitoring**

```python
import joblib
import numpy as np
from tensorflow import keras

class ECGHeartFailureDetector:
    """Real-time ECG heart failure detection system."""
    
    def __init__(self, model_path, scaler_path, model_type='cnn'):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to trained model (.pkl or .h5)
            scaler_path: Path to scaler (.pkl)
            model_type: 'cnn', 'rf', 'svm', or 'lr'
        """
        self.scaler = joblib.load(scaler_path)
        self.model_type = model_type
        
        if model_type == 'cnn':
            self.model = keras.models.load_model(model_path)
        else:
            self.model = joblib.load(model_path)
        
        print(f"✓ Loaded {model_type.upper()} model successfully!")
    
    def predict(self, ecg_signal):
        """
        Predict if ECG signal indicates heart failure.
        
        Args:
            ecg_signal: NumPy array of 187 ECG values
            
        Returns:
            dict with prediction, probability, and risk level
        """
        # Validate input
        if len(ecg_signal) != 187:
            raise ValueError(f"ECG signal must have 187 points, got {len(ecg_signal)}")
        
        # Reshape and normalize
        ecg_signal = np.array(ecg_signal).reshape(1, -1)
        ecg_normalized = self.scaler.transform(ecg_signal)
        
        # Predict based on model type
        if self.model_type == 'cnn':
            ecg_3d = ecg_normalized.reshape(1, 187, 1)
            prob_abnormal = self.model.predict(ecg_3d, verbose=0)[0][0]
            prediction = 1 if prob_abnormal > 0.5 else 0
        else:
            prediction = self.model.predict(ecg_normalized)[0]
            probs = self.model.predict_proba(ecg_normalized)[0]
            prob_abnormal = probs[1]
        
        # Determine risk level
        if prob_abnormal < 0.3:
            risk_level = "Low Risk"
        elif prob_abnormal < 0.7:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"
        
        return {
            'prediction': 'Abnormal' if prediction == 1 else 'Normal',
            'prediction_code': int(prediction),
            'probability_abnormal': float(prob_abnormal),
            'probability_normal': float(1 - prob_abnormal),
            'confidence': float(prob_abnormal if prediction == 1 else 1 - prob_abnormal),
            'risk_level': risk_level,
            'alert': prediction == 1 and prob_abnormal > 0.7
        }
    
    def batch_predict(self, ecg_signals):
        """
        Predict multiple ECG signals at once.
        
        Args:
            ecg_signals: NumPy array of shape (N, 187)
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for ecg in ecg_signals:
            results.append(self.predict(ecg))
        return results


# Usage Example
if __name__ == '__main__':
    # Initialize detector with best model (CNN)
    detector = ECGHeartFailureDetector(
        model_path='models/cnn_model.h5',
        scaler_path='models/scaler.pkl',
        model_type='cnn'
    )
    
    # Load your ECG data (example)
    ecg_data = np.random.randn(187)  # Replace with real ECG signal
    
    # Make prediction
    result = detector.predict(ecg_data)
    
    # Display result
    print("\n" + "="*50)
    print("ECG ANALYSIS RESULT")
    print("="*50)
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']*100:.1f}%")
    print(f"Risk Level: {result['risk_level']}")
    
    if result['alert']:
        print("\n⚠️  ALERT: High risk of heart failure detected!")
        print("    Immediate medical attention recommended.")
    
    print("="*50)
```

---

## 📊 **Batch Processing Example**

```python
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load('models/random_forest.pkl')
scaler = joblib.load('models/scaler.pkl')

# Load multiple ECG signals from CSV
ecg_data = pd.read_csv('your_ecg_data.csv', header=None)
X = ecg_data.iloc[:, :-1].values  # First 187 columns

# Normalize all signals
X_normalized = scaler.transform(X)

# Predict all at once
predictions = model.predict(X_normalized)
probabilities = model.predict_proba(X_normalized)

# Save results
results_df = pd.DataFrame({
    'prediction': predictions,
    'probability_normal': probabilities[:, 0],
    'probability_abnormal': probabilities[:, 1],
    'risk_level': ['High' if p[1] > 0.7 else 'Medium' if p[1] > 0.3 else 'Low' 
                   for p in probabilities]
})

results_df.to_csv('ecg_predictions.csv', index=False)
print(f"Processed {len(predictions)} ECG signals")
print(f"Abnormal cases detected: {sum(predictions)}")
```

---

## 🔧 **Integration with Web Application**

### **Flask API Example:**

```python
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model at startup
model = joblib.load('models/random_forest.pkl')
scaler = joblib.load('models/scaler.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for ECG prediction."""
    try:
        # Get ECG data from request
        data = request.get_json()
        ecg_signal = np.array(data['ecg_signal'])
        
        # Validate
        if len(ecg_signal) != 187:
            return jsonify({'error': 'ECG must have 187 points'}), 400
        
        # Preprocess and predict
        ecg_signal = ecg_signal.reshape(1, -1)
        ecg_normalized = scaler.transform(ecg_signal)
        
        prediction = int(model.predict(ecg_normalized)[0])
        probability = model.predict_proba(ecg_normalized)[0].tolist()
        
        return jsonify({
            'prediction': 'Abnormal' if prediction == 1 else 'Normal',
            'probability': {
                'normal': probability[0],
                'abnormal': probability[1]
            },
            'risk_level': 'High' if probability[1] > 0.7 else 'Medium' if probability[1] > 0.3 else 'Low'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

---

## 📱 **Mobile App Integration**

### **Convert Model for Mobile:**

```python
# Convert TensorFlow model to TensorFlow Lite (for mobile)
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model('models/cnn_model.h5')

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save
with open('models/cnn_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("Model converted for mobile deployment!")
```

---

## ⚠️ **Important Notes**

### **1. Always Use the Scaler!**
```python
# ❌ WRONG - Will give incorrect predictions
prediction = model.predict(raw_ecg_signal)

# ✅ CORRECT - Must normalize first
ecg_normalized = scaler.transform(raw_ecg_signal)
prediction = model.predict(ecg_normalized)
```

### **2. Input Shape Requirements:**

| Model Type | Input Shape | Notes |
|------------|-------------|-------|
| Logistic Regression | (n_samples, 187) | 2D array |
| Random Forest | (n_samples, 187) | 2D array |
| SVM | (n_samples, 187) | 2D array |
| **1D CNN** | (n_samples, 187, 1) | **3D array** |

### **3. ECG Signal Format:**
- Must be exactly **187 time steps**
- Values should be continuous (not categorical)
- Sampled at 125 Hz from MIT-BIH dataset

---

## 📦 **Package Your Model for Distribution**

Create a simple package:

```python
# setup.py
from setuptools import setup, find_packages

setup(
    name='ecg-heart-failure-detector',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.26.0',
        'scikit-learn>=1.4.0',
        'tensorflow>=2.15.0',
        'joblib>=1.3.0'
    ],
    package_data={
        'ecg_detector': ['models/*.pkl', 'models/*.h5']
    },
    author='Your Name',
    description='ECG-based heart failure detection system'
)
```

---

## 🎯 **Next Steps After Download**

1. **Download all model files** from `/app/ecg_classification/models/`
2. **Test locally** with the examples above
3. **Integrate into your project** using the detector class
4. **Deploy** as API, web app, or mobile application

---

## 📞 **Need Help?**

Check these files for more examples:
- `usage_examples.py` - 10 practical code examples
- `predict.py` - Command-line prediction script
- `README.md` - Complete documentation

---

**Model Location:** `/app/ecg_classification/models/`

**Download and use in any Python project!** 🚀
