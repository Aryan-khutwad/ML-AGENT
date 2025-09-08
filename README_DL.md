# Deep Learning Studio Backend

A complete FastAPI backend for training and deploying deep learning models with TensorFlow/Keras.

## 🏗️ Project Structure

```
project/
├── datasets/            # Store uploaded CSV files
├── models/              # Store trained models (.h5)
├── src/
│   ├── dataset.py       # Load & preprocess CSV dataset
│   ├── train.py         # Model training logic
│   └── predict.py       # Inference logic
├── api.py               # FastAPI server with endpoints
├── requirements_dl.txt  # Python dependencies
└── README_DL.md         # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements_dl.txt
```

### 2. Start the Server
```bash
python api.py
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### Upload Dataset
```http
POST /upload
Content-Type: multipart/form-data

# Upload CSV file for training
```

### Train Model
```http
POST /train
Content-Type: application/json

{
  "dataset_filename": "your_dataset.csv",
  "target_column": "target",
  "epochs": 50,
  "batch_size": 32,
  "learning_rate": 0.001,
  "architecture": "mlp"
}
```

### Make Prediction
```http
POST /predict
Content-Type: application/json

{
  "model_name": "neural_network_classifier",
  "features": {
    "feature1": 1.5,
    "feature2": 2.3,
    "feature3": 0.8
  }
}
```

### List Models
```http
GET /models
```

### List Datasets
```http
GET /datasets
```

## 🧠 Model Architectures

### MLP (Multi-Layer Perceptron)
- 3 hidden layers: 128 → 64 → 32 neurons
- ReLU activation, Dropout (0.3)
- Good for most tabular data

### Deep MLP
- 4 hidden layers: 256 → 128 → 64 → 32 neurons
- Batch normalization + Dropout
- Better for complex patterns

## 🔧 Features

- **Automatic preprocessing**: Handles missing values, categorical encoding
- **Train/test split**: 80/20 split with stratification
- **Model saving**: Saves to `models/neural_network_classifier.h5`
- **Metadata tracking**: Stores training config and performance
- **Batch predictions**: Support for multiple predictions at once
- **Error handling**: Comprehensive error messages and validation

## 📊 Workflow Example

1. **Upload Dataset**
   ```python
   # Upload your CSV file
   files = {'file': open('data.csv', 'rb')}
   response = requests.post('http://localhost:8000/upload', files=files)
   ```

2. **Train Model**
   ```python
   train_config = {
       "dataset_filename": "uploaded_file.csv",
       "target_column": "target",
       "epochs": 100,
       "batch_size": 64,
       "learning_rate": 0.001,
       "architecture": "deep_mlp"
   }
   response = requests.post('http://localhost:8000/train', json=train_config)
   ```

3. **Make Predictions**
   ```python
   prediction_data = {
       "model_name": "neural_network_classifier",
       "features": {"feature1": 1.0, "feature2": 2.0}
   }
   response = requests.post('http://localhost:8000/predict', json=prediction_data)
   ```

## 🛠️ Technical Details

- **Framework**: TensorFlow/Keras for neural networks
- **Preprocessing**: StandardScaler for features, LabelEncoder for targets
- **Optimization**: Adam optimizer with configurable learning rate
- **Callbacks**: Early stopping and learning rate reduction
- **Validation**: 20% of data reserved for testing
- **Storage**: Models saved as .h5 files with JSON metadata

## 🔍 API Documentation

Visit `http://localhost:8000/docs` for interactive API documentation (Swagger UI).

## 📈 Model Performance

The API tracks and returns:
- Training accuracy and loss
- Validation accuracy and loss
- Test set performance
- Training history for visualization
- Model configuration and metadata
