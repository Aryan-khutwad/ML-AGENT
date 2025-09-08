"""
FastAPI server for Deep Learning Studio
Provides endpoints for dataset upload, model training, and predictions
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import os
import shutil
import uuid
from datetime import datetime

# Import our custom modules
from src.dataset import DatasetProcessor
from src.train import DeepLearningTrainer
from src.predict import DeepLearningPredictor
from backend.facial_analysis import analyze_facial_emotions, analyze_facial_features, detect_micro_expressions

# Initialize FastAPI app
app = FastAPI(
    title="Deep Learning Studio API",
    description="Backend API for training and deploying deep learning models",
    version="1.0.0"
)

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Create directories if they don't exist
os.makedirs("datasets", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Global instances
dataset_processor = DatasetProcessor()
trainer = DeepLearningTrainer()
predictor = DeepLearningPredictor()

# Pydantic models for request/response validation
class TrainRequest(BaseModel):
    dataset_filename: str
    target_column: str
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    architecture: str = "mlp"  # "mlp" or "deep_mlp"

class PredictRequest(BaseModel):
    model_name: str = "neural_network_classifier"
    features: Dict[str, float]

class PredictBatchRequest(BaseModel):
    model_name: str = "neural_network_classifier"
    features_batch: List[Dict[str, float]]

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Deep Learning Studio API",
        "version": "1.0.0",
        "endpoints": {
            "upload": "POST /upload - Upload CSV dataset",
            "train": "POST /train - Train deep learning model",
            "predict": "POST /predict - Make single prediction",
            "predict_batch": "POST /predict/batch - Make batch predictions",
            "models": "GET /models - List available models",
            "dataset_info": "GET /dataset/{filename} - Get dataset information"
        }
    }

@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload CSV dataset for training
    
    Args:
        file: CSV file upload
        
    Returns:
        JSON response with upload status and dataset info
    """
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are supported")
        
        # Generate unique filename to avoid conflicts
        file_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file_id}_{file.filename}"
        file_path = os.path.join("datasets", filename)
        
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"📁 File uploaded: {filename}")
        
        # Load and analyze dataset
        df = dataset_processor.load_csv(file_path)
        dataset_info = dataset_processor.get_dataset_info(df)
        
        return {
            "success": True,
            "message": "Dataset uploaded successfully",
            "filename": filename,
            "original_filename": file.filename,
            "file_path": file_path,
            "dataset_info": dataset_info
        }
        
    except Exception as e:
        print(f"❌ Upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/train")
async def train_model(request: TrainRequest):
    """
    Train deep learning model on uploaded dataset
    
    Args:
        request: Training configuration (dataset, target, hyperparameters)
        
    Returns:
        JSON response with training results and model info
    """
    try:
        # Validate dataset file exists
        dataset_path = os.path.join("datasets", request.dataset_filename)
        if not os.path.exists(dataset_path):
            raise HTTPException(status_code=404, detail=f"Dataset file not found: {request.dataset_filename}")
        
        print(f"🚀 Starting training with configuration:")
        print(f"   Dataset: {request.dataset_filename}")
        print(f"   Target: {request.target_column}")
        print(f"   Architecture: {request.architecture}")
        print(f"   Epochs: {request.epochs}, Batch Size: {request.batch_size}")
        print(f"   Learning Rate: {request.learning_rate}")
        
        # Load and preprocess dataset
        df = dataset_processor.load_csv(dataset_path)
        X_train, X_test, y_train, y_test = dataset_processor.preprocess_data(
            df, request.target_column
        )
        
        # Train model
        training_result = trainer.train_model(
            X_train, X_test, y_train, y_test,
            epochs=request.epochs,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate,
            architecture=request.architecture
        )
        
        if not training_result['success']:
            raise HTTPException(status_code=500, detail=training_result['error'])
        
        # Save trained model
        save_result = trainer.save_model("neural_network_classifier")
        
        if not save_result['success']:
            raise HTTPException(status_code=500, detail=save_result['error'])
        
        # Get training summary
        training_summary = trainer.get_training_summary()
        
        return {
            "success": True,
            "message": "Model trained and saved successfully",
            "training_results": training_result,
            "save_info": save_result,
            "training_summary": training_summary,
            "model_name": "neural_network_classifier"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/predict")
async def make_prediction(request: PredictRequest):
    """
    Make single prediction using trained model
    
    Args:
        request: Prediction request with model name and input features
        
    Returns:
        JSON response with prediction result
    """
    try:
        # Load model if not already loaded
        load_result = predictor.load_model(request.model_name)
        if not load_result['success']:
            raise HTTPException(status_code=404, detail=load_result['error'])
        
        # Make prediction
        prediction_result = predictor.predict(request.features)
        
        if not prediction_result['success']:
            raise HTTPException(status_code=500, detail=prediction_result['error'])
        
        return {
            "success": True,
            "prediction": prediction_result['result'],
            "model_info": prediction_result['model_info'],
            "input_features": request.features
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def make_batch_prediction(request: PredictBatchRequest):
    """
    Make batch predictions using trained model
    
    Args:
        request: Batch prediction request with model name and input features
        
    Returns:
        JSON response with batch prediction results
    """
    try:
        # Load model if not already loaded
        load_result = predictor.load_model(request.model_name)
        if not load_result['success']:
            raise HTTPException(status_code=404, detail=load_result['error'])
        
        # Convert batch features to numpy array
        import numpy as np
        feature_arrays = []
        for features in request.features_batch:
            feature_arrays.append(list(features.values()))
        
        batch_array = np.array(feature_arrays)
        
        # Make batch prediction
        prediction_result = predictor.predict_batch(batch_array)
        
        if not prediction_result['success']:
            raise HTTPException(status_code=500, detail=prediction_result['error'])
        
        return {
            "success": True,
            "predictions": prediction_result['results'],
            "batch_size": prediction_result['batch_size'],
            "model_info": prediction_result['model_info']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/models")
async def list_models():
    """
    List all available trained models
    
    Returns:
        JSON response with list of available models
    """
    try:
        models_info = predictor.list_available_models()
        return {
            "success": True,
            "models": models_info['models'],
            "count": models_info['count']
        }
        
    except Exception as e:
        print(f"❌ Failed to list models: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")

@app.get("/models/{model_name}")
async def get_model_info(model_name: str):
    """
    Get detailed information about a specific model
    
    Args:
        model_name: Name of the model
        
    Returns:
        JSON response with model information
    """
    try:
        # Load model to get info
        load_result = predictor.load_model(model_name)
        if not load_result['success']:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")
        
        model_info = predictor.get_model_info()
        
        return {
            "success": True,
            "model_info": model_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Failed to get model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@app.get("/datasets")
async def list_datasets():
    """
    List all uploaded datasets
    
    Returns:
        JSON response with list of available datasets
    """
    try:
        datasets_dir = "datasets"
        datasets = []
        
        if os.path.exists(datasets_dir):
            for file in os.listdir(datasets_dir):
                if file.endswith('.csv'):
                    file_path = os.path.join(datasets_dir, file)
                    file_size = os.path.getsize(file_path)
                    
                    # Try to get dataset info
                    try:
                        df = dataset_processor.load_csv(file_path)
                        dataset_info = dataset_processor.get_dataset_info(df)
                        
                        datasets.append({
                            "filename": file,
                            "size_mb": round(file_size / (1024*1024), 2),
                            "rows": dataset_info['shape'][0],
                            "columns": dataset_info['shape'][1],
                            "column_names": dataset_info['columns']
                        })
                    except:
                        # If analysis fails, just include basic info
                        datasets.append({
                            "filename": file,
                            "size_mb": round(file_size / (1024*1024), 2),
                            "status": "analysis_failed"
                        })
        
        return {
            "success": True,
            "datasets": datasets,
            "count": len(datasets)
        }
        
    except Exception as e:
        print(f"❌ Failed to list datasets: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list datasets: {str(e)}")

@app.get("/datasets/{filename}")
async def get_dataset_info(filename: str):
    """
    Get detailed information about a specific dataset
    
    Args:
        filename: Name of the dataset file
        
    Returns:
        JSON response with dataset information
    """
    try:
        dataset_path = os.path.join("datasets", filename)
        if not os.path.exists(dataset_path):
            raise HTTPException(status_code=404, detail=f"Dataset not found: {filename}")
        
        # Load and analyze dataset
        df = dataset_processor.load_csv(dataset_path)
        dataset_info = dataset_processor.get_dataset_info(df)
        
        return {
            "success": True,
            "filename": filename,
            "dataset_info": dataset_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Failed to get dataset info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get dataset info: {str(e)}")

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    
    Returns:
        JSON response with API health status
    """
    return {
        "status": "healthy",
        "message": "Deep Learning Studio API is running",
        "timestamp": datetime.now().isoformat(),
        "directories": {
            "datasets": os.path.exists("datasets"),
            "models": os.path.exists("models")
        }
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"success": False, "error": "Resource not found"}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal server error"}
    )

# Facial Analysis Endpoints
@app.post("/api/facial-analysis/analyze")
async def analyze_facial_photo(
    image: UploadFile = File(...),
    analysis_type: str = Form("comprehensive")
):
    """
    Analyze facial emotions, confidence, and attributes from uploaded photo
    
    Args:
        image: Image file upload
        analysis_type: Type of analysis ('emotions', 'confidence', 'comprehensive')
        
    Returns:
        JSON response with facial analysis results
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Only image files are supported")
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        filename = f"facial_analysis_{file_id}_{image.filename}"
        file_path = os.path.join("backend/uploads", filename)
        
        # Create uploads directory if it doesn't exist
        os.makedirs("backend/uploads", exist_ok=True)
        
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        print(f"📸 Analyzing facial photo: {filename}")
        
        # Perform facial analysis based on type
        if analysis_type == "emotions":
            result = analyze_facial_emotions(file_path)
        elif analysis_type == "confidence":
            result = analyze_facial_features(file_path)
        else:  # comprehensive
            result = analyze_facial_features(file_path)
        
        # Clean up uploaded file
        try:
            os.remove(file_path)
        except:
            pass
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        # Format response to match frontend expectations
        if result.get("success"):
            response = {
                "success": True,
                "confidence_score": result.get("confidence_score", 0.5),
                "dominant_emotion": result.get("dominant_emotion", "neutral"),
                "emotions": result.get("emotions", {}),
                "confidence_indicators": result.get("confidence_indicators", {}),
                "facial_attributes": result.get("facial_attributes", {}),
                "num_faces_detected": 1
            }
        else:
            response = result
            
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Facial analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Facial analysis failed: {str(e)}")

@app.post("/api/facial-analysis/micro-expressions")
async def analyze_micro_expressions(
    image: UploadFile = File(...)
):
    """
    Analyze micro-expressions and subtle confidence indicators
    
    Args:
        image: Image file upload
        
    Returns:
        JSON response with micro-expression analysis
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Only image files are supported")
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        filename = f"micro_expr_{file_id}_{image.filename}"
        file_path = os.path.join("backend/uploads", filename)
        
        # Create uploads directory if it doesn't exist
        os.makedirs("backend/uploads", exist_ok=True)
        
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        print(f"🔬 Analyzing micro-expressions: {filename}")
        
        # Perform micro-expression analysis
        result = detect_micro_expressions(file_path)
        
        # Clean up uploaded file
        try:
            os.remove(file_path)
        except:
            pass
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
            
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Micro-expression analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Micro-expression analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting Deep Learning Studio API...")
    print("📊 Available endpoints:")
    print("   POST /upload - Upload CSV dataset")
    print("   POST /train - Train deep learning model")
    print("   POST /predict - Make single prediction")
    print("   POST /predict/batch - Make batch predictions")
    print("   GET /models - List available models")
    print("   GET /datasets - List uploaded datasets")
    print("   POST /api/facial-analysis/analyze - Analyze facial photos")
    print("   POST /api/facial-analysis/micro-expressions - Analyze micro-expressions")
    print("   GET /health - Health check")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
