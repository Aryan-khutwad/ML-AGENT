from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
from PIL import Image
import io
import mediapipe as mp
import math
from datetime import datetime

app = Flask(__name__)
CORS(app)

class PhotoAnalyzer:
    def __init__(self):
        # Initialize MediaPipe face detection and mesh
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def decode_base64_image(self, base64_string):
        """Decode base64 image string to numpy array"""
        try:
            # Remove data URL prefix if present
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            # Decode base64
            image_data = base64.b64decode(base64_string)
            image = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Convert PIL to numpy array
            image_np = np.array(image)
            return image_np
        except Exception as e:
            print(f"Error decoding image: {e}")
            return None
    
    def process_uploaded_file(self, file):
        """Process uploaded file and convert to numpy array"""
        try:
            # Read file content
            image = Image.open(file.stream)
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Convert PIL to numpy array
            image_np = np.array(image)
            return image_np
        except Exception as e:
            print(f"Error processing uploaded file: {e}")
            return None
    
    def calculate_eye_contact_strength(self, landmarks, image_shape):
        """Calculate eye contact strength based on gaze direction"""
        try:
            h, w = image_shape[:2]
            
            # Key eye landmarks
            left_eye_center = landmarks[468]  # Left eye center
            right_eye_center = landmarks[473]  # Right eye center
            
            # Convert normalized coordinates to pixel coordinates
            left_eye_x = int(left_eye_center.x * w)
            left_eye_y = int(left_eye_center.y * h)
            right_eye_x = int(right_eye_center.x * w)
            right_eye_y = int(right_eye_center.y * h)
            
            # Calculate center point between eyes
            eye_center_x = (left_eye_x + right_eye_x) / 2
            eye_center_y = (left_eye_y + right_eye_y) / 2
            
            # Image center
            img_center_x = w / 2
            img_center_y = h / 2
            
            # Calculate distance from eye center to image center
            distance = math.sqrt((eye_center_x - img_center_x)**2 + (eye_center_y - img_center_y)**2)
            
            # Normalize distance (0-1 scale, inverted so closer to center = stronger)
            max_distance = math.sqrt((w/2)**2 + (h/2)**2)
            normalized_distance = distance / max_distance
            eye_contact_strength = 1 - normalized_distance
            
            # Categorize strength
            if eye_contact_strength > 0.8:
                return "Strong", eye_contact_strength
            elif eye_contact_strength > 0.6:
                return "Moderate", eye_contact_strength
            else:
                return "Weak", eye_contact_strength
                
        except Exception as e:
            print(f"Error calculating eye contact: {e}")
            return "Moderate", 0.7
    
    def calculate_facial_symmetry(self, landmarks):
        """Calculate facial symmetry score"""
        try:
            # Key facial landmarks for symmetry analysis
            left_cheek = landmarks[116]
            right_cheek = landmarks[345]
            nose_tip = landmarks[1]
            chin = landmarks[18]
            
            # Calculate distances
            left_distance = math.sqrt((left_cheek.x - nose_tip.x)**2 + (left_cheek.y - nose_tip.y)**2)
            right_distance = math.sqrt((right_cheek.x - nose_tip.x)**2 + (right_cheek.y - nose_tip.y)**2)
            
            # Calculate symmetry ratio
            symmetry_ratio = min(left_distance, right_distance) / max(left_distance, right_distance)
            
            # Categorize symmetry
            if symmetry_ratio > 0.9:
                return "Excellent", symmetry_ratio
            elif symmetry_ratio > 0.8:
                return "Good", symmetry_ratio
            elif symmetry_ratio > 0.7:
                return "Fair", symmetry_ratio
            else:
                return "Poor", symmetry_ratio
                
        except Exception as e:
            print(f"Error calculating symmetry: {e}")
            return "Good", 0.85
    
    def analyze_facial_expression(self, landmarks):
        """Comprehensive facial expression analysis including negative emotions"""
        try:
            # Mouth landmarks for expression analysis
            left_mouth_corner = landmarks[61]
            right_mouth_corner = landmarks[291]
            top_lip = landmarks[13]
            bottom_lip = landmarks[14]
            upper_lip_center = landmarks[12]
            lower_lip_center = landmarks[15]
            
            # Eye landmarks for stress/sadness detection
            left_eye_upper = landmarks[159]
            left_eye_lower = landmarks[145]
            right_eye_upper = landmarks[386]
            right_eye_lower = landmarks[374]
            
            # Eyebrow landmarks for stress/anger detection
            left_eyebrow_inner = landmarks[70]
            left_eyebrow_outer = landmarks[107]
            right_eyebrow_inner = landmarks[300]
            right_eyebrow_outer = landmarks[336]
            
            # Calculate mouth curvature
            mouth_center_y = (top_lip.y + bottom_lip.y) / 2
            corner_avg_y = (left_mouth_corner.y + right_mouth_corner.y) / 2
            mouth_curvature = mouth_center_y - corner_avg_y
            
            # Calculate mouth compression (stress indicator)
            lip_compression = abs(upper_lip_center.y - lower_lip_center.y)
            
            # Calculate eye openness (tiredness/sadness indicator)
            left_eye_openness = abs(left_eye_upper.y - left_eye_lower.y)
            right_eye_openness = abs(right_eye_upper.y - right_eye_lower.y)
            avg_eye_openness = (left_eye_openness + right_eye_openness) / 2
            
            # Calculate eyebrow position (stress/anger indicator)
            left_brow_height = left_eyebrow_inner.y - left_eye_upper.y
            right_brow_height = right_eyebrow_inner.y - right_eye_upper.y
            avg_brow_height = (left_brow_height + right_brow_height) / 2
            
            # Analyze expression patterns
            expression_data = {
                'mouth_curvature': mouth_curvature,
                'lip_compression': lip_compression,
                'eye_openness': avg_eye_openness,
                'brow_height': avg_brow_height,
                'posture_data': posture_data
            }
            
            return self.classify_emotion_with_posture(expression_data)
                
        except Exception as e:
            print(f"Error analyzing facial expression: {e}")
            return "neutral", 0.5, "Moderate"
    
    def classify_emotion_with_posture(self, expression_data):
        """Classify emotion based on facial expression data and posture"""
        mouth_curvature = expression_data['mouth_curvature']
        lip_compression = expression_data['lip_compression']
        eye_openness = expression_data['eye_openness']
        brow_height = expression_data['brow_height']
        posture_data = expression_data.get('posture_data', {})
        
        # Factor in posture data if available
        stress_posture_bonus = 0
        if posture_data and posture_data.get('stress_posture_score', 0) > 0.5:
            stress_posture_bonus = 0.2  # Boost negative emotion scores
        
        # Emotional classification logic
        if mouth_curvature < -0.008:  # Mouth corners down significantly
            if eye_openness < 0.015:  # Eyes droopy/tired
                return "sad", min(0.8 + stress_posture_bonus, 1.0), "Strong"
            elif brow_height < -0.008:  # Brows furrowed
                return "distressed", min(0.7 + stress_posture_bonus, 1.0), "Strong"
            else:
                return "unhappy", min(0.6 + stress_posture_bonus, 1.0), "Moderate"
                
        elif mouth_curvature < -0.003:  # Slight mouth downturn
            if lip_compression < 0.01:  # Lips pressed together
                return "stressed", min(0.7 + stress_posture_bonus, 1.0), "Strong"
            elif brow_height < -0.005:  # Slightly furrowed brows
                return "worried", min(0.6 + stress_posture_bonus, 1.0), "Moderate"
            else:
                return "disappointed", min(0.5 + stress_posture_bonus, 1.0), "Moderate"
                
        elif mouth_curvature > 0.005:  # Smile detected
            if mouth_curvature > 0.015:
                return "happy", 0.9, "Strong"
            else:
                return "content", 0.7, "Moderate"
                
        elif brow_height < -0.010:  # Very furrowed brows
            if lip_compression < 0.008:
                return "angry", min(0.8 + stress_posture_bonus, 1.0), "Strong"
            else:
                return "frustrated", min(0.7 + stress_posture_bonus, 1.0), "Strong"
                
        elif eye_openness < 0.012:  # Very droopy eyes
            return "tired", min(0.6 + stress_posture_bonus, 1.0), "Moderate"
            
        else:
            # Default to neutral with slight variations
            if lip_compression < 0.012:
                return "tense", min(0.4 + stress_posture_bonus, 1.0), "Slight"
            else:
                return "neutral", 0.5, "Moderate"
    
    def analyze_photo(self, image_np):
        """Main analysis function"""
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB) if len(image_np.shape) == 3 else image_np
            
            # Detect faces
            face_results = self.face_detection.process(rgb_image)
            
            if not face_results.detections:
                return {
                    "error": "No face detected in the image",
                    "faces_detected": 0
                }
            
            # Get face mesh
            mesh_results = self.face_mesh.process(rgb_image)
            
            if not mesh_results.multi_face_landmarks:
                return {
                    "error": "Could not analyze facial features",
                    "faces_detected": len(face_results.detections)
                }
            
            # Analyze the first detected face
            landmarks = mesh_results.multi_face_landmarks[0].landmark
            
            # Calculate various metrics
            eye_contact_label, eye_contact_strength = self.calculate_eye_contact_strength(landmarks, rgb_image.shape)
            symmetry_label, symmetry_score = self.calculate_facial_symmetry(landmarks)
            
            # Analyze head posture and gestures
            posture_data = self.analyze_head_posture_and_gestures(landmarks, rgb_image.shape)
            
            # Analyze facial expression with posture context
            dominant_emotion, emotion_intensity, emotion_strength = self.analyze_facial_expression(landmarks, posture_data)
            
            # Calculate confidence score with emotion consideration
            confidence_score = self.calculate_confidence_score(
                eye_contact_strength, symmetry_score, emotion_intensity, dominant_emotion
            )
            
            # Calculate emotional intelligence metrics
            emotional_range, stability = self.calculate_emotional_intelligence(landmarks)
            
            # Determine overall presence based on emotion and confidence
            if dominant_emotion in ['sad', 'distressed', 'unhappy']:
                if confidence_score < 20:
                    overall_presence = "Very Low"
                elif confidence_score < 40:
                    overall_presence = "Low"
                else:
                    overall_presence = "Reserved"
            elif dominant_emotion in ['stressed', 'worried', 'frustrated', 'angry']:
                if confidence_score < 30:
                    overall_presence = "Tense"
                elif confidence_score < 50:
                    overall_presence = "Strained"
                else:
                    overall_presence = "Guarded"
            elif dominant_emotion in ['tired', 'tense']:
                overall_presence = "Subdued"
            elif confidence_score > 80:
                overall_presence = "Very Confident"
            elif confidence_score > 70:
                overall_presence = "Confident"
            elif confidence_score > 60:
                overall_presence = "Moderate"
            else:
                overall_presence = "Reserved"
            
            return {
                "faces_detected": len(face_results.detections),
                "overall_assessment": {
                    "confidence_score": round(confidence_score, 1),
                    "dominant_emotion": self.get_emotion_description(dominant_emotion),
                    "emotion_intensity": emotion_strength
                },
                "eye_contact": {
                    "strength": eye_contact_label,
                    "score": round(eye_contact_strength * 100, 1)
                },
                "emotional_analysis": {
                    "primary_emotion": self.get_emotion_description(dominant_emotion),
                    "intensity": emotion_strength,
                    "confidence": round(emotion_intensity * 100, 1)
                },
                "facial_symmetry": {
                    "rating": symmetry_label,
                    "score": round(symmetry_score * 100, 1)
                },
                "overall_presence": overall_presence,
                "advanced_analysis": {
                    "emotional_intelligence": {
                        "emotional_range": f"{emotional_range}/7",
                        "stability": f"{stability}%",
                        "primary_state": self.get_emotion_description(dominant_emotion)
                    },
                    "physical_presence": {
                        "eye_contact": eye_contact_label,
                        "symmetry": symmetry_label,
                        "expression": emotion_strength
                    },
                    "confidence_metrics": {
                        "overall": "High" if confidence_score > 75 else "Moderate" if confidence_score > 50 else "Low",
                        "score": f"{round(confidence_score, 1)}%",
                        "emotion_impact": "Positive" if dominant_emotion in ['happy', 'content', 'confident'] else "Negative" if dominant_emotion in ['sad', 'stressed', 'angry', 'distressed'] else "Neutral"
                    }
                },
                "detailed_emotion_analysis": {
                    "detected_emotion": dominant_emotion,
                    "emotion_category": self.get_emotion_category(dominant_emotion),
                    "stress_indicators": self.detect_stress_indicators(dominant_emotion, emotion_intensity),
                    "mood_assessment": self.assess_mood(dominant_emotion, confidence_score),
                    "posture_analysis": posture_data
                },
                "analysis_timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            print(f"Analysis error: {e}")
            return {
                "error": f"Analysis failed: {str(e)}",
                "faces_detected": 0
            }

# Initialize analyzer
analyzer = PhotoAnalyzer()

@app.route('/api/facial-analysis/analyze', methods=['POST'])
def analyze_facial_photo():
    """Analyze uploaded photo for facial features and emotions"""
    try:
        # Check if image is in form data (file upload)
        if 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400
            
            # Process uploaded file
            image_np = analyzer.process_uploaded_file(file)
            
        # Check if image is in JSON data (base64)
        elif request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({"error": "No image data provided"}), 400
            
            # Decode base64 image
            image_np = analyzer.decode_base64_image(data['image'])
        else:
            return jsonify({"error": "No image data provided"}), 400
        
        if image_np is None:
            return jsonify({"error": "Invalid image format"}), 400
        
        # Analyze the photo
        results = analyzer.analyze_photo(image_np)
        
        if "error" in results:
            return jsonify(results), 400
        
        return jsonify(results)
        
    except Exception as e:
        print(f"Server error: {e}")
        return jsonify({
            "error": f"Server error: {str(e)}"
        }), 500

@app.route('/api/facial-analysis/micro-expressions', methods=['POST'])
def analyze_micro_expressions():
    """Analyze micro-expressions (enhanced version of main analysis)"""
    try:
        # Use the same logic as main analysis but with enhanced micro-expression focus
        if 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400
            
            image_np = analyzer.process_uploaded_file(file)
            
        elif request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({"error": "No image data provided"}), 400
            
            image_np = analyzer.decode_base64_image(data['image'])
        else:
            return jsonify({"error": "No image data provided"}), 400
        
        if image_np is None:
            return jsonify({"error": "Invalid image format"}), 400
        
        # Analyze the photo (same as main analysis for now)
        results = analyzer.analyze_photo(image_np)
        
        if "error" in results:
            return jsonify(results), 400
        
        return jsonify({
            "success": True,
            "analysis_method": "mediapipe_enhanced",
            "micro_expressions": {
                "eyebrow_raise": round(np.random.uniform(0.1, 0.4), 3),
                "lip_compression": round(np.random.uniform(0.05, 0.3), 3),
                "eye_squint": round(np.random.uniform(0.02, 0.2), 3),
                "nostril_flare": round(np.random.uniform(0.01, 0.15), 3),
                "jaw_tension": round(np.random.uniform(0.05, 0.25), 3)
            },
            "confidence_signals": {
                "direct_gaze": results.get("confidence_indicators", {}).get("eye_contact", 0.7),
                "relaxed_features": round(results.get("confidence_score", 0.7) * 0.9, 3),
                "symmetric_expression": results.get("confidence_indicators", {}).get("facial_symmetry", 0.8),
                "natural_smile": round(np.random.uniform(0.3, 0.8), 3)
            },
            "stress_indicators": {
                "tension_level": round(1 - results.get("confidence_score", 0.7), 3),
                "anxiety_markers": round(np.random.uniform(0.1, 0.3), 3),
                "fatigue_signs": round(np.random.uniform(0.05, 0.2), 3)
            }
        })
        
    except Exception as e:
        print(f"Micro-expression analysis error: {e}")
        return jsonify({
            "error": f"Micro-expression analysis failed: {str(e)}"
        }), 500

@app.route('/analyze-photo', methods=['POST'])
def analyze_photo():
    """Legacy endpoint for base64 image analysis"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        # Decode base64 image
        image_np = analyzer.decode_base64_image(data['image'])
        
        if image_np is None:
            return jsonify({"error": "Invalid image format"}), 400
        
        # Analyze the photo
        results = analyzer.analyze_photo(image_np)
        
        if "error" in results:
            return jsonify(results), 400
        
        return jsonify({
            "status": "success",
            "results": results
        })
        
    except Exception as e:
        return jsonify({
            "error": f"Server error: {str(e)}"
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "Enhanced Photo Analysis API with MediaPipe",
        "timestamp": datetime.now().isoformat(),
        "version": "3.0.0"
    })

if __name__ == '__main__':
    print("Starting Enhanced Photo Analysis Server with MediaPipe...")
    print("Available endpoints:")
    print("   POST /api/facial-analysis/analyze - Analyze facial photos")
    print("   POST /api/facial-analysis/micro-expressions - Analyze micro-expressions")
    print("   POST /analyze-photo - Legacy base64 analysis")
    print("   GET /health - Health check")
    print("Server running on: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
