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
import requests
import json
import os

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
        
        # DeepSeek API configuration
        self.deepseek_api_key = os.getenv('DEEPSEEK_API_KEY', 'your-deepseek-api-key')
        self.deepseek_base_url = "https://api.deepseek.com/v1/chat/completions"
    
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
            
            # Eye landmarks
            left_eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            right_eye_landmarks = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            
            # Calculate eye centers
            left_eye_center_x = np.mean([landmarks[i].x for i in left_eye_landmarks]) * w
            left_eye_center_y = np.mean([landmarks[i].y for i in left_eye_landmarks]) * h
            right_eye_center_x = np.mean([landmarks[i].x for i in right_eye_landmarks]) * w
            right_eye_center_y = np.mean([landmarks[i].y for i in right_eye_landmarks]) * h
            
            # Calculate center point between eyes
            eye_center_x = (left_eye_center_x + right_eye_center_x) / 2
            eye_center_y = (left_eye_center_y + right_eye_center_y) / 2
            
            # Image center
            img_center_x = w / 2
            img_center_y = h / 2
            
            # Calculate distance from eye center to image center
            distance = math.sqrt((eye_center_x - img_center_x)**2 + (eye_center_y - img_center_y)**2)
            
            # Normalize distance
            max_distance = math.sqrt((w/2)**2 + (h/2)**2)
            normalized_distance = distance / max_distance
            eye_contact_strength = 1 - normalized_distance
            
            if eye_contact_strength > 0.85:
                return "Very Strong", eye_contact_strength
            elif eye_contact_strength > 0.7:
                return "Strong", eye_contact_strength
            elif eye_contact_strength > 0.5:
                return "Moderate", eye_contact_strength
            elif eye_contact_strength > 0.3:
                return "Weak", eye_contact_strength
            else:
                return "Very Weak", eye_contact_strength
                
        except Exception as e:
            print(f"Error calculating eye contact: {e}")
            return "Moderate", 0.5
    
    def calculate_facial_symmetry(self, landmarks):
        """Calculate facial symmetry score"""
        try:
            # Symmetry points
            symmetry_points = [
                (116, 345),  # Left and right cheek
                (93, 323),   # Left and right jaw
                (58, 288),   # Left and right mouth area
                (130, 359),  # Left and right eye area
                (107, 336),  # Left and right eyebrow
            ]
            
            nose_tip = landmarks[1]
            symmetry_scores = []
            
            for left_idx, right_idx in symmetry_points:
                left_point = landmarks[left_idx]
                right_point = landmarks[right_idx]
                
                # Calculate distances from nose tip
                left_distance = math.sqrt((left_point.x - nose_tip.x)**2 + (left_point.y - nose_tip.y)**2)
                right_distance = math.sqrt((right_point.x - nose_tip.x)**2 + (right_point.y - nose_tip.y)**2)
                
                # Calculate symmetry ratio
                if max(left_distance, right_distance) > 0:
                    symmetry_ratio = min(left_distance, right_distance) / max(left_distance, right_distance)
                    symmetry_scores.append(symmetry_ratio)
            
            # Average symmetry score
            avg_symmetry = np.mean(symmetry_scores) if symmetry_scores else 0.8
            
            if avg_symmetry > 0.95:
                return "Excellent", avg_symmetry
            elif avg_symmetry > 0.85:
                return "Good", avg_symmetry
            elif avg_symmetry > 0.75:
                return "Fair", avg_symmetry
            elif avg_symmetry > 0.65:
                return "Poor", avg_symmetry
            else:
                return "Very Poor", avg_symmetry
                
        except Exception as e:
            print(f"Error calculating symmetry: {e}")
            return "Good", 0.8
    
    def analyze_head_posture(self, landmarks, image_shape):
        """Analyze head posture and positioning"""
        try:
            h, w = image_shape[:2]
            
            # Key facial points
            nose_tip = landmarks[1]
            chin = landmarks[18]
            forehead = landmarks[10]
            left_cheek = landmarks[116]
            right_cheek = landmarks[345]
            
            # Calculate positions
            nose_x = int(nose_tip.x * w)
            nose_y = int(nose_tip.y * h)
            chin_y = int(chin.y * h)
            forehead_y = int(forehead.y * h)
            
            # Head tilt analysis
            face_height = chin_y - forehead_y
            head_vertical_ratio = (nose_y - forehead_y) / face_height if face_height > 0 else 0.5
            
            # Face orientation analysis
            left_cheek_x = left_cheek.x * w
            right_cheek_x = right_cheek.x * w
            face_center_x = (left_cheek_x + right_cheek_x) / 2
            
            # Calculate head turn
            head_turn_ratio = (nose_x - face_center_x) / (abs(left_cheek_x - right_cheek_x) / 2) if abs(left_cheek_x - right_cheek_x) > 0 else 0
            
            # Determine positions
            looking_down = head_vertical_ratio > 0.55
            looking_up = head_vertical_ratio < 0.45
            looking_left = head_turn_ratio < -0.15
            looking_right = head_turn_ratio > 0.15
            
            # Face position in frame
            face_center_y = nose_y / h
            face_in_lower_region = face_center_y > 0.6
            
            return {
                'looking_down': looking_down,
                'looking_up': looking_up,
                'looking_left': looking_left,
                'looking_right': looking_right,
                'head_vertical_ratio': head_vertical_ratio,
                'head_turn_ratio': head_turn_ratio,
                'face_in_lower_region': face_in_lower_region
            }
            
        except Exception as e:
            print(f"Error analyzing head posture: {e}")
            return {
                'looking_down': False,
                'looking_up': False,
                'looking_left': False,
                'looking_right': False,
                'head_vertical_ratio': 0.5,
                'head_turn_ratio': 0.0,
                'face_in_lower_region': False
            }
    
    def analyze_with_deepseek(self, facial_metrics):
        """Use DeepSeek API for advanced emotion analysis"""
        try:
            prompt = f"""
Analyze the following facial metrics and provide detailed emotion classification:

Facial Measurements:
- Mouth curvature: {facial_metrics['mouth_curvature']:.6f} (positive=smile, negative=frown)
- Eye aspect ratio: {facial_metrics['eye_aspect_ratio']:.6f} (higher=more open)
- Brow distance: {facial_metrics['brow_distance']:.6f} (negative=lowered, positive=raised)
- Lip compression: {facial_metrics['lip_compression']:.6f} (lower=more compressed)
- Mouth aspect ratio: {facial_metrics['mouth_aspect_ratio']:.6f}
- Brow furrow: {facial_metrics['brow_furrow']:.6f} (lower=more furrowed)

Provide analysis in this exact JSON format:
{{
  "primary_emotion": "happy/sad/angry/surprised/neutral/tired/stressed/concentrated",
  "emotion_subcategory": "wide_smile/gentle_smile/slight_frown/deep_frown/neutral_calm/tired_droopy/etc",
  "intensity": 0.0-1.0,
  "confidence": 0.0-1.0,
  "detailed_analysis": "Brief explanation of the emotion classification",
  "facial_features": {{
    "mouth_analysis": "Description of mouth expression",
    "eye_analysis": "Description of eye state",
    "brow_analysis": "Description of eyebrow position"
  }}
}}

Be precise and only classify as the emotion if there are clear indicators.
"""
            
            headers = {
                "Authorization": f"Bearer {self.deepseek_api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "deepseek-chat",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an expert facial expression analyst. Analyze facial metrics and provide precise emotion classification with detailed subcategories."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 500
            }
            
            response = requests.post(self.deepseek_base_url, headers=headers, json=payload, timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                # Extract JSON from response
                try:
                    # Find JSON in the response
                    start_idx = content.find('{')
                    end_idx = content.rfind('}') + 1
                    json_str = content[start_idx:end_idx]
                    analysis = json.loads(json_str)
                    
                    print(f"🤖 DeepSeek Analysis: {analysis['primary_emotion']} - {analysis['emotion_subcategory']}")
                    print(f"🎯 Confidence: {analysis['confidence']:.3f}")
                    print(f"📝 Analysis: {analysis['detailed_analysis']}")
                    
                    return analysis
                except json.JSONDecodeError:
                    print("⚠️ DeepSeek response parsing failed, using fallback")
                    return None
            else:
                print(f"⚠️ DeepSeek API error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"⚠️ DeepSeek API error: {e}")
            return None
    
    def analyze_facial_expression(self, landmarks):
        """Enhanced facial expression analysis with DeepSeek integration"""
        try:
            print("\n=== ADVANCED FACIAL EXPRESSION ANALYSIS ===")
            
            # Get face dimensions for normalization
            face_top = landmarks[10].y    # Forehead
            face_bottom = landmarks[152].y # Chin
            face_left = landmarks[234].x   # Left face edge
            face_right = landmarks[454].x  # Right face edge
            
            face_height = abs(face_bottom - face_top)
            face_width = abs(face_right - face_left)
            
            print(f"Face dimensions - Height: {face_height:.4f}, Width: {face_width:.4f}")
            
            # Key mouth landmarks with enhanced precision
            left_mouth_corner = landmarks[61]   # Left corner
            right_mouth_corner = landmarks[291] # Right corner
            upper_lip_center = landmarks[13]    # Upper lip center
            lower_lip_center = landmarks[14]    # Lower lip center
            upper_lip_top = landmarks[12]       # Upper lip top
            lower_lip_bottom = landmarks[15]    # Lower lip bottom
            
            # Enhanced mouth curvature calculation
            corner_avg_y = (left_mouth_corner.y + right_mouth_corner.y) / 2
            lip_center_y = (upper_lip_center.y + lower_lip_center.y) / 2
            
            # Normalize by face height for consistency across image sizes
            mouth_curvature_raw = lip_center_y - corner_avg_y
            mouth_curvature = mouth_curvature_raw / face_height if face_height > 0 else 0
            
            # Mouth dimensions
            mouth_width = abs(left_mouth_corner.x - right_mouth_corner.x)
            mouth_height = abs(upper_lip_top.y - lower_lip_bottom.y)
            mouth_aspect_ratio = mouth_height / mouth_width if mouth_width > 0 else 0.1
            
            # Lip compression (normalized)
            lip_compression = mouth_aspect_ratio / (face_height / face_width) if face_height > 0 and face_width > 0 else mouth_aspect_ratio
            
            # Enhanced eye analysis
            left_eye_landmarks = {
                'top': landmarks[159], 'bottom': landmarks[145],
                'left': landmarks[133], 'right': landmarks[33]
            }
            right_eye_landmarks = {
                'top': landmarks[386], 'bottom': landmarks[374], 
                'left': landmarks[362], 'right': landmarks[263]
            }
            
            # Calculate normalized eye aspect ratios
            left_eye_height = abs(left_eye_landmarks['top'].y - left_eye_landmarks['bottom'].y)
            left_eye_width = abs(left_eye_landmarks['left'].x - left_eye_landmarks['right'].x)
            left_ear = (left_eye_height / left_eye_width) / face_height if left_eye_width > 0 and face_height > 0 else 0.25
            
            right_eye_height = abs(right_eye_landmarks['top'].y - right_eye_landmarks['bottom'].y)
            right_eye_width = abs(right_eye_landmarks['left'].x - right_eye_landmarks['right'].x)
            right_ear = (right_eye_height / right_eye_width) / face_height if right_eye_width > 0 and face_height > 0 else 0.25
            
            average_ear = (left_ear + right_ear) / 2
            
            # Enhanced eyebrow analysis
            left_eyebrow = {'inner': landmarks[70], 'middle': landmarks[63], 'outer': landmarks[107]}
            right_eyebrow = {'inner': landmarks[300], 'middle': landmarks[293], 'outer': landmarks[336]}
            
            # Normalized brow distances
            left_brow_distance = (left_eye_landmarks['top'].y - left_eyebrow['middle'].y) / face_height
            right_brow_distance = (right_eye_landmarks['top'].y - right_eyebrow['middle'].y) / face_height
            average_brow_distance = (left_brow_distance + right_brow_distance) / 2
            
            # Brow furrow (tension indicator)
            brow_furrow = abs(left_eyebrow['inner'].x - right_eyebrow['inner'].x) / face_width
            
            print(f"Normalized mouth curvature: {mouth_curvature:.6f}")
            print(f"Mouth aspect ratio: {mouth_aspect_ratio:.6f}")
            print(f"Lip compression: {lip_compression:.6f}")
            print(f"Average eye aspect ratio: {average_ear:.6f}")
            print(f"Average brow distance: {average_brow_distance:.6f}")
            print(f"Brow furrow: {brow_furrow:.6f}")
            
            # Precise emotion scoring with accuracy validation
            emotion_scores = {
                'happy': 0.0,
                'sad': 0.0,
                'angry': 0.0,
                'surprised': 0.0,
                'neutral': 0.4,  # Higher baseline for neutral
                'tired': 0.0,
                'stressed': 0.0,
                'concentrated': 0.0
            }
            
            # Track confidence indicators for each emotion
            happy_indicators = 0
            sad_indicators = 0
            
            # PRECISE HAPPY DETECTION - Multiple validation points
            if mouth_curvature > 0.003:  # Clear upward curve required
                happiness_score = mouth_curvature * 80
                emotion_scores['happy'] += happiness_score
                happy_indicators += 1
                print(f"✓ Happy mouth curve: +{happiness_score:.3f}")
                
                # Validate with eye brightness (happy eyes are more open)
                if average_ear > 0.016:
                    eye_happiness = 0.4
                    emotion_scores['happy'] += eye_happiness
                    happy_indicators += 1
                    print(f"✓ Bright happy eyes: +{eye_happiness}")
                
                # Validate with relaxed brows (not tense)
                if average_brow_distance > -0.002:
                    brow_happiness = 0.3
                    emotion_scores['happy'] += brow_happiness
                    happy_indicators += 1
                    print(f"✓ Relaxed happy brows: +{brow_happiness}")
            
            # PRECISE SAD DETECTION - Multiple validation points
            if mouth_curvature < -0.002:  # Clear downward curve required
                sadness_score = abs(mouth_curvature) * 90
                emotion_scores['sad'] += sadness_score
                sad_indicators += 1
                print(f"✓ Sad mouth curve: +{sadness_score:.3f}")
            
            # Droopy/tired eyes (strong sad indicator)
            if average_ear < 0.014:
                eye_sadness = (0.014 - average_ear) * 25
                emotion_scores['sad'] += eye_sadness
                sad_indicators += 1
                print(f"✓ Droopy sad eyes: +{eye_sadness:.3f}")
            
            # Compressed lips (suppressed emotion)
            if mouth_aspect_ratio < 0.06:
                lip_sadness = (0.06 - mouth_aspect_ratio) * 8
                emotion_scores['sad'] += lip_sadness
                sad_indicators += 1
                print(f"✓ Compressed sad lips: +{lip_sadness:.3f}")
            
            # Slightly raised inner brows (sadness indicator)
            if average_brow_distance > 0.001 and average_brow_distance < 0.008:
                brow_sadness = 0.3
                emotion_scores['sad'] += brow_sadness
                sad_indicators += 1
                print(f"✓ Sad brow position: +{brow_sadness}")
            
            # NEUTRAL DETECTION - Balanced features
            neutral_indicators = 0
            if abs(mouth_curvature) < 0.002:  # Very flat mouth
                neutral_indicators += 1
                print("✓ Neutral mouth position")
            
            if 0.013 <= average_ear <= 0.017:  # Normal eye openness
                neutral_indicators += 1
                print("✓ Neutral eye openness")
            
            if -0.003 <= average_brow_distance <= 0.003:  # Relaxed brows
                neutral_indicators += 1
                print("✓ Neutral brow position")
            
            # Boost neutral if multiple neutral indicators
            if neutral_indicators >= 2:
                emotion_scores['neutral'] += 0.5
                print(f"✓ Strong neutral expression ({neutral_indicators} indicators)")
            
            # ANGER DETECTION - Precise indicators
            if average_brow_distance < -0.008:  # Significantly lowered brows
                anger_score = abs(average_brow_distance) * 35
                emotion_scores['angry'] += anger_score
                print(f"✓ Angry lowered brows: +{anger_score:.3f}")
            
            # Tight lip compression (anger)
            if mouth_aspect_ratio < 0.04:
                anger_lips = (0.04 - mouth_aspect_ratio) * 10
                emotion_scores['angry'] += anger_lips
                print(f"✓ Angry tight lips: +{anger_lips:.3f}")
            
            # SURPRISE DETECTION - Wide eyes + raised brows
            if average_ear > 0.020 and average_brow_distance > 0.010:
                surprise_score = 0.7
                emotion_scores['surprised'] += surprise_score
                print(f"✓ Surprise detected: +{surprise_score}")
            
            # TIREDNESS DETECTION - Very droopy eyes
            if average_ear < 0.010:
                tiredness_score = (0.010 - average_ear) * 40
                emotion_scores['tired'] += tiredness_score
                print(f"✓ Tiredness detected: +{tiredness_score:.3f}")
            
            # ACCURACY VALIDATION - Prevent false positives
            
            # If happy indicators are strong, reduce other emotions
            if happy_indicators >= 2:
                emotion_scores['sad'] *= 0.2
                emotion_scores['angry'] *= 0.3
                emotion_scores['neutral'] *= 0.4
                print(f"🎯 Strong happiness detected ({happy_indicators} indicators) - reducing other emotions")
            
            # If sad indicators are strong, reduce conflicting emotions
            if sad_indicators >= 2:
                emotion_scores['happy'] *= 0.1
                emotion_scores['neutral'] *= 0.5
                print(f"🎯 Strong sadness detected ({sad_indicators} indicators) - reducing conflicting emotions")
            
            # Prevent weak emotions from overriding strong ones
            max_score = max(emotion_scores.values())
            if max_score > 0.6:
                for emotion in emotion_scores:
                    if emotion_scores[emotion] < max_score * 0.3:
                        emotion_scores[emotion] *= 0.5
                print("🎯 Suppressing weak emotions in favor of dominant one")
            
            # Find dominant emotion with confidence validation
            sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
            dominant_emotion = sorted_emotions[0][0]
            emotion_intensity = sorted_emotions[0][1]
            second_emotion_score = sorted_emotions[1][1] if len(sorted_emotions) > 1 else 0
            
            # Confidence check - ensure clear winner
            confidence_gap = emotion_intensity - second_emotion_score
            
            # If the gap is too small, default to neutral (ambiguous expression)
            if confidence_gap < 0.2 and dominant_emotion != 'neutral':
                print(f"⚠️ Ambiguous expression (gap: {confidence_gap:.3f}) - defaulting to neutral")
                dominant_emotion = 'neutral'
                emotion_intensity = 0.5
            
            # Minimum intensity thresholds for non-neutral emotions
            if dominant_emotion == 'happy' and emotion_intensity < 0.4:
                emotion_intensity = 0.4
            elif dominant_emotion == 'sad' and emotion_intensity < 0.35:
                emotion_intensity = 0.35
            elif dominant_emotion != 'neutral' and emotion_intensity < 0.3:
                emotion_intensity = 0.3
            
            # Intensity categorization
            if emotion_intensity > 0.8:
                intensity_label = "Very Strong"
            elif emotion_intensity > 0.6:
                intensity_label = "Strong" 
            elif emotion_intensity > 0.4:
                intensity_label = "Moderate"
            elif emotion_intensity > 0.25:
                intensity_label = "Mild"
            else:
                intensity_label = "Subtle"
            
            print(f"\n=== FINAL EMOTION SCORES ===")
            for emotion, score in sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True):
                print(f"{emotion}: {score:.3f}")
            
            # Prepare facial metrics for DeepSeek analysis
            facial_metrics = {
                'mouth_curvature': mouth_curvature,
                'eye_aspect_ratio': average_ear,
                'brow_distance': average_brow_distance,
                'lip_compression': lip_compression,
                'mouth_aspect_ratio': mouth_aspect_ratio,
                'brow_furrow': brow_furrow
            }
            
            # Get DeepSeek analysis
            deepseek_analysis = self.analyze_with_deepseek(facial_metrics)
            
            if deepseek_analysis:
                # Use DeepSeek results with enhanced categorization
                final_emotion = deepseek_analysis['primary_emotion']
                final_intensity = deepseek_analysis['intensity']
                emotion_subcategory = deepseek_analysis['emotion_subcategory']
                deepseek_confidence = deepseek_analysis['confidence']
                
                # Combine with local analysis for validation
                local_confidence = confidence_gap / 1.0  # Normalize gap to confidence
                combined_confidence = (deepseek_confidence + min(local_confidence, 1.0)) / 2
                
                # Intensity categorization
                if final_intensity > 0.8:
                    intensity_label = "Very Strong"
                elif final_intensity > 0.6:
                    intensity_label = "Strong" 
                elif final_intensity > 0.4:
                    intensity_label = "Moderate"
                elif final_intensity > 0.25:
                    intensity_label = "Mild"
                else:
                    intensity_label = "Subtle"
                
                print(f"\n🤖 DEEPSEEK ENHANCED RESULT: {final_emotion.upper()}")
                print(f"📊 Subcategory: {emotion_subcategory}")
                print(f"🎯 Intensity: {intensity_label} ({final_intensity:.3f})")
                print(f"✅ Combined Confidence: {combined_confidence:.3f}")
                print(f"📝 Analysis: {deepseek_analysis['detailed_analysis']}")
                print("=" * 50)
                
                return final_emotion, final_intensity, intensity_label, emotion_subcategory, deepseek_analysis
            else:
                # Fallback to local analysis
                print(f"\n🎯 LOCAL ANALYSIS RESULT: {dominant_emotion.upper()}")
                print(f"Intensity: {intensity_label} ({emotion_intensity:.3f})")
                print(f"Confidence Gap: {confidence_gap:.3f}")
                if dominant_emotion == 'happy':
                    print(f"Happy Validation: {happy_indicators}/3 indicators")
                elif dominant_emotion == 'sad':
                    print(f"Sad Validation: {sad_indicators}/4 indicators")
                print("=" * 40)
                
                return dominant_emotion, emotion_intensity, intensity_label, "standard", None
            
        except Exception as e:
            print(f"Error analyzing facial expression: {e}")
            return "neutral", 0.5, "Moderate", "standard", None
    
    def calculate_confidence_score(self, eye_contact_strength, symmetry_score, emotion, emotion_intensity):
        """Calculate confidence score based on various factors"""
        try:
            # Base confidence from features
            base_confidence = (eye_contact_strength * 0.3 + symmetry_score * 0.2) * 100
            
            # Emotion adjustments
            emotion_multipliers = {
                'happy': 1.2,
                'neutral': 1.0,
                'surprised': 0.8,
                'angry': 0.6,
                'sad': 0.4,
                'tired': 0.3
            }
            
            multiplier = emotion_multipliers.get(emotion, 1.0)
            final_confidence = base_confidence * multiplier
            
            # Ensure realistic range
            final_confidence = max(10, min(final_confidence, 95))
            
            return round(final_confidence, 1)
            
        except Exception as e:
            print(f"Error calculating confidence: {e}")
            return 50.0
    
    def analyze_photo(self, image_np):
        """Main analysis function"""
        try:
            # Convert to RGB for MediaPipe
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
            
            # Calculate metrics
            eye_contact_label, eye_contact_strength = self.calculate_eye_contact_strength(landmarks, rgb_image.shape)
            symmetry_label, symmetry_score = self.calculate_facial_symmetry(landmarks)
            posture_data = self.analyze_head_posture(landmarks, rgb_image.shape)
            
            # Enhanced facial expression analysis with DeepSeek integration
            expression_result = self.analyze_facial_expression(landmarks)
            
            # Handle both old and new return formats
            if len(expression_result) == 5:
                dominant_emotion, emotion_intensity, emotion_strength, emotion_subcategory, deepseek_analysis = expression_result
            else:
                dominant_emotion, emotion_intensity, emotion_strength = expression_result
                emotion_subcategory = "standard"
                deepseek_analysis = None
            
            # Calculate confidence score
            confidence_score = self.calculate_confidence_score(
                eye_contact_strength, symmetry_score, dominant_emotion, emotion_intensity
            )
            
            # Determine overall presence
            if dominant_emotion in ['sad', 'tired']:
                if confidence_score < 30:
                    overall_presence = "Very Low"
                elif confidence_score < 50:
                    overall_presence = "Low"
                else:
                    overall_presence = "Moderate"
            elif dominant_emotion == 'happy':
                if confidence_score > 80:
                    overall_presence = "Very High"
                elif confidence_score > 60:
                    overall_presence = "High"
                else:
                    overall_presence = "Moderate"
            else:
                if confidence_score > 70:
                    overall_presence = "High"
                elif confidence_score > 50:
                    overall_presence = "Moderate"
                else:
                    overall_presence = "Low"
            
            # Enhanced result with DeepSeek analysis
            result = {
                'faces_detected': 1,
                'confidence_score': confidence_score,
                'dominant_emotion': dominant_emotion,
                'emotion_intensity': round(emotion_intensity, 2),
                'emotion_strength': emotion_strength,
                'emotion_subcategory': emotion_subcategory,
                'eye_contact': {
                    'strength': eye_contact_label,
                    'score': round(eye_contact_strength, 2)
                },
                'facial_symmetry': {
                    'assessment': symmetry_label,
                    'score': round(symmetry_score, 2)
                },
                'head_posture': posture_data,
                'overall_presence': overall_presence,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
            # Add DeepSeek analysis if available
            if deepseek_analysis:
                result['deepseek_analysis'] = {
                    'detailed_analysis': deepseek_analysis['detailed_analysis'],
                    'facial_features': deepseek_analysis['facial_features'],
                    'ai_confidence': deepseek_analysis['confidence']
                }
                result['analysis_method'] = 'deepseek_enhanced'
            else:
                result['analysis_method'] = 'mediapipe_local'
            
            return result
            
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
            
            image_np = analyzer.process_uploaded_file(file)
            
        # Check if image is in JSON data (base64)
        elif request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({"error": "No image data provided"}), 400
            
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

@app.route('/analyze-photo', methods=['POST'])
def analyze_photo_legacy():
    """Legacy endpoint for base64 image analysis"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        image_np = analyzer.decode_base64_image(data['image'])
        
        if image_np is None:
            return jsonify({"error": "Invalid image format"}), 400
        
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
        "service": "Dynamic Facial Expression Analysis API",
        "timestamp": datetime.now().isoformat(),
        "version": "4.0.0"
    })

if __name__ == '__main__':
    print("Starting Dynamic Facial Expression Analysis Server...")
    print("Available endpoints:")
    print("   POST /api/facial-analysis/analyze - Analyze facial photos")
    print("   POST /analyze-photo - Legacy analysis endpoint")
    print("   GET /health - Health check")
    print("Server running on: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)