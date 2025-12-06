"""
Emotion Recognition Module
Handles facial emotion recognition and audio sentiment analysis
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class FacialEmotion:
    """Represents detected facial emotion"""
    emotion: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    timestamp: float


@dataclass
class AudioEmotion:
    """Represents emotion detected from audio"""
    emotion: str
    confidence: float
    start_time: float
    end_time: float


@dataclass
class EmotionAnalysis:
    """Combined emotion analysis result"""
    timestamp: float
    visual_emotions: List[FacialEmotion]
    audio_emotion: Optional[AudioEmotion]
    fused_emotion: str
    fused_confidence: float
    emotion_description: str


class FacialEmotionRecognizer:
    """Handles facial emotion recognition using DeepFace or FER"""

    def __init__(self, backend: str = "opencv", model: str = "deepface"):
        """
        Initialize FacialEmotionRecognizer

        Args:
            backend: Face detection backend (opencv, ssd, mtcnn, retinaface)
            model: Emotion model to use (deepface, fer)
        """
        self.backend = backend
        self.model_type = model
        logger.info(f"Initializing Facial Emotion Recognizer with {model} model")

        if model == "deepface":
            self._init_deepface()
        elif model == "fer":
            self._init_fer()
        else:
            raise ValueError(f"Unknown emotion model: {model}")

    def _init_deepface(self):
        """Initialize DeepFace model"""
        try:
            from deepface import DeepFace
            self.deepface = DeepFace
            logger.info("DeepFace initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize DeepFace: {e}")
            raise

    def _init_fer(self):
        """Initialize FER model"""
        try:
            from fer import FER
            self.fer_detector = FER(mtcnn=True)
            logger.info("FER initialized successfully")
        except Exception as e:
            logger.warning(f"FER not available: {e}. Falling back to DeepFace.")
            self.fer_detector = None
            # Automatically fall back to DeepFace
            self.model_type = "deepface"
            self._init_deepface()

    def detect_emotions(self, frame: np.ndarray, timestamp: float = 0.0) -> List[FacialEmotion]:
        """
        Detect emotions in a frame

        Args:
            frame: Input frame (numpy array in BGR format)
            timestamp: Timestamp of the frame

        Returns:
            List of FacialEmotion objects
        """
        if self.model_type == "deepface":
            return self._detect_with_deepface(frame, timestamp)
        elif self.model_type == "fer":
            return self._detect_with_fer(frame, timestamp)
        else:
            return []

    def _detect_with_deepface(self, frame: np.ndarray, timestamp: float) -> List[FacialEmotion]:
        """Detect emotions using DeepFace"""
        try:
            # Analyze frame - ONLY when faces are detected
            results = self.deepface.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=True,  # CRITICAL: Only analyze when faces are actually present
                detector_backend=self.backend,
                silent=True
            )

            # Handle single face or multiple faces
            if not isinstance(results, list):
                results = [results]

            emotions = []
            for result in results:
                if 'emotion' in result:
                    # Get dominant emotion
                    emotion_scores = result['emotion']
                    dominant_emotion = max(emotion_scores, key=emotion_scores.get)
                    confidence = emotion_scores[dominant_emotion] / 100.0

                    # Get face region
                    region = result.get('region', {})
                    bbox = (
                        region.get('x', 0),
                        region.get('y', 0),
                        region.get('w', 0),
                        region.get('h', 0)
                    )

                    emotions.append(FacialEmotion(
                        emotion=dominant_emotion,
                        confidence=confidence,
                        bbox=bbox,
                        timestamp=timestamp
                    ))

            return emotions

        except Exception as e:
            logger.warning(f"DeepFace emotion detection failed: {e}")
            return []

    def _detect_with_fer(self, frame: np.ndarray, timestamp: float) -> List[FacialEmotion]:
        """Detect emotions using FER"""
        # Check if FER is available
        if self.fer_detector is None:
            return []

        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detect emotions
            results = self.fer_detector.detect_emotions(frame_rgb)

            emotions = []
            for result in results:
                emotion_scores = result['emotions']
                dominant_emotion = max(emotion_scores, key=emotion_scores.get)
                confidence = emotion_scores[dominant_emotion]

                # Get bounding box
                bbox_list = result['box']
                bbox = tuple(bbox_list)

                emotions.append(FacialEmotion(
                    emotion=dominant_emotion,
                    confidence=confidence,
                    bbox=bbox,
                    timestamp=timestamp
                ))

            return emotions

        except Exception as e:
            logger.warning(f"FER emotion detection failed: {e}")
            return []


class AudioEmotionRecognizer:
    """Handles emotion recognition from audio/speech"""

    def __init__(self, model_name: str = "wav2vec2"):
        """
        Initialize AudioEmotionRecognizer

        Args:
            model_name: Model to use for audio emotion recognition
        """
        self.model_name = model_name
        logger.info(f"Initializing Audio Emotion Recognizer with {model_name}")

        # For now, we'll use a simple heuristic based on speech characteristics
        # In production, you'd use a trained model like wav2vec2-emotion
        self.emotion_model = None
        logger.info("Audio Emotion Recognizer initialized (using heuristics)")

    def detect_emotion(
        self,
        audio: np.ndarray,
        sample_rate: int,
        start_time: float = 0.0,
        end_time: Optional[float] = None
    ) -> Optional[AudioEmotion]:
        """
        Detect emotion from audio segment

        Args:
            audio: Audio data as numpy array
            sample_rate: Sample rate of audio
            start_time: Start time of segment
            end_time: End time of segment

        Returns:
            AudioEmotion object or None
        """
        try:
            import librosa

            if end_time is None:
                end_time = start_time + len(audio) / sample_rate

            # Extract audio features for emotion detection
            # Simple heuristic: use energy and zero-crossing rate
            energy = np.sum(audio ** 2) / len(audio)
            zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))

            # Rough emotion classification based on energy and ZCR
            # High energy + high ZCR = angry/excited
            # Low energy + low ZCR = sad/calm
            # Medium values = neutral
            if energy > 0.05 and zcr > 0.1:
                emotion = "excited"
                confidence = 0.6
            elif energy < 0.01 and zcr < 0.05:
                emotion = "sad"
                confidence = 0.6
            elif energy > 0.03:
                emotion = "happy"
                confidence = 0.5
            else:
                emotion = "neutral"
                confidence = 0.7

            return AudioEmotion(
                emotion=emotion,
                confidence=confidence,
                start_time=start_time,
                end_time=end_time
            )

        except Exception as e:
            logger.warning(f"Audio emotion detection failed: {e}")
            return None


class EmotionFusion:
    """Fuses visual and audio emotion cues"""

    def __init__(self, strategy: str = "average", visual_weight: float = 0.6, audio_weight: float = 0.4):
        """
        Initialize EmotionFusion

        Args:
            strategy: Fusion strategy (average, max, weighted)
            visual_weight: Weight for visual emotions
            audio_weight: Weight for audio emotions
        """
        self.strategy = strategy
        self.visual_weight = visual_weight
        self.audio_weight = audio_weight
        logger.info(f"EmotionFusion initialized with strategy={strategy}")

        # Emotion compatibility matrix for cross-modal validation
        self.emotion_mapping = {
            'angry': ['angry', 'excited', 'fear'],
            'happy': ['happy', 'excited', 'surprise'],
            'sad': ['sad', 'fear', 'neutral'],
            'surprise': ['surprise', 'happy', 'fear'],
            'fear': ['fear', 'sad', 'surprise'],
            'neutral': ['neutral', 'calm'],
            'disgust': ['disgust', 'angry'],
            'excited': ['excited', 'happy', 'angry']
        }

    def fuse_emotions(
        self,
        visual_emotions: List[FacialEmotion],
        audio_emotion: Optional[AudioEmotion]
    ) -> Tuple[str, float, str]:
        """
        Fuse visual and audio emotions

        Args:
            visual_emotions: List of facial emotions
            audio_emotion: Audio emotion (can be None)

        Returns:
            Tuple of (fused_emotion, confidence, description)
        """
        if not visual_emotions and not audio_emotion:
            return "neutral", 0.0, "No emotions detected"

        # If only visual emotions
        if visual_emotions and not audio_emotion:
            dominant_visual = max(visual_emotions, key=lambda x: x.confidence)
            description = self._generate_description([dominant_visual.emotion], None)
            return dominant_visual.emotion, dominant_visual.confidence, description

        # If only audio emotion
        if audio_emotion and not visual_emotions:
            description = self._generate_description([], audio_emotion.emotion)
            return audio_emotion.emotion, audio_emotion.confidence, description

        # Fuse both modalities
        dominant_visual = max(visual_emotions, key=lambda x: x.confidence)

        if self.strategy == "weighted":
            # Check if emotions are compatible
            if self._are_compatible(dominant_visual.emotion, audio_emotion.emotion):
                # Take the one with higher weighted confidence
                visual_score = dominant_visual.confidence * self.visual_weight
                audio_score = audio_emotion.confidence * self.audio_weight

                if visual_score > audio_score:
                    fused_emotion = dominant_visual.emotion
                    fused_confidence = visual_score
                else:
                    fused_emotion = audio_emotion.emotion
                    fused_confidence = audio_score
            else:
                # Emotions conflict, trust visual more
                fused_emotion = dominant_visual.emotion
                fused_confidence = dominant_visual.confidence * 0.7

            description = self._generate_description(
                [dominant_visual.emotion],
                audio_emotion.emotion
            )
            return fused_emotion, fused_confidence, description

        # Default: use visual emotion
        return dominant_visual.emotion, dominant_visual.confidence, self._generate_description([dominant_visual.emotion], None)

    def _are_compatible(self, visual_emotion: str, audio_emotion: str) -> bool:
        """Check if visual and audio emotions are compatible"""
        compatible_emotions = self.emotion_mapping.get(visual_emotion, [])
        return audio_emotion in compatible_emotions

    def _generate_description(self, visual_emotions: List[str], audio_emotion: Optional[str]) -> str:
        """Generate human-readable emotion description"""
        descriptions = []

        if visual_emotions:
            if len(visual_emotions) == 1:
                descriptions.append(f"showing {visual_emotions[0]} expression")
            else:
                descriptions.append(f"displaying mixed emotions")

        if audio_emotion:
            descriptions.append(f"sounding {audio_emotion}")

        if descriptions:
            return " and ".join(descriptions)
        else:
            return "neutral demeanor"


class EmotionPipeline:
    """Complete emotion recognition pipeline"""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize EmotionPipeline

        Args:
            config: Configuration dictionary
        """
        logger.info("Initializing Emotion Pipeline")

        self.facial_recognizer = FacialEmotionRecognizer(
            backend=config.get("face_backend", "opencv"),
            model=config.get("emotion_model", "deepface")
        )

        self.audio_recognizer = AudioEmotionRecognizer(
            model_name=config.get("audio_emotion_model", "wav2vec2")
        )

        self.fusion = EmotionFusion(
            strategy=config.get("fusion_strategy", "weighted"),
            visual_weight=config.get("visual_weight", 0.6),
            audio_weight=config.get("audio_weight", 0.4)
        )

        logger.info("Emotion Pipeline initialized successfully")

    def analyze_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        audio: Optional[np.ndarray] = None,
        sample_rate: int = 16000
    ) -> EmotionAnalysis:
        """
        Analyze emotions in a frame

        Args:
            frame: Video frame
            timestamp: Frame timestamp
            audio: Optional audio segment
            sample_rate: Audio sample rate

        Returns:
            EmotionAnalysis object
        """
        # Detect facial emotions
        visual_emotions = self.facial_recognizer.detect_emotions(frame, timestamp)

        # Detect audio emotion if audio provided
        audio_emotion = None
        if audio is not None and len(audio) > 0:
            audio_emotion = self.audio_recognizer.detect_emotion(
                audio, sample_rate, timestamp
            )

        # Fuse emotions
        fused_emotion, fused_confidence, description = self.fusion.fuse_emotions(
            visual_emotions, audio_emotion
        )

        return EmotionAnalysis(
            timestamp=timestamp,
            visual_emotions=visual_emotions,
            audio_emotion=audio_emotion,
            fused_emotion=fused_emotion,
            fused_confidence=fused_confidence,
            emotion_description=description
        )
