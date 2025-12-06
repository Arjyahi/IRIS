"""
Vision Processing Module
Handles frame extraction, object detection, scene understanding, and visual captioning
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import torch
from PIL import Image
from dataclasses import dataclass
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)


@dataclass
class Frame:
    """Represents a single video frame with metadata"""
    image: np.ndarray
    timestamp: float
    frame_number: int
    width: int
    height: int


@dataclass
class DetectedObject:
    """Represents a detected object in a frame"""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]


@dataclass
class VisualAnalysis:
    """Complete visual analysis of a frame"""
    frame_number: int
    timestamp: float
    caption: str
    objects: List[DetectedObject]
    scene_type: str
    scene_confidence: float


class VideoProcessor:
    """Handles video loading and frame extraction"""

    def __init__(self, fps: int = 1, max_frames: int = 300, adaptive_fps: bool = True,
                 fps_short: float = 1.0, fps_medium: float = 0.5, fps_long: float = 0.2):
        """
        Initialize VideoProcessor

        Args:
            fps: Frames per second to extract (used if adaptive_fps is False)
            max_frames: Maximum number of frames to extract
            adaptive_fps: Enable adaptive frame sampling based on video duration
            fps_short: FPS for videos < 60 seconds
            fps_medium: FPS for videos 60-180 seconds
            fps_long: FPS for videos > 180 seconds
        """
        self.fps = fps
        self.max_frames = max_frames
        self.adaptive_fps = adaptive_fps
        self.fps_short = fps_short
        self.fps_medium = fps_medium
        self.fps_long = fps_long
        logger.info(f"VideoProcessor initialized with fps={fps}, max_frames={max_frames}, adaptive_fps={adaptive_fps}")

    def _get_adaptive_fps(self, duration: float) -> float:
        """
        Calculate adaptive FPS based on video duration

        Args:
            duration: Video duration in seconds

        Returns:
            FPS to use for frame extraction
        """
        if duration <= 60:  # Short video (< 1 minute)
            return self.fps_short
        elif duration <= 180:  # Medium video (1-3 minutes)
            return self.fps_medium
        else:  # Long video (> 3 minutes)
            return self.fps_long

    def extract_frames(self, video_path: str) -> List[Frame]:
        """
        Extract frames from video file with adaptive sampling

        Args:
            video_path: Path to video file

        Returns:
            List of Frame objects
        """
        frames = []
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            raise ValueError(f"Cannot open video file: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        # Determine sampling rate
        if self.adaptive_fps and duration > 0:
            sampling_fps = self._get_adaptive_fps(duration)
            logger.info(f"Adaptive FPS enabled: Video duration {duration:.1f}s → Using {sampling_fps} fps")
        else:
            sampling_fps = self.fps
            logger.info(f"Fixed FPS: Using {sampling_fps} fps")

        frame_interval = int(video_fps / sampling_fps) if video_fps > 0 else 1

        logger.info(f"Video FPS: {video_fps}, Total frames: {total_frames}, Extracting every {frame_interval} frames")

        frame_count = 0
        extracted_count = 0

        while cap.isOpened() and extracted_count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp = frame_count / video_fps if video_fps > 0 else frame_count
                height, width = frame.shape[:2]

                frames.append(Frame(
                    image=frame,
                    timestamp=timestamp,
                    frame_number=frame_count,
                    width=width,
                    height=height
                ))
                extracted_count += 1

            frame_count += 1

        cap.release()
        logger.info(f"Extracted {len(frames)} frames from video (duration: {duration:.1f}s, sampling: {sampling_fps} fps)")
        return frames

    def detect_scene_changes(self, frames: List[Frame], threshold: float = 30.0) -> List[int]:
        """
        Detect scene changes using frame difference

        Args:
            frames: List of Frame objects
            threshold: Threshold for scene change detection

        Returns:
            List of frame indices where scene changes occur
        """
        scene_changes = [0]  # First frame is always a scene change

        for i in range(1, len(frames)):
            prev_frame = cv2.cvtColor(frames[i - 1].image, cv2.COLOR_BGR2GRAY)
            curr_frame = cv2.cvtColor(frames[i].image, cv2.COLOR_BGR2GRAY)

            # Calculate frame difference
            diff = cv2.absdiff(prev_frame, curr_frame)
            mean_diff = np.mean(diff)

            if mean_diff > threshold:
                scene_changes.append(i)

        logger.info(f"Detected {len(scene_changes)} scene changes")
        return scene_changes


class ObjectDetector:
    """Handles object detection using YOLOv8"""

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.5):
        """
        Initialize ObjectDetector

        Args:
            model_name: YOLOv8 model name
            confidence: Confidence threshold for detections
        """
        self.confidence = confidence
        logger.info(f"Loading YOLOv8 model: {model_name}")
        self.model = YOLO(model_name)
        logger.info("YOLOv8 model loaded successfully")

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detect objects in a frame

        Args:
            frame: Input frame (numpy array)

        Returns:
            List of DetectedObject instances
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        detected_objects = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Extract box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]

                # Calculate center
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                detected_objects.append(DetectedObject(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    center=(center_x, center_y)
                ))

        return detected_objects


class ImageCaptioner:
    """Handles image captioning and Q&A using BLIP or BLIP-2"""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base",
                 device: str = "cpu", use_blip2: bool = False, use_half_precision: bool = True,
                 cache_dir: str = None):
        """
        Initialize ImageCaptioner

        Args:
            model_name: BLIP/BLIP-2 model name from Hugging Face
            device: Device to run model on (cpu/cuda)
            use_blip2: Whether to use BLIP-2 (slower) or BLIP (faster)
            use_half_precision: Use float16 for speed (if supported)
            cache_dir: Directory to cache models
        """
        self.device = device
        self.model_name = model_name
        self.use_blip2 = use_blip2
        self.use_half_precision = use_half_precision and device == "cuda"

        model_type = "BLIP-2" if use_blip2 else "BLIP"
        logger.info(f"Loading {model_type} model: {model_name} on {device}")

        try:
            if use_blip2:
                from transformers import Blip2Processor, Blip2ForConditionalGeneration

                self.processor = Blip2Processor.from_pretrained(
                    model_name,
                    cache_dir=cache_dir
                )
                self.model = Blip2ForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.use_half_precision else torch.float32,
                    cache_dir=cache_dir
                )
            else:
                from transformers import BlipProcessor, BlipForConditionalGeneration

                self.processor = BlipProcessor.from_pretrained(
                    model_name,
                    cache_dir=cache_dir
                )
                self.model = BlipForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.use_half_precision else torch.float32,
                    cache_dir=cache_dir
                )

            self.model.to(device)
            self.model.eval()
            logger.info(f"{model_type} model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load {model_type} model: {e}")
            raise

    def generate_caption(self, image: np.ndarray, max_length: int = 50) -> str:
        """
        Generate caption for an image

        Args:
            image: Input image (numpy array in BGR format)
            max_length: Maximum caption length

        Returns:
            Generated caption string
        """
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            # Process image
            inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)

            # Generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=5
                )

            caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return caption.strip()

        except Exception as e:
            logger.error(f"Caption generation failed: {e}")
            return "Unable to generate caption"

    def answer_question(self, image: np.ndarray, question: str, max_length: int = 50) -> Tuple[str, float]:
        """
        Answer a question about an image (Q&A functionality)

        Note: BLIP-base captioning model doesn't support true Q&A.
        This method provides intelligent fallback using captioning as context.

        Args:
            image: Input image (numpy array in BGR format)
            question: Question to answer
            max_length: Maximum answer length

        Returns:
            Tuple of (answer, confidence)
        """
        try:
            # Generate caption first (this always works with BLIP-base)
            caption = self.generate_caption(image)

            # Parse question to provide intelligent answer
            question_lower = question.lower()

            # Check question type and provide appropriate answer
            if any(word in question_lower for word in ['what see', 'what visible', 'what object', 'what can you see']):
                # For "what" questions, return the caption
                answer = caption
                confidence = 0.8
            elif 'where' in question_lower:
                # For "where" questions, analyze setting
                if any(word in caption.lower() for word in ['indoor', 'room', 'inside', 'building']):
                    answer = "The scene appears to be indoors."
                elif any(word in caption.lower() for word in ['outdoor', 'outside', 'park', 'street']):
                    answer = "The scene appears to be outdoors."
                else:
                    answer = f"The setting is: {caption}"
                confidence = 0.6
            elif 'who' in question_lower or 'person' in question_lower or 'people' in question_lower:
                # For "who" questions, check for people mentions
                if any(word in caption.lower() for word in ['man', 'woman', 'person', 'people', 'child']):
                    people_words = [w for w in ['man', 'woman', 'person', 'people', 'child'] if w in caption.lower()]
                    answer = f"I can see {', '.join(people_words)} in the image."
                else:
                    answer = "I don't see any people in this image."
                confidence = 0.7
            elif 'color' in question_lower or 'colour' in question_lower:
                # For color questions, extract color words from caption
                colors = ['red', 'blue', 'green', 'yellow', 'black', 'white', 'brown', 'gray', 'grey', 'pink', 'purple', 'orange']
                found_colors = [c for c in colors if c in caption.lower()]
                if found_colors:
                    answer = f"Colors visible include: {', '.join(found_colors)}"
                else:
                    answer = "I cannot determine specific colors from this image."
                confidence = 0.5
            elif 'how many' in question_lower or 'count' in question_lower:
                # For counting questions, look for numbers
                import re
                numbers = re.findall(r'\d+', caption)
                if numbers:
                    answer = f"There appear to be {numbers[0]} items."
                else:
                    answer = "I cannot determine an exact count from this image."
                confidence = 0.4
            else:
                # Default: return caption as general answer
                answer = f"Based on what I see: {caption}"
                confidence = 0.6

            return answer.strip(), confidence

        except Exception as e:
            logger.error(f"Question answering failed: {e}")
            return "Unable to answer the question", 0.0

    def clear_memory(self):
        """Clear GPU/CPU cache to free memory"""
        import gc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.debug("Memory cache cleared")


class SceneClassifier:
    """Handles scene classification using CLIP"""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        """
        Initialize SceneClassifier

        Args:
            model_name: CLIP model name from transformers
            device: Device to run model on (cpu/cuda)
        """
        self.device = device
        logger.info(f"Loading CLIP model: {model_name} on {device}")

        try:
            from transformers import CLIPProcessor, CLIPModel

            self.model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model.to(device)

            self.scene_labels = [
                "indoor", "outdoor", "nature", "urban", "office",
                "home", "street", "park", "beach", "mountain",
                "restaurant", "store", "vehicle interior", "sports venue"
            ]
            logger.info("CLIP model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise

    def classify_scene(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Classify the scene in an image

        Args:
            image: Input image (numpy array in BGR format)

        Returns:
            Tuple of (scene_type, confidence)
        """
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            # Prepare inputs
            text_prompts = [f"a photo of {label}" for label in self.scene_labels]
            inputs = self.processor(
                text=text_prompts,
                images=pil_image,
                return_tensors="pt",
                padding=True
            ).to(self.device)

            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)

            # Get top prediction
            confidence, idx = probs[0].topk(1)
            scene_type = self.scene_labels[idx.item()]
            confidence_score = confidence.item()

            return scene_type, confidence_score

        except Exception as e:
            logger.error(f"Scene classification failed: {e}")
            return "unknown", 0.0


class VisionPipeline:
    """Complete vision processing pipeline"""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize VisionPipeline

        Args:
            config: Configuration dictionary with model settings
        """
        logger.info("Initializing Vision Pipeline")

        # Video processing with adaptive FPS
        video_config = config.get("video_settings", {})
        self.video_processor = VideoProcessor(
            fps=video_config.get("fps_sampling", 1),
            max_frames=video_config.get("max_frames", 300),
            adaptive_fps=video_config.get("adaptive_fps", True),
            fps_short=video_config.get("fps_short_video", 1.0),
            fps_medium=video_config.get("fps_medium_video", 0.5),
            fps_long=video_config.get("fps_long_video", 0.2)
        )

        # Object detection
        yolo_config = config.get("vision_models", {}).get("yolo", {})
        self.object_detector = ObjectDetector(
            model_name=yolo_config.get("model_name", "yolov8n.pt"),
            confidence=yolo_config.get("confidence", 0.5)
        )

        # Image captioning with BLIP/BLIP-2
        vision_models = config.get("vision_models", {})
        use_blip2 = vision_models.get("use_blip2", False)

        if use_blip2:
            blip_config = vision_models.get("blip2", {})
        else:
            blip_config = vision_models.get("blip", {})

        self.captioner = ImageCaptioner(
            model_name=blip_config.get("model_name", "Salesforce/blip-image-captioning-base"),
            device=blip_config.get("device", "cpu"),
            use_blip2=use_blip2,
            use_half_precision=blip_config.get("use_half_precision", True),
            cache_dir=blip_config.get("cache_dir")
        )

        # Scene classification
        clip_config = vision_models.get("clip", {})
        self.scene_classifier = SceneClassifier(
            model_name=clip_config.get("model_name", "openai/clip-vit-base-patch32"),
            device=clip_config.get("device", "cpu")
        )

        logger.info("Vision Pipeline initialized successfully")

    def analyze_frame(self, frame: Frame) -> VisualAnalysis:
        """
        Perform complete visual analysis on a frame

        Args:
            frame: Frame object to analyze

        Returns:
            VisualAnalysis object with complete analysis
        """
        logger.debug(f"Analyzing frame {frame.frame_number} at {frame.timestamp:.2f}s")

        # Generate caption
        caption = self.captioner.generate_caption(frame.image)

        # Detect objects
        objects = self.object_detector.detect(frame.image)

        # Classify scene
        scene_type, scene_confidence = self.scene_classifier.classify_scene(frame.image)

        return VisualAnalysis(
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
            caption=caption,
            objects=objects,
            scene_type=scene_type,
            scene_confidence=scene_confidence
        )

    def process_video(self, video_path: str) -> List[VisualAnalysis]:
        """
        Process entire video and return visual analyses

        Args:
            video_path: Path to video file

        Returns:
            List of VisualAnalysis objects for each frame
        """
        logger.info(f"Processing video: {video_path}")

        # Clear memory before processing
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Extract frames
        frames = self.video_processor.extract_frames(video_path)

        # Detect scene changes
        scene_changes = self.video_processor.detect_scene_changes(frames)
        logger.info(f"Scene changes detected at frames: {scene_changes}")

        # Analyze each frame
        analyses = []
        for i, frame in enumerate(frames):
            analysis = self.analyze_frame(frame)
            analyses.append(analysis)

            # Clear memory periodically to prevent buildup
            if (i + 1) % 5 == 0:
                import gc
                gc.collect()

        logger.info(f"Completed visual analysis of {len(analyses)} frames")
        return analyses
