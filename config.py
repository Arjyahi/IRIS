"""
IRIS Configuration File
Contains all model settings, hyperparameters, and system configurations
"""

import os
from pathlib import Path

# Project Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "iris" / "data"
MODELS_DIR = PROJECT_ROOT / "iris" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "iris" / "outputs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# VIDEO PROCESSING SETTINGS
# =============================================================================

VIDEO_SETTINGS = {
    # Frame extraction settings
    "fps_sampling": 1,  # Extract 1 frame per second (used when adaptive is disabled)
    "max_frames": 300,  # Maximum frames to process per video
    "frame_size": (640, 480),  # Resize frames to this size

    # Adaptive FPS sampling (NEW!)
    "adaptive_fps": True,  # Enable adaptive frame sampling based on video duration
    "fps_short_video": 2.0,    # < 60 seconds: 2 fps (very detailed - captures action)
    "fps_medium_video": 2.0,   # 60-180 seconds: 2 fps (detailed action capture)
    "fps_long_video": 1.0,     # > 180 seconds: 1 fps (balanced)

    # Scene detection
    "scene_threshold": 30.0,  # Threshold for scene change detection
    "min_scene_length": 1.0,  # Minimum scene length in seconds

    # Supported formats
    "supported_formats": [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"],
}

# =============================================================================
# VISION MODEL SETTINGS
# =============================================================================

VISION_MODELS = {
    # Image Captioning Model Selection
    # RECOMMENDED: Use BLIP-base for 10x faster processing on CPU
    # Optional: Switch to BLIP-2 if you have GPU access
    "use_blip2": False,  # Set to True for better quality (slower), False for speed

    # BLIP-base for image captioning (FAST - ~3 seconds per frame)
    "blip": {
        "model_name": "Salesforce/blip-image-captioning-base",  # 250MB, fast
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        "max_length": 50,
        "num_beams": 5,
        "use_half_precision": True,  # Use float16 for speed (if supported)
        "cache_dir": str(MODELS_DIR),  # Cache models in project folder
    },

    # BLIP-2 for image captioning (SLOW - 2-3 min per frame on CPU)
    "blip2": {
        "model_name": "Salesforce/blip2-opt-2.7b",  # 2.7GB, very slow on CPU
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        "max_length": 50,
        "num_beams": 5,
        "use_half_precision": True,
        "cache_dir": str(MODELS_DIR),
    },

    # CLIP for scene classification
    "clip": {
        "model_name": "openai/clip-vit-base-patch32",
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        "cache_dir": str(MODELS_DIR),
    },

    # YOLOv8 for object detection
    "yolo": {
        "model_name": "yolov8n.pt",  # nano model for speed
        "confidence": 0.5,
        "iou_threshold": 0.45,
        "max_detections": 50,
    },
}

# =============================================================================
# AUDIO MODEL SETTINGS
# =============================================================================

AUDIO_MODELS = {
    # Whisper for speech recognition
    "whisper": {
        "model_name": "base",  # Options: tiny, base, small, medium, large
        "language": None,  # Auto-detect language
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
    },

    # YAMNet for sound classification
    "yamnet": {
        "model_url": "https://tfhub.dev/google/yamnet/1",
        "sample_rate": 16000,
        "top_k": 5,  # Return top 5 sound predictions
    },
}

AUDIO_SETTINGS = {
    "sample_rate": 16000,
    "chunk_duration": 5.0,  # Process audio in 5-second chunks
    "min_speech_duration": 0.5,  # Minimum speech segment duration
}

# =============================================================================
# EMOTION RECOGNITION SETTINGS
# =============================================================================

EMOTION_MODELS = {
    # DeepFace for facial emotion recognition
    "deepface": {
        "backend": "opencv",  # Options: opencv, ssd, dlib, mtcnn, retinaface
        "model_name": "Emotion",
        "detector_backend": "opencv",
        "enforce_detection": True,  # CRITICAL: Only detect emotions when faces are present
    },

    # FER for facial emotion recognition (alternative)
    "fer": {
        "mtcnn": True,
    },
}

EMOTION_SETTINGS = {
    "emotions": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
    "confidence_threshold": 0.5,
    "fusion_strategy": "average",  # How to combine visual and audio emotions
}

# =============================================================================
# NLP MODEL SETTINGS
# =============================================================================

NLP_MODELS = {
    # T5 for summarization
    "t5": {
        "model_name": "t5-base",
        "max_input_length": 1024,
        "max_output_length": 256,
        "num_beams": 4,
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
    },

    # BART for summarization (alternative)
    "bart": {
        "model_name": "facebook/bart-base",
        "max_input_length": 1024,
        "max_output_length": 256,
        "num_beams": 4,
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
    },
}

SUMMARIZATION_SETTINGS = {
    "model": "t5",  # Options: t5, bart
    "summary_levels": {
        "brief": 50,      # Max words for brief summary
        "moderate": 150,  # Max words for moderate summary
        "detailed": 300,  # Max words for detailed summary
    },
    "default_level": "moderate",
}

# =============================================================================
# QUESTION ANSWERING SETTINGS
# =============================================================================

QA_SETTINGS = {
    "enabled": True,  # Enable Q&A feature (now safe with model sharing!)
    "share_captioner_model": True,  # IMPORTANT: Reuse captioning model to prevent crashes

    # Only used if share_captioner_model = False (not recommended)
    "model_name": "Salesforce/blip-vqa-base",  # Use lighter BLIP-base for Q&A
    "max_answer_length": 50,
    "confidence_threshold": 0.3,
    "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
    "cache_dir": str(MODELS_DIR),
}

# =============================================================================
# TEXT-TO-SPEECH SETTINGS
# =============================================================================

TTS_SETTINGS = {
    "engine": "gtts",  # Options: gtts, pyttsx3
    "language": "en",
    "speed": 150,  # Words per minute (for pyttsx3)
    "output_format": "mp3",
}

# =============================================================================
# STREAMING SETTINGS
# =============================================================================

STREAMING_SETTINGS = {
    "buffer_size": 30,  # Number of frames to buffer
    "processing_mode": "fast",  # Options: fast, detailed
    "update_interval": 2.0,  # Update narration every N seconds
    "max_latency": 1.0,  # Maximum allowed latency in seconds
}

# =============================================================================
# FUSION SETTINGS
# =============================================================================

FUSION_SETTINGS = {
    "temporal_window": 5.0,  # Seconds of context to consider
    "alignment_tolerance": 0.5,  # Tolerance for temporal alignment
    "modality_weights": {
        "vision": 0.4,
        "audio": 0.3,
        "speech": 0.3,
    },
}

# =============================================================================
# EVALUATION METRICS
# =============================================================================

EVALUATION_SETTINGS = {
    "metrics": ["bleu", "rouge", "meteor", "wer", "accuracy"],
    "save_results": True,
    "results_dir": OUTPUTS_DIR / "evaluation",
}

# =============================================================================
# STREAMLIT UI SETTINGS
# =============================================================================

UI_SETTINGS = {
    "page_title": "IRIS - Interactive Real-time Insight System",
    "page_icon": "👁️",
    "layout": "wide",
    "sidebar_state": "expanded",
    "theme": {
        "primaryColor": "#4A90E2",
        "backgroundColor": "#FFFFFF",
        "secondaryBackgroundColor": "#F0F2F6",
        "textColor": "#262730",
    },
}

# =============================================================================
# LOGGING SETTINGS
# =============================================================================

LOGGING_SETTINGS = {
    "level": "INFO",  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": PROJECT_ROOT / "iris.log",
}

# =============================================================================
# PERFORMANCE SETTINGS
# =============================================================================

PERFORMANCE_SETTINGS = {
    "use_gpu": True,
    "gpu_id": 0,
    "batch_size": 8,
    "num_workers": 4,
    "enable_quantization": False,  # Enable model quantization for speed
    "enable_caching": True,  # Cache intermediate results

    # Memory Management (NEW!)
    "use_half_precision": True,  # Use float16 to reduce memory usage
    "unload_models_after_use": False,  # Free memory after each processing stage
    "clear_cache_between_stages": True,  # Clear GPU cache between stages
    "max_memory_usage_gb": 8,  # Maximum memory to use (approximate)
}

# =============================================================================
# API SETTINGS (Optional)
# =============================================================================

API_SETTINGS = {
    "host": "0.0.0.0",
    "port": 8000,
    "reload": True,
    "workers": 1,
}
