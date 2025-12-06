"""
Audio Processing Module
Handles speech recognition, ambient sound detection, and audio feature extraction
"""

import numpy as np
import librosa
import soundfile as sf
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
from dataclasses import dataclass
import logging
import tempfile
import subprocess

logger = logging.getLogger(__name__)


@dataclass
class SpeechSegment:
    """Represents a speech segment with transcription"""
    text: str
    start_time: float
    end_time: float
    confidence: float
    language: str


@dataclass
class SoundEvent:
    """Represents a detected sound event"""
    label: str
    confidence: float
    start_time: float
    end_time: float


@dataclass
class AudioAnalysis:
    """Complete audio analysis result"""
    speech_segments: List[SpeechSegment]
    sound_events: List[SoundEvent]
    duration: float
    has_speech: bool
    dominant_sounds: List[str]


class AudioExtractor:
    """Extracts audio from video files"""

    def __init__(self, sample_rate: int = 16000):
        """
        Initialize AudioExtractor

        Args:
            sample_rate: Target sample rate for audio extraction
        """
        self.sample_rate = sample_rate

        # Find ffmpeg executable (check local installation first)
        self.ffmpeg_path = self._find_ffmpeg()
        logger.info(f"AudioExtractor initialized with sample_rate={sample_rate}, ffmpeg={self.ffmpeg_path}")

    def _find_ffmpeg(self) -> str:
        """
        Find ffmpeg executable in system PATH or local installation

        Returns:
            Path to ffmpeg executable
        """
        import shutil

        # First, check if ffmpeg is in system PATH
        ffmpeg_in_path = shutil.which('ffmpeg')
        if ffmpeg_in_path:
            return 'ffmpeg'

        # Check for local installation in project directory
        project_root = Path(__file__).parent.parent.parent

        # Look for local ffmpeg installations
        local_paths = [
            project_root / "ffmpeg-8.0.1-essentials_build" / "bin" / "ffmpeg.exe",
            project_root / "ffmpeg" / "bin" / "ffmpeg.exe",
            project_root / "bin" / "ffmpeg.exe",
        ]

        for path in local_paths:
            if path.exists():
                logger.info(f"Using local ffmpeg: {path}")
                return str(path)

        # If not found, return 'ffmpeg' and let it fail with helpful error
        logger.warning("ffmpeg not found in PATH or local installation")
        return 'ffmpeg'

    def extract_audio(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        Extract audio from video file using ffmpeg

        Args:
            video_path: Path to video file
            output_path: Optional output path for audio file

        Returns:
            Path to extracted audio file
        """
        if output_path is None:
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            output_path = temp_file.name
            temp_file.close()

        try:
            # Use ffmpeg to extract audio
            command = [
                self.ffmpeg_path,  # Use found ffmpeg path
                "-i", video_path,
                "-vn",  # No video
                "-acodec", "pcm_s16le",  # PCM 16-bit
                "-ar", str(self.sample_rate),  # Sample rate
                "-ac", "1",  # Mono
                "-y",  # Overwrite output file
                output_path
            ]

            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            if result.returncode != 0:
                logger.error(f"ffmpeg failed: {result.stderr}")
                raise RuntimeError(f"Failed to extract audio from {video_path}")

            logger.info(f"Audio extracted to: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Audio extraction failed: {e}")
            raise

    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            logger.info(f"Loaded audio: duration={len(audio)/sr:.2f}s, sample_rate={sr}")
            return audio, sr
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise


class SpeechRecognizer:
    """Handles speech recognition using Whisper"""

    def __init__(self, model_name: str = "base", device: str = "cpu", language: Optional[str] = None):
        """
        Initialize SpeechRecognizer

        Args:
            model_name: Whisper model name (tiny, base, small, medium, large)
            device: Device to run model on (cpu/cuda)
            language: Language code (None for auto-detection)
        """
        self.model_name = model_name
        self.device = device
        self.language = language

        logger.info(f"Loading Whisper model: {model_name} on {device}")

        try:
            import whisper
            self.model = whisper.load_model(model_name, device=device)
            logger.info("Whisper model loaded successfully")

            # Set up ffmpeg path for Whisper to use
            self._setup_ffmpeg_for_whisper()
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    def _setup_ffmpeg_for_whisper(self):
        """Set up ffmpeg path in environment for Whisper to use"""
        import os
        import shutil

        # Check if ffmpeg is already in PATH
        if shutil.which('ffmpeg'):
            logger.info("ffmpeg found in system PATH")
            return

        # Find local ffmpeg installation
        project_root = Path(__file__).parent.parent.parent

        local_paths = [
            project_root / "ffmpeg-8.0.1-essentials_build" / "bin",
            project_root / "ffmpeg" / "bin",
            project_root / "bin",
        ]

        for path in local_paths:
            if (path / "ffmpeg.exe").exists():
                # Add to PATH for this process
                path_str = str(path.absolute())
                current_path = os.environ.get("PATH", "")
                if path_str not in current_path:
                    os.environ["PATH"] = path_str + os.pathsep + current_path
                    logger.info(f"Added ffmpeg to PATH: {path_str}")
                return

        logger.warning("Local ffmpeg not found for Whisper. Transcription may fail.")

    def transcribe(self, audio_path: str) -> List[SpeechSegment]:
        """
        Transcribe audio file

        Args:
            audio_path: Path to audio file

        Returns:
            List of SpeechSegment objects
        """
        try:
            logger.info(f"Transcribing audio: {audio_path}")

            # Transcribe with Whisper
            result = self.model.transcribe(
                audio_path,
                language=self.language,
                task="transcribe",
                verbose=False
            )

            # Extract segments with quality filtering
            segments = []
            for segment in result.get("segments", []):
                text = segment["text"].strip()
                no_speech_prob = segment.get("no_speech_prob", 0.0)

                # Filter out low-quality transcriptions
                # Skip if:
                # 1. High probability of no speech (>0.6)
                # 2. Text is too short (<3 chars)
                # 3. Text is just numbers/percentages (like "1.5%")
                # 4. Text is mostly punctuation or symbols
                if no_speech_prob > 0.6:
                    logger.debug(f"Skipping segment with high no_speech_prob: {no_speech_prob:.2f}")
                    continue

                if len(text) < 3:
                    logger.debug(f"Skipping too short text: '{text}'")
                    continue

                # Check if text is just numbers and symbols (like "1.5%", "2.3", etc.)
                text_alphanum = ''.join(c for c in text if c.isalnum())
                if text_alphanum.isdigit() or (len(text_alphanum) < len(text) / 2):
                    logger.debug(f"Skipping numeric/symbolic text: '{text}'")
                    continue

                # Check if text has at least some alphabetic characters
                if not any(c.isalpha() for c in text):
                    logger.debug(f"Skipping non-alphabetic text: '{text}'")
                    continue

                segments.append(SpeechSegment(
                    text=text,
                    start_time=segment["start"],
                    end_time=segment["end"],
                    confidence=no_speech_prob,
                    language=result.get("language", "unknown")
                ))

            logger.info(f"Transcribed {len(segments)} valid speech segments (filtered)")
            return segments

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return []

    def transcribe_audio_array(self, audio: np.ndarray, sample_rate: int = 16000) -> List[SpeechSegment]:
        """
        Transcribe audio from numpy array

        Args:
            audio: Audio data as numpy array
            sample_rate: Sample rate of audio

        Returns:
            List of SpeechSegment objects
        """
        try:
            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                sf.write(temp_file.name, audio, sample_rate)
                temp_path = temp_file.name

            # Transcribe
            segments = self.transcribe(temp_path)

            # Clean up
            Path(temp_path).unlink()

            return segments

        except Exception as e:
            logger.error(f"Transcription from array failed: {e}")
            return []


class SoundClassifier:
    """Handles ambient sound classification using YAMNet"""

    def __init__(self, sample_rate: int = 16000, top_k: int = 5):
        """
        Initialize SoundClassifier

        Args:
            sample_rate: Sample rate for audio processing
            top_k: Number of top predictions to return
        """
        self.sample_rate = sample_rate
        self.top_k = top_k

        logger.info("Loading YAMNet model")

        try:
            import tensorflow as tf
            import tensorflow_hub as hub
            import os
            import shutil

            # Clear corrupted cache if it exists (check both Linux and Windows locations)
            cache_locations = [
                os.path.join(os.path.expanduser("~"), ".cache", "tfhub_modules"),  # Linux/Mac
                os.path.join(os.environ.get('TEMP', ''), "tfhub_modules")  # Windows
            ]

            for cache_dir in cache_locations:
                yamnet_cache = os.path.join(cache_dir, "9616fd04ec2360621642ef9455b84f4b668e219e")
                if os.path.exists(yamnet_cache):
                    try:
                        # Check if model is valid
                        saved_model_path = os.path.join(yamnet_cache, "saved_model.pb")
                        if not os.path.exists(saved_model_path):
                            logger.warning(f"Corrupted YAMNet cache detected, clearing: {yamnet_cache}")
                            shutil.rmtree(yamnet_cache, ignore_errors=True)
                    except Exception as cache_error:
                        logger.warning(f"Error checking YAMNet cache: {cache_error}")

            # Load YAMNet model (will re-download if cache was cleared)
            self.model = hub.load("https://tfhub.dev/google/yamnet/1")

            # Load class names
            class_map_path = self.model.class_map_path().numpy()
            self.class_names = self._load_class_names(class_map_path)

            logger.info("YAMNet model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load YAMNet model: {e}")
            raise

    def _load_class_names(self, class_map_path: bytes) -> List[str]:
        """Load YAMNet class names"""
        import csv

        class_names = []
        with open(class_map_path.decode(), 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                class_names.append(row['display_name'])
        return class_names

    def classify(self, audio: np.ndarray, sample_rate: int = 16000) -> List[SoundEvent]:
        """
        Classify sounds in audio

        Args:
            audio: Audio data as numpy array
            sample_rate: Sample rate of audio

        Returns:
            List of SoundEvent objects
        """
        try:
            # Resample if necessary
            if sample_rate != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)

            # Run YAMNet inference
            scores, embeddings, spectrogram = self.model(audio)

            # Get top predictions for each frame
            sound_events = []
            frame_duration = 0.48  # YAMNet frame duration

            for i, frame_scores in enumerate(scores.numpy()):
                top_indices = np.argsort(frame_scores)[-self.top_k:][::-1]
                start_time = i * frame_duration
                end_time = start_time + frame_duration

                for idx in top_indices:
                    if frame_scores[idx] > 0.1:  # Confidence threshold
                        sound_events.append(SoundEvent(
                            label=self.class_names[idx],
                            confidence=float(frame_scores[idx]),
                            start_time=start_time,
                            end_time=end_time
                        ))

            # Merge similar consecutive events
            sound_events = self._merge_events(sound_events)

            logger.info(f"Detected {len(sound_events)} sound events")
            return sound_events

        except Exception as e:
            logger.error(f"Sound classification failed: {e}")
            return []

    def _merge_events(self, events: List[SoundEvent], time_threshold: float = 1.0) -> List[SoundEvent]:
        """
        Merge consecutive similar sound events

        Args:
            events: List of sound events
            time_threshold: Maximum time gap to merge events

        Returns:
            Merged list of sound events
        """
        if not events:
            return []

        # Sort by start time
        events = sorted(events, key=lambda x: x.start_time)

        merged = []
        current_event = events[0]

        for event in events[1:]:
            # Check if same label and close in time
            if (event.label == current_event.label and
                    event.start_time - current_event.end_time < time_threshold):
                # Merge events
                current_event = SoundEvent(
                    label=current_event.label,
                    confidence=max(current_event.confidence, event.confidence),
                    start_time=current_event.start_time,
                    end_time=event.end_time
                )
            else:
                merged.append(current_event)
                current_event = event

        merged.append(current_event)
        return merged


class AudioPipeline:
    """Complete audio processing pipeline"""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize AudioPipeline

        Args:
            config: Configuration dictionary with model settings
        """
        logger.info("Initializing Audio Pipeline")

        self.audio_extractor = AudioExtractor(
            sample_rate=config.get("sample_rate", 16000)
        )

        self.speech_recognizer = SpeechRecognizer(
            model_name=config.get("whisper_model", "base"),
            device=config.get("device", "cpu"),
            language=config.get("language", None)
        )

        # Try to load sound classifier, but continue if it fails
        try:
            self.sound_classifier = SoundClassifier(
                sample_rate=config.get("sample_rate", 16000),
                top_k=config.get("top_k_sounds", 5)
            )
            logger.info("Sound classifier loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load sound classifier: {e}")
            logger.warning("Sound event detection will be disabled. Speech recognition will still work.")
            self.sound_classifier = None

        logger.info("Audio Pipeline initialized successfully")

    def process_video(self, video_path: str) -> AudioAnalysis:
        """
        Process audio from video file

        Args:
            video_path: Path to video file

        Returns:
            AudioAnalysis object with complete analysis
        """
        logger.info(f"Processing audio from video: {video_path}")

        try:
            # Extract audio
            audio_path = self.audio_extractor.extract_audio(video_path)

            # Load audio
            audio, sr = self.audio_extractor.load_audio(audio_path)
            duration = len(audio) / sr

            # Transcribe speech
            speech_segments = self.speech_recognizer.transcribe(audio_path)
            has_speech = len(speech_segments) > 0

            # Classify sounds (if classifier available)
            if self.sound_classifier is not None:
                sound_events = self.sound_classifier.classify(audio, sr)
            else:
                logger.info("Skipping sound classification (classifier not available)")
                sound_events = []

            # Get dominant sounds
            sound_counts = {}
            for event in sound_events:
                sound_counts[event.label] = sound_counts.get(event.label, 0) + 1

            dominant_sounds = sorted(sound_counts.keys(), key=lambda x: sound_counts[x], reverse=True)[:5]

            # Clean up temporary audio file
            Path(audio_path).unlink(missing_ok=True)

            logger.info(f"Audio analysis complete: {len(speech_segments)} speech segments, {len(sound_events)} sound events")

            return AudioAnalysis(
                speech_segments=speech_segments,
                sound_events=sound_events,
                duration=duration,
                has_speech=has_speech,
                dominant_sounds=dominant_sounds
            )

        except Exception as e:
            logger.error(f"Audio processing failed: {e}")
            # Return empty analysis
            return AudioAnalysis(
                speech_segments=[],
                sound_events=[],
                duration=0.0,
                has_speech=False,
                dominant_sounds=[]
            )

    def process_audio_file(self, audio_path: str) -> AudioAnalysis:
        """
        Process standalone audio file

        Args:
            audio_path: Path to audio file

        Returns:
            AudioAnalysis object
        """
        logger.info(f"Processing audio file: {audio_path}")

        try:
            # Load audio
            audio, sr = self.audio_extractor.load_audio(audio_path)
            duration = len(audio) / sr

            # Transcribe speech
            speech_segments = self.speech_recognizer.transcribe(audio_path)
            has_speech = len(speech_segments) > 0

            # Classify sounds (if classifier available)
            if self.sound_classifier is not None:
                sound_events = self.sound_classifier.classify(audio, sr)
            else:
                logger.info("Skipping sound classification (classifier not available)")
                sound_events = []

            # Get dominant sounds
            sound_counts = {}
            for event in sound_events:
                sound_counts[event.label] = sound_counts.get(event.label, 0) + 1

            dominant_sounds = sorted(sound_counts.keys(), key=lambda x: sound_counts[x], reverse=True)[:5]

            logger.info(f"Audio analysis complete")

            return AudioAnalysis(
                speech_segments=speech_segments,
                sound_events=sound_events,
                duration=duration,
                has_speech=has_speech,
                dominant_sounds=dominant_sounds
            )

        except Exception as e:
            logger.error(f"Audio processing failed: {e}")
            return AudioAnalysis(
                speech_segments=[],
                sound_events=[],
                duration=0.0,
                has_speech=False,
                dominant_sounds=[]
            )
