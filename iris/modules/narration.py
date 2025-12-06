"""
Narration Module
Handles text-to-speech generation and narration creation
"""

import os
import tempfile
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass
import logging

from iris.modules.fusion import FusedAnalysis, NarrativeSegment

logger = logging.getLogger(__name__)


@dataclass
class Narration:
    """Represents a generated narration"""
    text: str
    audio_path: Optional[str]
    duration: float
    segments: List[str]


class TextToSpeechEngine:
    """Handles text-to-speech conversion"""

    def __init__(self, engine: str = "gtts", language: str = "en", speed: int = 150):
        """
        Initialize TextToSpeechEngine

        Args:
            engine: TTS engine to use (gtts, pyttsx3)
            language: Language code for TTS
            speed: Speech speed in words per minute (for pyttsx3)
        """
        self.engine_type = engine
        self.language = language
        self.speed = speed

        logger.info(f"Initializing TTS Engine: {engine}")

        if engine == "gtts":
            self._init_gtts()
        elif engine == "pyttsx3":
            self._init_pyttsx3()
        else:
            raise ValueError(f"Unknown TTS engine: {engine}")

    def _init_gtts(self):
        """Initialize Google Text-to-Speech"""
        try:
            from gtts import gTTS
            self.gtts = gTTS
            logger.info("gTTS initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize gTTS: {e}")
            raise

    def _init_pyttsx3(self):
        """Initialize pyttsx3"""
        try:
            import pyttsx3
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', self.speed)
            logger.info("pyttsx3 initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize pyttsx3: {e}")
            raise

    def synthesize(self, text: str, output_path: Optional[str] = None) -> str:
        """
        Convert text to speech

        Args:
            text: Text to convert
            output_path: Optional output path for audio file

        Returns:
            Path to generated audio file
        """
        if self.engine_type == "gtts":
            return self._synthesize_gtts(text, output_path)
        elif self.engine_type == "pyttsx3":
            return self._synthesize_pyttsx3(text, output_path)
        else:
            raise ValueError(f"Unknown engine: {self.engine_type}")

    def _synthesize_gtts(self, text: str, output_path: Optional[str] = None) -> str:
        """Synthesize using gTTS"""
        try:
            if output_path is None:
                temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                output_path = temp_file.name
                temp_file.close()

            tts = self.gtts(text=text, lang=self.language, slow=False)
            tts.save(output_path)

            logger.info(f"Audio synthesized with gTTS: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"gTTS synthesis failed: {e}")
            raise

    def _synthesize_pyttsx3(self, text: str, output_path: Optional[str] = None) -> str:
        """Synthesize using pyttsx3"""
        try:
            if output_path is None:
                temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                output_path = temp_file.name
                temp_file.close()

            self.tts_engine.save_to_file(text, output_path)
            self.tts_engine.runAndWait()

            logger.info(f"Audio synthesized with pyttsx3: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"pyttsx3 synthesis failed: {e}")
            raise


class TextSummarizer:
    """Summarizes text using T5 or BART models"""

    def __init__(self, model_type: str = "t5", max_length: int = 150, min_length: int = 40):
        """
        Initialize TextSummarizer

        Args:
            model_type: Model to use ('t5' or 'bart')
            max_length: Maximum summary length
            min_length: Minimum summary length
        """
        self.model_type = model_type
        self.max_length = max_length
        self.min_length = min_length
        self.model = None
        self.tokenizer = None

        logger.info(f"Initializing TextSummarizer with {model_type}")
        self._load_model()

    def _load_model(self):
        """Load summarization model"""
        try:
            from transformers import pipeline

            if self.model_type == "t5":
                try:
                    # Try T5-small first (fast, lightweight)
                    self.summarizer = pipeline("summarization", model="t5-small", device=-1)
                    logger.info("T5-small model loaded successfully")
                except Exception as e:
                    logger.warning(f"T5-small failed: {e}, trying BART...")
                    # Fallback to BART
                    self.model_type = "bart"
                    self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=-1)
                    logger.info("BART model loaded successfully (fallback)")

            elif self.model_type == "bart":
                try:
                    self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=-1)
                    logger.info("BART model loaded successfully")
                except Exception as e:
                    logger.warning(f"BART failed: {e}, trying T5...")
                    # Fallback to T5
                    self.model_type = "t5"
                    self.summarizer = pipeline("summarization", model="t5-small", device=-1)
                    logger.info("T5-small model loaded successfully (fallback)")

        except Exception as e:
            logger.warning(f"Failed to load summarization model: {e}. Summarization will be disabled.")
            self.summarizer = None

    def summarize(self, text: str) -> str:
        """
        Summarize text

        Args:
            text: Text to summarize

        Returns:
            Summarized text
        """
        if not self.summarizer or not text:
            return text

        try:
            # Split long text into chunks if needed (models have token limits)
            max_input_length = 1024
            if len(text.split()) > max_input_length:
                # Truncate or split into chunks
                words = text.split()
                text = " ".join(words[:max_input_length])

            result = self.summarizer(
                text,
                max_length=self.max_length,
                min_length=self.min_length,
                do_sample=False
            )

            summary = result[0]['summary_text']
            logger.info(f"Summarized text: {len(text)} chars → {len(summary)} chars")
            return summary

        except Exception as e:
            logger.warning(f"Summarization failed: {e}. Returning original text.")
            return text


class NarrationComposer:
    """Composes narrations from fused multimodal analysis"""

    def __init__(self, style: str = "moderate", include_timestamps: bool = True, use_summarizer: bool = True):
        """
        Initialize NarrationComposer

        Args:
            style: Narration style (brief, moderate, detailed)
            include_timestamps: Whether to include timestamps in narration
            use_summarizer: Whether to use T5/BART summarization
        """
        self.style = style
        self.include_timestamps = include_timestamps
        self.use_summarizer = use_summarizer

        # Initialize summarizer if requested
        # NOTE: Disabled by default as it was making narrations less coherent
        self.summarizer = None
        if use_summarizer:
            try:
                logger.info("T5/BART summarization is available but disabled by default for better coherence")
                # self.summarizer = TextSummarizer(model_type="t5")  # Disabled
            except Exception as e:
                logger.warning(f"Could not initialize summarizer: {e}")

        logger.info(f"NarrationComposer initialized with style={style}, summarizer=disabled")

    def compose(self, fused_analysis: FusedAnalysis) -> str:
        """
        Compose narration text from fused analysis

        Args:
            fused_analysis: Fused multimodal analysis

        Returns:
            Narration text
        """
        logger.info("Composing narration")

        narration_parts = []

        # Add introduction
        intro = self._compose_introduction(fused_analysis)
        narration_parts.append(intro)

        # Add segment descriptions based on style
        if self.style == "brief":
            segments_text = self._compose_brief(fused_analysis)
        elif self.style == "detailed":
            segments_text = self._compose_detailed(fused_analysis)
        else:  # moderate
            segments_text = self._compose_moderate(fused_analysis)

        # Apply summarization if enabled (for moderate/detailed styles)
        if self.summarizer and self.style in ["moderate", "detailed"] and len(segments_text.split()) > 100:
            logger.info("Applying T5/BART summarization to narration")
            segments_text = self.summarizer.summarize(segments_text)

        narration_parts.append(segments_text)

        # Skip conclusion for more natural flow (optional)
        # conclusion = self._compose_conclusion(fused_analysis)
        # narration_parts.append(conclusion)

        narration = "\n\n".join(narration_parts)
        logger.info(f"Narration composed: {len(narration)} characters")

        return narration

    def _compose_introduction(self, analysis: FusedAnalysis) -> str:
        """Compose introduction"""
        # Just use the summary - don't repeat duration information
        return analysis.summary

    def _compose_brief(self, analysis: FusedAnalysis) -> str:
        """Compose brief narration (key moments only)"""
        parts = []

        for timestamp, description in analysis.key_moments:
            if self.include_timestamps:
                time_str = f"At {timestamp:.1f} seconds"
                parts.append(f"{time_str}: {description}")
            else:
                parts.append(description)

        return " ".join(parts)

    def _compose_moderate(self, analysis: FusedAnalysis) -> str:
        """Compose moderate narration (segment summaries with natural flow)"""
        if not analysis.segments:
            return ""

        parts = []
        connectors = ["Then", "Next", "After that", "Subsequently", "Following this"]

        for i, segment in enumerate(analysis.segments):
            description = segment.description

            # Add connecting words for natural flow (except first segment)
            if i > 0 and i < len(connectors) + 1:
                # Use connectors for first few segments, then use "Later" for rest
                connector = connectors[min(i-1, len(connectors)-1)] if i <= len(connectors) else "Later"
                description = f"{connector}, {description[0].lower()}{description[1:]}"

            parts.append(description)

        # Join with periods and spaces for natural flow
        return ". ".join(parts) + "."

    def _compose_detailed(self, analysis: FusedAnalysis) -> str:
        """Compose detailed narration (all information with natural flow)"""
        if not analysis.segments:
            return ""

        parts = []
        connectors = ["Then", "Next", "After that", "Subsequently", "Following this"]

        for i, segment in enumerate(analysis.segments):
            segment_parts = []

            # Description (main action)
            description = segment.description

            # Add connecting words for natural flow (except first segment)
            if i > 0 and i < len(connectors) + 1:
                connector = connectors[min(i-1, len(connectors)-1)] if i <= len(connectors) else "Later"
                description = f"{connector}, {description[0].lower()}{description[1:]}"

            segment_parts.append(description)

            # Additional details (more subtle)
            if segment.key_objects:
                objects = ", ".join(segment.key_objects[:3])  # Limit to top 3
                segment_parts.append(f"with visible {objects}")

            if segment.emotions and any(e != 'neutral' for e in segment.emotions):
                non_neutral_emotions = [e for e in set(segment.emotions) if e != 'neutral']
                if non_neutral_emotions:
                    emotions = ", ".join(non_neutral_emotions)
                    segment_parts.append(f"showing {emotions} emotions")

            parts.append(" ".join(segment_parts))

        # Join with periods for natural flow
        return ". ".join(parts) + "."

    def _compose_conclusion(self, analysis: FusedAnalysis) -> str:
        """Compose conclusion"""
        return "End of video narration."

    def compose_segments(self, fused_analysis: FusedAnalysis) -> List[str]:
        """
        Compose narration as list of segment texts

        Args:
            fused_analysis: Fused analysis

        Returns:
            List of segment narration texts
        """
        segments = []

        for segment in fused_analysis.segments:
            if self.include_timestamps:
                time_str = f"At {segment.start_time:.1f} seconds: "
            else:
                time_str = ""

            segment_text = f"{time_str}{segment.description}"
            segments.append(segment_text)

        return segments


class NarrationPipeline:
    """Complete narration generation pipeline"""

    def __init__(self, config: dict):
        """
        Initialize NarrationPipeline

        Args:
            config: Configuration dictionary
        """
        logger.info("Initializing Narration Pipeline")

        self.tts_engine = TextToSpeechEngine(
            engine=config.get("tts_engine", "gtts"),
            language=config.get("language", "en"),
            speed=config.get("speed", 150)
        )

        self.composer = NarrationComposer(
            style=config.get("narration_style", "moderate"),
            include_timestamps=config.get("include_timestamps", True)
        )

        logger.info("Narration Pipeline initialized successfully")

    def generate_narration(
        self,
        fused_analysis: FusedAnalysis,
        generate_audio: bool = True,
        output_path: Optional[str] = None
    ) -> Narration:
        """
        Generate complete narration with optional audio

        Args:
            fused_analysis: Fused multimodal analysis
            generate_audio: Whether to generate audio file
            output_path: Optional output path for audio

        Returns:
            Narration object
        """
        logger.info("Generating narration")

        # Compose text
        narration_text = self.composer.compose(fused_analysis)

        # Get segment texts
        segment_texts = self.composer.compose_segments(fused_analysis)

        # Generate audio if requested
        audio_path = None
        if generate_audio:
            try:
                audio_path = self.tts_engine.synthesize(narration_text, output_path)
            except Exception as e:
                logger.error(f"Failed to generate audio: {e}")

        return Narration(
            text=narration_text,
            audio_path=audio_path,
            duration=fused_analysis.duration,
            segments=segment_texts
        )

    def generate_segment_audio(
        self,
        segment_text: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate audio for a single segment

        Args:
            segment_text: Text to synthesize
            output_path: Optional output path

        Returns:
            Path to generated audio file
        """
        return self.tts_engine.synthesize(segment_text, output_path)
