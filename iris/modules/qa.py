"""
Question Answering Module
Handles video-grounded question answering using vision-language models
"""

import numpy as np
import cv2
import torch
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import logging

from iris.modules.vision import Frame
from iris.modules.fusion import FusedAnalysis, TimelineEvent

logger = logging.getLogger(__name__)


@dataclass
class Answer:
    """Represents an answer to a question"""
    question: str
    answer: str
    confidence: float
    timestamp: Optional[float]  # Relevant timestamp in video
    context: str  # Context used to answer
    source: str  # Source of answer (visual, audio, fusion)


@dataclass
class VideoIndex:
    """Index of video content for efficient retrieval"""
    frames: List[Frame]
    frame_captions: Dict[int, str]
    timeline: List[TimelineEvent]
    transcript: str
    fused_analysis: FusedAnalysis


class VisualQA:
    """Handles visual question answering using shared captioner or separate model"""

    def __init__(self, shared_captioner=None, model_name: str = "Salesforce/blip-vqa-base",
                 device: str = "cpu", cache_dir: str = None):
        """
        Initialize VisualQA

        Args:
            shared_captioner: Optional shared ImageCaptioner instance (RECOMMENDED)
            model_name: BLIP model for VQA (only used if shared_captioner is None)
            device: Device to run on (cpu/cuda)
            cache_dir: Directory to cache models
        """
        self.device = device
        self.shared_captioner = shared_captioner

        if shared_captioner is not None:
            logger.info("Using shared captioner for Q&A (memory-efficient mode)")
            self.model = None
            self.processor = None
        else:
            # Load separate Q&A model (NOT RECOMMENDED - uses more memory)
            logger.warning("Loading separate Q&A model - this may cause memory issues!")
            logger.info(f"Loading BLIP VQA model: {model_name} on {device}")

            try:
                from transformers import BlipProcessor, BlipForQuestionAnswering

                self.processor = BlipProcessor.from_pretrained(
                    model_name,
                    cache_dir=cache_dir
                )
                self.model = BlipForQuestionAnswering.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    cache_dir=cache_dir
                )
                self.model.to(device)
                self.model.eval()

                logger.info("BLIP VQA model loaded successfully")

            except Exception as e:
                logger.error(f"Failed to load BLIP VQA model: {e}")
                raise

    def answer_question(
        self,
        image: np.ndarray,
        question: str,
        max_length: int = 50
    ) -> Tuple[str, float]:
        """
        Answer a question about an image

        Args:
            image: Input image (BGR format)
            question: Question to answer
            max_length: Maximum answer length

        Returns:
            Tuple of (answer, confidence)
        """
        try:
            # Use shared captioner if available
            if self.shared_captioner is not None:
                return self.shared_captioner.answer_question(image, question, max_length)

            # Otherwise use dedicated Q&A model
            from PIL import Image

            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            # Process inputs
            inputs = self.processor(
                images=pil_image,
                text=question,
                return_tensors="pt"
            ).to(self.device)

            # Generate answer
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=5
                )

            answer = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            # Simple confidence estimation
            confidence = 0.7  # Default confidence

            return answer.strip(), confidence

        except Exception as e:
            logger.error(f"VQA failed: {e}")
            return "Unable to answer the question", 0.0


class QuestionClassifier:
    """Classifies questions by type and identifies relevant modality"""

    QUESTION_TYPES = {
        'visual': ['what', 'who', 'where', 'which', 'color', 'show', 'see', 'look', 'appear'],
        'audio': ['hear', 'sound', 'say', 'speak', 'talk', 'listen', 'voice'],
        'temporal': ['when', 'time', 'before', 'after', 'during', 'start', 'end', 'first', 'last'],
        'counting': ['how many', 'count', 'number of'],
        'causal': ['why', 'because', 'reason', 'cause'],
    }

    def classify(self, question: str) -> Tuple[str, List[str]]:
        """
        Classify question type and identify relevant modalities

        Args:
            question: Question text

        Returns:
            Tuple of (primary_type, relevant_modalities)
        """
        question_lower = question.lower()

        # Determine question type
        question_type = 'general'
        for q_type, keywords in self.QUESTION_TYPES.items():
            if any(keyword in question_lower for keyword in keywords):
                question_type = q_type
                break

        # Determine relevant modalities
        modalities = []

        if question_type in ['visual', 'counting']:
            modalities.append('visual')
        if question_type == 'audio' or any(word in question_lower for word in ['say', 'speak', 'talk']):
            modalities.append('audio')
        if question_type == 'temporal':
            modalities.extend(['visual', 'audio'])

        # Default to all modalities if none identified
        if not modalities:
            modalities = ['visual', 'audio', 'fusion']

        return question_type, modalities


class VideoQA:
    """Main video question answering system"""

    def __init__(self, config: Dict[str, Any], shared_captioner=None):
        """
        Initialize VideoQA

        Args:
            config: Configuration dictionary
            shared_captioner: Optional shared ImageCaptioner instance (RECOMMENDED)
        """
        logger.info("Initializing Video QA System")

        qa_config = config.get("qa_settings", {})
        share_model = qa_config.get("share_captioner_model", True)

        # Use shared captioner if enabled and available
        if share_model and shared_captioner is not None:
            self.visual_qa = VisualQA(shared_captioner=shared_captioner)
        else:
            # Load separate Q&A model
            self.visual_qa = VisualQA(
                shared_captioner=None,
                model_name=qa_config.get("model_name", "Salesforce/blip-vqa-base"),
                device=qa_config.get("device", "cpu"),
                cache_dir=qa_config.get("cache_dir")
            )

        self.classifier = QuestionClassifier()
        self.confidence_threshold = qa_config.get("confidence_threshold", 0.3)

        self.video_index: Optional[VideoIndex] = None

        logger.info("Video QA System initialized successfully")

    def index_video(
        self,
        frames: List[Frame],
        frame_captions: Dict[int, str],
        fused_analysis: FusedAnalysis
    ):
        """
        Create searchable index of video content

        Args:
            frames: Video frames
            frame_captions: Frame captions dictionary
            fused_analysis: Fused multimodal analysis
        """
        logger.info("Indexing video content for QA")

        # Build transcript from speech segments
        transcript_parts = []
        for event in fused_analysis.timeline:
            if event.event_type == 'speech':
                transcript_parts.append(event.content)

        transcript = " ".join(transcript_parts)

        self.video_index = VideoIndex(
            frames=frames,
            frame_captions=frame_captions,
            timeline=fused_analysis.timeline,
            transcript=transcript,
            fused_analysis=fused_analysis
        )

        logger.info(f"Video indexed: {len(frames)} frames, {len(fused_analysis.timeline)} events")

    def answer(self, question: str) -> Answer:
        """
        Answer a question about the indexed video

        Args:
            question: Question to answer

        Returns:
            Answer object
        """
        if self.video_index is None:
            logger.error("Video not indexed. Call index_video() first.")
            return Answer(
                question=question,
                answer="Video not indexed. Please process the video first.",
                confidence=0.0,
                timestamp=None,
                context="",
                source="error"
            )

        logger.info(f"Answering question: {question}")

        # Classify question
        q_type, modalities = self.classifier.classify(question)
        logger.debug(f"Question type: {q_type}, Modalities: {modalities}")

        # Route to appropriate handler
        if q_type == 'visual' or q_type == 'counting':
            return self._answer_visual_question(question)
        elif q_type == 'audio':
            return self._answer_audio_question(question)
        elif q_type == 'temporal':
            return self._answer_temporal_question(question)
        else:
            return self._answer_general_question(question)

    def _answer_visual_question(self, question: str) -> Answer:
        """Answer visual questions"""
        # Find most relevant frame
        # Simple approach: ask about middle frame or all frames and aggregate
        middle_idx = len(self.video_index.frames) // 2
        middle_frame = self.video_index.frames[middle_idx]

        answer_text, confidence = self.visual_qa.answer_question(
            middle_frame.image,
            question
        )

        return Answer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            timestamp=middle_frame.timestamp,
            context=self.video_index.frame_captions.get(middle_idx, ""),
            source="visual"
        )

    def _answer_audio_question(self, question: str) -> Answer:
        """Answer audio/speech questions"""
        question_lower = question.lower()

        # Search transcript for relevant information
        if 'say' in question_lower or 'speak' in question_lower or 'talk' in question_lower:
            if self.video_index.transcript:
                # Return transcript
                answer_text = f"The speech in the video says: \"{self.video_index.transcript}\""
                confidence = 0.9
            else:
                answer_text = "No speech detected in the video."
                confidence = 0.8
        else:
            # Search for specific sounds
            sound_events = [e for e in self.video_index.timeline if e.event_type == 'sound']
            if sound_events:
                sounds = [e.content for e in sound_events[:5]]
                answer_text = f"Sounds detected: {', '.join(sounds)}"
                confidence = 0.7
            else:
                answer_text = "No significant sounds detected."
                confidence = 0.6

        return Answer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            timestamp=None,
            context=self.video_index.transcript,
            source="audio"
        )

    def _answer_temporal_question(self, question: str) -> Answer:
        """Answer temporal questions (when, before, after)"""
        question_lower = question.lower()

        # Look for temporal keywords and extract relevant timeline events
        relevant_events = []

        if 'start' in question_lower or 'begin' in question_lower or 'first' in question_lower:
            # Get first few events
            relevant_events = self.video_index.timeline[:3]
        elif 'end' in question_lower or 'last' in question_lower:
            # Get last few events
            relevant_events = self.video_index.timeline[-3:]
        else:
            # Get all events
            relevant_events = self.video_index.timeline

        # Build answer from events
        if relevant_events:
            event_descriptions = []
            for event in relevant_events[:5]:  # Limit to 5 events
                desc = f"At {event.timestamp:.1f}s: {event.content}"
                event_descriptions.append(desc)

            answer_text = ". ".join(event_descriptions)
            confidence = 0.7
        else:
            answer_text = "No temporal information available."
            confidence = 0.3

        return Answer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            timestamp=relevant_events[0].timestamp if relevant_events else None,
            context="Timeline events",
            source="temporal"
        )

    def _answer_general_question(self, question: str) -> Answer:
        """Answer general questions using fusion analysis"""
        # Use the overall summary as context
        summary = self.video_index.fused_analysis.summary

        # Simple keyword matching approach
        # In production, would use more sophisticated retrieval
        question_lower = question.lower()

        # Build answer from summary and key moments
        answer_parts = [summary]

        # Add relevant key moments
        key_moments = self.video_index.fused_analysis.key_moments[:3]
        if key_moments:
            moment_descriptions = [desc for _, desc in key_moments]
            answer_parts.extend(moment_descriptions)

        answer_text = " ".join(answer_parts)
        confidence = 0.6

        return Answer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            timestamp=None,
            context=summary,
            source="fusion"
        )

    def batch_answer(self, questions: List[str]) -> List[Answer]:
        """
        Answer multiple questions

        Args:
            questions: List of questions

        Returns:
            List of Answer objects
        """
        logger.info(f"Answering {len(questions)} questions")
        return [self.answer(q) for q in questions]
