"""
Multimodal Fusion Module
Combines visual, audio, and emotion information into coherent narratives
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict
import logging

from iris.modules.vision import VisualAnalysis
from iris.modules.audio import AudioAnalysis, SpeechSegment, SoundEvent
from iris.modules.emotion import EmotionAnalysis

logger = logging.getLogger(__name__)


@dataclass
class TimelineEvent:
    """Represents an event on the multimodal timeline"""
    timestamp: float
    duration: float
    event_type: str  # 'visual', 'speech', 'sound', 'emotion'
    content: str
    confidence: float
    metadata: Dict[str, Any]


@dataclass
class NarrativeSegment:
    """Represents a coherent narrative segment"""
    start_time: float
    end_time: float
    description: str
    visual_elements: List[str]
    audio_elements: List[str]
    emotions: List[str]
    key_objects: List[str]
    scene_type: str


@dataclass
class FusedAnalysis:
    """Complete fused multimodal analysis"""
    timeline: List[TimelineEvent]
    segments: List[NarrativeSegment]
    summary: str
    duration: float
    key_moments: List[Tuple[float, str]]  # (timestamp, description)


class TemporalAligner:
    """Aligns events from different modalities temporally"""

    def __init__(self, tolerance: float = 0.5):
        """
        Initialize TemporalAligner

        Args:
            tolerance: Time tolerance for alignment (seconds)
        """
        self.tolerance = tolerance
        logger.info(f"TemporalAligner initialized with tolerance={tolerance}s")

    def create_timeline(
        self,
        visual_analyses: List[VisualAnalysis],
        audio_analysis: AudioAnalysis,
        emotion_analyses: List[EmotionAnalysis]
    ) -> List[TimelineEvent]:
        """
        Create unified timeline from all modalities

        Args:
            visual_analyses: List of visual frame analyses
            audio_analysis: Audio analysis result
            emotion_analyses: List of emotion analyses

        Returns:
            Sorted list of timeline events
        """
        timeline = []

        # Add visual events
        for va in visual_analyses:
            timeline.append(TimelineEvent(
                timestamp=va.timestamp,
                duration=0.0,  # Instantaneous
                event_type='visual',
                content=va.caption,
                confidence=va.scene_confidence,
                metadata={
                    'scene_type': va.scene_type,
                    'objects': [obj.class_name for obj in va.objects],
                    'num_objects': len(va.objects)
                }
            ))

        # Add speech events
        for speech in audio_analysis.speech_segments:
            timeline.append(TimelineEvent(
                timestamp=speech.start_time,
                duration=speech.end_time - speech.start_time,
                event_type='speech',
                content=speech.text,
                confidence=1.0 - speech.confidence,  # Whisper returns no_speech_prob
                metadata={
                    'language': speech.language
                }
            ))

        # Add sound events
        for sound in audio_analysis.sound_events:
            timeline.append(TimelineEvent(
                timestamp=sound.start_time,
                duration=sound.end_time - sound.start_time,
                event_type='sound',
                content=sound.label,
                confidence=sound.confidence,
                metadata={}
            ))

        # Add emotion events
        for ea in emotion_analyses:
            if ea.fused_emotion != 'neutral' or ea.fused_confidence > 0.6:
                timeline.append(TimelineEvent(
                    timestamp=ea.timestamp,
                    duration=0.0,
                    event_type='emotion',
                    content=ea.emotion_description,
                    confidence=ea.fused_confidence,
                    metadata={
                        'emotion': ea.fused_emotion,
                        'num_faces': len(ea.visual_emotions)
                    }
                ))

        # Sort by timestamp
        timeline.sort(key=lambda x: x.timestamp)

        logger.info(f"Created timeline with {len(timeline)} events")
        return timeline

    def group_by_time_window(
        self,
        timeline: List[TimelineEvent],
        window_size: float = 5.0
    ) -> Dict[float, List[TimelineEvent]]:
        """
        Group timeline events by time windows

        Args:
            timeline: List of timeline events
            window_size: Size of time window in seconds

        Returns:
            Dictionary mapping window start time to events
        """
        windows = defaultdict(list)

        for event in timeline:
            window_start = (event.timestamp // window_size) * window_size
            windows[window_start].append(event)

        return dict(windows)


class NarrativeGenerator:
    """Generates coherent narrative descriptions from multimodal data"""

    def __init__(self, style: str = "descriptive"):
        """
        Initialize NarrativeGenerator

        Args:
            style: Narrative style (descriptive, concise, detailed)
        """
        self.style = style
        logger.info(f"NarrativeGenerator initialized with style={style}")

    def generate_segment_description(
        self,
        events: List[TimelineEvent],
        start_time: float,
        end_time: float
    ) -> NarrativeSegment:
        """
        Generate narrative for a time segment

        Args:
            events: Events in this segment
            start_time: Segment start time
            end_time: Segment end time

        Returns:
            NarrativeSegment with description
        """
        # Separate events by type
        visual_events = [e for e in events if e.event_type == 'visual']
        speech_events = [e for e in events if e.event_type == 'speech']
        sound_events = [e for e in events if e.event_type == 'sound']
        emotion_events = [e for e in events if e.event_type == 'emotion']

        # Extract key elements
        visual_elements = []
        key_objects = set()
        scene_types = []

        for ve in visual_events:
            visual_elements.append(ve.content)
            scene_types.append(ve.metadata.get('scene_type', 'unknown'))
            key_objects.update(ve.metadata.get('objects', []))

        # Get most common scene type
        scene_type = max(set(scene_types), key=scene_types.count) if scene_types else 'unknown'

        # Build description
        description_parts = []

        # Add scene context
        if visual_events:
            main_visual = visual_events[0].content
            description_parts.append(f"The scene shows {main_visual}")

        # Add emotion context - ONLY if faces were actually detected
        if emotion_events:
            emotion_event = emotion_events[0]
            num_faces = emotion_event.metadata.get('num_faces', 0)
            # Only add emotion description if faces were detected
            if num_faces > 0:
                emotion_desc = emotion_event.content
                description_parts.append(emotion_desc)

        # Add speech - filter out invalid transcriptions
        if speech_events:
            # Filter out noise and invalid transcriptions
            valid_speech_texts = []
            for e in speech_events:
                text = e.content.strip()
                # Skip if it's just percentages, numbers, or very short noise
                if text and len(text) > 3:
                    # Skip if it's mostly percentages or numbers
                    if not (text.replace('%', '').replace('.', '').replace(' ', '').isdigit()):
                        valid_speech_texts.append(text)

            if valid_speech_texts:
                combined_speech = " ".join(valid_speech_texts)
                if len(combined_speech) > 150:
                    combined_speech = combined_speech[:147] + "..."
                description_parts.append(f"Speech: \"{combined_speech}\"")

        # Add prominent sounds
        if sound_events:
            prominent_sounds = [e.content for e in sound_events if e.confidence > 0.3][:3]
            if prominent_sounds:
                sounds_str = ", ".join(prominent_sounds)
                description_parts.append(f"Sounds: {sounds_str}")

        description = ". ".join(description_parts) + "."

        return NarrativeSegment(
            start_time=start_time,
            end_time=end_time,
            description=description,
            visual_elements=visual_elements,
            audio_elements=[e.content for e in speech_events + sound_events],
            emotions=[e.metadata.get('emotion', 'neutral') for e in emotion_events],
            key_objects=list(key_objects),
            scene_type=scene_type
        )

    def identify_key_moments(
        self,
        timeline: List[TimelineEvent]
    ) -> List[Tuple[float, str]]:
        """
        Identify key moments in the video

        Args:
            timeline: Complete timeline

        Returns:
            List of (timestamp, description) tuples
        """
        key_moments = []

        # Key moments are high-confidence events or scene changes
        prev_scene = None

        for event in timeline:
            # High confidence visual events
            if event.event_type == 'visual' and event.confidence > 0.8:
                if event.metadata.get('scene_type') != prev_scene:
                    key_moments.append((event.timestamp, f"Scene change: {event.content}"))
                    prev_scene = event.metadata.get('scene_type')

            # Any speech is a key moment
            if event.event_type == 'speech':
                preview = event.content[:50] + "..." if len(event.content) > 50 else event.content
                key_moments.append((event.timestamp, f"Speech: {preview}"))

            # Strong emotions
            if event.event_type == 'emotion' and event.confidence > 0.7:
                key_moments.append((event.timestamp, f"Emotion: {event.content}"))

        # Limit to top 10 key moments
        key_moments = key_moments[:10]

        logger.info(f"Identified {len(key_moments)} key moments")
        return key_moments


class MultimodalFusion:
    """Main fusion pipeline combining all modalities"""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MultimodalFusion

        Args:
            config: Configuration dictionary
        """
        logger.info("Initializing Multimodal Fusion Pipeline")

        self.temporal_aligner = TemporalAligner(
            tolerance=config.get("alignment_tolerance", 0.5)
        )

        self.narrative_generator = NarrativeGenerator(
            style=config.get("narrative_style", "descriptive")
        )

        self.temporal_window = config.get("temporal_window", 5.0)
        self.similarity_threshold = config.get("similarity_threshold", 0.8)  # Skip if >80% similar

        logger.info("Multimodal Fusion Pipeline initialized successfully")

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two text descriptions

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score between 0 and 1
        """
        # Simple word-based similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union) if union else 0.0

    def fuse(
        self,
        visual_analyses: List[VisualAnalysis],
        audio_analysis: AudioAnalysis,
        emotion_analyses: Optional[List[EmotionAnalysis]] = None
    ) -> FusedAnalysis:
        """
        Fuse all modalities into unified analysis

        Args:
            visual_analyses: Visual frame analyses
            audio_analysis: Audio analysis
            emotion_analyses: Optional emotion analyses

        Returns:
            FusedAnalysis with complete multimodal understanding
        """
        logger.info("Starting multimodal fusion")

        if emotion_analyses is None:
            emotion_analyses = []

        # Create timeline
        timeline = self.temporal_aligner.create_timeline(
            visual_analyses,
            audio_analysis,
            emotion_analyses
        )

        # Group events by time windows
        windows = self.temporal_aligner.group_by_time_window(
            timeline,
            self.temporal_window
        )

        # Generate narrative segments with similarity filtering
        segments = []
        prev_description = None

        for window_start in sorted(windows.keys()):
            window_events = windows[window_start]
            window_end = window_start + self.temporal_window

            segment = self.narrative_generator.generate_segment_description(
                window_events,
                window_start,
                window_end
            )

            # Check if this segment is too similar to previous one
            if prev_description is not None:
                similarity = self._calculate_similarity(segment.description, prev_description)
                if similarity > self.similarity_threshold:
                    logger.debug(f"Skipping similar segment (similarity={similarity:.2f}): {segment.description[:50]}...")
                    continue

            segments.append(segment)
            prev_description = segment.description

        # Identify key moments
        key_moments = self.narrative_generator.identify_key_moments(timeline)

        # Calculate total duration BEFORE generating summary
        duration = max(
            max([va.timestamp for va in visual_analyses]) if visual_analyses else 0,
            audio_analysis.duration
        )

        # Generate overall summary with correct duration
        summary = self._generate_summary(segments, audio_analysis, duration)

        logger.info("Multimodal fusion complete")

        return FusedAnalysis(
            timeline=timeline,
            segments=segments,
            summary=summary,
            duration=duration,
            key_moments=key_moments
        )

    def _generate_summary(
        self,
        segments: List[NarrativeSegment],
        audio_analysis: AudioAnalysis,
        actual_duration: float
    ) -> str:
        """Generate overall video summary"""
        summary_parts = []

        # Video duration - use the actual duration passed in
        summary_parts.append(f"This video is approximately {actual_duration:.1f} seconds long.")

        # Overall scene types
        scene_types = [s.scene_type for s in segments]
        most_common_scene = max(set(scene_types), key=scene_types.count)
        summary_parts.append(f"The video primarily takes place in a {most_common_scene} setting.")

        # Speech summary
        if audio_analysis.has_speech:
            num_segments = len(audio_analysis.speech_segments)
            summary_parts.append(f"Contains {num_segments} speech segment(s).")

        # Dominant sounds
        if audio_analysis.dominant_sounds:
            sounds = ", ".join(audio_analysis.dominant_sounds[:3])
            summary_parts.append(f"Prominent sounds include: {sounds}.")

        # Key objects across all segments
        all_objects = set()
        for segment in segments:
            all_objects.update(segment.key_objects)

        if all_objects:
            top_objects = list(all_objects)[:5]
            objects_str = ", ".join(top_objects)
            summary_parts.append(f"Key objects: {objects_str}.")

        return " ".join(summary_parts)
