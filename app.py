"""
IRIS - Interactive Real-time Insight System
Streamlit Web Application

Main interface for video processing, analysis, and narration
"""

import streamlit as st
import sys
from pathlib import Path
import tempfile
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import IRIS modules
from iris.modules import vision, audio, emotion, fusion, narration, qa
from iris.utils import video_utils, file_utils, logging_utils
import config

# Setup logging
logger = logging_utils.setup_logging(
    level=config.LOGGING_SETTINGS['level'],
    console=True
)

# Page configuration
st.set_page_config(
    page_title=config.UI_SETTINGS['page_title'],
    page_icon=config.UI_SETTINGS['page_icon'],
    layout=config.UI_SETTINGS['layout'],
    initial_sidebar_state=config.UI_SETTINGS['sidebar_state']
)

# Initialize session state
if 'processed_video' not in st.session_state:
    st.session_state.processed_video = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'narration' not in st.session_state:
    st.session_state.narration = None
if 'video_path' not in st.session_state:
    st.session_state.video_path = None
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None


def main():
    """Main application"""

    # Header
    st.title("👁️ IRIS - Interactive Real-time Insight System")
    st.markdown("**Multimodal AI Scene Narrator for Accessible Video Understanding**")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Input mode selection
        input_mode = st.radio(
            "Video Input Mode",
            ["Upload File", "URL/Link", "Webcam (Coming Soon)"],
            help="Choose how to input your video"
        )

        st.markdown("---")

        # Processing settings
        st.subheader("Processing Options")

        processing_mode = st.selectbox(
            "Processing Mode",
            ["Fast", "Moderate", "Detailed"],
            index=1,
            help="Fast: keyframes only, Moderate: balanced, Detailed: full analysis"
        )

        enable_emotion = st.checkbox(
            "Enable Emotion Recognition",
            value=True,
            help="Detect emotions from faces and audio"
        )

        enable_qa = st.checkbox(
            "Enable Q&A Mode",
            value=config.QA_SETTINGS.get('enabled', True),
            help="Allow asking questions about the video (Now memory-efficient with model sharing!)"
        )

        st.markdown("---")

        # Narration settings
        st.subheader("Narration Settings")

        narration_style = st.selectbox(
            "Narration Style",
            ["Brief", "Moderate", "Detailed"],
            index=1
        )

        generate_audio = st.checkbox(
            "Generate Audio Narration",
            value=True
        )

        tts_engine = st.selectbox(
            "Text-to-Speech Engine",
            ["gTTS (Google)", "pyttsx3 (Offline)"],
            index=0
        )

    # Main content
    video_file = None
    video_path = None

    # Input section based on mode
    if input_mode == "Upload File":
        st.header("📁 Upload Video")
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'],
            help="Upload a video file to analyze"
        )

        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name

            st.success(f"✅ Video uploaded: {uploaded_file.name}")

            # Show video preview
            st.video(video_path)

            # Get video info
            video_info = video_utils.get_video_info(video_path)
            if video_info:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Duration", f"{video_info['duration']:.1f}s")
                with col2:
                    st.metric("Resolution", video_info['resolution'])
                with col3:
                    st.metric("FPS", f"{video_info['fps']:.1f}")

    elif input_mode == "URL/Link":
        st.header("🔗 Download from URL")
        video_url = st.text_input(
            "Enter video URL",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Supports YouTube, Vimeo, and many other platforms"
        )

        if video_url and st.button("Download Video"):
            if video_utils.is_valid_url(video_url):
                with st.spinner("Downloading video..."):
                    try:
                        downloaded_path = video_utils.download_video_from_url(video_url)
                        # Store in session state so it persists
                        st.session_state.video_path = downloaded_path
                        video_path = downloaded_path
                        st.success("✅ Video downloaded successfully!")
                        st.video(video_path)

                        # Get video info
                        video_info = video_utils.get_video_info(video_path)
                        if video_info:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Duration", f"{video_info['duration']:.1f}s")
                            with col2:
                                st.metric("Resolution", video_info['resolution'])
                            with col3:
                                st.metric("FPS", f"{video_info['fps']:.1f}")

                    except Exception as e:
                        st.error(f"❌ Failed to download video: {str(e)}")
            else:
                st.error("❌ Invalid URL format")

        # Check if we have a downloaded video in session state
        elif 'video_path' in st.session_state and st.session_state.video_path:
            video_path = st.session_state.video_path
            st.success("✅ Video ready for processing")
            st.video(video_path)

            # Get video info
            video_info = video_utils.get_video_info(video_path)
            if video_info:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Duration", f"{video_info['duration']:.1f}s")
                with col2:
                    st.metric("Resolution", video_info['resolution'])
                with col3:
                    st.metric("FPS", f"{video_info['fps']:.1f}")

    else:  # Webcam
        st.header("📹 Webcam Input")
        st.info("⚠️ Webcam support coming soon!")

    # Process button
    if video_path:
        st.markdown("---")

        if st.button("🚀 Process Video", type="primary", use_container_width=True):
            process_video(
                video_path,
                processing_mode.lower(),
                enable_emotion,
                enable_qa,
                narration_style.lower(),
                generate_audio,
                tts_engine.split()[0].lower()
            )

        # Show results if available
        if st.session_state.analysis_results:
            display_results()


def process_video(
    video_path: str,
    mode: str,
    enable_emotion: bool,
    enable_qa: bool,
    narration_style: str,
    generate_audio: bool,
    tts_engine: str
):
    """Process video through IRIS pipeline"""

    st.session_state.video_path = video_path

    try:
        # Create progress container
        progress_container = st.container()

        with progress_container:
            st.header("🔄 Processing Video")

            progress_bar = st.progress(0)
            status_text = st.empty()

            # Step 1: Visual Processing
            status_text.text("Step 1/5: Analyzing visual content...")
            progress_bar.progress(0.1)

            # Build vision configuration with proper structure
            vision_config = {
                'video_settings': {
                    **config.VIDEO_SETTINGS,
                    'max_frames': 100 if mode == 'fast' else 300,
                },
                'vision_models': config.VISION_MODELS,
            }

            vision_pipeline = vision.VisionPipeline(vision_config)
            visual_analyses = vision_pipeline.process_video(video_path)

            progress_bar.progress(0.3)
            status_text.text(f"✅ Analyzed {len(visual_analyses)} frames")

            # Step 2: Audio Processing
            status_text.text("Step 2/5: Processing audio...")

            audio_config = {
                'sample_rate': 16000,
                'whisper_model': 'base',
                'device': 'cpu',
                'top_k_sounds': 5
            }

            audio_pipeline = audio.AudioPipeline(audio_config)
            audio_analysis = audio_pipeline.process_video(video_path)

            progress_bar.progress(0.5)
            if audio_analysis.has_speech or audio_analysis.sound_events:
                status_text.text(f"✅ Found {len(audio_analysis.speech_segments)} speech segments")
            else:
                status_text.text("⚠️ Audio processing skipped (ffmpeg not available)")
                if not audio_analysis.speech_segments and not audio_analysis.sound_events:
                    st.info("ℹ️ Audio analysis is unavailable. Install ffmpeg for speech recognition and sound detection. Visual analysis continues normally.")

            # Step 3: Emotion Recognition (if enabled)
            emotion_analyses = []
            if enable_emotion:
                status_text.text("Step 3/5: Recognizing emotions...")

                emotion_config = {
                    'face_backend': 'opencv',
                    'emotion_model': 'deepface',  # Use DeepFace (FER broken on Python 3.12)
                    'fusion_strategy': 'weighted',
                    'visual_weight': 0.6,
                    'audio_weight': 0.4
                }

                emotion_pipeline = emotion.EmotionPipeline(emotion_config)

                # Extract frames ONCE before the loop (critical performance fix)
                frames = vision_pipeline.video_processor.extract_frames(video_path)

                # Analyze emotions for each frame
                for i, va in enumerate(visual_analyses):
                    if i < len(frames):
                        ea = emotion_pipeline.analyze_frame(frames[i].image, va.timestamp)
                        emotion_analyses.append(ea)

                progress_bar.progress(0.65)
                status_text.text(f"✅ Analyzed emotions in {len(emotion_analyses)} frames")
            else:
                progress_bar.progress(0.65)

            # Step 4: Multimodal Fusion
            status_text.text("Step 4/5: Fusing multimodal information...")

            fusion_config = {
                'alignment_tolerance': 0.5,
                'narrative_style': 'descriptive',
                'temporal_window': 5.0
            }

            fusion_pipeline = fusion.MultimodalFusion(fusion_config)
            fused_analysis = fusion_pipeline.fuse(visual_analyses, audio_analysis, emotion_analyses)

            progress_bar.progress(0.8)
            status_text.text("✅ Multimodal fusion complete")

            # Step 5: Narration Generation
            status_text.text("Step 5/5: Generating narration...")

            narration_config = {
                'tts_engine': tts_engine,
                'narration_style': narration_style,
                'language': 'en',
                'speed': 150,
                'include_timestamps': True
            }

            narration_pipeline = narration.NarrationPipeline(narration_config)
            narration_result = narration_pipeline.generate_narration(
                fused_analysis,
                generate_audio=generate_audio
            )

            progress_bar.progress(0.95)

            # Setup Q&A if enabled
            if enable_qa:
                try:
                    # Build Q&A config with shared captioner (memory-efficient!)
                    qa_config = {
                        'qa_settings': config.QA_SETTINGS,
                    }

                    # Pass the shared captioner from vision pipeline
                    qa_system = qa.VideoQA(
                        qa_config,
                        shared_captioner=vision_pipeline.captioner
                    )

                    # Index video
                    frame_captions = {i: va.caption for i, va in enumerate(visual_analyses)}
                    frames = vision_pipeline.video_processor.extract_frames(video_path)
                    qa_system.index_video(frames, frame_captions, fused_analysis)

                    st.session_state.qa_system = qa_system
                    st.success("✅ Q&A mode enabled! You can now ask questions about the video.")
                except Exception as e:
                    logger.warning(f"Q&A system initialization failed: {e}. Q&A will be disabled.")
                    st.warning(f"⚠️ Q&A initialization failed: {str(e)}")
                    st.session_state.qa_system = None
                    st.warning("⚠️ Q&A system could not be initialized due to memory constraints. Other features are working normally.")

            progress_bar.progress(1.0)
            status_text.text("✅ Processing complete!")

            # Store results
            st.session_state.analysis_results = {
                'visual_analyses': visual_analyses,
                'audio_analysis': audio_analysis,
                'emotion_analyses': emotion_analyses,
                'fused_analysis': fused_analysis
            }
            st.session_state.narration = narration_result

            st.success("🎉 Video processing complete!")

    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        logger.error(f"Processing error: {e}", exc_info=True)


def display_results():
    """Display analysis results"""

    st.markdown("---")
    st.header("📊 Analysis Results")

    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📝 Summary",
        "🎭 Timeline",
        "😊 Emotions",
        "💬 Narration",
        "❓ Q&A",
        "💾 Export"
    ])

    with tab1:
        display_summary()

    with tab2:
        display_timeline()

    with tab3:
        display_emotions()

    with tab4:
        display_narration()

    with tab5:
        display_qa()

    with tab6:
        display_export()


def display_summary():
    """Display summary view"""

    st.subheader("Video Summary")

    fused_analysis = st.session_state.analysis_results['fused_analysis']

    # Overall summary
    st.markdown(f"**Duration:** {fused_analysis.duration:.2f} seconds")
    st.markdown(f"**Summary:** {fused_analysis.summary}")

    st.markdown("---")

    # Key moments
    st.subheader("🔑 Key Moments")
    for timestamp, description in fused_analysis.key_moments:
        time_str = video_utils.format_timestamp(timestamp)
        st.markdown(f"**{time_str}** - {description}")

    st.markdown("---")

    # Statistics
    col1, col2, col3 = st.columns(3)

    audio_analysis = st.session_state.analysis_results['audio_analysis']

    with col1:
        st.metric("Visual Frames Analyzed", len(st.session_state.analysis_results['visual_analyses']))

    with col2:
        st.metric("Speech Segments", len(audio_analysis.speech_segments))

    with col3:
        st.metric("Sound Events", len(audio_analysis.sound_events))


def display_timeline():
    """Display timeline view"""

    st.subheader("Event Timeline")

    fused_analysis = st.session_state.analysis_results['fused_analysis']

    # Group events by type
    event_types = {}
    for event in fused_analysis.timeline:
        if event.event_type not in event_types:
            event_types[event.event_type] = []
        event_types[event.event_type].append(event)

    # Filter options
    selected_types = st.multiselect(
        "Filter by event type",
        list(event_types.keys()),
        default=list(event_types.keys())
    )

    # Display events
    for event in fused_analysis.timeline:
        if event.event_type in selected_types:
            time_str = video_utils.format_timestamp(event.timestamp)

            # Color code by type
            color_map = {
                'visual': '🎨',
                'speech': '💬',
                'sound': '🔊',
                'emotion': '🎭'
            }

            icon = color_map.get(event.event_type, '•')

            with st.expander(f"{icon} {time_str} - {event.event_type.upper()}: {event.content[:50]}..."):
                st.markdown(f"**Content:** {event.content}")
                st.markdown(f"**Confidence:** {event.confidence:.2f}")
                if event.metadata:
                    st.markdown(f"**Metadata:** {event.metadata}")


def display_emotions():
    """Display dedicated emotion analysis view"""

    st.subheader("😊 Emotion Analysis")

    emotion_analyses = st.session_state.analysis_results.get('emotion_analyses', [])

    if not emotion_analyses:
        st.info("ℹ️ Emotion recognition was not enabled for this video. Enable it in the sidebar settings when processing a new video.")
        return

    # Summary statistics
    st.markdown("### Emotion Summary")

    # Count emotions
    emotion_counts = {}
    total_faces = 0

    for ea in emotion_analyses:
        for ve in ea.visual_emotions:
            emotion_counts[ve.emotion] = emotion_counts.get(ve.emotion, 0) + 1
            total_faces += 1

    # Display emotion distribution
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Frames Analyzed", len(emotion_analyses))

    with col2:
        st.metric("Faces Detected", total_faces)

    with col3:
        dominant_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else "None"
        st.metric("Dominant Emotion", dominant_emotion)

    # Emotion distribution chart
    if emotion_counts:
        st.markdown("### Emotion Distribution")

        import pandas as pd

        emotion_df = pd.DataFrame({
            'Emotion': list(emotion_counts.keys()),
            'Count': list(emotion_counts.values())
        })

        st.bar_chart(emotion_df.set_index('Emotion'))

    # Detailed frame-by-frame analysis
    st.markdown("### Frame-by-Frame Analysis")

    for i, ea in enumerate(emotion_analyses):
        time_str = video_utils.format_timestamp(ea.timestamp)

        with st.expander(f"🎭 Frame {i+1} at {time_str} - {ea.fused_emotion.upper()} ({ea.fused_confidence:.2f})"):
            st.markdown(f"**Timestamp:** {time_str}")
            st.markdown(f"**Fused Emotion:** {ea.fused_emotion}")
            st.markdown(f"**Confidence:** {ea.fused_confidence:.2f}")
            st.markdown(f"**Description:** {ea.emotion_description}")

            if ea.visual_emotions:
                st.markdown(f"**Faces Detected:** {len(ea.visual_emotions)}")

                for j, ve in enumerate(ea.visual_emotions):
                    st.markdown(f"- **Face {j+1}:** {ve.emotion} (confidence: {ve.confidence:.2f})")
                    st.markdown(f"  - Bounding box: x={ve.bbox[0]}, y={ve.bbox[1]}, w={ve.bbox[2]}, h={ve.bbox[3]}")

            if ea.audio_emotion:
                st.markdown(f"**Audio Emotion:** {ea.audio_emotion.emotion} (confidence: {ea.audio_emotion.confidence:.2f})")

    # Emotion timeline
    st.markdown("### Emotion Timeline")

    timeline_data = []
    for ea in emotion_analyses:
        timeline_data.append({
            'Time (s)': ea.timestamp,
            'Emotion': ea.fused_emotion,
            'Confidence': ea.fused_confidence
        })

    if timeline_data:
        import pandas as pd

        timeline_df = pd.DataFrame(timeline_data)
        st.dataframe(timeline_df, use_container_width=True)


def display_narration():
    """Display narration view"""

    st.subheader("Generated Narration")

    narration_result = st.session_state.narration

    # Display text narration
    st.text_area(
        "Narration Text",
        narration_result.text,
        height=300
    )

    # Audio player if available
    if narration_result.audio_path:
        st.audio(narration_result.audio_path)

    # Segment breakdown
    st.markdown("---")
    st.subheader("Narration Segments")

    for i, segment_text in enumerate(narration_result.segments):
        with st.expander(f"Segment {i+1}"):
            st.markdown(segment_text)


def display_qa():
    """Display Q&A interface"""

    st.subheader("Ask Questions About the Video")

    if st.session_state.qa_system is None:
        st.info("⚠️ Q&A mode was not enabled during processing. Please reprocess the video with Q&A enabled.")
        return

    # Question input
    question = st.text_input(
        "Your Question",
        placeholder="E.g., What is shown in the video? How many people appear? When does someone speak?"
    )

    if question and st.button("Get Answer"):
        with st.spinner("Finding answer..."):
            answer = st.session_state.qa_system.answer(question)

            # Display answer
            st.markdown(f"**Question:** {answer.question}")
            st.markdown(f"**Answer:** {answer.answer}")
            st.markdown(f"**Confidence:** {answer.confidence:.2f}")

            if answer.timestamp:
                st.markdown(f"**Relevant Timestamp:** {video_utils.format_timestamp(answer.timestamp)}")

            st.markdown(f"**Source:** {answer.source}")

    # Example questions
    st.markdown("---")
    st.markdown("**Example Questions:**")
    st.markdown("- What is happening in the video?")
    st.markdown("- What objects are visible?")
    st.markdown("- What do people say?")
    st.markdown("- When does the scene change?")


def display_export():
    """Display export options"""

    st.subheader("Export Results")

    # Export format selection
    export_formats = st.multiselect(
        "Select formats to export",
        ["JSON", "Text Summary", "Narration Text", "SRT Subtitles", "VTT Subtitles", "Audio"],
        default=["Text Summary", "Narration Text"]
    )

    if st.button("Export Selected Formats"):
        with st.spinner("Exporting..."):
            try:
                # Prepare export data
                export_data = prepare_export_data()

                # Export
                video_name = Path(st.session_state.video_path).stem
                exported_files = file_utils.export_analysis_report(
                    export_data,
                    "iris/outputs/exports",
                    video_name
                )

                # Show download links
                st.success("✅ Export complete!")

                for format_name, file_path in exported_files.items():
                    with open(file_path, 'rb') as f:
                        st.download_button(
                            label=f"Download {format_name.upper()}",
                            data=f.read(),
                            file_name=Path(file_path).name,
                            mime="application/octet-stream"
                        )

            except Exception as e:
                st.error(f"❌ Export failed: {str(e)}")


def prepare_export_data():
    """Prepare data for export"""

    fused_analysis = st.session_state.analysis_results['fused_analysis']
    narration_result = st.session_state.narration

    # Prepare segments for subtitles
    segments = []
    for segment in fused_analysis.segments:
        segments.append({
            'start_time': segment.start_time,
            'end_time': segment.end_time,
            'text': segment.description
        })

    export_data = {
        'summary': fused_analysis.summary,
        'duration': fused_analysis.duration,
        'narration_text': narration_result.text,
        'segments': segments,
        'key_moments': [
            {'timestamp': ts, 'description': desc}
            for ts, desc in fused_analysis.key_moments
        ]
    }

    return export_data


if __name__ == "__main__":
    main()
