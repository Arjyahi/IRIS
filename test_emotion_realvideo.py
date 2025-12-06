"""
Test emotion recognition with a real video file
"""
import cv2
from pathlib import Path
from iris.modules.emotion import EmotionPipeline

def test_real_video():
    """Test emotion recognition with actual video frames"""

    video_path = r"C:\Projects\CV project\iris\data\downloads\Gordon Ramsay Gets Egged by Tilly.mp4"

    print("=" * 60)
    print("Testing Emotion Recognition with Real Video")
    print("=" * 60)
    print(f"\nVideo: {Path(video_path).name}")

    # Check video exists
    if not Path(video_path).exists():
        print(f"❌ Video not found: {video_path}")
        return False

    # Initialize emotion pipeline
    print("\n1. Initializing EmotionPipeline...")
    emotion_config = {
        'face_backend': 'opencv',
        'emotion_model': 'deepface',
        'fusion_strategy': 'weighted',
        'visual_weight': 0.6,
        'audio_weight': 0.4
    }

    emotion_pipeline = EmotionPipeline(emotion_config)
    print("   ✅ Pipeline initialized")

    # Open video
    print("\n2. Opening video...")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("   ❌ Failed to open video")
        return False

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"   ✅ Video opened")
    print(f"   - FPS: {fps}")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Duration: {duration:.2f}s")

    # Test emotion detection on first 3 frames
    print("\n3. Testing emotion detection on first 3 frames...")

    success_count = 0
    faces_found = 0

    for frame_idx in range(3):
        ret, frame = cap.read()
        if not ret:
            print(f"   ⚠️ Could not read frame {frame_idx}")
            continue

        timestamp = frame_idx / fps if fps > 0 else 0

        try:
            result = emotion_pipeline.analyze_frame(frame, timestamp)
            success_count += 1
            faces_found += len(result.visual_emotions)

            print(f"\n   Frame {frame_idx} ({timestamp:.2f}s):")
            print(f"   - Fused emotion: {result.fused_emotion}")
            print(f"   - Confidence: {result.fused_confidence:.2f}")
            print(f"   - Faces detected: {len(result.visual_emotions)}")

            if result.visual_emotions:
                for i, ve in enumerate(result.visual_emotions):
                    print(f"     Face {i+1}: {ve.emotion} ({ve.confidence:.2f})")

        except Exception as e:
            print(f"   ❌ Frame {frame_idx} failed: {e}")

    cap.release()

    # Summary
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    print(f"Frames processed: {success_count}/3")
    print(f"Total faces detected: {faces_found}")

    if success_count == 3:
        print("\n✅ Emotion recognition working correctly with real video!")
        return True
    else:
        print("\n⚠️ Some frames failed to process")
        return False

if __name__ == "__main__":
    test_real_video()
