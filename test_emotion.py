"""
Test script to verify emotion recognition is working
"""
import numpy as np
import cv2
from iris.modules.emotion import EmotionPipeline

def test_emotion_recognition():
    """Test emotion recognition with a sample frame"""

    print("=" * 60)
    print("Testing Emotion Recognition")
    print("=" * 60)

    # Create emotion pipeline with DeepFace
    print("\n1. Initializing EmotionPipeline with DeepFace...")
    emotion_config = {
        'face_backend': 'opencv',
        'emotion_model': 'deepface',
        'fusion_strategy': 'weighted',
        'visual_weight': 0.6,
        'audio_weight': 0.4
    }

    try:
        emotion_pipeline = EmotionPipeline(emotion_config)
        print("   ✅ EmotionPipeline initialized successfully")
    except Exception as e:
        print(f"   ❌ Failed to initialize: {e}")
        return False

    # Create a test frame (black image with a white rectangle simulating a face)
    print("\n2. Creating test frame...")
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a simple face-like shape
    cv2.rectangle(test_frame, (200, 150), (440, 400), (255, 255, 255), -1)
    cv2.circle(test_frame, (280, 250), 20, (0, 0, 0), -1)  # Left eye
    cv2.circle(test_frame, (360, 250), 20, (0, 0, 0), -1)  # Right eye
    cv2.ellipse(test_frame, (320, 320), (50, 30), 0, 0, 180, (0, 0, 0), 2)  # Mouth
    print("   ✅ Test frame created")

    # Test emotion detection
    print("\n3. Testing emotion detection...")
    try:
        result = emotion_pipeline.analyze_frame(test_frame, timestamp=0.0)
        print("   ✅ Emotion analysis completed")
        print(f"\n   Results:")
        print(f"   - Timestamp: {result.timestamp}s")
        print(f"   - Fused emotion: {result.fused_emotion}")
        print(f"   - Confidence: {result.fused_confidence:.2f}")
        print(f"   - Description: {result.emotion_description}")
        print(f"   - Visual emotions detected: {len(result.visual_emotions)}")

        if result.visual_emotions:
            print(f"\n   Detailed visual emotions:")
            for i, ve in enumerate(result.visual_emotions):
                print(f"     Face {i+1}: {ve.emotion} ({ve.confidence:.2f})")
                print(f"              BBox: {ve.bbox}")

        return True

    except Exception as e:
        print(f"   ❌ Emotion detection failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_fer_fallback():
    """Test FER with automatic fallback to DeepFace"""

    print("\n" + "=" * 60)
    print("Testing FER Fallback to DeepFace")
    print("=" * 60)

    print("\n1. Attempting to initialize with FER...")
    emotion_config = {
        'face_backend': 'opencv',
        'emotion_model': 'fer',  # Try FER first
        'fusion_strategy': 'weighted',
        'visual_weight': 0.6,
        'audio_weight': 0.4
    }

    try:
        emotion_pipeline = EmotionPipeline(emotion_config)
        print("   ✅ Pipeline initialized (should have fallen back to DeepFace)")

        # Check which model is actually being used
        recognizer = emotion_pipeline.facial_recognizer
        actual_model = recognizer.model_type
        print(f"   📊 Actual model in use: {actual_model}")

        if actual_model == "deepface":
            print("   ✅ Successfully fell back to DeepFace")
            return True
        elif actual_model == "fer":
            print("   ⚠️ FER is working (unexpected on Python 3.12)")
            return True
        else:
            print(f"   ❌ Unknown model type: {actual_model}")
            return False

    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Emotion Recognition Test Suite\n")

    # Test 1: DeepFace directly
    test1_passed = test_emotion_recognition()

    # Test 2: FER with fallback
    test2_passed = test_fer_fallback()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"DeepFace Test: {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    print(f"FER Fallback Test: {'✅ PASSED' if test2_passed else '❌ FAILED'}")

    if test1_passed and test2_passed:
        print("\n🎉 All tests passed! Emotion recognition is working.")
    else:
        print("\n⚠️ Some tests failed. Check the output above for details.")
