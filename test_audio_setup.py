"""
Test audio extraction setup
"""

import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from iris.modules.audio import AudioExtractor


def test_audio_extractor():
    """Test AudioExtractor initialization and ffmpeg detection"""
    print("=" * 60)
    print("Testing Audio Extractor Setup")
    print("=" * 60)

    try:
        # Initialize AudioExtractor
        print("\n[1] Initializing AudioExtractor...")
        extractor = AudioExtractor(sample_rate=16000)

        print(f"✓ AudioExtractor initialized successfully")
        print(f"✓ FFmpeg path: {extractor.ffmpeg_path}")

        # Check if ffmpeg path exists
        ffmpeg_path = Path(extractor.ffmpeg_path)
        if ffmpeg_path.exists() and ffmpeg_path.is_file():
            print(f"✓ FFmpeg executable found and accessible")
        elif extractor.ffmpeg_path == 'ffmpeg':
            print(f"✓ FFmpeg found in system PATH")
        else:
            print(f"✗ FFmpeg executable not found at: {ffmpeg_path}")
            return False

        print("\n[2] Testing ffmpeg command...")
        import subprocess

        try:
            result = subprocess.run(
                [extractor.ffmpeg_path, '-version'],
                capture_output=True,
                text=True,
                timeout=5
            )

            if result.returncode == 0:
                version = result.stdout.split('\n')[0]
                print(f"✓ FFmpeg is working: {version}")
            else:
                print(f"✗ FFmpeg returned error code: {result.returncode}")
                return False

        except Exception as e:
            print(f"✗ Failed to run ffmpeg: {e}")
            return False

        print("\n" + "=" * 60)
        print("SUCCESS! Audio pipeline is ready to use!")
        print("=" * 60)
        print("\nYou can now:")
        print("1. Run 'streamlit run app.py' to use the full application")
        print("2. Upload videos with audio for complete analysis")
        print("3. Get speech transcription and sound detection")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n✗ Error initializing AudioExtractor: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function"""
    success = test_audio_extractor()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
