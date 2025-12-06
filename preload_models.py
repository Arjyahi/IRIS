"""
Pre-download all AI models for IRIS to avoid first-run delays
"""
import sys
import torch
from pathlib import Path

def print_status(message):
    print(f"\n{'='*60}")
    print(f"  {message}")
    print('='*60)

def preload_blip2():
    """Pre-download BLIP-2 model"""
    print_status("Downloading BLIP-2 Model (~2.7GB)")
    try:
        from transformers import Blip2Processor, Blip2ForConditionalGeneration

        model_name = "Salesforce/blip2-opt-2.7b"
        print(f"Loading {model_name}...")

        processor = Blip2Processor.from_pretrained(model_name)
        model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float32
        )

        print(f"✅ BLIP-2 downloaded and cached successfully")
        return True
    except Exception as e:
        print(f"❌ Error downloading BLIP-2: {e}")
        return False

def preload_clip():
    """Pre-download CLIP model"""
    print_status("Downloading CLIP Model (~350MB)")
    try:
        from transformers import CLIPProcessor, CLIPModel

        model_name = "openai/clip-vit-base-patch32"
        print(f"Loading {model_name}...")

        processor = CLIPProcessor.from_pretrained(model_name)
        model = CLIPModel.from_pretrained(model_name)

        print(f"✅ CLIP downloaded and cached successfully")
        return True
    except Exception as e:
        print(f"❌ Error downloading CLIP: {e}")
        return False

def preload_whisper():
    """Pre-download Whisper model"""
    print_status("Downloading Whisper Model (~140MB)")
    try:
        import whisper

        model_name = "base"
        print(f"Loading Whisper {model_name}...")

        model = whisper.load_model(model_name)

        print(f"✅ Whisper downloaded and cached successfully")
        return True
    except Exception as e:
        print(f"❌ Error downloading Whisper: {e}")
        return False

def preload_yolo():
    """Pre-download YOLOv8 model"""
    print_status("Downloading YOLOv8 Model (~6MB)")
    try:
        from ultralytics import YOLO

        model_name = "yolov8n.pt"
        print(f"Loading {model_name}...")

        model = YOLO(model_name)

        print(f"✅ YOLOv8 downloaded and cached successfully")
        return True
    except Exception as e:
        print(f"❌ Error downloading YOLOv8: {e}")
        return False

def preload_yamnet():
    """Pre-download YAMNet model"""
    print_status("Downloading YAMNet Model")
    try:
        import tensorflow_hub as hub

        model_url = "https://tfhub.dev/google/yamnet/1"
        print(f"Loading YAMNet from TF Hub...")

        model = hub.load(model_url)

        print(f"✅ YAMNet downloaded and cached successfully")
        return True
    except Exception as e:
        print(f"❌ Error downloading YAMNet: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("  IRIS Model Pre-loader")
    print("="*60)
    print("\nThis will download all required AI models (~4GB total)")
    print("Models will be cached for future use.\n")

    results = {}

    # Download all models
    results["YOLOv8"] = preload_yolo()
    results["CLIP"] = preload_clip()
    results["Whisper"] = preload_whisper()
    results["BLIP-2"] = preload_blip2()
    results["YAMNet"] = preload_yamnet()

    # Summary
    print_status("Summary")
    total = len(results)
    successful = sum(results.values())

    print(f"\nModels downloaded: {successful}/{total}\n")

    for model, success in results.items():
        status = "✅" if success else "❌"
        print(f"{status} {model}")

    if successful == total:
        print("\n🎉 All models downloaded successfully!")
        print("IRIS is ready for fast processing.")
    else:
        print("\n⚠️ Some models failed to download.")
        print("Check errors above for details.")

    return successful == total

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nDownload cancelled.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
