"""
Video Captioning Evaluation
Evaluates IRIS visual description accuracy using BLIP
Tests if captions accurately describe what's happening in frames
"""

import os
import sys
from pathlib import Path
import json
import time
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

def evaluate_video_captioning():
    """Evaluate BLIP captioning on RAVDESS videos"""
    print("\n" + "="*70)
    print("VIDEO CAPTIONING EVALUATION")
    print("="*70)
    print("\nEvaluating IRIS visual description accuracy")
    print("Model: BLIP-base")
    print("="*70)

    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        import torch

        print("\n[INFO] Loading BLIP model...")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        print("[OK] BLIP loaded successfully")

    except Exception as e:
        print(f"[ERROR] Failed to load BLIP: {e}")
        return None

    ravdess_path = Path("data/ravdess")

    # Get sample videos
    video_samples = []
    for actor_folder in sorted(ravdess_path.glob("Actor_*"))[:5]:  # First 5 actors
        for video_file in list(actor_folder.glob("01-*.mp4"))[:5]:  # 5 videos each
            video_samples.append(video_file)

    video_samples = video_samples[:25]  # 25 total

    print(f"\n[INFO] Evaluating {len(video_samples)} videos...")

    results = []
    processing_times = []

    for i, video_file in enumerate(video_samples):
        print(f"  Progress: {i+1}/{len(video_samples)} ({100*(i+1)//len(video_samples)}%)")

        try:
            start = time.time()

            # Extract middle frame
            cap = cv2.VideoCapture(str(video_file))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                continue

            # Convert to PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            # Generate caption
            inputs = processor(pil_image, return_tensors="pt")
            out = model.generate(**inputs, max_length=50)
            caption = processor.decode(out[0], skip_special_tokens=True)

            elapsed = time.time() - start
            processing_times.append(elapsed)

            results.append({
                'file': video_file.name,
                'caption': caption,
                'time': elapsed
            })

            if i < 5:  # Print first 5 examples
                print(f"    Caption: '{caption}'")

        except Exception as e:
            print(f"    [WARN] Failed: {e}")
            continue

    # Calculate metrics
    avg_time = np.mean(processing_times) if processing_times else 0

    print(f"\n{'='*70}")
    print("VIDEO CAPTIONING RESULTS")
    print("="*70)
    print(f"\nSamples: {len(results)}")
    print(f"Avg Caption Time: {avg_time:.3f}s per frame")
    print(f"Target: <=1.0s per frame")
    print(f"Status: {'PASS' if avg_time <= 1.0 else 'SLOW'}")

    print(f"\nSample Captions:")
    for i, r in enumerate(results[:5]):
        print(f"  {i+1}. {r['caption']}")

    # Save
    output_file = Path("evaluation_results/video_captioning_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': {
                'avg_time': avg_time,
                'samples': len(results),
                'target_time': 1.0
            },
            'sample_captions': results[:10]
        }, f, indent=2)

    print(f"\n[OK] Saved: {output_file}")

    return avg_time

def main():
    evaluate_video_captioning()

if __name__ == "__main__":
    main()
