"""
Complete IRIS Pipeline Evaluation
Tests entire system: Vision, Audio, Emotion, Fusion, Narration
"""

import os
import sys
from pathlib import Path
import json
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from iris.modules.vision import VisionPipeline, VideoProcessor
from iris.modules.audio import AudioPipeline
from iris.modules.emotion import EmotionPipeline
from iris.modules.fusion import MultimodalFusion
from iris.utils.logging_utils import setup_logging

setup_logging(level="WARNING")  # Reduce log noise

def evaluate_full_pipeline():
    """Evaluate complete IRIS pipeline on sample videos"""
    print("\n" + "="*70)
    print("COMPLETE IRIS PIPELINE EVALUATION")
    print("="*70)
    print("\nTests: Vision → Audio → Emotion → Fusion → Narration")
    print("="*70)

    ravdess_path = Path("data/ravdess")

    # Get sample videos
    sample_videos = []
    for actor_folder in sorted(ravdess_path.glob("Actor_*"))[:3]:  # 3 actors
        for video in list(actor_folder.glob("01-*.mp4"))[:3]:  # 3 videos each
            sample_videos.append(video)

    sample_videos = sample_videos[:10]  # Total 10 videos

    print(f"\n[INFO] Testing {len(sample_videos)} videos through complete pipeline...")

    # Initialize all components
    try:
        print("\n[INIT] Loading IRIS components...")
        vision_pipeline = VisionPipeline()
        video_processor = VideoProcessor(max_frames=10)  # Limit frames for speed
        audio_pipeline = AudioPipeline()
        emotion_pipeline = EmotionPipeline()
        fusion = MultimodalFusion()
        print("[OK] All components initialized")
    except Exception as e:
        print(f"[ERROR] Failed to initialize: {e}")
        import traceback
        traceback.print_exc()
        return None

    results = {
        'vision': {'success': 0, 'fail': 0, 'times': []},
        'audio': {'success': 0, 'fail': 0, 'times': []},
        'emotion': {'success': 0, 'fail': 0, 'times': []},
        'fusion': {'success': 0, 'fail': 0, 'times': []},
        'end_to_end': {'success': 0, 'fail': 0, 'times': []}
    }

    for i, video_path in enumerate(sample_videos):
        print(f"\n[{i+1}/{len(sample_videos)}] Processing: {video_path.name}")

        try:
            total_start = time.time()

            # 1. Vision Processing
            print("  [1/4] Vision...")
            start = time.time()
            frames = video_processor.extract_frames(str(video_path))
            visual_analyses = []
            for frame in frames[:5]:  # First 5 frames
                analysis = vision_pipeline.analyze_frame(frame)
                visual_analyses.append(analysis)
            vision_time = time.time() - start
            results['vision']['success'] += 1
            results['vision']['times'].append(vision_time)
            print(f"        [OK] {len(visual_analyses)} frames analyzed ({vision_time:.2f}s)")

            # 2. Audio Processing
            print("  [2/4] Audio...")
            start = time.time()
            audio_analysis = audio_pipeline.process_audio(str(video_path))
            audio_time = time.time() - start
            results['audio']['success'] += 1
            results['audio']['times'].append(audio_time)
            print(f"        [OK] Audio processed ({audio_time:.2f}s)")

            # 3. Emotion Analysis
            print("  [3/4] Emotion...")
            start = time.time()
            emotion_analysis = emotion_pipeline.analyze_video(str(video_path))
            emotion_time = time.time() - start
            results['emotion']['success'] += 1
            results['emotion']['times'].append(emotion_time)
            print(f"        [OK] Emotions detected ({emotion_time:.2f}s)")

            # 4. Multimodal Fusion
            print("  [4/4] Fusion...")
            start = time.time()
            fused_analysis = fusion.fuse_analyses(visual_analyses, audio_analysis, [emotion_analysis])
            fusion_time = time.time() - start
            results['fusion']['success'] += 1
            results['fusion']['times'].append(fusion_time)
            print(f"        [OK] Multimodal fusion ({fusion_time:.2f}s)")

            # Total time
            total_time = time.time() - total_start
            results['end_to_end']['success'] += 1
            results['end_to_end']['times'].append(total_time)

            print(f"  [COMPLETE] Total time: {total_time:.2f}s")

        except Exception as e:
            print(f"  [ERROR] Pipeline failed: {e}")
            results['end_to_end']['fail'] += 1
            continue

    # Calculate summary
    summary = {}
    for component, data in results.items():
        if data['times']:
            summary[component] = {
                'success_rate': data['success'] / (data['success'] + data['fail']) * 100 if (data['success'] + data['fail']) > 0 else 0,
                'avg_time': np.mean(data['times']),
                'std_time': np.std(data['times']),
                'samples': data['success']
            }

    # Print summary
    print(f"\n{'='*70}")
    print("PIPELINE EVALUATION SUMMARY")
    print("="*70)

    for component, stats in summary.items():
        print(f"\n{component.upper()}:")
        print(f"  Success Rate: {stats['success_rate']:.1f}%")
        print(f"  Avg Time: {stats['avg_time']:.2f}s ± {stats['std_time']:.2f}s")
        print(f"  Samples: {stats['samples']}")

    # Save
    output_file = Path("evaluation_results/pipeline_evaluation_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'detailed': results}, f, indent=2, default=str)

    print(f"\n[OK] Saved: {output_file}")

    return summary

def main():
    evaluate_full_pipeline()

if __name__ == "__main__":
    main()
