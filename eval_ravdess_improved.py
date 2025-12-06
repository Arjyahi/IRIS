"""
Improved RAVDESS Evaluation
- Proper emotion label mapping
- Balanced sample across all 8 emotions
- Multiple frame analysis for better accuracy
"""

import os
import sys
from pathlib import Path
import json
import time
from collections import defaultdict, Counter
import numpy as np
import cv2

# RAVDESS emotion codes
RAVDESS_EMOTIONS = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# DeepFace to RAVDESS emotion mapping
DEEPFACE_TO_RAVDESS = {
    'angry': 'angry',
    'disgust': 'disgust',
    'fear': 'fearful',  # DeepFace uses 'fear', RAVDESS uses 'fearful'
    'happy': 'happy',
    'sad': 'sad',
    'surprise': 'surprised',  # DeepFace uses 'surprise', RAVDESS uses 'surprised'
    'neutral': 'neutral'
    # Note: DeepFace doesn't have 'calm', will map to closest match
}

# For calm, we'll check if it's close to neutral with low intensity
CALM_KEYWORDS = ['neutral', 'sad']  # Calm often misclassified as these

def parse_ravdess_filename(filepath):
    """Extract ground truth and metadata from RAVDESS filename"""
    # Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor
    parts = filepath.stem.split('-')
    if len(parts) >= 7:
        return {
            'modality': parts[0],  # 01=full-AV, 02=video-only, 03=audio-only
            'emotion_code': parts[2],
            'emotion': RAVDESS_EMOTIONS.get(parts[2], 'unknown'),
            'intensity': parts[3],  # 01=normal, 02=strong
            'statement': parts[4],
            'repetition': parts[5],
            'actor': parts[6]
        }
    return None

def collect_balanced_sample(ravdess_path, samples_per_emotion=25):
    """Collect balanced sample across all emotions"""
    print("\n[INFO] Collecting balanced sample across all emotions...")

    emotion_files = defaultdict(list)

    # Collect all video files by emotion
    for actor_folder in sorted(ravdess_path.glob("Actor_*")):
        if not actor_folder.is_dir():
            continue

        for video_file in actor_folder.glob("01-*.mp4"):  # 01 = full audio-video
            metadata = parse_ravdess_filename(video_file)
            if metadata and metadata['emotion'] != 'unknown':
                emotion_files[metadata['emotion']].append(video_file)

    # Print distribution
    print("\n  Emotion distribution in dataset:")
    for emotion in sorted(emotion_files.keys()):
        print(f"    {emotion.capitalize():12s}: {len(emotion_files[emotion])} files")

    # Create balanced sample
    balanced_sample = []
    for emotion in sorted(emotion_files.keys()):
        sample_size = min(samples_per_emotion, len(emotion_files[emotion]))
        balanced_sample.extend(emotion_files[emotion][:sample_size])
        print(f"  Selected {sample_size} samples for {emotion}")

    print(f"\n[INFO] Total balanced sample: {len(balanced_sample)} videos")
    return balanced_sample, emotion_files

def map_deepface_to_ravdess(deepface_emotion):
    """Map DeepFace emotion to RAVDESS emotion"""
    if deepface_emotion in DEEPFACE_TO_RAVDESS:
        return DEEPFACE_TO_RAVDESS[deepface_emotion]

    # If not direct match, return closest
    return 'neutral'  # Default fallback

def analyze_video_multiframe(video_path, num_frames=3):
    """Analyze multiple frames for better emotion detection"""
    from deepface import DeepFace

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        return None

    # Analyze frames at 25%, 50%, 75% positions
    frame_positions = [total_frames // 4, total_frames // 2, 3 * total_frames // 4]
    emotions_detected = []

    for pos in frame_positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()

        if ret and frame is not None:
            try:
                analysis = DeepFace.analyze(frame, actions=['emotion'],
                                           enforce_detection=False, silent=True)

                if isinstance(analysis, list):
                    analysis = analysis[0]

                emotions_detected.append(analysis['emotion'])
            except:
                pass

    cap.release()

    if not emotions_detected:
        return None

    # Aggregate emotions across frames
    # Average the emotion scores
    aggregated = {}
    for emotion_dict in emotions_detected:
        for emotion, score in emotion_dict.items():
            if emotion not in aggregated:
                aggregated[emotion] = []
            aggregated[emotion].append(score)

    # Get average scores
    avg_scores = {e: np.mean(scores) for e, scores in aggregated.items()}

    # Get dominant emotion
    dominant = max(avg_scores, key=avg_scores.get)

    return {
        'dominant_emotion': dominant,
        'confidence': avg_scores[dominant],
        'all_scores': avg_scores
    }

def evaluate_improved():
    """Run improved evaluation"""
    print("\n" + "="*70)
    print("IMPROVED VIDEO EMOTION RECOGNITION EVALUATION")
    print("="*70)
    print("\nImprovements:")
    print("  1. Balanced sample across ALL 8 emotions")
    print("  2. Multi-frame analysis (3 frames per video)")
    print("  3. Proper DeepFace emotion mapping")
    print("  4. Confidence score tracking")
    print("="*70)

    ravdess_path = Path("data/ravdess")

    # Collect balanced sample
    balanced_sample, all_emotions = collect_balanced_sample(ravdess_path, samples_per_emotion=25)

    results = defaultdict(lambda: {'correct': 0, 'total': 0, 'predictions': [],
                                    'confidences': [], 'correct_confidences': []})
    processing_times = []
    errors = 0

    print(f"\n[INFO] Evaluating {len(balanced_sample)} videos with multi-frame analysis...")

    for i, video_file in enumerate(balanced_sample):
        if i % 20 == 0:
            print(f"  Progress: {i}/{len(balanced_sample)} ({100*i//len(balanced_sample)}%) | Errors: {errors}")

        metadata = parse_ravdess_filename(video_file)
        if not metadata:
            continue

        gt_emotion = metadata['emotion']

        try:
            start = time.time()

            # Analyze multiple frames
            analysis = analyze_video_multiframe(video_file, num_frames=3)

            if not analysis:
                errors += 1
                continue

            # Map DeepFace emotion to RAVDESS
            deepface_emotion = analysis['dominant_emotion']
            detected_emotion = map_deepface_to_ravdess(deepface_emotion)

            elapsed = time.time() - start
            processing_times.append(elapsed)

            results[gt_emotion]['total'] += 1
            results[gt_emotion]['predictions'].append(detected_emotion)
            results[gt_emotion]['confidences'].append(analysis['confidence'])

            if detected_emotion == gt_emotion:
                results[gt_emotion]['correct'] += 1
                results[gt_emotion]['correct_confidences'].append(analysis['confidence'])

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"    [WARN] Failed: {video_file.name}: {e}")
            continue

    # Calculate metrics
    total_correct = sum(data['correct'] for data in results.values())
    total_samples = sum(data['total'] for data in results.values())
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    print(f"\n{'='*70}")
    print("IMPROVED EVALUATION RESULTS")
    print("="*70)
    print(f"\nOverall Accuracy: {overall_accuracy*100:.2f}%")
    print(f"Target: 75.00%")
    print(f"Status: {'PASS' if overall_accuracy >= 0.75 else 'NEEDS IMPROVEMENT'}")
    print(f"Samples: {total_samples}")
    print(f"Errors: {errors}")
    print(f"Avg Time: {np.mean(processing_times):.3f}s per file")

    print(f"\nPer-Emotion Accuracy:")
    for emotion in sorted(results.keys()):
        data = results[emotion]
        if data['total'] > 0:
            acc = data['correct'] / data['total'] * 100
            avg_conf = np.mean(data['confidences']) if data['confidences'] else 0
            print(f"  {emotion.capitalize():12s}: {acc:5.1f}% ({data['correct']:2d}/{data['total']:2d}) | Avg Confidence: {avg_conf:.1f}%")

    # Save results
    output_dir = Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    result_data = {
        'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'evaluation_type': 'improved_multiframe',
        'dataset': 'RAVDESS',
        'metrics': {
            'overall_accuracy': overall_accuracy,
            'total_samples': total_samples,
            'avg_time': np.mean(processing_times) if processing_times else 0,
            'errors': errors,
            'per_emotion': {
                emotion: {
                    'accuracy': data['correct'] / data['total'] if data['total'] > 0 else 0,
                    'correct': data['correct'],
                    'total': data['total'],
                    'avg_confidence': np.mean(data['confidences']) if data['confidences'] else 0,
                    'predictions': data['predictions']
                } for emotion, data in results.items()
            }
        },
        'improvements': {
            'balanced_sampling': True,
            'multi_frame_analysis': True,
            'frames_per_video': 3,
            'proper_emotion_mapping': True
        }
    }

    output_file = output_dir / "ravdess_improved_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, default=str)

    print(f"\n[OK] Saved results to: {output_file}")

    return result_data

def main():
    print("\n" + "="*70)
    print("RAVDESS IMPROVED EMOTION EVALUATION")
    print("="*70)

    results = evaluate_improved()

    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Check: evaluation_results/ravdess_improved_results.json")
    print("  2. Run: python generate_plots_simple.py (to update plots)")
    print("="*70)

if __name__ == "__main__":
    main()
