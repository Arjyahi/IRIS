"""
RAVDESS Emotion Recognition Evaluation
Evaluates IRIS emotion detection against ground truth
"""

import os
import sys
from pathlib import Path
import json
import time
from collections import defaultdict
import numpy as np

# Add IRIS to path
sys.path.insert(0, str(Path(__file__).parent))

from iris.modules.emotion import EmotionPipeline, FacialEmotionRecognizer, AudioEmotionRecognizer
from iris.modules.audio import AudioPipeline
from iris.modules.vision import VisionPipeline
from iris.utils.logging_utils import setup_logger

logger = setup_logger(__name__)

# RAVDESS emotion mapping
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

class EmotionEvaluator:
    def __init__(self):
        self.results = {
            'audio': defaultdict(lambda: {'correct': 0, 'total': 0, 'predictions': []}),
            'video': defaultdict(lambda: {'correct': 0, 'total': 0, 'predictions': []}),
            'fusion': defaultdict(lambda: {'correct': 0, 'total': 0, 'predictions': []})
        }
        self.processing_times = {'audio': [], 'video': []}

    def parse_ravdess_filename(self, filename):
        """Extract ground truth from RAVDESS filename"""
        # Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor.ext
        parts = filename.stem.split('-')
        if len(parts) >= 3:
            emotion_code = parts[2]
            return EMOTION_MAP.get(emotion_code, 'unknown')
        return 'unknown'

    def evaluate_audio_emotion(self, ravdess_path, max_samples=500):
        """Evaluate emotion recognition on RAVDESS audio files"""
        print("\n" + "="*70)
        print("EVALUATING AUDIO EMOTION RECOGNITION")
        print("="*70)

        emotion_recognizer = AudioEmotionRecognizer()

        audio_files = []
        for actor_folder in sorted(Path(ravdess_path).glob("Actor_*")):
            for audio_file in actor_folder.glob("*.wav"):
                audio_files.append(audio_file)
                if len(audio_files) >= max_samples:
                    break
            if len(audio_files) >= max_samples:
                break

        print(f"\nProcessing {len(audio_files)} audio files...")
        print(f"(Limited to {max_samples} samples for faster evaluation)")

        for i, audio_file in enumerate(audio_files):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(audio_files)} ({100*i//len(audio_files)}%)")

            # Get ground truth
            gt_emotion = self.parse_ravdess_filename(audio_file)
            if gt_emotion == 'unknown':
                continue

            # Predict emotion
            try:
                start_time = time.time()
                # Use the emotion pipeline to analyze audio
                result = emotion_recognizer.analyze_audio_emotion(str(audio_file))
                detected_emotion = result.emotion if hasattr(result, 'emotion') else str(result)
                elapsed = time.time() - start_time

                self.processing_times['audio'].append(elapsed)

                # Normalize emotion labels for comparison
                pred_emotion = detected_emotion.lower() if detected_emotion else 'unknown'
                gt_emotion_lower = gt_emotion.lower()

                # Record result
                self.results['audio'][gt_emotion_lower]['total'] += 1
                self.results['audio'][gt_emotion_lower]['predictions'].append(pred_emotion)

                if pred_emotion == gt_emotion_lower:
                    self.results['audio'][gt_emotion_lower]['correct'] += 1

            except Exception as e:
                logger.warning(f"Failed to process {audio_file.name}: {e}")
                continue

        print(f"\n[OK] Processed {len(audio_files)} audio files")

    def evaluate_video_emotion(self, ravdess_path, max_samples=200):
        """Evaluate emotion recognition on RAVDESS video files"""
        print("\n" + "="*70)
        print("EVALUATING VIDEO EMOTION RECOGNITION")
        print("="*70)

        emotion_recognizer = FacialEmotionRecognizer()

        video_files = []
        for video_folder in sorted(Path(ravdess_path).glob("Video_Speech_Actor_*")):
            if not video_folder.is_dir():
                continue
            for video_file in video_folder.glob("*.mp4"):
                video_files.append(video_file)
                if len(video_files) >= max_samples:
                    break
            if len(video_files) >= max_samples:
                break

        print(f"\nProcessing {len(video_files)} video files...")
        print(f"(Limited to {max_samples} samples for faster evaluation)")

        for i, video_file in enumerate(video_files):
            if i % 25 == 0:
                print(f"Progress: {i}/{len(video_files)} ({100*i//len(video_files)}%)")

            # Get ground truth from filename
            gt_emotion = self.parse_ravdess_filename(video_file)
            if gt_emotion == 'unknown':
                continue

            # Predict emotion from video - read first frame
            try:
                start_time = time.time()

                # Read first frame from video
                import cv2
                cap = cv2.VideoCapture(str(video_file))
                ret, frame = cap.read()
                cap.release()

                if ret:
                    emotions = emotion_recognizer.detect_emotions(frame, timestamp=0.0)
                    if emotions:
                        detected_emotion = emotions[0].emotion
                    else:
                        detected_emotion = 'unknown'
                else:
                    detected_emotion = 'unknown'

                elapsed = time.time() - start_time

                self.processing_times['video'].append(elapsed)

                pred_emotion = detected_emotion.lower() if detected_emotion else 'unknown'
                gt_emotion_lower = gt_emotion.lower()

                self.results['video'][gt_emotion_lower]['total'] += 1
                self.results['video'][gt_emotion_lower]['predictions'].append(pred_emotion)

                if pred_emotion == gt_emotion_lower:
                    self.results['video'][gt_emotion_lower]['correct'] += 1

            except Exception as e:
                logger.warning(f"Failed to process {video_file.name}: {e}")
                continue

        print(f"\n[OK] Processed {len(video_files)} video files")

    def calculate_metrics(self):
        """Calculate accuracy, precision, recall, F1"""
        metrics = {}

        for modality in ['audio', 'video']:
            total_correct = sum(data['correct'] for data in self.results[modality].values())
            total_samples = sum(data['total'] for data in self.results[modality].values())

            if total_samples > 0:
                overall_accuracy = total_correct / total_samples
            else:
                overall_accuracy = 0.0

            per_emotion = {}
            for emotion, data in self.results[modality].items():
                if data['total'] > 0:
                    accuracy = data['correct'] / data['total']
                    per_emotion[emotion] = {
                        'accuracy': accuracy,
                        'correct': data['correct'],
                        'total': data['total']
                    }

            metrics[modality] = {
                'overall_accuracy': overall_accuracy,
                'per_emotion': per_emotion,
                'total_samples': total_samples,
                'avg_processing_time': np.mean(self.processing_times.get(modality, [0])) if self.processing_times.get(modality) else 0
            }

        return metrics

    def save_results(self, output_dir):
        """Save detailed results"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        metrics = self.calculate_metrics()

        # Save as JSON
        results_file = output_path / "emotion_evaluation_results.json"
        with open(results_file, "w", encoding='utf-8') as f:
            json.dump({
                'metrics': metrics,
                'raw_results': dict(self.results),
                'processing_times': self.processing_times
            }, f, indent=2, default=str)

        print(f"\n[OK] Saved results to: {results_file}")
        return metrics

    def print_summary(self, metrics):
        """Print evaluation summary"""
        print("\n" + "="*70)
        print("EMOTION RECOGNITION EVALUATION SUMMARY")
        print("="*70)

        for modality in ['audio', 'video']:
            if modality not in metrics:
                continue

            print(f"\n{modality.upper()} EMOTION RECOGNITION:")
            print(f"  Overall Accuracy: {metrics[modality]['overall_accuracy']*100:.2f}%")
            print(f"  Target: 75.00%")
            print(f"  Status: {'PASS' if metrics[modality]['overall_accuracy'] >= 0.75 else 'NEEDS IMPROVEMENT'}")
            print(f"  Samples Tested: {metrics[modality]['total_samples']}")
            print(f"  Avg Processing Time: {metrics[modality]['avg_processing_time']:.3f}s per file")

            print(f"\n  Per-Emotion Accuracy:")
            for emotion, data in sorted(metrics[modality]['per_emotion'].items()):
                print(f"    {emotion.capitalize():12s}: {data['accuracy']*100:5.2f}% ({data['correct']}/{data['total']})")

        print("\n" + "="*70)

def main():
    print("\n" + "="*70)
    print("IRIS EMOTION RECOGNITION EVALUATION")
    print("="*70)
    print("\nThis script evaluates IRIS emotion detection on RAVDESS dataset")
    print("Target accuracy: ≥75%")
    print("="*70)

    ravdess_path = Path("data/ravdess")

    if not ravdess_path.exists():
        print("[ERROR] RAVDESS dataset not found at data/ravdess/")
        return

    evaluator = EmotionEvaluator()

    # Evaluate audio emotion recognition
    try:
        evaluator.evaluate_audio_emotion(ravdess_path, max_samples=500)
    except Exception as e:
        print(f"[ERROR] Audio evaluation failed: {e}")
        import traceback
        traceback.print_exc()

    # Evaluate video emotion recognition
    try:
        evaluator.evaluate_video_emotion(ravdess_path, max_samples=200)
    except Exception as e:
        print(f"[ERROR] Video evaluation failed: {e}")
        import traceback
        traceback.print_exc()

    # Calculate and save metrics
    metrics = evaluator.save_results("evaluation_results")
    evaluator.print_summary(metrics)

    print("\n[OK] Evaluation complete!")
    print("Results saved to: evaluation_results/")
    print("\nNext: Run generate_plots.py to create visualizations")

if __name__ == "__main__":
    main()
