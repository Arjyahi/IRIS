"""
IRIS Performance Benchmarking
Measures processing speed, memory usage, and system performance
"""

import os
import sys
from pathlib import Path
import json
import time
import psutil
import gc
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

from iris.modules.vision import VisionPipeline, VideoProcessor, ImageCaptioner
from iris.modules.audio import AudioPipeline, AudioExtractor, SpeechRecognizer
from iris.modules.emotion import EmotionPipeline, FacialEmotionRecognizer
from iris.modules.fusion import MultimodalFusion
from iris.modules.narration import NarrationPipeline
from iris.utils.logging_utils import setup_logger

logger = setup_logger(__name__)

class PerformanceBenchmark:
    def __init__(self):
        self.results = {
            'vision': [],
            'audio': [],
            'emotion': [],
            'fusion': [],
            'narration': [],
            'end_to_end': []
        }
        self.memory_usage = []

    def measure_memory(self):
        """Get current memory usage"""
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)  # MB

    def benchmark_vision_pipeline(self, sample_videos, max_samples=10):
        """Benchmark vision processing speed"""
        print("\n[BENCHMARK] Vision Pipeline")

        vision_pipeline = VisionPipeline()
        video_processor = VideoProcessor()

        for i, video_path in enumerate(sample_videos[:max_samples]):
            print(f"  Processing {i+1}/{max_samples}: {video_path.name}")

            start_mem = self.measure_memory()
            start_time = time.time()

            try:
                # Extract frames and generate captions
                frames = video_processor.extract_frames(str(video_path))
                captions = []
                for frame_obj in frames[:5]:  # Test first 5 frames
                    visual_analysis = vision_pipeline.analyze_frame(frame_obj)
                    captions.append(visual_analysis.caption if hasattr(visual_analysis, 'caption') else '')

                elapsed = time.time() - start_time
                end_mem = self.measure_memory()

                self.results['vision'].append({
                    'file': video_path.name,
                    'frames_processed': len(frames[:5]),
                    'time': elapsed,
                    'time_per_frame': elapsed / len(frames[:5]) if frames else 0,
                    'memory_delta': end_mem - start_mem
                })

                print(f"    Time: {elapsed:.2f}s | {elapsed/len(frames[:5]):.2f}s per frame")

            except Exception as e:
                logger.warning(f"Vision benchmark failed for {video_path.name}: {e}")

            gc.collect()

        return True

    def benchmark_audio_pipeline(self, sample_audio, max_samples=20):
        """Benchmark audio processing speed"""
        print("\n[BENCHMARK] Audio Pipeline")

        audio_pipeline = AudioPipeline()

        for i, audio_path in enumerate(sample_audio[:max_samples]):
            print(f"  Processing {i+1}/{max_samples}: {audio_path.name}")

            start_mem = self.measure_memory()
            start_time = time.time()

            try:
                # Process audio file
                audio_analysis = audio_pipeline.process_audio(str(audio_path))

                elapsed = time.time() - start_time
                end_mem = self.measure_memory()

                self.results['audio'].append({
                    'file': audio_path.name,
                    'time': elapsed,
                    'memory_delta': end_mem - start_mem
                })

                print(f"    Time: {elapsed:.2f}s")

            except Exception as e:
                logger.warning(f"Audio benchmark failed: {e}")

            gc.collect()

        return True

    def calculate_summary(self):
        """Calculate summary statistics"""
        summary = {}

        for component, results in self.results.items():
            if not results:
                continue

            times = [r['time'] for r in results if 'time' in r]
            memory_deltas = [r['memory_delta'] for r in results if 'memory_delta' in r]

            summary[component] = {
                'avg_time': np.mean(times) if times else 0,
                'std_time': np.std(times) if times else 0,
                'min_time': min(times) if times else 0,
                'max_time': max(times) if times else 0,
                'avg_memory_delta': np.mean(memory_deltas) if memory_deltas else 0,
                'samples_tested': len(results)
            }

        return summary

    def save_results(self, output_dir):
        """Save benchmark results"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        summary = self.calculate_summary()

        results_file = output_path / "performance_benchmark_results.json"
        with open(results_file, "w", encoding='utf-8') as f:
            json.dump({
                'summary': summary,
                'detailed_results': self.results,
                'target_latency': '1.0s per video second'
            }, f, indent=2, default=str)

        print(f"\n[OK] Saved results to: {results_file}")
        return summary

    def print_summary(self, summary):
        """Print benchmark summary"""
        print("\n" + "="*70)
        print("PERFORMANCE BENCHMARK SUMMARY")
        print("="*70)

        for component, stats in summary.items():
            print(f"\n{component.upper()}:")
            print(f"  Samples Tested: {stats['samples_tested']}")
            print(f"  Avg Time: {stats['avg_time']:.3f}s ± {stats['std_time']:.3f}s")
            print(f"  Range: {stats['min_time']:.3f}s - {stats['max_time']:.3f}s")
            print(f"  Avg Memory Impact: {stats['avg_memory_delta']:.1f} MB")

        print("\n" + "="*70)
        print("TARGET: ≤1.0s per video second")
        print("="*70)

def main():
    print("\n" + "="*70)
    print("IRIS PERFORMANCE BENCHMARKING")
    print("="*70)

    import numpy as np  # Import here for calculate_summary

    ravdess_path = Path("data/ravdess")

    # Get sample files
    sample_videos = list(ravdess_path.glob("Video_Speech_Actor_*/*.mp4"))[:10]
    sample_audio = list(ravdess_path.glob("Actor_*/03-*.wav"))[:20]  # Happy emotion files

    print(f"\nFound {len(sample_videos)} sample videos")
    print(f"Found {len(sample_audio)} sample audio files")

    benchmark = PerformanceBenchmark()

    # Run benchmarks
    if sample_videos:
        benchmark.benchmark_vision_pipeline(sample_videos, max_samples=10)

    if sample_audio:
        benchmark.benchmark_audio_pipeline(sample_audio, max_samples=20)

    # Save and print results
    summary = benchmark.save_results("evaluation_results")
    benchmark.print_summary(summary)

    print("\n[OK] Performance benchmark complete!")

if __name__ == "__main__":
    import numpy as np
    main()
