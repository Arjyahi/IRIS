"""
Audio Transcription Evaluation
Evaluates IRIS speech recognition accuracy (Word Error Rate)
Note: RAVDESS contains emotional speech, not complex sentences
"""

import os
import sys
from pathlib import Path
import json
import time
import numpy as np

# RAVDESS statements (ground truth transcriptions)
RAVDESS_STATEMENTS = {
    '01': "Kids are talking by the door",
    '02': "Dogs are sitting by the door"
}

def parse_ravdess_audio(filepath):
    """Extract metadata from RAVDESS audio filename"""
    # Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor
    parts = filepath.stem.split('-')
    if len(parts) >= 7:
        return {
            'modality': parts[0],
            'emotion_code': parts[2],
            'intensity': parts[3],
            'statement': parts[4],  # 01 or 02
            'repetition': parts[5],
            'actor': parts[6]
        }
    return None

def calculate_wer(reference, hypothesis):
    """Calculate Word Error Rate"""
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    # Simple WER calculation using edit distance
    d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1))

    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                substitution = d[i-1][j-1] + 1
                insertion = d[i][j-1] + 1
                deletion = d[i-1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)

    wer = d[len(ref_words)][len(hyp_words)] / len(ref_words) if ref_words else 0
    return wer * 100  # Return as percentage

def evaluate_audio_transcription():
    """Evaluate speech recognition accuracy"""
    print("\n" + "="*70)
    print("AUDIO TRANSCRIPTION EVALUATION")
    print("="*70)
    print("\nEvaluating IRIS speech recognition (Whisper)")
    print("Calculating Word Error Rate (WER)")
    print("Target: WER <=15%")
    print("="*70)

    try:
        import whisper
        model = whisper.load_model("base")
        print("\n[OK] Whisper model loaded")
    except:
        print("\n[ERROR] Whisper not installed")
        print("This evaluation requires Whisper for speech recognition")
        print("RAVDESS audio files contain spoken statements that can be transcribed")
        return None

    ravdess_path = Path("data/ravdess")

    # Collect audio files
    audio_samples = []
    for actor_folder in sorted(ravdess_path.glob("Actor_*"))[:10]:  # First 10 actors
        for audio_file in list(actor_folder.glob("03-*.wav"))[:5]:  # Statement 01, neutral/calm
            metadata = parse_ravdess_audio(audio_file)
            if metadata and metadata['statement'] in ['01', '02']:
                audio_samples.append((audio_file, metadata))

    audio_samples = audio_samples[:50]  # Limit to 50 for speed

    print(f"\n[INFO] Evaluating {len(audio_samples)} audio files...")

    wer_scores = []
    processing_times = []
    results_detail = []

    for i, (audio_file, metadata) in enumerate(audio_samples):
        if i % 10 == 0:
            print(f"  Progress: {i}/{len(audio_samples)} ({100*i//len(audio_samples)}%)")

        gt_text = RAVDESS_STATEMENTS.get(metadata['statement'], "")
        if not gt_text:
            continue

        try:
            start = time.time()

            # Transcribe
            result = model.transcribe(str(audio_file))
            transcribed_text = result['text'].strip()

            elapsed = time.time() - start
            processing_times.append(elapsed)

            # Calculate WER
            wer = calculate_wer(gt_text, transcribed_text)
            wer_scores.append(wer)

            results_detail.append({
                'file': audio_file.name,
                'ground_truth': gt_text,
                'transcribed': transcribed_text,
                'wer': wer
            })

        except Exception as e:
            print(f"    [WARN] Failed: {e}")
            continue

    # Calculate average WER
    avg_wer = np.mean(wer_scores) if wer_scores else 0

    print(f"\n{'='*70}")
    print("AUDIO TRANSCRIPTION RESULTS")
    print("="*70)
    print(f"\nAverage Word Error Rate (WER): {avg_wer:.2f}%")
    print(f"Target: <=15.00%")
    print(f"Status: {'PASS' if avg_wer <= 15 else 'NEEDS IMPROVEMENT'}")
    print(f"Samples: {len(wer_scores)}")
    print(f"Avg Time: {np.mean(processing_times):.3f}s per file")

    # Save results
    output_file = Path("evaluation_results/audio_transcription_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': {
                'avg_wer': avg_wer,
                'target_wer': 15.0,
                'samples': len(wer_scores),
                'avg_time': np.mean(processing_times) if processing_times else 0
            },
            'detailed_results': results_detail[:10]  # Save first 10 examples
        }, f, indent=2)

    print(f"\n[OK] Saved: {output_file}")

    return avg_wer

def main():
    # Run emotion optimization
    print("="*70)
    print("STEP 1: OPTIMIZED EMOTION RECOGNITION")
    print("="*70)

    import eval_emotion_optimized as emo_opt
    emotion_results, emotion_acc = emo_opt.evaluate_optimized()

    # Run audio transcription
    print("\n" + "="*70)
    print("STEP 2: AUDIO TRANSCRIPTION")
    print("="*70)

    audio_wer = evaluate_audio_transcription()

    # Summary
    print("\n" + "="*70)
    print("COMPREHENSIVE EVALUATION COMPLETE")
    print("="*70)
    print(f"\nEmotion Recognition: {emotion_acc*100:.1f}%")
    if audio_wer:
        print(f"Audio Transcription WER: {audio_wer:.1f}%")
    print("\nResults saved to: evaluation_results/")

if __name__ == "__main__":
    main()
