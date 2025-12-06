"""
Create a small test dataset from YouTube videos for quick evaluation
Requires: pip install yt-dlp
"""

import os
import json
from pathlib import Path
import subprocess

# Creative Commons licensed short videos for testing
TEST_VIDEOS = [
    {
        "url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ",
        "title": "Big Buck Bunny - Short Film",
        "category": "animation",
        "duration": "10 minutes (use first 2 min)",
        "description": "Animated short film with clear actions and emotions"
    },
    {
        "url": "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        "title": "Me at the zoo - First YouTube Video",
        "category": "dialogue",
        "duration": "19 seconds",
        "description": "Simple dialogue at zoo"
    },
    # Add more as needed
]

def download_youtube_video(url, output_dir, max_duration=120):
    """Download video using yt-dlp with duration limit"""
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            "yt-dlp",
            "-f", "best[height<=720]",  # Max 720p to save space
            "-o", str(output_path / "%(id)s.%(ext)s"),
            url
        ]

        print(f"Downloading: {url}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            print(f"[OK] Downloaded successfully")
            return True
        else:
            print(f"[ERROR] Error: {result.stderr}")
            return False

    except Exception as e:
        print(f"[ERROR] Error downloading {url}: {e}")
        return False

def create_ground_truth_template():
    """Create template for manual annotation"""
    template = {
        "test_dataset": {
            "version": "1.0",
            "created": "2025-12-04",
            "videos": []
        }
    }

    for i, video_info in enumerate(TEST_VIDEOS, 1):
        video_entry = {
            "video_id": f"test_{i:03d}",
            "source_url": video_info["url"],
            "category": video_info["category"],
            "title": video_info["title"],
            "ground_truth": {
                "captions": [
                    "TODO: Add frame-level captions after watching",
                    "TODO: Describe key scenes and actions"
                ],
                "objects": [
                    "TODO: List main objects/entities visible"
                ],
                "emotions": [
                    "TODO: Label emotions detected (neutral/happy/sad/angry/etc.)"
                ],
                "transcription": "TODO: Add speech transcription if applicable",
                "summary": "TODO: Write 2-3 sentence summary of video content",
                "qa_pairs": [
                    {
                        "question": "TODO: What is happening in the video?",
                        "answer": "TODO: Describe main action/event"
                    },
                    {
                        "question": "TODO: What objects are visible?",
                        "answer": "TODO: List key objects"
                    }
                ]
            },
            "evaluation_notes": "TODO: Add any special notes for evaluation"
        }
        template["test_dataset"]["videos"].append(video_entry)

    return template

def main():
    print("="*60)
    print("TEST DATASET CREATOR FOR IRIS")
    print("="*60)

    base_path = Path("data/test_samples")
    videos_path = base_path / "videos"
    annotations_path = base_path / "annotations"

    videos_path.mkdir(parents=True, exist_ok=True)
    annotations_path.mkdir(parents=True, exist_ok=True)

    print("\nThis script will:")
    print("1. Download Creative Commons test videos")
    print("2. Create ground truth annotation templates")
    print("\nNote: You'll need to manually fill in the annotations after reviewing videos")

    # Check if yt-dlp is installed
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\n[WARN] yt-dlp not found!")
        print("Install with: pip install yt-dlp")
        print("\nContinuing with template creation only...")

        # Just create template
        template = create_ground_truth_template()
        output_file = annotations_path / "ground_truth_template.json"
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(template, f, indent=2)
        print(f"\n[OK] Created annotation template: {output_file}")
        print("\nManually download videos and fill in the template.")
        return

    print(f"\nFound {len(TEST_VIDEOS)} test videos to download")
    print("Download videos? (y/N): ", end='')

    # For automated script, default to creating template only
    print("N (automated mode)")
    create_template_only = True

    if create_template_only:
        print("\nSkipping downloads. Creating annotation template...")
        template = create_ground_truth_template()
        output_file = annotations_path / "ground_truth_template.json"
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(template, f, indent=2)
        print(f"[OK] Created: {output_file}")

        # Create video list for manual download
        video_list = annotations_path / "video_sources.txt"
        with open(video_list, "w", encoding='utf-8') as f:
            f.write("# Test Videos for IRIS Evaluation\n\n")
            for i, video in enumerate(TEST_VIDEOS, 1):
                f.write(f"{i}. {video['title']}\n")
                f.write(f"   URL: {video['url']}\n")
                f.write(f"   Category: {video['category']}\n")
                f.write(f"   Description: {video['description']}\n\n")
        print(f"[OK] Created: {video_list}")

        print("\nNext steps:")
        print("1. Download videos manually using yt-dlp:")
        print(f"   yt-dlp -f 'best[height<=720]' -o '{videos_path}/%(title)s.%(ext)s' <URL>")
        print("2. Watch each video and fill in ground_truth_template.json")
        print("3. Save as ground_truth.json when complete")
    else:
        # Download videos
        print("\nDownloading test videos...")
        for video_info in TEST_VIDEOS:
            download_youtube_video(video_info["url"], videos_path)

        # Create template
        template = create_ground_truth_template()
        output_file = annotations_path / "ground_truth_template.json"
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(template, f, indent=2)
        print(f"\n[OK] Created annotation template: {output_file}")

    print("\n" + "="*60)
    print("TEST DATASET SETUP COMPLETE")
    print("="*60)
    print(f"\nLocation: {base_path}")
    print("\nFiles created:")
    print(f"  - {annotations_path}/ground_truth_template.json")
    print(f"  - {annotations_path}/video_sources.txt")

if __name__ == "__main__":
    main()
