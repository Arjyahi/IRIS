"""
File Utility Functions
Helper functions for file operations, exports, and data management
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


def save_json(data: Dict[str, Any], output_path: str, indent: int = 2) -> bool:
    """
    Save data as JSON file

    Args:
        data: Dictionary to save
        output_path: Output file path
        indent: JSON indentation level

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)

        logger.info(f"JSON saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save JSON: {e}")
        return False


def load_json(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Load JSON file

    Args:
        file_path: Path to JSON file

    Returns:
        Loaded dictionary or None if failed
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        logger.info(f"JSON loaded: {file_path}")
        return data

    except Exception as e:
        logger.error(f"Failed to load JSON: {e}")
        return None


def save_text(text: str, output_path: str) -> bool:
    """
    Save text to file

    Args:
        text: Text content
        output_path: Output file path

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)

        logger.info(f"Text saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save text: {e}")
        return False


def generate_srt(segments: List[Dict[str, Any]], output_path: str) -> bool:
    """
    Generate SRT subtitle file from segments

    Args:
        segments: List of segment dictionaries with start_time, end_time, text
        output_path: Output SRT file path

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, start=1):
                start_time = _format_srt_time(segment['start_time'])
                end_time = _format_srt_time(segment['end_time'])
                text = segment['text']

                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

        logger.info(f"SRT file saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to generate SRT: {e}")
        return False


def _format_srt_time(seconds: float) -> str:
    """Format time for SRT format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_vtt(segments: List[Dict[str, Any]], output_path: str) -> bool:
    """
    Generate WebVTT subtitle file from segments

    Args:
        segments: List of segment dictionaries with start_time, end_time, text
        output_path: Output VTT file path

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("WEBVTT\n\n")

            for segment in segments:
                start_time = _format_vtt_time(segment['start_time'])
                end_time = _format_vtt_time(segment['end_time'])
                text = segment['text']

                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

        logger.info(f"VTT file saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to generate VTT: {e}")
        return False


def _format_vtt_time(seconds: float) -> str:
    """Format time for VTT format (HH:MM:SS.mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def export_analysis_report(
    analysis_data: Dict[str, Any],
    output_dir: str,
    video_name: str = "video"
) -> Dict[str, str]:
    """
    Export complete analysis report in multiple formats

    Args:
        analysis_data: Complete analysis data dictionary
        output_dir: Output directory path
        video_name: Name for output files

    Returns:
        Dictionary mapping format to file path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{video_name}_{timestamp}"

    exported_files = {}

    try:
        # Save JSON
        json_path = output_dir / f"{base_name}_analysis.json"
        if save_json(analysis_data, str(json_path)):
            exported_files['json'] = str(json_path)

        # Save text summary
        if 'summary' in analysis_data:
            text_path = output_dir / f"{base_name}_summary.txt"
            if save_text(analysis_data['summary'], str(text_path)):
                exported_files['text'] = str(text_path)

        # Save narration
        if 'narration_text' in analysis_data:
            narration_path = output_dir / f"{base_name}_narration.txt"
            if save_text(analysis_data['narration_text'], str(narration_path)):
                exported_files['narration'] = str(narration_path)

        # Generate subtitles if segments available
        if 'segments' in analysis_data:
            segments = analysis_data['segments']

            # Create SRT
            srt_path = output_dir / f"{base_name}_subtitles.srt"
            if generate_srt(segments, str(srt_path)):
                exported_files['srt'] = str(srt_path)

            # Create VTT
            vtt_path = output_dir / f"{base_name}_subtitles.vtt"
            if generate_vtt(segments, str(vtt_path)):
                exported_files['vtt'] = str(vtt_path)

        logger.info(f"Analysis report exported: {len(exported_files)} files")
        return exported_files

    except Exception as e:
        logger.error(f"Failed to export analysis report: {e}")
        return exported_files


def clean_temp_files(directory: str, max_age_hours: int = 24) -> int:
    """
    Clean temporary files older than specified age

    Args:
        directory: Directory to clean
        max_age_hours: Maximum age of files to keep (hours)

    Returns:
        Number of files deleted
    """
    try:
        directory = Path(directory)
        if not directory.exists():
            return 0

        import time
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600

        deleted_count = 0

        for file_path in directory.rglob('*'):
            if file_path.is_file():
                file_age = current_time - file_path.stat().st_mtime

                if file_age > max_age_seconds:
                    try:
                        file_path.unlink()
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete {file_path}: {e}")

        logger.info(f"Cleaned {deleted_count} temporary files from {directory}")
        return deleted_count

    except Exception as e:
        logger.error(f"Failed to clean temp files: {e}")
        return 0


def get_output_filename(
    base_name: str,
    suffix: str,
    output_dir: Optional[str] = None,
    timestamp: bool = True
) -> str:
    """
    Generate output filename with timestamp

    Args:
        base_name: Base filename
        suffix: File suffix/extension (e.g., '.mp3', '.txt')
        output_dir: Optional output directory
        timestamp: Whether to add timestamp

    Returns:
        Full output file path
    """
    if output_dir is None:
        output_dir = Path("iris/outputs")
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if timestamp:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{base_name}_{timestamp_str}{suffix}"
    else:
        filename = f"{base_name}{suffix}"

    return str(output_dir / filename)
