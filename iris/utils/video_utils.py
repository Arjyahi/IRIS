"""
Video Utility Functions
Helper functions for video downloading, format conversion, and validation
"""

import os
import re
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def is_valid_video_file(file_path: str, supported_formats: list = None) -> bool:
    """
    Check if file is a valid video file

    Args:
        file_path: Path to video file
        supported_formats: List of supported extensions (e.g., ['.mp4', '.avi'])

    Returns:
        True if valid video file, False otherwise
    """
    if supported_formats is None:
        supported_formats = [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"]

    path = Path(file_path)

    # Check if file exists
    if not path.exists():
        logger.error(f"File does not exist: {file_path}")
        return False

    # Check extension
    if path.suffix.lower() not in supported_formats:
        logger.error(f"Unsupported video format: {path.suffix}")
        return False

    # Check if file is not empty
    if path.stat().st_size == 0:
        logger.error(f"File is empty: {file_path}")
        return False

    return True


def is_valid_url(url: str) -> bool:
    """
    Check if string is a valid URL

    Args:
        url: URL string to validate

    Returns:
        True if valid URL, False otherwise
    """
    # Simple URL validation regex
    url_pattern = re.compile(
        r'^https?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)

    return url_pattern.match(url) is not None


def download_video_from_url(url: str, output_path: Optional[str] = None) -> str:
    """
    Download video from URL using yt-dlp

    Args:
        url: Video URL (YouTube, Vimeo, etc.)
        output_path: Optional output path for downloaded video

    Returns:
        Path to downloaded video file

    Raises:
        Exception if download fails
    """
    try:
        import yt_dlp

        if output_path is None:
            output_dir = Path("iris/data/downloads")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_template = str(output_dir / "%(title)s.%(ext)s")
        else:
            output_template = output_path

        ydl_opts = {
            'format': 'best[ext=mp4]/best',  # Prefer mp4
            'outtmpl': output_template,
            'quiet': False,
            'no_warnings': False,
        }

        logger.info(f"Downloading video from URL: {url}")

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded_file = ydl.prepare_filename(info)

        logger.info(f"Video downloaded successfully: {downloaded_file}")
        return downloaded_file

    except Exception as e:
        logger.error(f"Failed to download video from {url}: {e}")
        raise


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata (duration, resolution, fps, etc.)

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video metadata
    """
    import cv2

    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0

        cap.release()

        info = {
            'width': width,
            'height': height,
            'fps': fps,
            'frame_count': frame_count,
            'duration': duration,
            'resolution': f"{width}x{height}",
            'size_mb': Path(video_path).stat().st_size / (1024 * 1024)
        }

        logger.info(f"Video info: {info}")
        return info

    except Exception as e:
        logger.error(f"Failed to get video info: {e}")
        return {}


def format_timestamp(seconds: float) -> str:
    """
    Format seconds as HH:MM:SS

    Args:
        seconds: Time in seconds

    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def estimate_processing_time(video_duration: float, mode: str = "moderate") -> float:
    """
    Estimate processing time for video

    Args:
        video_duration: Video duration in seconds
        mode: Processing mode (fast, moderate, detailed)

    Returns:
        Estimated processing time in seconds
    """
    # Rough estimates based on mode
    multipliers = {
        "fast": 0.5,      # 0.5x video duration
        "moderate": 1.5,  # 1.5x video duration
        "detailed": 3.0,  # 3x video duration
    }

    multiplier = multipliers.get(mode, 1.5)
    estimated_time = video_duration * multiplier

    return estimated_time


def create_thumbnail(video_path: str, output_path: Optional[str] = None, timestamp: float = 0.0) -> str:
    """
    Create thumbnail from video at specific timestamp

    Args:
        video_path: Path to video file
        output_path: Optional output path for thumbnail
        timestamp: Timestamp to extract frame from (seconds)

    Returns:
        Path to thumbnail image
    """
    import cv2

    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Set position to timestamp
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # Read frame
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise ValueError("Failed to read frame")

        # Generate output path if not provided
        if output_path is None:
            video_name = Path(video_path).stem
            output_dir = Path("iris/data/thumbnails")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = str(output_dir / f"{video_name}_thumbnail.jpg")

        # Save thumbnail
        cv2.imwrite(output_path, frame)
        logger.info(f"Thumbnail created: {output_path}")

        return output_path

    except Exception as e:
        logger.error(f"Failed to create thumbnail: {e}")
        raise


def is_valid_url(url: str) -> bool:
    """
    Check if string is a valid URL

    Args:
        url: URL string to validate

    Returns:
        True if valid URL, False otherwise
    """
    import re

    # Simple URL validation regex
    url_pattern = re.compile(
        r'^https?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)

    return url_pattern.match(url) is not None


def download_video_from_url(url: str, output_dir: Optional[str] = None) -> str:
    """
    Download video from URL using yt-dlp

    Args:
        url: Video URL (YouTube, Vimeo, etc.)
        output_dir: Optional output directory

    Returns:
        Path to downloaded video file

    Raises:
        Exception: If download fails
    """
    from iris.utils.video_downloader import VideoDownloader

    try:
        downloader = VideoDownloader(output_dir=output_dir)
        video_path = downloader.download(url)
        return video_path

    except Exception as e:
        logger.error(f"Failed to download video from URL: {e}")
        raise
