"""
Video Downloader Utility
Handles downloading videos from URLs using yt-dlp
"""

import yt_dlp
import logging
from pathlib import Path
import tempfile
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class VideoDownloader:
    """Downloads videos from URLs (YouTube, Vimeo, etc.)"""

    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize VideoDownloader

        Args:
            output_dir: Directory to save downloads (default: temp directory)
        """
        self.output_dir = output_dir or tempfile.gettempdir()
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def download(self, url: str, filename: Optional[str] = None) -> str:
        """
        Download video from URL

        Args:
            url: Video URL (YouTube, Vimeo, etc.)
            filename: Optional custom filename

        Returns:
            Path to downloaded video file

        Raises:
            Exception: If download fails
        """
        logger.info(f"Downloading video from: {url}")

        try:
            # Set up output template
            if filename:
                output_template = str(Path(self.output_dir) / filename)
            else:
                output_template = str(Path(self.output_dir) / "%(title)s.%(ext)s")

            # yt-dlp options
            ydl_opts = {
                'format': 'best[ext=mp4]/best',  # Prefer MP4
                'outtmpl': output_template,
                'quiet': False,
                'no_warnings': False,
                'extract_flat': False,
                'socket_timeout': 30,
                'retries': 3,
                # Progress hooks
                'progress_hooks': [self._progress_hook],
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract info first
                info = ydl.extract_info(url, download=True)

                # Get the downloaded filename
                if filename:
                    downloaded_file = output_template
                else:
                    downloaded_file = ydl.prepare_filename(info)

                logger.info(f"Video downloaded successfully: {downloaded_file}")
                return downloaded_file

        except Exception as e:
            logger.error(f"Failed to download video: {e}")
            raise Exception(f"Video download failed: {str(e)}")

    def _progress_hook(self, d: Dict):
        """Progress hook for yt-dlp"""
        if d['status'] == 'downloading':
            if 'downloaded_bytes' in d and 'total_bytes' in d:
                percent = (d['downloaded_bytes'] / d['total_bytes']) * 100
                logger.info(f"Download progress: {percent:.1f}%")
        elif d['status'] == 'finished':
            logger.info("Download completed, processing...")

    def get_video_info(self, url: str) -> Dict:
        """
        Get video information without downloading

        Args:
            url: Video URL

        Returns:
            Dictionary with video information
        """
        try:
            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'extract_flat': True,
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)

                return {
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', 'Unknown'),
                    'description': info.get('description', ''),
                    'thumbnail': info.get('thumbnail', ''),
                }

        except Exception as e:
            logger.error(f"Failed to get video info: {e}")
            return {}
