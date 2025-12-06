"""
Memory Management Utilities
Provides functions to monitor and manage memory usage
"""

import gc
import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def clear_memory(verbose: bool = True):
    """
    Clear GPU and CPU memory caches

    Args:
        verbose: Whether to log memory clearing action
    """
    if verbose:
        logger.info("Clearing memory caches...")

    # Clear Python garbage collector
    gc.collect()

    # Clear GPU cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if verbose:
            logger.info("GPU cache cleared")

    if verbose:
        logger.info("Memory clearing complete")


def get_memory_usage() -> dict:
    """
    Get current memory usage statistics

    Returns:
        Dictionary with memory usage information
    """
    memory_info = {
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        memory_info["gpu_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
        memory_info["gpu_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
        memory_info["gpu_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9

    return memory_info


def log_memory_usage():
    """Log current memory usage"""
    memory_info = get_memory_usage()

    if memory_info["cuda_available"]:
        logger.info(
            f"GPU Memory: {memory_info['gpu_allocated_gb']:.2f}GB allocated, "
            f"{memory_info['gpu_reserved_gb']:.2f}GB reserved, "
            f"{memory_info['gpu_total_gb']:.2f}GB total"
        )
    else:
        logger.info("GPU not available, running on CPU")


def unload_model(model, processor=None):
    """
    Unload a model from memory

    Args:
        model: PyTorch model to unload
        processor: Optional processor to unload
    """
    logger.debug("Unloading model from memory...")

    if model is not None:
        # Move model to CPU if on GPU
        if hasattr(model, 'to'):
            model.to('cpu')

        # Delete model
        del model

    if processor is not None:
        del processor

    # Clear memory
    clear_memory(verbose=False)

    logger.debug("Model unloaded successfully")


class MemoryMonitor:
    """Context manager for monitoring memory usage"""

    def __init__(self, name: str = "Operation"):
        """
        Initialize MemoryMonitor

        Args:
            name: Name of the operation being monitored
        """
        self.name = name
        self.start_memory = None

    def __enter__(self):
        """Enter context"""
        logger.info(f"Starting {self.name}...")
        self.start_memory = get_memory_usage()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context"""
        end_memory = get_memory_usage()

        if self.start_memory["cuda_available"]:
            memory_increase = (
                end_memory["gpu_allocated_gb"] - self.start_memory["gpu_allocated_gb"]
            )
            logger.info(
                f"{self.name} complete. "
                f"Memory change: {memory_increase:+.2f}GB"
            )
        else:
            logger.info(f"{self.name} complete.")


def check_memory_available(required_gb: float = 2.0) -> bool:
    """
    Check if sufficient memory is available

    Args:
        required_gb: Required memory in GB

    Returns:
        True if sufficient memory available
    """
    memory_info = get_memory_usage()

    if not memory_info["cuda_available"]:
        # On CPU, always return True (can use system RAM)
        return True

    available_memory = (
        memory_info["gpu_total_gb"] - memory_info["gpu_allocated_gb"]
    )

    if available_memory < required_gb:
        logger.warning(
            f"Insufficient GPU memory: {available_memory:.2f}GB available, "
            f"{required_gb:.2f}GB required"
        )
        return False

    return True


def optimize_model_memory(model, use_half_precision: bool = True):
    """
    Apply memory optimizations to a model

    Args:
        model: PyTorch model to optimize
        use_half_precision: Whether to use float16 (only on GPU)

    Returns:
        Optimized model
    """
    if use_half_precision and torch.cuda.is_available():
        logger.info("Converting model to float16 for memory efficiency")
        model = model.half()

    # Set model to eval mode
    model.eval()

    # Disable gradients
    for param in model.parameters():
        param.requires_grad = False

    return model
