"""A-share trend prediction package."""

from .pipeline import TrendPipeline, load_pipeline, train_pipeline
from .synthetic import generate_synthetic_ohlcv

__all__ = [
    "TrendPipeline",
    "load_pipeline",
    "train_pipeline",
    "generate_synthetic_ohlcv",
]

