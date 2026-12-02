"""Perceptual encoders mapping rendered CPPN images to unit-sphere embeddings."""

from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.encoder.clip_enc import CLIPEncoder
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
from efe_picbreeder.encoder.multi import MultiBackboneEncoder
from efe_picbreeder.encoder.pixel import PixelEncoder

__all__ = [
    "BaseEncoder",
    "EncodedBatch",
    "DINOv2Encoder",
    "CLIPEncoder",
    "MultiBackboneEncoder",
    "PixelEncoder",
]
