"""Vision Understanding Engine — Step 8 of the PageIndex Vectorless RAG pipeline."""

# Activate offline guards before importing the engine — keeps any
# optional HF / transformers loaders that the engine pulls in
# transitively from probing the network. Idempotent across packages.
from lib.offline_guard import activate_offline_mode
activate_offline_mode()

from vision_engine.engine import VisionEngine
from vision_engine.models.image_analysis import ImageAnalysis

__all__ = ["VisionEngine", "ImageAnalysis"]
__version__ = "1.0.0"
