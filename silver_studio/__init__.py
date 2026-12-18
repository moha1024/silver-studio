"""Silver Studio — استودیوی هوشمند عکس محصول نقره."""

from .config import StudioConfig
from .pipeline import process_image, process_file

__all__ = ["StudioConfig", "process_image", "process_file"]
__version__ = "0.1.0"
