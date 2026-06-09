"""Football analysis package.

The package exposes the core pipeline and reusable components for tracking,
team assignment, motion estimation, and video IO.
"""

__version__ = "0.2.0"

from .config import ProjectConfig
from .pipeline import FootballAnalysisPipeline

__all__ = ["FootballAnalysisPipeline", "ProjectConfig", "__version__"]
