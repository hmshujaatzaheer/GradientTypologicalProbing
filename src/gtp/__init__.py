"""
Gradient Typological Probing: A framework for extracting continuous
typological features from LLM representations.

Author: H M Shujaat Zaheer
Email: shujabis@gmail.com
"""

from .features.extractor import GradientFeatureExtractor, GradientTypologicalFeatures
from .probing.gradient import GradientProbe, LayerwiseGradientAnalysis, ProbeResult

__version__ = "0.1.0"
__author__ = "H M Shujaat Zaheer"
__email__ = "shujabis@gmail.com"

__all__ = [
    "GradientFeatureExtractor",
    "GradientTypologicalFeatures", 
    "GradientProbe",
    "LayerwiseGradientAnalysis",
    "ProbeResult"
]
