"""srm_grain: analytical burnback, SVM screening and genetic-algorithm
optimisation of star-perforated solid rocket motor grains."""

from .geometry import StarGrain, burnback, FIXED_R, FIXED_L
from .metrics import neutrality_sigma
from .dataset import sample_designs, generate_dataset, BOUNDS, PARAM_NAMES
from .classifier import train_classifier, load_classifier
from .ga import GAConfig, run_ga

__all__ = [
    "StarGrain", "burnback", "FIXED_R", "FIXED_L", "neutrality_sigma",
    "sample_designs", "generate_dataset", "BOUNDS", "PARAM_NAMES",
    "train_classifier", "load_classifier", "GAConfig", "run_ga",
]
__version__ = "1.0.0"
