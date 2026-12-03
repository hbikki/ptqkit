"""Model configs: one YAML file per model family. Adding a model is adding a file, inside this package or not.

    model     Model, Recipe and what they are made of
    loader    load a config file, validate it, find the config for a checkpoint
    schemes   the quantization schemes a recipe can name, and what each leaves in a checkpoint
    models/   the configs shipped with ptqkit
    recipes/  the ModelOpt recipe files those configs name

docs/models.md is the reference for every key of a config file.
"""

from ptqkit.config.loader import (
    CONFIG_SUFFIXES,
    MODEL_PATH_ENV,
    MODELS_DIR,
    RECIPES_DIR,
    find,
    is_path,
    load,
    load_all,
)
from ptqkit.config.model import (
    BF16,
    UNMATCHED_ROLE,
    Calibration,
    Derivation,
    GroupFit,
    Model,
    Recipe,
    group_fit,
    source_format,
)
from ptqkit.config.schemes import SCHEMES, Scheme

__all__ = [
    "BF16",
    "CONFIG_SUFFIXES",
    "MODELS_DIR",
    "MODEL_PATH_ENV",
    "RECIPES_DIR",
    "SCHEMES",
    "UNMATCHED_ROLE",
    "Calibration",
    "Derivation",
    "GroupFit",
    "Model",
    "Recipe",
    "Scheme",
    "find",
    "group_fit",
    "is_path",
    "load",
    "load_all",
    "source_format",
]
