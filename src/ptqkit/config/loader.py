"""Load model configs from YAML, validate them, and find the one that describes a checkpoint.

Where configs come from:
  - ptqkit/config/models/*.yaml, shipped with the package;
  - every directory named in $PTQ_MODEL_PATH (separated like $PATH); a config there replaces a shipped one of the
    same name;
  - a file given by path wherever a model name is accepted (--model ./my-model.yaml).
A recipe's `file` (ModelOpt engine) is looked up next to the config file first, then under
ptqkit/config/recipes/. docs/models.md is the reference for every key.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping
from typing import Any

import yaml

from ptqkit import engines
from ptqkit.config.model import (
    DEFAULT_CALIBRATION_SEQ_LEN,
    GROUP_NAME_KEY,
    Calibration,
    Derivation,
    Model,
    Recipe,
)
from ptqkit.config.schemes import SCHEMES
from ptqkit.errors import ModelConfigError, UsageError

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(_PACKAGE_DIR, "models")
RECIPES_DIR = os.path.join(_PACKAGE_DIR, "recipes")
MODEL_PATH_ENV = "PTQ_MODEL_PATH"
CONFIG_SUFFIXES = (".yaml", ".yml")

_REQUIRED_KEYS = ("name", "title", "match", "engine", "source_formats", "groups", "recipes")
_RECIPE_KEYS = {"title", "out", "file", "quant_algo", "calibrated", "calib", "derive", *SCHEMES}


def _parse_recipe(name: str, raw: Mapping[str, Any], config_dir: str) -> Recipe:
    unknown = sorted(set(raw) - _RECIPE_KEYS)
    if unknown:
        raise ValueError(f"has unknown keys {unknown}; it may have {sorted(_RECIPE_KEYS)}")
    for key in ("title", "out"):
        if key not in raw:
            raise ValueError(f"needs `{key}`")
    file = raw.get("file")
    if file:  # next to the config file first, then the recipes shipped with the package
        beside = os.path.join(config_dir, file)
        file = beside if os.path.isfile(beside) else os.path.join(RECIPES_DIR, file)
    calibration = None
    if raw.get("calib"):
        calib = raw["calib"]
        datasets, samples = tuple(calib.get("datasets", ())), tuple(calib.get("samples", ()))
        if not datasets or len(datasets) != len(samples):
            raise ValueError("`calib` needs `datasets` and one `samples` count per dataset")
        calibration = Calibration(
            datasets=datasets,
            samples=samples,
            seq_len=calib.get("seq_len", DEFAULT_CALIBRATION_SEQ_LEN),
            batch_size=calib.get("batch_size"),
        )
    derive = None
    if raw.get("derive"):
        try:
            derive = Derivation(**raw["derive"])
        except TypeError:
            raise ValueError(
                "`derive` needs `base`, a recipe name, and may have `scales`, another"
            ) from None
    return Recipe(
        name=name,
        title=raw["title"],
        out=raw["out"],
        schemes={scheme: tuple(raw[scheme]) for scheme in SCHEMES if scheme in raw},
        calibrated=bool(raw.get("calibrated", False)),
        file=file,
        quant_algo=raw.get("quant_algo"),
        calibration=calibration,
        derive=derive,
    )


def _check_recipe(recipe: Recipe, engine: engines.Engine, groups: Collection[str]) -> None:
    wrong = [scheme for scheme in recipe.schemes if scheme not in engine.schemes]
    if wrong or not recipe.schemes:
        raise ValueError(
            f"must quantize something with {' or '.join(engine.schemes)} (engine {engine.name}); "
            f"it has {list(recipe.schemes) or 'nothing'}"
        )
    for scheme_groups in recipe.schemes.values():
        for group in scheme_groups:
            if group not in groups:
                raise ValueError(f"names group '{group}', which is not defined")
    engine.validate_recipe(recipe)


def _recipe(
    path: str, name: str, raw: Mapping[str, Any], engine: engines.Engine, groups: Collection[str]
) -> Recipe:
    """One recipe of the config file at `path`, parsed and checked against the engine and the groups."""
    try:
        recipe = _parse_recipe(name, raw, os.path.dirname(os.path.abspath(path)))
        _check_recipe(recipe, engine, groups)
    except ValueError as error:
        raise ModelConfigError(f"{path}: recipe {name} {error}") from None
    return recipe


def load(path: str) -> Model:
    """One model config file.

    Raises ModelConfigError (a ValueError), naming the file, for anything a run would trip over later.
    """
    try:
        with open(path) as file:
            raw = yaml.safe_load(file)
    except OSError as error:
        raise UsageError(f"no model config file at {path} ({error.strerror})") from None
    except yaml.YAMLError as error:
        raise ModelConfigError(f"{path}: not valid YAML: {error}") from None
    if not isinstance(raw, dict) or any(key not in raw for key in _REQUIRED_KEYS):
        raise ModelConfigError(f"{path}: a model config needs the keys {', '.join(_REQUIRED_KEYS)}")
    if raw["engine"] not in engines.names():
        raise ModelConfigError(
            f"{path}: engine '{raw['engine']}' is not one of {', '.join(engines.names())}"
        )
    engine = engines.get(raw["engine"])

    recipes = {
        name: _recipe(path, name, raw_recipe, engine, raw["groups"])
        for name, raw_recipe in raw["recipes"].items()
    }
    for name, recipe in recipes.items():
        if any(dependency not in recipes for dependency in recipe.depends_on):
            raise ModelConfigError(
                f"{path}: recipe {name} derives from recipes that are not defined"
            )
    for group, spec in raw["groups"].items():
        if GROUP_NAME_KEY not in spec:
            raise ModelConfigError(
                f"{path}: group '{group}' needs `name`, the pattern of its module or tensor names"
            )
    return Model(
        name=raw["name"],
        title=raw["title"],
        match=raw["match"],
        engine=raw["engine"],
        source_formats=tuple(raw["source_formats"]),
        groups=raw["groups"],
        recipes=recipes,
        roles=tuple((role["role"], re.compile(role["match"])) for role in raw.get("roles", [])),
        carry=tuple(raw.get("carry", [])),
        packed_modules={k: tuple(v) for k, v in raw.get("packed_modules", {}).items()},
        kv_cache=raw.get("kv_cache"),
        validated=raw.get("validated", {}),
        serving=raw.get("serving", ""),
        weight_suffix=engine.weight_suffix,
        path=os.path.abspath(path),
    )


def is_path(name: str) -> bool:
    """Is `name` the path of a config file, as opposed to the name of a known model?"""
    return name.endswith(CONFIG_SUFFIXES) or os.sep in name


def load_all(models_dir: str = MODELS_DIR) -> dict[str, Model]:
    """The shipped configs, then those of each $PTQ_MODEL_PATH directory.

    A config found later replaces an earlier one of the same name.
    """
    extra = [d for d in os.environ.get(MODEL_PATH_ENV, "").split(os.pathsep) if d]
    models = {}
    for directory in [models_dir, *extra]:
        try:
            names = sorted(os.listdir(directory))
        except OSError as error:
            raise UsageError(
                f"cannot read the model config directory {directory} ({error.strerror}); "
                f"check ${MODEL_PATH_ENV}"
            ) from None
        for name in names:
            if name.endswith(CONFIG_SUFFIXES):
                model = load(os.path.join(directory, name))
                models[model.name] = model
    return models


def find(
    checkpoint_config: Mapping[str, Any],
    name: str | None = None,
    models: Mapping[str, Model] | None = None,
) -> Model:
    """The model config for a checkpoint's config.json.

    `name` forces one, by name or by the path of a config file; it must still match the checkpoint.
    Raises UsageError when no single config fits.
    """
    if name and is_path(name):
        if not os.path.isfile(name):
            raise UsageError(f"no model config file at {name}")
        models = {name: load(name)}
    elif models is None:
        models = load_all()
    if name:
        if name not in models:
            raise UsageError(
                f"unknown model '{name}'; known: {', '.join(models)}. A config file of your own is "
                f"given by path: --model ./my-model.yaml"
            )
        model = models[name]
        if not model.matches(checkpoint_config):
            found = {key: checkpoint_config.get(key) for key in model.match}
            raise ModelConfigError(
                f"this checkpoint is not a {model.title}: its config.json has {found}, "
                f"the model config needs {dict(model.match)}"
            )
        return model
    matching = [model for model in models.values() if model.matches(checkpoint_config)]
    if len(matching) != 1:
        raise UsageError(
            f"{len(matching)} model configs match this checkpoint (architectures "
            f"{checkpoint_config.get('architectures')}); known models: {', '.join(models)}. "
            f"For a new model, write a config file and pass it: --model ./my-model.yaml "
            f"(docs/models.md)."
        )
    return matching[0]
