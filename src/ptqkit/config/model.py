"""A model config in memory: the model, its groups and its recipes.

Ranges in a group may refer to config.json values ("first_k_dense_replace..num_hidden_layers-1"), so the same
config describes the real model and a tiny test model.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ptqkit.errors import ModelConfigError

BF16 = "bf16"
DEFAULT_CALIBRATION_SEQ_LEN = 512
UNMATCHED_ROLE = "Other"
GROUP_NAME_KEY = "name"


@dataclass(frozen=True)
class Calibration:
    """The data a recipe is calibrated on. An uncalibrated ModelOpt recipe still reads one sample."""

    datasets: tuple[str, ...]
    samples: tuple[int, ...]  # per dataset
    seq_len: int = DEFAULT_CALIBRATION_SEQ_LEN
    batch_size: int | None = None  # None: the plan's batch size


@dataclass(frozen=True)
class Derivation:
    """A recipe built from finished outputs instead of a quantization run.

    `base` is the output it starts from. With `scales`, it takes the activation scales of that output.
    Without, it changes the format of some groups of `base`: the ones the recipe adds to the base's.
    """

    base: str
    scales: str | None = None

    @property
    def recipes(self) -> tuple[str, ...]:
        """The recipes this one is built from."""
        return (self.base, self.scales) if self.scales else (self.base,)


@dataclass(frozen=True)
class Recipe:
    """One way of quantizing a model: which groups get which scheme, and how."""

    name: str
    title: str
    out: str  # output folder name
    schemes: Mapping[str, tuple[str, ...]]  # scheme -> the groups it is applied to
    calibrated: bool = False
    file: str | None = None  # ModelOpt recipe file; an absolute path once loaded
    quant_algo: str | None = None  # what hf_quant_config.json must say (ModelOpt engine)
    calibration: Calibration | None = None
    derive: Derivation | None = None

    @property
    def depends_on(self) -> tuple[str, ...]:
        """The recipes whose finished outputs this one is built from."""
        return self.derive.recipes if self.derive else ()

    def groups(self, scheme: str) -> tuple[str, ...]:
        """The groups this recipe quantizes with `scheme`."""
        return self.schemes.get(scheme, ())


@dataclass(frozen=True)
class Model:
    """A model family: what identifies it, its engine, its groups and its recipes."""

    name: str
    title: str
    match: Mapping[str, Any]  # config.json values that identify the family
    engine: str
    source_formats: tuple[str, ...]
    groups: Mapping[str, Mapping[str, Any]]
    recipes: Mapping[str, Recipe]
    roles: tuple[tuple[str, re.Pattern[str]], ...] = ()  # first match wins; the report's groups
    carry: tuple[str, ...] = ()  # source tensor prefixes the export lacks: copied byte for byte
    packed_modules: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    kv_cache: str | None = None
    validated: Mapping[str, Any] = field(default_factory=dict)
    serving: str = ""
    weight_suffix: str = ""  # from the engine: ".weight" when groups name modules, "" for tensors
    path: str = ""  # the file this config was loaded from

    def matches(self, checkpoint_config: Mapping[str, Any]) -> bool:
        """Does a checkpoint's config.json belong to this family?"""
        return all(checkpoint_config.get(key) == value for key, value in self.match.items())

    def expand(self, group: str, checkpoint_config: Mapping[str, Any]) -> list[str]:
        """Every name of a group, with its ranges resolved against a checkpoint's config.json."""
        spec = self.groups[group]
        placeholders = [key for key in spec if key != GROUP_NAME_KEY]
        values = [_values(spec[key], checkpoint_config) for key in placeholders]
        template = spec[GROUP_NAME_KEY]
        return [
            template.format(**dict(zip(placeholders, combination, strict=True)))
            for combination in itertools.product(*values)
        ]

    def members(
        self, recipe: Recipe, scheme: str, checkpoint_config: Mapping[str, Any]
    ) -> list[str]:
        """Every module or tensor a recipe quantizes with one scheme."""
        return [
            name
            for group in recipe.groups(scheme)
            for name in self.expand(group, checkpoint_config)
        ]

    def weight_name(self, member: str) -> str:
        """The tensor that holds the weights of a group member."""
        return member + self.weight_suffix

    def pattern(self, group: str) -> re.Pattern[str]:
        """Matches the names of a group; each placeholder is a named capture."""
        spec = self.groups[group]
        pattern = re.escape(spec[GROUP_NAME_KEY])
        for key, value in spec.items():
            if key == GROUP_NAME_KEY:
                continue
            choices = "|".join(map(re.escape, value)) if isinstance(value, list) else r"\d+"
            pattern = pattern.replace(re.escape("{" + key + "}"), f"(?P<{key}>{choices})")
        return re.compile("^" + pattern + "$")

    def carry_prefixes(self, checkpoint_config: Mapping[str, Any]) -> list[str]:
        """The `carry` prefixes with config.json values filled in."""
        values = {k: v for k, v in checkpoint_config.items() if isinstance(v, (int, str))}
        return [prefix.format(**values) for prefix in self.carry]

    def role(self, tensor: str) -> str:
        """The report group a tensor belongs to."""
        for role, pattern in self.roles:
            if pattern.search(tensor):
                return role
        return UNMATCHED_ROLE


@dataclass(frozen=True)
class GroupFit:
    """How a group of a model config fits one checkpoint."""

    names: int  # how many names the group expands to
    missing: int  # how many of them the checkpoint lacks
    example: str | None = None  # one missing name
    error: str | None = None  # why the group could not be expanded

    @property
    def all_present(self) -> bool:
        """Does the checkpoint have every name of the group?"""
        return not (self.error or self.missing)

    def problem(self, group: str) -> str | None:
        """What is wrong with the group for this checkpoint, or None."""
        if self.error:
            return f"group '{group}': {self.error}"
        if self.missing:
            return (
                f"group '{group}': {self.missing:,} of its {self.names:,} names are not in the "
                f"checkpoint, e.g. {self.example}"
            )
        if not self.names:
            return f"group '{group}' names nothing for this checkpoint"
        return None

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready form."""
        return asdict(self)


def _term(expression: str, checkpoint_config: Mapping[str, Any]) -> int:
    """An integer, a config.json key, or sums and differences of them: 'num_hidden_layers-1'."""
    total, sign = 0, 1
    for part in re.findall(r"[+-]|[A-Za-z_]\w*|\d+", expression.replace(" ", "")):
        if part in "+-":
            sign = 1 if part == "+" else -1
            continue
        if part.isdigit():
            value = int(part)
        elif isinstance(checkpoint_config.get(part), int):
            value = checkpoint_config[part]
        else:
            raise ModelConfigError(f"'{part}' in '{expression}' is not an integer in config.json")
        total += sign * value
        sign = 1
    return total


def _values(spec: Any, checkpoint_config: Mapping[str, Any]) -> list[Any]:
    """The values of one placeholder: a list as written, an integer, or a range 'low..high' (inclusive)."""
    if isinstance(spec, list):
        return spec
    if isinstance(spec, int):
        return [spec]
    low, separator, high = str(spec).partition("..")
    if not separator:
        return [_term(low, checkpoint_config)]
    return list(range(_term(low, checkpoint_config), _term(high, checkpoint_config) + 1))


def group_fit(
    model: Model, checkpoint_config: Mapping[str, Any], tensor_names: Collection[str]
) -> dict[str, GroupFit]:
    """Per group: how many names it expands to for this checkpoint, and how many the checkpoint lacks."""
    fit = {}
    for group in model.groups:
        try:
            members = model.expand(group, checkpoint_config)
        except ModelConfigError as error:
            fit[group] = GroupFit(names=0, missing=0, error=str(error))
            continue
        tensors = [model.weight_name(member) for member in members]
        missing = [tensor for tensor in tensors if tensor not in tensor_names]
        fit[group] = GroupFit(
            names=len(members), missing=len(missing), example=missing[0] if missing else None
        )
    return fit


def source_format(checkpoint_config: Mapping[str, Any]) -> str:
    """bf16, or the quant_method a checkpoint's config.json declares (fp8, mxfp4, ...)."""
    declared = (checkpoint_config.get("quantization_config") or {}).get("quant_method")
    return declared or BF16
