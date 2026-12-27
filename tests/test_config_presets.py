from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from time_series_dl.models import ModelArchitecture, ModelSettings, PretrainedEncoderParameters
from time_series_dl.tasks.anomaly_detection import AnomalyDetectorSettings
from time_series_dl.tasks.classification import ClassifierSettings
from time_series_dl.tasks.forecasting import ConformalSettings, ForecasterSettings, ForecastWindowSettings
from time_series_dl.tasks.generation import GeneratorSettings
from time_series_dl.tasks.imputation import ImputerSettings
from time_series_dl.tasks.irregular.classification import IrregularClassifierSettings
from time_series_dl.tasks.irregular.interpolation import IrregularInterpolatorSettings
from time_series_dl.tasks.irregular.regression import IrregularRegressorSettings
from time_series_dl.tasks.regression import RegressorSettings
from time_series_dl.tasks.representation_learning import RepresentationLearnerSettings

CONFIG: Traversable = files("time_series_dl") / "config"


def handler(preset: Traversable) -> DictConfigHandler:
    config = OmegaConf.create({"section": OmegaConf.create(preset.read_text(encoding="utf-8"))})
    assert isinstance(config, DictConfig)
    return DictConfigHandler(config)


def presets(directory: Traversable) -> dict[str, Traversable]:
    found: dict[str, Traversable] = {}
    pending: list[Traversable] = [directory]
    while pending:
        for entry in pending.pop().iterdir():
            if entry.is_dir():
                pending.append(entry)
            elif entry.name.endswith(".yaml"):
                found[entry.name.removesuffix(".yaml")] = entry
    return found


MODEL_PRESETS: dict[str, Traversable] = presets(CONFIG / "models")


def default_parameters(architecture: ModelArchitecture) -> ModelSettings:
    # A pretrained encoder has no default file; its preset names the conventional one.
    if architecture is ModelArchitecture.PRETRAINED_ENCODER:
        return ModelSettings.from_parameters(PretrainedEncoderParameters(checkpoint_path="representation_learner.pt"))
    return ModelSettings(architecture)


def test_every_architecture_has_a_preset_in_its_family() -> None:
    assert set(MODEL_PRESETS) == {architecture.value for architecture in ModelArchitecture}
    for architecture in ModelArchitecture:
        family: str = architecture.parameters_type.__module__.split(".")[3]
        assert (CONFIG / "models" / family / f"{architecture.value}.yaml").is_file()


@pytest.mark.parametrize("name", sorted(MODEL_PRESETS))
def test_model_preset_builds_the_defaults(name: str) -> None:
    settings: ModelSettings = handler(MODEL_PRESETS[name]).build_dataclass(ModelSettings, "section")
    assert settings.architecture.value == name
    assert settings == default_parameters(settings.architecture)


TASK_DEFAULTS: dict[str, object] = {
    "anomaly_detection": AnomalyDetectorSettings(
        model=ModelSettings(ModelArchitecture.ANOMALY_TRANSFORMER), window_length=100
    ),
    "classification": ClassifierSettings(model=ModelSettings(ModelArchitecture.INCEPTION_TIME)),
    "forecasting": ForecasterSettings(
        model=ModelSettings(ModelArchitecture.PATCH_TST), window=ForecastWindowSettings(input_length=336, horizon=96)
    ),
    "forecasting/conformal": ConformalSettings(),
    "generation": GeneratorSettings(model=ModelSettings(ModelArchitecture.TIME_GAN)),
    "imputation": ImputerSettings(model=ModelSettings(ModelArchitecture.SAITS)),
    "irregular/classification": IrregularClassifierSettings(model=ModelSettings(ModelArchitecture.MTAN)),
    "irregular/interpolation": IrregularInterpolatorSettings(model=ModelSettings(ModelArchitecture.LATENT_ODE)),
    "irregular/regression": IrregularRegressorSettings(model=ModelSettings(ModelArchitecture.NEURAL_CDE)),
    "regression": RegressorSettings(model=ModelSettings(ModelArchitecture.RESNET)),
    "representation_learning": RepresentationLearnerSettings(model=ModelSettings(ModelArchitecture.TS2VEC)),
}


def test_every_task_has_a_preset() -> None:
    names: set[str] = set()
    pending: list[tuple[str, Traversable]] = [("", CONFIG / "tasks")]
    while pending:
        prefix, directory = pending.pop()
        for entry in directory.iterdir():
            if entry.is_dir():
                pending.append((f"{prefix}{entry.name}/", entry))
            elif entry.name.endswith(".yaml"):
                names.add(prefix + entry.name.removesuffix(".yaml"))
    assert names == set(TASK_DEFAULTS)


@pytest.mark.parametrize("name", sorted(TASK_DEFAULTS))
def test_task_preset_builds_the_defaults(name: str) -> None:
    expected: object = TASK_DEFAULTS[name]
    settings: object = handler(CONFIG / "tasks" / f"{name}.yaml").build_dataclass(type(expected), "section")
    assert settings == expected
