import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from config_sections import classification_loss_config, objective_config, point_loss_config, scaling_config
from data_scaler import MinMaxScalingParameters, RobustScalingParameters
from deep_learning_loss import FocalLoss, HuberLoss
from sklearn.exceptions import NotFittedError

from time_series_dl import Device, TrainingSettings
from time_series_dl.models import (
    ForecastNetworkBuilder,
    GenerativeForecastNetworkBuilder,
    MLPParameters,
    ModelArchitecture,
    ModelSettings,
    NBEATSBlockKind,
    NBEATSParameters,
    NBEATSStackSettings,
    RNNParameters,
    TCNParameters,
)
from time_series_dl.persistence import Checkpoint, EncodedValue, SettingsCodec, TaskKind
from time_series_dl.tasks.anomaly_detection import AnomalyDetector, AnomalyDetectorSettings
from time_series_dl.tasks.classification import ClassifierSettings, SequenceClassifier
from time_series_dl.tasks.forecasting import (
    Forecaster,
    ForecasterSettings,
    ForecastObjective,
    ForecastWindowSettings,
    PointObjective,
    QuantileObjective,
    SampleObjective,
)
from time_series_dl.tasks.imputation import Imputer, ImputerSettings
from time_series_dl.tasks.regression import RegressorSettings, SequenceRegressor


def test_forecaster_round_trip(tmp_path: Path, fast_training: TrainingSettings, sine_series: np.ndarray) -> None:
    forecaster = ForecasterSettings(
        model=ModelSettings.from_parameters(TCNParameters(channel_sizes=(8, 8))),
        window=ForecastWindowSettings(input_length=24, horizon=6, stride=2),
        objective=objective_config(QuantileObjective((0.1, 0.5, 0.9))),
        target_channels=(2, 0),
        scaling=scaling_config(RobustScalingParameters(lower_percentile=10.0, upper_percentile=90.0)),
        training=fast_training,
    ).build()
    with pytest.raises(NotFittedError):
        forecaster.save(tmp_path / "unfitted.pt")
    _ = forecaster.fit(sine_series)
    path = tmp_path / "forecaster.pt"
    forecaster.save(path)
    loaded = Forecaster.load(path)
    assert loaded.settings == forecaster.settings
    assert loaded.history == forecaster.history
    assert loaded.target_channels == (2, 0)
    expected = forecaster.forecast(sine_series)
    actual = loaded.forecast(sine_series)
    np.testing.assert_allclose(actual.point, expected.point)
    np.testing.assert_allclose(actual.quantiles, expected.quantiles)
    assert loaded.evaluate(sine_series).mae == pytest.approx(forecaster.evaluate(sine_series).mae)


# A pretrained encoder needs a representation learner's file, and CycleNet needs its phase covariate; their round
# trips are tested with the representation learner and in test_model_cycle_net.py.
FORECASTING_ARCHITECTURES: list[ModelArchitecture] = [
    architecture
    for architecture in ModelArchitecture
    if architecture not in (ModelArchitecture.PRETRAINED_ENCODER, ModelArchitecture.CYCLE_NET)
    and issubclass(architecture.parameters_type, ForecastNetworkBuilder)
]


# The defaults are the published sizes, up to 500 million weights, whose training exhausts the memory of a CI runner.
SMALL_FOUNDATION_MODELS: dict[ModelArchitecture, dict[str, object | None]] = {
    architecture: {"model_size": 32, "num_heads": 2, "feedforward_size": 64, **sizes}
    for architecture, sizes in (
        (ModelArchitecture.CHRONOS_BOLT, {"key_value_size": 16, "num_encoder_layers": 2, "num_decoder_layers": 2}),
        (ModelArchitecture.CHRONOS, {"key_value_size": 16, "num_encoder_layers": 2, "num_decoder_layers": 2}),
        (ModelArchitecture.TIMES_FM, {"head_size": 16, "num_layers": 2}),
        (ModelArchitecture.MOMENT, {"key_value_size": 16, "num_layers": 2}),
        (ModelArchitecture.TIMER, {"num_layers": 2}),
    )
}
# Timer reads whole patches of 96 steps.
INPUT_LENGTHS: dict[ModelArchitecture, int] = {ModelArchitecture.TIMER: 96}


@pytest.mark.parametrize("architecture", FORECASTING_ARCHITECTURES, ids=str)
def test_forecaster_round_trip_of_every_model(
    tmp_path: Path, fast_training: TrainingSettings, sine_series: np.ndarray, architecture: ModelArchitecture
) -> None:
    model: ForecastNetworkBuilder = ModelSettings(
        architecture=architecture, parameters=SMALL_FOUNDATION_MODELS.get(architecture, {})
    ).build_forecast_network_builder()
    # Generative models draw sample paths; their draws are seeded by the training settings, so they repeat.
    objective: ForecastObjective = (
        SampleObjective(num_samples=4)
        if isinstance(model, GenerativeForecastNetworkBuilder)
        else PointObjective(loss=point_loss_config(HuberLoss(delta=0.5)))
    )
    forecaster = ForecasterSettings(
        model=ModelSettings.from_parameters(model),
        window=ForecastWindowSettings(input_length=INPUT_LENGTHS.get(architecture, 48), horizon=8, stride=8),
        objective=objective_config(objective),
        training=replace(fast_training, max_epochs=1),
    ).build()
    _ = forecaster.fit(sine_series)
    path = tmp_path / f"{architecture.value}.pt"
    forecaster.save(path)
    loaded = Forecaster.load(path)
    # Informer samples keys at random in every forward pass.
    _ = torch.manual_seed(0)
    expected = forecaster.forecast(sine_series).point
    _ = torch.manual_seed(0)
    np.testing.assert_allclose(loaded.forecast(sine_series).point, expected, rtol=1e-5, atol=1e-6)


def test_classifier_round_trip_keeps_string_classes(tmp_path: Path, fast_training: TrainingSettings) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 16, 2))
    y = rng.choice(np.array(["cat", "dog", "eel"]), size=30)
    classifier = ClassifierSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(8,))),
        training=fast_training,
        loss=classification_loss_config(FocalLoss(gamma=1.5)),
        is_class_balanced=True,
    ).build()
    _ = classifier.fit(X, y)
    path = tmp_path / "classifier.pt"
    classifier.save(path)
    loaded = SequenceClassifier.load(path)
    assert loaded.settings == classifier.settings
    assert loaded.classes.tolist() == ["cat", "dog", "eel"]
    assert loaded.classes.dtype == classifier.classes.dtype
    assert not loaded.classes.flags.writeable
    np.testing.assert_allclose(loaded.predict_proba(X).values, classifier.predict_proba(X).values)
    assert loaded.predict(X).tolist() == classifier.predict(X).tolist()


def test_classifier_round_trip_keeps_integer_classes(tmp_path: Path, fast_training: TrainingSettings) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 8, 1))
    y = rng.choice(np.array([3, 7], dtype=np.int32), size=20)
    classifier = ClassifierSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(4,))), training=fast_training
    ).build()
    _ = classifier.fit(X, y)
    path = tmp_path / "classifier.pt"
    classifier.save(path)
    loaded = SequenceClassifier.load(path)
    assert loaded.classes.dtype == np.int32
    assert loaded.predict(X).tolist() == classifier.predict(X).tolist()


def test_regressor_round_trip(tmp_path: Path, fast_training: TrainingSettings) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 12, 2))
    y = np.stack([X.mean(axis=(1, 2)), X.std(axis=(1, 2))], axis=1)
    regressor = RegressorSettings(
        model=ModelSettings.from_parameters(RNNParameters(hidden_size=8)),
        training=fast_training,
        loss=point_loss_config(HuberLoss(delta=0.5)),
        target_scaling=scaling_config(MinMaxScalingParameters(minimum=-1.0, maximum=1.0)),
    ).build()
    _ = regressor.fit(X, y)
    path = tmp_path / "regressor.pt"
    regressor.save(path)
    loaded = SequenceRegressor.load(path)
    assert loaded.settings == regressor.settings
    np.testing.assert_allclose(loaded.predict(X), regressor.predict(X))
    assert loaded.predict(X).shape == (30, 2)


def test_imputer_round_trip(tmp_path: Path, fast_training: TrainingSettings) -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 16, 2))
    X[rng.random(X.shape) < 0.1] = np.nan
    imputer = ImputerSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(8,))), training=fast_training, mask_ratio=0.3
    ).build()
    _ = imputer.fit(X)
    path = tmp_path / "imputer.pt"
    imputer.save(path)
    loaded = Imputer.load(path)
    assert loaded.settings == imputer.settings
    np.testing.assert_allclose(loaded.impute(X), imputer.impute(X))


def test_anomaly_detector_round_trip(tmp_path: Path, fast_training: TrainingSettings, sine_series: np.ndarray) -> None:
    detector = AnomalyDetectorSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(8,))),
        window_length=16,
        training_stride=4,
        training=fast_training,
    ).build()
    _ = detector.fit(sine_series)
    path = tmp_path / "detector.pt"
    detector.save(path)
    loaded = AnomalyDetector.load(path)
    assert loaded.threshold == detector.threshold
    np.testing.assert_allclose(loaded.score(sine_series), detector.score(sine_series))
    assert loaded.detect(sine_series).tolist() == detector.detect(sine_series).tolist()


def test_load_overrides_device(tmp_path: Path, fast_training: TrainingSettings, sine_series: np.ndarray) -> None:
    detector = AnomalyDetectorSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(4,))),
        window_length=16,
        training_stride=8,
        training=fast_training,
    ).build()
    _ = detector.fit(sine_series)
    path = tmp_path / "detector.pt"
    detector.save(path)
    checkpoint = Checkpoint.load(path, TaskKind.ANOMALY_DETECTION)
    cuda_training = replace(fast_training, device=Device.CUDA)
    cuda_settings = SettingsCodec.encode(replace(detector.settings, training=cuda_training))
    replace(checkpoint, settings=cuda_settings).save(path)
    loaded = AnomalyDetector.load(path, device=Device.CPU)
    assert loaded.settings.training.device == Device.CPU
    np.testing.assert_allclose(loaded.score(sine_series), detector.score(sine_series))


def test_load_rejects_checkpoint_of_another_task(
    tmp_path: Path, fast_training: TrainingSettings, sine_series: np.ndarray
) -> None:
    detector = AnomalyDetectorSettings(
        model=ModelSettings.from_parameters(MLPParameters(hidden_sizes=(4,))),
        window_length=16,
        training_stride=8,
        training=fast_training,
    ).build()
    _ = detector.fit(sine_series)
    path = tmp_path / "detector.pt"
    detector.save(path)
    with pytest.raises(ValueError, match="'anomaly_detection' task, not 'imputation'"):
        _ = Imputer.load(path)


def test_load_rejects_pickled_objects(tmp_path: Path) -> None:
    path = tmp_path / "pickled.pt"
    torch.save({"format_version": 1, "task": "imputation", "settings": ForecastWindowSettings(4, 2)}, path)
    with pytest.raises(pickle.UnpicklingError):
        _ = Imputer.load(path)


def test_load_rejects_unsupported_format_version(tmp_path: Path) -> None:
    path = tmp_path / "future.pt"
    torch.save({"format_version": 999, "task": "imputation"}, path)
    with pytest.raises(ValueError, match="format version 999"):
        _ = Imputer.load(path)


def test_settings_codec_keeps_nested_configs() -> None:
    settings = ForecasterSettings(
        model=ModelSettings.from_parameters(
            NBEATSParameters(
                stacks=(
                    NBEATSStackSettings(kind=NBEATSBlockKind.TREND, num_blocks=2),
                    NBEATSStackSettings(kind=NBEATSBlockKind.GENERIC),
                )
            )
        ),
        window=ForecastWindowSettings(input_length=12, horizon=3),
        objective=objective_config(PointObjective(loss=point_loss_config(HuberLoss(delta=0.3)))),
        target_channels=(1,),
        training=TrainingSettings(early_stopping_patience=None, device=Device.CPU),
    )
    encoded = SettingsCodec.encode(settings)
    assert SettingsCodec.decode(ForecasterSettings, encoded) == settings


def test_settings_codec_rejects_unknown_fields_and_values() -> None:
    @dataclass(frozen=True)
    class Unsupported:
        value: int = 0

    with pytest.raises(TypeError, match="cannot be saved"):
        _ = SettingsCodec.encode(object())
    assert SettingsCodec.encode(Unsupported(1)) == {"value": 1}
    forged: EncodedValue = {"input_length": 4, "horizon": 2, "unknown": 1}
    with pytest.raises(ValueError, match="unknown"):
        _ = SettingsCodec.decode(ForecastWindowSettings, forged)
    with pytest.raises(ValueError, match="expected a mapping"):
        _ = SettingsCodec.decode(ForecastWindowSettings, [4, 2])
