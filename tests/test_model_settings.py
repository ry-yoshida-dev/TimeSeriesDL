import pytest

from time_series_dl.models import (
    Activation,
    EncodedNetworkBuilder,
    MiniRocketParameters,
    ModelArchitecture,
    ModelSettings,
    MTANParameters,
    NBEATSBlockKind,
    NBEATSParameters,
    NBEATSStackSettings,
    PatchTSTParameters,
    PretrainedEncoderParameters,
    SAITSParameters,
    TCNParameters,
    TemporalPooling,
    TimeGANParameters,
    TS2VecParameters,
    USADParameters,
)


def test_nested_values_are_converted() -> None:
    settings = ModelSettings(
        architecture=ModelArchitecture.N_BEATS,
        parameters={"stacks": [{"kind": "trend", "num_blocks": 3}, {"kind": "seasonality"}]},
    )
    assert settings.build() == NBEATSParameters(
        stacks=(
            NBEATSStackSettings(kind=NBEATSBlockKind.TREND, num_blocks=3),
            NBEATSStackSettings(kind=NBEATSBlockKind.SEASONALITY),
        )
    )
    tcn = ModelSettings(
        architecture=ModelArchitecture.TCN,
        parameters={"channel_sizes": [8, 8], "dropout": 0.0, "head": {"pooling": "mean"}},
    ).build()
    assert tcn == TCNParameters(
        channel_sizes=(8, 8), dropout=0.0, head=EncodedNetworkBuilder(pooling=TemporalPooling.MEAN)
    )


def test_missing_parameters_keep_defaults() -> None:
    settings = ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"activation": "relu"})
    assert settings.build() == PatchTSTParameters(activation=Activation.RELU)
    assert ModelSettings(architecture=ModelArchitecture.PATCH_TST).build() == PatchTSTParameters()


def test_task_models_follow_supported_tasks() -> None:
    patch_tst = ModelSettings(architecture=ModelArchitecture.PATCH_TST)
    assert isinstance(patch_tst.build_summary_network_builder(), PatchTSTParameters)
    assert isinstance(patch_tst.build_reconstruction_network_builder(), PatchTSTParameters)
    n_beats = ModelSettings(architecture=ModelArchitecture.N_BEATS)
    assert isinstance(n_beats.build_forecast_network_builder(), NBEATSParameters)
    with pytest.raises(ValueError, match="classification"):
        n_beats.build_summary_network_builder()
    with pytest.raises(ValueError, match="imputation"):
        n_beats.build_reconstruction_network_builder()
    mini_rocket = ModelSettings(architecture=ModelArchitecture.MINI_ROCKET)
    assert isinstance(mini_rocket.build_summary_network_builder(), MiniRocketParameters)
    with pytest.raises(ValueError, match="forecasting"):
        mini_rocket.build_forecast_network_builder()
    saits = ModelSettings(architecture=ModelArchitecture.SAITS)
    assert isinstance(saits.build_imputation_network_builder(), SAITSParameters)
    with pytest.raises(ValueError, match="anomaly detection"):
        saits.build_reconstruction_network_builder()
    with pytest.raises(ValueError, match="imputation"):
        mini_rocket.build_imputation_network_builder()
    assert isinstance(
        ModelSettings(architecture=ModelArchitecture.TS2VEC).build_pretraining_network_builder(), TS2VecParameters
    )
    with pytest.raises(ValueError, match="pretraining"):
        mini_rocket.build_pretraining_network_builder()
    usad = ModelSettings(architecture=ModelArchitecture.USAD).build_anomaly_detection_network_builder()
    assert isinstance(usad, USADParameters)
    assert isinstance(n_beats.build_anomaly_detection_network_builder(), NBEATSParameters)
    with pytest.raises(ValueError, match="anomaly detection"):
        mini_rocket.build_anomaly_detection_network_builder()
    mtan = ModelSettings(architecture=ModelArchitecture.MTAN)
    assert isinstance(mtan.build_irregular_summary_network_builder(), MTANParameters)
    assert isinstance(mtan.build_irregular_interpolation_network_builder(), MTANParameters)
    with pytest.raises(ValueError, match="irregular interpolation"):
        ModelSettings(architecture=ModelArchitecture.NEURAL_CDE).build_irregular_interpolation_network_builder()
    with pytest.raises(ValueError, match="irregular classification"):
        patch_tst.build_irregular_summary_network_builder()
    time_gan = ModelSettings(architecture=ModelArchitecture.TIME_GAN).build_sequence_generation_network_builder()
    assert isinstance(time_gan, TimeGANParameters)
    with pytest.raises(ValueError, match="generation"):
        patch_tst.build_sequence_generation_network_builder()
    assert isinstance(patch_tst.build_imputation_network_builder(), PatchTSTParameters)


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"patch_size": 16})
    with pytest.raises(TypeError, match="patch_length"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"patch_length": "16"})
    with pytest.raises(TypeError, match="patch_length"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"patch_length": True})
    with pytest.raises(ValueError, match="swish"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"activation": "swish"})
    with pytest.raises(ValueError, match="num_heads"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"num_heads": 3})
    with pytest.raises(TypeError, match="channel_sizes"):
        ModelSettings(architecture=ModelArchitecture.TCN, parameters={"channel_sizes": "64"})
    with pytest.raises(TypeError, match="dropout"):
        ModelSettings(architecture=ModelArchitecture.PATCH_TST, parameters={"dropout": 0})


@pytest.mark.parametrize("architecture", list(ModelArchitecture), ids=lambda architecture: architecture.value)
def test_settings_describe_built_parameters(architecture: ModelArchitecture) -> None:
    settings = (
        ModelSettings.from_parameters(PretrainedEncoderParameters(checkpoint_path="encoder.pt"))
        if architecture is ModelArchitecture.PRETRAINED_ENCODER
        else ModelSettings(architecture)
    )
    described = ModelSettings.from_parameters(settings.build())
    assert described.architecture is architecture
    assert described == settings
    assert hash(described) == hash(settings)


def test_settings_reject_parameters_of_no_architecture() -> None:
    with pytest.raises(TypeError, match="not the parameters class"):
        _ = ModelSettings.from_parameters(ModelSettings(ModelArchitecture.MLP))
