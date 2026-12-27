"""Config sections of built objects, so tests can describe settings with the typed classes."""

from data_scaler import ScalingMethodConfig, ScalingParameters
from deep_learning_loss import (
    ClassificationLoss,
    ClassificationLossConfig,
    ClassificationLossMethod,
    PointLoss,
    PointLossConfig,
    PointLossMethod,
)

from time_series_dl.models.components.masked_modeling import MaskingConfig, MaskingMethod, MaskSampler
from time_series_dl.persistence import EncodedValue, SettingsCodec
from time_series_dl.tasks.anomaly_detection import (
    AnomalyScoringConfig,
    AnomalyScoringMethod,
    AnomalyScoringStepBuilder,
    ForecastErrorScoringStepBuilder,
    NativeScoringStepBuilder,
    ReconstructionErrorScoringStepBuilder,
)
from time_series_dl.tasks.forecasting import ForecastObjective, ForecastObjectiveConfig, ForecastObjectiveMethod


def fields_of(value: object) -> dict[str, object | None]:
    encoded: EncodedValue = SettingsCodec.encode(value)
    assert isinstance(encoded, dict)
    return dict(encoded)


def objective_config(objective: ForecastObjective) -> ForecastObjectiveConfig:
    method = next(method for method in ForecastObjectiveMethod if method.objective_type is type(objective))
    return ForecastObjectiveConfig(method, fields_of(objective))


def point_loss_config(loss: PointLoss) -> PointLossConfig:
    method = next(method for method in PointLossMethod if PointLoss.type_of(method) is type(loss))
    return PointLossConfig(method, fields_of(loss))


def classification_loss_config(loss: ClassificationLoss) -> ClassificationLossConfig:
    method = next(method for method in ClassificationLossMethod if ClassificationLoss.type_of(method) is type(loss))
    return ClassificationLossConfig(method, fields_of(loss))


def scaling_config(scaling: ScalingParameters) -> ScalingMethodConfig:
    return ScalingMethodConfig(scaling.method, fields_of(scaling))


def masking_config(mask_sampler: MaskSampler) -> MaskingConfig:
    method = next(method for method in MaskingMethod if method.mask_sampler_type is type(mask_sampler))
    return MaskingConfig(method, fields_of(mask_sampler))


def scoring_config(step_builder: AnomalyScoringStepBuilder) -> AnomalyScoringConfig:
    methods: dict[type[AnomalyScoringStepBuilder], AnomalyScoringMethod] = {
        NativeScoringStepBuilder: AnomalyScoringMethod.NATIVE,
        ReconstructionErrorScoringStepBuilder: AnomalyScoringMethod.RECONSTRUCTION_ERROR,
        ForecastErrorScoringStepBuilder: AnomalyScoringMethod.FORECAST_ERROR,
    }
    return AnomalyScoringConfig(methods[type(step_builder)], fields_of(step_builder))
