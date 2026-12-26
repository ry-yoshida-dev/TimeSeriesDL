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

from time_series_dl.models.components.masked_modeling import Masking, MaskingConfig, MaskingMethod
from time_series_dl.persistence import EncodedValue, SettingsCodec
from time_series_dl.tasks.anomaly_detection import (
    AnomalyScoring,
    AnomalyScoringConfig,
    AnomalyScoringMethod,
    ForecastErrorScoring,
    NativeScoring,
    ReconstructionErrorScoring,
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


def masking_config(masking: Masking) -> MaskingConfig:
    method = next(method for method in MaskingMethod if method.masking_type is type(masking))
    return MaskingConfig(method, fields_of(masking))


def scoring_config(scoring: AnomalyScoring) -> AnomalyScoringConfig:
    methods: dict[type[AnomalyScoring], AnomalyScoringMethod] = {
        NativeScoring: AnomalyScoringMethod.NATIVE,
        ReconstructionErrorScoring: AnomalyScoringMethod.RECONSTRUCTION_ERROR,
        ForecastErrorScoring: AnomalyScoringMethod.FORECAST_ERROR,
    }
    return AnomalyScoringConfig(methods[type(scoring)], fields_of(scoring))
