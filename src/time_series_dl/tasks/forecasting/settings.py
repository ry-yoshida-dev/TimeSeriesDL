from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from parameter_validator import ParameterValidator

from ...models import ForecastNetworkBuilder, ModelSettings
from ...models.components.covariates import CovariateAdapterParameters
from ...models.interfaces.protocols.generative_forecast_network_builder import GenerativeForecastNetworkBuilder
from ...training import TrainingSettings
from .objective_config import ForecastObjectiveConfig
from .objective_method import ForecastObjectiveMethod
from .window_settings import ForecastWindowSettings

if TYPE_CHECKING:
    from .forecaster import Forecaster


@dataclass(frozen=True, kw_only=True)
class ForecasterSettings:
    """
    Everything needed to train a forecaster, identical for every model.

    Attributes
    ----------
    model : ModelSettings
        Network architecture and its parameters, such as ``patch_tst``. Generative models (TimeGrad, CSDI)
        need a ``SampleObjective`` and read no covariates.
    window : ForecastWindowSettings
        Lengths of the past window and of the horizon.
    objective : ForecastObjectiveConfig
        Point, quantile, distributional (Gaussian, Student's t, Laplace, low-rank multivariate Gaussian) or sample
        forecasts and their loss.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    target_channels : tuple[int, ...]
        Indices of the channels to forecast; every channel when empty. The other channels are inputs only.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the training series; it must be invertible, so forecasts can be mapped back.
    is_instance_normalized : bool
        Whether each window is also normalized by its own mean and standard deviation (RevIN). Known and static
        covariates are never normalized by the window; networks that read covariates also receive the mean and the
        log standard deviation of each target channel of the window as static features, so covariate effects in the
        original scale stay expressible.
    covariate_scaling : ScalingMethodConfig
        Per-channel scaling of the known covariates and the numeric static features, fitted on the training
        covariates.
    covariate_adapter : CovariateAdapterParameters
        Generic covariate support of models that do not read covariates natively; unused without covariates and by
        models that build covariate networks themselves (TiDE, Temporal Fusion Transformer, DeepAR).

    Raises
    ------
    ValueError
        If target_channels repeats a channel, or a generative model has no sample objective.
    """

    model: ModelSettings
    window: ForecastWindowSettings
    objective: ForecastObjectiveConfig = field(default_factory=ForecastObjectiveConfig)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    target_channels: tuple[int, ...] = ()
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))
    is_instance_normalized: bool = True
    covariate_scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))
    covariate_adapter: CovariateAdapterParameters = field(default_factory=CovariateAdapterParameters)

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_instance_normalized=self.is_instance_normalized)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(ForecastWindowSettings, window=self.window)
        ParameterValidator.require_instances(ForecastObjectiveConfig, objective=self.objective)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(
            ScalingMethodConfig, scaling=self.scaling, covariate_scaling=self.covariate_scaling
        )
        ParameterValidator.require_instances(CovariateAdapterParameters, covariate_adapter=self.covariate_adapter)
        ParameterValidator.require_instances(tuple, target_channels=self.target_channels)
        ParameterValidator.require_integers(
            **{f"target_channels[{index}]": item for index, item in enumerate(self.target_channels)}
        )
        model: ForecastNetworkBuilder = self.build_model()
        if len(set(self.target_channels)) != len(self.target_channels):
            raise ValueError(f"target_channels must not repeat, got {self.target_channels}")
        if (
            isinstance(model, GenerativeForecastNetworkBuilder)
            and self.objective.method is not ForecastObjectiveMethod.SAMPLE
        ):
            raise ValueError(
                f"{self.model.architecture.value} draws sample paths and needs a sample objective, "
                + f"got {self.objective.method.value}"
            )

    def build_model(self) -> ForecastNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        ForecastNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_forecast_network_builder()

    def build(self) -> Forecaster:
        """
        Build an unfitted forecaster.

        Returns
        -------
        Forecaster
            The forecaster.

        Raises
        ------
        ValueError
            If the scaling of the series is not invertible, or a scaling strategy mixes channels.
        """
        from .forecaster import Forecaster

        return Forecaster(self)
