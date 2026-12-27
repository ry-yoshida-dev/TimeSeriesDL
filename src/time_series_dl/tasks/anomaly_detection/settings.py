from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from deep_learning_loss import PointLossConfig
from parameter_validator import ParameterValidator

from ...models import ForecastNetworkBuilder, ModelSettings, ReconstructionNetworkBuilder
from ...models.interfaces.protocols.anomaly_scoring_network_builder import AnomalyScoringNetworkBuilder
from ...training import TrainingSettings
from .scoring_config import AnomalyScoringConfig
from .scoring_methods import AnomalyScoringStepBuilder

if TYPE_CHECKING:
    from .detector import AnomalyDetector


@dataclass(frozen=True, kw_only=True)
class AnomalyDetectorSettings:
    """
    Everything needed to train an anomaly detector on normal behavior, identical for every model.

    Attributes
    ----------
    model : ModelSettings
        The network architecture: a reconstruction model such as ``rnn`` (an LSTM autoencoder), any forecasting
        model, or an anomaly detection model with its own objective and score, such as ``anomaly_transformer``.
    window_length : int
        Number of time steps each window holds; for forecast-error scoring, the past steps each forecast reads.
    training_stride : int
        Steps between consecutive training windows; scoring always uses every window.
    threshold_quantile : float
        Quantile of the training scores above which a time step is anomalous.
    scoring : AnomalyScoringConfig
        How the model is trained and scores steps; automatic scoring picks the model's own score if it builds an
        anomaly scoring network, otherwise its reconstruction error, otherwise its one-step-ahead forecast error.
    loss : PointLossConfig
        Loss of each scaled value for reconstruction- and forecast-error scoring, used both for training and for the
        anomaly scores; models with their own objective ignore it.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the training series.

    Raises
    ------
    ValueError
        If a length is not positive or threshold_quantile is not in (0, 1].
    TypeError
        If the model does not build the network the scoring needs.
    """

    model: ModelSettings
    window_length: int
    training_stride: int = 1
    threshold_quantile: float = 0.99
    scoring: AnomalyScoringConfig = field(default_factory=AnomalyScoringConfig)
    loss: PointLossConfig = field(default_factory=PointLossConfig)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(window_length=self.window_length, training_stride=self.training_stride)
        ParameterValidator.require_real_numbers(threshold_quantile=self.threshold_quantile)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(AnomalyScoringConfig, scoring=self.scoring)
        ParameterValidator.require_instances(PointLossConfig, loss=self.loss)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        if self.window_length <= 0:
            raise ValueError(f"window_length must be positive, got {self.window_length}")
        if self.training_stride <= 0:
            raise ValueError(f"training_stride must be positive, got {self.training_stride}")
        if not 0.0 < self.threshold_quantile <= 1.0:
            raise ValueError(f"threshold_quantile must be in (0, 1], got {self.threshold_quantile}")
        model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder = self.build_model()
        step_builder: AnomalyScoringStepBuilder = self.scoring.build(model)
        if not step_builder.is_supported(model):
            raise TypeError(f"{self.model.architecture.value} does not support {type(step_builder).__name__}.")

    def build_model(self) -> ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture supports no anomaly scoring.
        """
        return self.model.build_anomaly_detection_network_builder()

    def build_scoring_step_builder(self) -> AnomalyScoringStepBuilder:
        """
        Build the step builder of the scoring method in use.

        Returns
        -------
        AnomalyScoringStepBuilder
            The builder of the configured method, or the one automatic scoring chooses for the model.
        """
        return self.scoring.build(self.build_model())

    def build(self) -> AnomalyDetector:
        """
        Build an unfitted anomaly detector.

        Returns
        -------
        AnomalyDetector
            The detector.

        Raises
        ------
        ValueError
            If the scaling strategy mixes channels.
        """
        from .detector import AnomalyDetector

        return AnomalyDetector(self)
