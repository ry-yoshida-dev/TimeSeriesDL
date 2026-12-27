from dataclasses import dataclass
from typing import override

from deep_learning_loss import PointLossConfig

from .....models import ForecastNetworkBuilder, ReconstructionNetworkBuilder, SequenceShape
from .....models.interfaces.protocols.anomaly_scoring_network_builder import AnomalyScoringNetworkBuilder
from ...scoring_step import AnomalyScoringStep
from ..anomaly_scoring_step_builder import AnomalyScoringStepBuilder


@dataclass(frozen=True, kw_only=True)
class NativeScoringStepBuilder(AnomalyScoringStepBuilder):
    """
    Builds a step that trains the model's anomaly scoring network with its own objective and scores each step by its own
    anomaly score, averaged over every window that contains the step, such as the association-based criterion of the
    Anomaly Transformer.
    """

    @override
    def is_supported(
        self, model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
    ) -> bool:
        return isinstance(model, AnomalyScoringNetworkBuilder)

    @override
    def compute_sample_length(self, window_length: int) -> int:
        return window_length

    @override
    def build_step(
        self,
        model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder,
        shape: SequenceShape,
        loss: PointLossConfig,
    ) -> AnomalyScoringStep:
        if not isinstance(model, AnomalyScoringNetworkBuilder):
            raise TypeError(f"{type(model).__name__} does not build an anomaly scoring network.")
        network = model.build_anomaly_scoring_network(shape)
        return AnomalyScoringStep(network=network, model_network=network)
