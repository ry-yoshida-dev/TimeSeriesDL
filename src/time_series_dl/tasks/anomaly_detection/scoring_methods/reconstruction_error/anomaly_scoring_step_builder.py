from dataclasses import dataclass
from typing import override

from deep_learning_loss import PointLossConfig

from .....models import ForecastNetworkBuilder, ReconstructionNetworkBuilder, SequenceShape
from .....models.interfaces.protocols.anomaly_scoring_network_builder import AnomalyScoringNetworkBuilder
from ...scoring_step import AnomalyScoringStep
from ..anomaly_scoring_step_builder import AnomalyScoringStepBuilder
from .anomaly_scoring_network import ReconstructionErrorScoringNetwork


@dataclass(frozen=True, kw_only=True)
class ReconstructionErrorScoringStepBuilder(AnomalyScoringStepBuilder):
    """
    Builds a step that trains a reconstruction network on normal windows and scores each step by its reconstruction
    loss, averaged over channels and over every window that contains the step.
    """

    @override
    def is_supported(
        self, model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
    ) -> bool:
        return isinstance(model, ReconstructionNetworkBuilder)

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
        if not isinstance(model, ReconstructionNetworkBuilder):
            raise TypeError(f"{type(model).__name__} does not build a reconstruction network.")
        network = model.build_reconstruction_network(shape)
        return AnomalyScoringStep(network=ReconstructionErrorScoringNetwork(network, loss), model_network=network)
