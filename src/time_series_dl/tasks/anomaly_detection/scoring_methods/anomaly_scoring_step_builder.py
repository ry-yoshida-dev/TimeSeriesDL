from abc import ABC, abstractmethod

from deep_learning_loss import PointLossConfig

from ....models import ForecastNetworkBuilder, ReconstructionNetworkBuilder, SequenceShape
from ....models.interfaces.protocols.anomaly_scoring_network_builder import AnomalyScoringNetworkBuilder
from ..scoring_step import AnomalyScoringStep


class AnomalyScoringStepBuilder(ABC):
    """
    Builds the step that trains a model on normal windows and turns it into an anomaly score of every time step.
    """

    @abstractmethod
    def is_supported(
        self, model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
    ) -> bool:
        """
        Check whether a model builds the network this scoring method needs.

        Parameters
        ----------
        model : ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
            The model parameters.

        Returns
        -------
        bool
            True if ``build_step`` accepts the model.
        """

    @abstractmethod
    def compute_sample_length(self, window_length: int) -> int:
        """
        Get the number of steps of each window the network is trained on and scores.

        Parameters
        ----------
        window_length : int
            The window length of the detector settings.

        Returns
        -------
        int
            The sample length.
        """

    @abstractmethod
    def build_step(
        self,
        model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder,
        shape: SequenceShape,
        loss: PointLossConfig,
    ) -> AnomalyScoringStep:
        """
        Build the untrained network of a model and its training and scoring step.

        Parameters
        ----------
        model : ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
            The model parameters.
        shape : SequenceShape
            The window length of the detector settings and the number of channels.
        loss : PointLossConfig
            The point loss of reconstruction and forecast errors; unused by methods that do not measure errors.

        Returns
        -------
        AnomalyScoringStep
            The step.

        Raises
        ------
        TypeError
            If the model does not build the network this scoring needs.
        """
