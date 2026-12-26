"""TS2Vec parameters that pretend to start from published weights, for the representation learning restoring test."""

from dataclasses import dataclass, field, replace
from typing import Self, override

from time_series_dl.models.architectures.convolutional.ts2vec import TS2VecParameters
from time_series_dl.models.architectures.convolutional.ts2vec.pretraining_network import TS2VecPretrainingNetwork
from time_series_dl.models.components.pretrained import HubClient, PretrainedWeights
from time_series_dl.models.interfaces import SequenceShape


@dataclass(frozen=True, kw_only=True)
class PublishedTS2VecParameters(TS2VecParameters):
    """
    TS2Vec whose pretraining builder requests ``weights`` from the Hugging Face Hub, as models with published weights
    do, and then initializes randomly; no pretraining method has published weights yet.

    Attributes
    ----------
    weights : PretrainedWeights
        The weights requested by the builder.
    is_weights_loaded : bool
        Whether builders request ``weights``.
    """

    weights: PretrainedWeights = field(
        default_factory=lambda: PretrainedWeights(repository="AutonLab/MOMENT-1-small", revision="main")
    )
    is_weights_loaded: bool = False

    @property
    def is_pretrained(self) -> bool:
        """
        Check whether the builder requests published weights.

        Returns
        -------
        bool
            True if ``is_weights_loaded``.
        """
        return self.is_weights_loaded

    def without_pretrained_weights(self) -> Self:
        """
        Get the same architecture without published weights.

        Returns
        -------
        Self
            The parameters with ``is_weights_loaded`` False.
        """
        return replace(self, is_weights_loaded=False)

    @override
    def build_pretraining_network(self, shape: SequenceShape) -> TS2VecPretrainingNetwork:
        if self.is_weights_loaded:
            _ = HubClient.download(self.weights)
        return super().build_pretraining_network(shape)
