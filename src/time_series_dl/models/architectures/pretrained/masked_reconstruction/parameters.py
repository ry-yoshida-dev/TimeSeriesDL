from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ....components.masked_modeling import MaskingConfig
from ....components.temporal import TemporalPooling
from ....interfaces import SequenceShape
from ....settings.architecture import ModelArchitecture
from ....settings.model import ModelSettings
from .pretraining_network import MaskedReconstructionPretrainingNetwork


@dataclass(frozen=True, kw_only=True)
class MaskedReconstructionParameters:
    """
    Masked-value reconstruction pretraining (Zerveas et al., KDD 2021; Nie et al., ICLR 2023) around the encoder of
    any model.

    The defaults are those of TST: its encoder and geometric masks hiding 15% of the values of each channel in
    segments of mean length 3. A ``patch`` masking gives the masking of the self-supervised PatchTST (40% of the
    non-overlapping patches of 12 steps).

    Attributes
    ----------
    encoder : ModelSettings
        The model whose encoder is pretrained, such as ``tst``.
    masking : MaskingConfig
        The random masks of hidden values.
    pooling : TemporalPooling
        Reduction of the features to the instance-level representation; flattening, as the output layers of TST.
    """

    encoder: ModelSettings = field(default_factory=lambda: ModelSettings(ModelArchitecture.TST))
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    pooling: TemporalPooling = TemporalPooling.FLATTEN

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ModelSettings, encoder=self.encoder)
        ParameterValidator.require_instances(MaskingConfig, masking=self.masking)
        ParameterValidator.require_instances(TemporalPooling, pooling=self.pooling)

    def build_pretraining_network(self, shape: SequenceShape) -> MaskedReconstructionPretrainingNetwork:
        """
        Build an untrained pretraining network.

        Parameters
        ----------
        shape : SequenceShape
            The dimensions of the unlabeled sequences.

        Returns
        -------
        MaskedReconstructionPretrainingNetwork
            The network.
        """
        return MaskedReconstructionPretrainingNetwork(
            self.encoder.build_sequence_encoder_builder().build_encoder(shape.length, shape.channels),
            shape,
            self.masking.build(),
            self.pooling,
        )
