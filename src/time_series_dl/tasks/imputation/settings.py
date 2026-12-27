from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from deep_learning_loss import PointLossConfig
from parameter_validator import ParameterValidator

from ...models import ModelSettings, ReconstructionNetworkBuilder
from ...models.interfaces.protocols.masked_reconstruction_network_builder import MaskedReconstructionNetworkBuilder
from ...training import TrainingSettings

if TYPE_CHECKING:
    from .imputer import Imputer


@dataclass(frozen=True, kw_only=True)
class ImputerSettings:
    """
    Everything needed to train an imputer, identical for every model.

    The network learns to reconstruct observed values that are hidden at random during training, as in the
    imputation benchmark of Time-Series-Library and the masked imputation task of SAITS. Models that build a masked
    reconstruction network (SAITS, BRITS, GRU-D) also read the observed mask and add their own training loss.

    Attributes
    ----------
    model : ModelSettings
        Network architecture and its parameters, such as ``times_net`` or ``saits``; a model that
        builds both networks is used through its masked reconstruction network.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    mask_ratio : float
        Fraction of the observed values hidden in each training batch; validation hides a fixed random set.
    loss : PointLossConfig
        Loss on the scaled hidden values: weighted by the network's ``hidden_value_loss_weight`` while training, and
        alone for validation.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the observed training values; it must be invertible. Missing values are
        allowed whatever its ``is_nan_allowed``.

    Raises
    ------
    ValueError
        If mask_ratio is not in (0, 1).
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    mask_ratio: float = 0.25
    loss: PointLossConfig = field(default_factory=PointLossConfig)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(mask_ratio=self.mask_ratio)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(PointLossConfig, loss=self.loss)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        _ = self.build_model()
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {self.mask_ratio}")

    def build_model(self) -> ReconstructionNetworkBuilder | MaskedReconstructionNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        ReconstructionNetworkBuilder | MaskedReconstructionNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_imputation_network_builder()

    def build(self) -> Imputer:
        """
        Build an unfitted imputer.

        Returns
        -------
        Imputer
            The imputer.

        Raises
        ------
        ValueError
            If the scaling strategy is not invertible or mixes channels.
        """
        from .imputer import Imputer

        return Imputer(self)
