from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from deep_learning_loss import ClassificationLossConfig
from parameter_validator import ParameterValidator

from ...models import ModelSettings, SummaryNetworkBuilder
from ...training import TrainingSettings

if TYPE_CHECKING:
    from .classifier import SequenceClassifier


@dataclass(frozen=True, kw_only=True)
class ClassifierSettings:
    """
    Everything needed to train a sequence classifier, identical for every model.

    Attributes
    ----------
    model : ModelSettings
        Network architecture and its parameters, such as ``inception_time``.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the training sequences.
    loss : ClassificationLossConfig
        Training loss, such as ``CrossEntropyLoss(label_smoothing=0.1)`` or ``FocalLoss(gamma=2.0)``.
    is_class_balanced : bool
        Whether the loss weights each class by its inverse frequency in the training labels.
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))
    loss: ClassificationLossConfig = field(default_factory=ClassificationLossConfig)
    is_class_balanced: bool = False

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_class_balanced=self.is_class_balanced)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        ParameterValidator.require_instances(ClassificationLossConfig, loss=self.loss)
        _ = self.build_model()

    def build_model(self) -> SummaryNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        SummaryNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_summary_network_builder()

    def build(self) -> SequenceClassifier:
        """
        Build an unfitted classifier.

        Returns
        -------
        SequenceClassifier
            The classifier.

        Raises
        ------
        ValueError
            If the scaling strategy mixes channels.
        """
        from .classifier import SequenceClassifier

        return SequenceClassifier(self)
