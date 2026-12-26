from enum import Enum

from deep_learning_loss import (
    ClassificationLoss,
    CrossEntropyLoss,
    FocalLoss,
    GeneralizedCrossEntropyLoss,
    MulticlassHingeLoss,
    Poly1Loss,
)


class ClassificationLossMethod(Enum):
    """
    Multi-class classification loss of DeepLearningLoss, written by value in a config section.

    Attributes
    ----------
    CROSS_ENTROPY
        Cross-entropy with optional label smoothing.
    FOCAL
        Focal loss, which down-weights well-classified samples.
    GENERALIZED_CROSS_ENTROPY
        Generalized cross-entropy, robust to noisy labels.
    MULTICLASS_HINGE
        Multi-class hinge loss.
    POLY1
        Poly-1 loss.
    """

    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"
    GENERALIZED_CROSS_ENTROPY = "generalized_cross_entropy"
    MULTICLASS_HINGE = "multiclass_hinge"
    POLY1 = "poly1"

    @property
    def loss_type(self) -> type[ClassificationLoss]:
        """
        Get the loss class of the method.

        Returns
        -------
        type[ClassificationLoss]
            The DeepLearningLoss class, such as ``FocalLoss``.
        """
        match self:
            case ClassificationLossMethod.CROSS_ENTROPY:
                return CrossEntropyLoss
            case ClassificationLossMethod.FOCAL:
                return FocalLoss
            case ClassificationLossMethod.GENERALIZED_CROSS_ENTROPY:
                return GeneralizedCrossEntropyLoss
            case ClassificationLossMethod.MULTICLASS_HINGE:
                return MulticlassHingeLoss
            case ClassificationLossMethod.POLY1:
                return Poly1Loss
