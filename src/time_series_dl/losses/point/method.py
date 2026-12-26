from enum import Enum

from deep_learning_loss import (
    CharbonnierLoss,
    HuberLoss,
    LogCoshLoss,
    MAELoss,
    MAPELoss,
    MSELoss,
    MSLELoss,
    PinballLoss,
    PointLoss,
    SMAPELoss,
)


class PointLossMethod(Enum):
    """
    Point loss of DeepLearningLoss, written by value in a config section.

    Attributes
    ----------
    MSE
        Mean squared error.
    MAE
        Mean absolute error.
    HUBER
        Huber loss.
    LOG_COSH
        Log-cosh loss.
    CHARBONNIER
        Charbonnier loss.
    MAPE
        Mean absolute percentage error.
    SMAPE
        Symmetric mean absolute percentage error.
    MSLE
        Mean squared logarithmic error.
    PINBALL
        Pinball loss of one quantile level.
    """

    MSE = "mse"
    MAE = "mae"
    HUBER = "huber"
    LOG_COSH = "log_cosh"
    CHARBONNIER = "charbonnier"
    MAPE = "mape"
    SMAPE = "smape"
    MSLE = "msle"
    PINBALL = "pinball"

    @property
    def loss_type(self) -> type[PointLoss]:
        """
        Get the loss class of the method.

        Returns
        -------
        type[PointLoss]
            The DeepLearningLoss class, such as ``HuberLoss``.
        """
        match self:
            case PointLossMethod.MSE:
                return MSELoss
            case PointLossMethod.MAE:
                return MAELoss
            case PointLossMethod.HUBER:
                return HuberLoss
            case PointLossMethod.LOG_COSH:
                return LogCoshLoss
            case PointLossMethod.CHARBONNIER:
                return CharbonnierLoss
            case PointLossMethod.MAPE:
                return MAPELoss
            case PointLossMethod.SMAPE:
                return SMAPELoss
            case PointLossMethod.MSLE:
                return MSLELoss
            case PointLossMethod.PINBALL:
                return PinballLoss
