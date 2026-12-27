from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from parameter_validator import ParameterValidator

from ...models import ModelSettings
from ...models.interfaces.protocols.sequence_generation_network_builder import SequenceGenerationNetworkBuilder
from ...training import TrainingSettings
from .evaluation import GenerationEvaluationSettings

if TYPE_CHECKING:
    from .generator import SequenceGenerator


@dataclass(frozen=True, kw_only=True)
class GeneratorSettings:
    """
    Everything needed to train a generator of synthetic sequences, identical for every model.

    Attributes
    ----------
    model : ModelSettings
        Generative model and its parameters, such as ``time_gan`` or ``diffusion_ts``.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device; the model's loss decides what is monitored.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the training sequences; it must be invertible, so samples return to the
        original scale. Min-max scaling to [0, 1] by default, as TimeGAN and Diffusion-TS expect.
    window_length : int | None
        Length of the windows ``fit_series`` cuts from long series; None when only fitting on sequences.
    window_stride : int
        Steps between consecutive windows of ``fit_series``.
    evaluation : GenerationEvaluationSettings
        How ``evaluate`` compares synthetic sequences with real ones.

    Raises
    ------
    ValueError
        If window_length or window_stride is not positive.
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.MIN_MAX))
    window_length: int | None = None
    window_stride: int = 1
    evaluation: GenerationEvaluationSettings = field(default_factory=GenerationEvaluationSettings)

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(window_stride=self.window_stride, window_length=self.window_length)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        ParameterValidator.require_instances(GenerationEvaluationSettings, evaluation=self.evaluation)
        _ = self.build_model()
        if self.window_length is not None and self.window_length <= 0:
            raise ValueError(f"window_length must be positive when set, got {self.window_length}")
        if self.window_stride <= 0:
            raise ValueError(f"window_stride must be positive, got {self.window_stride}")

    def build_model(self) -> SequenceGenerationNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        SequenceGenerationNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_sequence_generation_network_builder()

    def build(self) -> SequenceGenerator:
        """
        Build an unfitted generator.

        Returns
        -------
        SequenceGenerator
            The generator.

        Raises
        ------
        ValueError
            If the scaling strategy mixes channels or is not invertible.
        """
        from .generator import SequenceGenerator

        return SequenceGenerator(self)
