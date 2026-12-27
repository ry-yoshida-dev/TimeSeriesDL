from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ...models import ForecastNetworkBuilder, ReconstructionNetworkBuilder
from ...models.interfaces.protocols.anomaly_scoring_network_builder import AnomalyScoringNetworkBuilder
from .scoring_method import AnomalyScoringMethod
from .scoring_methods import (
    AnomalyScoringStepBuilder,
    ForecastErrorScoringStepBuilder,
    NativeScoringStepBuilder,
    ReconstructionErrorScoringStepBuilder,
)


@dataclass(frozen=True, eq=False)
class AnomalyScoringConfig:
    """
    An anomaly scoring method and its parameters, as written in a config section.

    Builds from a section such as ``{method: forecast_error, parameters: {horizon: 4}}`` through DataclassInitializer
    or DictConfigHandler. The parameters are validated on construction, and two configs are equal when they have the
    same method and build equal step builders.

    Attributes
    ----------
    method : AnomalyScoringMethod
        The scoring method, written by value.
    parameters : dict[str, object | None]
        Fields of the step builder class; missing fields take their defaults. Automatic scoring takes none.

    Raises
    ------
    ValueError
        If automatic scoring is given parameters, or a parameter is unknown or rejected.
    TypeError
        If a parameter has the wrong type.
    """

    method: AnomalyScoringMethod = AnomalyScoringMethod.AUTOMATIC
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        if self.method is AnomalyScoringMethod.AUTOMATIC:
            if self.parameters:
                raise ValueError(f"automatic scoring takes no parameters, got {sorted(self.parameters)}")
            return
        _ = self._build_chosen()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AnomalyScoringConfig):
            return NotImplemented
        if self.method is AnomalyScoringMethod.AUTOMATIC or other.method is AnomalyScoringMethod.AUTOMATIC:
            return self.method is other.method
        return self._build_chosen() == other._build_chosen()

    @override
    def __hash__(self) -> int:
        return hash(self.method)

    def build(
        self, model: ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
    ) -> AnomalyScoringStepBuilder:
        """
        Build the step builder of a model.

        Parameters
        ----------
        model : ReconstructionNetworkBuilder | ForecastNetworkBuilder | AnomalyScoringNetworkBuilder
            The model parameters, which choose the method of automatic scoring.

        Returns
        -------
        AnomalyScoringStepBuilder
            The step builder, such as ``ForecastErrorScoringStepBuilder``.
        """
        if self.method is not AnomalyScoringMethod.AUTOMATIC:
            return self._build_chosen()
        if isinstance(model, AnomalyScoringNetworkBuilder):
            return NativeScoringStepBuilder()
        if isinstance(model, ReconstructionNetworkBuilder):
            return ReconstructionErrorScoringStepBuilder()
        return ForecastErrorScoringStepBuilder()

    def _build_chosen(self) -> AnomalyScoringStepBuilder:
        step_builder_type: type[AnomalyScoringStepBuilder]
        match self.method:
            case AnomalyScoringMethod.AUTOMATIC:
                raise ValueError("automatic scoring depends on the model.")
            case AnomalyScoringMethod.NATIVE:
                step_builder_type = NativeScoringStepBuilder
            case AnomalyScoringMethod.RECONSTRUCTION_ERROR:
                step_builder_type = ReconstructionErrorScoringStepBuilder
            case AnomalyScoringMethod.FORECAST_ERROR:
                step_builder_type = ForecastErrorScoringStepBuilder
        return DataclassInitializer.build(step_builder_type, self.parameters)
