from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ...models import ForecastingModel, ReconstructionModel
from ...models.interfaces.protocols.anomaly_scoring import AnomalyScoringModel
from .scoring_method import AnomalyScoringMethod
from .scoring_methods import AnomalyScoring, ForecastErrorScoring, NativeScoring, ReconstructionErrorScoring


@dataclass(frozen=True, eq=False)
class AnomalyScoringConfig:
    """
    An anomaly scoring method and its parameters, as written in a config section.

    Builds from a section such as ``{method: forecast_error, parameters: {horizon: 4}}`` through DataclassInitializer
    or DictConfigHandler. The parameters are validated on construction, and two configs are equal when they have the
    same method and build equal scorings.

    Attributes
    ----------
    method : AnomalyScoringMethod
        The scoring method, written by value.
    parameters : dict[str, object | None]
        Fields of the scoring class; missing fields take their defaults. Automatic scoring takes none.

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

    def build(self, model: ReconstructionModel | ForecastingModel | AnomalyScoringModel) -> AnomalyScoring:
        """
        Build the scoring of a model.

        Parameters
        ----------
        model : ReconstructionModel | ForecastingModel | AnomalyScoringModel
            The model parameters, which choose the scoring of automatic scoring.

        Returns
        -------
        AnomalyScoring
            The scoring, such as ``ForecastErrorScoring``.
        """
        if self.method is not AnomalyScoringMethod.AUTOMATIC:
            return self._build_chosen()
        if isinstance(model, AnomalyScoringModel):
            return NativeScoring()
        if isinstance(model, ReconstructionModel):
            return ReconstructionErrorScoring()
        return ForecastErrorScoring()

    def _build_chosen(self) -> AnomalyScoring:
        scoring_type: type[AnomalyScoring]
        match self.method:
            case AnomalyScoringMethod.AUTOMATIC:
                raise ValueError("automatic scoring depends on the model.")
            case AnomalyScoringMethod.NATIVE:
                scoring_type = NativeScoring
            case AnomalyScoringMethod.RECONSTRUCTION_ERROR:
                scoring_type = ReconstructionErrorScoring
            case AnomalyScoringMethod.FORECAST_ERROR:
                scoring_type = ForecastErrorScoring
        return DataclassInitializer.build(scoring_type, self.parameters)
