from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .objective import ForecastObjective
from .objective_method import ForecastObjectiveMethod


@dataclass(frozen=True, eq=False)
class ForecastObjectiveConfig:
    """
    A forecast objective and its parameters, as written in a config section.

    Builds from a section such as ``{method: quantile, parameters: {quantiles: [0.1, 0.5, 0.9]}}`` through
    DataclassInitializer or DictConfigHandler. The parameters are validated on construction, and two configs are equal
    when they build equal objectives.

    Attributes
    ----------
    method : ForecastObjectiveMethod
        The objective, written by value.
    parameters : dict[str, object | None]
        Fields of the objective class; missing fields take their defaults.
    """

    method: ForecastObjectiveMethod = ForecastObjectiveMethod.POINT
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ForecastObjectiveConfig):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    def build(self) -> ForecastObjective:
        """
        Build the objective.

        Returns
        -------
        ForecastObjective
            The objective, such as ``QuantileObjective``.
        """
        return DataclassInitializer.build(self.method.objective_type, self.parameters)
