"""NumPy array aliases shared by the package."""

import numpy as np
from numpy.typing import NDArray

type LabelScalar = np.integer | np.bool_ | np.str_
type LabelArray = NDArray[LabelScalar]
