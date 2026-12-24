"""Setup that all tests share."""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def seed_numpy():
    """Give every test the same random data in every run, whatever tests ran before it."""

    np.random.seed(2308)
