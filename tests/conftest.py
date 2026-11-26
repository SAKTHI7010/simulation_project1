import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.domain_model import default_domain_df, domains_from_df  # noqa: E402
from src.scenario import SimSettings, default_schedule  # noqa: E402


@pytest.fixture
def domains():
    return domains_from_df(default_domain_df())


@pytest.fixture
def schedule():
    return default_schedule()


@pytest.fixture
def settings():
    return SimSettings()
