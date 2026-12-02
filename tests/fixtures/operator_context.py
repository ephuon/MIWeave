from pathlib import Path

import pytest

from tests.expansion_helpers import toy_context


@pytest.fixture
def context(tmp_path: Path):
    return toy_context(tmp_path)
