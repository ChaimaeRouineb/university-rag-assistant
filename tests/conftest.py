import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uniassist.config import Settings
from uniassist.pipeline import RAGPipeline


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return Settings.from_env(mode="lite", index_dir=tmp_path_factory.mktemp("index"))


@pytest.fixture(scope="session")
def pipeline(settings):
    return RAGPipeline.from_settings(settings)
