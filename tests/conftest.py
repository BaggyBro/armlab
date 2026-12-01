"""Shared pytest setup: make src/ importable and load the MuJoCo model once."""
import sys
from pathlib import Path

import mujoco
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODEL_PATH = ROOT / "models" / "two_link.xml"


@pytest.fixture(scope="session")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture
def data(model):
    return mujoco.MjData(model)
