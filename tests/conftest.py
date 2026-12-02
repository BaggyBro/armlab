"""
shared pytest setup: lets tests import from src/ and loads the mujoco model
"""
import sys
from pathlib import Path

import mujoco
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))      # so "from kinematics import fk" works

MODEL_PATH = ROOT / "models" / "two_link.xml"


# model is read-only, load it once for the whole run
# DON'T change anything on it in a test, every other test shares it
@pytest.fixture(scope="session")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


# own copy of the model, for tests that change damping / integrator etc.
@pytest.fixture
def fresh_model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


# data holds the state (q, q^., ...) so every test gets a fresh one
@pytest.fixture
def data(model):
    return mujoco.MjData(model)
