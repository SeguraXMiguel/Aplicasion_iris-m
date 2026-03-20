import os

PROJECT_ROOT: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

ASSETS_DIR: str  = os.path.join(PROJECT_ROOT, "assets")
MODEL_PATH: str  = os.path.join(ASSETS_DIR,   "modelo_iris.h5")
SCALER_PATH: str = os.path.join(ASSETS_DIR,   "scaler_params.json")