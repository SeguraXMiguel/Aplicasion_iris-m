import json
import os
import numpy as np

_tf = None


def _get_tf():
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


IRIS_CLASSES: list = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

FEATURE_NAMES: list = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


class PredictionResult:
    __slots__ = ("class_index", "class_name", "probabilities")

    def __init__(self, class_index: int, class_name: str, probabilities: dict) -> None:
        self.class_index = class_index
        self.class_name = class_name
        self.probabilities = probabilities

    @property
    def confidence(self) -> float:
        return self.probabilities[self.class_name]

    def __repr__(self) -> str:
        return (
            f"PredictionResult("
            f"class='{self.class_name}', "
            f"confidence={self.confidence:.2%})"
        )


class IrisPredictor:
    def __init__(self, model_path: str, scaler_path: str) -> None:
        self.model_path  = model_path
        self.scaler_path = scaler_path
        self._model  = None
        self._mean   = None
        self._scale  = None
        self._loaded: bool = False

    def load(self) -> None:
        if self._loaded:
            return

        for ruta, etiqueta in (
            (self.model_path,  "Modelo (.h5)"),
            (self.scaler_path, "Scaler (.json)"),
        ):
            if not os.path.isfile(ruta):
                raise FileNotFoundError(f"{etiqueta} no encontrado: {ruta}")

        tf = _get_tf()
        self._model = tf.keras.models.load_model(self.model_path)

        with open(self.scaler_path, "r", encoding="utf-8") as fh:
            params = json.load(fh)

        self._mean  = np.array(params["mean"],  dtype=np.float32)
        self._scale = np.array(params["scale"], dtype=np.float32)
        self._loaded = True

    def predict(
        self,
        sepal_length: float,
        sepal_width:  float,
        petal_length: float,
        petal_width:  float,
    ) -> PredictionResult:
        if not self._loaded:
            self.load()

        x = np.array(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            dtype=np.float32,
        )
        z = (x - self._mean) / self._scale
        probs = self._model.predict(z, verbose=0)[0]
        idx = int(np.argmax(probs))

        return PredictionResult(
            class_index=idx,
            class_name=IRIS_CLASSES[idx],
            probabilities={
                nombre: float(p)
                for nombre, p in zip(IRIS_CLASSES, probs)
            },
        )