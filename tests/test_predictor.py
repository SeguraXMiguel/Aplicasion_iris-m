import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.paths import MODEL_PATH, SCALER_PATH

try:
    import tensorflow
    TF_DISPONIBLE = True
except ImportError:
    TF_DISPONIBLE = False

_SKIP_MSG = "TensorFlow no instalado — tests de integración omitidos."


@unittest.skipUnless(TF_DISPONIBLE, _SKIP_MSG)
class TestCargaModelo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.model.predictor import IrisPredictor
        cls.predictor = IrisPredictor(MODEL_PATH, SCALER_PATH)
        cls.predictor.load()

    def test_modelo_cargado(self):
        self.assertTrue(self.predictor._loaded)

    def test_mean_tiene_4_elementos(self):
        self.assertEqual(len(self.predictor._mean), 4)

    def test_scale_tiene_4_elementos(self):
        self.assertEqual(len(self.predictor._scale), 4)

    def test_forma_entrada_modelo(self):
        self.assertEqual(self.predictor._model.input_shape[-1], 4)

    def test_forma_salida_modelo(self):
        self.assertEqual(self.predictor._model.output_shape[-1], 3)

    def test_load_es_idempotente(self):
        self.predictor.load()
        self.assertTrue(self.predictor._loaded)


@unittest.skipUnless(TF_DISPONIBLE, _SKIP_MSG)
class TestPrediccion(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.model.predictor import IrisPredictor, PredictionResult
        cls.predictor = IrisPredictor(MODEL_PATH, SCALER_PATH)
        cls.predictor.load()
        cls.PredictionResult = PredictionResult

    def test_retorna_prediction_result(self):
        r = self.predictor.predict(5.1, 3.5, 1.4, 0.2)
        self.assertIsInstance(r, self.PredictionResult)

    def test_valores_setosa(self):
        r = self.predictor.predict(5.1, 3.5, 1.4, 0.2)
        self.assertEqual(r.class_name, "Iris Setosa")

    def test_valores_virginica(self):
        r = self.predictor.predict(6.3, 3.3, 6.0, 2.5)
        self.assertEqual(r.class_name, "Iris Virginica")

    def test_probabilidades_suman_uno(self):
        r = self.predictor.predict(5.8, 2.7, 5.1, 1.9)
        total = sum(r.probabilities.values())
        self.assertAlmostEqual(total, 1.0, places=5)

    def test_confidence_es_max_probabilidad(self):
        r = self.predictor.predict(5.1, 3.5, 1.4, 0.2)
        self.assertAlmostEqual(
            r.confidence,
            max(r.probabilities.values()),
            places=6,
        )

    def test_class_index_en_rango(self):
        r = self.predictor.predict(5.1, 3.5, 1.4, 0.2)
        self.assertIn(r.class_index, (0, 1, 2))

    def test_tres_claves_en_probabilidades(self):
        r = self.predictor.predict(5.1, 3.5, 1.4, 0.2)
        self.assertEqual(len(r.probabilities), 3)


@unittest.skipUnless(TF_DISPONIBLE, _SKIP_MSG)
class TestErrores(unittest.TestCase):

    def test_modelo_inexistente(self):
        from src.model.predictor import IrisPredictor
        p = IrisPredictor("/ruta/falsa/model.h5", SCALER_PATH)
        with self.assertRaises(FileNotFoundError):
            p.load()

    def test_scaler_inexistente(self):
        from src.model.predictor import IrisPredictor
        p = IrisPredictor(MODEL_PATH, "/ruta/falsa/scaler.json")
        with self.assertRaises(FileNotFoundError):
            p.load()


if __name__ == "__main__":
    unittest.main()