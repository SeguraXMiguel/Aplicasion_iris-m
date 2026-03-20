import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.validators import (
    parse_float,
    validate_range,
    validate_inputs,
    ValidationError,
)


class TestParseFloat(unittest.TestCase):

    def test_entero_string(self):
        self.assertEqual(parse_float("5", "f"), 5.0)

    def test_decimal_punto(self):
        self.assertAlmostEqual(parse_float("3.14", "f"), 3.14)

    def test_decimal_coma(self):
        self.assertAlmostEqual(parse_float("5,1", "f"), 5.1)

    def test_espacios_ignorados(self):
        self.assertAlmostEqual(parse_float("  3.5  ", "f"), 3.5)

    def test_texto_lanza_error(self):
        with self.assertRaises(ValidationError):
            parse_float("abc", "campo")

    def test_vacio_lanza_error(self):
        with self.assertRaises(ValidationError):
            parse_float("", "campo")

    def test_none_lanza_error(self):
        with self.assertRaises(ValidationError):
            parse_float(None, "campo")


class TestValidateRange(unittest.TestCase):

    def test_valor_valido(self):
        self.assertEqual(validate_range(5.1, "Largo Sépalo"), 5.1)

    def test_limite_inferior_inclusivo(self):
        self.assertEqual(validate_range(1.0, "Largo Sépalo"), 1.0)

    def test_limite_superior_inclusivo(self):
        self.assertEqual(validate_range(10.0, "Largo Sépalo"), 10.0)

    def test_por_debajo_del_rango(self):
        with self.assertRaises(ValidationError):
            validate_range(0.0, "Largo Sépalo")

    def test_por_encima_del_rango(self):
        with self.assertRaises(ValidationError):
            validate_range(99.0, "Largo Pétalo")


class TestValidateInputs(unittest.TestCase):

    def test_setosa_tipica(self):
        resultado = validate_inputs("5.1", "3.5", "1.4", "0.2")
        self.assertEqual(len(resultado), 4)
        self.assertAlmostEqual(resultado[0], 5.1)

    def test_virginica_tipica(self):
        resultado = validate_inputs("6.3", "3.3", "6.0", "2.5")
        self.assertAlmostEqual(resultado[2], 6.0)

    def test_campo_vacio_sepal_length(self):
        with self.assertRaises(ValidationError):
            validate_inputs("", "3.5", "1.4", "0.2")

    def test_campo_vacio_petal_width(self):
        with self.assertRaises(ValidationError):
            validate_inputs("5.1", "3.5", "1.4", "")

    def test_valor_no_numerico(self):
        with self.assertRaises(ValidationError):
            validate_inputs("XYZ", "3.5", "1.4", "0.2")

    def test_fuera_de_rango(self):
        with self.assertRaises(ValidationError):
            validate_inputs("99.9", "3.5", "1.4", "0.2")

    def test_coma_como_decimal(self):
        resultado = validate_inputs("5,1", "3,5", "1,4", "0,2")
        self.assertAlmostEqual(resultado[0], 5.1)

    def test_retorna_tupla_de_floats(self):
        resultado = validate_inputs("5.1", "3.5", "1.4", "0.2")
        self.assertIsInstance(resultado, tuple)


if __name__ == "__main__":
    unittest.main()