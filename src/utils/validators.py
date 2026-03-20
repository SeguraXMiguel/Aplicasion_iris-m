from typing import Tuple


FEATURE_RANGES: dict = {
    "Largo Sépalo": (1.0, 10.0),
    "Ancho Sépalo": (0.5,  6.0),
    "Largo Pétalo": (0.5,  8.0),
    "Ancho Pétalo": (0.1,  4.0),
}


class ValidationError(ValueError):
    pass


def parse_float(value: str, field_name: str) -> float:
    try:
        return float(str(value).strip().replace(",", "."))
    except (ValueError, TypeError):
        raise ValidationError(
            f"'{field_name}' debe ser un número decimal (ej: 5.1). "
            f"Valor recibido: '{value}'"
        )


def validate_range(value: float, field_name: str) -> float:
    low, high = FEATURE_RANGES.get(field_name, (0.0, 1000.0))
    if not (low <= value <= high):
        raise ValidationError(
            f"'{field_name}' debe estar entre {low} y {high} cm. "
            f"Valor recibido: {value}"
        )
    return value


def validate_inputs(
    sepal_length_str: str,
    sepal_width_str:  str,
    petal_length_str: str,
    petal_width_str:  str,
) -> Tuple[float, float, float, float]:
    campos = [
        (sepal_length_str, "Largo Sépalo"),
        (sepal_width_str,  "Ancho Sépalo"),
        (petal_length_str, "Largo Pétalo"),
        (petal_width_str,  "Ancho Pétalo"),
    ]

    resultados = []
    for raw, nombre in campos:
        if not raw or not str(raw).strip():
            raise ValidationError(f"El campo '{nombre}' no puede estar vacío.")
        valor = parse_float(raw, nombre)
        valor = validate_range(valor, nombre)
        resultados.append(valor)

    return tuple(resultados)