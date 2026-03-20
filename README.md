# 🌸 Iris Classifier

Aplicación de escritorio para clasificar flores Iris usando una red neuronal.

## Modelo
Input(4) → Dense(16,ReLU) → Dropout → Dense(16,ReLU) → Dense(3,Softmax)

## Requisitos
- Python 3.10 o superior
- tkinter (incluido con Python)

## Instalación

python -m venv .venv
source .venv/bin/activate        (Linux/Mac)
.venv\Scripts\activate.bat       (Windows)
pip install -r requirements.txt

## Ejecución

python main.py

## Valores de ejemplo

| Especie           | Largo Sépalo | Ancho Sépalo | Largo Pétalo | Ancho Pétalo |
|-------------------|-------------|-------------|-------------|-------------|
| Iris Setosa       | 5.1         | 3.5         | 1.4         | 0.2         |
| Iris Versicolor   | 5.7         | 2.8         | 4.1         | 1.3         |
| Iris Virginica    | 6.3         | 3.3         | 6.0         | 2.5         |

## Ejecutar tests

python -m unittest tests.test_validators -v
python -m unittest tests.test_predictor -v