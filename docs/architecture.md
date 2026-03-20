# Arquitectura de Software — Iris Classifier

## 1. Diagrama de capas
```
IRIS_CLASSIFIER
      │
      ▼
  main.py  (Punto de entrada)
      │
      ▼
src/ui/app.py — IrisApp (Tkinter)
      │
      ├── src/model/predictor.py — IrisPredictor
      │         │
      │         └── assets/modelo_iris.h5
      │             assets/scaler_params.json
      │
      └── src/utils/validators.py
          src/utils/paths.py
```

## 2. Arquitectura del modelo

Input(4) → Dense(16,ReLU) → Dropout → Dense(16,ReLU) → Dense(3,Softmax)

Pre-procesado StandardScaler:
  z = (x - mean) / scale
  mean  = [5.8417, 3.0483, 3.7700, 1.2050]
  scale = [0.8374, 0.4467, 1.7611, 0.7595]

## 3. Clases de salida

| Índice | Clase           |
|--------|-----------------|
| 0      | Iris Setosa     |
| 1      | Iris Versicolor |
| 2      | Iris Virginica  |

## 4. Principios aplicados

| Principio         | Implementación                              |
|-------------------|---------------------------------------------|
| Alta cohesión     | Cada módulo tiene una sola responsabilidad  |
| Bajo acoplamiento | UI no importa TF, predictor no importa UI   |
| Lazy loading      | TF se importa solo al llamar load()         |
| Carga asíncrona   | threading.Thread para no bloquear la UI     |
| Objeto de valor   | PredictionResult con __slots__              |
| Fail fast         | validate_inputs() antes de llegar al modelo |

## 5. Flujo de predicción

1. Usuario ingresa 4 valores
2. validate_inputs() valida y convierte
3. IrisPredictor.predict() escala con StandardScaler
4. model.predict() ejecuta la red neuronal
5. np.argmax() selecciona la clase ganadora
6. PredictionResult devuelve clase y probabilidades
7. IrisApp muestra resultado en pantalla