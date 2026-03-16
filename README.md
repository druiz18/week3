# Semana 3 - Backpropagation y Funciones de Activacion

## Objetivo

Implementar y validar el proceso de aprendizaje de una red neuronal mediante **backpropagation manual** (sin frameworks), evidenciando como la red ajusta sus pesos y sesgos para reducir el error, y como la eleccion de la funcion de activacion afecta el comportamiento del entrenamiento.

---

## Que se implemento

Se desarrollo desde cero (solo NumPy) una red neuronal de dos capas totalmente conectada:

```
Entrada (2) --> Capa oculta (4 neuronas, activacion variable) --> Salida (1, Sigmoid)
```

Componentes implementados:

- Propagacion hacia adelante (forward pass)
- Backpropagation completo con la regla de la cadena
- Actualizacion de pesos por descenso de gradiente
- Funciones de activacion: Sigmoid y ReLU con sus derivadas
- Loss: Binary Cross-Entropy
- Metricas: Accuracy, Precision, Recall, F1-Score
- Analisis de sensibilidad a la tasa de aprendizaje

**Dataset:** compuerta logica XOR (4 muestras, clasificacion binaria no linealmente separable).

---

## Activaciones comparadas

| Activacion | Descripcion | Gradiente |
|------------|-------------|-----------|
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$, rango (0,1) | Maximo 0.25, puede desvanecerse |
| ReLU | $\max(0, z)$, rango $[0, +\infty)$ | Gradiente pleno (1) para entradas positivas |

La comparacion se realiza manteniendo constantes: arquitectura, dataset, semilla aleatoria, tasa de aprendizaje (0.1) y numero de epocas (5000). El unico cambio es la funcion de activacion de la capa oculta.

---

## Resultados principales

Ambas activaciones logran resolver XOR con 5000 epocas. Sigmoid converge de forma gradual y estable, mientras que ReLU puede mostrar una convergencia mas rapida en las primeras epocas gracias a gradientes mas fuertes. La tasa de aprendizaje optima difiere entre activaciones.

---

## Como ejecutar el notebook

### Google Colab (recomendado)

1. Descarga `notebook_backprop.ipynb`.
2. Ve a [https://colab.research.google.com](https://colab.research.google.com).
3. Selecciona **Archivo -> Subir notebook** y carga el archivo.
4. Ejecuta todas las celdas con **Runtime -> Run all**.

### Local con Jupyter

```bash
pip install numpy pandas matplotlib jupyter
jupyter notebook notebook_backprop.ipynb
```

### Dependencias

```
numpy
pandas
matplotlib
```

No se requieren frameworks de deep learning (PyTorch, TensorFlow, Keras). Todo el proceso se implementa con NumPy puro.

---

## Estructura de la carpeta

```
week3/
├── notebook_backprop.ipynb   # Notebook principal ejecutable
└── README.md                 # Este archivo
```

---

*Actividad desarrollada como parte del modulo de Aprendizaje Profundo - Semana 3*
