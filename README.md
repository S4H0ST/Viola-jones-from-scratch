# viola-jones-from-scratch

Demo didáctica de **Viola-Jones** (detección de caras) construida **paso a paso desde cero**: imagen integral → features de Haar → AdaBoost → detector con ventana deslizante.

> El núcleo está en NumPy. OpenCV solo se usa al final, para comparar con su cascade preentrenada.

---

## La idea en 30 segundos

Una cara tiene patrones de contraste muy marcados: los ojos son más oscuros que las mejillas y el puente de la nariz es más claro que los ojos. Viola-Jones detecta esos patrones con rectángulos blancos y negros, y para hacerlo rápido se apoya en tres ideas:

| Idea | Qué resuelve |
|---|---|
| **Imagen integral** | sumar los píxeles de cualquier rectángulo en O(1), con cuatro lecturas |
| **Features de Haar** | medir contraste como `suma(zona blanca) − suma(zona negra)` |
| **AdaBoost** | de más de 150 000 features posibles, elegir las pocas que mejor distinguen caras de no-caras |

```
imagen → imagen integral → 158 236 features de Haar → AdaBoost → detector
```

---

## Estado del proyecto

Todo vive en **un único notebook**, que se ejecuta de arriba abajo. Las funciones se definen dentro de él.

| Sección | Contenido | Estado |
|---|---|---|
| 1. Imagen integral | `integralImage`, `rect_sum`, `rect_sum_batch` | ✅ |
| 2. Features de Haar | los 4 tipos (A, B, C, D) y su evaluación vectorizada | ✅ |
| 3. Dataset y AdaBoost | carga de caras y no-caras, matriz de features, entrenamiento | 🔄 en curso |
| 4. Detector y comparación | ventana deslizante y comparación con OpenCV | ⬜ |

La **cascade** de clasificadores (descartar rápido las ventanas sin cara) se explica en la presentación, pero no se implementa.

---

## Features de Haar implementadas

Sobre una ventana de **25×25**, cada tipo se coloca en todas las posiciones y tamaños posibles. Blanco suma y negro resta.

| Tipo | Forma | Zonas | Nº de features |
|---|---|---|---|
| A | 2 rectángulos en horizontal | `+ −` | 50 700 |
| B | 2 rectángulos en vertical | `+` arriba, `−` abajo | 50 700 |
| C | 3 rectángulos en horizontal | `+ − +` | 32 500 |
| D | 4 rectángulos en cuadrícula | `+ − / − +` | 24 336 |
| | | **Total** | **158 236** |

Cada feature se describe con una tupla `(row, col, height, width)`. Gracias a `rect_sum_batch`, el valor de las 158 236 features de una imagen se calcula **sin ningún bucle por feature**.

---

## Estructura del repositorio

```
viola-jones-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
└── tutorials/
    └── 01_imagen_integral_suma_areas.ipynb   # notebook único de la demo
```

---

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook tutorials/01_imagen_integral_suma_areas.ipynb
```

---

## Dataset

Caras y no-caras de **LFW** (*Labeled Faces in the Wild*) en la versión que incluye `scikit-image`.

| | |
|---|---|
| **Carga** | `skimage.data.lfw_subset()` |
| **Formato** | imágenes en escala de grises de 25×25 |
| **Descarga** | ninguna: viene incluido con `scikit-image` |
| **Imagen de prueba** | `skimage.data.astronaut()`, para el detector |

---

## Librerías

| Librería | Para qué se usa |
|---|---|
| `numpy` | imagen integral, features y AdaBoost (el núcleo del proyecto) |
| `matplotlib` | visualizar imágenes, features y resultados |
| `scikit-image` | cargar el dataset y la imagen de prueba |
| `opencv-python` | solo para la comparación con la cascade de OpenCV |
| `jupyter` | ejecutar el notebook |

---

## Referencias

- P. Viola y M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR 2001.
- Y. Freund y R. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting*, 1997.
- G. B. Huang et al., *Labeled Faces in the Wild*, UMass Amherst TR 07-49, 2007.
