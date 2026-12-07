# viola-jones-from-scratch

Implementación didáctica de **Viola-Jones** desde cero: imagen integral + features de Haar + AdaBoost + cascade de clasificadores.

> Solo NumPy para el núcleo; OpenCV únicamente para I/O y visualización.

---

## ¿Qué hace el proyecto?

1. Calcula la **imagen integral** para sumar cualquier rectángulo en O(1).
2. Genera **features de Haar** (2, 3 y 4 rectángulos) sobre ventanas 24×24.
3. Entrena un ensemble **AdaBoost** de *decision stumps* (un umbral sobre una feature).
4. Encadena varios clasificadores en una **cascade** que rechaza rápidamente las ventanas sin cara.
5. Detecta caras con una **ventana deslizante multi-escala** en imágenes o webcam.
6. Compara el resultado contra la cascade preentrenada de OpenCV.

---

## Librerías

| Librería | Para qué se usa |
|---|---|
| `numpy` | Imagen integral, features y AdaBoost (el núcleo del proyecto) |
| `opencv-python` | I/O de imagen/webcam, dibujar cajas, comparar con la cascade de OpenCV |
| `matplotlib` | Visualizar features de Haar y curvas de entrenamiento |
| `scikit-learn` | Solo para descargar el dataset LFW y calcular métricas |
| `tqdm` | Barras de progreso en el entrenamiento |
| `jupyter` | Notebooks explicativos |

```bash
pip install -r requirements.txt
```

---

## Estructura actual del repositorio

```
viola-jones-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
└── tutorials/
    └── 01_imagen_integral_suma_areas.ipynb  # notebook paso 1 ✓
```

> Los notebooks son autocontenidos: las funciones se definen dentro del propio notebook.

---

## Hoja de ruta

| Paso | Notebook | Estado |
|---|---|---|
| 1. Imagen integral | `01_imagen_integral_suma_areas.ipynb` | ✅ |
| 2. Features de Haar | `02_haar_features.ipynb` | ⬜ |
| 3. Dataset | `03_dataset.ipynb` | ⬜ |
| 4. AdaBoost | `04_adaboost.ipynb` | ⬜ |
| 5. Cascade | `05_cascade.ipynb` | ⬜ |
| 6. Detector | `06_detector.ipynb` | ⬜ |
| 7. Demo y comparación | `07_comparison.ipynb` | ⬜ |

---

## Dataset

Las caras positivas provienen del dataset **Labeled Faces in the Wild (LFW)**.

| | |
|---|---|
| **Fuente** | <http://vis-www.cs.umass.edu/lfw/> |
| **Descarga** | Automática con `sklearn.datasets.fetch_lfw_people()` |
| **Tamaño** | ~200 MB (se cachea en `~/scikit_learn_data/`) |
| **Licencia** | Libre para uso educativo e investigación |

No hace falta descargarlo manualmente; scikit-learn lo gestiona al ejecutar el Paso 3.

---

## Referencias

- P. Viola y M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR 2001.
- Y. Freund y R. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting*, 1997.
- G. B. Huang et al., *Labeled Faces in the Wild*, UMass Amherst TR 07-49, 2007.
