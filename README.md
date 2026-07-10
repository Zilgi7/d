# Actividad 05 — Aprendizaje de Máquina
Universidad Nacional del Altiplano Puno — Ingeniería de Sistemas — IX ciclo, grupo B

**Objetivo:** aplicar clustering jerárquico, PCA y NMF a problemas reales de Machine Learning no supervisado.

## Integrantes
- GRUBER COAQUIRA, Gian Carlos
- MAGUIÑA CUTIPA, Luis Antonio

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `Gruber_GRUPAL_item(a)` | Clustering jerárquico sobre el dataset **20 Newsgroups**, comparando 3 criterios de linkage (ward, average-coseno, complete-coseno). |
| `Gruber_GRUPAL_item(b)` | Sistema de reconocimiento facial basado en **Eigenfaces (PCA)** sobre el dataset **Olivetti Faces**, sin redes neuronales. |
| `Gruber_GRUPAL_item(c)` | Sistema de recomendación de artículos similares usando **NMF** + **similitud de coseno** sobre 20 Newsgroups. |
| `Gruber_GRUPAL_PCA_NFM.pdf` | Informe con la explicación de los 3 casos y el enlace al video. |

## Cómo ejecutar (Google Colab)

1. Abrir [Google Colab](https://colab.research.google.com/).
2. Crear un notebook nuevo.
3. Subir cada script `.ipynb` o copiar su contenido celda por celda (los bloques están separados con `# %%`).
4. Ejecutar en orden: `Gruber_GRUPAL_item(a)` → `Gruber_GRUPAL_item(b)` → `Gruber_GRUPAL_item(c)`.
5. No requiere subir ningún dataset manualmente: `fetch_20newsgroups` y `fetch_olivetti_faces` los descargan automáticamente desde scikit-learn.

## Resumen de resultados

### a) Clustering jerárquico (20 Newsgroups)
Se probaron los criterios **ward**, **average** (distancia coseno) y **complete** (distancia coseno) sobre una representación LSA (TF-IDF + TruncatedSVD) de los documentos. Se evaluó cada uno con **Silhouette Score** y **Adjusted Rand Index** (comparado contra las categorías reales). El criterio con mejor desempeño se usó para generar el dendrograma final.

### b) Eigenfaces (Olivetti Faces)
Se aplicó **PCA** sobre las imágenes de rostros para obtener las "eigenfaces" (componentes principales), reduciendo cada imagen de 4096 píxeles a un vector de 150 componentes. La clasificación/reconocimiento se realizó con **k-NN** y **SVM** (ningún modelo de redes neuronales), comparando su *accuracy*.

### c) Recomendación de artículos (NMF)
Se descompuso la matriz TF-IDF de los artículos en **15 temas latentes** mediante **NMF**. Cada artículo se representa como un perfil temático de baja dimensión, y las recomendaciones se generan calculando **similitud de coseno** entre estos perfiles.

## Video explicativo
🔗 (https://drive.google.com/drive/folders/1D5YKi-ALU7B72KBWpb4Rqf0jOLQzzw61?usp=sharing)

## Tecnologías
- Python 3
- scikit-learn
- scipy
- pandas / numpy
- matplotlib
