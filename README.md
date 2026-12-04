# Actividad 05 — Aplicaciones de Clustering Jerárquico, PCA y NMF

**Universidad Nacional del Altiplano — Puno**  
Facultad de Ingeniería de Mecánica Eléctrica, Electrónica y Sistemas  
Escuela Profesional de Ingeniería de Sistemas  
**Curso:** Aprendizaje de Máquina (IX ciclo, Grupo B)  
**Docente:** Ing. Mayenka Fernández Chambi  
**Año:** 2026  

## Objetivo
Aplicar técnicas de aprendizaje automático no supervisado —**Clustering Jerárquico**, **Análisis de Componentes Principales (PCA)** y **Factorización de Matrices No Negativas (NMF)**— a problemas reales de agrupamiento de texto, reconocimiento facial y sistemas de recomendación.

## Integrantes
- **GRUBER COAQUIRA**, Gian Carlos
- **FLORES MAMANI**, Adams Fredy

---

## Contenido del repositorio

| Archivo | Descripción |
| :--- | :--- |
| `Gruber_GRUPAL_item(a).ipynb` | **Clustering jerárquico** sobre el dataset *20 Newsgroups*, comparando tres criterios de *linkage* (`ward`, `average` con coseno y `complete` con coseno). |
| `Gruber_GRUPAL_item(b).ipynb` | Sistema de reconocimiento facial basado en **Eigenfaces (PCA)** sobre el dataset *Olivetti Faces*, evaluado con clasificadores clásicos (`k-NN` y `SVM`). |
| `Gruber_GRUPAL_item(c)_2.ipynb` | Sistema de recomendación de artículos similares mediante **NMF** y **similitud de coseno** sobre *20 Newsgroups*. |
| `GRUPAL_PCA_NFM_final.pdf` | Informe técnico completo con metodología, tablas comparativas, visualizaciones, hallazgos y enlace al video explicativo. |

---

## Cómo ejecutar en Google Colab

1. Abrir [Google Colab](https://colab.research.google.com/).
2. Subir cada archivo `.ipynb` desde el repositorio o importar directamente desde GitHub (`Archivo > Abrir cuaderno > GitHub`).
3. Ejecutar las celdas en orden secuencial.
4. **No requiere carga manual de datos:** los conjuntos `fetch_20newsgroups` y `fetch_olivetti_faces` se descargan automáticamente mediante `scikit-learn`.

---

## Resumen de metodología y resultados

### a) Clustering Jerárquico (`20 Newsgroups`)
- **Preprocesamiento:** Subconjunto de 5 categorías temáticas (`comp.graphics`, `rec.sport.baseball`, `sci.med`, `soc.religion.christian`, `talk.politics.guns`) sin cabeceras, pies de página ni citas. Vectorización TF-IDF (3,000 términos) y reducción mediante LSA (`TruncatedSVD` a 100 componentes), conservando **2,830 documentos válidos**.
- **Comparación de criterios de linkage:**

| Criterio de Linkage | Métrica de distancia | Silhouette Score | Adjusted Rand Index (ARI) |
| :--- | :--- | :---: | :---: |
| **Ward** | Euclidiana | **0.0410** | **0.2997** |
| Average | Coseno | 0.0265 | 0.0034 |
| Complete | Coseno | 0.0072 | 0.0326 |

- **Resultado clave:** `Ward` superó ampliamente a los criterios basados en distancia coseno al minimizar la varianza intra-cluster en el espacio LSA, logrando separar con claridad categorías con vocabulario específico como deportes, religión y gráficos por computadora.

---

### b) Reconocimiento Facial con Eigenfaces (`Olivetti Faces`)
- **Preprocesamiento:** 400 imágenes en escala de grises ($64 \times 64$ píxeles, 40 personas), divididas de forma estratificada en 300 para entrenamiento y 100 para prueba.
- **Extracción de características:** PCA con **150 componentes** (*whitening* activado), reteniendo el **97.23 % de la varianza explicada** sin emplear redes neuronales.
- **Comparación de clasificadores:**

| Clasificador | Accuracy en conjunto de prueba |
| :--- | :---: |
| k-NN ($k = 1$) | 86.00 % |
| **SVM (kernel RBF)** | **97.00 %** |

---

### c) Recomendación de Artículos con NMF (`20 Newsgroups`)
- **Preprocesamiento:** 6 categorías (`rec.autos`, `sci.space`, `comp.sys.mac.hardware`, `talk.politics.mideast`, `rec.sport.hockey`, `sci.electronics`) filtrando textos cortos (< 30 palabras), obteniendo **2,920 artículos** vectorizados con TF-IDF (4,000 características).
- **Modelado temático:** Descomposición NMF en **15 temas latentes** (`init='nndsvd'`), representando cada documento como un perfil temático $W \in \mathbb{R}^{2920 \times 15}$ y calculando **similitud de coseno** sobre dicho espacio reducido.
- **Evaluación:** Sobre 100 consultas aleatorias, el sistema alcanzó una **precisión promedio en Top-5 de 78.60 %** (aproximadamente 3.9 de cada 5 recomendaciones pertenecen a la misma categoría real sin haber usado etiquetas durante el entrenamiento).

---

## Video explicativo
🔗 [Ver carpeta de video en Google Drive](https://drive.google.com/drive/folders/1GmYyzCOgnqSI5RSqRFzzfMKJe97Gv2Z6)

## Tecnologías utilizadas
- **Lenguaje:** Python 3
- **Librerías:** `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib`
