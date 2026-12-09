# Predicción del consumo de Frio (kW) del día siguiente

Pipeline reproducible que predice el consumo eléctrico diario del sistema de refrigeración (Frio, en kW) de una planta cervecera para el día siguiente, a partir de los totalizadores horarios de la planta. La consigna completa está en [`consigna.md`](consigna.md) y el informe con las decisiones, en [`informe_final.pdf`](informe_final.pdf).

## 1. Clonar el repositorio

```bash
git clone https://github.com/Riera23/tp_final.git
cd tp_final
```

## 2. Entorno (Python 3.12, conda + uv)

```bash
conda create -n cervecera_env python=3.12
conda activate cervecera_env
pip install uv
uv pip install -r requirements.txt
```

`requirements.txt` se generó con `uv pip freeze` dentro de ese entorno.

## 3. Datos

Los libros Excel de la planta (`Totalizadores Planta ... .xlsx`) no se versionan (`data/*.xlsx` está en `.gitignore`). Se descargan del aula virtual de la materia y se copian, sin renombrar, en la carpeta `data/`.

El código no depende de los nombres ni de la cantidad de archivos: lee todos los `.xlsx` de `data/` y busca las hojas y columnas por nombre. Para el entrenamiento se usaron estos tres libros:

| Archivo | Período |
|---|---|
| `Totalizadores Planta 2020_2022.xlsx` | 01/07/2020 – 16/03/2022 |
| `Totalizadores Planta - 2021_2023.xlsx` | 01/07/2021 – 06/03/2023 |
| `Totalizadores Planta 2022_2023.xlsx` | 01/07/2022 – 26/10/2023 |

Para comprobar que los archivos son exactamente los mismos que se usaron, se comparan sus SHA-256 con los guardados en `data/checksums.json`:

```bash
python src/preprocessing_pipeline.py --verificar
```

Cada archivo debe aparecer como `OK`.

## 4. Ejecución

Los comandos se ejecutan desde la raíz del proyecto, con el entorno activado.

```bash
# Fase 2: limpieza, variables, selección y división temporal.
# Genera data/processed/dataset_final.csv, data/processed/data_lineage.json y data/checksums.json
python src/preprocessing_pipeline.py

# Fase 3: baselines, búsqueda de hiperparámetros, modelo final y registro.
# Genera models/modelo_v1.0.0.pkl, models/model_registry.json y agrega filas a results/experiment_logs.csv.
# El código tiene que estar commiteado: el registro guarda el hash del commit.
python src/train_model.py --version 1.0.0

# Fase 4: predicción para un libro nuevo (una fila por día D, con la predicción de Frio en D+1)
python src/predict.py ruta/al/libro.xlsx
```

`predict.py` carga la versión más alta de `models/model_registry.json` y escribe `results/predicciones.csv`. Si al libro le falta una hoja o una columna necesaria, termina con un mensaje que dice cuál.

Las notebooks están en `notebooks/` y se abren con `jupyter notebook`, en este orden:
1. `eda.ipynb`;
2. `preprocesamiento.ipynb`;
3. `modelado.ipynb`.

Leen los mismos archivos y usan las funciones de `src/`.

## 5. Estructura

```
tp_final/
├── data/
│   ├── *.xlsx                     # libros de la planta (no versionados)
│   ├── checksums.json             # SHA-256 de los libros y del dataset final
│   └── processed/
│       ├── dataset_final.csv      # una fila por día D: variables sin escalar y objetivo Frio(D+1)
│       └── data_lineage.json      # script, fecha, fuentes, pasos, descartes, selección y división
├── models/
│   ├── modelo_v1.0.0.pkl          # pipeline completo (imputación, recorte, escalado y modelo)
│   └── model_registry.json        # versión, hiperparámetros, métricas, ruta y commit
├── notebooks/                     # eda, preprocesamiento y modelado, ejecutadas
├── src/
│   ├── auxiliar_functions.py      # lectura por nombre, cierre diario, checksums, recorte IQR
│   ├── preprocessing_pipeline.py  # fases 1 y 2
│   ├── train_model.py             # fase 3
│   └── predict.py                 # fase 4
├── results/
│   ├── experiment_logs.csv        # una fila por corrida: timestamp, hiperparámetros, MAE, RMSE, R²
│   └── predicciones.csv
├── informe_final.tex / .pdf
├── consigna.md
├── requirements.txt
└── README.md
```

## 6. Decisiones principales

- **Cierre del día:** registro de las 23:59. El de las 23:00 deja afuera la última hora (en promedio, 938 kW menos).
- **Días inválidos:** los que tienen menos de 24 o más de 25 lecturas (jornadas apiladas en fin de mes), no tienen el cierre de las 23:59 o tienen el totalizador sin reiniciar o con caídas. La fecha se conserva con sus valores en NaN.
- **Valores imposibles:** pasan a NaN los valores mayores o iguales a 1 000 000, los negativos y los cierres de un área mayores que el de la planta.
- **Solapamiento entre libros:** en las fechas repetidas se conserva el día válido del libro que empieza más tarde.
- **Objetivo:** `frio.shift(-1)` sobre un calendario reindexado día por día.
- **División temporal 70/15/15:** la selección de variables y de modelo usa solo train y validation. El test se usa una sola vez, para reportar.
- **Escalado e imputación:** dentro del `Pipeline` de cada modelo, ajustados con train.
- **Semilla:** `SEMILLA = 42` en todas las particiones y estimadores.

## 7. Resultados

Modelo elegido: Lasso (`alpha` = 300) sobre 12 variables, elegido por el MAE de validation entre Ridge, Lasso, Random Forest, XGBoost y LightGBM.

| Test (02/05/2023 – 24/10/2023, 164 días) | MAE (kW) | RMSE (kW) | R² |
|---|---|---|---|
| Persistencia | 3424,3 | 4475,7 | 0,388 |
| Media móvil de 7 días | 3008,6 | 3904,4 | 0,534 |
| **Lasso (modelo v1.0.0)** | **2774,0** | **3629,9** | **0,597** |

El modelo mejora en un 7,8 % el MAE del mejor baseline. En los 5 cortes de TimeSeriesSplit le gana a la media móvil en todos, por entre 160 y 535 kW. El detalle está en `notebooks/modelado.ipynb` y en el informe.
