"""Predicción del consumo de Frio (kW) del día siguiente para un libro Excel nuevo.

Uso: python src/predict.py "data/Totalizadores Planta de Cerveza 2024_2025.xlsx"
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing_pipeline import RAIZ, cargar_libro, construir_variables, filas_de_prediccion

REGISTRO = RAIZ / 'models' / 'model_registry.json'


def _version_semantica(version):
    return tuple(int(parte) for parte in version.split('.'))


def load_model(version='latest'):
    """Carga el modelo y los preprocesadores desde el registro.
    'latest' carga el modelo con la version mas alta.
    """
    with open(REGISTRO, 'r', encoding='utf-8') as f:
        registry = json.load(f)
    if version == 'latest':
        version = max(registry, key=_version_semantica)
    if version not in registry:
        raise KeyError(f'La versión {version} no está en {REGISTRO.name}. Versiones disponibles: {sorted(registry)}')
    model_path = RAIZ / registry[version]['path']
    model = joblib.load(model_path)
    return model


def load_and_preprocess(filepath, variables=None):
    """Carga el archivo Excel y aplica todo el preprocesamiento.
    Reusa el pipeline de preprocessing_pipeline.py: no lo reimplementa.
    Devuelve la matriz de caracteristicas y las fechas correspondientes.
    """
    diario = cargar_libro(filepath)
    if diario['valido'].sum() == 0:
        raise ValueError(f'El archivo {Path(filepath).name} no tiene ningún día con cierre válido a las 23:59.')
    filas = filas_de_prediccion(construir_variables(diario))
    if variables is not None:
        faltan = [v for v in variables if v not in filas.columns]
        if faltan:
            raise ValueError(f'No se pudieron construir las variables {faltan} que necesita el modelo.')
        filas = filas[variables]
    X_processed = filas.drop(columns=['objetivo'], errors='ignore')
    fechas = X_processed.index.date
    return X_processed, fechas


def predict_consumption(filepath):
    """Funcion principal de prediccion."""
    model = load_model()
    X, fechas = load_and_preprocess(filepath, list(model.feature_names_in_))
    predictions = model.predict(X)
    # La prediccion es DIARIA: una fila por dia, no por hora.
    # 'fecha' es el dia D; la prediccion corresponde al consumo del dia D+1.
    return pd.DataFrame({
        'fecha': fechas,
        'prediccion_frio_kw': predictions
    })


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Uso: python src/predict.py <archivo.xlsx>')
    try:
        results = predict_consumption(sys.argv[1])
    except (FileNotFoundError, ValueError, KeyError) as error:
        sys.exit(f'Error: {error}')
    salida = RAIZ / 'results' / 'predicciones.csv'
    salida.parent.mkdir(exist_ok=True)
    results.to_csv(salida, index=False)
    print("Predicciones generadas en results/predicciones.csv")
