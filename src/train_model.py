"""Entrenamiento: baselines, búsqueda de hiperparámetros sobre validation, modelo final y registro.

Uso: python src/train_model.py --version 1.0.0
El código y los datos procesados tienen que estar commiteados: el registro guarda el hash del commit.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid, ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auxiliar_functions import SEMILLA
from preprocessing_pipeline import PROCESADOS, RAIZ, dividir_temporal, preprocesador

MODELOS = RAIZ / 'models'
RESULTADOS = RAIZ / 'results'
REGISTRO = MODELOS / 'model_registry.json'
LOG = RESULTADOS / 'experiment_logs.csv'
COMBINACIONES_POR_MODELO = 20

# Espacio de búsqueda. Los lineales se recorren completos; los de árboles, con 20 combinaciones al azar.
ESPACIOS = {
    'Ridge': (lambda: Ridge(), {'alpha': [0.1, 1, 3, 10, 30, 100, 300, 1000]}),
    'Lasso': (lambda: Lasso(max_iter=50000, random_state=SEMILLA), {'alpha': [1, 3, 10, 30, 100, 300, 1000]}),
    'RandomForest': (lambda: RandomForestRegressor(random_state=SEMILLA, n_jobs=-1),
                     {'n_estimators': [300, 600], 'max_depth': [None, 5, 8, 12], 'min_samples_leaf': [1, 3, 5, 10],
                      'max_features': [0.33, 0.5, 1.0]}),
    'XGBoost': (lambda: XGBRegressor(random_state=SEMILLA, n_jobs=4, tree_method='hist'),
                {'n_estimators': [200, 400, 800], 'max_depth': [2, 3, 4, 6], 'learning_rate': [0.02, 0.05, 0.1],
                 'subsample': [0.7, 0.85, 1.0], 'colsample_bytree': [0.7, 1.0], 'min_child_weight': [1, 5, 10]}),
    'LightGBM': (lambda: LGBMRegressor(random_state=SEMILLA, n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True),
                 {'n_estimators': [200, 400, 800], 'num_leaves': [7, 15, 31], 'learning_rate': [0.02, 0.05, 0.1],
                  'min_child_samples': [10, 20, 40], 'subsample': [0.7, 1.0], 'subsample_freq': [1],
                  'colsample_bytree': [0.7, 1.0]}),
}


def metricas(real, prediccion):
    return {'MAE': float(mean_absolute_error(real, prediccion)),
            'RMSE': float(np.sqrt(mean_squared_error(real, prediccion))),
            'R2': float(r2_score(real, prediccion))}


def baselines(conjunto):
    """Persistencia: Frio(D+1) = Frio(D). Media móvil: promedio de Frio entre D-6 y D."""
    return {'Persistencia': conjunto['frio'], 'Media movil 7 dias': conjunto['frio_media_7']}


def combinaciones(espacio):
    if np.prod([len(v) for v in espacio.values()]) <= COMBINACIONES_POR_MODELO:
        return list(ParameterGrid(espacio))
    return list(ParameterSampler(espacio, n_iter=COMBINACIONES_POR_MODELO, random_state=SEMILLA))


def crear_pipeline(nombre, hiperparametros):
    modelo = ESPACIOS[nombre][0]().set_params(**hiperparametros)
    return Pipeline(preprocesador() + [('modelo', modelo)])


def commit_actual():
    """Hash del commit con el que se entrena. Falla si el código o los datos procesados versionados tienen cambios sin commitear."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
        cambios = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--', 'src', 'data/processed', 'data/checksums.json'],
                                 cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit('No se pudo leer el commit actual: el proyecto tiene que estar en un repositorio git.')
    if cambios:
        raise SystemExit(f'Hay cambios sin commitear en el código o en los datos procesados:\n{cambios}\n'
                         'Commitearlos antes de entrenar, para que el registro apunte al commit correcto.')
    return commit


class Registro:
    """Agrega filas a results/experiment_logs.csv."""

    columnas = ['id_experimento', 'timestamp', 'modelo', 'hiperparametros', 'conjunto', 'MAE', 'RMSE', 'R2',
                'n_variables', 'git_commit']

    def __init__(self, commit, n_variables):
        self.commit = commit
        self.n_variables = n_variables
        self.inicio = datetime.now().strftime('%Y%m%d-%H%M%S')
        self.contador = 0

    def agregar(self, modelo, hiperparametros, conjunto, valores):
        self.contador += 1
        fila = {'id_experimento': f'{self.inicio}-{self.contador:03d}', 'timestamp': datetime.now().isoformat(timespec='seconds'),
                'modelo': modelo, 'hiperparametros': json.dumps(hiperparametros, sort_keys=True), 'conjunto': conjunto,
                **{k: round(v, 4) for k, v in valores.items()}, 'n_variables': self.n_variables, 'git_commit': self.commit}
        pd.DataFrame([fila], columns=self.columnas).to_csv(LOG, mode='a', header=not LOG.exists(), index=False)


def cargar_datos():
    datos = pd.read_csv(PROCESADOS / 'dataset_final.csv', parse_dates=['fecha']).set_index('fecha')
    linaje = json.loads((PROCESADOS / 'data_lineage.json').read_text(encoding='utf-8'))
    return datos, linaje['variables_seleccionadas']


def buscar_hiperparametros(train, val, variables, registro):
    resultados = []
    for nombre, (_, espacio) in ESPACIOS.items():
        for hiperparametros in combinaciones(espacio):
            pipe = crear_pipeline(nombre, hiperparametros).fit(train[variables], train['objetivo'])
            valores = metricas(val['objetivo'], pipe.predict(val[variables]))
            registro.agregar(nombre, hiperparametros, 'validation', valores)
            resultados.append({'modelo': nombre, 'hiperparametros': hiperparametros, **valores})
    return pd.DataFrame(resultados).sort_values('MAE').reset_index(drop=True)


def estabilidad_temporal(nombre, hiperparametros, datos, variables):
    """MAE del modelo elegido en 5 cortes de TimeSeriesSplit sobre train+validation."""
    maes = []
    for idx_train, idx_val in TimeSeriesSplit(n_splits=5).split(datos):
        parte_train, parte_val = datos.iloc[idx_train], datos.iloc[idx_val]
        pipe = crear_pipeline(nombre, hiperparametros).fit(parte_train[variables], parte_train['objetivo'])
        maes.append(mean_absolute_error(parte_val['objetivo'], pipe.predict(parte_val[variables])))
    return [float(m) for m in maes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', default='1.0.0', help='Versión semántica del modelo (MAYOR.MENOR.PARCHE).')
    args = parser.parse_args()

    commit = commit_actual()
    datos, variables = cargar_datos()
    train, val, test = dividir_temporal(datos)
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    registro = Registro(commit, len(variables))

    for conjunto, parte in [('validation', val), ('test', test)]:
        for nombre, prediccion in baselines(parte).items():
            registro.agregar(nombre, {}, conjunto, metricas(parte['objetivo'], prediccion))

    busqueda = buscar_hiperparametros(train, val, variables, registro)
    mejor = busqueda.iloc[0]
    print('Mejores combinaciones en validation:')
    print(busqueda.head(10).to_string())

    train_val = pd.concat([train, val])
    maes_folds = estabilidad_temporal(mejor['modelo'], mejor['hiperparametros'], train_val, variables)

    final = crear_pipeline(mejor['modelo'], mejor['hiperparametros']).fit(train_val[variables], train_val['objetivo'])
    metricas_test = metricas(test['objetivo'], final.predict(test[variables]))
    registro.agregar(mejor['modelo'], mejor['hiperparametros'], 'test (modelo final, train+validation)', metricas_test)
    baselines_test = {n: metricas(test['objetivo'], p)['MAE'] for n, p in baselines(test).items()}

    ruta = Path('models') / f'modelo_v{args.version}.pkl'
    joblib.dump(final, RAIZ / ruta, compress=3)
    entradas = json.loads(REGISTRO.read_text(encoding='utf-8')) if REGISTRO.exists() else {}
    entradas[args.version] = {
        'version': args.version,
        'modelo': mejor['modelo'],
        'hiperparametros': mejor['hiperparametros'],
        'variables': variables,
        'metricas_validacion': {k: float(mejor[k]) for k in ['MAE', 'RMSE', 'R2']},
        'mae_folds_timeseriessplit': maes_folds,
        'metricas_test': metricas_test,
        'mae_baselines_test': baselines_test,
        'entrenado_con': f'train + validation ({train_val.index.min().date()} a {train_val.index.max().date()})',
        'path': ruta.as_posix(),
        'git_commit': commit,
        'fecha_entrenamiento': datetime.now().isoformat(timespec='seconds'),
        'semilla': SEMILLA,
    }
    REGISTRO.write_text(json.dumps(entradas, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f"\nModelo elegido: {mejor['modelo']} {mejor['hiperparametros']} | MAE validation {mejor['MAE']:.1f}")
    print(f'MAE en los folds de TimeSeriesSplit: {np.round(maes_folds, 1)} | desvío {np.std(maes_folds):.1f}')
    print(f"Test: modelo {metricas_test['MAE']:.1f} | " + ' | '.join(f'{n} {v:.1f}' for n, v in baselines_test.items()))
    print(f'Guardado en {ruta} y registrado como versión {args.version} (commit {commit[:7]}).')


if __name__ == '__main__':
    main()
