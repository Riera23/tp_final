"""Preprocesamiento: unificación de libros, cierre diario, limpieza, variables, selección y división temporal.

Uso: python src/preprocessing_pipeline.py              (genera data/processed/)
     python src/preprocessing_pipeline.py --verificar  (compara los .xlsx con data/checksums.json)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auxiliar_functions import (COLUMNAS_OPCIONALES, HOJAS_REQUERIDAS, OBJETIVO, SEMILLA, RecorteIQR, cierre_diario,
                                dias_sin_reinicio, huella, leer_hojas)

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / 'data'
PROCESADOS = DATOS / 'processed'
UMBRAL_CORRELACION_OBJETIVO = 0.98
PROPORCIONES = (0.70, 0.15, 0.15)

NOMBRES = {
    'Frio (Kw)': 'frio', 'Planta (Kw)': 'planta', 'Elaboracion (Kw)': 'elaboracion', 'Bodega (Kw)': 'bodega',
    'Cocina (Kw)': 'cocina', 'Envasado (Kw)': 'envasado', 'Servicios (Kw)': 'servicios', 'Sala Maq (Kw)': 'sala_maq',
    'Aire (Kw)': 'aire', 'Hl de Mosto': 'hl_mosto', 'Hl Cerveza Cocina': 'hl_cocina', 'Hl Producido Bodega': 'hl_bodega',
    'Hl Cerveza Filtrada': 'hl_filtrada', 'Hl Cerveza Envasada': 'hl_envasada', 'Cocimientos Diarios': 'cocimientos',
    'EE Frio / Hl': 'frio_por_hl', 'EE Planta / Hl': 'planta_por_hl', 'Meta EE Frio': 'meta_frio_por_hl',
    'Meta EE Planta': 'meta_planta_por_hl',
}
CALENDARIO = ['dia_semana', 'fin_de_semana', 'mes']


def cargar_libro(ruta):
    """Lee un libro y devuelve una fila por fecha con los cierres de las 23:59 y la validez del día."""
    hojas = leer_hojas(ruta)
    partes = []
    for hoja, tabla in hojas.items():
        columnas = [c for c in tabla.columns if c not in ('DIA', 'HORA')]
        diario = cierre_diario(tabla, columnas)
        if hoja == 'Consolidado EE':
            sin_reinicio = dias_sin_reinicio(tabla)
            diario['sin_reinicio'] = diario.index.isin(sin_reinicio)
            partes.append(diario)
        else:
            partes.append(diario[columnas])
    diario = pd.concat(partes, axis=1)
    for opcional in COLUMNAS_OPCIONALES['Consolidado KPI']:
        if opcional not in diario.columns:
            diario[opcional] = np.nan
    # Ningún área puede consumir en el día más que la planta completa.
    areas = [c for c in HOJAS_REQUERIDAS['Consolidado EE'] if c != 'Planta (Kw)']
    diario[areas] = diario[areas].mask(diario[areas].gt(diario['Planta (Kw)'], axis=0))
    diario['valido'] = diario['lecturas'].between(24, 25) & diario['tiene_2359'] & ~diario['sin_reinicio']
    medidas = [c for c in NOMBRES if c in diario.columns]
    diario.loc[~diario['valido'], medidas] = np.nan
    return diario.rename(columns=NOMBRES)


def unificar(rutas):
    """Une los libros. En las fechas repetidas se queda con el día válido del libro que empieza más tarde."""
    libros = []
    for ruta in rutas:
        diario = cargar_libro(ruta)
        diario['archivo'] = Path(ruta).name
        diario['inicio_archivo'] = diario.index.min()
        libros.append(diario)
    todos = pd.concat(libros).rename_axis('fecha').reset_index()

    resumen = {}
    repetidas = todos.groupby('fecha').filter(lambda g: len(g) > 1)
    resumen['fechas_en_mas_de_un_archivo'] = int(repetidas['fecha'].nunique())
    comparables = repetidas[repetidas['valido']].groupby('fecha')['frio'].agg(['min', 'max', 'count'])
    comparables = comparables[comparables['count'] > 1]
    resumen['fechas_repetidas_comparables'] = int(len(comparables))
    resumen['fechas_repetidas_con_frio_distinto'] = int((comparables['max'] - comparables['min'] > 0.5).sum())

    todos = todos.sort_values(['fecha', 'valido', 'inicio_archivo'], ascending=[True, False, False])
    unificado = todos.drop_duplicates('fecha').set_index('fecha').sort_index()
    resumen['dias_totales'] = int(len(unificado))
    resumen['dias_mas_de_25_lecturas'] = int((unificado['lecturas'] > 25).sum())
    resumen['dias_menos_de_24_lecturas'] = int((unificado['lecturas'] < 24).sum())
    resumen['dias_sin_2359'] = int((~unificado['tiene_2359']).sum())
    resumen['dias_sin_reinicio'] = int(unificado['sin_reinicio'].sum())
    resumen['dias_validos'] = int(unificado['valido'].sum())
    return unificado.drop(columns=['inicio_archivo']), resumen


def construir_variables(diario):
    """Variables del día D y objetivo Frio(D+1), sobre un calendario sin huecos."""
    calendario = pd.date_range(diario.index.min(), diario.index.max(), freq='D', name='fecha')
    d = diario.reindex(calendario)
    v = pd.DataFrame(index=calendario)

    for columna in ['frio', 'planta', 'elaboracion', 'bodega', 'cocina', 'envasado', 'servicios', 'sala_maq', 'aire',
                    'hl_mosto', 'hl_cocina', 'hl_bodega', 'hl_filtrada', 'hl_envasada', 'cocimientos']:
        v[columna] = d[columna]
    frio = d['frio']
    v['frio_lag_1'] = frio.shift(1)
    v['frio_lag_2'] = frio.shift(2)
    v['frio_lag_7'] = frio.shift(7)
    v['frio_media_3'] = frio.rolling(3, min_periods=2).mean()
    v['frio_media_7'] = frio.rolling(7, min_periods=4).mean()
    v['frio_media_30'] = frio.rolling(30, min_periods=15).mean()
    v['frio_desvio_7'] = frio.rolling(7, min_periods=4).std()
    v['frio_cambio_diario'] = frio - frio.shift(1)
    v['hl_mosto_media_7'] = d['hl_mosto'].rolling(7, min_periods=4).mean()
    v['hl_bodega_media_7'] = d['hl_bodega'].rolling(7, min_periods=4).mean()

    planta = d['planta'].replace(0, np.nan)
    v['ratio_frio_planta'] = d['frio'] / planta
    v['ratio_bodega_planta'] = d['bodega'] / planta
    v['ratio_elaboracion_planta'] = d['elaboracion'] / planta
    v['eficiencia_frio'] = d['frio_por_hl'] / d['meta_frio_por_hl'].replace(0, np.nan)
    v['eficiencia_planta'] = d['planta_por_hl'] / d['meta_planta_por_hl'].replace(0, np.nan)

    v['frio_x_hl_mosto'] = d['frio'] * d['hl_mosto'] / 1e6
    v['hl_mosto_x_hl_bodega'] = d['hl_mosto'] * d['hl_bodega'] / 1e6

    v['dia_semana'] = calendario.day_of_week
    v['fin_de_semana'] = (calendario.day_of_week >= 5).astype(int)
    v['mes'] = calendario.month
    v = v.replace([np.inf, -np.inf], np.nan)

    v['objetivo'] = frio.shift(-1)
    return v


def filas_de_prediccion(variables):
    """Días con cierre válido: son los días D para los que se predice D+1."""
    return variables[variables['frio'].notna()]


def filas_de_entrenamiento(variables):
    return filas_de_prediccion(variables).dropna(subset=['objetivo'])


def dividir_temporal(datos, proporciones=PROPORCIONES):
    """Train: el tramo más antiguo; validation y test: los siguientes, en orden."""
    datos = datos.sort_index()
    n = len(datos)
    fin_train = int(round(n * proporciones[0]))
    fin_val = fin_train + int(round(n * proporciones[1]))
    return datos.iloc[:fin_train], datos.iloc[fin_train:fin_val], datos.iloc[fin_val:]


def efecto_semanal(train):
    """Efecto del día de la semana sobre el objetivo, medido solo con train."""
    grupos = [g['objetivo'].values for _, g in train.groupby(train.index.day_of_week)]
    anova = stats.f_oneway(*grupos)
    laborable = train.loc[train.index.day_of_week < 5, 'objetivo']
    fin = train.loc[train.index.day_of_week >= 5, 'objetivo']
    welch = stats.ttest_ind(laborable, fin, equal_var=False)
    medias = train.groupby(train.index.day_of_week)['objetivo'].mean()
    return {'p_anova_dia_semana': float(anova.pvalue), 'p_welch_fin_de_semana': float(welch.pvalue),
            'diferencia_fin_de_semana_kw': float(fin.mean() - laborable.mean()),
            'rango_medias_por_dia_kw': float(medias.max() - medias.min()),
            'desvio_objetivo_kw': float(train['objetivo'].std())}


def preprocesador():
    return [('imputacion', SimpleImputer(strategy='median', keep_empty_features=True)), ('recorte', RecorteIQR(k=3.0)), ('escalado', StandardScaler())]


def seleccionar_variables(train, candidatas):
    """Dos métodos ajustados solo con train: importancia de Random Forest y Lasso con validación temporal."""
    X, y = train[candidatas], train['objetivo']
    bosque = make_pipeline(SimpleImputer(strategy='median'),
                           RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=SEMILLA, n_jobs=-1))
    bosque.fit(X, y)
    importancia = pd.Series(bosque[-1].feature_importances_, index=candidatas).sort_values(ascending=False)
    acumulada = importancia.cumsum()
    por_bosque = acumulada[acumulada.shift(fill_value=0) < 0.90].index.tolist()

    lasso = Pipeline(preprocesador() + [('modelo', LassoCV(cv=TimeSeriesSplit(n_splits=5), max_iter=50000, random_state=SEMILLA))])
    lasso.fit(X, y)
    coeficientes = pd.Series(lasso[-1].coef_, index=candidatas)
    por_lasso = coeficientes[coeficientes.abs() > 1e-6].index.tolist()

    seleccion = [c for c in candidatas if c in por_bosque and c in por_lasso]
    detalle = {'importancia_rf': importancia.round(4).to_dict(), 'seleccion_rf_90': por_bosque,
               'coeficientes_lasso': coeficientes.round(2).to_dict(), 'alpha_lasso': float(lasso[-1].alpha_),
               'seleccion_lasso': por_lasso, 'seleccion_final': seleccion}
    return seleccion, detalle


def candidatas_y_descartes(train):
    """Descarta por evidencia medida en train: variables casi idénticas al Frio del mismo día y calendario sin efecto."""
    columnas = [c for c in train.columns if c != 'objetivo']
    correlacion = train[columnas].corrwith(train['frio']).abs()
    casi_iguales = [c for c in correlacion[correlacion > UMBRAL_CORRELACION_OBJETIVO].index if c != 'frio']
    semanal = efecto_semanal(train)
    sin_efecto_semanal = semanal['p_anova_dia_semana'] > 0.05 and semanal['p_welch_fin_de_semana'] > 0.05
    descartes = {'correlacion_mayor_098_con_frio_del_dia': {c: round(float(correlacion[c]), 4) for c in casi_iguales},
                 'calendario_semanal': ['dia_semana', 'fin_de_semana'] if sin_efecto_semanal else [],
                 'efecto_semanal': semanal}
    fuera = set(casi_iguales) | set(descartes['calendario_semanal'])
    return [c for c in columnas if c not in fuera], descartes


def libros_disponibles(carpeta=DATOS):
    rutas = sorted(p for p in Path(carpeta).glob('*.xlsx') if not p.name.startswith('~$'))
    if not rutas:
        raise FileNotFoundError(f'No hay archivos .xlsx en {carpeta}. Ver la sección Datos del README.')
    return rutas


def verificar_checksums():
    """Compara los .xlsx de data/ con los SHA-256 versionados en data/checksums.json."""
    esperados = json.loads((DATOS / 'checksums.json').read_text(encoding='utf-8'))
    correctos = True
    for clave, sha in esperados.items():
        ruta = RAIZ / clave
        if not ruta.exists():
            print(f'FALTA      {clave}')
            correctos = False
        elif huella(ruta) != sha:
            print(f'DISTINTO   {clave}')
            correctos = False
        else:
            print(f'OK         {clave}')
    return correctos


def main():
    if '--verificar' in sys.argv:
        sys.exit(0 if verificar_checksums() else 1)
    rutas = libros_disponibles()
    checksums = {f'data/{r.name}': huella(r) for r in rutas}
    diario, resumen = unificar(rutas)
    variables = construir_variables(diario)
    datos = filas_de_entrenamiento(variables)
    train, val, test = dividir_temporal(datos)
    candidatas, descartes = candidatas_y_descartes(train)
    seleccion, detalle = seleccionar_variables(train, candidatas)

    PROCESADOS.mkdir(parents=True, exist_ok=True)
    salida = PROCESADOS / 'dataset_final.csv'
    datos.reset_index().to_csv(salida, index=False, float_format='%.6f', lineterminator='\n')
    checksums['data/processed/dataset_final.csv'] = huella(salida)
    (DATOS / 'checksums.json').write_text(json.dumps(checksums, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    linaje = {
        'script': 'src/preprocessing_pipeline.py',
        'fecha': datetime.now().strftime('%Y-%m-%d'),
        'fuentes': {r.name: checksums[f'data/{r.name}'] for r in rutas},
        'pasos': [
            'Lectura de las hojas Consolidado EE, Consolidado Produccion y Consolidado KPI por nombre de hoja y de columna.',
            'Valores no numéricos (#VALUE!, #DIV/0!), negativos o mayores o iguales a 1e6 se reemplazan por NaN.',
            'Cierres de un área de Consolidado EE mayores que el de la planta completa del mismo día se reemplazan por NaN.',
            'Cierre diario: registro de las 23:59 de cada fecha (no se usa el de las 23:00).',
            'Día inválido si tiene menos de 24 o más de 25 lecturas, si no tiene registro 23:59 o si el totalizador '
            'de Frio no arranca en cero o baja durante el día; sus valores se dejan en NaN.',
            'Fechas repetidas entre libros: se conserva el día válido del libro que empieza más tarde.',
            'Calendario reindexado día por día, para que shift(-1) sea el día siguiente real.',
            'objetivo = frio.shift(-1); lags, medias móviles, ratios, eficiencias contra meta, interacciones y calendario.',
            'Se conservan los días D con Frio(D) y Frio(D+1) válidos.',
            'División temporal 70/15/15; descartes y selección ajustados solo con train.',
            'Imputación, recorte de extremos (3 IQR) y escalado dentro del Pipeline del modelo, ajustados con train.',
        ],
        'resumen_unificacion': resumen,
        'descartes': descartes,
        'seleccion': detalle,
        'variables_seleccionadas': seleccion,
        'division': {nombre: {'filas': len(parte), 'desde': str(parte.index.min().date()), 'hasta': str(parte.index.max().date())}
                     for nombre, parte in [('train', train), ('validation', val), ('test', test)]},
        'shape_dataset_final': list(datos.shape),
        'semilla': SEMILLA,
    }
    (PROCESADOS / 'data_lineage.json').write_text(json.dumps(linaje, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'dataset_final.csv: {datos.shape[0]} días, {datos.shape[1]} columnas')
    print(f'Train {train.shape}, validation {val.shape}, test {test.shape}')
    print('Variables seleccionadas:', seleccion)


if __name__ == '__main__':
    main()
