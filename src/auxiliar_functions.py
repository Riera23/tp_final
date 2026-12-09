import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SEMILLA = 42
OBJETIVO = 'Frio (Kw)'
VALOR_IMPOSIBLE = 1e6

# Columnas que se usan para construir las variables. Se buscan por nombre, nunca por posición.
HOJAS_REQUERIDAS = {
    'Consolidado EE': ['Frio (Kw)', 'Planta (Kw)', 'Elaboracion (Kw)', 'Bodega (Kw)', 'Cocina (Kw)', 'Envasado (Kw)',
                       'Servicios (Kw)', 'Sala Maq (Kw)', 'Aire (Kw)'],
    'Consolidado Produccion': ['Hl de Mosto', 'Hl Cerveza Cocina', 'Hl Producido Bodega', 'Hl Cerveza Filtrada',
                               'Hl Cerveza Envasada', 'Cocimientos Diarios'],
    'Consolidado KPI': ['EE Frio / Hl', 'EE Planta / Hl'],
}
# Las metas no existen en todos los libros: si faltan, la eficiencia queda vacía y la imputa el pipeline.
COLUMNAS_OPCIONALES = {'Consolidado KPI': ['Meta EE Frio', 'Meta EE Planta']}
COLUMNAS_FECHA = ['DIA', 'HORA']


def huella(ruta: Path, algoritmo: str = 'sha256', bloque: int = 1 << 20) -> str:
    """Devuelve el resumen hexadecimal del archivo, leyendolo de a 1 MiB."""
    h = hashlib.new(algoritmo)
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(bloque), b''):
            h.update(trozo)
    return h.hexdigest()


def leer_hojas(ruta, hojas=None, opcionales=None):
    """Lee las hojas pedidas de un libro y verifica que estén las columnas necesarias."""
    hojas = HOJAS_REQUERIDAS if hojas is None else hojas
    opcionales = COLUMNAS_OPCIONALES if opcionales is None else opcionales
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f'No existe el archivo {ruta}')
    libro = pd.ExcelFile(ruta)
    disponibles = {nombre.strip(): nombre for nombre in libro.sheet_names}
    faltan_hojas = [h for h in hojas if h not in disponibles]
    if faltan_hojas:
        raise ValueError(f'Al archivo {ruta.name} le faltan las hojas: {faltan_hojas}')

    leidas = {}
    faltan_columnas = {}
    for hoja, columnas in hojas.items():
        tabla = libro.parse(disponibles[hoja])
        tabla.columns = [str(c).strip() for c in tabla.columns]
        faltan = [c for c in COLUMNAS_FECHA + columnas if c not in tabla.columns]
        if faltan:
            faltan_columnas[hoja] = faltan
            continue
        extra = [c.strip() for c in opcionales.get(hoja, [])]
        presentes = [c for c in extra if c in tabla.columns]
        leidas[hoja] = tabla[COLUMNAS_FECHA + columnas + presentes].copy()
    if faltan_columnas:
        detalle = '; '.join(f"hoja '{h}': {c}" for h, c in faltan_columnas.items())
        raise ValueError(f'Al archivo {ruta.name} le faltan columnas. {detalle}')
    return leidas


def a_numerico(tabla, columnas):
    """Convierte a número (los #VALUE! y #DIV/0! quedan NaN) y anula los valores imposibles."""
    tabla = tabla.copy()
    for c in columnas:
        valores = pd.to_numeric(tabla[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        tabla[c] = valores.mask((valores < 0) | (valores >= VALOR_IMPOSIBLE))
    return tabla


def cierre_diario(tabla, columnas):
    """Devuelve una fila por fecha con el totalizador de las 23:59 y los indicadores de calidad del día."""
    tabla = tabla.copy()
    tabla['fecha'] = pd.to_datetime(tabla['DIA'], errors='coerce').dt.normalize()
    tabla['hora'] = pd.to_timedelta(tabla['HORA'].astype(str), errors='coerce')
    tabla = tabla.dropna(subset=['fecha', 'hora'])
    tabla = a_numerico(tabla, columnas)

    lecturas = tabla.groupby('fecha').size().rename('lecturas')
    es_cierre = tabla['hora'].between(pd.Timedelta(hours=23, minutes=59), pd.Timedelta(hours=23, minutes=59, seconds=59))
    cierre = tabla[es_cierre].groupby('fecha')[columnas].last()
    diario = lecturas.to_frame().join(cierre)
    diario['tiene_2359'] = diario.index.isin(cierre.index)
    return diario


def dias_sin_reinicio(tabla, columna=OBJETIVO, tolerancia=0.01):
    """Fechas cuyo totalizador no arranca en cero o baja durante el día (más de 1 % del cierre)."""
    tabla = tabla.copy()
    tabla['fecha'] = pd.to_datetime(tabla['DIA'], errors='coerce').dt.normalize()
    tabla['hora'] = pd.to_timedelta(tabla['HORA'].astype(str), errors='coerce')
    tabla = tabla.dropna(subset=['fecha', 'hora']).sort_values(['fecha', 'hora'], kind='stable')
    tabla = a_numerico(tabla, [columna])
    grupos = tabla.groupby('fecha')[columna]
    maximo = grupos.max()
    inicio = grupos.first()
    caida = grupos.apply(lambda s: (s.cummax() - s).max())
    sin_reinicio = (inicio > tolerancia * maximo) | (caida > tolerancia * maximo)
    return sin_reinicio[sin_reinicio].index


class RecorteIQR(BaseEstimator, TransformerMixin):
    """Recorta cada columna a [Q1 - k*IQR, Q3 + k*IQR] con límites aprendidos en el ajuste."""

    def __init__(self, k=3.0):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        # Con IQR nulo (variables binarias o casi constantes) no se recorta.
        self.inferior_ = np.where(iqr > 0, q1 - self.k * iqr, -np.inf)
        self.superior_ = np.where(iqr > 0, q3 + self.k * iqr, np.inf)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.inferior_, self.superior_)

    def get_feature_names_out(self, input_features=None):
        return input_features
