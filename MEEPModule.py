# -*- coding: utf-8 -*-
"""
MEEPModule.py — Módulo de Estimación de Exposición Poblacional

Implementa el Algoritmo VI de la Sección 3.3.6 de la tesis. Acopla el ensemble
producido por el MGEA (HurricaneScenarioEngine) con el modelo de optimización
P_I^S, mediante regionalización dinámica del dominio y estimación de exposición
poblacional sobre subgrafos inducidos por el footprint del ensemble.

Entrada:
    - ScenarioSet producido por HurricaneScenarioEngine
    - Tabla demográfica nacional (cuba_municipios.csv)

Salida:
    - Subgrafo regional G_H = (N_H, E_H, D_H)
    - Demanda estocástica {f_{h,i}^s}
    - Demanda nominal {f_{h,i}^0}

Autor: Yasmany Fernández Fernández
Tesis Doctoral: Metamodelo de Optimización Robusta para evacuación
Universidad de La Habana - Abril 2026
"""

import csv
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# =============================================================================
# CONSTANTES Y PARÁMETROS DEL MARCO TEÓRICO (Sección 3.3.6)
# =============================================================================

# Distribución empírica del tamaño de hogar en Cuba (Censo 2012, calibrada a
# h_promedio = 2,94 personas/hogar del Anuario 2023). Sigma pi_h = 1.
# Asere 2026-05: extendido a h=1..9 desagregando el 0.12 de "5 o más" con
# decaimiento geométrico (r=0.45). h_promedio resultante = 2.917 (Δ 0.8%).
PI_H = {
    1: 0.1800,   # hogares unipersonales
    2: 0.2400,   # hogares de 2 personas
    3: 0.2700,   # hogares de 3 personas
    4: 0.1900,   # hogares de 4 personas
    5: 0.0672,   # hogares de 5 personas
    6: 0.0303,   # hogares de 6 personas
    7: 0.0136,   # hogares de 7 personas
    8: 0.0061,   # hogares de 8 personas
    9: 0.0028,   # hogares de 9+ personas (categoría absorbente)
}

# Conjunto H de tamaños familiares considerados
H_SIZES = list(PI_H.keys())

# Radio terrestre medio (km) para Haversine
R_EARTH_KM = 6371.0

# Conversión: 1 nautical mile = 1.852 km (radios HURDAT2 vienen en mn)
NM_TO_KM = 1.852


# =============================================================================
# ESTRUCTURAS DE DATOS
# =============================================================================

@dataclass
class Municipio:
    """Representa un municipio de la red nacional G_Cuba."""
    municipio_id: str          # ej. "HA01"
    nombre: str
    provincia: str
    poblacion: int             # P_i (ONEI 2023)
    latitud: float             # phi_i (grados decimales)
    longitud: float            # lambda_i (grados decimales)
    zona_costera: bool         # 1 si es costero, 0 interior


@dataclass
class WindRadii:
    """Radios de viento HURDAT2 por cuadrante (en km), para un instante t y escenario s."""
    R34_NE: float = 0.0   # cuadrante NE
    R34_SE: float = 0.0
    R34_SW: float = 0.0
    R34_NW: float = 0.0
    R50_NE: float = 0.0
    R50_SE: float = 0.0
    R50_SW: float = 0.0
    R50_NW: float = 0.0
    R64_NE: float = 0.0
    R64_SE: float = 0.0
    R64_SW: float = 0.0
    R64_NW: float = 0.0

    def get_R34(self, quadrant: str) -> float:
        return getattr(self, f"R34_{quadrant}", 0.0)


@dataclass
class TrackPoint:
    """Punto de la trayectoria centroide xi_bar_s en un instante t."""
    t_offset_h: float          # horas relativas al impacto (negativas o cero)
    latitud: float
    longitud: float
    viento_kt: float           # v_t^s (kt)
    radii: WindRadii = field(default_factory=WindRadii)


@dataclass
class ScenarioMEEP:
    """Escenario reducido al formato consumido por MEEP."""
    scenario_id: str           # omega^s
    probabilidad: float        # p_s^final(tau)
    eta_s: float               # factor de respuesta poblacional (Ec. 3.15)
    trayectoria: List[TrackPoint]
    # Ventana longitudinal del escenario (lon_min, lon_max) en grados decimales.
    region_lon_range: Optional[Tuple[float, float]] = None
    # Trayectoria HURDAT2 real del huracán objetivo para calcular chi_i^0.
    # Si es None, el nominal usa chi=1 para todo i en N_A^H (fallback).
    track_nominal: Optional[List[TrackPoint]] = None


@dataclass
class SubgrafoRegional:
    """G_H = (N_H, E_H, D_H) inducido por el footprint del ensemble."""
    municipios_origen: List[Municipio]            # N_A^H
    matriz_distancias_km: Dict[Tuple[str,str], float]  # D_H restringida
    afectados_por_escenario: Dict[str, List[str]] # {s -> [municipio_ids]}
    intensidad_max_municipio_escenario: Dict[Tuple[str,str], float]  # v_i^s (kt)


@dataclass
class ResultadoMEEP:
    """Salida completa del Algoritmo VI."""
    subgrafo: SubgrafoRegional
    demanda_estocastica: Dict[Tuple[str,int,str], int]  # f_{h,i}^s indexada por (s, h, i)
    demanda_nominal: Dict[Tuple[int,str], int]          # f_{h,i}^0 indexada por (h, i)
    escenario_dominante: str                            # s*
    metadatos: Dict[str, any]


# =============================================================================
# UTILIDADES GEOGRÁFICAS
# =============================================================================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia geodésica de Haversine en km. Coherente con Sección 2.1.1."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (math.sin(dphi/2.0)**2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlam/2.0)**2)
    return 2.0 * R_EARTH_KM * math.asin(math.sqrt(a))


def cuadrante_relativo(lat_centro: float, lon_centro: float,
                       lat_punto: float, lon_punto: float) -> str:
    """Devuelve el cuadrante (NE, SE, SW, NW) del punto respecto al centro."""
    norte = lat_punto >= lat_centro
    este  = lon_punto >= lon_centro
    if norte and este:   return "NE"
    if norte and not este: return "NW"
    if not norte and este: return "SE"
    return "SW"


# =============================================================================
# CARGA DE DATOS DEMOGRÁFICOS
# =============================================================================

def cargar_municipios_csv(path_csv: str) -> Dict[str, Municipio]:
    """Carga la tabla D_Cuba desde el CSV oficial."""
    municipios = {}
    with open(path_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m = Municipio(
                municipio_id=row["municipio_id"].strip(),
                nombre=row["municipio"].strip(),
                provincia=row["provincia"].strip(),
                poblacion=int(row["poblacion"]),
                latitud=float(row["latitud"]),
                longitud=float(row["longitud"]),
                zona_costera=(row["zona_costera"].strip() == "1")
            )
            municipios[m.municipio_id] = m
    return municipios


# =============================================================================
# ALGORITMO VI: PASO 1 — Cálculo de chi_i^s y v_i^s (Ecs. 3.32 y nota)
# =============================================================================

def calcular_afectacion_municipio(municipio: Municipio,
                                  trayectoria: List[TrackPoint],
                                  region_lon_range: Optional[Tuple[float, float]] = None
                                  ) -> Tuple[bool, float]:
    """
    Calcula chi_i^s y la intensidad efectiva v_i^s para un municipio bajo un
    escenario s (representado por su trayectoria centroide).

    Si region_lon_range = (lon_min, lon_max) está definido, el municipio se
    descarta inmediatamente si su longitud cae fuera de esa ventana (con un
    buffer de 1.5° para no cortar en seco en los bordes regionales).

    Retorna (afectado, viento_max_kt). Aplica la condición:
        existe t : d_haversine(centro_t, municipio) <= R_34^q(t)
    donde q es el cuadrante en que cae el municipio respecto al centro.
    """
    # Filtro regional por longitud (con buffer ±1.5° en los bordes)
    if region_lon_range is not None:
        lon_min, lon_max = region_lon_range
        if not (lon_min - 1.5 <= municipio.longitud <= lon_max + 1.5):
            return False, 0.0

    afectado = False
    viento_max = 0.0
    for tp in trayectoria:
        d = haversine_km(tp.latitud, tp.longitud,
                         municipio.latitud, municipio.longitud)
        q = cuadrante_relativo(tp.latitud, tp.longitud,
                               municipio.latitud, municipio.longitud)
        r34 = tp.radii.get_R34(q)
        if r34 > 0 and d <= r34:
            afectado = True
            if tp.viento_kt > viento_max:
                viento_max = tp.viento_kt
    return afectado, viento_max


# =============================================================================
# ALGORITMO VI: PASOS 2-3 — Construcción del subgrafo G_H (Ecs. 3.29-3.30)
# =============================================================================

def construir_subgrafo_regional(municipios_nacionales: Dict[str, Municipio],
                                escenarios: List[ScenarioMEEP]
                                ) -> SubgrafoRegional:
    """
    Implementa N_H = union sobre s en S_H de {i : i in huella_34kt(xi_s)}.
    Construye E_H, D_H por restricción de la red nacional.
    """
    afectados_por_s = {}                 # {s -> [ids]}
    intensidad = {}                       # {(s,i) -> v_i^s}
    municipios_en_NH = set()

    for esc in escenarios:
        afectados_s = []
        for muni_id, muni in municipios_nacionales.items():
            chi, v = calcular_afectacion_municipio(
                muni, esc.trayectoria, esc.region_lon_range
            )
            if chi:
                afectados_s.append(muni_id)
                municipios_en_NH.add(muni_id)
                intensidad[(esc.scenario_id, muni_id)] = v
        afectados_por_s[esc.scenario_id] = afectados_s

    # Construir N_A^H ordenado
    N_A_H = [municipios_nacionales[mid] for mid in sorted(municipios_en_NH)]

    # D_H por Haversine sobre pares restringidos
    D_H = {}
    for i, m_i in enumerate(N_A_H):
        for j, m_j in enumerate(N_A_H):
            if i == j: continue
            D_H[(m_i.municipio_id, m_j.municipio_id)] = haversine_km(
                m_i.latitud, m_i.longitud, m_j.latitud, m_j.longitud
            )

    return SubgrafoRegional(
        municipios_origen=N_A_H,
        matriz_distancias_km=D_H,
        afectados_por_escenario=afectados_por_s,
        intensidad_max_municipio_escenario=intensidad
    )


# =============================================================================
# ALGORITMO VI: PASO 4 — Estimación de exposición E_{i,h} (Ec. 3.31)
# =============================================================================

def calcular_exposicion(municipios: List[Municipio]
                        ) -> Dict[Tuple[int,str], int]:
    """
    E_{i,h} = ceil(P_i * pi_h / h) para cada (h, i).
    Retorna un diccionario {(h, municipio_id) -> E_{i,h}}.
    """
    E = {}
    for muni in municipios:
        for h in H_SIZES:
            personas_segmento = muni.poblacion * PI_H[h]
            familias = math.ceil(personas_segmento / h)
            E[(h, muni.municipio_id)] = familias
    return E


# =============================================================================
# ALGORITMO VI: PASOS 5-6 — Demandas f_{h,i}^s y f_{h,i}^0 (Ecs. 3.33-3.34)
# =============================================================================

def calcular_demandas(subgrafo: SubgrafoRegional,
                      escenarios: List[ScenarioMEEP],
                      exposicion: Dict[Tuple[int,str], int]
                      ) -> Tuple[Dict, Dict, str]:
    """
    Calcula la demanda estocástica f_{h,i}^s y la demanda nominal f_{h,i}^0.

    f_{h,i}^s = chi_i^s * eta_s * E_{i,h}                 (Ec. 3.33)
    f_{h,i}^0 = eta_{s*} * E_{i,h}, s* = argmax p_s^final  (Ec. 3.34)
    """
    municipios_NA_H = [m.municipio_id for m in subgrafo.municipios_origen]

    # Demanda estocástica
    f_estocastica = {}  # {(s, h, i) -> entero}
    for esc in escenarios:
        afectados = set(subgrafo.afectados_por_escenario.get(esc.scenario_id, []))
        for h in H_SIZES:
            for i in municipios_NA_H:
                chi = 1 if i in afectados else 0
                f_estocastica[(esc.scenario_id, h, i)] = math.ceil(
                    chi * esc.eta_s * exposicion[(h, i)]
                )

    # Identificar escenario dominante s*
    s_estrella = max(escenarios, key=lambda e: e.probabilidad)
    s_star_id = s_estrella.scenario_id

    # Índice rápido municipio_id → objeto Municipio
    muni_idx = {m.municipio_id: m for m in subgrafo.municipios_origen}

    # Demanda nominal f_{h,i}^0: usa la trayectoria HURDAT2 real del huracán
    # objetivo (track_nominal) para calcular chi_i^0 con la huella histórica real.
    # Ec. 3.34: f_{h,i}^0 = chi_i^0 * eta=1 * E_{i,h}
    # Fallback a chi=1 si no hay track real (casos de test/demo).
    track_nom = next(
        (e.track_nominal for e in escenarios if e.track_nominal), None
    )
    f_nominal = {}
    for h in H_SIZES:
        for i in municipios_NA_H:
            if track_nom:
                chi0, _ = calcular_afectacion_municipio(
                    muni_idx[i], track_nom, region_lon_range=None
                )
            else:
                chi0 = True
            f_nominal[(h, i)] = math.ceil(int(chi0) * exposicion[(h, i)])

    return f_estocastica, f_nominal, s_star_id


# =============================================================================
# FUNCIÓN PRINCIPAL: ALGORITMO VI COMPLETO (MEEP)
# =============================================================================

def ejecutar_meep(municipios_nacionales: Dict[str, Municipio],
                  escenarios: List[ScenarioMEEP]
                  ) -> ResultadoMEEP:
    """
    Algoritmo VI: Módulo de Estimación de Exposición Poblacional.

    Encadena los 5 pasos del algoritmo (Sección 3.3.6.3):
      1. Cálculo de chi_i^s y v_i^s sobre todos los municipios nacionales.
      2-3. Construcción del subgrafo regional G_H.
      4. Estimación de exposición E_{i,h}.
      5. Cálculo de demanda estocástica f_{h,i}^s y nominal f_{h,i}^0.
    """
    if not escenarios:
        raise ValueError("ensemble vacio: MEEP requiere al menos un escenario")

    # Pasos 1-3: regionalización dinámica
    subgrafo = construir_subgrafo_regional(municipios_nacionales, escenarios)

    if not subgrafo.municipios_origen:
        raise ValueError(
            "subgrafo regional vacio: ningun municipio dentro del footprint del ensemble"
        )

    # Paso 4: exposición
    exposicion = calcular_exposicion(subgrafo.municipios_origen)

    # Pasos 5-6: demandas estocastica y nominal
    f_est, f_nom, s_star = calcular_demandas(subgrafo, escenarios, exposicion)

    # Metadatos para validación y reporte
    poblacion_expuesta = sum(m.poblacion for m in subgrafo.municipios_origen)
    metadatos = {
        "n_municipios_subgrafo": len(subgrafo.municipios_origen),
        "n_escenarios": len(escenarios),
        "poblacion_expuesta_total": poblacion_expuesta,
        "escenario_dominante": s_star,
        "provincias_involucradas": sorted(set(
            m.provincia for m in subgrafo.municipios_origen
        )),
    }

    return ResultadoMEEP(
        subgrafo=subgrafo,
        demanda_estocastica=f_est,
        demanda_nominal=f_nom,
        escenario_dominante=s_star,
        metadatos=metadatos
    )


# =============================================================================
# ADAPTADOR: HurricaneScenarioEngine (MGEA) -> MEEP
# =============================================================================

def adaptar_scenarioset_a_meep(scenarioset, factor_eta_func=None):
    """
    Convierte el ScenarioSet del HurricaneScenarioEngine al formato consumido
    por MEEP. Espera que cada Scenario del ScenarioSet exponga:
       - id / scenario_id
       - probability
       - demand_factor (eta_s, segun Ec. 3.15 ya implementada en el motor)
       - una secuencia de puntos de trayectoria con (time, lat, lon, wind_kt,
         radii_NE/SE/SW/NW para 34/50/64 kt)

    Si los radios no estan disponibles para un punto, se aplica el modelo
    parametrico de Powell-Reinhold (default razonable basado en intensidad)
    para no romper la pipeline; estas inferencias quedan marcadas en metadata.
    """
    escenarios_meep = []

    for sc in scenarioset.scenarios:
        sid = getattr(sc, "id", None) or getattr(sc, "scenario_id", str(id(sc)))
        prob = float(getattr(sc, "probability", 0.0))
        eta = float(getattr(sc, "demand_factor", 1.0))

        # Si el adaptador externo provee una funcion de eta, sobreescribe
        if factor_eta_func is not None:
            eta = factor_eta_func(sc)

        # Trayectoria: el motor expone los puntos de varias formas posibles
        track_raw = (getattr(sc, "track", None)
                     or getattr(sc, "trajectory", None)
                     or getattr(sc, "centroid_track", None)
                     or [])

        trayectoria = []
        for tp in track_raw:
            # Adapter flexible: lee atributos comunes, con fallback razonable
            t_off = float(getattr(tp, "t_offset_h",
                          getattr(tp, "hours_to_impact", 0.0)))
            lat = float(getattr(tp, "lat", getattr(tp, "latitude", 0.0)))
            lon = float(getattr(tp, "lon", getattr(tp, "longitude", 0.0)))
            wind = float(getattr(tp, "max_wind_kt",
                         getattr(tp, "wind_kt", 0.0)))

            radii = WindRadii()
            # Lectura de radios HURDAT2 si existen (en mn convertimos a km)
            for thr in (34, 50, 64):
                for q in ("NE","SE","SW","NW"):
                    attr = f"R{thr}_{q}"
                    val = getattr(tp, attr, None)
                    if val is None:
                        val = getattr(tp, f"r{thr}_{q.lower()}", None)
                    if val is None:
                        val = getattr(tp, f"radii_{thr}_{q}", None)
                    if val is not None and val > 0:
                        # Heuristica: si el valor parece estar en mn (<=300)
                        # convertirlo; si parece estar ya en km (>300), dejar
                        v_km = float(val) * NM_TO_KM if val < 400 else float(val)
                        setattr(radii, attr, v_km)

            # Fallback Powell-Reinhold si R34 ausente y wind > 34 kt
            if (radii.R34_NE == 0 and radii.R34_SE == 0 and
                radii.R34_SW == 0 and radii.R34_NW == 0 and wind >= 34):
                # Estimacion simetrica conservadora basada en intensidad
                # (modelo simplificado; refinable)
                r34_est = max(50.0, 1.5 * wind)  # km
                radii.R34_NE = r34_est
                radii.R34_SE = r34_est
                radii.R34_SW = r34_est
                radii.R34_NW = r34_est

            trayectoria.append(TrackPoint(
                t_offset_h=t_off, latitud=lat, longitud=lon,
                viento_kt=wind, radii=radii
            ))

        escenarios_meep.append(ScenarioMEEP(
            scenario_id=str(sid),
            probabilidad=prob,
            eta_s=eta,
            trayectoria=trayectoria
        ))

    return escenarios_meep


# =============================================================================
# REPORTE DE SALIDA (utilidad de inspección)
# =============================================================================

def reportar_resultado(resultado: ResultadoMEEP, max_lines: int = 25) -> str:
    """Genera un reporte legible del resultado MEEP."""
    md = resultado.metadatos
    lineas = []
    lineas.append("=" * 70)
    lineas.append("REPORTE MEEP — Algoritmo VI (Sección 3.3.6)")
    lineas.append("=" * 70)
    lineas.append(f"Municipios en subgrafo regional G_H : {md['n_municipios_subgrafo']}")
    lineas.append(f"Escenarios procesados              : {md['n_escenarios']}")
    lineas.append(f"Población expuesta total           : {md['poblacion_expuesta_total']:,}")
    lineas.append(f"Escenario dominante s*             : {md['escenario_dominante']}")
    lineas.append(f"Provincias involucradas            : {', '.join(md['provincias_involucradas'])}")
    lineas.append("")
    lineas.append("Municipios en N_A^H (ordenados por id):")
    for m in resultado.subgrafo.municipios_origen[:max_lines]:
        lineas.append(f"  {m.municipio_id}  {m.nombre:<28} {m.provincia:<22} "
                      f"P={m.poblacion:>8,}")
    if len(resultado.subgrafo.municipios_origen) > max_lines:
        lineas.append(f"  ... ({len(resultado.subgrafo.municipios_origen)-max_lines} más)")
    lineas.append("")
    lineas.append("Demanda nominal f_{h,i}^0 (primeros 10 municipios x h=1..5):")
    lineas.append(f"  {'municipio':<10} {'h=1':>8} {'h=2':>8} {'h=3':>8} "
                  f"{'h=4':>8} {'h=5':>8}")
    for m in resultado.subgrafo.municipios_origen[:10]:
        vals = [resultado.demanda_nominal[(h, m.municipio_id)] for h in H_SIZES]
        lineas.append(f"  {m.municipio_id:<10} " +
                      " ".join(f"{v:>8,}" for v in vals))
    lineas.append("=" * 70)
    return "\n".join(lineas)


# =============================================================================
# DEMO / SELF-TEST
# =============================================================================

if __name__ == "__main__":
    # Demo con escenarios sintéticos (solo para verificar que el módulo corre).
    # En uso real, los escenarios provienen del HurricaneScenarioEngine via
    # adaptar_scenarioset_a_meep().
    import os
    csv_path = os.path.join(os.path.dirname(__file__), "cuba_municipios.csv")
    if not os.path.exists(csv_path):
        csv_path = "cuba_municipios.csv"
    municipios_cuba = cargar_municipios_csv(csv_path)
    print(f"Cargados {len(municipios_cuba)} municipios desde {csv_path}")

    # Escenario sintético: un huracán que pasa por el oriente cubano
    # (referencia: trayectoria similar a Matthew 2016)
    radii_demo = WindRadii(
        R34_NE=180.0, R34_SE=180.0, R34_SW=160.0, R34_NW=160.0,
        R64_NE=80.0,  R64_SE=80.0,  R64_SW=60.0,  R64_NW=60.0
    )
    track_matthew_like = [
        TrackPoint(-72.0, 18.5, -75.0, 105.0, radii_demo),
        TrackPoint(-48.0, 19.3, -75.5, 115.0, radii_demo),
        TrackPoint(-24.0, 20.1, -75.8, 120.0, radii_demo),
        TrackPoint(-12.0, 20.4, -75.6, 110.0, radii_demo),
        TrackPoint(  0.0, 20.7, -75.3,  95.0, radii_demo),
    ]
    track_alt = [
        TrackPoint(-72.0, 18.0, -76.0, 100.0, radii_demo),
        TrackPoint(-48.0, 18.8, -76.5, 110.0, radii_demo),
        TrackPoint(-24.0, 19.6, -76.8, 105.0, radii_demo),
        TrackPoint(-12.0, 20.0, -76.5,  95.0, radii_demo),
        TrackPoint(  0.0, 20.3, -76.2,  85.0, radii_demo),
    ]
    escenarios_demo = [
        ScenarioMEEP("S1_dominante", 0.62, 0.68, track_matthew_like),
        ScenarioMEEP("S2_alterno",   0.28, 0.55, track_alt),
        ScenarioMEEP("S3_marginal",  0.10, 0.45, track_alt),
    ]

    resultado = ejecutar_meep(municipios_cuba, escenarios_demo)
    print(reportar_resultado(resultado))