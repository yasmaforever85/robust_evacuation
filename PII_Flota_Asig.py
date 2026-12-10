"""
═══════════════════════════════════════════════════════════════════════════════
PII_Flota_Asig.py - PROBLEMA II: SCHEDULING VEHICULAR (PLEM CON CONSOLIDACIÓN)
═══════════════════════════════════════════════════════════════════════════════

VERSIÓN 3.0 - ENERO 2026 - REFORMULACIÓN SIN Z NI Y

CAMBIOS RESPECTO A VERSIÓN 2.0:
    • Z[v,o] → Indicador derivado OA[v,o] (si múltiples orígenes permitidos)
    • Y[v,d,k] → ELIMINADA, empaquetamiento con pares incompatibles
    • R0, R1 → Reformuladas usando OA derivado
    • R4 → Reformulada con OA
    • R8 → Reformulada: W[r1]+W[r2]≤1 si dest(r1)≠dest(r2)

INNOVACIÓN PRINCIPAL:
    El modelo matemático DECIDE ÓPTIMAMENTE si:
    - Usar un vehículo grande para una ruta CONTENEDORA (y consolidar subrutas)
    - O usar vehículos separados para rutas individuales
    
    Esta decisión emerge de la OPTIMIZACIÓN DE COSTOS, no de heurísticas.

CONCEPTO CLAVE - RELACIONES DE CONTENCIÓN:
    Sea r_corta = [A1, F1] y r_larga = [A1, F1, R1, F2]
    
    r_corta ⊂ r_larga (r_corta es SUBRUTA de r_larga)
    
    Porque la secuencia de r_corta es PREFIJO de r_larga.
    Esto significa que el vehículo ejecutando r_larga PASA POR el destino
    de r_corta (F1) antes de llegar a su destino final (F2).
    
    Por tanto, el vehículo PUEDE dejar pasajeros de r_corta en F1.

RESTRICCIÓN INNOVADORA R2a' (CONSOLIDACIÓN MATEMÁTICA):
    
    ANTES (sin consolidación):
        F_{v,r,k} ≤ f_r · W_{v,r,k}
        
    AHORA (con consolidación):
        F_{v,r,k} ≤ f_r · (W_{v,r,k} + Σ_{r'∈Cont(r)} W_{v,r',k})
        
    Donde Cont(r) = {r' : r ⊂ r'} = rutas que CONTIENEN a r
    
    Esto permite que F_{v,r,k} > 0 si:
    - W_{v,r,k} = 1 (viaje directo), O
    - W_{v,r',k} = 1 para alguna r' que contiene a r (CONSOLIDACIÓN)

BENEFICIOS:
    1. Reducción natural de viajes cuando es óptimo consolidar
    2. Decisión basada en costos reales (fijos, variables, makespan)
    3. Sin heurísticas - matemática pura
    4. Atomicidad familiar garantizada (variable F cuenta familias)

RELACIÓN JERÁRQUICA:
    evac_det = PII^D(PI^D(φ))

@author: Yasmany Fernández Fernández
@date: Enero 2026
═══════════════════════════════════════════════════════════════════════════════
"""

from ortools.linear_solver import pywraplp
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import math
import os
import sys


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTES GEOGRÁFICAS
# ═══════════════════════════════════════════════════════════════════════════
RADIO_TIERRA_KM = 6371.0
FACTOR_AJUSTE_CARRETERA = 1.3


def distancia_haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula distancia geodésica usando fórmula de Haversine."""
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_lat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * 
         math.sin(delta_lon / 2) ** 2)
    c = 2 * math.asin(math.sqrt(a))
    
    return RADIO_TIERRA_KM * c


# ═══════════════════════════════════════════════════════════════════════════
# MATRIZ DE ASIGNACIÓN VEHÍCULO-ORIGEN
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class MatrizAsignacionVO:
    """Matriz Ω[v,o] de asignación vehículo-origen."""
    vehiculos: List[str] = field(default_factory=list)
    origenes: List[str] = field(default_factory=list)
    asignaciones: Dict[Tuple[str, str], bool] = field(default_factory=dict)
    
    def agregar_asignacion(self, vehiculo_id: str, origen: str, permitido: bool = True):
        if vehiculo_id not in self.vehiculos:
            self.vehiculos.append(vehiculo_id)
        if origen not in self.origenes:
            self.origenes.append(origen)
        self.asignaciones[(vehiculo_id, origen)] = permitido
    
    def puede_asignar(self, vehiculo_id: str, origen: str) -> bool:
        # ✅ FIX: Default False cuando hay asignaciones cargadas
        #    Antes: default True → 117 pares fantasma → modelo 3.6× más grande
        #    Ahora: default False → solo pares explícitos del archivo de flota
        if not self.asignaciones:
            return True  # Sin matriz cargada, permitir todo (compatibilidad)
        return self.asignaciones.get((vehiculo_id, origen), False)


# ═══════════════════════════════════════════════════════════════════════════
# CLASE PRINCIPAL: PII_Flota_Asig CON CONSOLIDACIÓN MATEMÁTICA
# ═══════════════════════════════════════════════════════════════════════════
class PII_Flota_Asig:
    """
    Modelo PII^D: Scheduling vehicular con CONSOLIDACIÓN MATEMÁTICA.
    
    El modelo decide óptimamente entre:
    - Usar rutas contenedoras (consolidación)
    - Usar rutas individuales (separación)
    
    La decisión se basa en minimización de costos totales.
    """
    
    MINUTES_PER_UNIT = 15
    
    def __init__(self, rutas_problema_I: dict = None, vehiculos: list = None, 
                 parametros_tiempo: dict = None, rutas: dict = None, 
                 asignacion_vo: dict = None, params: dict = None):
        """
        Constructor compatible con Interfaz.py.
        """
        self.rutas_originales = rutas_problema_I or rutas or {}
        self.vehiculos = vehiculos or []
        
        # Parámetros por defecto
        self.params = {
            'avg_speed_kmh': 40,
            'service_time_per_person': 0.02,
            'minutes_per_unit': 15,
            'horizon_hours': 24,
            'costo_km': 0.5,
            'costo_fijo_base': 100,
            'max_trips_per_vehicle': 10,
            'peso_makespan': 10.0
        }
        
        if parametros_tiempo:
            self.params.update(parametros_tiempo)
        if params:
            self.params.update(params)
        
        # ═══════════════════════════════════════════════════════════════
        # 🔧 CORRECCIÓN: Resolución de aliases UI → interno
        # ═══════════════════════════════════════════════════════════════
        # La UI envía 'time_horizon_hours' pero el modelo usa 'horizon_hours'.
        # Sin esto, el default horizon_hours=24 NUNCA se sobreescribe por la UI.
        # ═══════════════════════════════════════════════════════════════
        _aliases = {
            'time_horizon_hours': 'horizon_hours',
            'fuel_cost_per_km': 'costo_km',
            'makespan_weight': 'peso_makespan',
            'start_hour': 'hora_inicio',
        }
        for alias, canonical in _aliases.items():
            if alias in self.params and canonical in self.params:
                # UI value takes precedence over default
                self.params[canonical] = self.params[alias]
        
        self.MINUTES_PER_UNIT = self.params.get('minutes_per_unit', 15)
        self.UNITS_PER_HOUR = 60 / self.MINUTES_PER_UNIT
        self.max_time_units = int(self.params['horizon_hours'] * self.UNITS_PER_HOUR)
        
        # Estructuras de datos
        self.rutas_procesadas = {}
        self.distancias_rutas = {}
        self.distancias_regreso = {}
        self.duraciones_rutas = {}
        self.origenes_rutas = {}
        self.destinos_rutas = {}
        self.tamanos_familia = {}
        
        # ═══════════════════════════════════════════════════════════════════════
        # 🆕 CONFIGURACIÓN DE RETORNO A ORIGEN POR VEHÍCULO
        # ═══════════════════════════════════════════════════════════════════════
        # Diccionario {vid: bool} que indica si cada vehículo retorna al origen
        # True: Vehículo REGRESA al origen → distancia = 2×d_ida, τ = 2×t_ida + t_serv
        # False: Vehículo SE QUEDA en destino → distancia = d_ida, τ = t_ida + t_serv
        # IMPACTO: ~50% reducción en costo variable y ~40% en duración si no regresa
        # ═══════════════════════════════════════════════════════════════════════
        self.retorna_origen = {}  # {vid: True/False}
        
        # Duraciones alternativas precalculadas
        self.duraciones_con_regreso = {}   # τ_r con regreso (ida + servicio + regreso)
        self.duraciones_sin_regreso = {}   # τ_r sin regreso (ida + servicio)
        
        # 🆕 COMPONENTES de duración por ruta (a velocidad de referencia v_ref),
        # para componer τ_{v,r} con la velocidad propia de cada vehículo.
        # El transporte escala con (v_ref/v_vehiculo); el servicio NO escala.
        self.tiempo_transporte_ida_h = {}   # h de transporte de ida (a v_ref)
        self.tiempo_transporte_reg_h = {}   # h de transporte de regreso (a v_ref)
        self.tiempo_servicio_h = {}         # h de servicio (independiente de velocidad)
        self._v_ref_kmh = self.params.get('avg_speed_kmh', 40)
        
        # 🆕 ESTRUCTURA CLAVE: Relaciones de contención
        self.contenedoras = {}  # contenedoras[r] = [r' : r ⊂ r']
        self.subrutas = {}      # subrutas[r'] = [r : r ⊂ r']
        
        # ⚡ OPTIMIZACIÓN C: Sistema de caché para detección de contención
        self._cache_hash_rutas = None  # Hash de rutas para detectar cambios
        self._contencion_ya_calculada = False  # Flag para evitar recalcular
        
        # Matriz V-O - con manejo seguro de tipos
        origenes = []
        for r in self.rutas_originales.values():
            if isinstance(r, dict):
                origen = r.get('origen', '')
                if origen:
                    origenes.append(origen)
        origenes = list(set(origenes))
        
        self.matriz_vo = MatrizAsignacionVO()
        
        if asignacion_vo:
            for (vid, oid), permitido in asignacion_vo.items():
                self.matriz_vo.agregar_asignacion(vid, oid, permitido)
        else:
            for v in self.vehiculos:
                vid = v['id'] if isinstance(v, dict) else v
                for o in origenes:
                    self.matriz_vo.agregar_asignacion(vid, o, True)
        
        # Compatibilidad con Interfaz.py
        self.rutas_empaquetadas = {}
        self.solver = None
        self.status = None
        self.solucion = None
        self.resultados = None
        self.makespan = 0
        self.costo_total = 0.0
        self.vehiculos_usados = {}
        self.asignaciones = {}
        self.asignaciones_origen = {}
    
    # ═══════════════════════════════════════════════════════════════════════
    # DETECCIÓN DE RELACIONES DE CONTENCIÓN
    # ═══════════════════════════════════════════════════════════════════════
    def _detectar_contencion(self):
        """
        Detecta relaciones de contención entre rutas.
        
        ⚡ OPTIMIZACIÓN C (3 mejoras):
        1. Agrupar por origen (evita O(n²) → O(n²/m) donde m=orígenes)
        2. Evitar duplicados (solo compara i<j)
        3. Comparación rápida de prefijos (slicing vs all())
        
        r1 ⊂ r2 si:
        1. Tienen el mismo origen
        2. La secuencia de r1 es PREFIJO de r2 (prefijo estricto)
           O la secuencia de r1 es IGUAL a r2 (mismo camino, distinto h)
        
        Caso prefijo: destino de r_corta está EN EL CAMINO de r_larga.
        Caso igualdad: misma ruta física, diferente tamaño de familia h.
          Ejemplo: R5(A2→F2,h=1), R6(A2→F2,h=2) → misma ruta, familias
          de distinto tamaño pueden viajar juntas en el mismo viaje.
        """
        # ⚡ CACHÉ: Verificar si ya se calculó con las mismas rutas
        hash_actual = hash(tuple(sorted(self.rutas_procesadas.keys())))
        if self._contencion_ya_calculada and self._cache_hash_rutas == hash_actual:
            print("\n⚡ CACHÉ: Contención ya calculada, reutilizando resultados")
            total_relaciones = sum(len(cont) for cont in self.contenedoras.values())
            return total_relaciones
        
        print("\n📐 DETECTANDO RELACIONES DE CONTENCIÓN (⊂)")
        print("    r_corta ⊂ r_larga ⟺ seq(r_corta) es prefijo de seq(r_larga)")
        print("    r1 ≡ r2 ⟺ seq(r1) == seq(r2) ∧ rid1≠rid2 (mismo camino, distinto h)")
        print("    ⚡ Optimizado: Agrupar por origen para reducir comparaciones")
        
        self.contenedoras = {rid: [] for rid in self.rutas_procesadas}
        self.subrutas = {rid: [] for rid in self.rutas_procesadas}
        
        # ⚡ OPTIMIZACIÓN 1: Agrupar rutas por origen
        # En lugar de comparar TODAS vs TODAS (n²), solo comparamos mismo origen
        rutas_por_origen = {}
        for rid, rinfo in self.rutas_procesadas.items():
            origen = rinfo.get('origen', '')
            if origen not in rutas_por_origen:
                rutas_por_origen[origen] = []
            rutas_por_origen[origen].append((rid, rinfo))
        
        total_relaciones = 0
        total_comparaciones = 0
        
        # Solo comparar rutas con mismo origen
        for origen, rutas_grupo in rutas_por_origen.items():
            if len(rutas_grupo) < 2:
                continue  # Skip si solo hay 1 ruta en este origen
            
            # ⚡ OPTIMIZACIÓN 2: Evitar duplicados (solo i < j)
            for i, (rid1, r1) in enumerate(rutas_grupo):
                seq1 = r1.get('secuencia', [])
                
                for j in range(i + 1, len(rutas_grupo)):
                    rid2, r2 = rutas_grupo[j]
                    seq2 = r2.get('secuencia', [])
                    total_comparaciones += 1
                    
                    # ⚡ OPTIMIZACIÓN 3: Comparación rápida de prefijos
                    # seq1 == seq2[:len(seq1)] es más rápido que all(...)
                    
                    # Verificar si seq1 es prefijo de seq2
                    if len(seq1) < len(seq2):
                        if seq1 == seq2[:len(seq1)]:
                            # r1 ⊂ r2 (r1 es subruta de r2)
                            self.contenedoras[rid1].append(rid2)
                            self.subrutas[rid2].append(rid1)
                            total_relaciones += 1
                    
                    # Verificar si seq2 es prefijo de seq1
                    elif len(seq2) < len(seq1):
                        if seq2 == seq1[:len(seq2)]:
                            # r2 ⊂ r1 (r2 es subruta de r1)
                            self.contenedoras[rid2].append(rid1)
                            self.subrutas[rid1].append(rid2)
                            total_relaciones += 1
                    
                    # 🆕 SECUENCIAS IDÉNTICAS: mismo camino, distinto h
                    # R5(A2→F2,h=1) ≡ R6(A2→F2,h=2) → pueden viajar juntas
                    # Contención MUTUA: cada una es "contenedora" de la otra
                    elif seq1 == seq2:
                        # r1 ≡ r2: contención mutua
                        self.contenedoras[rid1].append(rid2)
                        self.contenedoras[rid2].append(rid1)
                        total_relaciones += 2
        
        # ⚡ GUARDAR EN CACHÉ
        self._cache_hash_rutas = hash_actual
        self._contencion_ya_calculada = True
        
        # Mostrar relaciones encontradas
        print(f"\n   ⚡ Comparaciones realizadas: {total_comparaciones} (vs {len(self.rutas_procesadas)**2} sin optimizar)")
        
        if total_relaciones > 0:
            # Contar tipos
            n_prefijo = 0
            n_mutual = 0
            for rid, cont_list in self.contenedoras.items():
                for rc in cont_list:
                    seq_r = self.rutas_procesadas[rid].get('secuencia', [])
                    seq_c = self.rutas_procesadas[rc].get('secuencia', [])
                    if seq_r == seq_c:
                        n_mutual += 1
                    else:
                        n_prefijo += 1
            n_mutual //= 2  # Mutual relations counted twice
            print(f"   ✅ {total_relaciones} relaciones de contención detectadas:")
            print(f"      Prefijo estricto (r⊂r'): {n_prefijo}")
            print(f"      Secuencia idéntica (r≡r'): {n_mutual} pares")
            
            relaciones_mostradas = 0
            for rid, cont_list in self.contenedoras.items():
                if cont_list and relaciones_mostradas < 10:  # Limitar output
                    ruta = self.rutas_procesadas[rid]
                    seq_str = '→'.join(ruta.get('secuencia', []))
                    print(f"\n   {rid} ({seq_str}) ⊂")
                    for rid_cont in cont_list[:3]:  # Máximo 3 contenedoras por ruta
                        ruta_cont = self.rutas_procesadas[rid_cont]
                        seq_cont = '→'.join(ruta_cont.get('secuencia', []))
                        print(f"      └─ {rid_cont} ({seq_cont})")
                    if len(cont_list) > 3:
                        print(f"      └─ ... y {len(cont_list)-3} más")
                    relaciones_mostradas += 1
            if relaciones_mostradas < len([c for c in self.contenedoras.values() if c]):
                print(f"\n   ... (mostrando solo primeras 10 rutas con contención)")
        else:
            print(f"   ℹ️  No hay relaciones de contención (rutas independientes)")
        
        return total_relaciones
    
    def preprocesar_rutas(self, distancias_arcos: dict, empaquetamiento: Any = None,
                          split_grandes: bool = False, skip_contencion: bool = False, **kwargs):
        """
        Preprocesa las rutas de PI^D y detecta relaciones de contención.
        """
        print("\n" + "=" * 80)
        print("📦 PREPROCESAMIENTO DE RUTAS - PII^D CON CONSOLIDACIÓN MATEMÁTICA")
        print("    El modelo DECIDE óptimamente: ruta contenedora vs subrutas")
        print("=" * 80)
        
        if not self.rutas_originales:
            print("❌ No hay rutas para procesar")
            return
        
        # ✅ VALIDACIÓN EXHAUSTIVA: Asegurar que TODAS las claves sean hashables
        rutas_limpias = {}
        contador = 1
        
        for rid, rinfo in self.rutas_originales.items():
            # Determinar un ID válido y hashable
            rid_final = None
            
            # Primero verificar si la clave original es hashable
            if isinstance(rid, (int, str, float)):
                rid_final = rid
            else:
                # Clave no hashable - buscar alternativa en los datos
                if isinstance(rinfo, dict):
                    # Intentar obtener id de los datos
                    candidato = rinfo.get('id_ruta', rinfo.get('id', None))
                    if isinstance(candidato, (int, str, float)):
                        rid_final = candidato
                    else:
                        rid_final = contador
                        contador += 1
                else:
                    rid_final = contador
                    contador += 1
                print(f"   ⚠️ Clave no-hashable ({type(rid).__name__}) convertida -> {rid_final}")
            
            # Asegurar que rinfo sea dict
            if isinstance(rinfo, dict):
                rutas_limpias[rid_final] = rinfo
            else:
                print(f"   ⚠️ Valor no-dict ignorado para clave {rid_final}")
        
        self.rutas_originales = rutas_limpias
        print(f"   ✅ {len(rutas_limpias)} rutas validadas con claves hashables")
        
        self.rutas_procesadas = {}
        
        print(f"\n📊 Rutas de PI^D: {len(self.rutas_originales)}")
        print(f"\n   {'ID':<6} {'SECUENCIA':<30} {'h':>3} {'f_r':>5} {'p_r':>6} {'ORIG':<6} {'DEST':<6}")
        print(f"   {'-'*6} {'-'*30} {'-'*3} {'-'*5} {'-'*6} {'-'*6} {'-'*6}")
        
        for rid, rinfo in self.rutas_originales.items():
            secuencia = rinfo.get('ruta', rinfo.get('secuencia', ''))
            if isinstance(secuencia, str):
                secuencia = [n.strip() for n in secuencia.replace('->', '→').split('→')]
            
            familias = rinfo.get('familias', 0)
            h = rinfo.get('tamano_familia', rinfo.get('h', 4))
            personas = rinfo.get('personas', familias * h)
            origen = rinfo.get('origen', secuencia[0] if secuencia else '')
            destino = rinfo.get('destino', secuencia[-1] if secuencia else '')
            
            self.rutas_procesadas[rid] = {
                'id_ruta': rid,
                'secuencia': secuencia,
                'ruta': secuencia,
                'familias': familias,
                'personas': personas,
                'tamano_familia': h,
                'h': h,
                'origen': origen,
                'destino': destino,
                'id_familia': rinfo.get('id_familia', rid)
            }
            
            self.tamanos_familia[rid] = h
            
            sec_str = '→'.join(secuencia) if secuencia else str(rinfo.get('ruta', ''))
            print(f"   {rid:<6} {sec_str:<30} {h:>3} {familias:>5} {personas:>6} {origen:<6} {destino:<6}")
        
        # Calcular métricas
        self._calcular_metricas_rutas(distancias_arcos)
        self._calcular_distancias_regreso(distancias_arcos)
        
        # 🆕 DETECTAR RELACIONES DE CONTENCIÓN
        # ⚡ OPTIMIZACIÓN C: Permitir desactivar si no hay contención esperada
        if not skip_contencion:
            self._detectar_contencion()
        else:
            print("\n⚡ SKIP: Detección de contención desactivada (skip_contencion=True)")
            self.contenedoras = {rid: [] for rid in self.rutas_procesadas}
            self.subrutas = {rid: [] for rid in self.rutas_procesadas}
        
        self._mostrar_resumen_por_h()
        
        print(f"\n✅ {len(self.rutas_procesadas)} rutas listas para modelo PII^D")
    
    def _calcular_metricas_rutas(self, distancias_arcos: dict):
        """
        Calcula d^{ida}_r, τ_r^{con_regreso} y τ_r^{sin_regreso}.
        
        ═══════════════════════════════════════════════════════════════════════
        CÁLCULO DE DISTANCIAS Y DURACIONES CON/SIN REGRESO
        ═══════════════════════════════════════════════════════════════════════
        
        CON REGRESO (vehículo vuelve al origen):
            distancia_viaje = d_ida + d_regreso = 2 × d_ida
            τ_r = t_ida + t_servicio + t_regreso
        
        SIN REGRESO (vehículo se queda en destino):
            distancia_viaje = d_ida
            τ_r = t_ida + t_servicio
        
        IMPACTO EN COSTOS:
            - Costo variable se REDUCE ~50% si no hay regreso
            - Makespan se REDUCE ~40% si no hay regreso
        ═══════════════════════════════════════════════════════════════════════
        """
        for rid, rinfo in self.rutas_procesadas.items():
            secuencia = rinfo.get('secuencia', [])
            personas = rinfo.get('personas', 0)
            
            # Calcular distancia de IDA
            distancia_ida = 0
            for i in range(len(secuencia) - 1):
                orig, dest = secuencia[i], secuencia[i+1]
                dist = distancias_arcos.get((orig, dest), 0)
                if dist == 0:
                    dist = distancias_arcos.get((dest, orig), 0)
                distancia_ida += dist
            
            self.distancias_rutas[rid] = distancia_ida
            
            # Calcular tiempos a VELOCIDAD DE REFERENCIA (global).
            # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING (Asere 2026-05):
            # La velocidad es ahora atributo del VEHÍCULO, no global. Por eso
            # guardamos las COMPONENTES de la duración por ruta:
            #   - distancia (km): independiente del vehículo.
            #   - tiempo de servicio (h): independiente de la velocidad (es por persona).
            # La duración efectiva τ_{v,r} se compone por vehículo en R5 escalando
            # el tiempo de transporte por la velocidad propia del vehículo. Aquí se
            # usa avg_speed_kmh como velocidad de REFERENCIA para retrocompatibilidad
            # (duraciones_con/sin_regreso[rid] siguen existiendo a esa velocidad).
            self._v_ref_kmh = self.params['avg_speed_kmh']
            tiempo_ida_h = distancia_ida / self._v_ref_kmh if distancia_ida > 0 else 0
            tiempo_regreso_h = tiempo_ida_h  # Asumiendo simetría
            
            # ═══════════════════════════════════════════════════════════════
            # 🔧 CORRECCIÓN: Servicio acotado a Cap_max personas por viaje
            # ═══════════════════════════════════════════════════════════════
            # τ_r es un UPPER BOUND de duración por viaje. Un vehículo carga
            # a lo sumo Cap_max personas/viaje, así que el servicio por viaje
            # ≤ Cap_max × τ_serv, NO demanda_total × τ_serv.
            # Sin esto: R34 (400p, 4km) → τ=484min (8h servicio ficticio)
            # Con esto: R34 (Cap=45, 4km) → τ≈58min (45min servicio real)
            # ═══════════════════════════════════════════════════════════════
            Cap_max = max((v['capacity'] for v in self.vehiculos), default=personas) if self.vehiculos else personas
            personas_por_viaje = min(personas, Cap_max)
            tiempo_servicio_h = personas_por_viaje * self.params['service_time_per_person']
            
            # 🆕 Guardar COMPONENTES de duración por ruta (en horas, a v_ref):
            #   transporte_ida_h, transporte_regreso_h y servicio_h.
            # R5 las recompone con la velocidad del vehículo: el tiempo de
            # transporte escala con (v_ref / v_vehiculo); el servicio NO escala.
            self.tiempo_transporte_ida_h[rid] = tiempo_ida_h
            self.tiempo_transporte_reg_h[rid] = tiempo_regreso_h
            self.tiempo_servicio_h[rid] = tiempo_servicio_h
            
            # ═══════════════════════════════════════════════════════════════════
            # DURACIÓN CON REGRESO (vehículo vuelve al origen) — a v_ref
            # ═══════════════════════════════════════════════════════════════════
            duracion_con_regreso_h = tiempo_ida_h + tiempo_servicio_h + tiempo_regreso_h
            duracion_con_regreso_units = max(1, int(np.ceil(duracion_con_regreso_h * self.UNITS_PER_HOUR)))
            self.duraciones_con_regreso[rid] = duracion_con_regreso_units
            
            # ═══════════════════════════════════════════════════════════════════
            # DURACIÓN SIN REGRESO (vehículo se queda en destino) — a v_ref
            # ═══════════════════════════════════════════════════════════════════
            duracion_sin_regreso_h = tiempo_ida_h + tiempo_servicio_h
            duracion_sin_regreso_units = max(1, int(np.ceil(duracion_sin_regreso_h * self.UNITS_PER_HOUR)))
            self.duraciones_sin_regreso[rid] = duracion_sin_regreso_units
            
            # La duración por defecto es CON regreso (retrocompatibilidad)
            self.duraciones_rutas[rid] = duracion_con_regreso_units
            
            if secuencia:
                self.origenes_rutas[rid] = secuencia[0].strip()
                self.destinos_rutas[rid] = secuencia[-1].strip()
        
        # Mostrar resumen del impacto de la configuración de retorno
        if self.rutas_procesadas:
            suma_con = sum(self.duraciones_con_regreso.values())
            suma_sin = sum(self.duraciones_sin_regreso.values())
            reduccion_tiempo = (1 - suma_sin/suma_con) * 100 if suma_con > 0 else 0
            suma_dist = sum(self.distancias_rutas.values())
            
            print(f"\n   📊 IMPACTO DE CONFIGURACIÓN DE RETORNO A ORIGEN:")
            print(f"      ┌─────────────────────────────────────────────────────┐")
            print(f"      │ Σ τ_r (CON regreso):    {suma_con:>8} UT              │")
            print(f"      │ Σ τ_r (SIN regreso):    {suma_sin:>8} UT              │")
            print(f"      │ Reducción temporal:     {reduccion_tiempo:>8.1f}%              │")
            print(f"      │ Σ d_ida (distancia):    {suma_dist:>8.1f} km             │")
            print(f"      │ Reducción costo var:    {50.0:>8.1f}%              │")
            print(f"      └─────────────────────────────────────────────────────┘")
    
    def _calcular_distancias_regreso(self, distancias_arcos: dict):
        """Calcula d^{reg}_r = d^{ida}_r (distancia simétrica de regreso)."""
        for rid in self.rutas_procesadas:
            dist_ida = self.distancias_rutas.get(rid, 0)
            # ✅ CORRECCIÓN: Regreso es simétrico (misma distancia que ida)
            self.distancias_regreso[rid] = dist_ida
    
    def _tau_vr_units(self, vid, rid, con_regreso=True):
        """
        🆕 Duración efectiva τ_{v,r} en unidades temporales, COMPUESTA con la
        velocidad propia del vehículo v.

        El tiempo de transporte (ida [+ regreso]) escala con (v_ref / v_v);
        el tiempo de servicio NO escala con la velocidad (es por persona).

            τ_{v,r} = ⌈ ( (t_ida + [t_reg]) · v_ref/v_v + t_serv ) · UNITS_PER_HOUR ⌉

        Si faltan las componentes (p.ej. modelo cargado por otra vía), cae con
        gracia a las duraciones por ruta a velocidad de referencia.
        """
        v_v = self._velocidad_vehiculo.get(vid, self._v_ref_kmh) if hasattr(self, '_velocidad_vehiculo') else self._v_ref_kmh
        v_ref = getattr(self, '_v_ref_kmh', self.params.get('avg_speed_kmh', 40))
        factor = (v_ref / v_v) if v_v > 0 else 1.0
        
        t_ida = self.tiempo_transporte_ida_h.get(rid)
        t_serv = self.tiempo_servicio_h.get(rid)
        if t_ida is None or t_serv is None:
            # Fallback retrocompatible: duración por ruta a v_ref
            base = (self.duraciones_con_regreso if con_regreso else self.duraciones_sin_regreso)
            return base.get(rid, self.duraciones_rutas.get(rid, 1))
        
        t_reg = self.tiempo_transporte_reg_h.get(rid, t_ida) if con_regreso else 0.0
        transporte_h = (t_ida + t_reg) * factor
        total_h = transporte_h + t_serv
        return max(1, int(np.ceil(total_h * self.UNITS_PER_HOUR)))
    
    def _mostrar_resumen_por_h(self):
        """Resumen por tamaño de familia."""
        print(f"\n📊 RESUMEN POR TAMAÑO DE FAMILIA (h ∈ H):")
        resumen_h = defaultdict(lambda: {'rutas': 0, 'familias': 0, 'personas': 0})
        
        for rid, rinfo in self.rutas_procesadas.items():
            h = rinfo.get('h', 4)
            resumen_h[h]['rutas'] += 1
            resumen_h[h]['familias'] += rinfo.get('familias', 0)
            resumen_h[h]['personas'] += rinfo.get('personas', 0)
        
        print(f"   {'h':>3} {'|Ω_h|':>8} {'Σf_r':>10} {'Σp_r':>10}")
        print(f"   {'-'*3} {'-'*8} {'-'*10} {'-'*10}")
        
        total_r, total_f, total_p = 0, 0, 0
        for h in sorted(resumen_h.keys()):
            datos = resumen_h[h]
            print(f"   {h:>3} {datos['rutas']:>8} {datos['familias']:>10} {datos['personas']:>10}")
            total_r += datos['rutas']
            total_f += datos['familias']
            total_p += datos['personas']
        
        print(f"   {'-'*3} {'-'*8} {'-'*10} {'-'*10}")
        print(f"   {'Σ':>3} {total_r:>8} {total_f:>10} {total_p:>10}")
    
    def resolver_scheduling_rutas(self, modo: str = 'rutas') -> int:
        """Alias para compatibilidad con Interfaz.py."""
        return self.resolver()
    
    def resolver_scheduling_origenes(self) -> int:
        """Alias para compatibilidad."""
        return self.resolver()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 🆕 CONFIGURACIÓN DE RETORNO A ORIGEN POR VEHÍCULO
    # ═══════════════════════════════════════════════════════════════════════════
    def configurar_retorno_vehiculos(self, config_retorno: dict):
        """
        Configura qué vehículos retornan al origen después de cada viaje.
        
        PARÁMETROS:
            config_retorno: dict {vid: bool}
                True = Vehículo RETORNA al origen (ida + vuelta)
                False = Vehículo SE QUEDA en destino (solo ida)
        
        IMPACTO:
            - Costo variable: ~50% reducción si no retorna
            - Duración viaje: ~40% reducción si no retorna
        
        EJEMPLO:
            modelo.configurar_retorno_vehiculos({
                'V1': True,   # V1 retorna al origen
                'V2': False,  # V2 se queda en destino
                'V3': True,   # V3 retorna al origen
            })
        """
        self.retorna_origen = config_retorno.copy()
        
        n_retornan = sum(1 for v in config_retorno.values() if v)
        n_quedan = sum(1 for v in config_retorno.values() if not v)
        
        print(f"\n   ═══════════════════════════════════════════════════════════════")
        print(f"   📍 CONFIGURACIÓN DE RETORNO A ORIGEN:")
        print(f"      Vehículos que RETORNAN:         {n_retornan}")
        print(f"      Vehículos que SE QUEDAN:        {n_quedan}")
        print(f"   ═══════════════════════════════════════════════════════════════")
        
        for vid, retorna in sorted(config_retorno.items()):
            status = "🔄 RETORNA" if retorna else "📍 QUEDA"
            print(f"      {vid}: {status}")
    
    # ═══════════════════════════════════════════════════════════════════════
    # MODELO MATEMÁTICO CON CONSOLIDACIÓN
    # ═══════════════════════════════════════════════════════════════════════
    def resolver(self) -> int:
        """
        Resuelve el modelo PII^D con CONSOLIDACIÓN MATEMÁTICA.
        
        La restricción clave R2a' permite que familias de subrutas sean
        transportadas cuando el vehículo ejecuta una ruta contenedora.
        """
        # ✅ INICIALIZACIÓN: Pre-asignación de vehículos (None por default)
        self._vehiculos_por_origen_preAsignados = None
        
        print("\n" + "=" * 80)
        print("🔧 RESOLVIENDO MODELO PII^D (CON CONSOLIDACIÓN MATEMÁTICA)")
        print("    El modelo decide: ¿ruta contenedora o subrutas separadas?")
        print("=" * 80)
        
        if not self.rutas_procesadas:
            print("❌ No hay rutas procesadas")
            return pywraplp.Solver.INFEASIBLE
        
        # Agrupar rutas por origen
        rutas_por_origen = defaultdict(list)
        for rid, rinfo in self.rutas_procesadas.items():
            origen = self.origenes_rutas.get(rid)
            if origen:
                rutas_por_origen[origen].append(rid)
        
        print(f"\n📊 Distribución por origen (Ω_o):")
        for origen, rutas in rutas_por_origen.items():
            total_fam = sum(self.rutas_procesadas[r].get('familias', 0) for r in rutas)
            total_pers = sum(self.rutas_procesadas[r].get('personas', 0) for r in rutas)
            print(f"   {origen}: |Ω_{origen}| = {len(rutas)} rutas, {total_fam} fam, {total_pers} pers")
        
        # Contar relaciones de contención
        total_contencion = sum(len(cont) for cont in self.contenedoras.values())
        print(f"\n📐 Relaciones de contención: {total_contencion}")
        
        # Crear solver
        self.solver = pywraplp.Solver.CreateSolver('SCIP')
        if not self.solver:
            print("❌ No se pudo crear solver SCIP")
            return pywraplp.Solver.INFEASIBLE
        
        # ⚡ OPTIMIZACIÓN 6: Configurar parámetros del solver
        tiempo_limite_ms = self.params.get('solver_time_limit_sec', 300) * 1000
        self.solver.SetTimeLimit(tiempo_limite_ms)  # Timeout
        
        # ✅ RESTAURADO: paralelización con SetNumThreads
        # SÍ existe en OR-Tools (verificado en pywraplp.Solver). En la versión
        # anterior se había eliminado por error, causando lentitud ~3-4× en
        # máquinas multicore. Ahora restaurado con try/except defensivo por
        # si algún backend específico (CP-SAT, etc.) no lo soporta.
        try:
            import multiprocessing
            num_threads = min(4, multiprocessing.cpu_count())
            self.solver.SetNumThreads(num_threads)
            print(f"   ⚡ SOLVER: Timeout={tiempo_limite_ms/1000:.0f}s, Threads={num_threads}")
        except Exception as _e_threads:
            print(f"   ⚡ SOLVER: Timeout={tiempo_limite_ms/1000:.0f}s (sin paralelización: {_e_threads})")
        
        # ⚡ OPTIMIZACIÓN 5: Pre-filtrar vehículos inviables
        # Calcular capacidad mínima necesaria
        if self.rutas_procesadas:
            # Mínimo tamaño de familia
            h_min = min(r.get('tamano_familia', 4) for r in self.rutas_procesadas.values())
            capacidad_minima = h_min  # Al menos 1 familia
            
            # Filtrar vehículos con capacidad suficiente
            V_original = self.vehiculos
            V_filtrado = [v for v in V_original if v['capacity'] >= capacidad_minima]
            
            if len(V_filtrado) < len(V_original):
                print(f"   ⚡ PRE-FILTRADO BÁSICO: {len(V_original)} → {len(V_filtrado)} vehículos")
                print(f"      Capacidad mínima: {capacidad_minima} pers")
                print(f"      🎯 Reducción: {len(V_original) - len(V_filtrado)} vehículos descartados")
            
            V_filtrado_basico = V_filtrado if V_filtrado else V_original
        else:
            V_filtrado_basico = self.vehiculos
        
        O = list(rutas_por_origen.keys())
        
        # ⚡ OPTIMIZACIÓN 7: PRE-ASIGNACIÓN INTELIGENTE DE VEHÍCULOS POR ORIGEN
        # En lugar de permitir que TODOS los vehículos compitan por TODOS los orígenes,
        # pre-asignamos solo los N mejores vehículos por origen basándose en demanda
        max_vehiculos_por_origen = self.params.get('max_vehiculos_por_origen', None)
        
        if max_vehiculos_por_origen and len(V_filtrado_basico) > max_vehiculos_por_origen:
            print(f"\n   ⚡ PRE-ASIGNACIÓN INTELIGENTE (max={max_vehiculos_por_origen} veh/origen):")
            
            # Crear matriz optimizada V-O
            vehiculos_por_origen_opt = {}
            
            for origen in O:
                # Calcular demanda del origen
                rutas_o = rutas_por_origen.get(origen, [])
                demanda_origen = sum(
                    self.rutas_procesadas[r].get('personas', 0) 
                    for r in rutas_o
                )
                
                # Obtener vehículos permitidos para este origen (de matriz original)
                vehiculos_permitidos = [
                    v for v in V_filtrado_basico 
                    if self.matriz_vo.puede_asignar(v['id'], origen)
                ]
                
                if not vehiculos_permitidos:
                    print(f"      ❌ {origen}: Sin vehículos permitidos")
                    vehiculos_por_origen_opt[origen] = []
                    continue
                
                # Calcular cuántos vehículos necesitamos
                if vehiculos_permitidos:
                    cap_promedio = sum(v['capacity'] for v in vehiculos_permitidos) / len(vehiculos_permitidos)
                    vehiculos_necesarios = int(np.ceil(demanda_origen / cap_promedio)) if cap_promedio > 0 else 1
                    
                    # Con margen de 50% para flexibilidad
                    vehiculos_objetivo = int(vehiculos_necesarios * 1.5)
                    vehiculos_objetivo = max(vehiculos_objetivo, 3)  # Mínimo 3 vehículos
                    vehiculos_objetivo = min(vehiculos_objetivo, max_vehiculos_por_origen)
                else:
                    vehiculos_objetivo = max_vehiculos_por_origen
                
                # Si ya tenemos pocos, usar todos
                if len(vehiculos_permitidos) <= vehiculos_objetivo:
                    vehiculos_por_origen_opt[origen] = vehiculos_permitidos
                    print(f"      ✓ {origen}: {len(vehiculos_permitidos)} veh (todos), demanda={demanda_origen} pers")
                else:
                    # Ordenar vehículos: primero por capacidad (desc), luego por costo (asc)
                    vehiculos_ordenados = sorted(
                        vehiculos_permitidos,
                        key=lambda v: (-v['capacity'], v['fixed_cost'])
                    )
                    
                    # Seleccionar los mejores
                    vehiculos_seleccionados = vehiculos_ordenados[:vehiculos_objetivo]
                    vehiculos_por_origen_opt[origen] = vehiculos_seleccionados
                    
                    reduccion = len(vehiculos_permitidos) - len(vehiculos_seleccionados)
                    print(f"      ✓ {origen}: {len(vehiculos_permitidos)} → {len(vehiculos_seleccionados)} veh, demanda={demanda_origen} pers (↓{reduccion})")
            
            # Reconstruir lista V con solo vehículos asignados
            vehiculos_usados_ids = set()
            for vehs in vehiculos_por_origen_opt.values():
                for v in vehs:
                    vehiculos_usados_ids.add(v['id'])
            
            V = [v for v in V_filtrado_basico if v['id'] in vehiculos_usados_ids]
            
            # ✅ CORRECCIÓN: NO modificar self.matriz_vo (rompe PI^S)
            # En su lugar, guardar pre-asignaciones en diccionario interno
            self._vehiculos_por_origen_preAsignados = vehiculos_por_origen_opt
            
            print(f"      🎯 TOTAL: {len(V_filtrado_basico)} → {len(V)} vehículos activos")
            reduccion_pct = (1 - len(V)/len(V_filtrado_basico)) * 100 if V_filtrado_basico else 0
            print(f"      🎯 Reducción global: {reduccion_pct:.1f}%")
        else:
            V = V_filtrado_basico
            if max_vehiculos_por_origen:
                print(f"\n   ℹ️  Pre-asignación no aplicada (flota <= {max_vehiculos_por_origen})")
        # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING: máx. viajes es atributo del VEHÍCULO.
        # K_global = max_v (K_v). Cada vehículo v tiene su K_v = max_trips propio
        # (o el global como fallback). Los slots k ≥ K_v se prohíben por vehículo
        # vía restricción R-Kv (cota), sin crear variables extra para los demás.
        K_global_default = self.params.get('max_trips_per_vehicle', 10)
        self._K_por_vehiculo = {}
        self._K_v_explicito = {}  # ¿el usuario fijó max_trips para este vehículo?
        for v in V:
            kv_raw = v.get('max_trips', v.get('max_viajes', None))
            explicito = kv_raw is not None
            kv = kv_raw if explicito else K_global_default
            try:
                kv = int(kv)
            except (TypeError, ValueError):
                kv = K_global_default
                explicito = False
            self._K_por_vehiculo[v['id']] = max(1, kv)
            self._K_v_explicito[v['id']] = explicito
        K_max = max(self._K_por_vehiculo.values()) if self._K_por_vehiculo else K_global_default
        
        # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING: velocidad es atributo del VEHÍCULO.
        # v_v = velocidad propia (o global como fallback). Se usa en R5 para
        # componer τ_{v,r} escalando el transporte por (v_ref / v_v).
        self._velocidad_vehiculo = {}
        for v in V:
            spd = v.get('speed', v.get('avg_speed_kmh', v.get('velocidad', self._v_ref_kmh)))
            try:
                spd = float(spd)
            except (TypeError, ValueError):
                spd = self._v_ref_kmh
            self._velocidad_vehiculo[v['id']] = spd if spd > 0 else self._v_ref_kmh
        
        # ⚡ OPTIMIZACIÓN 4: K DINÁMICO basado en demanda real
        demanda_total_personas = sum(r.get('personas', 0) for r in self.rutas_procesadas.values())
        # ✅ FIX: Capacidad de UN viaje completo (sin multiplicar por K_max)
        capacidad_por_viaje = sum(v['capacity'] for v in V)
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 SOLUCIÓN SALOMÓNICA (Asere 2026-05): K honesto = min(K_cap, K_tiempo)
        # ───────────────────────────────────────────────────────────────────
        # PROBLEMA detectado: el K genérico (max_trips_per_vehicle) recortaba el
        # K que la demanda exige, produciendo cobertura parcial SILENCIOSA (μ
        # absorbía el faltante) y un reporte que mentía "100%".
        #
        # SOLUCIÓN: el K dinámico ahora puede SUBIR por encima del genérico hasta
        # cubrir la demanda (K_cap), PERO acotado por cuántos viajes caben
        # físicamente en el horizonte temporal (K_tiempo). Si K_cap > K_tiempo, el
        # sistema es estructuralmente infactible para cobertura total y se declara
        # explícitamente (no se oculta tras μ).
        #
        #   K_cap    = ⌈demanda / capacidad_por_viaje⌉           (lo que pide la demanda)
        #   K_tiempo = ⌊horizonte / τ_viaje_min⌋                 (lo que permite el tiempo)
        #   K_efectivo = min(K_cap + margen, K_tiempo)  acotado inferiormente por K_max genérico
        # ═══════════════════════════════════════════════════════════════════
        # K por capacidad
        if capacidad_por_viaje > 0:
            K_cap = int(np.ceil(demanda_total_personas / capacidad_por_viaje))
            margen = max(3, int(np.ceil(K_cap * 0.30)))
        else:
            K_cap = K_max
            margen = 0
        
        # K por tiempo: cuántos viajes caben en el horizonte (usa la duración de
        # viaje MÍNIMA factible para ser optimista — un vehículo podría encadenar
        # esos). τ se mide con la mejor velocidad de la flota y la ruta más corta.
        K_tiempo = None
        try:
            v_mejor = max(self._velocidad_vehiculo.values()) if self._velocidad_vehiculo else self._v_ref_kmh
            # duración mínima de un ciclo ida+vuelta entre las rutas existentes
            taus_ciclo = []
            for rid in self.rutas_procesadas:
                t_ida = self.tiempo_transporte_ida_h.get(rid, 0)
                t_reg = self.tiempo_transporte_reg_h.get(rid, t_ida)
                t_serv = self.tiempo_servicio_h.get(rid, 0)
                # escalar transporte a la mejor velocidad de la flota
                factor = (self._v_ref_kmh / v_mejor) if v_mejor > 0 else 1.0
                tau_h = (t_ida + t_reg) * factor + t_serv
                if tau_h > 0:
                    taus_ciclo.append(tau_h)
            tau_min_ciclo_h = min(taus_ciclo) if taus_ciclo else None
            horizonte_h = self.max_time_units / self.UNITS_PER_HOUR
            if tau_min_ciclo_h and tau_min_ciclo_h > 0:
                K_tiempo = max(1, int(np.floor(horizonte_h / tau_min_ciclo_h)))
        except Exception as _e_kt:
            K_tiempo = None
        
        # K objetivo por capacidad (con margen)
        K_objetivo = K_cap + margen if capacidad_por_viaje > 0 else K_max
        # Permitir SUBIR por encima del genérico K_max si la capacidad lo exige,
        # pero nunca por debajo del genérico (respeta la intención del usuario).
        K_deseado = max(K_max, K_objetivo)
        # Acotar por el límite temporal real
        if K_tiempo is not None:
            K = min(K_deseado, K_tiempo)
        else:
            K = K_deseado
        K = max(1, K)
        
        # 🆕 Diagnóstico de factibilidad estructural (capacidad vs tiempo)
        self._diag_factibilidad = {
            'demanda': demanda_total_personas,
            'cap_por_viaje': capacidad_por_viaje,
            'K_cap': K_cap,
            'K_tiempo': K_tiempo,
            'K_usado': K,
            'K_generico': K_max,
        }
        if K_tiempo is not None and K_cap > K_tiempo:
            cap_max_alcanzable = capacidad_por_viaje * K_tiempo
            print(f"   🔴 INFACTIBILIDAD ESTRUCTURAL: la demanda ({demanda_total_personas}p) "
                  f"requiere K≥{K_cap}, pero el horizonte solo permite K_tiempo={K_tiempo} "
                  f"viajes/vehículo → cobertura máxima posible = {cap_max_alcanzable}p "
                  f"({cap_max_alcanzable/demanda_total_personas*100:.0f}%).")
            print(f"      Causa: tiempo/velocidad insuficientes (no es el K genérico).")
            self._diag_factibilidad['infactible_por_tiempo'] = True
        elif K > K_max:
            print(f"   🟢 K elevado por demanda: K_genérico={K_max} → K={K} "
                  f"(la demanda exige K≥{K_cap}; el horizonte lo permite).")
            self._diag_factibilidad['infactible_por_tiempo'] = False
        else:
            self._diag_factibilidad['infactible_por_tiempo'] = False
        
        # ✅ Chequeo cluster-aware: R1' fuerza partición de vehículos entre orígenes
        #    Pares de orígenes con pocos vehículos compartidos pueden necesitar más K
        if capacidad_por_viaje > 0 and len(O) >= 2 and hasattr(self, 'matriz_vo'):
            from itertools import combinations
            dem_por_origen = {}
            for rid, rinfo in self.rutas_procesadas.items():
                o = self.origenes_rutas.get(rid)
                if o:
                    dem_por_origen[o] = dem_por_origen.get(o, 0) + rinfo.get('personas', 0)
            
            K_cluster = K
            for o1, o2 in combinations(O, 2):
                vehs_par = [v for v in V 
                           if self.matriz_vo.puede_asignar(v['id'], o1) or 
                              self.matriz_vo.puede_asignar(v['id'], o2)]
                cap_par = sum(v['capacity'] for v in vehs_par)
                dem_par = dem_por_origen.get(o1, 0) + dem_por_origen.get(o2, 0)
                if cap_par > 0:
                    K_par = int(np.ceil(dem_par / cap_par))
                    K_par_m = K_par + max(2, int(np.ceil(K_par * 0.15)))
                    if K_par_m > K_cluster:
                        K_cluster = K_par_m
                        print(f"   ⚠️  Bottleneck {o1}+{o2}: dem={dem_par}, "
                              f"cap={cap_par}/viaje → K≥{K_par_m}")
            
            if K_cluster > K:
                # 🆕 El cluster puede exigir más viajes: permitir subir, pero
                # acotado por el límite TEMPORAL real (no por el K genérico).
                tope = K_tiempo if K_tiempo is not None else K_cluster
                K_nuevo = min(K_cluster, tope)
                if K_nuevo > K:
                    print(f"   K ajustado por cluster: {K} → {K_nuevo}")
                    K = K_nuevo
                if K_tiempo is not None and K_cluster > K_tiempo:
                    print(f"   ⚠️  Cluster exige K={K_cluster} pero el horizonte solo "
                          f"permite {K_tiempo} → cobertura parcial en ese par de orígenes.")
        
        print(f"   ⚡ K DINÁMICO: K_genérico={K_max}, K_cap=⌈{demanda_total_personas}/"
              f"{capacidad_por_viaje}⌉={K_cap if capacidad_por_viaje > 0 else '?'}, "
              f"K_tiempo={K_tiempo}, margen={margen if capacidad_por_viaje > 0 else '?'}, K={K}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 SOLUCIÓN SALOMÓNICA — coherencia K global ↔ K por vehículo:
        # Si un vehículo NO tiene max_trips explícito (heredó el genérico), su
        # K_v sube hasta K (lo que la demanda exige y el tiempo permite). Los
        # vehículos con max_trips EXPLÍCITO conservan su límite (intención del
        # usuario). Esto elimina la contraposición "K genérico vs K_v".
        # ═══════════════════════════════════════════════════════════════════
        n_subidos = 0
        for vid in self._K_por_vehiculo:
            if not self._K_v_explicito.get(vid, False):
                if self._K_por_vehiculo[vid] < K:
                    self._K_por_vehiculo[vid] = K
                    n_subidos += 1
        if n_subidos:
            print(f"   🟢 K_v elevado a {K} en {n_subidos} vehículo(s) sin máx. explícito "
                  f"(coherencia con la demanda).")
        
        print(f"\n📐 Dimensiones del modelo:")
        print(f"   |V| = {len(V)} vehículos")
        print(f"   |O| = {len(O)} orígenes")
        print(f"   |Ω| = {len(self.rutas_procesadas)} rutas")
        print(f"   K_max = {K}")
        
        # ═══════════════════════════════════════════════════════════════════
        # VARIABLES DE DECISIÓN (REFORMULADO: SIN Z NI Y)
        # ═══════════════════════════════════════════════════════════════════
        print("\n📐 Creando variables (REFORMULADO: sin Z ni Y)...")
        
        # 🆕 INDICADOR DERIVADO OA (en lugar de variable Z)
        # Solo se crea si hay vehículos con múltiples orígenes permitidos
        vehiculos_multi_origen = []
        for v in V:
            origenes_v = [o for o in O if self.matriz_vo.puede_asignar(v['id'], o)]
            if len(origenes_v) > 1:
                vehiculos_multi_origen.append(v['id'])
        
        OA = {}  # Origen Activo (indicador derivado)
        
        # ✅ MÉTODO AUXILIAR: Verificar si vehículo puede operar en origen
        def puede_usar_vehiculo(vid, origen):
            """
            Verifica si vehículo puede operar en origen considerando:
            1. Matriz V-O original (self.matriz_vo) - SIEMPRE
            2. Pre-asignaciones (self._vehiculos_por_origen_preAsignados) - OPCIONAL
            
            Si NO hay pre-asignaciones (None), comportamiento ORIGINAL de PII^D.
            Compatible con PI^S que no usa pre-asignación.
            """
            # Primero verificar matriz original (OBLIGATORIO)
            if not self.matriz_vo.puede_asignar(vid, origen):
                return False
            
            # Si NO hay pre-asignaciones, comportamiento ORIGINAL
            if not hasattr(self, '_vehiculos_por_origen_preAsignados') or                self._vehiculos_por_origen_preAsignados is None:
                return True  # ✅ Usar matriz V-O original (sin restricciones extra)
            
            # Si SÍ hay pre-asignaciones, verificar que vehículo esté en la lista
            vehs_permitidos = self._vehiculos_por_origen_preAsignados.get(origen, [])
            if not vehs_permitidos:
                # Si origen no tiene pre-asignaciones, permitir todos (seguridad)
                return True
            
            vehiculos_ids = [v['id'] for v in vehs_permitidos]
            return vid in vehiculos_ids
        
        # W_{v,r,k} ∈ {0,1}
        W = {}
        for v in V:
            # 🆕 SEPARACIÓN: cada vehículo solo tiene slots hasta su propio K_v.
            K_v = min(K, self._K_por_vehiculo.get(v['id'], K))
            for o in O:
                if puede_usar_vehiculo(v['id'], o):
                    for r in rutas_por_origen[o]:
                        for k in range(K_v):
                            W[(v['id'], r, k)] = self.solver.BoolVar(f"W_{v['id']}_{r}_k{k}")
        
        # F_{v,r,k} ∈ ℤ⁺ - Familias transportadas
        F = {}
        for v in V:
            K_v = min(K, self._K_por_vehiculo.get(v['id'], K))
            for o in O:
                if puede_usar_vehiculo(v['id'], o):
                    for r in rutas_por_origen[o]:
                        f_r = self.rutas_procesadas[r].get('familias', 0)
                        for k in range(K_v):
                            F[(v['id'], r, k)] = self.solver.IntVar(0, f_r, f"F_{v['id']}_{r}_k{k}")
        
        # Tiempos
        T_inicio = {}
        T_fin = {}
        for v in V:
            for k in range(K):
                T_inicio[(v['id'], k)] = self.solver.IntVar(0, self.max_time_units, f"T_ini_{v['id']}_k{k}")
                T_fin[(v['id'], k)] = self.solver.IntVar(0, self.max_time_units, f"T_fin_{v['id']}_k{k}")
        
        # U_v ∈ {0,1}
        U = {}
        for v in V:
            U[v['id']] = self.solver.BoolVar(f"U_{v['id']}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX RETORNO (Asere 2026-05): indicadores de ÚLTIMO viaje
        # ═══════════════════════════════════════════════════════════════════
        # SEMÁNTICA CORRECTA (tesis §I-F, párr. "regla operativa de cierre"):
        #   Un vehículo con política NO-RETORNA puede hacer ciclos sucesivos
        #   (ida+vuelta) mientras exista demanda; SOLO en su ÚLTIMO ciclo no
        #   se exige el regreso al origen (paga solo ida).
        #
        # ❌ ANTES: retorna=False descontaba el regreso en TODOS los k → físicamente
        #          imposible (no podía iniciar el viaje k+1 sin haber regresado del k).
        # ✅ AHORA: se descuenta el regreso SOLO en el último slot activo.
        #
        # Variables (creadas SOLO para vehículos no-retorna → modelo híbrido,
        # no agrega binarias a los vehículos que sí retornan, fiel a la DJO):
        #   A[v,k] = 1 ⟺ el slot k del vehículo v está activo (≥1 ruta).
        #   L[v,k] = 1 ⟺ k es el ÚLTIMO slot activo de v.
        # ═══════════════════════════════════════════════════════════════════
        A_act = {}   # A[(vid,k)] actividad de slot
        L_last = {}  # L[(vid,k)] último slot activo
        vehiculos_no_retorna = [v['id'] for v in V
                                if not self.retorna_origen.get(v['id'], True)]
        if vehiculos_no_retorna:
            print(f"   [FIX-RETORNO] {len(vehiculos_no_retorna)} vehículo(s) NO-RETORNA "
                  f"→ creando indicadores de último viaje L[v,k]")
            for vid in vehiculos_no_retorna:
                K_v = min(K, self._K_por_vehiculo.get(vid, K))
                for k in range(K_v):
                    A_act[(vid, k)] = self.solver.BoolVar(f"A_{vid}_k{k}")
                    L_last[(vid, k)] = self.solver.BoolVar(f"L_{vid}_k{k}")
        self._A_act = A_act
        self._L_last = L_last

        # RW[(vid,r,k)] = W[v,r,k] ∧ L[v,k]  (ruta r corre en el ÚLTIMO slot de v).
        # Se usa para descontar el regreso del último ciclo TANTO en el costo
        # (F.O.) COMO en la duración (R5). Se crean aquí para que ambos bloques
        # compartan EXACTAMENTE la misma variable (consistencia tiempo↔costo).
        RW_ult = {}
        if vehiculos_no_retorna:
            for vid in vehiculos_no_retorna:
                for o in O:
                    if puede_usar_vehiculo(vid, o):
                        for r in rutas_por_origen[o]:
                            for k in range(K):
                                if (vid, r, k) in W:
                                    rw = self.solver.BoolVar(f"RW_{vid}_{r}_k{k}")
                                    RW_ult[(vid, r, k)] = rw
                                    # RW ≤ W  y  RW ≤ L  (el descuento se maximiza ⇒ basta UB)
                                    self.solver.Add(rw <= W[(vid, r, k)], f"RWa_{vid}_{r}_k{k}")
                                    self.solver.Add(rw <= L_last[(vid, k)], f"RWb_{vid}_{r}_k{k}")
        self._RW_ult = RW_ult
        
        # Makespan
        T_makespan = self.solver.IntVar(0, self.max_time_units, "T_ms")
        
        # Guardar referencias
        self._W = W
        self._F = F
        self._T_inicio = T_inicio
        self._T_fin = T_fin
        self._U = U
        self._OA = OA  # Indicador derivado de origen activo (se puebla más adelante)
        self._Z = OA   # Alias para compatibilidad (DEPRECADO - usar _OA)
        self._es_indicador_derivado = True  # Flag para exportación
        
        print(f"   |W| = {len(W)}, |F| = {len(F)}")
        print(f"   |Y| = 0 (ELIMINADA en v3.0)")
        print(f"   ✓ REFORMULACIÓN COMPLETADA")
        
        # ═══════════════════════════════════════════════════════════════════
        # RESTRICCIONES
        # ═══════════════════════════════════════════════════════════════════
        print("\n🔧 Agregando restricciones...")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 REFORMULACIÓN: R0, R1 usando indicador OA derivado
        # ═══════════════════════════════════════════════════════════════════
        if vehiculos_multi_origen:
            print(f"   [R0-R1] REFORMULADO: {len(vehiculos_multi_origen)} vehículos con múltiples orígenes")
            print(f"           Creando indicadores OA (origen activo) derivados")
            
            # Crear indicadores OA solo para vehículos con múltiples orígenes
            for v in V:
                if v['id'] in vehiculos_multi_origen:
                    for o in O:
                        if puede_usar_vehiculo(v['id'], o):
                            OA[(v['id'], o)] = self.solver.BoolVar(f"OA_{v['id']}_{o}")
            
            # Vincular OA con W: OA=1 ⟺ alguna W de ese origen está activa
            for v in V:
                if v['id'] in vehiculos_multi_origen:
                    for o in O:
                        if (v['id'], o) in OA:
                            rutas_o = rutas_por_origen.get(o, [])
                            w_rutas = []
                            for r in rutas_o:
                                for k in range(K):
                                    if (v['id'], r, k) in W:
                                        w_rutas.append(W[(v['id'], r, k)])
                            
                            if w_rutas:
                                # OA >= cada W individual
                                for w in w_rutas:
                                    self.solver.Add(OA[(v['id'], o)] >= w)
                                # OA <= suma de W
                                self.solver.Add(OA[(v['id'], o)] <= sum(w_rutas))
            
            # R1': Máximo un origen por vehículo
            for v in V:
                if v['id'] in vehiculos_multi_origen:
                    oa_v = [OA[(v['id'], o)] for o in O if (v['id'], o) in OA]
                    if len(oa_v) > 1:
                        self.solver.Add(sum(oa_v) <= 1, f"R1p_{v['id']}")
            
            print(f"           → {len(OA)} indicadores OA creados")
        else:
            print("   [R0-R1] IMPLÍCITAS - cada vehículo tiene un único origen en VehOrig")
        
        # R2: Cobertura de familias (CON HOLGURA μ para cobertura parcial)
        # ═══════════════════════════════════════════════════════════════════
        # Cuando demanda pesimista > capacidad de flota, la igualdad
        # estricta es infactible. μ_r permite cobertura parcial penalizada.
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 Capacidad real respetando K por vehículo: Σ_v cap_v · K_v
        cap_total_flota = sum(
            v['capacity'] * self._K_por_vehiculo.get(v['id'], K) for v in V
        )
        dem_total = sum(
            self.rutas_procesadas[r].get('personas', 0)
            for o in O for r in rutas_por_origen[o]
        )
        if dem_total > cap_total_flota:
            print(f"   ⚠️  Demanda ({dem_total:.0f}p) > Capacidad flota ({cap_total_flota}p)")
            print(f"       Activando holguras μ para cobertura parcial")
        
        self._mu_mono = {}
        print("   [R2] Cobertura familias: Σ_{v,k} F_{v,r,k} + μ_r = f_r")
        for o in O:
            for r in rutas_por_origen[o]:
                f_r = self.rutas_procesadas[r].get('familias', 0)
                self._mu_mono[r] = self.solver.IntVar(0, int(f_r), f"mu_mono_{r}")
                familias_transp = sum(F[(v['id'], r, k)] for v in V for k in range(K) if (v['id'], r, k) in F)
                self.solver.Add(familias_transp + self._mu_mono[r] == f_r, f"R2_r{r}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 R2a': VINCULACIÓN CON CONSOLIDACIÓN MATEMÁTICA
        # ═══════════════════════════════════════════════════════════════════
        print("   [R2a'] Consolidación: F_{v,r,k} ≤ f_r · (W_{v,r,k} + Σ_{r'∈Cont(r)} W_{v,r',k})")
        
        for v in V:
            for o in O:
                if puede_usar_vehiculo(v['id'], o):
                    for r in rutas_por_origen[o]:
                        f_r = self.rutas_procesadas[r].get('familias', 0)
                        
                        # Obtener rutas contenedoras de r
                        rutas_contenedoras = self.contenedoras.get(r, [])
                        
                        for k in range(K):
                            if (v['id'], r, k) in F and (v['id'], r, k) in W:
                                # Suma de W para ruta directa + contenedoras
                                w_total = W[(v['id'], r, k)]
                                
                                for r_cont in rutas_contenedoras:
                                    if (v['id'], r_cont, k) in W:
                                        w_total = w_total + W[(v['id'], r_cont, k)]
                                
                                # F ≤ f_r · (W_directo + Σ W_contenedoras)
                                self.solver.Add(
                                    F[(v['id'], r, k)] <= f_r * w_total,
                                    f"R2a_{v['id']}_{r}_k{k}"
                                )
        
        # R3: Capacidad vehicular
        print("   [R3] Capacidad: Σ_r h_r · F_{v,r,k} ≤ Cap_v")
        for v in V:
            for k in range(K):
                personas_viaje = []
                for o in O:
                    if puede_usar_vehiculo(v['id'], o):
                        for r in rutas_por_origen[o]:
                            if (v['id'], r, k) in F:
                                h_r = self.tamanos_familia.get(r, 4)
                                personas_viaje.append(h_r * F[(v['id'], r, k)])
                if personas_viaje:
                    self.solver.Add(sum(personas_viaje) <= v['capacity'], f"R3_{v['id']}_k{k}")
        
        # R4: Consistencia origen-ruta (REFORMULADO)
        # La consistencia es IMPLÍCITA: W solo existe si VehOrig permite
        # Pero si hay OA, usamos: W ≤ OA
        if vehiculos_multi_origen:
            print("   [R4] Consistencia REFORMULADA: W_{v,r,k} ≤ OA_{v,origen(r)}")
            for v in V:
                if v['id'] in vehiculos_multi_origen:
                    for o in O:
                        if self.matriz_vo.puede_asignar(v['id'], o) and (v['id'], o) in OA:
                            for r in rutas_por_origen[o]:
                                for k in range(K):
                                    if (v['id'], r, k) in W:
                                        self.solver.Add(W[(v['id'], r, k)] <= OA[(v['id'], o)], f"R4_{v['id']}_{r}_k{k}")
        else:
            print("   [R4] IMPLÍCITA - W solo existe si VehOrig(v,origen(r))=1")
        
        # ═══════════════════════════════════════════════════════════════════════
        # R5: DURACIÓN DE VIAJES CON CONFIGURACIÓN DE RETORNO
        # ═══════════════════════════════════════════════════════════════════════
        # Si vehículo RETORNA:   τ_r = t_ida + t_servicio + t_regreso (CON regreso)
        # Si vehículo NO RETORNA: τ_r = t_ida + t_servicio (SIN regreso)
        # IMPACTO: ~40% reducción en duración si no regresa
        # ═══════════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════════
        # 🐛 FIX MAKESPAN (Asere 2026-05): R5 sólo daba cota INFERIOR.
        # Cuando todas las W=0 en (v,k), T_fin quedaba LIBRE en [T_ini, T_max],
        # y por R6/R7 podía propagarse hasta el horizonte (192 ut = 48 h)
        # haciendo que T^ms se saturara artificialmente al horizonte.
        # SOLUCIÓN: añadir R5b (cota SUPERIOR) que cierra la igualdad efectiva:
        #     T_fin ≤ T_ini + Σ_r τ_r · W_{v,r,k}
        # Si Σ W = 0 ⇒ T_fin ≤ T_ini, combinado con R5 (T_fin ≥ T_ini) ⇒ T_fin = T_ini.
        # Si Σ W ≥ 1 ⇒ minimización de T^ms en F.O. fija T_fin = T_ini + max τ_r W_r.
        # Esto permite que T^ms refleje el ÚLTIMO viaje real, no el horizonte.
        # ═══════════════════════════════════════════════════════════════════════
        print("   [R5a] Duración (cota inf): T^fin ≥ T^ini + τ_r · W")
        print("   [R5b] Cierre (cota sup):   T^fin ≤ T^ini + Σ_r τ_r · W   ← FIX makespan")
        for v in V:
            vid = v['id']
            retorna = self.retorna_origen.get(vid, True)  # Default: retorna
            
            for k in range(K):
                rutas_activas = False
                terminos_sup = []  # Σ_r τ_r · W_{v,r,k} para R5b
                
                for o in O:
                    if puede_usar_vehiculo(vid, o):
                        for r in rutas_por_origen[o]:
                            if (vid, r, k) in W:
                                # ═══════════════════════════════════════════════
                                # 🆕 FIX RETORNO (duración): semántica fiel a tesis
                                #   RETORNA: τ = τ_con_regreso en todos los ciclos.
                                #   NO-RETORNA: τ_con_regreso en TODO ciclo (debe
                                #     regresar para iniciar el siguiente), MENOS el
                                #     último ciclo, que usa τ_sin_regreso.
                                #     Se modela: τ_con·W − Δτ_r·RW   (RW = W∧L),
                                #     con Δτ_r = τ_con − τ_sin ≥ 0.
                                # ═══════════════════════════════════════════════
                                # 🆕 τ_{v,r} COMPUESTA con la velocidad del vehículo v
                                # (transporte escala con v_ref/v_v; servicio no escala).
                                tau_con = self._tau_vr_units(vid, r, con_regreso=True)
                                tau_sin = self._tau_vr_units(vid, r, con_regreso=False)
                                d_tau = max(0, tau_con - tau_sin)  # ahorro de tiempo del regreso

                                # Término de duración de esta ruta en este slot
                                termino_r = tau_con * W[(vid, r, k)]
                                if (vid, r, k) in self._RW_ult and d_tau > 0:
                                    termino_r = termino_r - d_tau * self._RW_ult[(vid, r, k)]

                                # R5a: T_fin >= T_ini + τ_efectiva_r (para cada ruta)
                                self.solver.Add(
                                    T_fin[(vid, k)] >= T_inicio[(vid, k)] + termino_r,
                                    f"R5a_{vid}_{r}_k{k}"
                                )
                                terminos_sup.append(termino_r)
                                rutas_activas = True
                
                # R5b: T_fin <= T_ini + Σ_r τ_r · W_r  (cierre — fix makespan)
                if rutas_activas:
                    self.solver.Add(
                        T_fin[(vid, k)] <= T_inicio[(vid, k)] + sum(terminos_sup),
                        f"R5b_{vid}_k{k}"
                    )
                else:
                    # Sin variables W creadas en (v,k): T_fin = T_ini directamente.
                    self.solver.Add(T_fin[(vid, k)] == T_inicio[(vid, k)], f"R5_{vid}_k{k}_empty")
        
        # R6: Secuenciación temporal
        print("   [R6] Secuenciación: T^ini_{v,k} ≥ T^fin_{v,k-1}")
        for v in V:
            for k in range(1, K):
                self.solver.Add(T_inicio[(v['id'], k)] >= T_fin[(v['id'], k-1)], f"R6_{v['id']}_k{k}")
        
        # R7: Horizonte temporal
        print("   [R7] Horizonte: T^fin_{v,k} ≤ T_max")
        for v in V:
            for k in range(K):
                self.solver.Add(T_fin[(v['id'], k)] <= self.max_time_units, f"R7_{v['id']}_k{k}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 R8 REFORMULADO: Empaquetamiento SIN variable Y
        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        # ⚡ R8 SPARSE: Incompatibilidad SOLO entre rutas del MISMO ORIGEN
        # ═══════════════════════════════════════════════════════════════════
        # Justificación: Rutas de orígenes distintos NUNCA compiten en el
        # mismo viaje (ya lo impide R4/OA). Generar R8 entre orígenes
        # distintos produce restricciones redundantes que densifican el LP.
        # ═══════════════════════════════════════════════════════════════════
        print("   [R8] Empaquetamiento SPARSE: W[r1]+W[r2]≤1 si dest≠dest ∧ mismo origen")
        
        num_restricciones_r8 = 0
        num_r8_evitadas = 0
        for v in V:
            vid = v['id']
            for k in range(K):
                # ⚡ MEJORA: iterar POR ORIGEN en lugar de mezclar todas las rutas
                for o in O:
                    if not puede_usar_vehiculo(vid, o):
                        continue
                    
                    # Solo rutas de ESTE origen con variable W creada
                    rutas_o = [r for r in rutas_por_origen[o] if (vid, r, k) in W]
                    
                    # Incompatibilidad SOLO entre rutas del mismo origen
                    for i, r1 in enumerate(rutas_o):
                        dest1 = self.destinos_rutas.get(r1, '')
                        for r2 in rutas_o[i+1:]:
                            dest2 = self.destinos_rutas.get(r2, '')
                            
                            if dest1 != dest2:
                                self.solver.Add(
                                    W[(vid, r1, k)] + W[(vid, r2, k)] <= 1,
                                    f"R8_{vid}_{r1}_{r2}_k{k}"
                                )
                                num_restricciones_r8 += 1
        
        print(f"      → {num_restricciones_r8} restricciones R8 generadas (modo SPARSE)")
        
        # Variable Y ELIMINADA - solo guardamos diccionario vacío para compatibilidad
        Y = {}
        self._Y = Y
        
        # R9: Activación de vehículos
        print("   [R9] Activación: U_v ≥ W_{v,r,k}")
        for v in V:
            for o in O:
                if puede_usar_vehiculo(v['id'], o):
                    for r in rutas_por_origen[o]:
                        for k in range(K):
                            if (v['id'], r, k) in W:
                                self.solver.Add(U[v['id']] >= W[(v['id'], r, k)], f"R9_{v['id']}_{r}_k{k}")
        
        # R10: Continuidad de slots
        print("   [R10] Continuidad: Σ W_{k+1} ≤ Σ W_k")
        for v in V:
            for k in range(K - 1):
                w_k = []
                w_k1 = []
                for o in O:
                    if puede_usar_vehiculo(v['id'], o):
                        for r in rutas_por_origen[o]:
                            if (v['id'], r, k) in W:
                                w_k.append(W[(v['id'], r, k)])
                            if (v['id'], r, k+1) in W:
                                w_k1.append(W[(v['id'], r, k+1)])
                if w_k and w_k1:
                    self.solver.Add(sum(w_k1) <= sum(w_k), f"R10_{v['id']}_k{k}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 R10b/R10c/R10d: ÚLTIMO viaje activo (solo vehículos NO-RETORNA)
        # ═══════════════════════════════════════════════════════════════════
        # Usa la propiedad de PREFIJO CONTIGUO que garantiza R10: los slots
        # activos de un vehículo son 0,1,...,m (sin huecos). Por tanto el
        # último activo es el slot m donde A[k]=1 y A[k+1]=0.
        #
        #   R10b  A[v,k] = 1 ⟺ Σ_r W[v,r,k] ≥ 1     (definición de actividad)
        #   R10c  Σ_k L[v,k] = U[v]                  (exactamente 1 último ⟺ usado)
        #   R10d  L[v,k] ≤ A[v,k]                    (el último debe ser activo)
        #   R10e  L[v,k] ≤ A[v,k] − A[v,k+1] + (k==K-1)   (es frontera de actividad)
        #         ⇒ L solo puede valer 1 donde el slot siguiente ya NO está activo.
        # ═══════════════════════════════════════════════════════════════════
        if vehiculos_no_retorna:
            print("   [R10b] Actividad de slot: A_{v,k}=1 ⟺ Σ_r W_{v,r,k}≥1")
            print("   [R10c] Unicidad de último: Σ_k L_{v,k} = U_v")
            print("   [R10d/e] Frontera: L_{v,k} ≤ A_{v,k} ∧ A_{v,k}−A_{v,k+1}")
            for vid in vehiculos_no_retorna:
                K_v = min(K, self._K_por_vehiculo.get(vid, K))
                # Recolectar W por slot (solo slots existentes del vehículo)
                w_por_slot = {k: [] for k in range(K_v)}
                for o in O:
                    if puede_usar_vehiculo(vid, o):
                        for r in rutas_por_origen[o]:
                            for k in range(K_v):
                                if (vid, r, k) in W:
                                    w_por_slot[k].append(W[(vid, r, k)])
                # R10b: vincular A con W
                for k in range(K_v):
                    wk = w_por_slot[k]
                    if wk:
                        # A >= cada W   y   A <= Σ W   ⇒  A=1 ⟺ algún W=1
                        for w in wk:
                            self.solver.Add(A_act[(vid, k)] >= w, f"R10b_lo_{vid}_k{k}")
                        self.solver.Add(A_act[(vid, k)] <= sum(wk), f"R10b_hi_{vid}_k{k}")
                    else:
                        # Sin rutas posibles en este slot ⇒ inactivo
                        self.solver.Add(A_act[(vid, k)] == 0, f"R10b_zero_{vid}_k{k}")
                # R10c: exactamente un último slot ⟺ vehículo usado
                self.solver.Add(
                    sum(L_last[(vid, k)] for k in range(K_v)) == U[vid],
                    f"R10c_{vid}"
                )
                # R10d/e: L es la frontera superior de actividad
                for k in range(K_v):
                    self.solver.Add(L_last[(vid, k)] <= A_act[(vid, k)], f"R10d_{vid}_k{k}")
                    if k < K_v - 1:
                        # L[k] sólo puede ser 1 si A[k+1]=0  (k es el último activo)
                        self.solver.Add(
                            L_last[(vid, k)] <= A_act[(vid, k)] - A_act[(vid, k + 1)],
                            f"R10e_{vid}_k{k}"
                        )
                    # k == K_v-1: no hay slot siguiente, L[K_v-1] ≤ A[K_v-1] ya lo cubre R10d
        
        # ═══════════════════════════════════════════════════════════════════
        # ⚡ CORTES DE SIMETRÍA para vehículos idénticos
        # ═══════════════════════════════════════════════════════════════════
        # Si v1 y v2 tienen MISMA capacidad y costo fijo → U[v1] ≥ U[v2]
        # Esto evita que el solver explore permutaciones equivalentes
        # de vehículos idénticos (ej: 5 buses iguales → 5! = 120 simetrías)
        # ═══════════════════════════════════════════════════════════════════
        costo_fijo_default_sym = self.params.get('costo_fijo_base', 100)
        # 🆕 SEPARACIÓN: dos vehículos solo son INTERCAMBIABLES si comparten
        # capacidad, costo fijo, VELOCIDAD y MÁX. VIAJES. Antes el corte de
        # simetría ignoraba velocidad/K_v y podía forzar el uso de un vehículo
        # más lento o con menos viajes como si fuera idéntico a otro.
        def _sym_key(v):
            return (
                v['capacity'],
                v.get('fixed_cost', v.get('costo_fijo', costo_fijo_default_sym)),
                self._velocidad_vehiculo.get(v['id'], self._v_ref_kmh),
                self._K_por_vehiculo.get(v['id'], 0),
            )
        vehiculos_ordenados_sym = sorted(V, key=lambda v: _sym_key(v) + (v['id'],))
        num_cortes_simetria = 0
        for i_sym in range(len(vehiculos_ordenados_sym) - 1):
            v1_sym = vehiculos_ordenados_sym[i_sym]
            v2_sym = vehiculos_ordenados_sym[i_sym + 1]
            if _sym_key(v1_sym) == _sym_key(v2_sym):
                self.solver.Add(
                    U[v1_sym['id']] >= U[v2_sym['id']],
                    f"SYM_{v1_sym['id']}_{v2_sym['id']}"
                )
                num_cortes_simetria += 1
        
        if num_cortes_simetria > 0:
            print(f"   [SYM] ⚡ {num_cortes_simetria} cortes de simetría (vehículos idénticos)")
        
        # Makespan
        print("   [MS] Makespan: T^ms ≥ T^fin_{v,k}")
        for v in V:
            for k in range(K):
                self.solver.Add(T_makespan >= T_fin[(v['id'], k)], f"MS_{v['id']}_k{k}")
        
        # ═══════════════════════════════════════════════════════════════════
        # FUNCIÓN OBJETIVO
        # ═══════════════════════════════════════════════════════════════════
        print("\n🎯 Definiendo función objetivo...")
        
        # ✅ CORREGIDO: Usar costo fijo INDIVIDUAL de cada vehículo
        # Soporta 'fixed_cost' (Interfaz.py) y 'costo_fijo' (pruebas)
        costo_fijo_default = self.params.get('costo_fijo_base', 100)
        costo_fijo = sum(
            v.get('fixed_cost', v.get('costo_fijo', costo_fijo_default)) * U[v['id']] 
            for v in V
        )
        
        # Mostrar costos fijos para verificación
        print("   Costos fijos por vehículo:")
        for v in V:
            cf = v.get('fixed_cost', v.get('costo_fijo', costo_fijo_default))
            print(f"      {v['id']}: C^f = ${cf}")
        
        # ═══════════════════════════════════════════════════════════════════════
        # COSTO VARIABLE CON CONFIGURACIÓN DE RETORNO A ORIGEN
        # ═══════════════════════════════════════════════════════════════════════
        # 🆕 FIX RETORNO (Asere 2026-05) — semántica fiel a la tesis (§I-F):
        #   RETORNA (δ_v=1): cada viaje paga ida+vuelta = c·(d_ida+d_reg)·W   ∀k.
        #   NO-RETORNA (δ_v=0): TODOS los ciclos pagan ida+vuelta (porque para
        #       iniciar el ciclo k+1 el vehículo debió regresar del ciclo k),
        #       EXCEPTO el ÚLTIMO ciclo, que paga solo ida. El ahorro del
        #       regreso del último ciclo se modela restando c·d_reg·RW, con
        #       RW[v,r,k] = W[v,r,k] ∧ L[v,k]  (ruta r corre en el último slot).
        #
        #   Costo(v no-retorna) = Σ_{r,k} c·(d_ida+d_reg)·W   −   Σ_{r,k} c·d_reg·RW
        #                       = (ida+vuelta en todo ciclo)   (descuento 1 regreso)
        #
        #   Linealización de RW = W ∧ L (W,L binarias; el descuento se MAXIMIZA
        #   en la minimización, así que basta el upper bound RW ≤ min(W,L)):
        #       RW ≤ W,   RW ≤ L
        # ═══════════════════════════════════════════════════════════════════════
        costo_variable = []
        print(f"\n   Configuración de retorno a origen:")
        for v in V:
            vid = v['id']
            retorna = self.retorna_origen.get(vid, True)  # Default: retorna
            print(f"      {vid}: {'🔄 RETORNA' if retorna else '📍 QUEDA (regreso descontado en último viaje)'}")
            
            for o in O:
                if puede_usar_vehiculo(vid, o):
                    for r in rutas_por_origen[o]:
                        for k in range(K):
                            if (vid, r, k) in W:
                                d_ida = self.distancias_rutas.get(r, 0)
                                d_reg = self.distancias_regreso.get(r, d_ida)
                                c_km = self.params['costo_km']

                                # TODOS los ciclos pagan ida+vuelta (también no-retorna)
                                costo_variable.append(c_km * (d_ida + d_reg) * W[(vid, r, k)])

                                # Si NO retorna: descontar el regreso SOLO del último ciclo
                                # usando la variable RW = W∧L creada arriba (compartida con R5).
                                if (vid, r, k) in RW_ult and d_reg > 0:
                                    costo_variable.append(-c_km * d_reg * RW_ult[(vid, r, k)])
        
        peso_ms = self.params.get('peso_makespan', 10.0)
        # ═══════════════════════════════════════════════════════════════════
        # DIAG-MAKESPAN (Asere 2026-05): a stderr para sortear redirect_stdout
        # ═══════════════════════════════════════════════════════════════════
        print(f"   [DIAG] peso_makespan recibido: {peso_ms}", file=sys.stderr)
        print(f"   [DIAG] max_time_units (horizonte): {self.max_time_units} ut "
              f"= {self.max_time_units * self.MINUTES_PER_UNIT / 60:.1f} h",
              file=sys.stderr)
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 PENALIZACIÓN POR NÚMERO DE VIAJES (incentiva empaquetamiento)
        # ═══════════════════════════════════════════════════════════════════
        # Sin esta penalización, el modelo no tiene incentivo para empaquetar
        # rutas con mismo destino cuando el makespan está fijo por otros vehículos
        epsilon = 0.001  # Penalización pequeña por viaje adicional
        penalizacion_viajes = []
        
        print(f"   [+] Penalización por viaje: ε = {epsilon}")
        
        for v in V:
            for k in range(K):
                # Variable binaria: 1 si el viaje (v,k) tiene al menos una ruta
                viaje_activo = self.solver.BoolVar(f"VA_{v['id']}_k{k}")
                
                # Recolectar todas las W para este (v,k)
                rutas_en_viaje = []
                for o in O:
                    if puede_usar_vehiculo(v['id'], o):
                        for r in rutas_por_origen[o]:
                            if (v['id'], r, k) in W:
                                rutas_en_viaje.append(W[(v['id'], r, k)])
                
                if rutas_en_viaje:
                    # viaje_activo = 1 si alguna ruta está activa en este viaje
                    for w in rutas_en_viaje:
                        self.solver.Add(viaje_activo >= w)
                    self.solver.Add(viaje_activo <= sum(rutas_en_viaje))
                    
                    penalizacion_viajes.append(epsilon * viaje_activo)
        
        # Objetivo = costos fijos + costos variables + makespan + penalización viajes
        objetivo = costo_fijo + sum(costo_variable) + peso_ms * T_makespan + sum(penalizacion_viajes)
        
        # Penalización por familias no cubiertas (holgura μ)
        M_mu_mono = 10000.0
        if hasattr(self, '_mu_mono') and self._mu_mono:
            penalizacion_mu = M_mu_mono * sum(
                self.tamanos_familia.get(r, 4) * mu_var
                for r, mu_var in self._mu_mono.items()
            )
            objetivo += penalizacion_mu
        
        self.solver.Minimize(objetivo)
        
        print(f"\n   min = Σ C^f·U + Σ C^km·d(v,r)·W + {peso_ms}·T^ms + {epsilon}·Σ viajes",
              file=sys.stderr)
        print(f"         donde d(v,r) = d_ida + d_reg (ida+vuelta) en todo ciclo; "
              f"los no-retorna descuentan d_reg solo en su último viaje (RW=W∧L)",
              file=sys.stderr)
        
        # ═══════════════════════════════════════════════════════════════════
        # RESOLVER
        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        # ⚡ WARM START JERÁRQUICO desde PI^D
        # ═══════════════════════════════════════════════════════════════════
        # Usa las rutas de PI^D para sugerir una asignación inicial al solver.
        # Asigna vehículos más grandes primero a rutas con más demanda.
        # Esto reduce el tiempo de exploración del branch-and-bound.
        # ═══════════════════════════════════════════════════════════════════
        try:
            rutas_por_demanda = sorted(
                [(rid, rinfo.get('personas', 0), self.origenes_rutas.get(rid))
                 for rid, rinfo in self.rutas_procesadas.items()
                 if rinfo.get('personas', 0) > 0],
                key=lambda x: x[1], reverse=True
            )
            
            vehiculos_para_hint = {v['id']: {'cap': v['capacity'], 'k_usado': 0}
                                    for v in V}
            hints_vars = []
            hints_vals = []
            
            for rid, pers, origen in rutas_por_demanda:
                if not origen:
                    continue
                mejor_vid = None
                mejor_cap = 0
                for v_h in V:
                    vh_id = v_h['id']
                    vh_info = vehiculos_para_hint[vh_id]
                    if (vh_info['k_usado'] < K and
                        v_h['capacity'] >= self.tamanos_familia.get(rid, 4) and
                        puede_usar_vehiculo(vh_id, origen) and
                        v_h['capacity'] > mejor_cap):
                        mejor_vid = vh_id
                        mejor_cap = v_h['capacity']
                
                if mejor_vid:
                    k_h = vehiculos_para_hint[mejor_vid]['k_usado']
                    key_h = (mejor_vid, rid, k_h)
                    if key_h in W:
                        hints_vars.append(W[key_h])
                        hints_vals.append(1)
                        vehiculos_para_hint[mejor_vid]['k_usado'] += 1
            
            if hints_vars:
                self.solver.SetHint(hints_vars, hints_vals)
                print(f"   ⚡ Warm Start: {len(hints_vars)} asignaciones sugeridas al solver")
        except Exception as e_ws:
            print(f"   ⚠️ Warm Start omitido: {e_ws}")
        
        print("\n🚀 RESOLVIENDO MODELO...")
        self.status = self.solver.Solve()
        
        status_str = {
            pywraplp.Solver.OPTIMAL: "OPTIMAL",
            pywraplp.Solver.FEASIBLE: "FEASIBLE",
            pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
            pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
            pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
        }
        
        print("=" * 80)
        print(f"✅ STATUS: {status_str.get(self.status, 'UNKNOWN')}")
        
        if self.status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            self._extraer_solucion(V, O, rutas_por_origen, K, OA, W, F, T_inicio, T_fin, U, T_makespan)
        
        return self.status
    
    def _extraer_solucion(self, V, O, rutas_por_origen, K, OA, W, F, T_inicio, T_fin, U, T_makespan):
        """Extrae y muestra la solución."""
        self.makespan = int(T_makespan.solution_value())
        makespan_min = self.makespan * self.MINUTES_PER_UNIT
        self.costo_total = self.solver.Objective().Value()  # ✅ Compatibilidad Interfaz.py
        
        # ═══════════════════════════════════════════════════════════════════
        # DIAG-MAKESPAN POST-SOLVE (Asere 2026-05) — a stderr
        # Diagnóstico crítico: ¿qué T_fin produce el makespan? ¿es real o
        # vienen de vehículos no usados / viajes vacíos?
        # ═══════════════════════════════════════════════════════════════════
        peso_ms_diag = self.params.get('peso_makespan', 10.0)
        print(f"\n   [DIAG-POST] === DIAGNÓSTICO MAKESPAN ===", file=sys.stderr)
        print(f"   [DIAG-POST] T^ms óptimo = {self.makespan} ut = "
              f"{makespan_min/60:.2f} h", file=sys.stderr)
        print(f"   [DIAG-POST] max_time_units = {self.max_time_units} ut "
              f"({self.max_time_units * self.MINUTES_PER_UNIT / 60:.1f} h)",
              file=sys.stderr)
        print(f"   [DIAG-POST] saturación = "
              f"{100*self.makespan/max(self.max_time_units,1):.1f}% del horizonte",
              file=sys.stderr)
        print(f"   [DIAG-POST] peso_ms · T^ms en F.O. = "
              f"{peso_ms_diag * self.makespan:.2f} "
              f"(de {self.costo_total:.2f} = "
              f"{100*peso_ms_diag*self.makespan/max(self.costo_total,1):.2f}%)",
              file=sys.stderr)
        # Identificar quién(es) imponen el makespan: T_fin = T^ms
        n_v_usados = 0
        n_v_no_usados = 0
        impositores = []
        tfin_no_usados = []
        for v in V:
            vid = v['id']
            u_val = U[vid].solution_value()
            usado = u_val > 0.5
            if usado: n_v_usados += 1
            else: n_v_no_usados += 1
            for k in range(K):
                tfin_val = int(T_fin[(vid, k)].solution_value())
                if tfin_val == self.makespan and self.makespan > 0:
                    impositores.append((vid, k, usado))
                if not usado and tfin_val > 0:
                    tfin_no_usados.append((vid, k, tfin_val))
        print(f"   [DIAG-POST] vehículos USADOS: {n_v_usados} / {len(V)}",
              file=sys.stderr)
        print(f"   [DIAG-POST] vehículos NO usados: {n_v_no_usados}", file=sys.stderr)
        print(f"   [DIAG-POST] T_fin = T^ms en {len(impositores)} viajes",
              file=sys.stderr)
        if impositores[:3]:
            for vid, k, usado in impositores[:3]:
                tag = "USADO" if usado else "🚨 NO_USADO"
                print(f"               → {vid} k={k} ({tag})", file=sys.stderr)
        if tfin_no_usados:
            print(f"   [DIAG-POST] 🚨 T_fin > 0 en vehículos NO usados: "
                  f"{len(tfin_no_usados)} casos (R5b NO está cerrando!)",
                  file=sys.stderr)
            for vid, k, tf in tfin_no_usados[:3]:
                print(f"               → {vid} k={k} T_fin={tf} ut",
                      file=sys.stderr)
        else:
            print(f"   [DIAG-POST] ✓ T_fin=0 en todos los vehículos no usados "
                  f"(R5b cerrando bien)", file=sys.stderr)
        print(f"   [DIAG-POST] ============================\n", file=sys.stderr)
        
        print("\n" + "=" * 80)
        print("📋 SOLUCIÓN DEL MODELO PII^D (REFORMULADO SIN Z NI Y)")
        print("=" * 80)
        
        print(f"\n⏱️  Makespan: T^ms = {self.makespan} ut = {makespan_min} min")
        print(f"💰 Costo total: ${self.costo_total:.2f}")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 COBERTURA REAL (Asere 2026-05): sumar lo realmente transportado (F)
        # y compararlo con la demanda. El reporte debe decir la VERDAD, no la
        # demanda. Si μ_r > 0 hay familias no cubiertas.
        # ═══════════════════════════════════════════════════════════════════
        fam_demanda_total = 0
        pers_demanda_total = 0
        fam_transp_total = 0
        pers_transp_total = 0
        cobertura_por_ruta = {}
        for o in O:
            for r in rutas_por_origen[o]:
                f_r = self.rutas_procesadas[r].get('familias', 0)
                h_r = self.tamanos_familia.get(r, self.rutas_procesadas[r].get('h', 4))
                fam_transp_r = 0
                for v in V:
                    for k in range(K):
                        if (v['id'], r, k) in F:
                            fam_transp_r += int(round(F[(v['id'], r, k)].solution_value()))
                fam_demanda_total += f_r
                pers_demanda_total += f_r * h_r
                fam_transp_total += fam_transp_r
                pers_transp_total += fam_transp_r * h_r
                cobertura_por_ruta[r] = {
                    'fam_demanda': f_r, 'fam_transp': fam_transp_r,
                    'pers_demanda': f_r * h_r, 'pers_transp': fam_transp_r * h_r,
                }
        pct_cob = (pers_transp_total / pers_demanda_total * 100) if pers_demanda_total > 0 else 100.0
        self.cobertura = {
            'fam_demanda': fam_demanda_total, 'fam_transp': fam_transp_total,
            'pers_demanda': pers_demanda_total, 'pers_transp': pers_transp_total,
            'pct': pct_cob, 'por_ruta': cobertura_por_ruta,
            'completa': fam_transp_total >= fam_demanda_total,
        }
        # Exponer también lo que el resto del sistema lee como "evacuadas"
        self.personas_evacuadas = pers_transp_total
        self.familias_evacuadas = fam_transp_total
        
        print(f"👥 Cobertura REAL: {pers_transp_total}/{pers_demanda_total} personas "
              f"({pct_cob:.1f}%), {fam_transp_total}/{fam_demanda_total} familias")
        if not self.cobertura['completa']:
            diag = getattr(self, '_diag_factibilidad', {})
            if diag.get('infactible_por_tiempo'):
                print(f"   🔴 Cobertura parcial por INFACTIBILIDAD ESTRUCTURAL "
                      f"(horizonte/velocidad insuficientes: K_cap={diag.get('K_cap')} > "
                      f"K_tiempo={diag.get('K_tiempo')}).")
            else:
                print(f"   🟠 Cobertura parcial: {fam_demanda_total - fam_transp_total} "
                      f"familias sin transportar (revise flota/horizonte).")
        
        self.solucion = {'vehiculos': {}, 'rutas_asignadas': set()}
        self.resultados = []
        self.U = {}
        
        print(f"\n🚐 ASIGNACIONES DE VEHÍCULOS:")
        print("-" * 70)
        
        for v in V:
            vid = v['id']
            self.U[vid] = U[vid].solution_value()
            
            if U[vid].solution_value() > 0.5:
                # Determinar origen asignado
                origen_asig = None
                
                # Opción 1: Usar OA si existe
                if OA:
                    for o in O:
                        if (vid, o) in OA and OA[(vid, o)].solution_value() > 0.5:
                            origen_asig = o
                            break
                
                # Opción 2: Si no hay OA, inferir del origen de las rutas usadas
                if origen_asig is None:
                    for o in O:
                        if self.matriz_vo.puede_asignar(vid, o):
                            for r in rutas_por_origen.get(o, []):
                                for k in range(K):
                                    if (vid, r, k) in W and W[(vid, r, k)].solution_value() > 0.5:
                                        origen_asig = o
                                        break
                                if origen_asig:
                                    break
                        if origen_asig:
                            break
                
                print(f"\n   {vid} (Cap={v['capacity']}p) → Origen: {origen_asig}")
                
                self.solucion['vehiculos'][vid] = {
                    'origen': origen_asig,
                    'viajes': [],
                    'capacidad': v['capacity']
                }
                
                # ═══════════════════════════════════════════════════════════════
                # AGRUPAR RUTAS POR SLOT (k) - Múltiples rutas pueden estar en el mismo viaje
                # ═══════════════════════════════════════════════════════════════
                for k in range(K):
                    t_ini = int(T_inicio[(vid, k)].solution_value())
                    t_fin = int(T_fin[(vid, k)].solution_value())
                    
                    # Recolectar TODAS las rutas activas en este slot
                    rutas_en_slot = []
                    familias_totales = {}  # {ruta_id: familias} para evitar duplicados
                    
                    for o in O:
                        if self.matriz_vo.puede_asignar(vid, o):
                            for r in rutas_por_origen[o]:
                                if (vid, r, k) in W and W[(vid, r, k)].solution_value() > 0.5:
                                    rutas_en_slot.append(r)
                                
                                # Contar familias de TODAS las rutas (incluyendo consolidadas)
                                if (vid, r, k) in F:
                                    f_val = int(F[(vid, r, k)].solution_value())
                                    if f_val > 0:
                                        familias_totales[r] = f_val
                    
                    if not rutas_en_slot:
                        continue
                    
                    # Calcular totales del viaje
                    total_familias = 0
                    total_personas = 0
                    rutas_principales = []  # Rutas con W=1 (contenedoras)
                    rutas_consolidadas = {}  # Subrutas consolidadas
                    
                    for r, f_r in familias_totales.items():
                        h_r = self.tamanos_familia.get(r, 4)
                        if r in rutas_en_slot:
                            # Ruta principal (W=1)
                            rutas_principales.append({
                                'id': r,
                                'familias': f_r,
                                'h': h_r,
                                'personas': f_r * h_r,
                                'secuencia': '→'.join(self.rutas_procesadas.get(r, {}).get('secuencia', []))
                            })
                            total_familias += f_r
                            total_personas += f_r * h_r
                        else:
                            # Ruta consolidada (F>0 pero W=0)
                            rutas_consolidadas[r] = f_r
                            total_familias += f_r
                            total_personas += f_r * h_r
                    
                    # Encontrar la ruta más larga (para mostrar como ruta principal del viaje)
                    ruta_principal = max(rutas_principales, key=lambda x: len(x['secuencia'])) if rutas_principales else None
                    
                    if ruta_principal:
                        t_ini_min = t_ini * self.MINUTES_PER_UNIT
                        t_fin_min = t_fin * self.MINUTES_PER_UNIT
                        
                        # Mostrar viaje
                        print(f"      Viaje {k}: {ruta_principal['secuencia']}")
                        print(f"               Total: {total_familias}fam → {total_personas}p")
                        print(f"               T=[{t_ini}→{t_fin}] ut = [{t_ini_min}→{t_fin_min}] min")
                        
                        # Mostrar desglose
                        if len(rutas_principales) > 1 or rutas_consolidadas:
                            print(f"               📦 EMPAQUETAMIENTO:")
                            for rp in rutas_principales:
                                destino = self.destinos_rutas.get(rp['id'], '?')
                                print(f"                  → R{rp['id']} ({rp['secuencia']}→{destino}): {rp['familias']}fam (h={rp['h']}) = {rp['personas']}p")
                            for r_cons, f_cons in rutas_consolidadas.items():
                                h_cons = self.tamanos_familia.get(r_cons, 4)
                                sec_cons = '→'.join(self.rutas_procesadas.get(r_cons, {}).get('secuencia', []))
                                destino_cons = self.destinos_rutas.get(r_cons, '?')
                                print(f"                  🔀 R{r_cons} ({sec_cons}→{destino_cons}): {f_cons}fam (h={h_cons}) = {f_cons*h_cons}p [CONSOLIDADA]")
                        
                        # Crear info del viaje (UN solo viaje por slot)
                        viaje_info = {
                            'viaje': k,
                            'ruta_id': ruta_principal['id'],
                            'ruta': ruta_principal['secuencia'],
                            'familias': total_familias,
                            'h': ruta_principal['h'],
                            'personas': total_personas,
                            'T_inicio': t_ini,
                            'T_fin': t_fin,
                            'rutas_principales': rutas_principales,
                            'consolidaciones': rutas_consolidadas
                        }
                        
                        self.solucion['vehiculos'][vid]['viajes'].append(viaje_info)
                        for rp in rutas_principales:
                            # ✅ Asegurar que el ID sea hashable antes de agregar al set
                            rp_id = rp['id']
                            if isinstance(rp_id, (int, str, float)):
                                self.solucion['rutas_asignadas'].add(rp_id)
                            else:
                                # Convertir a string si no es hashable
                                self.solucion['rutas_asignadas'].add(str(rp_id))
                        
                        self.resultados.append({
                            'vehiculo_id': vid,
                            'origen': origen_asig,
                            'viaje': k,
                            'ruta_id': ruta_principal['id'],
                            'ruta': ruta_principal['secuencia'],
                            'familias': total_familias,
                            'h': ruta_principal['h'],
                            'personas': total_personas,
                            'T_inicio': t_ini,
                            'T_fin': t_fin,
                            'rutas_empaquetadas': [rp['id'] for rp in rutas_principales],
                            'consolidaciones': rutas_consolidadas
                        })
        
        # Resumen
        total_fam = sum(r['familias'] for r in self.resultados)
        total_pers = sum(r['personas'] for r in self.resultados)
        
        total_fam_esperado = sum(r.get('familias', 0) for r in self.rutas_procesadas.values())
        total_pers_esperado = sum(r.get('personas', 0) for r in self.rutas_procesadas.values())
        vehiculos_usados = sum(1 for vid in self.U if self.U[vid] > 0.5)
        
        print("-" * 70)
        print(f"\n📊 RESUMEN DE LA SOLUCIÓN:")
        print(f"   Vehículos usados: {vehiculos_usados}/{len(V)}")
        print(f"   Familias transportadas: {total_fam}/{total_fam_esperado}")
        print(f"   Personas transportadas: {total_pers}/{total_pers_esperado}")
        
        if total_fam >= total_fam_esperado:
            print(f"   ✅ Cobertura completa")
        else:
            print(f"   ⚠️ Cobertura parcial: {total_fam}/{total_fam_esperado} familias")
        
        # ═══════════════════════════════════════════════════════════════════════
        # ATRIBUTOS DE COMPATIBILIDAD CON Interfaz.py
        # ═══════════════════════════════════════════════════════════════════════
        self.vehiculos_usados = {vid: (1 if self.U.get(vid, 0) > 0.5 else 0) for vid in self.U}
        
        self.asignaciones_origen = {}
        self.asignaciones = {}
        
        for vid, info in self.solucion.get('vehiculos', {}).items():
            self.asignaciones_origen[vid] = info.get('origen', '-')
            self.asignaciones[vid] = []
            retorna_vid = self.retorna_origen.get(vid, True)
            viajes_vid = info.get('viajes', [])
            n_viajes_vid = len(viajes_vid)
            for idx_viaje, viaje in enumerate(viajes_vid):
                # 🆕 FIX RETORNO: marcar el ÚLTIMO viaje (los viajes vienen en
                # orden de slot k ascendente, por lo que el último de la lista
                # es el último ciclo activo del vehículo).
                es_ultimo = (idx_viaje == n_viajes_vid - 1)
                # Ya tiene los totales correctos (familias y personas incluyen consolidaciones)
                viaje_compat = {
                    'ruta_id': viaje.get('ruta_id'),
                    'ruta': viaje.get('ruta'),
                    'familias': viaje.get('familias', 0),
                    'h': viaje.get('h', 4),
                    'h_ruta': viaje.get('h', 4),
                    'personas': viaje.get('personas', 0),
                    'T_inicio': viaje.get('T_inicio', 0),
                    'T_fin': viaje.get('T_fin', 0),
                    'tiempo_inicio': viaje.get('T_inicio', 0),
                    'tiempo_fin': viaje.get('T_fin', 0),
                    'origen': self.asignaciones_origen[vid],
                    'origen_asignado': self.asignaciones_origen[vid],
                    'distancia': self.distancias_rutas.get(viaje.get('ruta_id'), 0),
                    'distancia_regreso': self.distancias_regreso.get(viaje.get('ruta_id'), 0),
                    'rutas_empaquetadas': viaje.get('rutas_principales', []),
                    'consolidaciones': viaje.get('consolidaciones', {}),
                    # 🆕 Flags de retorno para reporte de costos consistente:
                    #   retorna=True            → todos los viajes pagan regreso.
                    #   retorna=False           → todos pagan regreso EXCEPTO es_ultimo_viaje.
                    'retorna': retorna_vid,
                    'es_ultimo_viaje': es_ultimo,
                }
                self.asignaciones[vid].append(viaje_compat)
        
        # Vehículos no usados también deben estar en asignaciones
        for v in V:
            vid = v['id']
            if vid not in self.asignaciones:
                self.asignaciones[vid] = []
            if vid not in self.asignaciones_origen:
                self.asignaciones_origen[vid] = '-'
    
    # ═══════════════════════════════════════════════════════════════════════
    # GANTT Y EXPORTACIÓN
    # ═══════════════════════════════════════════════════════════════════════
    def generar_gantt(self, archivo_salida: str = 'gantt_pii.png'):
        """Genera diagrama de Gantt con desglose de rutas empaquetadas."""
        if not self.solucion or not self.solucion.get('vehiculos'):
            print("⚠️ No hay solución para generar Gantt")
            return
        
        fig, ax = plt.subplots(figsize=(16, max(6, len(self.solucion['vehiculos']) * 1.5)))
        
        colores = plt.cm.Set3(np.linspace(0, 1, 12))
        min_per_unit = float(self.MINUTES_PER_UNIT)
        
        vehiculos_ordenados = sorted(self.solucion['vehiculos'].keys())
        y_positions = {vid: i for i, vid in enumerate(vehiculos_ordenados)}
        
        for vid, info in self.solucion['vehiculos'].items():
            y = y_positions[vid]
            
            for viaje in info['viajes']:
                t_ini = viaje['T_inicio'] * min_per_unit
                t_fin = viaje['T_fin'] * min_per_unit
                duracion = t_fin - t_ini
                
                if duracion > 0:
                    # Borde diferente si hay consolidación
                    tiene_consol = bool(viaje.get('consolidaciones'))
                    tiene_empaq = len(viaje.get('rutas_principales', [])) > 1
                    
                    if tiene_consol:
                        edge_color = 'red'
                        edge_width = 2.5
                    elif tiene_empaq:
                        edge_color = 'blue'
                        edge_width = 2
                    else:
                        edge_color = 'black'
                        edge_width = 1
                    
                    color_idx = hash(viaje['ruta_id']) % len(colores)
                    
                    rect = patches.Rectangle(
                        (t_ini, y - 0.4), duracion, 0.8,
                        linewidth=edge_width, edgecolor=edge_color,
                        facecolor=colores[color_idx], alpha=0.7
                    )
                    ax.add_patch(rect)
                    
                    # Construir etiqueta con desglose de rutas
                    rutas_principales = viaje.get('rutas_principales', [])
                    consolidaciones = viaje.get('consolidaciones', {})
                    
                    if rutas_principales or consolidaciones:
                        # Mostrar cada ruta empaquetada
                        lineas = []
                        for rp in rutas_principales:
                            rp_id = rp.get('id', '?') if isinstance(rp, dict) else rp
                            rp_h = rp.get('h', 4) if isinstance(rp, dict) else 4
                            rp_fam = rp.get('familias', 0) if isinstance(rp, dict) else 0
                            rp_pers = rp.get('personas', 0) if isinstance(rp, dict) else 0
                            lineas.append(f"R{rp_id}:{rp_fam}f(h={rp_h})={rp_pers}p")
                        
                        for r_cons, f_cons in consolidaciones.items():
                            h_cons = self.tamanos_familia.get(r_cons, 4)
                            pers_cons = f_cons * h_cons
                            lineas.append(f"[R{r_cons}:{f_cons}f(h={h_cons})={pers_cons}p]")
                        
                        # Mostrar texto multilínea
                        label = '\n'.join(lineas)
                        ax.text(t_ini + duracion/2, y, label,
                                ha='center', va='center', fontsize=7, fontweight='bold',
                                linespacing=0.9)
                    else:
                        # Formato simple
                        fam = viaje['familias']
                        h = viaje['h']
                        pers = viaje['personas']
                        label = f"{fam}f(h={h})={pers}p"
                        ax.text(t_ini + duracion/2, y, label,
                                ha='center', va='center', fontsize=8, fontweight='bold')
        
        # Configuración
        ax.set_xlim(-5, self.makespan * min_per_unit + 20)
        ax.set_ylim(-0.5, len(vehiculos_ordenados) - 0.5)
        ax.set_yticks(range(len(vehiculos_ordenados)))
        ax.set_yticklabels(vehiculos_ordenados)
        ax.set_xlabel('Tiempo (minutos)')
        ax.set_ylabel('Vehículo')
        ax.set_title(f'Gantt PII^D - Makespan: {self.makespan} ut ({self.makespan * min_per_unit} min)\n'
                     f'Borde azul=Empaquetamiento | Borde rojo=Consolidación | [Rx]=Consolidada')
        ax.grid(True, axis='x', alpha=0.3)
        ax.axvline(x=self.makespan * min_per_unit, color='red', linestyle='--', linewidth=2, label='Makespan')
        
        plt.tight_layout()
        plt.savefig(archivo_salida, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Gantt guardado: {archivo_salida}")
    
    def exportar_excel(self, archivo_salida: str = 'solucion_pii.xlsx'):
        """Exporta solución a Excel con desglose completo de empaquetamiento."""
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            print("⚠️ openpyxl no disponible")
            return
        
        wb = Workbook()
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 1: RESUMEN EJECUTIVO
        # ═══════════════════════════════════════════════════════════════════
        ws = wb.active
        ws.title = "Resumen Ejecutivo"
        
        ws['A1'] = "SOLUCIÓN PII^D - SCHEDULING VEHICULAR CON EMPAQUETAMIENTO"
        ws['A1'].font = Font(bold=True, size=14)
        
        ws['A3'] = "Makespan (ut):"
        ws['B3'] = self.makespan
        ws['A4'] = "Makespan (min):"
        ws['B4'] = self.makespan * self.MINUTES_PER_UNIT
        ws['A5'] = "Costo Total:"
        ws['B5'] = f"${self.solver.Objective().Value():.2f}" if self.solver else "N/A"
        ws['A6'] = "Vehículos Usados:"
        ws['B6'] = sum(1 for u in self.U.values() if u > 0.5)
        
        total_fam = sum(r.get('familias', 0) for r in self.rutas_procesadas.values())
        total_pers = sum(r.get('personas', 0) for r in self.rutas_procesadas.values())
        ws['A7'] = "Familias Evacuadas:"
        ws['B7'] = total_fam
        ws['A8'] = "Personas Evacuadas:"
        ws['B8'] = total_pers
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 2: PROGRAMACIÓN DE VIAJES (con desglose por ruta)
        # ═══════════════════════════════════════════════════════════════════
        ws2 = wb.create_sheet("Programación Viajes")
        headers = ['Vehículo', 'Viaje #', 'Tipo', 'ID Ruta', 'Secuencia', 'Destino', 
                   'h', 'Familias', 'Personas', 'T Inicio', 'T Fin', 'Hora Inicio', 'Hora Fin']
        
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        viaje_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        
        for col, header in enumerate(headers, 1):
            cell = ws2.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.border = thin_border
        
        row = 2
        hora_base = datetime.strptime("08:00", "%H:%M")
        
        for vid, info in self.solucion.get('vehiculos', {}).items():
            for viaje in info['viajes']:
                t_ini = viaje['T_inicio']
                t_fin = viaje['T_fin']
                hora_ini = hora_base + timedelta(minutes=t_ini * self.MINUTES_PER_UNIT)
                hora_fin = hora_base + timedelta(minutes=t_fin * self.MINUTES_PER_UNIT)
                
                # Fila de RESUMEN del viaje (en verde)
                ws2.cell(row=row, column=1, value=vid).fill = viaje_fill
                ws2.cell(row=row, column=2, value=viaje['viaje']).fill = viaje_fill
                ws2.cell(row=row, column=3, value="📦 VIAJE").fill = viaje_fill
                ws2.cell(row=row, column=4, value="-").fill = viaje_fill
                ws2.cell(row=row, column=5, value=viaje['ruta']).fill = viaje_fill
                ws2.cell(row=row, column=6, value="-").fill = viaje_fill
                ws2.cell(row=row, column=7, value="-").fill = viaje_fill
                ws2.cell(row=row, column=8, value=viaje['familias']).fill = viaje_fill
                ws2.cell(row=row, column=9, value=viaje['personas']).fill = viaje_fill
                ws2.cell(row=row, column=10, value=t_ini).fill = viaje_fill
                ws2.cell(row=row, column=11, value=t_fin).fill = viaje_fill
                ws2.cell(row=row, column=12, value=hora_ini.strftime("%H:%M")).fill = viaje_fill
                ws2.cell(row=row, column=13, value=hora_fin.strftime("%H:%M")).fill = viaje_fill
                for c in range(1, 14):
                    ws2.cell(row=row, column=c).font = Font(bold=True)
                    ws2.cell(row=row, column=c).border = thin_border
                row += 1
                
                # Filas de DETALLE: rutas principales (W=1)
                for rp in viaje.get('rutas_principales', []):
                    destino = self.destinos_rutas.get(rp['id'], '?')
                    ws2.cell(row=row, column=1, value="").border = thin_border
                    ws2.cell(row=row, column=2, value="").border = thin_border
                    ws2.cell(row=row, column=3, value="→ Principal").border = thin_border
                    ws2.cell(row=row, column=4, value=f"R{rp['id']}").border = thin_border
                    ws2.cell(row=row, column=5, value=rp['secuencia']).border = thin_border
                    ws2.cell(row=row, column=6, value=destino).border = thin_border
                    ws2.cell(row=row, column=7, value=rp['h']).border = thin_border
                    ws2.cell(row=row, column=8, value=rp['familias']).border = thin_border
                    ws2.cell(row=row, column=9, value=rp['personas']).border = thin_border
                    for c in range(10, 14):
                        ws2.cell(row=row, column=c, value="").border = thin_border
                    row += 1
                
                # Filas de DETALLE: rutas consolidadas (F>0, W=0)
                for r_cons, f_cons in viaje.get('consolidaciones', {}).items():
                    h_cons = self.tamanos_familia.get(r_cons, 4)
                    sec_cons = '→'.join(self.rutas_procesadas.get(r_cons, {}).get('secuencia', []))
                    destino_cons = self.destinos_rutas.get(r_cons, '?')
                    ws2.cell(row=row, column=1, value="").border = thin_border
                    ws2.cell(row=row, column=2, value="").border = thin_border
                    cell = ws2.cell(row=row, column=3, value="🔀 Consolidada")
                    cell.font = Font(italic=True, color="666666")
                    cell.border = thin_border
                    ws2.cell(row=row, column=4, value=f"R{r_cons}").border = thin_border
                    ws2.cell(row=row, column=5, value=sec_cons).border = thin_border
                    ws2.cell(row=row, column=6, value=destino_cons).border = thin_border
                    ws2.cell(row=row, column=7, value=h_cons).border = thin_border
                    ws2.cell(row=row, column=8, value=f_cons).border = thin_border
                    ws2.cell(row=row, column=9, value=f_cons * h_cons).border = thin_border
                    for c in range(10, 14):
                        ws2.cell(row=row, column=c, value="").border = thin_border
                    row += 1
        
        # Ajustar anchos
        ws2.column_dimensions['A'].width = 10
        ws2.column_dimensions['B'].width = 8
        ws2.column_dimensions['C'].width = 14
        ws2.column_dimensions['D'].width = 8
        ws2.column_dimensions['E'].width = 20
        ws2.column_dimensions['F'].width = 10
        ws2.column_dimensions['G'].width = 6
        ws2.column_dimensions['H'].width = 10
        ws2.column_dimensions['I'].width = 10
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 3: DETALLE POR VEHÍCULO
        # ═══════════════════════════════════════════════════════════════════
        ws3 = wb.create_sheet("Detalle por Vehículo")
        row = 1
        
        ws3.cell(row=row, column=1, value="DETALLE DE OPERACIÓN POR VEHÍCULO")
        ws3.cell(row=row, column=1).font = Font(bold=True, size=12)
        row += 2
        
        for vid, info in self.solucion.get('vehiculos', {}).items():
            # Encabezado del vehículo
            ws3.cell(row=row, column=1, value=f"Vehículo: {vid}")
            ws3.cell(row=row, column=1).font = Font(bold=True)
            ws3.cell(row=row, column=2, value=f"Origen: {info.get('origen', '-')}")
            ws3.cell(row=row, column=3, value=f"Capacidad: {info.get('capacidad', '?')}p")
            row += 1
            
            if not info['viajes']:
                ws3.cell(row=row, column=1, value="  (Sin viajes asignados)")
                row += 2
                continue
            
            # Headers de detalle
            det_headers = ['Viaje', 'ID Ruta', 'Secuencia', 'Destino', 'h', 'Familias', 'Personas', 'Tipo']
            for col, h in enumerate(det_headers, 1):
                cell = ws3.cell(row=row, column=col, value=h)
                cell.font = Font(bold=True)
                cell.fill = header_fill
                cell.font = Font(bold=True, color="FFFFFF")
                cell.border = thin_border
            row += 1
            
            total_fam_v = 0
            total_pers_v = 0
            
            for viaje in info['viajes']:
                viaje_num = viaje['viaje']
                
                # Rutas principales
                for rp in viaje.get('rutas_principales', []):
                    destino = self.destinos_rutas.get(rp['id'], '?')
                    ws3.cell(row=row, column=1, value=viaje_num).border = thin_border
                    ws3.cell(row=row, column=2, value=f"R{rp['id']}").border = thin_border
                    ws3.cell(row=row, column=3, value=rp['secuencia']).border = thin_border
                    ws3.cell(row=row, column=4, value=destino).border = thin_border
                    ws3.cell(row=row, column=5, value=rp['h']).border = thin_border
                    ws3.cell(row=row, column=6, value=rp['familias']).border = thin_border
                    ws3.cell(row=row, column=7, value=rp['personas']).border = thin_border
                    ws3.cell(row=row, column=8, value="Principal").border = thin_border
                    total_fam_v += rp['familias']
                    total_pers_v += rp['personas']
                    row += 1
                
                # Rutas consolidadas
                for r_cons, f_cons in viaje.get('consolidaciones', {}).items():
                    h_cons = self.tamanos_familia.get(r_cons, 4)
                    sec_cons = '→'.join(self.rutas_procesadas.get(r_cons, {}).get('secuencia', []))
                    destino_cons = self.destinos_rutas.get(r_cons, '?')
                    pers_cons = f_cons * h_cons
                    
                    ws3.cell(row=row, column=1, value=viaje_num).border = thin_border
                    ws3.cell(row=row, column=2, value=f"R{r_cons}").border = thin_border
                    ws3.cell(row=row, column=3, value=sec_cons).border = thin_border
                    ws3.cell(row=row, column=4, value=destino_cons).border = thin_border
                    ws3.cell(row=row, column=5, value=h_cons).border = thin_border
                    ws3.cell(row=row, column=6, value=f_cons).border = thin_border
                    ws3.cell(row=row, column=7, value=pers_cons).border = thin_border
                    cell = ws3.cell(row=row, column=8, value="Consolidada")
                    cell.font = Font(italic=True)
                    cell.border = thin_border
                    total_fam_v += f_cons
                    total_pers_v += pers_cons
                    row += 1
            
            # Total del vehículo
            ws3.cell(row=row, column=1, value="TOTAL:").font = Font(bold=True)
            ws3.cell(row=row, column=6, value=total_fam_v).font = Font(bold=True)
            ws3.cell(row=row, column=7, value=total_pers_v).font = Font(bold=True)
            row += 2
        
        ws3.column_dimensions['C'].width = 20
        ws3.column_dimensions['D'].width = 10
        
        wb.save(archivo_salida)
        print(f"✅ Excel guardado: {archivo_salida}")


# ═══════════════════════════════════════════════════════════════════════════
# FUNCIÓN DE PRUEBA
# ═══════════════════════════════════════════════════════════════════════════
def test_consolidacion():
    """
    Prueba del modelo con rutas que tienen relaciones de contención.
    
    Escenario:
    - Ruta 1: A1→F1 (subruta)
    - Ruta 2: A1→F1→R1→F2 (contiene a Ruta 1)
    - Ruta 3: A1→F1 (otra subruta)
    
    El modelo debe decidir si:
    - Hacer viajes separados para cada ruta
    - O consolidar subrutas en viajes de rutas contenedoras
    """
    print("=" * 80)
    print("🧪 PRUEBA DE PII^D CON CONSOLIDACIÓN MATEMÁTICA")
    print("    El modelo DECIDE: ruta contenedora vs subrutas separadas")
    print("=" * 80)
    
    # Rutas con relaciones de contención
    rutas = {
        1: {'ruta': 'A1→F1', 'familias': 3, 'tamano_familia': 2, 'personas': 6, 'origen': 'A1', 'destino': 'F1'},
        2: {'ruta': 'A1→F1→R1→F2', 'familias': 1, 'tamano_familia': 4, 'personas': 4, 'origen': 'A1', 'destino': 'F2'},
        3: {'ruta': 'A1→F1', 'familias': 1, 'tamano_familia': 3, 'personas': 3, 'origen': 'A1', 'destino': 'F1'},
        4: {'ruta': 'A1→F1→R1→F2', 'familias': 1, 'tamano_familia': 3, 'personas': 3, 'origen': 'A1', 'destino': 'F2'},
        5: {'ruta': 'A1→F1→R1→F2', 'familias': 2, 'tamano_familia': 5, 'personas': 10, 'origen': 'A1', 'destino': 'F2'},
    }
    
    # Vehículos con diferentes capacidades
    vehiculos = [
        {'id': 'v1', 'capacity': 25, 'costo_fijo': 100},
        {'id': 'v2', 'capacity': 30, 'costo_fijo': 120},
    ]
    
    # Distancias
    arcos = {
        ('A1', 'F1'): 1.0,
        ('F1', 'R1'): 1.0,
        ('R1', 'F2'): 1.0,
        ('F1', 'A1'): 1.0,
        ('F2', 'A1'): 3.0,
    }
    
    print(f"\n📊 RUTAS DE ENTRADA:")
    print(f"   Ruta 1: A1→F1 (SUBRUTA)")
    print(f"   Ruta 2: A1→F1→R1→F2 (CONTIENE Ruta 1)")
    print(f"   Ruta 3: A1→F1 (SUBRUTA)")
    print(f"   Ruta 4: A1→F1→R1→F2 (CONTIENE Rutas 1,3)")
    print(f"   Ruta 5: A1→F1→R1→F2 (CONTIENE Rutas 1,3)")
    
    # Parámetros
    params = {
        'avg_speed_kmh': 40,
        'service_time_per_person': 0.02,
        'minutes_per_unit': 1,  # 1 min = 1 ut
        'horizon_hours': 8,
        'costo_km': 0.5,
        'costo_fijo_base': 100,
        'max_trips_per_vehicle': 10,
        'peso_makespan': 10.0
    }
    
    # Crear y resolver
    modelo = PII_Flota_Asig(
        rutas_problema_I=rutas,
        vehiculos=vehiculos,
        parametros_tiempo=params
    )
    
    modelo.preprocesar_rutas(arcos)
    status = modelo.resolver()
    
    if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        modelo.generar_gantt('gantt_consolidacion_test.png')
        modelo.exportar_excel('solucion_consolidacion_test.xlsx')
        print("\n✅ Prueba completada exitosamente")
    else:
        print("\n❌ No se encontró solución")
    
    return modelo

if __name__ == "__main__":
    test_consolidacion()