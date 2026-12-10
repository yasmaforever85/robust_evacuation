"""
═══════════════════════════════════════════════════════════════════════════════
PII_Flota_Asig_Robusta.py  –  MODELO ROBUSTO DE FLOTA VEHICULAR (PII^R)
═══════════════════════════════════════════════════════════════════════════════

OBJETIVO:
    Construir el PROBLEMA II ROBUSTO (PII^R) utilizando las rutas del plan
    robusto seleccionado del Problema Estocástico (PI^S), garantizando que:

        ⚠️ La flota se dimensiona para evacuar las 160 personas del plan robusto,
           NO solo las 120 personas de la demanda nominal.

    Esto se logra extrayendo las rutas directamente desde el diccionario X de la
    solución robusta ganadora, usando la misma lógica que en:

        - TABLA 1: Rutas Fijas (Primera Etapa)
        - Verificación de balance evacuados vs demanda
        - Reporte XLSX generado por PI_Estoc_Esc.py

COMPATIBILIDAD:
    Este archivo es 100% compatible con:
        - PI_Estoc_Esc.py
        - PI_Plan_Flujo.py
        - PII_Flota_Asig.py (v3.0 REFORMULADO)

    No modifica la lógica del estocástico ni del reporte XLSX.

ENFOQUE ROBUSTO (v3.2 — caja anclada a los escenarios de PI^S):
    La robustez se introduce en PII^R mediante un conjunto tipo caja (box
    uncertainty) sobre los tiempos. La caja se construye en DOS modos:

    MODO 1 — ANCLADO A ESCENARIOS (preferente, sugerencia de la Tutora
    Principal): las distancias —y por tanto los tiempos— varían según los
    escenarios s ∈ S descritos y considerados en el Modelo 1 estocástico
    (PI^S), que permanece SIN VARIACIÓN. Para cada escenario se deriva un
    factor de alargamiento de distancia ζ^s (de 'factor_distancia' si el
    escenario lo trae, o derivado de factor_demanda), y cada ruta se
    protege a su PEOR escenario:

        ζ_max      = max(1, max_s ζ^s)          [o por ruta si se
                                                 suministran duraciones
                                                 por escenario]
        τ_r^rob    = ceil( ζ_max · τ_r )

    ⚠️ CUIDADO (robusto estático): se emplea ÚNICAMENTE el SOPORTE del
    ensemble —el conjunto de valores que los escenarios declaran
    posibles—; las probabilidades p_s NO intervienen en ningún cálculo
    de esta capa. Activar con anclar_caja_a_escenarios_pis(...) ANTES de
    construir_parametros_robustos().

    MODO 2 — FACTOR UNIFORME (respaldo, comportamiento heredado):
        τ_r^rob    = ceil( (1 + ρ_duracion)   · τ_r )
        ρ_r1r2^rob = ceil( (1 + ρ_reposicion) · ρ_r1r2 )

    y se usan estos parámetros en las restricciones de tiempo del MIP de flota.
    Corresponde en la tesis al caso particular ζ_r^s ≡ 1 + ρ^τ (Cap. IV,
    § 4.2.1).

VERSIÓN: V3.1 - Herencia DJO para escalabilidad
    • Hereda de DJO (Descomposición Jerárquica por Orígenes) si disponible
    • super().resolver_scheduling_rutas() → DJO en instancias grandes
    • Fallback automático a monolítico si DJO no disponible
    • Z → Indicador derivado OA (origen activo)
    • Y → ELIMINADA, empaquetamiento con pares incompatibles
    • R8 reformulada: W[r1]+W[r2]≤1 si dest(r1)≠dest(r2)
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

# Asegurar imports relativos correctos
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from PI_Estoc_Esc import ModeloEstocasticoPI
from PI_Plan_Flujo import ModeloAIMMS, ConstructorRutas, generar_idf
# ═══════════════════════════════════════════════════════════════════════════
# SELECCIÓN DE SOLVER BASE PARA PII^R
# ═══════════════════════════════════════════════════════════════════════════
# Prioridad 1: DJO (Descomposición Jerárquica por Orígenes)
#   → Explota estructura block-diagonal de R1' (unicidad de origen)
#   → Fase 1: Asignación vehículo→origen (GAP, ~40 vars)
#   → Fase 2: |O| scheduling independientes → ESCALA a instancias grandes
# Prioridad 2: Monolítico (fallback para instancias pequeñas)
# ═══════════════════════════════════════════════════════════════════════════
try:
    from PII_Flota_Asig_Benders import PII_Flota_Asig_Benders as _BaseSolverPIID
    _SOLVER_BASE_PIIR = "DJO"
    print("✅ PII^R: Solver base = DJO (Descomposición Jerárquica por Orígenes)")
except ImportError:
    from PII_Flota_Asig import PII_Flota_Asig as _BaseSolverPIID
    _SOLVER_BASE_PIIR = "MONOLITICO"
    print("⚠️  PII^R: Solver base = Monolítico (DJO no disponible)")


# ════════════════════════════════════════════════════════════════════════════
# FUNCIÓN AUXILIAR: Construir secuencia de nodos
# ════════════════════════════════════════════════════════════════════════════

def _construir_secuencia_simple(id_fam, h, inicio, X_sol):
    """
    Construye secuencia de nodos siguiendo los flujos en X.
    Fallback cuando _construir_secuencia_ruta no está disponible.
    """
    secuencia = [inicio]
    nodo_actual = inicio
    visitados = {inicio}
    max_iteraciones = 20  # Evitar ciclos infinitos
    
    for _ in range(max_iteraciones):
        # Buscar el siguiente nodo en la secuencia
        siguiente = None
        for (id_f, h_f, i, j), cant in X_sol.items():
            if id_f == id_fam and h_f == h and i == nodo_actual and cant > 0 and j not in visitados:
                siguiente = j
                break
        
        if siguiente is None:
            break
            
        secuencia.append(siguiente)
        visitados.add(siguiente)
        nodo_actual = siguiente
        
        # Si llegamos a un refugio (F), terminar
        if isinstance(siguiente, str) and siguiente.startswith('F'):
            break
    
    return secuencia


# ════════════════════════════════════════════════════════════════════════════
# 1) EXTRAER RUTAS ROBUSTAS (160 PERSONAS) DESDE LA SOLUCIÓN GANADORA
# ════════════════════════════════════════════════════════════════════════════

def extraer_rutas_robustas_para_flota(modelo_estoc: ModeloEstocasticoPI) -> Dict[str, Dict[str, Any]]:
    """
    Construye las rutas de entrada del Problema II Robusto (PII^R) usando
    EXCLUSIVAMENTE la solución robusta seleccionada (determinista o estocástica).

    Esta función replica la filosofía de la TABLA 1: Rutas Fijas, es decir:
        - Considera la solución ganadora X_ganador
        - Solo cuenta flujos saliendo de nodos de salida (A1, A2, ...)
        - Reconstruye la ruta completa usando _construir_secuencia_ruta
        - Calcula personas = h · X para cada ruta

    De esta forma, si el plan robusto evacúa 160 personas, las rutas construidas
    aquí también evacuarán esas 160 personas y serán la base de PII^R.
    
    VERSIÓN V2: Detección robusta de nodos_salida de múltiples fuentes.
    """

    if not hasattr(modelo_estoc, "solucion_robusta_final") or not modelo_estoc.solucion_robusta_final:
        raise RuntimeError(
            "El modelo estocástico no tiene solucion_robusta_final. "
            "Ejecuta seleccionar_solucion_robusta() dentro de PI_Estoc_Esc primero."
        )

    sol_rob = modelo_estoc.solucion_robusta_final
    tipo = sol_rob.get("tipo_solucion", "estocastica")  # Default a estocástica
    
    # ✅ CRÍTICO: Usar X e Y DIRECTAMENTE de solucion_robusta_final
    print(f"\n💡 Tipo de solución robusta: {tipo}")
    
    # Verificar que solucion_robusta_final tiene X
    if 'X' not in sol_rob or not sol_rob['X']:
        raise ValueError(
            "solucion_robusta_final no contiene variables de decisión X. "
            "Verifica que seleccionar_solucion_robusta() guardó la estructura completa."
        )
    
    # Usar X directamente de solucion_robusta_final
    X_sol = sol_rob["X"]
    print(f"\n✅ Usando variables X directamente de solucion_robusta_final")
    print(f"   Total flujos en X: {len(X_sol)}")

    # ═══════════════════════════════════════════════════════════════════════
    # OBTENER NODOS DE SALIDA DE MÚLTIPLES FUENTES (ROBUSTO) - V2
    # ═══════════════════════════════════════════════════════════════════════
    nodos_salida = set()
    
    # Fuente 1: Atributo del modelo
    if hasattr(modelo_estoc, "nodos_salida") and modelo_estoc.nodos_salida:
        nodos_salida = set(modelo_estoc.nodos_salida)
        print(f"   Nodos salida (de modelo): {sorted(nodos_salida)}")
    
    # Fuente 2: Buscar en solucion_robusta_final
    if not nodos_salida and 'nodos_salida' in sol_rob:
        nodos_salida = set(sol_rob['nodos_salida'])
        print(f"   Nodos salida (de sol_rob): {sorted(nodos_salida)}")
    
    # Fuente 3: DEDUCIR de las claves de X (nodos 'i' que empiezan con 'A')
    if not nodos_salida:
        print("   ⚠️ nodos_salida no encontrado - deduciendo de X...")
        for (id_fam, h, i, j), cant in X_sol.items():
            if cant > 0 and isinstance(i, str) and i.startswith('A'):
                nodos_salida.add(i)
        print(f"   Nodos salida (deducidos de X): {sorted(nodos_salida)}")
    
    # Fuente 4: Buscar en solucion_estocastica
    if not nodos_salida and hasattr(modelo_estoc, 'solucion_estocastica'):
        sol_est = modelo_estoc.solucion_estocastica
        if sol_est and 'nodos_salida' in sol_est:
            nodos_salida = set(sol_est['nodos_salida'])
            print(f"   Nodos salida (de sol_estocastica): {sorted(nodos_salida)}")
    
    if not nodos_salida:
        raise ValueError(
            "No se pudieron determinar los nodos de salida. "
            "Verifica que el modelo PI^S tenga nodos_salida definidos o "
            "que las variables X tengan nodos origen que empiecen con 'A'."
        )
    
    print(f"   ✅ Usando nodos de salida: {sorted(nodos_salida)}\n")

    rutas: Dict[str, Dict[str, Any]] = {}
    ruta_id = 1
    personas_total = 0

    # Recorremos X_sol de forma ordenada, igual que en el reporte
    for (id_fam, h, i, j), cant in sorted(X_sol.items()):
        if cant <= 0:
            continue
        # Solo rutas que SALEN de nodos de salida (A1, A2, ...)
        if i not in nodos_salida:
            continue

        personas = h * cant
        personas_total += personas

        # Secuencia de nodos usando la misma función que el reporte
        # Con fallback si el método no existe
        if hasattr(modelo_estoc, '_construir_secuencia_ruta'):
            try:
                secuencia = modelo_estoc._construir_secuencia_ruta(id_fam, h, i, X_sol)
            except Exception as e:
                print(f"   ⚠️ Error en _construir_secuencia_ruta: {e}")
                secuencia = _construir_secuencia_simple(id_fam, h, i, X_sol)
        else:
            # Fallback: construir secuencia simple siguiendo los flujos
            secuencia = _construir_secuencia_simple(id_fam, h, i, X_sol)

        rutas[f"R{ruta_id}"] = {
            "id_ruta": ruta_id,
            "ruta": secuencia,
            "secuencia": secuencia,
            "origen": i,
            "destino": secuencia[-1] if secuencia else None,
            "id_familia": id_fam,
            "tamano_familia": h,
            "familias": cant,
            "personas": personas,
        }

        ruta_id += 1

    print("\n" + "="*80)
    print("📦 RUTAS ROBUSTAS PARA FLOTA (EXTRAÍDAS DESDE X_ganador)")
    print("="*80)
    print(f"   Número de rutas: {len(rutas)}")
    print(f"   Personas totales evacuadas (sum h·X): {personas_total}")
    print("   (En CASO SIRA, este valor debe ser 160 personas.)")
    
    # Mostrar detalle de rutas
    if rutas:
        print("\n   📋 Detalle de rutas:")
        for rid, rdata in sorted(rutas.items()):
            print(f"      {rid}: {rdata['origen']} → {rdata['destino']} | "
                  f"{rdata['personas']}p ({rdata['familias']} fam × h={rdata['tamano_familia']})")

    return rutas


# ════════════════════════════════════════════════════════════════════════════
# 2) CLASE: PII_Flota_Asig_Robusta – MODELO DE FLOTA ROBUSTA
# ════════════════════════════════════════════════════════════════════════════

class PII_Flota_Asig_Robusta(_BaseSolverPIID):
    """
    PROBLEMA II ROBUSTO (PII^R): Flota vehicular con robustez temporal.

    CADENA DE HERENCIA:
        _BaseSolverPIID = PII_Flota_Asig_Benders (DJO)  ← preferido
                        | PII_Flota_Asig (monolítico)    ← fallback

    MECANISMO DE ROBUSTEZ:
    En lugar de modificar restricciones, construye parámetros robustos:

        Dur_r^rob      = ceil( (1 + ρ_duracion)   · Dur_r_nom )
        Repos_r1r2^rob = ceil( (1 + ρ_reposicion) · Repos_r1r2_nom )

    y se sustituyen en el mismo modelo MIP de flota. Esto corresponde al
    robust counterpart con caja de incertidumbre sobre los tiempos de viaje
    y reposicionamiento.
    
    HEREDA DE PII_Flota_Asig v3.0 REFORMULADO:
        • Sin variable Z - usa indicador derivado OA
        • Sin variable Y - empaquetamiento con pares incompatibles
        • R8 reformulada: W[r1]+W[r2]≤1 si dest(r1)≠dest(r2)
    """

    def __init__(
        self,
        rutas_problema_I: Dict[str, Dict[str, Any]],
        vehiculos: List[Dict[str, Any]],
        parametros_tiempo: Optional[Dict[str, Any]] = None,
        parametros_robustos: Optional[Dict[str, float]] = None,
        asignacion_vo: Optional[Dict[Tuple[str, str], bool]] = None,
    ) -> None:

        # 🆕 v-2026-10: la matriz VehOrig de P_II^D se respeta en P_II^R (Ec. 4.10)
        super().__init__(rutas_problema_I, vehiculos, parametros_tiempo,
                         asignacion_vo=asignacion_vo)

        defaults_rb = {
            "rho_duracion": 0.25,    # +25% en tiempos de ruta
            "rho_reposicion": 0.25, # +25% en tiempos de reposicionamiento
        }
        self.params_robustos: Dict[str, float] = {
            **defaults_rb,
            **(parametros_robustos or {}),
        }

        self.duraciones_robustas: Dict[Any, int] = {}
        self.reposicion_robusta: Dict[Tuple[Any, Any], int] = {}

        # 🆕 v3.2 — Caja anclada a los escenarios de PI^S (Tutora Principal):
        #    la incertidumbre temporal se deriva del SOPORTE de los escenarios
        #    del Modelo 1 estocástico (sin probabilidades). Si no se ancla,
        #    se mantiene el comportamiento heredado con ρ uniforme.
        self.caja_anclada: bool = False
        self.factores_distancia_escenarios: Dict[Any, float] = {}  # s -> ζ^s
        self.zeta_max: Optional[float] = None                      # max_s ζ^s
        self.zeta_max_por_ruta: Dict[Any, float] = {}              # r -> ζ_r^max

        # ✅ CORRECCIÓN: Inicializar tiempo_reposicionamiento si no existe en clase base
        if not hasattr(self, 'tiempo_reposicionamiento'):
            self.tiempo_reposicionamiento = {}

    # ----------------------------------------------------------------------
    # 🆕 v3.2 — Anclaje de la caja a los escenarios de PI^S
    # ----------------------------------------------------------------------
    def anclar_caja_a_escenarios_pis(
        self,
        escenarios_pis: List[Dict[str, Any]],
        correlacion_dist_demanda: str = 'positiva',
        variacion_distancia: Optional[float] = None,
        duraciones_por_escenario: Optional[Dict[Any, List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Ancla la caja de incertidumbre del modelo robusto ESTÁTICO a los
        escenarios del Modelo 1 estocástico (PI^S), que permanece sin
        variación (sugerencia de la Tutora Principal).

        Fundamento (Cap. IV, § 4.2.1 de la tesis): las distancias —y por
        tanto los tiempos— varían según los escenarios s ∈ S ya descritos
        y considerados en PI^S. Para cada escenario se deriva el factor de
        alargamiento ζ^s y cada ruta se protege a su PEOR escenario:

            ζ_r^max = max_{s ∈ S ∪ {0}} ζ_r^s   (≥ 1, incluye el nominal)
            τ_r^rob = ceil( ζ_r^max · τ_r )     (Ec. 4.2 de la tesis)

        ⚠️ SIN PROBABILIDADES: esta capa robusta emplea únicamente el
        SOPORTE del ensemble; las probabilidades p_s de los escenarios NO
        intervienen en ningún cálculo (paradigma robusto puro).

        Args:
            escenarios_pis: escenarios de PI^S. Se usa 'factor_distancia'
                si existe; en su defecto se deriva de 'factor_demanda'
                (o se infiere de 'fi' / nombre del escenario) mediante
                ζ^s = 1 + (δ^s − 1)·κ con κ = variacion_distancia /
                variacion_demanda (Ec. 4.1a de la tesis).
            correlacion_dist_demanda: 'positiva' (default), 'negativa'
                o 'independiente'.
            variacion_distancia: si None, usa 0.75 × variación de demanda
                (mismo criterio que la capa ARO, coherencia de cadena).
            duraciones_por_escenario: opcional, dict ruta -> lista de
                duraciones por escenario (matrices suministradas por las
                autoridades). Si se da, ζ_r^max se calcula POR RUTA como
                max_s dur_r^s / dur_r^nom y tiene prioridad sobre el
                factor global.

        Returns:
            Dict con 'zeta_max', 'factores' (s -> ζ^s) y 'modo'.
        """
        # 🆕 v3.3 (Asere 2026-10): la capa P_II^R del Capítulo V usa la caja
        # UNIFORME (1+ρ^τ), caso particular de §4.2.1 verificado en la V4.
        # El anclaje de la caja solo se activa si se pide explícitamente con
        # parametros_robustos={'anclar_caja': True}.
        if not bool(self.params_robustos.get('anclar_caja', False)):
            print("\n   ℹ️  P_II^R con caja UNIFORME (1+ρ^τ): anclaje de caja desactivado "
                  "(configuración del Capítulo V).")
            return {'zeta_max': None, 'factores': {}, 'zeta_max_por_ruta': {}, 'modo': 'uniforme'}

        if not escenarios_pis and not duraciones_por_escenario:
            raise ValueError(
                "Se requiere escenarios_pis o duraciones_por_escenario "
                "para anclar la caja."
            )

        print("\n" + "═" * 75)
        print("🔗 ANCLANDO CAJA DEL PII^R A ESCENARIOS DE PI^S (robusto estático)")
        print("═" * 75)
        print("   ⚠️  Sin probabilidades: solo el SOPORTE del ensemble "
              "(las p_s no intervienen).")

        # ── Vía 1 (prioritaria): duraciones por escenario suministradas ──
        self.zeta_max_por_ruta = {}
        if duraciones_por_escenario:
            if not self.duraciones_rutas:
                raise RuntimeError(
                    "duraciones_rutas está vacío. Ejecuta preprocesar_rutas() "
                    "antes de anclar con duraciones_por_escenario."
                )
            for r, lista_dur in duraciones_por_escenario.items():
                dur_nom = float(self.duraciones_rutas.get(r, 0) or 0)
                if dur_nom <= 0 or not lista_dur:
                    continue
                peor = max(float(d) for d in lista_dur)
                self.zeta_max_por_ruta[r] = max(1.0, peor / dur_nom)
            if self.zeta_max_por_ruta:
                print(f"   📏 ζ_r^max por ruta (matrices suministradas): "
                      f"{len(self.zeta_max_por_ruta)} rutas")

        # ── Vía 2: factores globales ζ^s derivados de los escenarios ──
        self.factores_distancia_escenarios = {}
        if escenarios_pis:
            def _inferir_factor_demanda(esc: Dict[str, Any]) -> float:
                """Infiere factor_demanda del escenario (mismo criterio ARO)."""
                if 'factor_demanda' in esc:
                    return float(esc['factor_demanda'])
                desc = str(esc.get('desc', esc.get('nombre', ''))).lower()
                if 'pesimista' in desc or 'pessimist' in desc or 'high' in desc:
                    return 1.20
                if 'optimista' in desc or 'optimist' in desc or 'low' in desc:
                    return 0.80
                if 'nominal' in desc or 'base' in desc or 'normal' in desc:
                    return 1.00
                if 'fi' in esc and isinstance(esc['fi'], dict) and len(escenarios_pis) > 1:
                    demanda_esc = sum(esc['fi'].values())
                    demandas = [sum(e['fi'].values())
                                for e in escenarios_pis
                                if isinstance(e.get('fi'), dict)]
                    if demandas:
                        media = sum(demandas) / len(demandas)
                        if media > 0:
                            return demanda_esc / media
                return 1.0

            factores_demanda = [_inferir_factor_demanda(e) for e in escenarios_pis]
            variacion_demanda = max(
                (abs(f - 1.0) for f in factores_demanda), default=0.2
            )
            if variacion_distancia is None:
                variacion_distancia = 0.75 * variacion_demanda
            kappa = (variacion_distancia / variacion_demanda) \
                if variacion_demanda > 0 else 0.0

            print(f"   Variación demanda detectada : ±{variacion_demanda*100:.0f}%")
            print(f"   Variación distancia aplicada: ±{variacion_distancia*100:.0f}%"
                  f"   (κ = {kappa:.2f})")
            print(f"   {'─'*58}")
            print(f"   {'Escenario':<24} {'f_dem':<8} {'ζ^s (f_dist)':<12}")
            print(f"   {'─'*58}")

            for i, esc in enumerate(escenarios_pis):
                s_id = esc.get('id', i)
                f_dem = factores_demanda[i]
                if 'factor_distancia' in esc:
                    f_dist = float(esc['factor_distancia'])
                elif correlacion_dist_demanda == 'positiva':
                    f_dist = 1.0 + (f_dem - 1.0) * kappa
                elif correlacion_dist_demanda == 'negativa':
                    f_dist = 1.0 - (f_dem - 1.0) * kappa
                else:  # independiente
                    f_dist = 1.0
                self.factores_distancia_escenarios[s_id] = f_dist
                desc = str(esc.get('desc', esc.get('nombre', f's_{s_id}')))[:24]
                print(f"   {desc:<24} {f_dem:<8.2f} {f_dist:<12.3f}")
            print(f"   {'─'*58}")

        # ── ζ_max global: peor escenario, incluyendo el nominal (ζ ≥ 1) ──
        candidatos = list(self.factores_distancia_escenarios.values())
        if self.zeta_max_por_ruta:
            candidatos += list(self.zeta_max_por_ruta.values())
        self.zeta_max = max([1.0] + candidatos)
        self.caja_anclada = True

        modo = ('por_ruta' if self.zeta_max_por_ruta else 'global')
        print(f"\n   ✅ Caja anclada ({modo}).  ζ_max = {self.zeta_max:.3f}"
              f"   →  equivale a ρ_duración = {self.zeta_max - 1.0:.3f}")
        print("   (El ρ_duración del formulario queda como respaldo; "
              "no se usa mientras la caja esté anclada.)")
        print("═" * 75)

        return {
            'zeta_max': self.zeta_max,
            'factores': dict(self.factores_distancia_escenarios),
            'zeta_max_por_ruta': dict(self.zeta_max_por_ruta),
            'modo': modo,
        }

    # ----------------------------------------------------------------------
    # Construcción de parámetros robustos
    # ----------------------------------------------------------------------
    def construir_parametros_robustos(self) -> None:
        """
        A partir de las duraciones nominales y matriz de reposicionamiento
        construye sus versiones robustas usando los radios ρ.
        
        🆕 También construye versiones robustas de duraciones_con_regreso y
        duraciones_sin_regreso para soportar la configuración de retorno a origen.
        """
        if not self.duraciones_rutas:
            raise RuntimeError(
                "duraciones_rutas está vacío. Ejecuta preprocesar_rutas() antes."
            )

        rho_d = float(self.params_robustos.get("rho_duracion", 0.0))
        rho_r = float(self.params_robustos.get("rho_reposicion", rho_d))

        # 🆕 v3.2 — Factor de protección por ruta:
        #    · Caja ANCLADA a escenarios de PI^S (Tutora Principal): cada
        #      ruta se protege a su peor escenario, ζ_r^max (o ζ_max global).
        #      Solo el SOPORTE del ensemble; sin probabilidades.
        #    · Sin anclaje: comportamiento heredado (1 + ρ_duración).
        def _factor_proteccion(r: Any) -> float:
            if self.caja_anclada:
                return float(self.zeta_max_por_ruta.get(r, self.zeta_max or 1.0))
            return 1.0 + rho_d

        factor_repos = (float(self.zeta_max or 1.0)
                        if self.caja_anclada else (1.0 + rho_r))

        print("\n" + "="*80)
        print("🛡️  CONSTRUYENDO PARÁMETROS ROBUSTOS DEL PROBLEMA II^R")
        print("="*80)
        if self.caja_anclada:
            modo = 'por ruta' if self.zeta_max_por_ruta else 'global'
            print(f"   🔗 Caja ANCLADA a escenarios de PI^S ({modo}) — "
                  f"sin probabilidades")
            print(f"   ζ_max        = {float(self.zeta_max or 1.0):.3f}"
                  f"   (ρ_duración del formulario en respaldo: {rho_d:.3f})")
        else:
            print(f"   ρ_duración   = {rho_d:.3f}")
        print(f"   Factor reposición = {factor_repos:.3f}")

        # Duraciones robustas (default)
        self.duraciones_robustas = {}
        for r, dur_nom in self.duraciones_rutas.items():
            if dur_nom < 0:
                raise ValueError(f"Duración nominal negativa en ruta {r}: {dur_nom}")
            dur_rob = max(1, int(np.ceil(round(_factor_proteccion(r) * dur_nom, 9))))
            self.duraciones_robustas[r] = dur_rob

        # ═══════════════════════════════════════════════════════════════════════
        # 🆕 DURACIONES ROBUSTAS CON/SIN REGRESO
        # ═══════════════════════════════════════════════════════════════════════
        # Aplicar factor robusto a las versiones con y sin regreso
        self.duraciones_con_regreso_robustas = {}
        self.duraciones_sin_regreso_robustas = {}
        
        for r in self.duraciones_rutas.keys():
            f_r = _factor_proteccion(r)
            # Duración con regreso (si existe, sino usar default)
            dur_con = self.duraciones_con_regreso.get(r, self.duraciones_rutas.get(r, 1))
            dur_con_rob = max(1, int(np.ceil(round(f_r * dur_con, 9))))
            self.duraciones_con_regreso_robustas[r] = dur_con_rob
            
            # Duración sin regreso (si existe, sino usar default)
            dur_sin = self.duraciones_sin_regreso.get(r, self.duraciones_rutas.get(r, 1))
            dur_sin_rob = max(1, int(np.ceil(round(f_r * dur_sin, 9))))
            self.duraciones_sin_regreso_robustas[r] = dur_sin_rob
        
        print(f"\n   📊 DURACIONES ROBUSTAS CON/SIN REGRESO:")
        if self.duraciones_con_regreso_robustas:
            suma_con = sum(self.duraciones_con_regreso_robustas.values())
            suma_sin = sum(self.duraciones_sin_regreso_robustas.values())
            reduccion = (1 - suma_sin/suma_con) * 100 if suma_con > 0 else 0
            print(f"      Σ τ_r^rob (CON regreso):  {suma_con} UT")
            print(f"      Σ τ_r^rob (SIN regreso):  {suma_sin} UT")
            print(f"      Reducción potencial:      {reduccion:.1f}%")

        # Reposicionamiento robusto
        self.reposicion_robusta = {}
        repos_nom = getattr(self, 'tiempo_reposicionamiento', {}) or {}
        if not repos_nom:
            print("   ⚠️  Matriz de reposicionamiento vacía (se mantiene en cero).")
        else:
            for (r1, r2), t_nom in repos_nom.items():
                if t_nom < 0:
                    raise ValueError(
                        f"Tiempo de reposicionamiento negativo para ({r1},{r2}): {t_nom}"
                    )
                t_rob = int(np.ceil(round(factor_repos * t_nom, 9)))
                self.reposicion_robusta[(r1, r2)] = t_rob

        # Estadísticas
        if self.duraciones_robustas:
            import numpy as _np
            nom = _np.array(list(self.duraciones_rutas.values()), dtype=float)
            rob = _np.array(list(self.duraciones_robustas.values()), dtype=float)
            print("\n   📊 DURACIONES (nominal vs robusta):")
            print(f"      Promedio nominal : {nom.mean():.2f} units")
            print(f"      Promedio robusta : {rob.mean():.2f} units")
            print(f"      Máx nominal      : {nom.max():.0f} units")
            print(f"      Máx robusto      : {rob.max():.0f} units")

        if self.reposicion_robusta:
            import numpy as _np
            repos_nom_stats = getattr(self, 'tiempo_reposicionamiento', {}) or {}
            if repos_nom_stats:
                nom = _np.array(list(repos_nom_stats.values()), dtype=float)
                rob = _np.array(list(self.reposicion_robusta.values()), dtype=float)
                print("\n   📊 REPOSICIONAMIENTO (nominal vs robusto):")
                print(f"      Promedio nominal : {nom.mean():.2f} units")
                print(f"      Promedio robusto : {rob.mean():.2f} units")
                print(f"      Máx nominal      : {nom.max():.0f} units")
                print(f"      Máx robusto      : {rob.max():.0f} units")

        print("\n   ✅ Parámetros robustos construidos correctamente.\n")

    # ----------------------------------------------------------------------
    # 🆕 v-2026-10b: coherencia de la capa DJO con el modelo P_II^R
    # ----------------------------------------------------------------------
    def _calcular_K_dinamico(self, V):
        """K_max es parámetro del modelo (R10): la capa DJO NO puede excederlo.

        La heurística 'salomónica' de la base sube K por encima del máximo de
        viajes fijado por vehículo; luego el programador analítico trunca esos
        slots, pero sus familias seguían contadas como evacuadas (viajes sin
        tiempo). Aquí K se acota por min(K_global, min_v K_v).
        """
        try:
            K = super()._calcular_K_dinamico(V)
        except AttributeError:
            K = int(self.params.get('max_trips_per_vehicle', 10))
        topes = [int(self.params.get('max_trips_per_vehicle', K))]
        for v in V:
            kv = v.get('max_trips', v.get('max_viajes', None))
            try:
                if kv is not None and int(kv) > 0:
                    topes.append(int(kv))
            except (TypeError, ValueError):
                pass
        K_tope = max(1, min(topes))
        if K > K_tope:
            print(f"   🔒 K acotado a K_max={K_tope} (la base proponía K={K}); "
                  f"R10 del modelo se respeta")
            K = K_tope
        return K

    def _scheduling_analitico_vehiculo(self, vid, W_sol, F_sol, K_o):
        """Tiempos del plan con las duraciones ROBUSTAS del modelo (Ec. R5-Rob).

        La base DJO recalcula cada viaje con la velocidad propia del vehículo y
        la carga real, ignorando τ_r^rob. Aquí la duración del viaje k es
        max_{r ∈ viaje k} τ_r^rob (con regreso; sin regreso en el último viaje
        de un vehículo que no retorna), con τ_r^rob = ⌈(1+ρ_τ)·τ̄_r⌉ y τ̄_r la
        duración de referencia a v^med (misma base que el ARO).
        """
        sched = super()._scheduling_analitico_vehiculo(vid, W_sol, F_sol, K_o)
        dur_con = getattr(self, 'duraciones_con_regreso', None) or self.duraciones_rutas
        dur_sin = getattr(self, 'duraciones_sin_regreso', None) or dur_con
        ret = self.retorna_origen.get(vid, True) if hasattr(self, 'retorna_origen') else True
        viajes = sched.get('viajes', [])
        t_actual, progs, truncados = 0, [], int(sched.get('truncados', 0))
        for i, vj in enumerate(viajes):
            ultimo = (i == len(viajes) - 1)
            tabla = dur_sin if (ultimo and not ret) else dur_con
            durs = [int(tabla.get(r, self.duraciones_rutas.get(r, 0))) for r in vj['rutas']]
            dur = max(durs) if durs else int(vj['duracion'])
            if t_actual + dur > self.max_time_units:
                truncados += 1
                continue
            nv = dict(vj)
            nv.update({'duracion': dur, 'T_inicio': t_actual, 'T_fin': t_actual + dur,
                       'es_ultimo_viaje': False})
            progs.append(nv)
            t_actual += dur
        if progs:
            progs[-1]['es_ultimo_viaje'] = True
        if truncados:
            print(f"   🔴 {vid}: {truncados} viaje(s) no caben en el horizonte con τ^rob")
        return {'makespan': progs[-1]['T_fin'] if progs else 0,
                'viajes': progs, 'truncados': truncados}

    # ----------------------------------------------------------------------
    # Resolución del scheduling en modo robusto
    # ----------------------------------------------------------------------
    def resolver_scheduling_rutas(self, modo: str = "rutas"):
        """
        Resuelve el modelo de flota usando parámetros robustos.

        Flujo:
            1) Asume que preprocesar_rutas() ya fue ejecutado.
            2) Construye parámetros robustos Dur_r^rob y Repos_r1r2^rob.
            3) Sustituye temporalmente las duraciones nominales por las robustas.
            4) Llama al solver original de PII_Flota_Asig.
            5) Restaura parámetros nominales.
        """
        if not self.rutas_procesadas:
            raise RuntimeError(
                "No hay rutas_procesadas definidas. Ejecuta preprocesar_rutas() "
                "antes de resolver el scheduling robusto."
            )

        # 1-2) Construir parámetros robustos
        self.construir_parametros_robustos()

        print("\n" + "="*80)
        print("🛡️  RESOLVIENDO PROBLEMA II^R: FLOTA VEHICULAR ROBUSTA")
        print(f"    Solver base: {_SOLVER_BASE_PIIR}")
        print("="*80)

        # 3) Guardar nominales
        dur_nom = self.duraciones_rutas.copy()
        rep_nom = getattr(self, 'tiempo_reposicionamiento', {}) or {}
        rep_nom = rep_nom.copy() if rep_nom else {}
        
        # 🆕 Guardar duraciones con/sin regreso nominales
        dur_con_nom = self.duraciones_con_regreso.copy() if hasattr(self, 'duraciones_con_regreso') else {}
        dur_sin_nom = self.duraciones_sin_regreso.copy() if hasattr(self, 'duraciones_sin_regreso') else {}

        try:
            # Sustituir por robustos
            self.duraciones_rutas = self.duraciones_robustas
            if self.reposicion_robusta:
                self.tiempo_reposicionamiento = self.reposicion_robusta
            
            # 🆕 Sustituir duraciones con/sin regreso por versiones robustas
            if hasattr(self, 'duraciones_con_regreso_robustas'):
                self.duraciones_con_regreso = self.duraciones_con_regreso_robustas
            if hasattr(self, 'duraciones_sin_regreso_robustas'):
                self.duraciones_sin_regreso = self.duraciones_sin_regreso_robustas

            # 4) Resolver con el MIP original
            status = super().resolver_scheduling_rutas(modo=modo)
        finally:
            # 5) Restaurar nominales
            self.duraciones_rutas = dur_nom
            self.tiempo_reposicionamiento = rep_nom
            
            # 🆕 Restaurar duraciones con/sin regreso nominales
            if dur_con_nom:
                self.duraciones_con_regreso = dur_con_nom
            if dur_sin_nom:
                self.duraciones_sin_regreso = dur_sin_nom

        print(f"\n🛡️  PROBLEMA II^R resuelto con status = {status}\n")
        return status


# ════════════════════════════════════════════════════════════════════════════
# 3) CONSTRUCTOR INTEGRADOR: PI^S → PII^R
# ════════════════════════════════════════════════════════════════════════════

def construir_modelo_flotas_robusto_desde_solucion_estoc(
    modelo_estoc: ModeloEstocasticoPI,
    vehiculos: List[Dict[str, Any]],
    parametros_tiempo: Dict[str, Any],
    parametros_robustos: Optional[Dict[str, float]] = None,
    preprocesar_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Construye y resuelve el PROBLEMA II^R a partir de un ModeloEstocasticoPI
    ya resuelto y con solucion_robusta_final.

    Pasos:
        1) Extrae rutas robustas desde X_ganador (160 personas).
        2) Crea PII_Flota_Asig_Robusta con esas rutas.
        3) Preprocesa rutas con distancias de PI^S (arcos_dict).
        4) Resuelve el scheduling robusto.
    """

    print("\n" + "="*80)
    print("🔗 ENLACE PI^S → PII^R (USANDO PLAN ROBUSTO COMPLETO)")
    print("="*80)

    # 1) Extraer rutas robustas (160 personas en CASO SIRA)
    rutas_problema_I = extraer_rutas_robustas_para_flota(modelo_estoc)

    # 2) Crear modelo de flota robusta
    modelo_II_R = PII_Flota_Asig_Robusta(
        rutas_problema_I=rutas_problema_I,
        vehiculos=vehiculos,
        parametros_tiempo=parametros_tiempo,
        parametros_robustos=parametros_robustos,
    )

    # 3) Preprocesamiento de rutas
    # ✅ V2: Usar empaquetamiento='modelo' con control de disponibilidad
    kwargs = {"empaquetamiento": "modelo", "split_grandes": True}
    if preprocesar_kwargs:
        kwargs.update(preprocesar_kwargs)

    modelo_II_R.preprocesar_rutas(
        distancias_arcos=modelo_estoc.arcos_dict,
        **kwargs,
    )
    
    # NUEVO: Propagar coordenadas georeferenciadas desde PI^S
    if hasattr(modelo_estoc, 'coordenadas') and modelo_estoc.coordenadas:
        modelo_II_R.set_coordenadas(
            coordenadas=modelo_estoc.coordenadas,
            arcos_geo=modelo_estoc.arcos_dict
        )
        print(f"   📍 Coordenadas propagadas desde PI^S a PII^R")

    # 4) Resolver scheduling robusto
    status_II_R = modelo_II_R.resolver_scheduling_rutas(modo="rutas")

    return {
        "modelo_II_R": modelo_II_R,
        "status_II_R": status_II_R,
        "rutas_usadas": rutas_problema_I,
    }



# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*60)
    print("PII_Flota_Asig_Robusta V3 - Modulo cargado correctamente")
    print("="*60)
    print("\nClases exportadas:")
    print("  - PII_Flota_Asig_Robusta")
    print("  - extraer_rutas_robustas_para_flota()")
    print("  - construir_modelo_flotas_robusto_desde_solucion_estoc()")
    print("\nMejoras V3 (compatible con PII^D reformulado):")
    print("  - Hereda de PII_Flota_Asig v3.0 (sin Z ni Y)")
    print("  - Z → Indicador derivado OA (origen activo)")
    print("  - Y → ELIMINADA, R8 reformulada con pares incompatibles")
    print("  - Detección robusta de nodos_salida de múltiples fuentes")
    print("  - Fallback para construir secuencias si método no existe")
    print("  - Empaquetamiento con control de disponibilidad")
    print("\nUsar desde Interfaz grafica.")