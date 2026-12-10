"""
===============================================================================
PII_Flota_Asig_Benders.py - DJO: DESCOMPOSICIÓN JERÁRQUICA POR ORÍGENES
===============================================================================
VERSIÓN 2.5 - COMPATIBLE CON TODAS LAS VERSIONES DE OR-TOOLS
===============================================================================
"""

from ortools.linear_solver import pywraplp
from collections import defaultdict
from math import ceil
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from PII_Flota_Asig import PII_Flota_Asig


class _ValorFijo:
    __slots__ = ('_v',)
    def __init__(self, valor):
        self._v = valor
    def solution_value(self):
        return self._v


class PII_Flota_Asig_Benders(PII_Flota_Asig):
    """
    PII^D con Descomposición Jerárquica por Orígenes (DJO) optimizada.
    """

    def __init__(self, rutas_problema_I=None, vehiculos=None,
                 parametros_tiempo=None, rutas=None,
                 asignacion_vo=None, params=None):
        super().__init__(rutas_problema_I, vehiculos,
                         parametros_tiempo, rutas,
                         asignacion_vo, params)
        self.benders_max_iter = self.params.get('benders_max_iter', 50)
        self.benders_gap_tol = self.params.get('benders_gap_tol', 0.01)
        self.benders_abs_tol = self.params.get('benders_abs_tol', 1.0)
        self.benders_verbose = self.params.get('benders_verbose', True)
        self.benders_stats = {
            'iteraciones': 0, 'cortes_optimalidad': 0, 'cortes_factibilidad': 0,
            'tiempo_master': 0.0, 'tiempo_subproblemas': 0.0, 'tiempo_total': 0.0,
            'gap_history': [], 'lb_history': [], 'ub_history': [],
        }
        self._warm_start_cache = None
        # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING: mapa de atributos por vehículo.
        # 'max_trips_explicito' guarda SOLO el valor que el usuario fijó; si no
        # lo fijó, queda None y el scheduling NO trunca por el genérico (deja que
        # el K salomónico mande). Esto evita el bug en que el genérico recortaba
        # los viajes reconstruidos aunque el solver hubiera cubierto la demanda.
        self._veh_attr = {}
        for v in (self.vehiculos or []):
            if isinstance(v, dict) and 'id' in v:
                kv_raw = v.get('max_trips', v.get('max_viajes', None))
                self._veh_attr[v['id']] = {
                    'speed': v.get('speed', v.get('avg_speed_kmh',
                              self.params.get('avg_speed_kmh', 40))),
                    'max_trips_explicito': kv_raw,  # None si el usuario no lo fijó
                }

    # ----------------------------------------------------------------------
    # MÉTODO PRINCIPAL (DJO)
    # ----------------------------------------------------------------------
    def resolver(self) -> int:
        self._vehiculos_por_origen_preAsignados = None
        self._sigma_fase1 = {}
        print("\n" + "=" * 80)
        print("  RESOLVIENDO PII^D - DESCOMPOSICIÓN JERÁRQUICA POR ORÍGENES (DJO)")
        print("=" * 80)

        t_total_start = time.time()
        if not self.rutas_procesadas:
            print("  No hay rutas procesadas")
            return pywraplp.Solver.INFEASIBLE

        # Agrupar rutas por origen
        rutas_por_origen = defaultdict(list)
        for rid, rinfo in self.rutas_procesadas.items():
            origen = self.origenes_rutas.get(rid)
            if origen:
                rutas_por_origen[origen].append(rid)
        O = list(rutas_por_origen.keys())
        demanda_per = {}
        for origen, rutas in rutas_por_origen.items():
            demanda_per[origen] = sum(self.rutas_procesadas[r].get('personas', 0) for r in rutas)
        print(f"\n  Distribución por origen:")
        for o in sorted(O):
            print(f"   {o}: {len(rutas_por_origen[o])} rutas, {demanda_per[o]} pers")

        V = self._prefiltrar_vehiculos(rutas_por_origen, O)
        K_global = self._calcular_K_dinamico(V)

        def puede_vehiculo(vid, origen):
            return self.matriz_vo.puede_asignar(vid, origen)

        # FASE 1: Asignación vehículo → origen
        print(f"\n{'─'*60}\n  FASE 1: Asignación vehículo → origen\n{'─'*60}")
        t1 = time.time()
        Y_sol = self._fase1_asignacion(V, O, K_global, demanda_per, puede_vehiculo)
        t1 = time.time() - t1
        if Y_sol is None:
            print("   ❌ Fase 1 INFACTIBLE")
            return pywraplp.Solver.INFEASIBLE

        vehiculos_por_origen = defaultdict(list)
        for v in V:
            for o in O:
                if Y_sol.get((v['id'], o), 0) > 0.5:
                    vehiculos_por_origen[o].append(v)
        print(f"\n   Asignación ({t1:.2f}s):")
        for o in sorted(O):
            vehs = vehiculos_por_origen.get(o, [])
            cap = sum(v['capacity'] for v in vehs)
            ids = ', '.join(v['id'] for v in vehs)
            print(f"   {o}: [{ids}] cap/viaje={cap}, demanda={demanda_per[o]}p")

        # FASE 2: Scheduling por origen (con K ajustado)
        print(f"\n{'─'*60}\n  FASE 2: Scheduling independiente por origen\n{'─'*60}")
        W_sol_total, F_sol_total, U_sol = {}, {}, {v['id']: 0.0 for v in V}
        schedules_total = {v['id']: {'makespan': 0, 'viajes': [], 'truncados': 0} for v in V}
        ms_global = 0
        fase2_ok = True

        for o in sorted(O):
            V_o = vehiculos_por_origen.get(o, [])
            if not V_o:
                print(f"\n   {o}: SIN VEHÍCULOS → INFACTIBLE")
                fase2_ok = False
                continue
            R_o = rutas_por_origen[o]
            cap_o = sum(v['capacity'] for v in V_o)
            # K ajustado por origen
            K_o = self._ajustar_K_por_origen(V_o, R_o, demanda_per[o], K_global)
            t2 = time.time()
            W_o, F_o, status_o = self._fase2_scheduling_origen(V_o, R_o, K_o, o)
            t2 = time.time() - t2
            if W_o is None:
                print(f"   {o}: INFACTIBLE (status={status_o}). Reintentando con K={K_global}...")
                W_o, F_o, status_o = self._fase2_scheduling_origen(V_o, R_o, K_global, o)
                t2 = time.time() - t2
                if W_o is None:
                    print(f"   {o}: INFACTIBLE incluso con K={K_global}")
                    fase2_ok = False
                    continue
            # Acumular
            W_sol_total.update(W_o)
            F_sol_total.update(F_o)
            for v in V_o:
                vid = v['id']
                U_sol[vid] = 1.0
                sched = self._scheduling_analitico_vehiculo(vid, W_o, F_o, K_o)
                schedules_total[vid] = sched
                ms_global = max(ms_global, sched['makespan'])
            # Resumen
            fam_cub = sum(F_o.get((v['id'], r, k), 0) for v in V_o for r in R_o for k in range(K_o))
            per_cub = sum(F_o.get((v['id'], r, k), 0) * self.tamanos_familia.get(r, 4) for v in V_o for r in R_o for k in range(K_o))
            # 🆕 Diagnóstico de solver/threads efectivamente usados en este origen
            solver_info = getattr(self, '_solver_usado', '?')
            threads_info = getattr(self, '_threads_aplicados', 1)
            print(f"   {o}: {len(V_o)} vehs, K={K_o}, {len(sched['viajes'])} viajes, "
                  f"{fam_cub}/{demanda_per[o]} fam, {per_cub}/{demanda_per[o]} pers "
                  f"[{solver_info}, {threads_info} thread(s)] ({t2:.2f}s) ✅")

        if ms_global > self.max_time_units:
            print(f"\n   🔴 ADVERTENCIA: Makespan={ms_global} UT > Horizonte={self.max_time_units} UT")
            ms_global = self.max_time_units

        # Reconstruir solución
        self._reconstruir_solucion(V, O, K_global, {v['id']: K_global for v in V},
                                   rutas_por_origen, puede_vehiculo,
                                   W_sol_total, F_sol_total, U_sol,
                                   schedules_total, ms_global)

        t_total = time.time() - t_total_start
        print(f"\n  ⏱️  Tiempo total: {t_total:.2f}s  (Fase1: {t1:.2f}s, Fase2: {t_total-t1:.2f}s)")
        self.benders_stats['tiempo_total'] = t_total
        self.benders_stats['iteraciones'] = 1
        return pywraplp.Solver.OPTIMAL if fase2_ok else pywraplp.Solver.FEASIBLE

    def _ajustar_K_por_origen(self, V_o, R_o, demanda_personas_o, K_global):
        cap_total = sum(v['capacity'] for v in V_o)
        if cap_total <= 0:
            return 1
        K_necesario = int(np.ceil(demanda_personas_o / cap_total)) + 2
        # 🆕 K_tiempo ESPECÍFICO del origen, CONSERVADOR: usa la ruta MÁS LARGA
        # que sirve este origen (la que más tarda por ciclo). Así ningún vehículo
        # programa más viajes de los que caben secuencialmente en el horizonte,
        # forzando al solver a distribuir carga entre más vehículos en vez de
        # concentrarla y luego truncar viajes que no caben.
        K_tope_tiempo = None
        try:
            v_ref = getattr(self, '_v_ref_kmh', self.params.get('avg_speed_kmh', 40))
            speeds = [float(v.get('speed', v.get('avg_speed_kmh', v_ref))) for v in V_o]
            speeds = [s for s in speeds if s > 0]
            v_mejor = max(speeds) if speeds else v_ref
            taus = []
            for r in R_o:
                t_ida = self.tiempo_transporte_ida_h.get(r, 0) if hasattr(self, 'tiempo_transporte_ida_h') else 0
                t_reg = self.tiempo_transporte_reg_h.get(r, t_ida) if hasattr(self, 'tiempo_transporte_reg_h') else t_ida
                t_serv = self.tiempo_servicio_h.get(r, 0) if hasattr(self, 'tiempo_servicio_h') else 0
                factor = (v_ref / v_mejor) if v_mejor > 0 else 1.0
                tau_h = (t_ida + t_reg) * factor + t_serv
                if tau_h > 0:
                    taus.append(tau_h)
            tau_max_ciclo_h = max(taus) if taus else None  # ruta MÁS LARGA (conservador)
            horizonte_h = self.max_time_units / self.UNITS_PER_HOUR
            if tau_max_ciclo_h and tau_max_ciclo_h > 0:
                K_tope_tiempo = max(1, int(np.floor(horizonte_h / tau_max_ciclo_h)))
        except Exception:
            K_tope_tiempo = None
        K = min(K_global, K_necesario)
        if K_tope_tiempo is not None:
            K = min(K, K_tope_tiempo)
        return max(1, K)

    def _prefiltrar_vehiculos(self, rutas_por_origen, O):
        if self.rutas_procesadas:
            h_min = min(r.get('tamano_familia', 4) for r in self.rutas_procesadas.values())
            V = [v for v in self.vehiculos if v['capacity'] >= h_min]
            if len(V) < len(self.vehiculos):
                print(f"   Pre-filtrado: {len(self.vehiculos)} -> {len(V)} vehículos")
            return V if V else self.vehiculos
        return self.vehiculos

    def _calcular_K_dinamico(self, V):
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 SOLUCIÓN SALOMÓNICA (Benders, Asere 2026-05): K honesto.
        # El K dinámico puede SUBIR por encima del genérico (max_trips_per_vehicle)
        # hasta cubrir la demanda (K_cap), PERO acotado por cuántos viajes caben
        # físicamente en el horizonte temporal (K_tiempo). Antes recortaba a
        # min(K_max, ...) y el genérico aplastaba el K que la demanda exigía →
        # cobertura parcial silenciosa aunque hubiera capacidad.
        # ═══════════════════════════════════════════════════════════════════
        K_generico = self.params.get('max_trips_per_vehicle', 10)
        dem = sum(r.get('personas', 0) for r in self.rutas_procesadas.values())
        cap = sum(v['capacity'] for v in V)

        # K por capacidad (lo que la demanda exige)
        if cap > 0:
            K_cap = int(np.ceil(dem / cap))
            margen = max(2, int(np.ceil(K_cap * 0.25)))
        else:
            K_cap = K_generico
            margen = 0

        # K por tiempo (lo que el horizonte permite). Usa la mejor velocidad de
        # la flota y la duración de ciclo MÍNIMA entre las rutas existentes.
        K_tiempo = None
        try:
            speeds = []
            for v in V:
                s = v.get('speed', v.get('avg_speed_kmh', self.params.get('avg_speed_kmh', 40)))
                try:
                    s = float(s)
                    if s > 0:
                        speeds.append(s)
                except (TypeError, ValueError):
                    pass
            v_mejor = max(speeds) if speeds else self.params.get('avg_speed_kmh', 40)
            v_ref = getattr(self, '_v_ref_kmh', self.params.get('avg_speed_kmh', 40))
            taus_ciclo = []
            if hasattr(self, 'tiempo_transporte_ida_h') and self.tiempo_transporte_ida_h:
                for rid in self.rutas_procesadas:
                    t_ida = self.tiempo_transporte_ida_h.get(rid, 0)
                    t_reg = self.tiempo_transporte_reg_h.get(rid, t_ida)
                    t_serv = self.tiempo_servicio_h.get(rid, 0)
                    factor = (v_ref / v_mejor) if v_mejor > 0 else 1.0
                    tau_h = (t_ida + t_reg) * factor + t_serv
                    if tau_h > 0:
                        taus_ciclo.append(tau_h)
            else:
                # Fallback: estimar con distancias y velocidad
                for rid in self.rutas_procesadas:
                    d = self.distancias_rutas.get(rid, 0)
                    if d > 0 and v_mejor > 0:
                        taus_ciclo.append((2 * d) / v_mejor)
            tau_min_ciclo_h = min(taus_ciclo) if taus_ciclo else None
            horizonte_h = self.max_time_units / self.UNITS_PER_HOUR
            if tau_min_ciclo_h and tau_min_ciclo_h > 0:
                K_tiempo = max(1, int(np.floor(horizonte_h / tau_min_ciclo_h)))
        except Exception:
            K_tiempo = None

        K_objetivo = (K_cap + margen) if cap > 0 else K_generico
        K_deseado = max(K_generico, K_objetivo)  # permitir subir sobre el genérico
        K = min(K_deseado, K_tiempo) if K_tiempo is not None else K_deseado
        K = max(1, K)

        self._diag_factibilidad = {
            'demanda': dem, 'cap_por_viaje': cap, 'K_cap': K_cap,
            'K_tiempo': K_tiempo, 'K_usado': K, 'K_generico': K_generico,
            'infactible_por_tiempo': bool(K_tiempo is not None and K_cap > K_tiempo),
        }
        if K_tiempo is not None and K_cap > K_tiempo:
            cap_max = cap * K_tiempo
            print(f"   🔴 INFACTIBILIDAD ESTRUCTURAL (Benders): demanda {dem}p requiere "
                  f"K≥{K_cap}, pero el horizonte solo permite K_tiempo={K_tiempo} "
                  f"→ cobertura máxima {cap_max}p ({cap_max/max(dem,1)*100:.0f}%). "
                  f"Causa: tiempo/velocidad, no el K genérico.")
        elif K > K_generico:
            print(f"   🟢 K elevado por demanda (Benders): K_genérico={K_generico} → K={K} "
                  f"(demanda exige K≥{K_cap}; horizonte lo permite con K_tiempo={K_tiempo}).")
        print(f"   K dinámico: K_genérico={K_generico}, K_cap={K_cap if cap>0 else '?'}, "
              f"K_tiempo={K_tiempo}, K={K}")
        return K

    def _fase1_asignacion(self, V, O, K, demanda_per, puede):
        solver = pywraplp.Solver.CreateSolver('CBC')
        if not solver:
            return None
        solver.SetTimeLimit(10000)

        Y = {}
        for v in V:
            vid = v['id']
            for o in O:
                if puede(vid, o):
                    Y[(vid, o)] = solver.BoolVar(f"Y_{vid}_{o}")

        for v in V:
            vid = v['id']
            vars_v = [Y[(vid, o)] for o in O if (vid, o) in Y]
            if vars_v:
                solver.Add(sum(vars_v) == 1, f"Assign_{vid}")

        sigma = {}
        for o in O:
            dem_o = demanda_per.get(o, 0)
            if dem_o > 0:
                sigma[o] = solver.NumVar(0, dem_o, f"sigma_{o}")

        for o in O:
            dem_o = demanda_per.get(o, 0)
            if dem_o <= 0:
                continue
            cap_expr = sum(v['capacity'] * Y[(v['id'], o)] for v in V if (v['id'], o) in Y)
            cap_min = ceil(dem_o / K)
            solver.Add(cap_expr + sigma[o] / K >= cap_min, f"CapViaje_{o}")
            cap_total = sum(v['capacity'] * K * Y[(v['id'], o)] for v in V if (v['id'], o) in Y)
            solver.Add(cap_total + sigma[o] >= dem_o, f"CapTotal_{o}")

        for o in O:
            vars_o = [Y[(v['id'], o)] for v in V if (v['id'], o) in Y]
            if vars_o:
                solver.Add(sum(vars_o) >= 1, f"MinVeh_{o}")

        obj = solver.Sum([])
        # Costo fijo simple (se puede mejorar, pero no esencial)
        for v in V:
            for o in O:
                if (v['id'], o) in Y:
                    obj += v.get('fixed_cost', 100) * Y[(v['id'], o)]
        M_sigma = 1000.0
        penalizacion_sigma = M_sigma * sum(sigma.values())
        solver.Minimize(obj + penalizacion_sigma)

        status = solver.Solve()
        if status not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            return None

        sigma_sol = {o: var.solution_value() for o, var in sigma.items() if var.solution_value() > 0.5}
        if sigma_sol:
            total_no_cub = sum(sigma_sol.values())
            print(f"\n   ⚠️  COBERTURA PARCIAL: {total_no_cub:.0f} personas sin cubrir")
            self._sigma_fase1 = sigma_sol

        Y_sol = {key: 1 for key, var in Y.items() if var.solution_value() > 0.5}
        return Y_sol

    def _fase2_scheduling_origen(self, V_o, R_o, K_o, origen):
        # Selección de solver: CBC para problemas pequeños, SCIP para grandes
        n_vars_est = len(V_o) * len(R_o) * K_o * 2
        usa_scip = n_vars_est >= 2000
        if not usa_scip:
            solver = pywraplp.Solver.CreateSolver('CBC')
            self._solver_usado = 'CBC'
        else:
            solver = pywraplp.Solver.CreateSolver('SCIP')
            self._solver_usado = 'SCIP'
        if not solver:
            return None, None, 'NO_SOLVER'

        solver.SetTimeLimit(60000)  # 60 segundos
        
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 PARALELIZACIÓN CORRECTA POR SOLVER (Asere 2026-05)
        # ───────────────────────────────────────────────────────────────────
        # CBC (2.10.x en OR-Tools) NO soporta multithreading limpio: SetNumThreads
        # pasa "threads N" a una consola interna que no lo entiende y escupe
        # "No match for threads - ? for list of commands" (mensaje INOFENSIVO pero
        # confuso), y SetSolverSpecificParametersAsString no está soportado.
        # → Para CBC NO se tocan threads (corre mono-thread, que es su modo real).
        # SCIP SÍ paraleliza vía 'parallel/maxnthreads'.
        # Se capea al número REAL de núcleos de la máquina.
        # ═══════════════════════════════════════════════════════════════════
        self._threads_aplicados = 1  # por defecto (CBC mono-thread)
        if usa_scip:
            try:
                import multiprocessing
                ncpu = multiprocessing.cpu_count()
                num_threads = max(1, min(4, ncpu))
                ok = solver.SetSolverSpecificParametersAsString(
                    f"parallel/maxnthreads = {num_threads}")
                if ok:
                    self._threads_aplicados = num_threads
            except Exception:
                pass

        W, F = {}, {}
        for v in V_o:
            vid = v['id']
            cap = v['capacity']
            for r in R_o:
                f_r = self.rutas_procesadas[r].get('familias', 0)
                h_r = self.tamanos_familia.get(r, 4)
                max_fam = min(f_r, cap // h_r) if h_r > 0 else 0
                for k in range(K_o):
                    W[(vid, r, k)] = solver.BoolVar(f"W_{vid}_{r}_{k}")
                    if max_fam > 0:
                        F[(vid, r, k)] = solver.IntVar(0, max_fam, f"F_{vid}_{r}_{k}")
                    else:
                        F[(vid, r, k)] = solver.IntVar(0, 0, f"F_{vid}_{r}_{k}_dummy")

        # Demanda con holgura
        mu = {}
        for r in R_o:
            dem_r = self.rutas_procesadas[r].get('familias', 0)
            if dem_r > 0:
                mu[r] = solver.IntVar(0, dem_r, f"mu_{r}")

        # Demanda con holgura — IGUALDAD (tesis ec. 2.35: Σ F + μ_r = f_r).
        # 🆕 FIX SOBRE-COBERTURA (Asere 2026-05): antes usaba '>=', lo que
        # permitía transportar MÁS familias de las que existen en una ruta
        # (vía consolidación entre rutas de igual secuencia con distinto h),
        # produciendo totales imposibles como 2173/2170 pers. La igualdad
        # estricta impide sobre-cobertura: lo transportado nunca excede f_r.
        for r in R_o:
            dem_r = self.rutas_procesadas[r].get('familias', 0)
            if dem_r <= 0:
                continue
            expr = sum(F[(v['id'], r, k)] for v in V_o for k in range(K_o))
            if r in mu:
                solver.Add(expr + mu[r] == dem_r)
            else:
                solver.Add(expr == dem_r)

        # Consolidación (contención)
        for v in V_o:
            vid = v['id']
            for r in R_o:
                f_r = self.rutas_procesadas[r].get('familias', 1)
                conts = [rc for rc in self.contenedoras.get(r, []) if rc in R_o]
                for k in range(K_o):
                    w_total = W[(vid, r, k)]
                    for rc in conts:
                        w_total += W[(vid, rc, k)]
                    solver.Add(F[(vid, r, k)] <= f_r * w_total)

        # Capacidad vehicular (CORREGIDO)
        for v in V_o:
            vid = v['id']
            cap = v['capacity']
            for k in range(K_o):
                pers = []
                for r in R_o:
                    if (vid, r, k) in F:
                        h_r = self.tamanos_familia.get(r, 4)
                        pers.append(h_r * F[(vid, r, k)])
                if pers:
                    solver.Add(sum(pers) <= cap, f"R3_{vid}_{k}")

        # Una ruta por viaje
        for v in V_o:
            vid = v['id']
            for k in range(K_o):
                solver.Add(sum(W[(vid, r, k)] for r in R_o) <= 1)

        # Continuidad de slots
        for v in V_o:
            vid = v['id']
            for k in range(K_o - 1):
                wk = sum(W[(vid, r, k)] for r in R_o)
                wk1 = sum(W[(vid, r, k+1)] for r in R_o)
                solver.Add(wk1 <= wk)

        # Objetivo
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX RETORNO (Benders): el subproblema usa SIEMPRE ida+vuelta para
        # los no-retorna (cota superior segura, nunca subestima). El descuento
        # exacto del regreso del ÚLTIMO ciclo se aplica en la reconstrucción
        # analítica (_scheduling_analitico_vehiculo / _reconstruir_solucion),
        # donde el orden real de viajes (slot k) ya es conocido. Esto preserva
        # la descomposición de Benders sin inflar el subproblema con L[v,k].
        # ═══════════════════════════════════════════════════════════════════
        costo_km = self.params.get('costo_km', 0.5)
        obj = solver.Sum([])
        for v in V_o:
            vid = v['id']
            for r in R_o:
                d_ida = self.distancias_rutas.get(r, 0)
                d_reg = self.distancias_regreso.get(r, d_ida)
                # Ida+vuelta para todos (los no-retorna se ajustan en reconstrucción)
                d_total = d_ida + d_reg
                for k in range(K_o):
                    obj += costo_km * d_total * W[(vid, r, k)]

        eps = 0.1  # penalización por número de viajes
        obj += eps * sum(W.values())
        M_mu = 10000.0
        if mu:
            obj += M_mu * sum(mu.values())

        solver.Minimize(obj)
        status = solver.Solve()

        if status not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            return None, None, status

        W_sol = {key: 1 for key, var in W.items() if var.solution_value() > 0.5}
        F_sol = {key: int(round(var.solution_value())) for key, var in F.items() if var.solution_value() > 0.5}
        return W_sol, F_sol, status

    def _scheduling_analitico_vehiculo(self, vid, W_sol, F_sol, K_o):
        ret = self.retorna_origen.get(vid, True)
        # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING: velocidad propia del vehículo
        # (fallback al global). El transporte usa v_v; el servicio no escala.
        speed_glob = self.params.get('avg_speed_kmh', 40)
        speed = speed_glob
        if hasattr(self, '_veh_attr'):
            speed = self._veh_attr.get(vid, {}).get('speed', speed_glob)
        try:
            speed = float(speed)
            if speed <= 0:
                speed = speed_glob
        except (TypeError, ValueError):
            speed = speed_glob
        serv_rate = self.params.get('service_time_per_person', 0.02)

        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX RETORNO (Benders): primero identificar los slots activos en
        # ORDEN, para saber cuál es el ÚLTIMO ciclo. Para vehículos no-retorna,
        # TODOS los ciclos cuentan ida+vuelta MENOS el último (solo ida).
        # ═══════════════════════════════════════════════════════════════════
        slots_activos = sorted(
            {k for (v, r, k) in W_sol if v == vid}
        )
        # 🆕 Respetar máx. viajes propio del vehículo SOLO si el usuario lo fijó
        # explícitamente. Si no, NO truncar (el K dinámico salomónico ya acotó
        # los slots por capacidad y horizonte; truncar por el genérico aquí
        # descartaba viajes que el solver SÍ usó para cubrir la demanda).
        kv_max = None
        if hasattr(self, '_veh_attr'):
            kv_max = self._veh_attr.get(vid, {}).get('max_trips_explicito')
        if kv_max is not None:
            try:
                kv_max = int(kv_max)
                slots_activos = slots_activos[:kv_max]
            except (TypeError, ValueError):
                pass
        k_ultimo = slots_activos[-1] if slots_activos else None

        viajes = []
        for k in slots_activos:
            rutas_k = [r for (v, r, kk) in W_sol if v == vid and kk == k]
            if not rutas_k:
                continue
            max_dist = max(self.distancias_rutas.get(r, 0) for r in rutas_k)
            t_transport_h = max_dist / speed if speed > 0 else 0
            # Doblar (ida+vuelta) si: el vehículo retorna SIEMPRE, o bien
            # NO retorna pero este NO es el último ciclo.
            cuenta_regreso = ret or (k != k_ultimo)
            if cuenta_regreso:
                t_transport_h *= 2
            personas_trip = 0
            for r in rutas_k:
                f_val = F_sol.get((vid, r, k), 0)
                h_r = self.tamanos_familia.get(r, 4)
                personas_trip += f_val * h_r
            # Consolidaciones (F sin W)
            for (v2, r2, k2), f_val in F_sol.items():
                if v2 == vid and k2 == k and r2 not in rutas_k and f_val > 0:
                    h_r2 = self.tamanos_familia.get(r2, 4)
                    personas_trip += f_val * h_r2
            t_servicio_h = personas_trip * serv_rate
            dur_total_h = t_transport_h + t_servicio_h
            dur_k = max(1, int(np.ceil(dur_total_h * self.UNITS_PER_HOUR)))
            viajes.append({'k': k, 'rutas': rutas_k, 'duracion': dur_k,
                           'personas': personas_trip,
                           'es_ultimo_viaje': (k == k_ultimo)})

        t_actual = 0
        progs = []
        truncados = 0
        for vj in viajes:
            ti = t_actual
            tf = ti + vj['duracion']
            if tf > self.max_time_units:
                truncados += 1
                continue
            progs.append({
                'k': vj['k'], 'rutas': vj['rutas'], 'duracion': vj['duracion'],
                'T_inicio': ti, 'T_fin': tf, 'personas': vj.get('personas', 0),
                # se recalcula abajo sobre los viajes SUPERVIVIENTES
                'es_ultimo_viaje': False,
            })
            t_actual = tf
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX ÚLTIMO TRAMO (Asere 2026-05): marcar es_ultimo_viaje sobre el
        # ÚLTIMO viaje REALMENTE PROGRAMADO (no el original pre-truncamiento).
        # Antes: (1) el truncamiento no copiaba el flag → todos quedaban False
        # y el último tramo cobraba regreso indebidamente; (2) si el verdadero
        # último viaje se truncaba, ningún superviviente quedaba marcado.
        # Para vehículos NO-retorna, este último tramo no paga regreso ni tiempo
        # de regreso. OJO: si hubo truncamiento, el "último ejecutado" sí debe
        # regresar SOLO si físicamente el vehículo continúa operando; como aquí
        # el vehículo termina su jornada en el último viaje programado, ese es el
        # tramo final sin retorno.
        # ═══════════════════════════════════════════════════════════════════
        if progs:
            progs[-1]['es_ultimo_viaje'] = True
            # Si el último ejecutado descontó/añadió regreso en su duración por
            # haberse calculado como NO-último, recalcular su duración sin regreso
            # cuando el vehículo no retorna.
            if not ret:
                ultimo = progs[-1]
                k_u = ultimo['k']
                rutas_u = ultimo['rutas']
                max_dist = max(self.distancias_rutas.get(r, 0) for r in rutas_u) if rutas_u else 0
                t_transp_h = (max_dist / speed) if speed > 0 else 0  # SOLO ida
                t_serv_h = ultimo.get('personas', 0) * serv_rate
                dur_sin_reg = max(1, int(np.ceil((t_transp_h + t_serv_h) * self.UNITS_PER_HOUR)))
                # Reajustar T_fin del último tramo y el makespan local
                ultimo['duracion'] = dur_sin_reg
                ultimo['T_fin'] = ultimo['T_inicio'] + dur_sin_reg
        ms = progs[-1]['T_fin'] if progs else 0
        return {'makespan': ms, 'viajes': progs, 'truncados': truncados}

    def _reconstruir_solucion(self, V, O, K, K_pv, rpo, puede,
                              W_sol, F_sol, U_sol, schedules, ms_real):
        self.makespan = int(ms_real)
        cf_def = self.params.get('costo_fijo_base', 100)
        peso_ms = self.params.get('peso_makespan', 10.0)

        # 🆕 Vehículos REALMENTE usados = los que tienen ≥1 viaje programado
        # (no truncado). Un vehículo cuyos viajes se truncaron todos no opera
        # y no debe cobrar costo fijo.
        veh_con_viajes = {vid for vid, sch in schedules.items()
                          if sch.get('viajes')}
        cf_t = sum(v.get('fixed_cost', v.get('costo_fijo', cf_def))
                   for v in V if v['id'] in veh_con_viajes)
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX RETORNO (Benders): costo variable EXACTO. Todos los ciclos
        # pagan ida+vuelta; los no-retorna descuentan el regreso SOLO del
        # último ciclo (mayor k activo del vehículo).
        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        # 🆕 FIX COHERENCIA COSTO↔SOLUCIÓN (Asere 2026-05): el costo variable
        # debe calcularse SOLO sobre los viajes REALMENTE PROGRAMADOS (los que
        # sobrevivieron al truncamiento temporal), NO sobre todo W_sol. Antes,
        # cuando había truncamiento por horizonte, Z* cobraba viajes que la
        # solución reconstruida no ejecuta → el desglose (74 viajes) no cuadraba
        # con Z* (100 viajes). Ahora ambos cuentan los mismos viajes.
        # ═══════════════════════════════════════════════════════════════════
        # Conjunto de (vid, k) que SÍ quedaron programados (no truncados)
        slots_programados = set()
        for vid, sch in schedules.items():
            for vj in sch.get('viajes', []):
                slots_programados.add((vid, vj['k']))
        # Último slot programado por vehículo (para el descuento del regreso)
        ultimo_slot_por_veh = {}
        for (vid, k) in slots_programados:
            if vid not in ultimo_slot_por_veh or k > ultimo_slot_por_veh[vid]:
                ultimo_slot_por_veh[vid] = k
        cv_t = 0.0
        for (vid, r, k) in W_sol:
            if (vid, k) not in slots_programados:
                continue  # viaje truncado por horizonte: no se ejecuta, no se cobra
            ret = self.retorna_origen.get(vid, True)
            di = self.distancias_rutas.get(r, 0)
            dr = self.distancias_regreso.get(r, di)
            es_ultimo = (k == ultimo_slot_por_veh.get(vid))
            cuenta_regreso = ret or (not es_ultimo)
            cv_t += self.params['costo_km'] * ((di + dr) if cuenta_regreso else di)

        self.costo_total = cf_t + cv_t + peso_ms * ms_real
        self.solucion = {'vehiculos': {}, 'rutas_asignadas': set()}
        self.resultados = []
        # 🆕 U coherente: un vehículo está "usado" solo si tiene viajes programados
        self.U = {vid: (1 if vid in veh_con_viajes else 0) for vid in U_sol}

        print("\n" + "=" * 80)
        print("  SOLUCIÓN PII^D (DJO)")
        print("=" * 80)
        print(f"\n  Makespan: {self.makespan} ut = {self.makespan * self.MINUTES_PER_UNIT} min")
        print(f"  Costo total: ${self.costo_total:.2f}")
        print(f"\n  ASIGNACIONES:")
        print("-" * 70)

        for v in V:
            vid = v['id']
            if U_sol.get(vid, 0) < 0.5:
                continue
            sched = schedules.get(vid, {'viajes': []})
            orig = None
            for ky in W_sol:
                if ky[0] == vid:
                    orig = self.origenes_rutas.get(ky[1])
                    if orig:
                        break
            print(f"\n   {vid} (Cap={v['capacity']}p) -> Origen: {orig}")
            self.solucion['vehiculos'][vid] = {
                'origen': orig, 'viajes': [], 'capacidad': v['capacity']
            }
            for vj in sched['viajes']:
                k = vj['k']
                ti, tf = vj['T_inicio'], vj['T_fin']
                rps = []
                rcs = {}
                t_fam, t_per = 0, 0
                for r in vj['rutas']:
                    fv = F_sol.get((vid, r, k), 0)
                    hr = self.tamanos_familia.get(r, 4)
                    sec = '->'.join(self.rutas_procesadas.get(r, {}).get('secuencia', []))
                    rps.append({'id': r, 'familias': fv, 'h': hr,
                                'personas': fv * hr, 'secuencia': sec})
                    t_fam += fv
                    t_per += fv * hr
                    self.solucion['rutas_asignadas'].add(r)
                for o in O:
                    for r in rpo.get(o, []):
                        if (vid, r, k) not in W_sol and F_sol.get((vid, r, k), 0) > 0:
                            fc = F_sol[(vid, r, k)]
                            hc = self.tamanos_familia.get(r, 4)
                            rcs[r] = fc
                            t_fam += fc
                            t_per += fc * hc
                rp = max(rps, key=lambda x: len(x['secuencia'])) if rps else None
                if rp:
                    print(f"      Viaje {k}: {rp['secuencia']} | {t_fam}fam {t_per}p "
                          f"| T=[{ti}->{tf}]ut")
                    vi_info = {
                        'viaje': k, 'ruta_id': rp['id'], 'ruta': rp['secuencia'],
                        'familias': t_fam, 'h': rp['h'], 'personas': t_per,
                        'T_inicio': ti, 'T_fin': tf,
                        'rutas_principales': rps, 'consolidaciones': rcs,
                        # 🆕 FIX RETORNO: flags para reporte de costos consistente
                        'retorna': self.retorna_origen.get(vid, True),
                        'es_ultimo_viaje': vj.get('es_ultimo_viaje', False),
                    }
                    self.solucion['vehiculos'][vid]['viajes'].append(vi_info)
                    self.resultados.append({
                        'vehiculo_id': vid, 'origen': orig, 'viaje': k,
                        'ruta_id': rp['id'], 'ruta': rp['secuencia'],
                        'familias': t_fam, 'h': rp['h'], 'personas': t_per,
                        'T_inicio': ti, 'T_fin': tf,
                        'rutas_empaquetadas': [x['id'] for x in rps],
                        'consolidaciones': rcs
                    })

        tf_tot = sum(r['familias'] for r in self.resultados)
        tp_tot = sum(r['personas'] for r in self.resultados)
        tf_esp = sum(r.get('familias', 0) for r in self.rutas_procesadas.values())
        tp_esp = sum(r.get('personas', 0) for r in self.rutas_procesadas.values())
        vu = sum(1 for v in self.U if self.U[v] > 0.5)
        # 🆕 Viajes truncados por horizonte (familias que el subproblema asignó
        # pero que no caben en el tiempo y se descartaron).
        truncados_tot = sum(s.get('truncados', 0) for s in schedules.values())

        # 🆕 Exponer cobertura REAL (consistente con la clase base) para el reporte
        self.cobertura = {
            'fam_demanda': tf_esp, 'fam_transp': tf_tot,
            'pers_demanda': tp_esp, 'pers_transp': tp_tot,
            'pct': (tp_tot / tp_esp * 100) if tp_esp > 0 else 100.0,
            'completa': tf_tot >= tf_esp,
        }
        self.personas_evacuadas = tp_tot
        self.familias_evacuadas = tf_tot

        print("-" * 70)
        print(f"\n  RESUMEN:")
        print(f"   Vehículos usados: {vu}/{len(V)}")
        print(f"   Familias: {tf_tot}/{tf_esp}")
        print(f"   Personas: {tp_tot}/{tp_esp}")
        if tf_tot >= tf_esp:
            print(f"   ✓ Cobertura completa")
        else:
            diag = getattr(self, '_diag_factibilidad', {})
            if diag.get('infactible_por_tiempo'):
                print(f"   🔴 Cobertura parcial por INFACTIBILIDAD ESTRUCTURAL: "
                      f"K_cap={diag.get('K_cap')} > K_tiempo={diag.get('K_tiempo')} "
                      f"(horizonte/velocidad insuficientes para la demanda).")
            elif truncados_tot > 0:
                print(f"   🔴 Cobertura parcial: {truncados_tot} viaje(s) NO caben en el "
                      f"horizonte ({self.max_time_units} ut). Suba el horizonte o la "
                      f"velocidad, o añada vehículos.")
            else:
                print(f"   🟠 Cobertura parcial: {tf_esp - tf_tot} familias sin transportar.")

        self.vehiculos_usados = {vid: (1 if self.U.get(vid, 0) > 0.5 else 0) for vid in self.U}
        self.asignaciones_origen = {}
        self.asignaciones = {}
        for vid, info in self.solucion.get('vehiculos', {}).items():
            self.asignaciones_origen[vid] = info.get('origen', '-')
            self.asignaciones[vid] = []
            for vj in info.get('viajes', []):
                self.asignaciones[vid].append({
                    'ruta_id': vj.get('ruta_id'), 'ruta': vj.get('ruta'),
                    'familias': vj.get('familias', 0), 'h': vj.get('h', 4),
                    'h_ruta': vj.get('h', 4), 'personas': vj.get('personas', 0),
                    'T_inicio': vj.get('T_inicio', 0), 'T_fin': vj.get('T_fin', 0),
                    'tiempo_inicio': vj.get('T_inicio', 0), 'tiempo_fin': vj.get('T_fin', 0),
                    'origen': self.asignaciones_origen[vid],
                    'origen_asignado': self.asignaciones_origen[vid],
                    'distancia': self.distancias_rutas.get(vj.get('ruta_id'), 0),
                    'distancia_regreso': self.distancias_regreso.get(vj.get('ruta_id'), 0),
                    'rutas_empaquetadas': vj.get('rutas_principales', []),
                    'consolidaciones': vj.get('consolidaciones', {}),
                    # 🆕 FIX RETORNO: flags para reporte de costos consistente
                    'retorna': vj.get('retorna', self.retorna_origen.get(vid, True)),
                    'es_ultimo_viaje': vj.get('es_ultimo_viaje', False),
                })
        for v in V:
            vid = v['id']
            if vid not in self.asignaciones:
                self.asignaciones[vid] = []
            if vid not in self.asignaciones_origen:
                self.asignaciones_origen[vid] = '-'

        self._W = {ky: _ValorFijo(1) for ky in W_sol}
        self._F = {ky: _ValorFijo(val) for ky, val in F_sol.items() if val > 0}
        self._T_inicio, self._T_fin = {}, {}
        for vid_s, info_s in self.solucion.get('vehiculos', {}).items():
            for vj in info_s.get('viajes', []):
                k_vj = vj.get('viaje', 0)
                self._T_inicio[(vid_s, k_vj)] = _ValorFijo(vj.get('T_inicio', 0))
                self._T_fin[(vid_s, k_vj)] = _ValorFijo(vj.get('T_fin', 0))
        self._U = {v['id']: _ValorFijo(U_sol.get(v['id'], 0)) for v in V}
        self._OA = {}
        self._Z = {}
        for vid_oa, origen_oa in self.asignaciones_origen.items():
            if origen_oa and origen_oa != '-':
                self._OA[(vid_oa, origen_oa)] = _ValorFijo(1)
                self._Z[(vid_oa, origen_oa)] = _ValorFijo(1)
        self._es_indicador_derivado = True

    def resolver_scheduling_rutas(self, modo='rutas'):
        return self.resolver()

    def resolver_scheduling_origenes(self):
        return self.resolver()


# =============================================================================
# TEST (opcional)
# =============================================================================
if __name__ == "__main__":
    from PII_Flota_Asig import PII_Flota_Asig
    import time

    print("=" * 80)
    print("  PRUEBA COMPARATIVA: BENDERS vs MONOLÍTICO")
    print("=" * 80)

    rutas = {
        1: {'ruta': 'A1->F1', 'familias': 3, 'tamano_familia': 2, 'personas': 6,
            'origen': 'A1', 'destino': 'F1'},
        2: {'ruta': 'A1->F1->R1->F2', 'familias': 1, 'tamano_familia': 4, 'personas': 4,
            'origen': 'A1', 'destino': 'F2'},
        3: {'ruta': 'A1->F1', 'familias': 1, 'tamano_familia': 3, 'personas': 3,
            'origen': 'A1', 'destino': 'F1'},
        4: {'ruta': 'A1->F1->R1->F2', 'familias': 1, 'tamano_familia': 3, 'personas': 3,
            'origen': 'A1', 'destino': 'F2'},
        5: {'ruta': 'A1->F1->R1->F2', 'familias': 2, 'tamano_familia': 5, 'personas': 10,
            'origen': 'A1', 'destino': 'F2'},
    }

    vehiculos = [
        {'id': 'v1', 'capacity': 25, 'costo_fijo': 100},
        {'id': 'v2', 'capacity': 30, 'costo_fijo': 120},
    ]

    arcos = {
        ('A1', 'F1'): 1.0, ('F1', 'R1'): 1.0, ('R1', 'F2'): 1.0,
        ('F1', 'A1'): 1.0, ('F2', 'A1'): 3.0,
    }

    params = {
        'avg_speed_kmh': 40, 'service_time_per_person': 0.02,
        'minutes_per_unit': 1, 'horizon_hours': 8,
        'costo_km': 0.5, 'costo_fijo_base': 100,
        'max_trips_per_vehicle': 10, 'peso_makespan': 10.0,
        'benders_max_iter': 20, 'benders_verbose': True,
    }

    print("\n" + "-" * 40)
    print("  MONOLÍTICO")
    print("-" * 40)
    t0 = time.time()
    m1 = PII_Flota_Asig(rutas_problema_I=rutas, vehiculos=vehiculos, parametros_tiempo=params)
    m1.preprocesar_rutas(arcos)
    s1 = m1.resolver()
    t1 = time.time() - t0

    print("\n" + "-" * 40)
    print("  BENDERS (DJO)")
    print("-" * 40)
    t0 = time.time()
    m2 = PII_Flota_Asig_Benders(rutas_problema_I=rutas, vehiculos=vehiculos, parametros_tiempo=params)
    m2.preprocesar_rutas(arcos)
    s2 = m2.resolver()
    t2 = time.time() - t0

    print("\n" + "=" * 60)
    print("  COMPARACIÓN")
    print("=" * 60)
    ms1 = m1.makespan if s1 in [0, 1] else "INFEAS"
    ms2 = m2.makespan if s2 in [0, 1] else "INFEAS"
    c1 = f"{m1.costo_total:.2f}" if s1 in [0, 1] else "INFEAS"
    c2 = f"{m2.costo_total:.2f}" if s2 in [0, 1] else "INFEAS"

    print(f"   {'Métrica':<25} {'Monolítico':>12} {'Benders':>12}")
    print(f"   {'-'*25} {'-'*12} {'-'*12}")
    print(f"   {'Makespan (ut)':<25} {str(ms1):>12} {str(ms2):>12}")
    print(f"   {'Costo total':<25} {str(c1):>12} {str(c2):>12}")
    print(f"   {'Tiempo (s)':<25} {t1:>12.3f} {t2:>12.3f}")
    if t1 > 0 and t2 > 0:
        print(f"   {'Speedup':<25} {'':>12} {t1/t2:>12.2f}x")

    if s2 in [0, 1]:
        m2.generar_gantt('gantt_benders_test.png')