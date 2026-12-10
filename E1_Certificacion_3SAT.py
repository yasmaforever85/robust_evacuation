# -*- coding: utf-8 -*-
"""
E1_Certificacion_3SAT.py — Experimento E1 (Cap. V, §5.3.1)
Certifica el instrumento de resolución contra 3-SAT (Definición 5.3, Ec. 5.2,
Proposición 5.3):
  · cada fórmula 3-CNF aleatoria φ se codifica como la instancia aumentada I(φ)
    sobre la clase ModeloAIMMS de PI_Plan_Flujo.py (la MISMA implementación de
    P_I^D que usa la plataforma) más una restricción de cobertura por cláusula;
  · I(φ) se resuelve con SCIP vía OR-Tools (pywraplp), un hilo, brecha nula;
  · el veredicto (factible con z = n / infactible) se compara con un
    solucionador SAT de referencia independiente (DPLL con propagación unitaria).
Una sola discrepancia falsa la implementación (Proposición 5.3).
Salida: E1_resultados.xlsx (hoja por fórmula + resumen por razón m/n) y
        E1_transicion_fase.png.
Uso:    python E1_Certificacion_3SAT.py            (n=50, 50 fórmulas por razón)
        python E1_Certificacion_3SAT.py 50 50 2026  (n, fórmulas por razón, semilla)
"""
import sys, random, time, math
from PI_Plan_Flujo import ModeloAIMMS

RAZONES = [3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5, 6.0]


def formula_aleatoria(n, m, rng):
    """3-CNF uniforme: cada cláusula, 3 variables distintas con signo aleatorio."""
    return [tuple((v + 1) * rng.choice((1, -1)) for v in rng.sample(range(n), 3)) for _ in range(m)]


def dpll(clausulas, asign=None):
    """Solucionador SAT de referencia (independiente del MIP)."""
    asign = dict(asign or {})
    cl = [list(c) for c in clausulas]
    while True:                                   # propagación unitaria
        nuevas = []
        for c in cl:
            if any(asign.get(abs(l)) == (l > 0) for l in c):
                continue
            libres = [l for l in c if abs(l) not in asign]
            if not libres:
                return False
            nuevas.append(libres)
        cl = nuevas
        if not cl:
            return True
        unit = next((c[0] for c in cl if len(c) == 1), None)
        if unit is None:
            break
        asign[abs(unit)] = unit > 0
    cuenta = {}
    for c in cl:
        for l in c:
            cuenta[abs(l)] = cuenta.get(abs(l), 0) + 1
    v = max(cuenta, key=cuenta.get)
    for val in (True, False):
        a2 = dict(asign); a2[v] = val
        if dpll(cl, a2):
            return True
    return False


def resolver_I_phi(n, clausulas, t_lim=60):
    """Instancia aumentada I(φ) sobre ModeloAIMMS (P_I^D) + cobertura (Ec. 5.2)."""
    A = [f"A{i}" for i in range(1, n + 1)]
    T = [f"T{i}" for i in range(1, n + 1)]
    Tb = [f"Tb{i}" for i in range(1, n + 1)]
    S = "S"
    arcos = {}
    for i in range(n):
        arcos[(A[i], T[i])] = 1.0     # elección V: costo y capacidad unitarios
        arcos[(A[i], Tb[i])] = 1.0    # elección F
        arcos[(T[i], S)] = 0.0        # drenaje de costo cero
        arcos[(Tb[i], S)] = 0.0
    idf = {(i + 1, 1, A[i]): 1 for i in range(n)}             # bien id_i, h = 1, q = 1
    capac = {('pi', S): n, ('gamma', S): n}
    m = ModeloAIMMS(A, T + Tb, [S], arcos, idf, capac)
    m.solver.SetNumThreads(1)
    m.solver.SetSolverSpecificParametersAsString("limits/gap = 0")
    m.crear_variables()
    m.agregar_restricciones()
    m.solver.Add(m.Y[S] == 1)                                 # refugio preactivado
    for j, c in enumerate(clausulas):                         # Ec. 5.2
        terminos = []
        for l in c:
            i = abs(l) - 1
            destino = T[i] if l > 0 else Tb[i]
            terminos.append(m.X[(i + 1, 1, A[i], destino)])
        m.solver.Add(sum(terminos) >= 1, f"cobertura_{j}")
    m.establecer_objetivo(costo_por_km=1.0, costos_nodos={nd: 0.0 for nd in T + Tb + [S]})
    est = m.resolver(tiempo_limite=t_lim)
    z = m.solver.Objective().Value() if est in ('OPTIMAL', 'FEASIBLE') else None
    return est, z


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    por_razon = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    semilla = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
    rng = random.Random(semilla)
    filas, discrepancias = [], 0
    t0 = time.time()
    for rz in RAZONES:
        mcl = int(round(rz * n))
        for k in range(por_razon):
            phi = formula_aleatoria(n, mcl, rng)
            sat = dpll(phi)
            t1 = time.time()
            est, z = resolver_I_phi(n, phi)
            t_mip = time.time() - t1
            factible = est in ('OPTIMAL', 'FEASIBLE')
            coincide = (factible == sat) and (not factible or abs(z - n) < 1e-6)
            discrepancias += (not coincide)
            filas.append((rz, mcl, k + 1, 'SAT' if sat else 'UNSAT', est,
                          z if z is not None else '—', 'SÍ' if coincide else 'NO', round(t_mip, 3)))
        sub = [f for f in filas if f[0] == rz]
        frac = sum(1 for f in sub if f[3] == 'SAT') / len(sub)
        print(f"m/n = {rz:<5} m = {mcl:<4} satisfacibles = {frac:5.1%}   coincidencias = "
              f"{sum(1 for f in sub if f[6] == 'SÍ')}/{len(sub)}")
    print(f"\nTotal: {len(filas)} fórmulas, discrepancias = {discrepancias}, "
          f"tiempo = {time.time() - t0:.1f} s")
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "Fórmulas"
        ws.append(["m/n", "m", "Réplica", "Veredicto DPLL", "Estado MIP", "z_I", "Coincide", "Tiempo MIP (s)"])
        for f in filas:
            ws.append(list(f))
        ws2 = wb.create_sheet("Resumen")
        ws2.append(["m/n", "m", "Fórmulas", "Fracción satisfacible", "Coincidencias"])
        for rz in RAZONES:
            sub = [f for f in filas if f[0] == rz]
            ws2.append([rz, sub[0][1], len(sub), sum(1 for f in sub if f[3] == 'SAT') / len(sub),
                        sum(1 for f in sub if f[6] == 'SÍ')])
        ws3 = wb.create_sheet("Configuración")
        for fila in (("n variables", n), ("Fórmulas por razón", por_razon), ("Semilla", semilla),
                     ("Resolutor", "SCIP vía OR-Tools pywraplp, 1 hilo, limits/gap = 0"),
                     ("Referencia SAT", "DPLL con propagación unitaria (independiente del MIP)"),
                     ("Discrepancias", discrepancias)):
            ws3.append(list(fila))
        wb.save("E1_resultados.xlsx")
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = RAZONES
        ys = [sum(1 for f in filas if f[0] == rz and f[3] == 'SAT') / por_razon for rz in xs]
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(xs, ys, marker="o", color="#2a78d6", lw=2)
        ax.axvline(4.267, color="#8a8a8a", ls="--", lw=1.2)
        ax.text(4.3, 0.92, "m/n ≈ 4,267", fontsize=8, color="#555555")
        ax.set_xlabel("Razón cláusulas/variables m/n"); ax.set_ylabel("Fracción de fórmulas satisfacibles")
        ax.set_ylim(-0.03, 1.03); ax.grid(ls="--", alpha=0.35)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"E1: transición de fase (n = {n}, {por_razon} fórmulas por razón; "
                     f"{discrepancias} discrepancias)", fontsize=9.5)
        fig.savefig("E1_transicion_fase.png", dpi=300, bbox_inches="tight")
        print("Archivos: E1_resultados.xlsx, E1_transicion_fase.png")
    except Exception as e:
        print("Exportación omitida:", e)


if __name__ == "__main__":
    main()
