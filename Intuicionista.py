# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
Intuicionista.py — Caracterización intuicionista a posteriori de las rutas
═══════════════════════════════════════════════════════════════════════════════
Implementa EXACTAMENTE la §4.5 de la tesis (Ecs. 4.67–4.70, Proposición 4.7):

  Supuesto (Ec. 4.67):   0 < τ̄_r ≤ T_max,   0 ≤ Δτ(r) ≤ τ̄_r
  Conjunto (Ec. 4.68):   𝒜 = {⟨r, μ_𝒜(r), ν_𝒜(r)⟩ : r ∈ Ω}
  Grados  (Ec. 4.69):    μ_𝒜(r) = 1 − Δτ(r)/τ̄_r
                         ν_𝒜(r) = max{0, τ̄_r + Δτ(r) − T_max} / τ̄_r
  Duda    (Ec. 4.70):    π_𝒜(r) = 1 − μ_𝒜(r) − ν_𝒜(r) = min{Δτ(r), T_max − τ̄_r} / τ̄_r

  Ω*      = {r ∈ Ω : ν_𝒜(r) = 0}           (rutas sin evidencia en contra)
  Ω^act   = rutas con W_{v,r,k} = 1 en el plan resuelto
  Ranking para refuerzo (sobre Ω^act): primero ν > 0 por ν decreciente;
  después Ω* por π decreciente.

La caracterización se calcula A POSTERIORI con datos ya construidos en §4.3
(τ̄_r = τ_r^0, Ec. 4.20; Δτ(r), Ec. 4.21). No introduce variables, no modifica
ningún modelo y no interviene en la solución.

Verificaciones que reporta (todas deterministas, sin factores ad hoc):
  · Proposición 4.7: μ, ν, π ∈ [0,1], μ + ν ≤ 1, μ + ν + π = 1.
  · Supuesto (Ec. 4.67) ruta a ruta.
  · Corolario 4.1 (si hay duraciones por escenario y factores ζ^s):
        τ_r^s − τ̄_r = (ζ^s − 1) τ̄_r^trans  para todo s  (comonotonía)
        Δτ(r) = Δζ · τ̄_r^trans  y  Δτ(r)/τ̄_r ≤ Δζ

Sustituye a Neutrosofico.py y VentanasNeutrosoficas.py (obsoletos).
Autor: Yasmany Fernández-Fernández — versión 1.0 (2026-10)
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

__version__ = "1.0-INTUICIONISTA-§4.5"

TOL = 1e-9


def _v(x):
    """Valor para Excel/texto: '—' si no está definido (ruta fuera del supuesto)."""
    try:
        return "—" if (x is None or (isinstance(x, float) and math.isnan(x))) else x
    except Exception:
        return x

# Colores (validados: separación CVD y visión normal ≥ 22 ΔE; el ámbar se
# acompaña siempre de etiqueta/leyenda por su bajo contraste sobre blanco)
COLOR_MU = "#2a78d6"   # pertenencia: fracción fiable
COLOR_PI = "#e8a317"   # duda: desviación absorbida por el horizonte
COLOR_NU = "#c62f2f"   # no pertenencia: desviación que excede el horizonte
COLOR_TINTA = "#2b2b2b"
COLOR_GRIS = "#8a8a8a"


# ════════════════════════════════════════════════════════════════════════════
# Estructuras
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class RutaIntuicionista:
    ruta: str
    origen: str = ""
    destino: str = ""
    familias: int = 0
    personas: int = 0
    tau_bar: float = 0.0          # τ̄_r (ut)
    delta_tau: float = 0.0        # Δτ(r) (ut)
    amplitud_rel: float = 0.0     # Δτ(r)/τ̄_r
    peor_caso: float = 0.0        # τ̄_r + Δτ(r)
    margen_horizonte: float = 0.0 # T_max − τ̄_r
    mu: float = 0.0               # μ_𝒜(r)   (Ec. 4.69)
    nu: float = 0.0               # ν_𝒜(r)   (Ec. 4.69)
    pi: float = 0.0               # π_𝒜(r)   (Ec. 4.70)
    en_omega_estrella: bool = True
    activa: bool = False          # r ∈ Ω^act
    supuesto_ok: bool = True      # Ec. 4.67
    familias_no_cubiertas: int = 0  # holgura de cobertura μ_r (Ec. 2.22), NO es μ_𝒜
    servida_por: str = ""           # portadora cuando la ruta viaja consolidada (Ec. 2.23)
    personas_viaje: int = 0         # personas en los viajes que la ruta porta (incluye contenidas)
    tau_trans: Optional[float] = None       # τ̄_r^trans estimada (Corolario 4.1)
    residuo_comonotonia: Optional[float] = None
    prioridad: Optional[int] = None         # posición en el ranking (solo Ω^act)
    clase: str = ""                         # 'Evidencia en contra' | 'Duda absorbible' | 'Fiable'


@dataclass
class Verificacion:
    codigo: str
    descripcion: str
    cumple: bool
    detalle: str = ""


# ════════════════════════════════════════════════════════════════════════════
# Núcleo
# ════════════════════════════════════════════════════════════════════════════


def _nombre_nodo(n, mapa):
    """Nombre real del nodo (caso de estudio) en lugar de su código A/R/F."""
    n = str(n or '')
    nom = (mapa or {}).get(n)
    return str(nom).split(',')[0].strip() if nom else n

def _etq_esc(s):
    """Etiqueta del escenario en la notación de la tesis: s1, …, s4 (ids 0-based → 1-based)."""
    try:
        return f"s{int(s) + 1}"
    except (TypeError, ValueError):
        return str(s)

class CaracterizacionIntuicionista:
    """Ecs. 4.67–4.70 de la tesis sobre las rutas del plan resuelto."""

    def __init__(self,
                 tau_bar: Dict[Any, float],
                 delta_tau: Dict[Any, float],
                 T_max: float,
                 rutas_activas: Optional[Iterable[Any]] = None,
                 info_rutas: Optional[Dict[Any, Dict[str, Any]]] = None,
                 tau_escenario: Optional[Dict[Any, Dict[Any, float]]] = None,
                 zeta_escenario: Optional[Dict[Any, float]] = None,
                 no_cubiertas: Optional[Dict[Any, int]] = None,
                 etiqueta: str = ""):
        if T_max is None or T_max <= 0:
            raise ValueError("T_max debe ser positivo (Ec. 4.67)")
        self.T_max = float(T_max)
        self.tau_bar = {str(r): float(v) for r, v in tau_bar.items()}
        self.delta_tau = {str(r): float(delta_tau.get(r, 0.0)) for r in tau_bar}
        self.activas = {str(r) for r in (rutas_activas or [])}
        self.info = {str(k): v for k, v in (info_rutas or {}).items()}
        self.tau_escenario = ({s: {str(r): float(x) for r, x in d.items()}
                               for s, d in tau_escenario.items()}
                              if tau_escenario else None)
        self.zeta = dict(zeta_escenario) if zeta_escenario else None
        self.no_cubiertas = {str(k): int(round(v)) for k, v in (no_cubiertas or {}).items()}
        self.etiqueta = etiqueta
        self.rutas: Dict[str, RutaIntuicionista] = {}
        self.verificaciones: List[Verificacion] = []
        self.ranking: List[RutaIntuicionista] = []
        self.resumen: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    @classmethod
    def desde_modelo_aro(cls, modelo, etiqueta: str = "") -> "CaracterizacionIntuicionista":
        """Extrae los datos de un PII_Flota_Asig_ARO resuelto (v5.0).

        τ̄_r  ← modelo.tau_nominal_anclado   (Ec. 4.20, s = 0)
        Δτ(r) ← modelo.sigma                 (Ec. 4.21)
        Ω^act ← {r : W[v,r,k] = 1}
        """
        tau_bar = dict(getattr(modelo, 'tau_nominal_anclado', {}) or {})
        if not tau_bar:
            raise RuntimeError("El modelo no tiene duraciones ancladas (tau_nominal_anclado). "
                               "Resuelva P_II^ARO anclado al ensemble de P_I^S.")
        delta = dict(getattr(modelo, 'sigma', {}) or {})
        T_max = float(getattr(modelo, 'max_time_units', 0) or 0)
        activas = set()
        for (vid, r, k), w in (getattr(modelo, 'W', {}) or {}).items():
            try:
                if w.solution_value() > 0.5:
                    activas.add(r)
            except Exception:
                pass
        info = {}
        rp = getattr(modelo, 'rutas_procesadas', {}) or {}
        o_r = getattr(modelo, 'origenes_rutas', {}) or {}
        d_r = getattr(modelo, 'destinos_rutas', {}) or {}
        _mapa = getattr(modelo, 'nombres_nodos', {}) or {}
        for r in tau_bar:
            d = rp.get(r, {}) or {}
            info[r] = {'origen': _nombre_nodo(o_r.get(r, d.get('origen', '')), _mapa),
                       'destino': _nombre_nodo(d_r.get(r, d.get('destino', '')), _mapa),
                       'familias': d.get('familias', 0),
                       'personas': d.get('personas', 0)}
        # Rutas consolidadas: viajan, por (Ec. 2.23), en el viaje de una portadora
        portadora = {}
        for (vid, r, k), w in (getattr(modelo, 'W', {}) or {}).items():
            try:
                if w.solution_value() > 0.5:
                    portadora[(vid, k)] = r
            except Exception:
                pass
        hfam = getattr(modelo, 'tamanos_familia', {}) or {}
        for (vid, r, k), fv in (getattr(modelo, 'F', {}) or {}).items():
            try:
                f = fv.solution_value()
            except Exception:
                continue
            if f <= 0.5 or (vid, k) not in portadora:
                continue
            rc = portadora[(vid, k)]
            h = hfam.get(r, (rp.get(r, {}) or {}).get('tamano_familia', 1)) or 1
            if rc in info:
                info[rc]['personas_viaje'] = info[rc].get('personas_viaje', 0) + int(round(f)) * int(h)
            if r != rc and r not in activas and r in info:
                info[r]['servida_por'] = str(rc)
        nc = {}
        for r, mv in (getattr(modelo, '_mu_aro', {}) or {}).items():
            try:
                nc[r] = mv.solution_value()
            except Exception:
                pass
        tau_s = dict(getattr(modelo, 'tau_escenario', {}) or {})
        if getattr(modelo, '_modo_caja', False) or 'caja' in tau_s:
            tau_s = None   # modelo convertido a caja: no hay ensemble
        zeta = dict(getattr(modelo, 'factor_distancia_escenario', {}) or {}) if tau_s else None
        return cls(tau_bar, delta, T_max, activas, info, tau_s, zeta, nc, etiqueta)

    # ------------------------------------------------------------------
    def calcular(self) -> Dict[str, RutaIntuicionista]:
        T = self.T_max
        self.rutas = {}
        for r, tb in self.tau_bar.items():
            dt = max(0.0, self.delta_tau.get(r, 0.0))
            inf = self.info.get(r, {})
            sup_ok = (tb > 0) and (tb <= T + TOL) and (dt <= tb + TOL)
            if sup_ok:
                mu = 1.0 - dt / tb                                   # Ec. 4.69
                nu = max(0.0, tb + dt - T) / tb                      # Ec. 4.69
                pi = 1.0 - mu - nu                                   # Ec. 4.70
            else:
                mu = nu = pi = float('nan')
            ri = RutaIntuicionista(
                ruta=r, origen=str(inf.get('origen', '')), destino=str(inf.get('destino', '')),
                familias=int(inf.get('familias', 0) or 0), personas=int(inf.get('personas', 0) or 0),
                tau_bar=tb, delta_tau=dt, amplitud_rel=(dt / tb if tb > 0 else float('nan')),
                peor_caso=tb + dt, margen_horizonte=T - tb,
                mu=mu, nu=nu, pi=pi, en_omega_estrella=(nu <= TOL),
                activa=(r in self.activas), supuesto_ok=sup_ok,
                familias_no_cubiertas=self.no_cubiertas.get(r, 0),
                servida_por=str(inf.get('servida_por', '') or ''),
                personas_viaje=int(inf.get('personas_viaje', 0) or 0))
            if not sup_ok:
                ri.en_omega_estrella = False
                ri.clase = 'Fuera del supuesto (Ec. 4.67)'
            else:
                ri.clase = ('Evidencia en contra' if nu > TOL else
                            ('Duda absorbible' if pi > TOL else 'Fiable'))
            self.rutas[r] = ri
        self._corolario_4_1()
        self._ranking()
        self._verificar()
        self._resumir()
        return self.rutas

    # ------------------------------------------------------------------
    def _corolario_4_1(self):
        """Estima τ̄_r^trans y el residuo de comonotonía si hay ensemble."""
        self.delta_zeta = None
        self.s_estrella = None
        self.s_superior = None
        if not self.tau_escenario or not self.zeta:
            return
        esc = [s for s in self.tau_escenario if s in self.zeta]
        if not esc:
            return
        self.delta_zeta = max(abs(self.zeta[s] - 1.0) for s in esc)
        self.s_estrella = max(esc, key=lambda s: (round(abs(self.zeta[s] - 1.0), 9), self.zeta[s]))  # empate → el de alargamiento
        self.s_superior = max(esc, key=lambda s: self.zeta[s])
        for r, ri in self.rutas.items():
            pares = [(self.zeta[s] - 1.0, self.tau_escenario[s].get(r, ri.tau_bar) - ri.tau_bar)
                     for s in esc]
            num = sum(x * y for x, y in pares)
            den = sum(x * x for x, _ in pares)
            if den <= 0:
                continue
            tt = num / den    # mínimos cuadrados por el origen: τ^s − τ̄ = (ζ^s−1)·τ^trans
            ri.tau_trans = tt
            ri.residuo_comonotonia = max(abs(y - x * tt) for x, y in pares)

    def _ranking(self):
        fuera = sorted([ri for ri in self.rutas.values() if ri.activa and not ri.supuesto_ok],
                       key=lambda x: (-(x.tau_bar + x.delta_tau), x.ruta))
        act = [ri for ri in self.rutas.values() if ri.activa and ri.supuesto_ok]
        con = sorted([ri for ri in act if ri.nu > TOL], key=lambda x: (-x.nu, -x.pi, x.ruta))
        est = sorted([ri for ri in act if ri.nu <= TOL], key=lambda x: (-x.pi, x.ruta))
        self.ranking = fuera + con + est
        for i, ri in enumerate(self.ranking, 1):
            ri.prioridad = i

    def _verificar(self):
        V = []
        rs = [ri for ri in self.rutas.values() if ri.supuesto_ok]
        malos = [ri.ruta for ri in self.rutas.values() if not ri.supuesto_ok]
        V.append(Verificacion("Ec. 4.67", "Supuesto 0 < τ̄_r ≤ T_max y 0 ≤ Δτ(r) ≤ τ̄_r",
                              not malos, "todas las rutas" if not malos else
                              f"{len(malos)} ruta(s) fuera del supuesto: {', '.join(malos[:8])}"))
        rango = all(-TOL <= v <= 1 + TOL for ri in rs for v in (ri.mu, ri.nu, ri.pi))
        V.append(Verificacion("Prop. 4.7 (a)", "μ, ν, π ∈ [0, 1]", rango))
        suma = max((ri.mu + ri.nu for ri in rs), default=0.0)
        V.append(Verificacion("Prop. 4.7 (b)", "μ + ν ≤ 1", suma <= 1 + TOL, f"máx μ+ν = {suma:.6f}"))
        cierre = max((abs(ri.mu + ri.nu + ri.pi - 1) for ri in rs), default=0.0)
        V.append(Verificacion("Ec. 4.70", "μ + ν + π = 1", cierre <= 1e-9, f"máx |μ+ν+π−1| = {cierre:.2e}"))
        forma = max((abs(ri.pi - min(ri.delta_tau, self.T_max - ri.tau_bar) / ri.tau_bar)
                     for ri in rs if ri.supuesto_ok), default=0.0)
        V.append(Verificacion("Ec. 4.70 (forma cerrada)", "π = min{Δτ, T_max − τ̄}/τ̄",
                              forma <= 1e-9, f"máx discrepancia = {forma:.2e}"))
        if self.delta_zeta is not None:
            res = max((ri.residuo_comonotonia or 0.0) for ri in self.rutas.values())
            V.append(Verificacion("Corolario 4.1 (comonotonía)",
                                  "τ_r^s − τ̄_r = (ζ^s − 1)·τ̄_r^trans para todo s",
                                  res <= 1e-6 * max(1.0, max(ri.tau_bar for ri in rs)),
                                  f"residuo máximo = {res:.3e} ut"))
            amp = max((ri.amplitud_rel for ri in rs), default=0.0)
            V.append(Verificacion("Corolario 4.1 (cota)", "Δτ(r)/τ̄_r ≤ Δζ",
                                  amp <= self.delta_zeta + 1e-9,
                                  f"máx Δτ/τ̄ = {amp:.4f}; Δζ = {self.delta_zeta:.4f}"))
        sin_act = not self.activas
        V.append(Verificacion("Ω^act", "El plan tiene rutas activas", not sin_act,
                              f"|Ω^act| = {len(self.activas)}"))
        self.verificaciones = V

    def _resumir(self):
        todas = list(self.rutas.values())
        rs = [r for r in todas if r.supuesto_ok]
        act = [r for r in rs if r.activa]

        def est(lst, attr):
            vals = [getattr(x, attr) for x in lst if not math.isnan(getattr(x, attr))]
            if not vals:
                return (float('nan'),) * 3
            return (min(vals), sum(vals) / len(vals), max(vals))

        self.resumen = {
            'etiqueta': self.etiqueta,
            'T_max': self.T_max,
            '|Ω|': len(todas),
            'rutas fuera del supuesto (Ec. 4.67)': len(todas) - len(rs),
            'activas fuera del supuesto': sum(1 for r in todas if r.activa and not r.supuesto_ok),
            '|Ω^act|': len(act),
            '|Ω*|': sum(1 for r in rs if r.en_omega_estrella),
            '|Ω^act ∩ Ω*|': sum(1 for r in act if r.en_omega_estrella),
            '|Ω^act con ν>0|': sum(1 for r in act if not r.en_omega_estrella),
            'personas_activas': sum((r.personas_viaje or r.personas) for r in todas if r.activa),
            'rutas consolidadas (servidas por portadora)': sum(1 for r in todas if r.servida_por),
            'μ (mín, media, máx) Ω^act': est(act, 'mu'),
            'π (mín, media, máx) Ω^act': est(act, 'pi'),
            'ν (mín, media, máx) Ω^act': est(act, 'nu'),
            'Δτ/τ̄ (mín, media, máx) Ω': est(rs, 'amplitud_rel'),
            'Δζ': self.delta_zeta,
            's*': self.s_estrella,
            's+': self.s_superior,
            'verificaciones_ok': all(v.cumple for v in self.verificaciones),
        }

    # ------------------------------------------------------------------
    def por_origen(self) -> List[Dict[str, Any]]:
        g: Dict[str, List[RutaIntuicionista]] = {}
        for ri in self.rutas.values():
            if ri.activa and ri.supuesto_ok:
                g.setdefault(ri.origen or "—", []).append(ri)
        out = []
        for o, lst in sorted(g.items()):
            P = sum((x.personas_viaje or x.personas) for x in lst) or 0
            w = (lambda x: (x.personas_viaje or x.personas)) if P > 0 else (lambda x: 1)
            W = sum(w(x) for x in lst)
            out.append({'origen': o, 'rutas': len(lst), 'personas': P,
                        'μ ponderada': sum(w(x) * x.mu for x in lst) / W,
                        'π ponderada': sum(w(x) * x.pi for x in lst) / W,
                        'ν ponderada': sum(w(x) * x.nu for x in lst) / W,
                        'rutas con ν>0': sum(1 for x in lst if x.nu > TOL)})
        return out

    # ------------------------------------------------------------------
    def texto(self) -> str:
        R = self.resumen
        L = []
        L.append("CARACTERIZACIÓN INTUICIONISTA A POSTERIORI DE LAS RUTAS (§4.5)")
        if self.etiqueta:
            L.append(f"Instancia: {self.etiqueta}")
        L.append(f"Horizonte T_max = {self.T_max:.0f} ut")
        L.append(f"|Ω| = {R['|Ω|']}   |Ω^act| = {R['|Ω^act|']}   |Ω*| = {R['|Ω*|']}   "
                 f"rutas activas con ν>0 = {R['|Ω^act con ν>0|']}")
        if R['Δζ'] is not None:
            L.append(f"Amplitud del ensemble Δζ = {R['Δζ']:.4f}  "
                     f"(s* = {_etq_esc(R['s*'])} con ζ = {self.zeta[R['s*']]:.4f}; "
                     f"s⁺ = {_etq_esc(R['s+'])} con ζ = {self.zeta[R['s+']]:.4f})")
            if R.get('rutas consolidadas (servidas por portadora)'):
                L.append(f"Rutas consolidadas en el viaje de una portadora (Ec. 2.23): "
                         f"{R['rutas consolidadas (servidas por portadora)']} — su duración la cubre la portadora")
        m, p, n = (R['μ (mín, media, máx) Ω^act'], R['π (mín, media, máx) Ω^act'],
                   R['ν (mín, media, máx) Ω^act'])
        if R['|Ω^act|']:
            L.append(f"Rutas activas — μ media {m[1]:.3f} [{m[0]:.3f}; {m[2]:.3f}], "
                     f"π media {p[1]:.3f} [{p[0]:.3f}; {p[2]:.3f}], "
                     f"ν media {n[1]:.3f} [{n[0]:.3f}; {n[2]:.3f}]")
        L.append("")
        L.append("Lectura:")
        L.append("  μ = fracción de la duración nominal que ningún escenario altera.")
        L.append("  π = desviación anclada que el horizonte todavía absorbe (protegida, consume margen).")
        L.append("  ν = parte de la desviación que, realizada al alza, llevaría un viaje aislado más allá de T_max.")
        L.append("")
        L.append("Verificaciones:")
        for v in self.verificaciones:
            L.append(f"  [{'✔' if v.cumple else '✘'}] {v.codigo}: {v.descripcion}  {v.detalle}")
        L.append("")
        L.append("Ranking para refuerzo operativo (Ω^act): ν decreciente; luego π decreciente")
        for ri in self.ranking[:15]:
            g = ("—" if not ri.supuesto_ok else
                 f"μ={ri.mu:.3f} π={ri.pi:.3f} ν={ri.nu:.3f}")
            L.append(f"  {ri.prioridad:>3}. {ri.ruta:<10} {ri.origen}→{ri.destino}  {g}  ({ri.clase})")
        if len(self.ranking) > 15:
            L.append(f"  … {len(self.ranking) - 15} rutas más en el Excel")
        return "\n".join(L)

    # ════════════════════════════════════════════════════════════════════
    # Excel
    # ════════════════════════════════════════════════════════════════════
    def exportar_excel(self, ruta_xlsx: str) -> str:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        azul = PatternFill("solid", start_color="1F4E78")
        cab = Font(bold=True, color="FFFFFF")
        fino = Side(style="thin", color="BFBFBF")
        borde = Border(left=fino, right=fino, top=fino, bottom=fino)
        f_mu = PatternFill("solid", start_color="DCE9F9")
        f_pi = PatternFill("solid", start_color="FCEFD2")
        f_nu = PatternFill("solid", start_color="F6D5D5")

        def hoja(ws, cabecera, filas, anchos=None, formatos=None):
            ws.append(cabecera)
            for c in ws[1]:
                c.fill, c.font, c.border = azul, cab, borde
                c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for f in filas:
                ws.append(list(f))
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    c.border = borde
                    if formatos and c.column - 1 < len(formatos) and formatos[c.column - 1]:
                        c.number_format = formatos[c.column - 1]
            for i, h in enumerate(cabecera, 1):
                ws.column_dimensions[get_column_letter(i)].width = (anchos[i - 1] if anchos else
                                                                      max(12, min(40, len(str(h)) + 4)))
            ws.freeze_panes = "A2"
            ws.row_dimensions[1].height = 32

        # 1. Resumen
        ws = wb.active
        ws.title = "Resumen"
        R = self.resumen
        filas = [("Instancia", self.etiqueta or "—"),
                 ("Horizonte T_max (ut)", self.T_max),
                 ("|Ω| rutas", R['|Ω|']),
                 ("|Ω^act| rutas activas en el plan", R['|Ω^act|']),
                 ("|Ω*| rutas sin evidencia en contra (ν = 0)", R['|Ω*|']),
                 ("Rutas activas con ν > 0", R['|Ω^act con ν>0|']),
                 ("Personas transportadas en los viajes de Ω^act", R['personas_activas']),
                 ("Rutas consolidadas (viajan con una portadora)", R['rutas consolidadas (servidas por portadora)'])]
        for k in ('μ (mín, media, máx) Ω^act', 'π (mín, media, máx) Ω^act',
                  'ν (mín, media, máx) Ω^act', 'Δτ/τ̄ (mín, media, máx) Ω'):
            a, b, c = R[k]
            filas.append((k, f"{a:.4f} | {b:.4f} | {c:.4f}"))
        if R['Δζ'] is not None:
            filas += [("Δζ amplitud del ensemble (Corolario 4.1)", round(R['Δζ'], 6)),
                      ("s* (alcanza Δζ)", _etq_esc(R['s*'])), ("s⁺ (escenario superior)", _etq_esc(R['s+']))]
        filas.append(("Todas las verificaciones se cumplen", "SÍ" if R['verificaciones_ok'] else "NO"))
        hoja(ws, ["Indicador", "Valor"], filas, anchos=[52, 34])

        # 2. Rutas (Ω)
        ws = wb.create_sheet("Rutas Ω")
        cabe = ["Ruta", "Origen", "Destino", "Familias", "Personas", "Activa (Ω^act)",
                "τ̄_r (ut)", "Δτ(r) (ut)", "Δτ/τ̄", "τ̄+Δτ (ut)", "T_max−τ̄ (ut)",
                "μ_𝒜(r)", "π_𝒜(r)", "ν_𝒜(r)", "μ+π+ν", "r ∈ Ω*", "Clase",
                "Fam. no cubiertas μ_r", "Viaja con portadora", "τ̄^trans estim. (ut)", "Residuo comonotonía (ut)",
                "Supuesto Ec. 4.67"]
        filas = []
        for ri in sorted(self.rutas.values(), key=lambda x: (not x.activa, x.origen, x.ruta)):
            filas.append((ri.ruta, ri.origen, ri.destino, ri.familias, ri.personas,
                          "SÍ" if ri.activa else "NO", ri.tau_bar, ri.delta_tau, ri.amplitud_rel,
                          ri.peor_caso, ri.margen_horizonte, _v(ri.mu), _v(ri.pi), _v(ri.nu),
                          _v(ri.mu + ri.pi + ri.nu), "SÍ" if ri.en_omega_estrella else "NO", ri.clase,
                          ri.familias_no_cubiertas, ri.servida_por or "—",
                          ri.tau_trans if ri.tau_trans is not None else "—",
                          ri.residuo_comonotonia if ri.residuo_comonotonia is not None else "—",
                          "SÍ" if ri.supuesto_ok else "NO"))
        fm = [None] * 6 + ["0.00", "0.00", "0.00%", "0.00", "0.00", "0.0000", "0.0000", "0.0000",
                           "0.000000", None, None, "0", None, "0.00", "0.00E+00", None]
        hoja(ws, cabe, filas, formatos=fm)
        for row in ws.iter_rows(min_row=2):
            row[11].fill, row[12].fill, row[13].fill = f_mu, f_pi, f_nu

        # 3. Ranking
        ws = wb.create_sheet("Ranking refuerzo Ω^act")
        cabe = ["Prioridad", "Ruta", "Origen", "Destino", "Personas", "μ_𝒜(r)", "π_𝒜(r)",
                "ν_𝒜(r)", "Clase", "Lectura operativa"]
        filas = []
        for ri in self.ranking:
            if not ri.supuesto_ok:
                lect = (f"Fuera del supuesto (Ec. 4.67): τ̄ = {ri.tau_bar:.0f} ut frente a "
                        f"T_max = {self.T_max:.0f} ut; ni el viaje nominal cabe en el horizonte.")
            elif ri.nu > TOL:
                lect = (f"El {ri.nu / max(ri.amplitud_rel, 1e-12) * 100:.0f} % de su desviación "
                        f"excede el horizonte: priorizar despeje vial y viaje temprano.")
            elif ri.pi > TOL:
                lect = (f"Desviación absorbible: consume hasta {ri.delta_tau:.0f} ut de margen "
                        f"de {ri.margen_horizonte:.0f} ut disponibles.")
            else:
                lect = "Duración nominal inalterada por el ensemble."
            filas.append((ri.prioridad, ri.ruta, ri.origen, ri.destino, ri.personas,
                          _v(ri.mu), _v(ri.pi), _v(ri.nu), ri.clase, lect))
        hoja(ws, cabe, filas, anchos=[10, 12, 10, 10, 10, 10, 10, 10, 20, 70],
             formatos=[None] * 5 + ["0.0000"] * 3 + [None, None])

        # 4. Por origen
        ws = wb.create_sheet("Por origen")
        po = self.por_origen()
        hoja(ws, ["Origen", "Rutas activas", "Personas", "μ ponderada por personas",
                  "π ponderada por personas", "ν ponderada por personas", "Rutas con ν>0"],
             [tuple(d.values()) for d in po],
             formatos=[None, None, None, "0.0000", "0.0000", "0.0000", None])

        # 5. Verificaciones
        ws = wb.create_sheet("Verificaciones")
        hoja(ws, ["Referencia", "Propiedad", "Cumple", "Detalle"],
             [(v.codigo, v.descripcion, "SÍ" if v.cumple else "NO", v.detalle)
              for v in self.verificaciones], anchos=[26, 48, 10, 60])

        # 6. Definiciones
        ws = wb.create_sheet("Definiciones")
        hoja(ws, ["Símbolo", "Definición", "Referencia en la tesis"], [
            ("τ̄_r", "Duración nominal de referencia de la ruta (escenario s = 0)", "Ec. 4.20"),
            ("Δτ(r)", "max_s |τ_r^s − τ̄_r|: desviación anclada", "Ec. 4.21"),
            ("Supuesto", "0 < τ̄_r ≤ T_max;  0 ≤ Δτ(r) ≤ τ̄_r", "Ec. 4.67"),
            ("𝒜", "{⟨r, μ_𝒜(r), ν_𝒜(r)⟩ : r ∈ Ω} — «la duración nominal de r es fiable»", "Ec. 4.68"),
            ("μ_𝒜(r)", "1 − Δτ(r)/τ̄_r", "Ec. 4.69"),
            ("ν_𝒜(r)", "max{0, τ̄_r + Δτ(r) − T_max}/τ̄_r", "Ec. 4.69"),
            ("π_𝒜(r)", "1 − μ − ν = min{Δτ(r), T_max − τ̄_r}/τ̄_r", "Ec. 4.70"),
            ("Ω*", "{r : ν_𝒜(r) = 0}", "§4.5.2"),
            ("Ω^act", "Rutas con W_{v,r,k} = 1 en el plan resuelto", "§4.5.1"),
            ("Ranking", "Ω^act: ν decreciente; luego Ω* por π decreciente", "§4.5.2"),
            ("μ_r (holgura)", "Familias no cubiertas de la ruta r; distinto de μ_𝒜(r)", "Ec. 2.22"),
        ], anchos=[16, 70, 22])

        os.makedirs(os.path.dirname(os.path.abspath(ruta_xlsx)) or ".", exist_ok=True)
        wb.save(ruta_xlsx)
        return ruta_xlsx

    # ════════════════════════════════════════════════════════════════════
    # Gráficos (matplotlib, PNG 300 ppp, listos para la tesis)
    # ════════════════════════════════════════════════════════════════════
    def graficos(self, carpeta: str, max_rutas: int = 40) -> Dict[str, str]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch, Polygon

        os.makedirs(carpeta, exist_ok=True)
        plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10,
                             'axes.edgecolor': '#555555', 'axes.labelcolor': COLOR_TINTA,
                             'xtick.color': '#444444', 'ytick.color': '#444444'})
        salidas = {}
        suf = f" — {self.etiqueta}" if self.etiqueta else ""

        # (a) Composición del juicio por ruta activa, en orden de prioridad
        rk = [r for r in self.ranking if r.supuesto_ok][:max_rutas]
        if rk:
            n = len(rk)
            fig, ax = plt.subplots(figsize=(8.6, max(2.6, 0.28 * n + 1.4)))
            y = list(range(n))[::-1]
            mu = [r.mu for r in rk]; pi = [r.pi for r in rk]; nu = [r.nu for r in rk]
            kw = dict(height=0.72, edgecolor="white", linewidth=1.2)
            ax.barh(y, mu, color=COLOR_MU, **kw)
            ax.barh(y, pi, left=mu, color=COLOR_PI, **kw)
            ax.barh(y, nu, left=[a + b for a, b in zip(mu, pi)], color=COLOR_NU, **kw)
            ax.set_yticks(y)
            ax.set_yticklabels([f"{r.prioridad}. {r.ruta} ({r.origen}→{r.destino})" for r in rk],
                               fontsize=8)
            lo = max(0.0, min(mu) - 0.05)
            ax.set_xlim(lo, 1.0)
            ax.set_xlabel(r"Fracción de la duración nominal $\bar{\tau}_r$")
            for yi, r in zip(y, rk):
                if r.nu > TOL:
                    ax.text(1.003, yi, rf"$\nu$={r.nu:.3f}", va="center", fontsize=7.5, color=COLOR_NU)
            ax.legend(handles=[Patch(color=COLOR_MU, label=r"$\mu$  pertenencia (fiable)"),
                               Patch(color=COLOR_PI, label=r"$\pi$  duda (absorbida por $T_{\max}$)"),
                               Patch(color=COLOR_NU, label=r"$\nu$  no pertenencia (excede $T_{\max}$)")],
                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
            if lo > 0:
                ax.set_xlabel(r"Fracción de la duración nominal $\bar{\tau}_r$" +
                              f"   (eje desde {lo:.2f})")
            ax.grid(axis="x", ls="--", alpha=0.35)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(rf"Composición $\langle\mu,\pi,\nu\rangle$ por ruta activa, en orden de prioridad{suf}",
                         fontsize=10.5, pad=26)
            p = os.path.join(carpeta, "intuicionista_a_composicion_rutas.png")
            fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
            salidas['composicion'] = p

        # (b) Triángulo intuicionista (μ, ν): región μ + ν ≤ 1; π = distancia a la hipotenusa
        rs = [r for r in self.rutas.values() if r.supuesto_ok]
        if rs:
            fig, ax = plt.subplots(figsize=(5.6, 5.2))
            ax.add_patch(Polygon([[0, 0], [1, 0], [0, 1]], closed=True, facecolor="#f4f4f2",
                                 edgecolor="#9a9a9a", lw=1))
            pis = [r.pi for r in self.rutas.values() if r.supuesto_ok]
            x0_ = max(0.0, min(r.mu for r in self.rutas.values() if r.supuesto_ok) - 0.05)
            paso = 0.05 if max(pis, default=0) <= 0.3 else 0.1
            niveles = [paso * i for i in range(1, int((1 - x0_) / paso) + 1)]
            for c in niveles:
                ax.plot([1 - c, 0], [0, 1 - c], color="#c8c8c8", lw=0.8, ls="--", zorder=1)
                y_lab = 0.55 * max(0.12, max((r.nu for r in self.rutas.values() if r.supuesto_ok),
                                             default=0) * 1.6 + 0.02)
                if 1 - c - y_lab > x0_:
                    ax.text(1 - c - y_lab, y_lab, rf" $\pi$={c:.2f}", fontsize=7, color=COLOR_GRIS,
                            ha="left", va="bottom", rotation=-45, rotation_mode="anchor")
            ina = [r for r in rs if not r.activa]
            act = [r for r in rs if r.activa]
            if ina:
                ax.scatter([r.mu for r in ina], [r.nu for r in ina], s=26, facecolor="white",
                           edgecolor=COLOR_GRIS, lw=1, label="ruta no activa", zorder=2)
            a0 = [r for r in act if r.nu <= TOL]; a1 = [r for r in act if r.nu > TOL]
            if a0:
                ax.scatter([r.mu for r in a0], [r.nu for r in a0], s=40, color=COLOR_MU,
                           edgecolor="white", lw=1.2, label=r"activa, $\nu=0$ ($\Omega^*$)", zorder=3)
            if a1:
                ax.scatter([r.mu for r in a1], [r.nu for r in a1], s=46, color=COLOR_NU,
                           edgecolor="white", lw=1.2, marker="D", label=r"activa, $\nu>0$", zorder=4)
                for r in sorted(a1, key=lambda x: -x.nu)[:6]:
                    ax.annotate(r.ruta, (r.mu, r.nu), xytext=(4, 4), textcoords="offset points",
                                fontsize=7, color=COLOR_TINTA)
            mus = [r.mu for r in rs]; nus = [r.nu for r in rs]
            x0 = max(0.0, min(mus) - 0.05)
            ymax = max(0.12, max(nus) * 1.6 + 0.02)
            ax.set_xlim(x0, 1.005); ax.set_ylim(-0.005, min(1.0, max(ymax, 1 - x0 + 0.01)))
            ax.set_xlabel(r"$\mu_{\mathcal{A}}(r)$  pertenencia")
            ax.set_ylabel(r"$\nu_{\mathcal{A}}(r)$  no pertenencia")
            ax.legend(loc="upper right", fontsize=8, frameon=False)
            ax.set_title(rf"Triángulo intuicionista: $\pi=1-\mu-\nu${suf}", fontsize=10.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            p = os.path.join(carpeta, "intuicionista_b_triangulo.png")
            fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
            salidas['triangulo'] = p

        # (c) Mapa de exposición al horizonte: τ̄_r vs Δτ(r)
        if rs:
            fig, ax = plt.subplots(figsize=(6.8, 4.6))
            T = self.T_max
            xs = [r.tau_bar for r in rs]
            xm = max(xs) * 1.08
            ym = max(max(r.delta_tau for r in rs) * 1.25, 1.0)
            # frontera ν>0: Δτ > T_max − τ̄
            frontera_visible = (T - xm) < ym
            if frontera_visible:
                ax.fill_between([0, xm], [T - 0, T - xm], [ym * 10, ym * 10], color=COLOR_NU,
                                alpha=0.07, lw=0)
                ax.plot([0, xm], [T, T - xm], color=COLOR_NU, lw=1.4, ls="-",
                        label=r"frontera $\Delta\tau=T_{\max}-\bar{\tau}$ ($\nu>0$ por encima)")
            else:
                holg = min(T - (r.tau_bar + r.delta_tau) for r in rs)
                ax.text(0.98, 0.04,
                        f"Frontera ν > 0 fuera de escala: el peor caso de toda ruta\n"
                        f"deja al menos {holg:,.0f} ut de holgura hasta T_max "
                        f"({holg / T * 100:.1f} % del horizonte)".replace(",", " "),
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                        color=COLOR_NU)
            if self.delta_zeta is not None:
                ax.plot([0, xm], [0, self.delta_zeta * xm], color=COLOR_GRIS, lw=1.2, ls="--",
                        label=rf"cota $\Delta\tau=\Delta\zeta\,\bar{{\tau}}$ (Corolario 4.1, $\Delta\zeta$={self.delta_zeta:.3f})")
            ina = [r for r in rs if not r.activa]; act = [r for r in rs if r.activa]
            if ina:
                ax.scatter([r.tau_bar for r in ina], [r.delta_tau for r in ina], s=24,
                           facecolor="white", edgecolor=COLOR_GRIS, lw=1, label="ruta no activa")
            if act:
                ax.scatter([r.tau_bar for r in act], [r.delta_tau for r in act], s=36,
                           color=[COLOR_NU if r.nu > TOL else COLOR_MU for r in act],
                           edgecolor="white", lw=1.0, label=r"ruta activa (rojo si $\nu>0$)")
            ax.set_xlim(0, xm); ax.set_ylim(0, ym)
            ax.set_xlabel(r"$\bar{\tau}_r$  duración nominal (ut)")
            ax.set_ylabel(r"$\Delta\tau(r)$  desviación anclada (ut)")
            ax.legend(loc="upper left", fontsize=7.5, frameon=False)
            ax.grid(ls="--", alpha=0.3)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(rf"Exposición al horizonte $T_{{\max}}$ = {T:.0f} ut{suf}", fontsize=10.5)
            p = os.path.join(carpeta, "intuicionista_c_exposicion_horizonte.png")
            fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
            salidas['exposicion'] = p

        # (d) Por origen: grados ponderados por personas
        po = self.por_origen()
        if po:
            fig, ax = plt.subplots(figsize=(max(4.8, 1.1 * len(po) + 2.4), 3.8))
            xs = list(range(len(po)))
            mu = [d['μ ponderada'] for d in po]; pi = [d['π ponderada'] for d in po]
            nu = [d['ν ponderada'] for d in po]
            kw = dict(width=0.62, edgecolor="white", linewidth=1.2)
            ax.bar(xs, mu, color=COLOR_MU, label=r"$\mu$", **kw)
            ax.bar(xs, pi, bottom=mu, color=COLOR_PI, label=r"$\pi$", **kw)
            ax.bar(xs, nu, bottom=[a + b for a, b in zip(mu, pi)], color=COLOR_NU, label=r"$\nu$", **kw)
            lo = max(0.0, min(mu) - 0.05)
            ax.set_ylim(lo, 1.0)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{d['origen']}\n{d['rutas']} ruta{'s' if d['rutas'] != 1 else ''} · {d['personas']} p" for d in po],
                               fontsize=8)
            for x, d in zip(xs, po):
                ax.text(x, lo + 0.004, r"$\mu$=" + f"{d['μ ponderada']:.3f}", ha="center", va="bottom",
                        fontsize=7, color="white")
            ax.set_ylabel("Grado ponderado por personas")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=8.5)
            ax.grid(axis="y", ls="--", alpha=0.35); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"Caracterización por origen{suf}", fontsize=10.5, pad=24)
            p = os.path.join(carpeta, "intuicionista_d_por_origen.png")
            fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
            salidas['por_origen'] = p
        return salidas


# ════════════════════════════════════════════════════════════════════════════
# Atajo para la Interfaz
# ════════════════════════════════════════════════════════════════════════════
def analisis_intuicionista_completo(modelo_aro, carpeta: Optional[str] = None,
                                    etiqueta: str = "") -> CaracterizacionIntuicionista:
    """Calcula (§4.5), imprime el resumen y, si hay carpeta, exporta Excel + PNG."""
    ci = CaracterizacionIntuicionista.desde_modelo_aro(modelo_aro, etiqueta=etiqueta)
    ci.calcular()
    print("\n" + "═" * 80)
    print(ci.texto())
    print("═" * 80)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
        base = "Caracterizacion_Intuicionista" + (f"_{etiqueta}" if etiqueta else "")
        xl = ci.exportar_excel(os.path.join(carpeta, base + ".xlsx"))
        figs = ci.graficos(carpeta)
        with open(os.path.join(carpeta, base + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(ci.texto())
        ci.archivos = {'excel': xl, **figs}
        print(f"   📁 Excel y gráficos en: {carpeta}")
    return ci


if __name__ == "__main__":
    # Ejemplo Ilustrativo 4.3 de la tesis (T_max = 100)
    ci = CaracterizacionIntuicionista({'r1': 40, 'r2': 60, 'r3': 96},
                                      {'r1': 4, 'r2': 6, 'r3': 8}, 100,
                                      rutas_activas=['r1', 'r2', 'r3'], etiqueta="Ejemplo 4.3")
    ci.calcular()
    print(ci.texto())
