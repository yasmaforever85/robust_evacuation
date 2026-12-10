#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modulo V: Generador de Escenarios de Huracan - Interfaz Grafica v2.3
Compatible con GeneradorEscenariosHuracan.py v2.0

Pestanas:
  1. Analisis Historico (escenarios + coordenadas de impacto)
  2. Poblacion Expuesta (subgrafo regional G_H + demandas f_h_i^s, f_h_i^0)
  3. Cascada Temporal (convergencia bayesiana 72-12h)
  4. Analisis y Reportes (14 graficos + exportacion Excel 11 hojas)
  5. Tiempo Real NHC
  6. Catalogo
  7. Base de Datos

Novedad v2.3 (Seccion 3.3.6 de la tesis):
  - Integracion del Modulo de Estimacion de Exposicion Poblacional (MEEP)
  - Pestana 2 "Poblacion Expuesta" con subgrafo regional G_H y demandas
  - Grafico de cadena nominal -> escenarios -> poblacion
  - Exportacion de paquete (G_H, f^0, {f^s}) consumible por lab_virtual.py

Dependencias: PyQt6, numpy, scipy, matplotlib, openpyxl
Archivos requeridos en el mismo directorio:
  - GeneradorEscenariosHuracan.py    (motor)
  - MEEPModule.py                    (Algoritmo VI - MEEP)
  - cuba_municipios.csv              (168 municipios ONEI 2023)
Autor: Y. Fernandez-Fernandez - UPEC
Version: 2.3 - Mayo 2026
"""

import sys
import os
import json
import math
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QTabWidget, QGroupBox, QLabel, QComboBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QTextEdit, QProgressBar,
    QSplitter, QFrame, QHeaderView, QFileDialog, QMessageBox,
    QSizePolicy, QStatusBar, QScrollArea, QDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import (
    QFont, QColor, QPainter, QPen, QBrush,
    QAction, QPalette, QPixmap, QImage
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np

try:
    from GeneradorEscenariosHuracan import (
        HurricaneScenarioEngine, ScenarioSet, Scenario, CubaImpact,
        CubaRegion, HORIZONS, category_label, wind_to_category,
        haversine_km, min_distance_to_cuba, CUBA_PROVINCES, MLEngine,
        DatabaseManager, nearest_locality, CUBA_COASTLINE_POINTS
    )
    ENGINE_OK = True
except ImportError as e:
    ENGINE_OK = False
    ENGINE_ERROR = str(e)

# --- Modulo MEEP: Algoritmo VI de Seccion 3.3.6 ---
try:
    from MEEPModule import (
        cargar_municipios_csv, ejecutar_meep,
        Municipio, ScenarioMEEP, TrackPoint, WindRadii,
        H_SIZES, PI_H,
    )
    MEEP_OK = True
except ImportError as e:
    MEEP_OK = False
    MEEP_ERROR = str(e)

try:
    import openpyxl
    from openpyxl.styles import Font as XlFont, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    EXCEL_OK = True
except ImportError:
    EXCEL_OK = False

# =============================================================================
# COLORES
# =============================================================================

COLORS = {
    "bg": "#F0F4F8", "panel": "#FFFFFF", "primary": "#1A5276",
    "primary_light": "#2980B9", "accent": "#E74C3C", "success": "#27AE60",
    "warning": "#F39C12", "text": "#2C3E50", "text_light": "#7F8C8D",
    "border": "#BDC3C7",
}

CAT_COLORS = {
    -1: "#C0C0C0", 0: "#00CED1", 1: "#FFD700",
     2: "#FFA500",  3: "#FF4500",  4: "#FF0000", 5: "#8B008B",
}

HORIZON_COLORS = {72: "#3498DB", 48: "#2ECC71", 36: "#F1C40F", 24: "#E67E22", 12: "#E74C3C"}

STYLESHEET = """
QMainWindow { background-color: #F0F4F8; }
QGroupBox { font-weight: bold; border: 1px solid #BDC3C7; border-radius: 6px;
    margin-top: 12px; padding-top: 14px; background-color: white; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #1A5276; }
QPushButton { background-color: #1A5276; color: white; border: none;
    border-radius: 4px; padding: 8px 16px; font-weight: bold; min-height: 28px; }
QPushButton:hover { background-color: #2980B9; }
QPushButton:disabled { background-color: #BDC3C7; }
QPushButton#btnDanger { background-color: #E74C3C; }
QPushButton#btnSuccess { background-color: #27AE60; }
QPushButton#btnWarning { background-color: #F39C12; }
QComboBox, QSpinBox { border: 1px solid #BDC3C7; border-radius: 4px;
    padding: 4px 8px; min-height: 24px; background-color: white; }
QTableWidget { border: 1px solid #BDC3C7; border-radius: 4px;
    gridline-color: #ECF0F1; background-color: white; }
QHeaderView::section { background-color: #1A5276; color: white;
    padding: 6px; border: none; font-weight: bold; }
QTabBar::tab { background-color: #BDC3C7; color: #2C3E50;
    padding: 8px 20px; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }
QTabBar::tab:selected { background-color: #1A5276; color: white; }
QTextEdit { border: 1px solid #BDC3C7; border-radius: 4px;
    font-family: Consolas, monospace; font-size: 11px; background-color: #FAFAFA; }
QProgressBar { border: 1px solid #BDC3C7; border-radius: 4px;
    text-align: center; background-color: #ECF0F1; }
QProgressBar::chunk { background-color: #2980B9; border-radius: 3px; }
QLabel#statLabel { color: #2C3E50; font-size: 18px; font-weight: bold; }
"""

# =============================================================================
# UTILIDADES GRAFICAS
# =============================================================================

def fig_to_pixmap(fig, dpi=120):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = canvas.buffer_rgba()
    w, h = canvas.get_width_height()
    img = QImage(buf, w, h, QImage.Format.Format_RGBA8888)
    pix = QPixmap.fromImage(img)
    plt.close(fig)
    return pix

def pub_style(ax, title="", xlabel="", ylabel="", grid=True):
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1A5276", pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color="#2C3E50")
    ax.set_ylabel(ylabel, fontsize=9, color="#2C3E50")
    ax.tick_params(labelsize=8, colors="#555")
    if grid:
        ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# =============================================================================
# WIDGETS PERSONALIZADOS
# =============================================================================

class ProbabilityBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(40); self.setMaximumHeight(50)
        self._segments = []

    def set_data(self, scenarios):
        self._segments = []
        for s in scenarios:
            color = CAT_COLORS.get(s.category, "#1A5276")
            label = "w%d (%.1f%%)" % (s.id, s.probability * 100)
            self._segments.append((s.probability, color, label))
        self.update()

    def paintEvent(self, event):
        if not self._segments: return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width() - 4, self.height() - 8
        x = 2
        # First pass: draw colored segments
        positions = []
        for prob, color, label in self._segments:
            seg_w = max(2, int(w * prob))
            painter.setBrush(QBrush(QColor(color)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(int(x), 4, seg_w, h, 3, 3)
            positions.append((int(x), seg_w, color, label))
            x += seg_w + 1
        # Second pass: labels inside wide segments, above narrow ones
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        for sx, seg_w, color, label in positions:
            if seg_w > 50:
                painter.setPen(QPen(QColor("white")))
                painter.drawText(sx+4, 4, seg_w-8, h,
                                 Qt.AlignmentFlag.AlignVCenter, label)
            elif seg_w >= 2:
                # Draw label above the bar with a small tick line
                painter.setPen(QPen(QColor(color)))
                cx = sx + seg_w // 2
                painter.drawLine(cx, 4, cx, 2)
                fm = painter.fontMetrics()
                lw = fm.horizontalAdvance(label) + 4
                lh = fm.height()
                lx = max(0, min(cx - lw//2, self.width() - lw - 2))
                painter.setBrush(QBrush(QColor(255, 255, 255, 210)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(lx, 0, lw, lh, 2, 2)
                painter.setPen(QPen(QColor(color)))
                painter.drawText(lx+2, 0, lw-4, lh,
                                 Qt.AlignmentFlag.AlignVCenter, label)
        painter.end()


class ChartLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(380, 280)
        self.setStyleSheet("border: 1px solid #BDC3C7; border-radius: 4px; background: white;")

    def set_figure(self, fig, dpi=120):
        pixmap = fig_to_pixmap(fig, dpi)
        scaled = pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(scaled)

# =============================================================================
# HILO DE PROCESAMIENTO
# =============================================================================

class WorkerThread(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, engine, task, params):
        super().__init__()
        self.engine = engine; self.task = task; self.params = params

    def run(self):
        try:
            if self.task == "analyze":
                self.progress.emit("Buscando analogos...", 20)
                result = self.engine.analyze(**self.params)
                self.progress.emit("Listo", 100)
                self.finished.emit(result)

            elif self.task == "cascade":
                self.progress.emit("Generando cascada...", 10)
                result = self.engine.cascade(**self.params)
                self.progress.emit("Listo", 100)
                self.finished.emit(result)

            elif self.task == "full_analysis":
                name    = self.params["hurricane_name"]
                region  = self.params.get("region")
                n_sc    = self.params.get("n_scenarios", None)
                method  = self.params.get("method", "gmm")   # Tab 1 selected method
                horizon = self.params.get("horizon", 48)     # Tab 1 selected horizon

                self.progress.emit("Cascada temporal...", 15)
                cascade = self.engine.cascade(name, region=region, method=method,
                                              n_scenarios=n_sc)

                self.progress.emit("Comparando metodos...", 40)
                compare = {}
                for m in ["gmm", "kmeans"]:
                    compare[m] = self.engine.analyze(name, horizon=horizon,
                                                     region=region, method=m,
                                                     n_scenarios=n_sc)

                self.progress.emit("Seleccion optima k...", 60)
                target_impact = None
                for imp in self.engine.generator.impacts:
                    if imp.track.name.upper() == name.upper():
                        target_impact = imp; break

                analogs = self.engine.generator.find_analogs(name, n_analogs=18)
                af = np.array([a[0].feature_vector for a in analogs])
                k_sil, k_bic = {}, {}
                for k in range(2, min(8, len(af))):
                    lk, _, _ = MLEngine.kmeans(af, k)
                    k_sil[k] = MLEngine.silhouette_score(af, lk)
                    _, _, _, _, _, bk = MLEngine.gmm(af, k)
                    k_bic[k] = bk

                self.progress.emit("Detalles de analogos...", 80)
                analog_details = []
                for imp_a, sim in analogs:
                    analog_details.append({
                        "name": imp_a.track.name, "year": imp_a.track.year,
                        "category": imp_a.category_at_closest,
                        "wind_kt": imp_a.wind_at_closest,
                        "lat": round(imp_a.closest_point.lat, 2),
                        "lon": round(imp_a.closest_point.lon, 2),
                        "region": imp_a.region.value, "landfall": imp_a.landfall,
                        "distance_km": round(imp_a.closest_approach_km, 1),
                        "transit_h": round(imp_a.transit_hours, 1),
                        "bearing": round(imp_a.entry_bearing, 1),
                        "similarity": round(sim, 4),
                        "provinces": imp_a.provinces_affected,
                    })

                self.progress.emit("Tabla regional P(ω|R,τ)...", 90)
                reg_table = self.engine.regional_table(name)

                self.progress.emit("Listo", 100)
                self.finished.emit({
                    "type": "full_analysis", "cascade": cascade,
                    "compare": compare, "k_silhouettes": k_sil, "k_bics": k_bic,
                    "analog_details": analog_details, "target": target_impact,
                    "regional_table": reg_table, "ref_horizon": horizon,
                })

            elif self.task == "realtime":
                self.progress.emit("Consultando NHC...", 30)
                result = self.engine.check_active_threats()
                self.progress.emit("Listo", 100)
                self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

# =============================================================================
# GENERADOR DE GRAFICOS
# =============================================================================

class Charts:
    @staticmethod
    def prob_dist(ss):
        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=120)
        ids = ["$\\omega_{%d}$" % s.id for s in ss.scenarios]
        probs = [s.probability for s in ss.scenarios]
        colors = [CAT_COLORS.get(s.category, "#1A5276") for s in ss.scenarios]
        bars = ax.bar(ids, probs, color=colors, edgecolor="white", linewidth=0.8)
        for bar, p in zip(bars, probs):
            if p > 0.01:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                        "%.3f" % p, ha="center", va="bottom", fontsize=8, fontweight="bold")
        pub_style(ax, "Distribucion de Probabilidad", "Escenario", "P(omega)")
        ax.set_ylim(0, max(probs)*1.2 if probs else 1); fig.tight_layout()
        return fig

    @staticmethod
    def bayesian(cascade):
        fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        hlabels = ["%dh" % h for h in sh]
        if not sh: return fig
        # Only track scenario IDs that appear (P > 0) in at least 2 horizons.
        # This suppresses "ghost" scenarios that exist at one horizon only
        # (e.g. a cluster that is merged by the geographic filter at shorter
        # horizons), which would otherwise appear as flat P=0 lines and
        # confuse users who see fewer scenarios in Tab 1.
        from collections import Counter
        id_count = Counter(
            s.id
            for ss in cascade.values()
            for s in ss.scenarios
            if s.probability > 1e-10
        )
        scenario_ids = sorted(sid for sid, cnt in id_count.items() if cnt >= 2)
        lc = ["#E74C3C","#2980B9","#27AE60","#F39C12","#8B008B","#00CED1"]
        mk = ["o","s","^","D","v","P"]
        for idx, sid in enumerate(scenario_ids):
            probs = []
            for h in sh:
                p = 0.0
                for s in cascade[h].scenarios:
                    if s.id == sid: p = s.probability; break
                probs.append(p)
            c = lc[idx % len(lc)]; m = mk[idx % len(mk)]
            ax.plot(hlabels, probs, "-"+m, color=c, linewidth=2, markersize=7,
                    label="$\\omega_{%d}$" % sid)
        pub_style(ax, "Convergencia Bayesiana", "Horizonte", "P(omega|h)")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
        ax.set_ylim(-0.02, 1.05); fig.tight_layout()
        return fig

    @staticmethod
    def entropy(cascade):
        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        ents = []
        for h in sh:
            e = -sum(s.probability*math.log2(s.probability)
                     for s in cascade[h].scenarios if s.probability > 1e-15)
            ents.append(e)
        labels = ["%dh" % h for h in sh]
        colors = [HORIZON_COLORS.get(h, "#1A5276") for h in sh]
        ax.bar(labels, ents, color=colors, edgecolor="white")
        ax.plot(labels, ents, "k--o", markersize=5, linewidth=1.5, alpha=0.7)
        for i, e in enumerate(ents):
            ax.text(i, e+0.03, "%.3f" % e, ha="center", fontsize=8, fontweight="bold")
        pub_style(ax, "Entropia de Shannon H(Xi)", "Horizonte", "H (bits)")
        ax.set_ylim(0, max(ents)*1.25 if ents else 2); fig.tight_layout()
        return fig

    @staticmethod
    def sil_k(k_sil):
        fig, ax = plt.subplots(figsize=(4.5, 3.2), dpi=120)
        ks = sorted(k_sil.keys()); scores = [k_sil[k] for k in ks]
        ax.plot(ks, scores, "-o", color="#2980B9", linewidth=2, markersize=8)
        bk = max(k_sil, key=k_sil.get)
        ax.axvline(bk, color="#E74C3C", linestyle="--", alpha=0.7,
                   label="k*=%d (S=%.3f)" % (bk, k_sil[bk]))
        for k, s in zip(ks, scores):
            ax.text(k, s+0.01, "%.3f" % s, ha="center", fontsize=8)
        pub_style(ax, "Silhouette Score vs k", "k", "Silhouette")
        ax.legend(fontsize=9); ax.set_xticks(ks); fig.tight_layout()
        return fig

    @staticmethod
    def bic_k(k_bic):
        fig, ax = plt.subplots(figsize=(4.5, 3.2), dpi=120)
        ks = sorted(k_bic.keys()); bics = [k_bic[k] for k in ks]
        ax.plot(ks, bics, "-s", color="#8B008B", linewidth=2, markersize=8)
        bk = min(k_bic, key=k_bic.get)
        ax.axvline(bk, color="#27AE60", linestyle="--", alpha=0.7,
                   label="k*=%d (BIC=%.1f)" % (bk, k_bic[bk]))
        pub_style(ax, "BIC vs k (GMM)", "k", "BIC")
        ax.legend(fontsize=9); ax.set_xticks(ks); fig.tight_layout()
        return fig

    @staticmethod
    def method_cmp(compare, horizon=48):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), dpi=120)
        for idx, (method, ss) in enumerate(compare.items()):
            ax = axes[idx]
            ids = ["$\\omega_{%d}$" % s.id for s in ss.scenarios]
            probs = [s.probability for s in ss.scenarios]
            colors = [CAT_COLORS.get(s.category, "#1A5276") for s in ss.scenarios]
            ax.bar(ids, probs, color=colors, edgecolor="white")
            ml = "GMM (EM)" if method == "gmm" else "K-Means++"
            t = "%s (S=%.3f)" % (ml, ss.silhouette_score)
            if ss.bic is not None: t += " BIC=%.1f" % ss.bic
            pub_style(ax, t, "Escenario", "P(omega)")
            ax.set_ylim(0, max(probs)*1.25 if probs else 1)
        fig.suptitle("Comparacion de Metodos (%dh)" % horizon, fontsize=11,
                     fontweight="bold", color="#1A5276", y=1.02)
        fig.tight_layout(); return fig

    @staticmethod
    def cat_heat(cascade):
        fig, ax = plt.subplots(figsize=(5.5, 3.5), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        all_cats = sorted(set(s.category for ss in cascade.values() for s in ss.scenarios))
        if not all_cats or not sh: return fig
        matrix = np.zeros((len(all_cats), len(sh)))
        for j, h in enumerate(sh):
            for s in cascade[h].scenarios:
                i = all_cats.index(s.category)
                matrix[i, j] += s.probability
        im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")
        ax.set_xticks(range(len(sh))); ax.set_xticklabels(["%dh" % h for h in sh])
        ax.set_yticks(range(len(all_cats)))
        ax.set_yticklabels([category_label(c) for c in all_cats])
        for i in range(len(all_cats)):
            for j in range(len(sh)):
                v = matrix[i,j]
                if v > 0.001:
                    tc = "white" if v > 0.5 else "black"
                    ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=8,
                            color=tc, fontweight="bold")
        fig.colorbar(im, ax=ax, label="P(cat|h)", shrink=0.8)
        pub_style(ax, "Probabilidad por Categoria y Horizonte", "Horizonte",
                  "Categoria", grid=False)
        fig.tight_layout(); return fig

    @staticmethod
    def demand(cascade):
        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        wds = []
        ranges = []
        for h in sh:
            ss = cascade[h]
            wd = sum(s.probability*s.demand_factor for s in ss.scenarios)
            wds.append(wd)
            ds = [s.demand_factor for s in ss.scenarios]
            ranges.append((min(ds), max(ds)))
        labels = ["%dh" % h for h in sh]
        colors = [HORIZON_COLORS.get(h, "#1A5276") for h in sh]
        ax.bar(labels, wds, color=colors, edgecolor="white", alpha=0.8)
        lows = [wd - r[0] for wd, r in zip(wds, ranges)]
        highs = [r[1] - wd for wd, r in zip(wds, ranges)]
        ax.errorbar(labels, wds, yerr=[lows, highs], fmt="none",
                    ecolor="black", capsize=4, linewidth=1.5)
        for i, wd in enumerate(wds):
            ax.text(i, wd+0.02, "%.3f" % wd, ha="center", fontsize=8, fontweight="bold")
        pub_style(ax, "Factor Demanda Ponderado E[D_omega]", "Horizonte", "E[D]")
        fig.tight_layout(); return fig

    @staticmethod
    def impact_map(ss, cuba_coast=None):
        """Scatter map of scenario impact points with Cuba outline."""
        fig, ax = plt.subplots(figsize=(6, 3.8), dpi=120)
        # Draw Cuba coastline approximation
        if cuba_coast:
            # Split into north and south coast
            nc = [(lat, lon) for lat, lon in cuba_coast if lat > 21.3 or lon > -83]
            sc = [(lat, lon) for lat, lon in cuba_coast if lat <= 21.3 or lon <= -83]
            nc.sort(key=lambda p: p[1])
            sc.sort(key=lambda p: p[1])
            if nc:
                ax.plot([p[1] for p in nc], [p[0] for p in nc],
                        '-', color='#A0A0A0', linewidth=1.5, alpha=0.5)
            if sc:
                ax.plot([p[1] for p in sc], [p[0] for p in sc],
                        '-', color='#A0A0A0', linewidth=1.5, alpha=0.5)
            # Fill between to shade Cuba
            all_pts = sorted(cuba_coast, key=lambda p: p[1])
            ax.fill([p[1] for p in all_pts], [p[0] for p in all_pts],
                    alpha=0.08, color='#2C3E50')

        for s in ss.scenarios:
            if s.impact_lat == 0 and s.impact_lon == 0:
                continue
            size = max(80, s.probability * 2000)
            color = CAT_COLORS.get(s.category, "#1A5276")
            ax.scatter(s.impact_lon, s.impact_lat, s=size, c=color,
                       edgecolors='black', linewidth=0.8, alpha=0.85, zorder=5)
            label_txt = "$\\omega_{%d}$\n%s\n%.1f%%" % (
                s.id, s.impact_location, s.probability * 100)
            ax.annotate(label_txt, (s.impact_lon, s.impact_lat),
                        textcoords="offset points", xytext=(12, 8),
                        fontsize=7, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5))

        pub_style(ax, "Puntos de Impacto Probables por Escenario (%dh)" % ss.horizon_hours,
                  "Longitud", "Latitud", grid=True)
        ax.set_xlim(-86, -73.5); ax.set_ylim(19.5, 24)
        ax.set_aspect('auto')
        fig.tight_layout(); return fig

    @staticmethod
    def impact_cascade(cascade, cuba_coast=None):
        """Impact location evolution across horizons for most probable scenario."""
        fig, ax = plt.subplots(figsize=(6, 3.8), dpi=120)
        if cuba_coast:
            all_pts = sorted(cuba_coast, key=lambda p: p[1])
            ax.fill([p[1] for p in all_pts], [p[0] for p in all_pts],
                    alpha=0.08, color='#2C3E50')
            nc = sorted(cuba_coast, key=lambda p: p[1])
            ax.plot([p[1] for p in nc], [p[0] for p in nc],
                    '-', color='#A0A0A0', linewidth=1, alpha=0.4)

        sh = sorted(cascade.keys(), reverse=True)
        for h in sh:
            ss = cascade[h]
            if not ss.scenarios:
                continue   # region unreachable at this horizon — skip
            best = max(ss.scenarios, key=lambda s: s.probability)
            if best.impact_lat == 0: continue
            color = HORIZON_COLORS.get(h, "#1A5276")
            size = max(60, best.probability * 800)
            ax.scatter(best.impact_lon, best.impact_lat, s=size, c=color,
                       edgecolors='black', linewidth=0.8, alpha=0.85, zorder=5)
            ax.annotate("%dh\n%s\nP=%.2f" % (h, best.impact_location, best.probability),
                        (best.impact_lon, best.impact_lat),
                        textcoords="offset points", xytext=(10, 6),
                        fontsize=7, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))

        pub_style(ax, "Evolucion del Punto de Impacto Mas Probable",
                  "Longitud", "Latitud", grid=True)
        ax.set_xlim(-86, -73.5); ax.set_ylim(19.5, 24)
        fig.tight_layout(); return fig

    # ─── NUEVOS GRAFICOS (solo dependientes de características del huracán) ───

    @staticmethod
    def radar_escenarios(ss):
        """Radar/spider comparando escenarios en 5 dimensiones normalizadas."""
        scenarios = ss.scenarios
        if not scenarios or len(scenarios) < 2:
            fig, ax = plt.subplots(figsize=(5, 4), dpi=120)
            ax.text(0.5, 0.5, "Requiere ≥ 2 escenarios", ha="center", va="center")
            return fig

        dims = ["Categoría", "Viento", "Demanda\nη", "Latitud", "Tránsito"]
        n_dims = len(dims)
        angles = np.linspace(0, 2*np.pi, n_dims, endpoint=False).tolist()
        angles += angles[:1]  # cerrar polígono

        fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120,
                               subplot_kw=dict(polar=True))
        lc = ["#E74C3C", "#2980B9", "#27AE60", "#F39C12", "#8B008B", "#00CED1"]

        for idx, s in enumerate(scenarios):
            # Skip scenarios so small they're invisible on radar (< 0.1%)
            if s.probability < 0.001 and idx > 0:
                continue
            p = s.parameters
            vals = [
                s.category / 5.0,
                min(s.max_wind_kt / 185.0, 1.0),
                min(s.demand_factor / 1.5, 1.0),
                min((s.impact_lat - 19.5) / 4.0, 1.0) if s.impact_lat > 0 else 0,
                min(float(p.get("avg_transit_h", 24)) / 48.0, 1.0),
            ]
            vals += vals[:1]
            c = lc[idx % len(lc)]
            ax.fill(angles, vals, alpha=0.15, color=c)
            # Adaptive P precision: show enough decimals to distinguish from 0
            if s.probability >= 0.01:
                p_fmt = "%.2f" % s.probability
            elif s.probability >= 0.001:
                p_fmt = "%.3f" % s.probability
            else:
                p_fmt = "%.4f" % s.probability
            ax.plot(angles, vals, "-o", color=c, linewidth=2, markersize=5,
                    label="$\\omega_{%d}$ P=%s" % (s.id, p_fmt))

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dims, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0.25, 0.50, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7, color="gray")
        ax.set_title("Perfil Multidimensional de Escenarios (%dh)" % ss.horizon_hours,
                     fontsize=10, fontweight="bold", color="#1A5276", pad=15)
        ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.35, 1.1))
        fig.tight_layout()
        return fig

    @staticmethod
    def convergencia_pdom(cascade):
        """p*(τ) dominante y escenarios activos a lo largo de horizontes."""
        fig, ax1 = plt.subplots(figsize=(5.5, 3.8), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        if not sh:
            return fig

        p_doms = []
        n_active = []
        for h in sh:
            probs = [s.probability for s in cascade[h].scenarios]
            p_doms.append(max(probs))
            n_active.append(sum(1 for p in probs if p > 0.01))

        labels = ["%dh" % h for h in sh]
        x = range(len(sh))

        # Eje primario: p*
        color1 = "#E74C3C"
        ax1.plot(x, p_doms, "-s", color=color1, linewidth=2.5, markersize=8,
                 label="$P(\\omega^*|\\tau)$", zorder=5)
        ax1.fill_between(x, 0, p_doms, alpha=0.12, color=color1)
        for i, p in enumerate(p_doms):
            ax1.text(i, p + 0.03, "%.3f" % p, ha="center", fontsize=8,
                     fontweight="bold", color=color1)
        ax1.set_xlabel("Horizonte de Pronóstico")
        ax1.set_ylabel("$P(\\omega^*|\\tau)$", color=color1)
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_ylim(0, 1.15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)

        # Eje secundario: escenarios activos
        ax2 = ax1.twinx()
        color2 = "#2980B9"
        ax2.bar(x, n_active, alpha=0.3, color=color2, width=0.4, label="Activos (P>0.01)")
        ax2.set_ylabel("Escenarios Activos", color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)
        ax2.set_ylim(0, max(n_active) + 2)

        pub_style(ax1, "Convergencia Probabilidad Dominante",
                  "Horizonte de Pronóstico", "")
        lines1, lab1 = ax1.get_legend_handles_labels()
        lines2, lab2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, lab1 + lab2, fontsize=8, loc="center right")
        fig.tight_layout()
        return fig

    @staticmethod
    def perfil_viento(cascade):
        """Velocidad de viento por escenario a lo largo de horizontes."""
        fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=120)
        sh = sorted(cascade.keys(), reverse=True)
        if not sh:
            return fig

        # Obtener IDs de escenarios del primer horizonte
        first = cascade[sh[0]]
        scenario_ids = sorted(s.id for s in first.scenarios)
        lc = ["#E74C3C", "#2980B9", "#27AE60", "#F39C12", "#8B008B", "#00CED1"]
        mk = ["o", "s", "^", "D", "v", "P"]

        labels = ["%dh" % h for h in sh]
        for idx, sid in enumerate(scenario_ids):
            winds = []
            for h in sh:
                w = 0
                for s in cascade[h].scenarios:
                    if s.id == sid:
                        w = s.max_wind_kt; break
                winds.append(w)
            c = lc[idx % len(lc)]; m = mk[idx % len(mk)]
            ax.plot(labels, winds, "-" + m, color=c, linewidth=2, markersize=7,
                    label="$\\omega_{%d}$ (%d kt)" % (sid, winds[-1] if winds else 0))

        # Umbrales de categoría
        for cat, kt, clr in [(1, 64, "#3498DB"), (3, 96, "#F1C40F"), (5, 137, "#E74C3C")]:
            ax.axhline(y=kt, color=clr, linestyle=":", alpha=0.5, linewidth=1)
            ax.text(len(sh) - 0.5, kt + 2, "Cat%d" % cat, fontsize=7, color=clr, alpha=0.7)

        pub_style(ax, "Perfil de Viento por Escenario",
                  "Horizonte", "Viento Máximo (kt)")
        ax.legend(fontsize=7, loc="best", framealpha=0.9)
        fig.tight_layout()
        return fig

    @staticmethod
    def analogos_mapa(analog_details, target=None, cuba_coast=None):
        """Dispersión geográfica de análogos históricos."""
        fig, ax = plt.subplots(figsize=(6, 3.8), dpi=120)

        # Dibujar contorno Cuba
        if cuba_coast:
            nc = [(lat, lon) for lat, lon in cuba_coast if lat > 21.3 or lon > -83]
            sc = [(lat, lon) for lat, lon in cuba_coast if lat <= 21.3 or lon <= -83]
            nc.sort(key=lambda p: p[1]); sc.sort(key=lambda p: p[1])
            if nc:
                ax.plot([p[1] for p in nc], [p[0] for p in nc],
                        "-", color="#A0A0A0", linewidth=1.5, alpha=0.5)
            if sc:
                ax.plot([p[1] for p in sc], [p[0] for p in sc],
                        "-", color="#A0A0A0", linewidth=1.5, alpha=0.5)
            all_pts = sorted(cuba_coast, key=lambda p: p[1])
            ax.fill([p[1] for p in all_pts], [p[0] for p in all_pts],
                    alpha=0.08, color="#2C3E50")

        cat_colors = {1: "#3498DB", 2: "#2ECC71", 3: "#F1C40F",
                      4: "#E67E22", 5: "#E74C3C"}

        if analog_details:
            for a in analog_details:
                cat = a.get("category", 1)
                sim = a.get("similarity", 0.5)
                size = max(30, sim * 200)
                c = cat_colors.get(cat, "#1A5276")
                ax.scatter(a["lon"], a["lat"], s=size, c=c, alpha=0.7,
                           edgecolors="black", linewidth=0.5, zorder=4)
                if sim > 0.7:
                    ax.annotate(a["name"][:8], (a["lon"], a["lat"]),
                                textcoords="offset points", xytext=(6, 4),
                                fontsize=6, alpha=0.8)

        if target:
            ax.plot(target.closest_point.lon, target.closest_point.lat,
                    "*", color="red", markersize=14,
                    markeredgecolor="black", markeredgewidth=0.8,
                    zorder=10, label="Objetivo")

        # Leyenda de categorías
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=cat_colors.get(c, "#999"),
                          markeredgecolor="black", markersize=7,
                          label="Cat %d" % c) for c in sorted(cat_colors.keys())]
        if target:
            handles.append(Line2D([0], [0], marker="*", color="w",
                                  markerfacecolor="red", markeredgecolor="black",
                                  markersize=10, label="Objetivo"))
        ax.legend(handles=handles, fontsize=7, loc="lower left", framealpha=0.9)

        pub_style(ax, "Dispersión Geográfica de Análogos Históricos",
                  "Longitud", "Latitud", grid=True)
        ax.set_xlim(-86, -73.5); ax.set_ylim(19.5, 24)
        ax.set_aspect("auto")
        fig.tight_layout()
        return fig

    @staticmethod
    def regional_conditioning(reg_table):
        """
        Mapa de calor P(ω*|R,τ) — convergencia regional del cono de pronóstico.

        Shows how the dominant scenario probability evolves across regions
        and horizons, revealing the geographic cone narrowing effect.
        """
        if not reg_table:
            fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
            ax.text(0.5, 0.5, "Sin datos regionales", ha="center", va="center")
            return fig

        regions = reg_table["regions"]     # ["Occidente","Centro","Oriente"]
        horizons = reg_table["horizons"]   # [72,48,36,24,12]
        impact_reg = reg_table.get("impact_region", "")

        # Build matrix: rows=regions, cols=horizons
        # Upper panel: p* dominant
        # Lower panel: entropy H
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5), dpi=120,
                                         gridspec_kw={"height_ratios": [1, 1]})

        # --- Panel 1: p* heatmap ---
        p_matrix = np.zeros((len(regions), len(horizons)))
        for i, r in enumerate(regions):
            for j, h in enumerate(horizons):
                p_matrix[i, j] = reg_table["p_dominant"][r][h]

        im1 = ax1.imshow(p_matrix, aspect="auto", cmap="YlOrRd",
                          vmin=0.2, vmax=1.0)
        ax1.set_xticks(range(len(horizons)))
        ax1.set_xticklabels(["%dh" % h for h in horizons], fontsize=9)
        ax1.set_yticks(range(len(regions)))
        ylabels = []
        for r in regions:
            lbl = r
            if r == impact_reg:
                lbl += " ◄"
            ylabels.append(lbl)
        ax1.set_yticklabels(ylabels, fontsize=9)

        # Annotate cells
        for i in range(len(regions)):
            for j in range(len(horizons)):
                v = p_matrix[i, j]
                color = "white" if v > 0.7 else "black"
                ax1.text(j, i, "%.3f" % v, ha="center", va="center",
                         fontsize=8, fontweight="bold", color=color)

        ax1.set_title("$P(\\omega^*|R,\\tau)$ — Prob. Dominante por Región",
                       fontsize=10, fontweight="bold", color="#1A5276", pad=8)
        fig.colorbar(im1, ax=ax1, shrink=0.8, label="$P(\\omega^*)$")

        # --- Panel 2: Entropy heatmap ---
        h_matrix = np.zeros((len(regions), len(horizons)))
        for i, r in enumerate(regions):
            for j, h in enumerate(horizons):
                h_matrix[i, j] = reg_table["entropy"][r][h]

        im2 = ax2.imshow(h_matrix, aspect="auto", cmap="YlGnBu",
                          vmin=0, vmax=2.5)
        ax2.set_xticks(range(len(horizons)))
        ax2.set_xticklabels(["%dh" % h for h in horizons], fontsize=9)
        ax2.set_yticks(range(len(regions)))
        ax2.set_yticklabels(ylabels, fontsize=9)

        for i in range(len(regions)):
            for j in range(len(horizons)):
                v = h_matrix[i, j]
                color = "white" if v > 1.5 else "black"
                ax2.text(j, i, "%.2f" % v, ha="center", va="center",
                         fontsize=8, fontweight="bold", color=color)

        ax2.set_title("$H(\\omega|R,\\tau)$ — Entropía (bits) por Región",
                       fontsize=10, fontweight="bold", color="#1A5276", pad=8)
        ax2.set_xlabel("Horizonte de Pronóstico", fontsize=9)
        fig.colorbar(im2, ax=ax2, shrink=0.8, label="H (bits)")

        fig.tight_layout()
        return fig


# =============================================================================
# MEEP — Modulo de Estimacion de Exposicion Poblacional (Seccion 3.3.6)
# =============================================================================

import os as _os_meep
import csv as _csv_meep
import json as _json_meep

def _meep_ruta_csv():
    """Localiza cuba_municipios.csv en el directorio del modulo o el CWD."""
    here = _os_meep.path.dirname(_os_meep.path.abspath(__file__))
    cand = [
        _os_meep.path.join(here, "cuba_municipios.csv"),
        _os_meep.path.join(_os_meep.getcwd(), "cuba_municipios.csv"),
        "cuba_municipios.csv",
    ]
    for p in cand:
        if _os_meep.path.exists(p):
            return p
    return None


def _meep_construir_trayectoria(scenario, n_puntos=5):
    """
    Reconstruye la trayectoria del centroide xi_bar^s a partir del Scenario
    del motor. Usa impact_lat/impact_lon como punto de máxima aproximación y
    genera 5 puntos cada 3h.

    La región del escenario se usa para acotar el footprint: el radio R34 se
    calibra con valores empíricos HURDAT2 por intensidad (más conservadores
    que el modelo paramétrico genérico), y se aplica un buffer_lon que evita
    que el footprint de un escenario regional se desborde hacia otras regiones.
    Esto garantiza que la Tabla de la pestaña 2 refleje únicamente los
    municipios del subgrafo regional que cada escenario realmente amenaza.
    """
    if not MEEP_OK:
        return []
    impact_lat = float(getattr(scenario, "impact_lat", 0.0))
    impact_lon = float(getattr(scenario, "impact_lon", 0.0))
    wind_kt    = float(getattr(scenario, "max_wind_kt", 65.0))

    bearing    = float(getattr(scenario, "bearing_deg", 315.0))
    speed_kts  = float(getattr(scenario, "translation_speed_kt", 10.0))
    if speed_kts <= 0:
        speed_kts = 10.0

    # Radios R34 empíricos HURDAT2 por intensidad (percentil 60 Cuba 2000-2022)
    # Más conservadores que Powell-Reinhold genérico; evitan desbordamiento regional
    if wind_kt < 50:
        R34 = 65.0
    elif wind_kt < 65:
        R34 = 90.0
    elif wind_kt < 83:   # Cat 1
        R34 = 110.0
    elif wind_kt < 96:   # Cat 2
        R34 = 130.0
    elif wind_kt < 113:  # Cat 3
        R34 = 150.0
    elif wind_kt < 137:  # Cat 4
        R34 = 170.0
    else:                # Cat 5
        R34 = 190.0

    R64 = 0.0
    if wind_kt >= 64:
        R64 = max(35.0, 0.45 * wind_kt)

    radii_imp = WindRadii(
        R34_NE=R34,        R34_SE=R34,
        R34_SW=R34 * 0.70, R34_NW=R34 * 0.70,
        R64_NE=R64,        R64_SE=R64,
        R64_SW=R64 * 0.65, R64_NW=R64 * 0.65,
    )
    radii_lat = WindRadii(
        R34_NE=R34 * 0.60, R34_SE=R34 * 0.60,
        R34_SW=R34 * 0.40, R34_NW=R34 * 0.40,
    )

    bearing_rad  = math.radians(bearing)
    speed_deg_h  = (speed_kts * 1.852) / 111.0
    half = n_puntos // 2
    track = []
    for i in range(-half, half + 1):
        dt_h  = i * 3.0
        dlat  = -math.cos(bearing_rad) * speed_deg_h * dt_h
        dlon  = (-math.sin(bearing_rad) * speed_deg_h * dt_h
                 / max(0.3, math.cos(math.radians(impact_lat))))
        radii_pt = radii_imp if i == 0 else radii_lat
        track.append(TrackPoint(
            t_offset_h=float(dt_h),
            latitud=impact_lat + dlat,
            longitud=impact_lon + dlon,
            viento_kt=wind_kt * max(0.7, 1.0 - 0.08 * abs(i)),
            radii=radii_pt,
        ))
    return track


def _meep_adaptar_scenarioset(scenarioset):
    """ScenarioSet del motor MGEA -> lista de ScenarioMEEP para el Algoritmo VI."""
    if not MEEP_OK:
        return []
    # Ventanas lon por región (con buffer de 1.5° absorbido en MEEPModule)
    REGION_LON = {
        "Occidente": (-85.0, -81.5),
        "Centro":    (-81.5, -77.0),
        "Oriente":   (-77.0, -74.0),
    }
    out = []
    for sc in scenarioset.scenarios:
        track = _meep_construir_trayectoria(sc)
        region_str = getattr(sc.region, "value", str(getattr(sc, "region", "")))
        lon_range = REGION_LON.get(region_str, None)
        out.append(ScenarioMEEP(
            scenario_id="w%d" % int(sc.id),
            probabilidad=float(sc.probability),
            eta_s=float(getattr(sc, "demand_factor", 1.0)),
            trayectoria=track,
            region_lon_range=lon_range,
        ))
    return out


class MEEPRunner:
    """Cachea el resultado del Algoritmo VI tras ejecutar sobre un ScenarioSet."""
    def __init__(self):
        self.municipios_cuba = None
        self.resultado = None
        self.csv_path = _meep_ruta_csv()
        self.error_msg = None
        if MEEP_OK and self.csv_path:
            try:
                self.municipios_cuba = cargar_municipios_csv(self.csv_path)
            except Exception as e:
                self.error_msg = str(e)
                self.municipios_cuba = None

    @property
    def disponible(self):
        return MEEP_OK and self.municipios_cuba is not None

    def ejecutar(self, scenarioset):
        if not self.disponible:
            return None
        try:
            escenarios = _meep_adaptar_scenarioset(scenarioset)
            self.resultado = ejecutar_meep(self.municipios_cuba, escenarios)
            return self.resultado
        except Exception as e:
            self.error_msg = str(e)
            self.resultado = None
            return None


class ChartsMEEP:
    """Grafico de la cadena nominal -> escenarios -> poblacion (Sec 3.3.6)."""

    @staticmethod
    def cadena_nominal_escenarios(resultado, scenarioset):
        fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=120)
        # Solo municipios afectados por escenarios de pestaña 1
        sids_tab1 = {"w%d" % int(s.id) for s in scenarioset.scenarios}
        afect = resultado.subgrafo.afectados_por_escenario
        municipios = [
            m.municipio_id for m in resultado.subgrafo.municipios_origen
            if any(m.municipio_id in afect.get(sid, []) for sid in sids_tab1)
        ]
        if not municipios:
            ax.text(0.5, 0.5, "Sin municipios en el subgrafo G_H",
                    ha="center", va="center", transform=ax.transAxes)
            return fig

        # ── Datos: nominal + escenarios ────────────────────────────────
        nominal_por_h = {h: 0 for h in H_SIZES}
        for h in H_SIZES:
            for i in municipios:
                nominal_por_h[h] += resultado.demanda_nominal.get((h, i), 0)

        scs_ord = sorted(scenarioset.scenarios, key=lambda s: -s.probability)
        labels = ["NOMINAL\n(η=1)"]
        vals_h = {h: [nominal_por_h[h]] for h in H_SIZES}
        probs_lbl = ["línea base\nhistórica real"]

        for sc in scs_ord:
            sid = "w%d" % int(sc.id)
            labels.append("$\\omega_{%d}$" % sc.id)
            probs_lbl.append("P=%.2f" % sc.probability)
            for h in H_SIZES:
                tot = sum(resultado.demanda_estocastica.get((sid, h, i), 0) for i in municipios)
                vals_h[h].append(tot)

        # ── Guarda defensiva: longitudes consistentes ──────────────────
        n_bars = len(labels)
        for h in H_SIZES:
            if len(vals_h[h]) != n_bars:
                # rellenar con ceros si algún escenario quedó incompleto
                vals_h[h] = (vals_h[h] + [0] * n_bars)[:n_bars]
        if len(probs_lbl) != n_bars:
            probs_lbl = (probs_lbl + [""] * n_bars)[:n_bars]

        # ── Barras apiladas ────────────────────────────────────────────
        x = np.arange(n_bars)
        bottoms = np.zeros(n_bars)
        cmap = ["#1A5276", "#2980B9", "#27AE60", "#F39C12", "#E74C3C"]
        for idx, h in enumerate(H_SIZES):
            v = np.array(vals_h[h], dtype=float)
            ax.bar(x, v, bottom=bottoms, color=cmap[idx % len(cmap)],
                   edgecolor="white", linewidth=0.6, label="h=%d" % h)
            bottoms += v

        # ── Resaltado de barra NOMINAL ─────────────────────────────────
        if bottoms[0] > 0:
            ax.bar([0], [bottoms[0]], color="none",
                   edgecolor=COLORS["accent"], linewidth=2.5, linestyle="--")

        # ── Etiquetas con escala segura (max>0) ────────────────────────
        bot_max = float(bottoms.max()) if bottoms.size else 0.0
        if bot_max <= 0:
            bot_max = 1.0  # evita división por cero / NaN en escalado
        for i in range(n_bars):
            ax.text(i, bottoms[i] + bot_max * 0.02,
                    "%s fam" % f"{int(bottoms[i]):,}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
            prob = probs_lbl[i] if i < len(probs_lbl) else ""
            if prob:
                ax.text(i, -bot_max * 0.04, prob, ha="center", va="top",
                        fontsize=7, color=COLORS["primary_light"])

        ax.set_xticks(x); ax.set_xticklabels(labels)
        pub_style(ax, "Demanda Familiar: Nominal vs. Escenarios", "",
                  "Familias por evacuar (apiladas por tamano h)")
        ax.legend(fontsize=7, ncol=5, loc="upper right", framealpha=0.9)
        # Ajuste de límites para acomodar etiquetas inferiores y superiores
        ax.set_ylim(-bot_max * 0.10, bot_max * 1.15)

        n_muni_tab1 = len(municipios)
        n_muni_gh = resultado.metadatos["n_municipios_subgrafo"]
        pob_tab1 = sum(
            m.poblacion for m in resultado.subgrafo.municipios_origen
            if m.municipio_id in municipios
        )
        ax.text(0.02, 0.98,
                "Municipios pestaña 1: %d / %d en G_H | Pob. expuesta: %s hab." %
                (n_muni_tab1, n_muni_gh, f"{pob_tab1:,}"),
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.4", fc="white",
                          ec=COLORS["primary"], alpha=0.9))
        fig.tight_layout()
        return fig

    @staticmethod
    def heatmap_provincia_escenario(resultado, scenarioset):
        """
        Heatmap provincia × escenario: población afectada.
        Columna NOMINAL = suma total por provincia (η=1).
        Columnas w_k = población de municipios afectados en ese escenario.
        """
        sids_tab1 = ["w%d" % int(s.id) for s in scenarioset.scenarios]
        afect = resultado.subgrafo.afectados_por_escenario
        muni_map = {m.municipio_id: m for m in resultado.subgrafo.municipios_origen}

        # Filtrar solo municipios de pestaña 1
        sids_set = set(sids_tab1)
        muni_tab1 = [
            m for m in resultado.subgrafo.municipios_origen
            if any(m.municipio_id in afect.get(sid, []) for sid in sids_set)
        ]

        # Provincias ordenadas por población total descendente
        prov_pob = {}
        for m in muni_tab1:
            prov_pob[m.provincia] = prov_pob.get(m.provincia, 0) + m.poblacion
        provincias = sorted(prov_pob, key=lambda p: -prov_pob[p])

        if not provincias:
            fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=110)
            ax.text(0.5, 0.5, "Sin datos de provincia", ha="center", va="center")
            return fig

        # Columna NOMINAL: toda la población del municipio en el subgrafo
        col_labels = ["NOM"] + sids_tab1
        probs_sc = {"w%d" % int(s.id): s.probability for s in scenarioset.scenarios}

        # Matriz filas=provincias, cols=escenarios (+nominal)
        mat = np.zeros((len(provincias), len(col_labels)))
        for pi, prov in enumerate(provincias):
            munis_prov = [m for m in muni_tab1 if m.provincia == prov]
            # Nominal
            mat[pi, 0] = sum(m.poblacion for m in munis_prov)
            # Por escenario
            for ci, sid in enumerate(sids_tab1, 1):
                afect_s = set(afect.get(sid, []))
                mat[pi, ci] = sum(m.poblacion for m in munis_prov if m.municipio_id in afect_s)

        # Figura
        n_prov = len(provincias)
        n_cols = len(col_labels)
        fig_h = max(3.0, 0.45 * n_prov + 1.2)
        fig, ax = plt.subplots(figsize=(7.0, fig_h), dpi=110)

        # Colormap: verde institucional → blanco para 0
        from matplotlib.colors import LinearSegmentedColormap
        cmap_meep = LinearSegmentedColormap.from_list(
            "meep", ["#FFFFFF", "#AED6F1", "#1A5C38"], N=256
        )
        # Normalizar por fila para comparar internamente
        mat_norm = mat.copy()
        row_max = mat.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1
        mat_norm = mat / row_max

        im = ax.imshow(mat_norm, aspect="auto", cmap=cmap_meep,
                       vmin=0, vmax=1, interpolation="nearest")

        # Etiquetas de celda
        for pi in range(n_prov):
            for ci in range(n_cols):
                val = mat[pi, ci]
                if val == 0:
                    txt = "—"
                    color = "#AAAAAA"
                elif val >= 1_000_000:
                    txt = "%.1fM" % (val / 1_000_000)
                    color = "white" if mat_norm[pi, ci] > 0.55 else "#1A3D2B"
                elif val >= 1_000:
                    txt = "%.0fk" % (val / 1_000)
                    color = "white" if mat_norm[pi, ci] > 0.55 else "#1A3D2B"
                else:
                    txt = "%d" % val
                    color = "white" if mat_norm[pi, ci] > 0.55 else "#1A3D2B"
                ax.text(ci, pi, txt, ha="center", va="center",
                        fontsize=7.5, fontweight="bold", color=color)

        # Ejes
        prov_labels = [p if len(p) <= 14 else p[:13] + "." for p in provincias]
        ax.set_yticks(range(n_prov)); ax.set_yticklabels(prov_labels, fontsize=8)
        col_hdrs = ["Nominal\n(η=1)"]
        for sid in sids_tab1:
            p = probs_sc.get(sid, 0)
            col_hdrs.append("%s\nP=%.2f" % (sid, p))
        ax.set_xticks(range(n_cols)); ax.set_xticklabels(col_hdrs, fontsize=7.5)
        ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("top")
        ax.axvline(0.5, color="#C8A84B", linewidth=2.0, linestyle="--")
        ax.set_title("Población expuesta por provincia y escenario (hab.)",
                     fontsize=9, fontweight="bold", color="#1A3D2B", pad=18)

        # ── Leyenda térmica (colorbar) ─────────────────────────────────
        import matplotlib.patches as mpatches
        from matplotlib.colorbar import ColorbarBase
        from matplotlib.colors import Normalize
        # Colorbar lateral
        cax = fig.add_axes([0.91, 0.15, 0.025, 0.65])
        cb = ColorbarBase(cax, cmap=cmap_meep,
                          norm=Normalize(vmin=0, vmax=1),
                          orientation="vertical")
        cb.set_label("Cobertura relativa por fila", fontsize=7, color="#1A3D2B")
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
        cb.ax.tick_params(labelsize=6.5)
        # Nota explicativa debajo
        nota = ("Intensidad = fracción de la pob. provincial afectada "
                "respecto al máximo de la fila  |  — = sin afectación  "
                "|  Línea dorada = límite nominal / estocástico")
        fig.text(0.01, 0.01, nota, fontsize=6.5, color="#555555",
                 va="bottom", style="italic")

        fig.tight_layout(rect=[0, 0.04, 0.90, 1.0])
        return fig


    @staticmethod
    def cluster_municipios_escenarios(resultado, scenarioset):
        """
        Analisis de clusters de municipios por escenario dominante.
        Tres paneles:
          Izq  : scatter geografico — municipios coloreados por escenario dominante,
                 tamaño proporcional a poblacion, marcador de impacto nominal.
          Sup-D: barras apiladas de poblacion total por cluster/escenario con P anotada.
          Inf-D: tabla clasificacion top-5 municipios por cluster (sid dominante).
        """
        import matplotlib.gridspec as gridspec
        import matplotlib.patches as mpatches

        sids_tab1 = ["w%d" % int(s.id) for s in scenarioset.scenarios]
        sids_set  = set(sids_tab1)
        afect     = resultado.subgrafo.afectados_por_escenario
        probs_sc  = {"w%d" % int(s.id): float(s.probability)
                     for s in scenarioset.scenarios}
        cats_sc   = {"w%d" % int(s.id): s.category
                     for s in scenarioset.scenarios}

        muni_tab1 = [
            m for m in resultado.subgrafo.municipios_origen
            if any(m.municipio_id in afect.get(sid, []) for sid in sids_set)
        ]
        if not muni_tab1:
            fig, ax = plt.subplots(figsize=(12, 7), dpi=110)
            ax.text(0.5, 0.5, "Sin datos", ha="center", va="center")
            return fig

        # Asignar cluster (escenario dominante) a cada municipio
        muni_cluster = {}
        muni_p_pond  = {}
        for m in muni_tab1:
            best_sid = None; best_p = -1.0; p_acc = 0.0
            for sid in sids_tab1:
                if m.municipio_id in afect.get(sid, []):
                    p = probs_sc.get(sid, 0.0)
                    p_acc += p
                    if p > best_p:
                        best_p = p; best_sid = sid
            muni_cluster[m.municipio_id] = best_sid or sids_tab1[0]
            muni_p_pond[m.municipio_id]  = min(1.0, p_acc)

        PALETTE = ["#1A5C38","#C8A84B","#E74C3C","#2980B9",
                   "#8E44AD","#16A085","#D35400","#1F3864"]
        sid_color = {sid: PALETTE[i % len(PALETTE)] for i, sid in enumerate(sids_tab1)}

        fig = plt.figure(figsize=(14, 8), dpi=110)
        gs  = gridspec.GridSpec(2, 2, width_ratios=[1.5, 1],
                                height_ratios=[1.1, 1],
                                hspace=0.42, wspace=0.30)
        ax_geo = fig.add_subplot(gs[:, 0])
        ax_bar = fig.add_subplot(gs[0, 1])
        ax_tbl = fig.add_subplot(gs[1, 1])
        fig.patch.set_facecolor("#F8F9FA")
        for ax in [ax_geo, ax_bar, ax_tbl]:
            ax.set_facecolor("#FAFAFA")
            for sp in ax.spines.values(): sp.set_color("#DEE2E6")

        # ── Panel geo: scatter municipios ────────────────────────────
        # Tamaño proporcional a log(poblacion), color = cluster
        pob_max = max(m.poblacion for m in muni_tab1)
        sizes   = [140 * (m.poblacion / pob_max) ** 0.55 for m in muni_tab1]
        colors  = [sid_color[muni_cluster[m.municipio_id]] for m in muni_tab1]
        alphas  = [0.55 + 0.45 * muni_p_pond[m.municipio_id] for m in muni_tab1]

        for m, s, c, a in zip(muni_tab1, sizes, colors, alphas):
            ax_geo.scatter(m.longitud, m.latitud, s=s, c=c, alpha=a,
                           edgecolors="white", linewidths=0.6, zorder=3)

        # Etiquetas top-8 municipios por poblacion
        top8 = sorted(muni_tab1, key=lambda m: -m.poblacion)[:8]
        for m in top8:
            ax_geo.annotate(
                m.nombre, (m.longitud, m.latitud),
                textcoords="offset points", xytext=(4, 4),
                fontsize=6.2, color="#2C3E50", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec=sid_color[muni_cluster[m.municipio_id]],
                          alpha=0.85, linewidth=0.8)
            )

        # Nominal: punto de impacto real (impact_lat/lon del escenario dominante)
        dom_sc = max(scenarioset.scenarios, key=lambda s: s.probability)
        if dom_sc.impact_lat and dom_sc.impact_lon:
            ax_geo.scatter(dom_sc.impact_lon, dom_sc.impact_lat,
                           s=220, c="#FFFFFF", edgecolors="#C8A84B",
                           linewidths=2.5, zorder=6, marker="*",
                           label="Impacto nominal s*")

        ax_geo.set_xlabel("Longitud", fontsize=8, color="#555")
        ax_geo.set_ylabel("Latitud",  fontsize=8, color="#555")
        ax_geo.tick_params(labelsize=7)
        ax_geo.grid(True, linestyle="--", alpha=0.35, color="#CCC")
        # Leyenda clusters
        legend_handles = [
            mpatches.Patch(
                color=sid_color[sid],
                label="%s  P=%.3f  Cat%d" % (
                    sid, probs_sc.get(sid, 0), cats_sc.get(sid, 0))
            )
            for sid in sids_tab1
        ]
        legend_handles.append(
            plt.scatter([], [], s=120, c="white",
                        edgecolors="#C8A84B", linewidths=2,
                        marker="*", label="Impacto nominal s*")
        )
        ax_geo.legend(handles=legend_handles, fontsize=7,
                      loc="lower left", framealpha=0.92,
                      title="Cluster / Escenario", title_fontsize=7.5)
        ax_geo.set_title(
            "Distribución geográfica de municipios por cluster de escenario",
            fontsize=9, fontweight="bold", color="#1A3D2B", pad=8)

        # Tamaño como leyenda (burbuja pequeña/mediana/grande)
        for pob_ref, lbl in [(50_000,"50k"), (200_000,"200k"), (500_000,"500k")]:
            s_ref = 140 * (pob_ref / pob_max) ** 0.55
            ax_geo.scatter([], [], s=s_ref, c="#AAAAAA", alpha=0.6,
                           edgecolors="white", label=lbl+" hab.")
        ax_geo.legend(handles=legend_handles +
                      [mpatches.Patch(color="#CCC", label="Tamaño ∝ poblacion")],
                      fontsize=7, loc="lower left", framealpha=0.92,
                      title="Cluster / Escenario", title_fontsize=7.5)

        # ── Panel bar: población por cluster ─────────────────────────
        cluster_pob = {sid: 0 for sid in sids_tab1}
        cluster_cnt = {sid: 0 for sid in sids_tab1}
        for m in muni_tab1:
            sid = muni_cluster[m.municipio_id]
            cluster_pob[sid] += m.poblacion
            cluster_cnt[sid] += 1

        sids_ord = sorted(sids_tab1, key=lambda s: -cluster_pob[s])
        x_pos    = np.arange(len(sids_ord))
        bars = ax_bar.bar(
            x_pos,
            [cluster_pob[s] / 1_000 for s in sids_ord],
            color=[sid_color[s] for s in sids_ord],
            edgecolor="white", linewidth=0.8, width=0.6
        )
        for bar, sid in zip(bars, sids_ord):
            p = probs_sc.get(sid, 0)
            n = cluster_cnt[sid]
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(cluster_pob.values()) / 1_000 * 0.02,
                "P=%.2f\n%d mun." % (p, n),
                ha="center", va="bottom", fontsize=7, fontweight="bold",
                color="#2C3E50"
            )
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(sids_ord, fontsize=8)
        ax_bar.set_ylabel("Población (miles)", fontsize=8, color="#555")
        ax_bar.set_title("Población por cluster de escenario",
                         fontsize=8.5, fontweight="bold", color="#1A3D2B")
        ax_bar.tick_params(labelsize=7)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

        # ── Panel tabla: top-4 municipios por cluster ─────────────────
        ax_tbl.axis("off")
        col_hdrs = ["Cluster", "Municipio", "Pob.", "P pond."]
        rows_data = []
        row_colors = []
        for sid in sids_ord:
            miembros = [m for m in muni_tab1 if muni_cluster[m.municipio_id] == sid]
            top4 = sorted(miembros, key=lambda m: -m.poblacion)[:4]
            for i, m in enumerate(top4):
                lbl = sid if i == 0 else ""
                rows_data.append([
                    lbl,
                    (m.nombre[:16] + "." if len(m.nombre) > 17 else m.nombre),
                    "%dk" % (m.poblacion // 1_000),
                    "%.3f" % muni_p_pond[m.municipio_id]
                ])
                bg = sid_color[sid] if i == 0 else "#FFFFFF"
                # Alternar levemente filas internas
                row_colors.append([bg, "#F8F9FA" if i % 2 else "#FFFFFF",
                                   "#F8F9FA" if i % 2 else "#FFFFFF",
                                   "#F8F9FA" if i % 2 else "#FFFFFF"])

        tbl = ax_tbl.table(
            cellText=rows_data,
            colLabels=col_hdrs,
            cellColours=row_colors,
            cellLoc="center",
            loc="upper center",
            bbox=[0, 0, 1, 1]
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#DEE2E6")
            if r == 0:
                cell.set_facecolor("#1A5C38")
                cell.set_text_props(color="white", fontweight="bold")
            # Color texto primera columna (etiqueta cluster)
            if c == 0 and r > 0 and rows_data[r-1][0]:
                cell.set_text_props(color="white", fontweight="bold")
        ax_tbl.set_title("Top municipios por cluster de escenario",
                         fontsize=8.5, fontweight="bold", color="#1A3D2B", pad=4)

        # Título global
        fig.suptitle(
            "Análisis de clusters MEEP — %s (%d) | %dh | %d municipios afectados" % (
                scenarioset.hurricane_name, scenarioset.hurricane_year,
                scenarioset.horizon_hours, len(muni_tab1)),
            fontsize=10.5, fontweight="bold", color="#1A3D2B", y=0.99
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return fig

class PoblacionExpuestaTab(QWidget):
    """Pestana 2: muestra el resultado del MEEP tras un analisis de Tab 1."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.resultado = None
        self.scenarioset = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8); layout.setSpacing(6)

        # Banda superior: resumen del subgrafo
        self.lbl_resumen = QLabel(
            "<i>Genere escenarios en la pestana 'Analisis Historico' "
            "para activar el modulo MEEP "
            "(Seccion 3.3.6: regionalizacion dinamica y exposicion poblacional).</i>"
        )
        self.lbl_resumen.setWordWrap(True)
        self.lbl_resumen.setStyleSheet(
            "background:#F8F9FA;border:1px solid #BDC3C7;border-radius:6px;"
            "padding:10px;font-size:11px;color:#2C3E50;"
        )
        layout.addWidget(self.lbl_resumen)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── BLOQUE IZQUIERDO: tablas ──────────────────────────────────────
        left = QWidget(); left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 0, 0); left_l.setSpacing(6)

        # tbl_muni: widget oculto, solo para almacenar datos del popup
        self.tbl_muni = QTableWidget(); self.tbl_muni.setColumnCount(5)
        self.tbl_muni.setHorizontalHeaderLabels(
            ["Municipio", "Provincia", "Poblacion", "Afectado en", "P ponderada"])
        self.tbl_muni.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.tbl_muni.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch)
        self.tbl_muni.setAlternatingRowColors(True)
        self.tbl_muni.setVisible(False)  # no se muestra, solo almacena datos

        gb_dem = QGroupBox("Demanda: Nominal vs. Escenarios (top 10 municipios)")
        gbd_l = QVBoxLayout(gb_dem)
        self.tbl_dem = QTableWidget(); self.tbl_dem.setColumnCount(7)
        self.tbl_dem.setHorizontalHeaderLabels(
            ["Municipio", "Pob.", "f_nom (fam)", "f_nom (pers)",
             "Esc. dom (fam)", "Esc. dom (pers)", "Δ nominal"])
        self.tbl_dem.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.tbl_dem.setAlternatingRowColors(True)
        gbd_l.addWidget(self.tbl_dem)
        left_l.addWidget(gb_dem, 1)
        splitter.addWidget(left)

        # ── BLOQUE DERECHO: resumen + validación + botones gráficos ──────
        right = QWidget(); right_l = QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0); right_l.setSpacing(6)

        # Tabla resumen por provincia
        # tbl_prov: widget oculto, datos accesibles desde popup
        self.tbl_prov = QTableWidget(); self.tbl_prov.setColumnCount(4)
        self.tbl_prov.setHorizontalHeaderLabels(
            ["Provincia", "Municipios", "Pob. expuesta", "Esc. involucrados"])
        self.tbl_prov.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.tbl_prov.setAlternatingRowColors(True)
        self.tbl_prov.setVisible(False)

        # Validación MEEP
        self.lbl_validacion = QLabel("")
        self.lbl_validacion.setWordWrap(True)
        self.lbl_validacion.setStyleSheet(
            "background:#F0F4F8;padding:8px;border-radius:4px;"
            "font-family:monospace;font-size:10px;color:#2C3E50;"
        )
        self.lbl_validacion.setMaximumHeight(115)
        right_l.addWidget(self.lbl_validacion)

        # Botones para abrir gráficos en popup
        BTN_CHART_STYLE = (
            "QPushButton{background:#1A5C38;color:white;font-weight:bold;"
            "border-radius:6px;padding:7px 14px;font-size:10px;}"
            "QPushButton:hover{background:#25844F;}"
            "QPushButton:disabled{background:#BDC3C7;color:#7F8C8D;}"
        )
        gb_charts = QGroupBox("Visualizaciones")
        gbc_l = QVBoxLayout(gb_charts)
        gbc_l.setSpacing(6)
        self.btn_popup_cadena = QPushButton("📈  Ver cadena Nominal → Escenarios")
        self.btn_popup_cadena.setStyleSheet(BTN_CHART_STYLE)
        self.btn_popup_cadena.clicked.connect(self._popup_cadena)
        self.btn_popup_cadena.setEnabled(False)
        gbc_l.addWidget(self.btn_popup_cadena)
        self.btn_popup_heat = QPushButton("🗺  Ver heatmap Provincia × Escenario")
        self.btn_popup_heat.setStyleSheet(BTN_CHART_STYLE)
        self.btn_popup_heat.clicked.connect(self._popup_heatmap)
        self.btn_popup_heat.setEnabled(False)
        gbc_l.addWidget(self.btn_popup_heat)
        self.btn_popup_tabla = QPushButton("📋  Ver tabla completa de municipios")
        self.btn_popup_tabla.setStyleSheet(BTN_CHART_STYLE)
        self.btn_popup_tabla.clicked.connect(
            lambda: self._abrir_popup_tabla(
                self.tbl_muni, "Municipios del subgrafo G_H — tabla completa"))
        self.btn_popup_tabla.setEnabled(False)
        gbc_l.addWidget(self.btn_popup_tabla)
        self.btn_popup_prov = QPushButton("🏙  Ver resumen por provincia")
        self.btn_popup_prov.setStyleSheet(BTN_CHART_STYLE)
        self.btn_popup_prov.clicked.connect(
            lambda: self._abrir_popup_tabla(
                self.tbl_prov, "Resumen por provincia"))
        self.btn_popup_prov.setEnabled(False)
        gbc_l.addWidget(self.btn_popup_prov)
        self.btn_popup_cluster = QPushButton("🔬  Ver análisis de clusters")
        self.btn_popup_cluster.setStyleSheet(BTN_CHART_STYLE)
        self.btn_popup_cluster.clicked.connect(self._popup_cluster)
        self.btn_popup_cluster.setEnabled(False)
        gbc_l.addWidget(self.btn_popup_cluster)
        right_l.addWidget(gb_charts)

        splitter.addWidget(right)
        splitter.setSizes([560, 480])
        layout.addWidget(splitter, 1)

        # ── FILA INFERIOR: botones exportar ──────────────────────────────
        btn_bot = QHBoxLayout()
        self.btn_meep_json = QPushButton("Exportar paquete MEEP (JSON)")
        self.btn_meep_json.setObjectName("btnSuccess")
        self.btn_meep_json.clicked.connect(self._export_json)
        self.btn_meep_json.setEnabled(False)
        btn_bot.addWidget(self.btn_meep_json)
        self.btn_meep_csv = QPushButton("Exportar f_{h,i}^s (CSV)")
        self.btn_meep_csv.setObjectName("btnWarning")
        self.btn_meep_csv.clicked.connect(self._export_csv)
        self.btn_meep_csv.setEnabled(False)
        btn_bot.addWidget(self.btn_meep_csv)
        self.btn_meep_xlsx = QPushButton("📊  Exportar informe MEEP (XLSX)")
        self.btn_meep_xlsx.setStyleSheet(
            "background:#C8A84B;color:#1A3D2B;font-weight:bold;"
            "border-radius:6px;padding:6px 14px;"
        )
        self.btn_meep_xlsx.clicked.connect(self._export_xlsx)
        self.btn_meep_xlsx.setEnabled(False)
        btn_bot.addWidget(self.btn_meep_xlsx)
        btn_bot.addStretch()
        layout.addLayout(btn_bot)

    def actualizar(self, resultado, scenarioset):
        self._fig_cadena  = None
        self._fig_heat    = None
        self._fig_cluster = None
        self.resultado = resultado
        self.scenarioset = scenarioset
        if resultado is None:
            self.lbl_resumen.setText(
                "<b style='color:#E74C3C;'>MEEP no disponible.</b> "
                "Verifique que cuba_municipios.csv y MEEPModule.py "
                "esten en el directorio del modulo."
            )
            return
        md = resultado.metadatos
        self._n_muni_tab1 = 0
        self._n_muni_gh = md["n_municipios_subgrafo"]
        self._llenar_tabla_muni()
        # Actualizar encabezado con conteo real de municipios de pestaña 1
        provincias_tab1 = sorted(set(
            self.tbl_muni.item(i, 1).text()
            for i in range(self.tbl_muni.rowCount())
            if self.tbl_muni.item(i, 1)
        ))
        pob_tab1 = sum(
            int(self.tbl_muni.item(i, 2).text().replace(",", "").replace(".", ""))
            for i in range(self.tbl_muni.rowCount())
            if self.tbl_muni.item(i, 2)
        )
        self.lbl_resumen.setText(
            "<b>Subgrafo regional G_H</b> (Ec. 3.29 - Algoritmo VI). "
            "Municipios afectados (pestaña 1): <b>%d</b> de %d en G_H | "
            "Población expuesta: <b>%s</b> hab. | "
            "Escenario dominante: <b>%s</b><br>"
            "Provincias involucradas: <i>%s</i>" % (
                self._n_muni_tab1,
                self._n_muni_gh,
                f"{pob_tab1:,}",
                md["escenario_dominante"],
                ", ".join(provincias_tab1) if provincias_tab1 else ", ".join(md["provincias_involucradas"])
            )
        )
        self._llenar_tabla_dem()
        self._llenar_tabla_prov()
        self._dibujar_grafico()
        self._dibujar_heatmap()
        self._dibujar_cluster()
        self._llenar_validacion()
        self.btn_meep_json.setEnabled(True)
        self.btn_meep_csv.setEnabled(True)
        self.btn_meep_xlsx.setEnabled(True)
        self.btn_popup_cadena.setEnabled(True)
        self.btn_popup_heat.setEnabled(True)
        self.btn_popup_tabla.setEnabled(True)
        self.btn_popup_prov.setEnabled(True)
        self.btn_popup_cluster.setEnabled(True)

    def _llenar_tabla_muni(self):
        r = self.resultado; ss = self.scenarioset
        municipios = r.subgrafo.municipios_origen
        afect = r.subgrafo.afectados_por_escenario
        # Solo escenarios efectivamente mostrados en pestaña 1
        sids_tab1 = {"w%d" % int(s.id) for s in ss.scenarios}
        prob_s = {"w%d" % int(s.id): float(s.probability) for s in ss.scenarios}
        muni_prob = {}; muni_esc = {}
        for m in municipios:
            p_acc = 0.0; lst = []
            for sid, mlist in afect.items():
                if sid not in sids_tab1:
                    continue  # ignorar escenarios fuera de pestaña 1
                if m.municipio_id in mlist:
                    p_acc += prob_s.get(sid, 0.0)
                    lst.append(sid)
            muni_prob[m.municipio_id] = min(1.0, p_acc)
            muni_esc[m.municipio_id] = lst

        # Tabla: SOLO municipios afectados por al menos un escenario de pestaña 1
        muni_tab1 = [m for m in municipios if len(muni_esc[m.municipio_id]) > 0]
        muni_ord = sorted(muni_tab1, key=lambda m: -m.poblacion)

        self.tbl_muni.setRowCount(len(muni_ord))
        for i, m in enumerate(muni_ord):
            self.tbl_muni.setItem(i, 0, QTableWidgetItem(m.nombre))
            self.tbl_muni.setItem(i, 1, QTableWidgetItem(m.provincia))
            it_pop = QTableWidgetItem(f"{m.poblacion:,}")
            it_pop.setTextAlignment(Qt.AlignmentFlag.AlignRight |
                                    Qt.AlignmentFlag.AlignVCenter)
            self.tbl_muni.setItem(i, 2, it_pop)
            self.tbl_muni.setItem(i, 3,
                QTableWidgetItem(", ".join(muni_esc[m.municipio_id])))
            p = muni_prob[m.municipio_id]
            it_p = QTableWidgetItem("%.3f" % p)
            it_p.setTextAlignment(Qt.AlignmentFlag.AlignRight |
                                  Qt.AlignmentFlag.AlignVCenter)
            r_c = 255; g_c = int(255 * (1 - 0.6 * p)); b_c = int(255 * (1 - 0.8 * p))
            it_p.setBackground(QColor(r_c, g_c, b_c))
            self.tbl_muni.setItem(i, 4, it_p)
        self.tbl_muni.resizeColumnsToContents()
        self.tbl_muni.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        # Guardar conteo para el encabezado
        self._n_muni_tab1 = len(muni_ord)
        self._n_muni_gh = len(municipios)

    def _llenar_tabla_dem(self):
        r = self.resultado; s_star = r.escenario_dominante
        sids_tab1 = {"w%d" % int(s.id) for s in self.scenarioset.scenarios}
        afect = r.subgrafo.afectados_por_escenario
        # Solo municipios afectados por al menos un escenario de pestaña 1
        muni_filtrados = [
            m for m in r.subgrafo.municipios_origen
            if any(m.municipio_id in afect.get(sid, []) for sid in sids_tab1)
        ]
        muni_top = sorted(muni_filtrados, key=lambda m: -m.poblacion)[:10]
        self.tbl_dem.setRowCount(len(muni_top))
        for i, m in enumerate(muni_top):
            mid = m.municipio_id
            f_nom = sum(r.demanda_nominal[(h, mid)] for h in H_SIZES)
            p_nom = sum(h * r.demanda_nominal[(h, mid)] for h in H_SIZES)
            f_dom = sum(r.demanda_estocastica.get((s_star, h, mid), 0)
                        for h in H_SIZES)
            p_dom = sum(h * r.demanda_estocastica.get((s_star, h, mid), 0)
                        for h in H_SIZES)
            delta = (((p_dom - p_nom) / p_nom) * 100) if p_nom > 0 else 0
            # Marcar con ★ si está en el escenario dominante (caso nominal)
            es_dominante = mid in afect.get(s_star, [])
            it_nombre = QTableWidgetItem(
                ("★ " + m.nombre) if es_dominante else m.nombre
            )
            if es_dominante:
                it_nombre.setForeground(QColor("#1A5C38"))
                it_nombre.setToolTip(
                    "Afectado por escenario dominante %s — aparece en caso nominal (η=1)" % s_star
                )
            self.tbl_dem.setItem(i, 0, it_nombre)
            for col, val in [(1, m.poblacion), (2, f_nom), (3, p_nom),
                             (4, f_dom), (5, p_dom)]:
                it = QTableWidgetItem(f"{val:,}")
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight |
                                    Qt.AlignmentFlag.AlignVCenter)
                self.tbl_dem.setItem(i, col, it)
            it_d = QTableWidgetItem("%+.1f%%" % delta)
            it_d.setTextAlignment(Qt.AlignmentFlag.AlignRight |
                                  Qt.AlignmentFlag.AlignVCenter)
            if delta < -5:   it_d.setBackground(QColor("#D5F5E3"))
            elif delta > 5:  it_d.setBackground(QColor("#FADBD8"))
            self.tbl_dem.setItem(i, 6, it_d)
        self.tbl_dem.resizeColumnsToContents()
        self.tbl_dem.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)

    def _llenar_tabla_prov(self):
        """Tabla resumen por provincia: municipios, población, escenarios involucrados."""
        r = self.resultado; ss = self.scenarioset
        sids_tab1 = ["w%d" % int(s.id) for s in ss.scenarios]
        sids_set  = set(sids_tab1)
        afect     = r.subgrafo.afectados_por_escenario
        muni_tab1 = [
            m for m in r.subgrafo.municipios_origen
            if any(m.municipio_id in afect.get(sid, []) for sid in sids_set)
        ]
        # Agrupar por provincia
        prov_data = {}
        for m in muni_tab1:
            p = m.provincia
            if p not in prov_data:
                prov_data[p] = {"n": 0, "pob": 0, "esc": set()}
            prov_data[p]["n"]   += 1
            prov_data[p]["pob"] += m.poblacion
            for sid in sids_tab1:
                if m.municipio_id in afect.get(sid, []):
                    prov_data[p]["esc"].add(sid)
        provincias = sorted(prov_data, key=lambda p: -prov_data[p]["pob"])
        self.tbl_prov.setRowCount(len(provincias))
        for i, prov in enumerate(provincias):
            d = prov_data[prov]
            self.tbl_prov.setItem(i, 0, QTableWidgetItem(prov))
            it_n = QTableWidgetItem(str(d["n"]))
            it_n.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tbl_prov.setItem(i, 1, it_n)
            it_p = QTableWidgetItem(f"{d['pob']:,}")
            it_p.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tbl_prov.setItem(i, 2, it_p)
            esc_txt = ", ".join(sorted(d["esc"]))
            self.tbl_prov.setItem(i, 3, QTableWidgetItem(esc_txt))
            # Color por cantidad de escenarios involucrados
            n_esc = len(d["esc"])
            if n_esc >= 3:
                clr = QColor("#FADBD8")
            elif n_esc == 2:
                clr = QColor("#FDEBD0")
            elif n_esc == 1:
                clr = QColor("#D5F5E3")
            else:
                clr = QColor("#FFFFFF")
            for col in range(4):
                it = self.tbl_prov.item(i, col)
                if it: it.setBackground(clr)
        self.tbl_prov.resizeColumnsToContents()
        self.tbl_prov.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)

    def _popup_cadena(self):
        fig = getattr(self, "_fig_cadena", None)
        if fig is None:
            try:
                fig = ChartsMEEP.cadena_nominal_escenarios(self.resultado, self.scenarioset)
            except Exception as e:
                QMessageBox.warning(self, "Error", str(e)); return
        self._abrir_popup(fig, "Cadena Nominal → Escenarios → Población")

    def _popup_heatmap(self):
        fig = getattr(self, "_fig_heat", None)
        if fig is None:
            try:
                fig = ChartsMEEP.heatmap_provincia_escenario(self.resultado, self.scenarioset)
            except Exception as e:
                QMessageBox.warning(self, "Error", str(e)); return
        self._abrir_popup(fig, "Población Expuesta por Provincia y Escenario")

    def _abrir_popup(self, fig, titulo):
        """Muestra una figura matplotlib en un QDialog al 80% de pantalla."""
        import io
        from PyQt6.QtGui import QPixmap
        from PyQt6.QtCore import Qt as _Qt
        screen = QApplication.primaryScreen().availableGeometry()
        w = int(screen.width()  * 0.80)
        h = int(screen.height() * 0.80)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        pixmap = QPixmap()
        pixmap.loadFromData(buf.read())
        buf.close()
        dlg = QDialog(self)
        dlg.setWindowTitle(titulo)
        dlg.resize(w, h)
        dlg.setStyleSheet("background:#FFFFFF;")
        vl = QVBoxLayout(dlg)
        vl.setContentsMargins(12, 12, 12, 12); vl.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border:none;")
        lbl_img = QLabel()
        lbl_img.setAlignment(_Qt.AlignmentFlag.AlignCenter)
        lbl_img.setPixmap(pixmap.scaled(
            w - 40, h - 80,
            _Qt.AspectRatioMode.KeepAspectRatio,
            _Qt.TransformationMode.SmoothTransformation
        ))
        scroll.setWidget(lbl_img)
        vl.addWidget(scroll, 1)
        # Fila botones
        row = QHBoxLayout()
        btn_pdf = QPushButton("⬇  Exportar PDF")
        btn_pdf.setStyleSheet(
            "background:#1F3864;color:white;font-weight:bold;"
            "border-radius:5px;padding:5px 12px;"
        )
        def _save_pdf():
            path, _ = QFileDialog.getSaveFileName(
                dlg, "Exportar PDF", titulo.replace(" ", "_") + ".pdf",
                "PDF Files (*.pdf)")
            if path:
                fig.savefig(path, format="pdf", bbox_inches="tight", facecolor="white")
                QMessageBox.information(dlg, "OK", "PDF guardado:\n%s" % path)
        btn_pdf.clicked.connect(_save_pdf)
        row.addWidget(btn_pdf)
        row.addStretch()
        btn_close = QPushButton("Cerrar")
        btn_close.setFixedWidth(110)
        btn_close.setStyleSheet(
            "background:#1A5C38;color:white;font-weight:bold;"
            "border-radius:5px;padding:5px;"
        )
        btn_close.clicked.connect(dlg.accept)
        row.addWidget(btn_close)
        vl.addLayout(row)
        dlg.exec()

    def _abrir_popup_tabla(self, tbl_src, titulo):
        """Muestra cualquier QTableWidget en un QDialog al 80% de pantalla."""
        screen = QApplication.primaryScreen().availableGeometry()
        w = int(screen.width()  * 0.80)
        h = int(screen.height() * 0.80)
        dlg = QDialog(self)
        dlg.setWindowTitle(titulo)
        dlg.resize(w, h)
        vl = QVBoxLayout(dlg)
        vl.setContentsMargins(12, 12, 12, 12); vl.setSpacing(8)
        popup_tbl = QTableWidget()
        popup_tbl.setColumnCount(tbl_src.columnCount())
        hdrs = [tbl_src.horizontalHeaderItem(c).text()
                for c in range(tbl_src.columnCount())]
        popup_tbl.setHorizontalHeaderLabels(hdrs)
        popup_tbl.setRowCount(tbl_src.rowCount())
        popup_tbl.setAlternatingRowColors(True)
        popup_tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for c in range(tbl_src.columnCount()):
            popup_tbl.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.Stretch)
        for r in range(tbl_src.rowCount()):
            for c in range(tbl_src.columnCount()):
                src = tbl_src.item(r, c)
                if src:
                    it = QTableWidgetItem(src.text())
                    it.setTextAlignment(src.textAlignment())
                    it.setBackground(src.background())
                    it.setForeground(src.foreground())
                    popup_tbl.setItem(r, c, it)
        vl.addWidget(popup_tbl, 1)
        lbl = QLabel("Total: %d filas" % tbl_src.rowCount())
        lbl.setStyleSheet("font-size:10px;color:#7F8C8D;padding:4px;")
        vl.addWidget(lbl)
        # Fila botones
        row = QHBoxLayout()
        if EXCEL_OK:
            btn_xlsx = QPushButton("⬇  Exportar XLSX")
            btn_xlsx.setStyleSheet(
                "background:#1F3864;color:white;font-weight:bold;"
                "border-radius:5px;padding:5px 12px;"
            )
            # Captura explícita de objetos en variables locales inmutables
            _t   = popup_tbl
            _h   = list(hdrs)
            _ttl = str(titulo)
            _d   = dlg
            btn_xlsx.clicked.connect(
                lambda checked=False, t=_t, h=_h, ttl=_ttl, d=_d:
                    self._exportar_tabla_xlsx(t, h, ttl, d)
            )
            row.addWidget(btn_xlsx)
        row.addStretch()
        btn_close = QPushButton("Cerrar")
        btn_close.setFixedWidth(110)
        btn_close.setStyleSheet(
            "background:#1A5C38;color:white;font-weight:bold;"
            "border-radius:5px;padding:5px;"
        )
        btn_close.clicked.connect(dlg.accept)
        row.addWidget(btn_close)
        vl.addLayout(row)
        dlg.exec()

    def _exportar_tabla_xlsx(self, tbl, hdrs, titulo, parent):
        """Exporta un QTableWidget a XLSX. Método propio para evitar closures."""
        if not EXCEL_OK:
            return
        path, _ = QFileDialog.getSaveFileName(
            parent, "Exportar XLSX",
            titulo.replace(" ", "_") + ".xlsx",
            "Excel Files (*.xlsx)")
        if not path:
            return
        try:
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = titulo[:30]
            hfont = XlFont(bold=True, color="FFFFFF", size=10)
            hfill = PatternFill("solid", fgColor="1A5C38")
            for ci, hdr in enumerate(hdrs, 1):
                cell = ws.cell(row=1, column=ci, value=hdr)
                cell.font = hfont; cell.fill = hfill
                cell.alignment = Alignment(horizontal="center")
                ws.column_dimensions[get_column_letter(ci)].width = max(14, len(str(hdr))+3)
            for ri in range(tbl.rowCount()):
                for ci in range(tbl.columnCount()):
                    it = tbl.item(ri, ci)
                    ws.cell(row=ri+2, column=ci+1,
                            value=it.text() if it else "")
            wb.save(path)
            QMessageBox.information(parent, "OK", "XLSX guardado:\n%s" % path)
        except Exception as e:
            QMessageBox.warning(parent, "Error al exportar XLSX:\n%s" % str(e))


    def _dibujar_grafico(self):
        try:
            self._fig_cadena = ChartsMEEP.cadena_nominal_escenarios(
                self.resultado, self.scenarioset)
        except Exception as e:
            self._fig_cadena = None
            self.lbl_validacion.setText("Error al preparar grafico cadena: %s" % str(e))

    def _dibujar_heatmap(self):
        try:
            self._fig_heat = ChartsMEEP.heatmap_provincia_escenario(
                self.resultado, self.scenarioset)
        except Exception as e:
            self._fig_heat = None
            self.lbl_validacion.setText("Error al preparar heatmap: %s" % str(e))

    def _dibujar_cluster(self):
        try:
            self._fig_cluster = ChartsMEEP.cluster_municipios_escenarios(
                self.resultado, self.scenarioset)
        except Exception as e:
            self._fig_cluster = None
            self.lbl_validacion.setText("Error al preparar cluster: %s" % str(e))

    def _popup_cluster(self):
        fig = getattr(self, "_fig_cluster", None)
        if fig is None:
            try:
                fig = ChartsMEEP.cluster_municipios_escenarios(
                    self.resultado, self.scenarioset)
            except Exception as e:
                QMessageBox.warning(self, "Error", str(e)); return
        self._abrir_popup(fig, "Análisis de Clusters MEEP — Municipios por Escenario")

    def _export_xlsx(self):
        if self.resultado is None or not EXCEL_OK: return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar informe MEEP",
            "MEEP_informe.xlsx", "Excel Files (*.xlsx)")
        if not path: return
        try:
            r = self.resultado; ss = self.scenarioset
            sids_tab1 = ["w%d" % int(s.id) for s in ss.scenarios]
            sids_set  = set(sids_tab1)
            afect     = r.subgrafo.afectados_por_escenario
            muni_tab1 = [
                m for m in r.subgrafo.municipios_origen
                if any(m.municipio_id in afect.get(sid, []) for sid in sids_set)
            ]
            probs_sc = {"w%d" % int(s.id): s.probability for s in ss.scenarios}

            wb = openpyxl.Workbook()
            # ---- estilos ----
            H_FONT  = XlFont(bold=True, color="FFFFFF", size=10)
            H_FILL  = PatternFill("solid", fgColor="1A5C38")
            H2_FILL = PatternFill("solid", fgColor="C8A84B")
            H2_FONT = XlFont(bold=True, color="1A3D2B", size=10)
            C_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
            R_ALIGN = Alignment(horizontal="right",  vertical="center")
            BRD = Border(left=Side("thin"), right=Side("thin"),
                         top=Side("thin"),  bottom=Side("thin"))
            def hdr(ws, headers, row=1, fill=H_FILL, font=H_FONT):
                for c, h in enumerate(headers, 1):
                    cell = ws.cell(row=row, column=c, value=h)
                    cell.font = font; cell.fill = fill
                    cell.alignment = C_ALIGN; cell.border = BRD
                    ws.column_dimensions[get_column_letter(c)].width = max(14, len(str(h))+3)
            def dat(ws, row, col, val, align=R_ALIGN):
                cell = ws.cell(row=row, column=col, value=val)
                cell.alignment = align; cell.border = BRD
                return cell

            # =============================================
            # Hoja 1: Municipios afectados por escenario
            # =============================================
            ws1 = wb.active; ws1.title = "Municipios"
            hdr(ws1, ["Municipio", "Provincia", "Población", "Afectado en", "P ponderada"])
            muni_ord = sorted(muni_tab1, key=lambda m: -m.poblacion)
            for i, m in enumerate(muni_ord, 2):
                escens = [sid for sid in sids_tab1 if m.municipio_id in afect.get(sid, [])]
                p_acc = min(1.0, sum(probs_sc.get(sid, 0) for sid in escens))
                dat(ws1, i, 1, m.nombre,     Alignment(horizontal="left"))
                dat(ws1, i, 2, m.provincia,  Alignment(horizontal="left"))
                dat(ws1, i, 3, m.poblacion)
                dat(ws1, i, 4, ", ".join(escens), Alignment(horizontal="left"))
                cell = dat(ws1, i, 5, round(p_acc, 4))
                if p_acc > 0.5:
                    cell.fill = PatternFill("solid", fgColor="FF6B6B")
                elif p_acc > 0.2:
                    cell.fill = PatternFill("solid", fgColor="FFD166")

            # =============================================
            # Hoja 2: Demanda Nominal vs Escenarios
            # =============================================
            ws2 = wb.create_sheet("Demanda")
            hdrs2 = ["Municipio", "Provincia", "Población",
                     "f^0 fam (nom)", "f^0 pers (nom)"]
            for sid in sids_tab1:
                hdrs2 += ["%s fam" % sid, "%s pers" % sid, "Δ%% vs nom (%s)" % sid]
            hdr(ws2, hdrs2)
            s_star = r.escenario_dominante
            for i, m in enumerate(muni_ord, 2):
                mid = m.municipio_id
                f_nom = sum(r.demanda_nominal[(h, mid)] for h in H_SIZES)
                p_nom = sum(h * r.demanda_nominal[(h, mid)] for h in H_SIZES)
                dat(ws2, i, 1, m.nombre,    Alignment(horizontal="left"))
                dat(ws2, i, 2, m.provincia, Alignment(horizontal="left"))
                dat(ws2, i, 3, m.poblacion)
                dat(ws2, i, 4, f_nom); dat(ws2, i, 5, p_nom)
                col = 6
                for sid in sids_tab1:
                    f_s = sum(r.demanda_estocastica.get((sid, h, mid), 0) for h in H_SIZES)
                    p_s = sum(h * r.demanda_estocastica.get((sid, h, mid), 0) for h in H_SIZES)
                    delta = round(((p_s - p_nom) / p_nom * 100), 1) if p_nom > 0 else 0
                    dat(ws2, i, col, f_s); dat(ws2, i, col+1, p_s)
                    cell = dat(ws2, i, col+2, delta)
                    if delta < -5:  cell.fill = PatternFill("solid", fgColor="D5F5E3")
                    elif delta > 5: cell.fill = PatternFill("solid", fgColor="FADBD8")
                    col += 3

            # =============================================
            # Hoja 3: Heatmap provincia × escenario
            # =============================================
            ws3 = wb.create_sheet("Provincia x Escenario")
            prov_pob = {}
            for m in muni_tab1:
                prov_pob[m.provincia] = prov_pob.get(m.provincia, 0) + m.poblacion
            provincias = sorted(prov_pob, key=lambda p: -prov_pob[p])
            hdrs3 = ["Provincia", "Pob. total"] + ["NOM (η=1)"] + \
                    ["%s (P=%.3f)" % (sid, probs_sc.get(sid, 0)) for sid in sids_tab1]
            hdr(ws3, hdrs3, fill=H2_FILL, font=H2_FONT)
            for i, prov in enumerate(provincias, 2):
                munis_p = [m for m in muni_tab1 if m.provincia == prov]
                pob_t   = sum(m.poblacion for m in munis_p)
                dat(ws3, i, 1, prov, Alignment(horizontal="left"))
                dat(ws3, i, 2, pob_t)
                dat(ws3, i, 3, pob_t)  # nominal = toda la provincia
                for ci, sid in enumerate(sids_tab1, 4):
                    afect_s = set(afect.get(sid, []))
                    pob_s   = sum(m.poblacion for m in munis_p if m.municipio_id in afect_s)
                    cell = dat(ws3, i, ci, pob_s)
                    ratio = pob_s / pob_t if pob_t > 0 else 0
                    if ratio > 0.7:   cell.fill = PatternFill("solid", fgColor="1A5C38"); cell.font = XlFont(color="FFFFFF", bold=True)
                    elif ratio > 0.4: cell.fill = PatternFill("solid", fgColor="AED6F1")
                    elif ratio > 0.1: cell.fill = PatternFill("solid", fgColor="D5F5E3")

            # =============================================
            # Hoja 4: Resumen MEEP
            # =============================================
            ws4 = wb.create_sheet("Resumen MEEP")
            meta = [
                ("Algoritmo", "VI — MEEP (Sección 3.3.6)"),
                ("Huracán", "%s (%d)" % (ss.hurricane_name, ss.hurricane_year)),
                ("Región", ss.target_region.value),
                ("Horizontes", "%dh" % ss.horizon_hours),
                ("Escenarios (pestaña 1)", ", ".join(sids_tab1)),
                ("Escenario dominante s*", r.escenario_dominante),
                ("Municipios G_H total", r.metadatos["n_municipios_subgrafo"]),
                ("Municipios pestaña 1", len(muni_tab1)),
                ("Población expuesta", sum(m.poblacion for m in muni_tab1)),
                ("Demanda nominal f^0 (η=1)", sum(
                    h * r.demanda_nominal[(h, m.municipio_id)]
                    for h in H_SIZES for m in muni_tab1)),
                ("Sum_h pi_h", round(sum(PI_H.values()), 6)),
            ]
            hdr(ws4, ["Parámetro", "Valor"])
            for i, (k, v) in enumerate(meta, 2):
                dat(ws4, i, 1, k, Alignment(horizontal="left"))
                dat(ws4, i, 2, str(v), Alignment(horizontal="left"))

            wb.save(path)
            QMessageBox.information(self, "Exportación exitosa",
                "Informe MEEP guardado:\n%s\n\n"
                "Hojas: Municipios · Demanda · Provincia×Escenario · Resumen MEEP" % path)
        except Exception as e:
            QMessageBox.warning(self, "Error", "No se pudo exportar XLSX:\n%s" % str(e))

    def _llenar_validacion(self):
        r = self.resultado; md = r.metadatos
        p_recup = 0
        for h in H_SIZES:
            for m in r.subgrafo.municipios_origen:
                p_recup += h * r.demanda_nominal[(h, m.municipio_id)]
        # Escenario dominante de la pestaña 1
        eta_star = "N/A"
        for sc in self.scenarioset.scenarios:
            if "w%d" % int(sc.id) == r.escenario_dominante:
                eta_star = "%.3f" % sc.demand_factor
                break
        ids = ", ".join(["w%d" % int(s.id) for s in self.scenarioset.scenarios])
        txt = (
            "Validacion MEEP — Algoritmo VI / Ec. 3.31-3.34\n"
            "  Municipios en G_H            : %d / 168 (subgrafo regional)\n"
            "  Poblacion total expuesta     : %s habitantes\n"
            "  [NOMINAL] f^0 (eta=1.0)      : %s personas  ← línea base histórica real\n"
            "  Escenario dominante s*       : %s (eta_{s*}=%s)\n"
            "  Escenarios pestaña 1         : %d (%s)\n"
            "  Sum_h pi_h                   : %.4f (debe = 1.0)\n"
        ) % (md["n_municipios_subgrafo"],
             f"{md['poblacion_expuesta_total']:,}",
             f"{p_recup:,}",
             md["escenario_dominante"], eta_star,
             md["n_escenarios"], ids,
             sum(PI_H.values()))
        self.lbl_validacion.setText(txt)

    def _export_json(self):
        if self.resultado is None: return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar paquete MEEP",
            "MEEP_paquete.json", "JSON Files (*.json)")
        if not path: return
        try:
            r = self.resultado
            paquete = {
                "metadata": {
                    "tesis_seccion": "3.3.6",
                    "algoritmo": "VI - MEEP",
                    "n_municipios": r.metadatos["n_municipios_subgrafo"],
                    "poblacion_expuesta": r.metadatos["poblacion_expuesta_total"],
                    "escenario_dominante": r.escenario_dominante,
                    "provincias": r.metadatos["provincias_involucradas"],
                },
                "municipios_NA_H": [
                    {"id": m.municipio_id, "nombre": m.nombre,
                     "provincia": m.provincia, "poblacion": m.poblacion,
                     "lat": m.latitud, "lon": m.longitud,
                     "zona_costera": m.zona_costera}
                    for m in r.subgrafo.municipios_origen
                ],
                "demanda_nominal": [
                    {"h": h, "municipio": i, "f_h_i_0": r.demanda_nominal[(h, i)]}
                    for (h, i) in sorted(r.demanda_nominal.keys())
                ],
                "demanda_estocastica": [
                    {"escenario": s, "h": h, "municipio": i,
                     "f_h_i_s": r.demanda_estocastica[(s, h, i)]}
                    for (s, h, i) in sorted(r.demanda_estocastica.keys())
                ],
                "afectados_por_escenario": {
                    s: lst for s, lst in r.subgrafo.afectados_por_escenario.items()
                },
            }
            with open(path, "w", encoding="utf-8") as f:
                _json_meep.dump(paquete, f, ensure_ascii=False, indent=2)
            QMessageBox.information(self, "Exportacion exitosa",
                "Paquete MEEP guardado:\n%s" % path)
        except Exception as e:
            QMessageBox.warning(self, "Error",
                "No se pudo exportar:\n%s" % str(e))

    def _export_csv(self):
        if self.resultado is None: return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar f_{h,i}^s",
            "demanda_estocastica.csv", "CSV Files (*.csv)")
        if not path: return
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = _csv_meep.writer(f)
                w.writerow(["escenario", "h", "municipio_id", "f_h_i_s"])
                for (s, h, i), v in sorted(self.resultado.demanda_estocastica.items()):
                    w.writerow([s, h, i, v])
                w.writerow([])
                w.writerow(["#", "Demanda nominal f_{h,i}^0"])
                w.writerow(["", "h", "municipio_id", "f_h_i_0"])
                for (h, i), v in sorted(self.resultado.demanda_nominal.items()):
                    w.writerow(["", h, i, v])
            QMessageBox.information(self, "Exportacion exitosa",
                "CSV guardado:\n%s" % path)
        except Exception as e:
            QMessageBox.warning(self, "Error",
                "No se pudo exportar:\n%s" % str(e))


# =============================================================================
# EXPORTADOR EXCEL
# =============================================================================

class ExcelExporter:
    @staticmethod
    def export(filepath, data):
        if not EXCEL_OK: raise RuntimeError("openpyxl no disponible")
        wb = openpyxl.Workbook()
        hfont = XlFont(bold=True, color="FFFFFF", size=11)
        hfill = PatternFill("solid", fgColor="1A5276")
        halign = Alignment(horizontal="center", vertical="center", wrap_text=True)
        brd = Border(left=Side("thin"), right=Side("thin"),
                     top=Side("thin"), bottom=Side("thin"))

        def hdr(ws, headers, row=1):
            for c, h in enumerate(headers, 1):
                cell = ws.cell(row=row, column=c, value=h)
                cell.font = hfont; cell.fill = hfill; cell.alignment = halign; cell.border = brd
                ws.column_dimensions[get_column_letter(c)].width = max(14, len(h)+4)

        # 1. Resumen
        ws = wb.active; ws.title = "Resumen"
        ws.merge_cells("A1:F1")
        ws["A1"].value = "HURRICANE SCENARIO ENGINE v2.0 - REPORTE"
        ws["A1"].font = XlFont(bold=True, size=14, color="1A5276")
        target = data.get("target")
        cascade = data.get("cascade", {})
        rows_data = [
            ("Fecha:", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Huracan:", target.track.name if target else "N/A"),
            ("Ano:", str(target.track.year) if target else ""),
            ("Region:", target.region.value if target else ""),
            ("Categoria:", str(target.category_at_closest) if target else ""),
            ("Viento:", "%d kt" % target.wind_at_closest if target else ""),
            ("Lat impacto:", "%.4f" % target.closest_point.lat if target else ""),
            ("Lon impacto:", "%.4f" % target.closest_point.lon if target else ""),
            ("Landfall:", "Si" if (target and target.landfall) else "No"),
            ("Dist costa:", "%.1f km" % target.closest_approach_km if target else ""),
            ("Provincias:", ", ".join(target.provinces_affected[:5]) if target else ""),
            ("Analogos:", str(len(data.get("analog_details", [])))),
            ("Horizontes:", ", ".join("%dh" % h for h in sorted(cascade.keys()))),
            ("Metodo:", "GMM (EM) + K-Means++ comparison"),
            ("Modelo pronostico:", "HURDAT2 Best Track (NHC)"),
        ]
        for i, (l, v) in enumerate(rows_data, 3):
            ws.cell(row=i, column=1, value=l).font = XlFont(bold=True)
            ws.cell(row=i, column=2, value=v)
        ws.column_dimensions["A"].width = 20; ws.column_dimensions["B"].width = 50

        # 2. Escenarios
        ws2 = wb.create_sheet("Escenarios por Horizonte")
        hdr(ws2, ["Horizonte(h)", "Escenario", "Etiqueta", "P(omega)", "Categoria",
                  "Viento(kt)", "D_omega", "Lat.Impacto", "Lon.Impacto",
                  "Lugar.Impacto", "Provincia", "Analogos", "Tam.cluster",
                  "Cat.prom", "Viento.prom", "Transit.prom(h)", "Ruido.horizonte"])
        r = 2
        for h in sorted(cascade.keys(), reverse=True):
            for s in cascade[h].scenarios:
                p = s.parameters
                vals = [h, "w%d"%s.id, s.label, round(s.probability,6), s.category,
                        s.max_wind_kt, round(s.demand_factor,4),
                        round(s.impact_lat, 4), round(s.impact_lon, 4),
                        s.impact_location, s.impact_province,
                        ", ".join(s.reference_storms[:4]),
                        p.get("cluster_size",""), p.get("avg_category",""),
                        p.get("avg_wind_kt",""), p.get("avg_transit_h",""),
                        p.get("horizon_noise","")]
                for c, v in enumerate(vals, 1):
                    ws2.cell(row=r, column=c, value=v).border = brd
                r += 1

        # 3. Convergencia
        ws3 = wb.create_sheet("Convergencia Bayesiana")
        prec = {72: 1.0, 48: 0.6, 36: 0.4, 24: 0.25, 12: 0.15}
        hdr(ws3, ["Horizonte(h)", "Entropia H(bits)", "P(1ro)", "P(2do)", "P(3ro)",
                  "Escenarios(P>0.01)", "Sigma^2"])
        r = 2
        for h in sorted(cascade.keys(), reverse=True):
            ss = cascade[h]
            ps = sorted([s.probability for s in ss.scenarios], reverse=True)
            ent = -sum(p*math.log2(p) for p in ps if p > 1e-15)
            active = sum(1 for p in ps if p > 0.01)
            vals = [h, round(ent,4),
                    round(ps[0],6) if len(ps)>0 else 0,
                    round(ps[1],6) if len(ps)>1 else 0,
                    round(ps[2],6) if len(ps)>2 else 0,
                    active, prec.get(h, 0.5)]
            for c, v in enumerate(vals, 1):
                ws3.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 4. Comparacion
        ws4 = wb.create_sheet("Comparacion Metodos")
        hdr(ws4, ["Metodo", "N.escenarios", "Silhouette", "BIC",
                  "Escenario.dominante", "P(dominante)", "Entropia"])
        r = 2
        for method, ss in data.get("compare", {}).items():
            ml = "GMM (EM)" if method == "gmm" else "K-Means++"
            best = max(ss.scenarios, key=lambda x: x.probability) if ss.scenarios else None
            ent = -sum(s.probability*math.log2(s.probability)
                       for s in ss.scenarios if s.probability > 1e-15)
            vals = [ml, ss.n_scenarios, round(ss.silhouette_score,4),
                    round(ss.bic,2) if ss.bic else "N/A",
                    "w%d" % best.id if best else "", round(best.probability,4) if best else 0,
                    round(ent,4)]
            for c, v in enumerate(vals, 1):
                ws4.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 5. Seleccion k
        ws5 = wb.create_sheet("Seleccion k")
        hdr(ws5, ["k", "Silhouette", "BIC", "Sil.Optimo", "BIC.Optimo"])
        k_sil = data.get("k_silhouettes", {}); k_bic = data.get("k_bics", {})
        bsk = max(k_sil, key=k_sil.get) if k_sil else None
        bbk = min(k_bic, key=k_bic.get) if k_bic else None
        r = 2
        for k in sorted(set(list(k_sil.keys())+list(k_bic.keys()))):
            vals = [k, round(k_sil.get(k,0),4), round(k_bic.get(k,0),2),
                    "***" if k==bsk else "", "***" if k==bbk else ""]
            for c, v in enumerate(vals, 1):
                ws5.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 6. Analogos
        ws6 = wb.create_sheet("Analogos Historicos")
        hdr(ws6, ["Nombre", "Ano", "Cat", "Viento(kt)", "Lat", "Lon", "Region",
                  "Landfall", "Dist(km)", "Transit(h)", "Rumbo(deg)", "Similitud", "Provincias"])
        r = 2
        for a in data.get("analog_details", []):
            vals = [a["name"], a["year"], a["category"], a["wind_kt"],
                    a["lat"], a["lon"], a["region"],
                    "Si" if a["landfall"] else "No",
                    a["distance_km"], a["transit_h"], a["bearing"],
                    a["similarity"], ", ".join(a["provinces"][:4])]
            for c, v in enumerate(vals, 1):
                ws6.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 7. Coordenadas
        ws7 = wb.create_sheet("Coordenadas Impacto")
        hdr(ws7, ["Huracan", "Ano", "Lat", "Lon", "Lat.Landfall", "Lon.Landfall",
                  "Region", "Cat", "Viento(kt)", "Dist.Costa(km)", "Modelo.Pronostico"])
        r = 2
        if target:
            lf = target.landfall_point
            vals = [target.track.name, target.track.year,
                    round(target.closest_point.lat,4), round(target.closest_point.lon,4),
                    round(lf.lat,4) if lf else "N/A", round(lf.lon,4) if lf else "N/A",
                    target.region.value, target.category_at_closest,
                    target.wind_at_closest, round(target.closest_approach_km,1),
                    "HURDAT2 Best Track (NHC)"]
            for c, v in enumerate(vals, 1):
                cell = ws7.cell(row=r, column=c, value=v)
                cell.border = brd; cell.font = XlFont(bold=True)
                cell.fill = PatternFill("solid", fgColor="D5E8D4")
            r += 1
        for a in data.get("analog_details", []):
            vals = [a["name"], a["year"], a["lat"], a["lon"], "-", "-",
                    a["region"], a["category"], a["wind_kt"], a["distance_km"],
                    "HURDAT2 Best Track (NHC)"]
            for c, v in enumerate(vals, 1):
                ws7.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 8. Metricas ML
        ws8 = wb.create_sheet("Metricas ML")
        ws8["A1"].value = "METRICAS DE MACHINE LEARNING"; ws8["A1"].font = XlFont(bold=True, size=12)
        sections = [
            (3, "1. GMM (EM)", [
                ("Algoritmo:", "Expectation-Maximization (Dempster, Laird & Rubin 1977)"),
                ("Inicializacion:", "K-Means++ warm start"),
                ("Convergencia:", "Delta log-likelihood < 1e-6 o 200 iter"),
                ("Regularizacion:", "Cov + 1e-6*I (estabilidad numerica)"),
                ("Seleccion modelo:", "BIC = -2*ln(L) + p*ln(n)"),
            ]),
            (10, "2. K-Means++", [
                ("Algoritmo:", "Lloyd + K-Means++ init (Arthur & Vassilvitskii 2007)"),
                ("Restarts:", "n_init=10"), ("Convergencia:", "atol=1e-8 o 200 iter"),
                ("Validacion:", "Silhouette Score (Rousseeuw 1987)"),
            ]),
            (16, "3. Bayesian Updating", [
                ("Formula:", "P(omega|h) = P(omega)*L(state|omega,h) / Z"),
                ("Likelihood:", "L = exp(-||state-mu||^2 / (2*sigma^2))"),
                ("sigma^2(72h):", "1.000"), ("sigma^2(48h):", "0.600"),
                ("sigma^2(36h):", "0.400"), ("sigma^2(24h):", "0.250"),
                ("sigma^2(12h):", "0.150"),
            ]),
            (25, "4. Feature Space (9-D)", [
                ("f1:", "Categoria (0-5)"), ("f2:", "Viento norm (wind/185)"),
                ("f3:", "Distancia norm (dist/500)"), ("f4:", "Landfall (0/1)"),
                ("f5:", "Transito norm (h/48)"), ("f6:", "Rumbo norm (bearing/360)"),
                ("f7:", "Region code (Occ=0, Cen=0.5, Ori=1)"),
                ("f8:", "Latitud norm x2 ((lat-19.8)/3.5)*2 [peso geografico]"),
                ("f9:", "Longitud norm x2 ((lon+85)/10.9)*2 [peso geografico]"),
            ]),
            (34, "5. Factor Demanda", [
                ("Formula:", "D = 0.6 + 0.15*avg_cat + 0.005*avg_transit"),
                ("Rango:", "[0.6, ~1.5]"),
                ("Uso:", "Multiplicador demanda evacuacion en PI^S"),
            ]),
        ]
        for start_row, title, params in sections:
            ws8.cell(row=start_row, column=1, value=title).font = XlFont(bold=True, size=11)
            for i, (l, v) in enumerate(params, start_row+1):
                ws8.cell(row=i, column=1, value=l).font = XlFont(bold=True)
                ws8.cell(row=i, column=2, value=v)
        ws8.column_dimensions["A"].width = 22; ws8.column_dimensions["B"].width = 60

        # 9. Impacto por Escenario
        ws9 = wb.create_sheet("Impacto por Escenario")
        hdr(ws9, ["Horizonte(h)", "Escenario", "P(omega)", "Categoria",
                  "Lat.Impacto", "Lon.Impacto", "Lugar.Impacto", "Provincia",
                  "Viento(kt)", "D_omega", "Dist.Localidad(km)", "Analogos"])
        r = 2
        for h in sorted(cascade.keys(), reverse=True):
            for s in cascade[h].scenarios:
                p = s.parameters
                vals = [h, "w%d"%s.id, round(s.probability, 6), s.category,
                        round(s.impact_lat, 4), round(s.impact_lon, 4),
                        s.impact_location, s.impact_province,
                        s.max_wind_kt, round(s.demand_factor, 4),
                        p.get("nearest_locality_km", ""),
                        ", ".join(s.reference_storms[:3])]
                for c, v in enumerate(vals, 1):
                    cell = ws9.cell(row=r, column=c, value=v)
                    cell.border = brd
                # Highlight most probable per horizon
                if s == max(cascade[h].scenarios, key=lambda x: x.probability):
                    for c in range(1, 13):
                        ws9.cell(row=r, column=c).fill = PatternFill("solid", fgColor="D5F5E3")
                r += 1
        ws9.column_dimensions["G"].width = 22; ws9.column_dimensions["H"].width = 20
        ws9.column_dimensions["L"].width = 30

        # 10. Convergencia P* Dominante
        ws10 = wb.create_sheet("Convergencia P dominante")
        hdr(ws10, ["Horizonte(h)", "P*(omega)", "Escenarios Activos(P>0.01)",
                   "Entropia H(bits)", "Escenario Dominante", "Categoria Dom."])
        r = 2
        for h in sorted(cascade.keys(), reverse=True):
            ss = cascade[h]
            ps = sorted([s.probability for s in ss.scenarios], reverse=True)
            ent = -sum(p*math.log2(p) for p in ps if p > 1e-15)
            if ss.scenarios:
                best = max(ss.scenarios, key=lambda x: x.probability)
                active = sum(1 for p in ps if p > 0.01)
                vals = [h, round(ps[0], 6), active, round(ent, 4),
                        "w%d" % best.id, best.category]
            else:
                # Region unreachable at this horizon — P=0, no dominant
                vals = [h, 0.0, 0, 0.0, "—", 0]
            for c, v in enumerate(vals, 1):
                ws10.cell(row=r, column=c, value=v).border = brd
            r += 1

        # 11. Perfil Viento por Horizonte
        ws11 = wb.create_sheet("Perfil Viento")
        hdr(ws11, ["Horizonte(h)", "Escenario", "Viento(kt)", "Categoria",
                   "P(omega)", "Ubicacion Impacto"])
        r = 2
        for h in sorted(cascade.keys(), reverse=True):
            for s in cascade[h].scenarios:
                vals = [h, "w%d" % s.id, s.max_wind_kt, s.category,
                        round(s.probability, 6), s.impact_location]
                for c, v in enumerate(vals, 1):
                    ws11.cell(row=r, column=c, value=v).border = brd
                r += 1

        # 12. P(ω|R,τ) — Condicionamiento Regional
        reg_table = data.get("regional_table")
        if reg_table:
            ws12 = wb.create_sheet("P(w|R,tau) Regional")
            ws12["A1"].value = "CONDICIONAMIENTO REGIONAL P(ω|R,τ)"
            ws12["A1"].font = XlFont(bold=True, size=12)
            ws12["A2"].value = "Huracán: %s | Impacto real: %s" % (
                reg_table.get("hurricane", ""), reg_table.get("impact_region", ""))
            ws12["A2"].font = XlFont(italic=True)

            # p* dominant table
            ws12["A4"].value = "P*(ω|R,τ) — Probabilidad dominante"
            ws12["A4"].font = XlFont(bold=True, size=11)
            hdr(ws12, ["Región"] + ["%dh" % h for h in reg_table["horizons"]], row=5)
            for i, reg in enumerate(reg_table["regions"]):
                ws12.cell(row=6+i, column=1, value=reg).font = XlFont(bold=True)
                ws12.cell(row=6+i, column=1).border = brd
                for j, h in enumerate(reg_table["horizons"]):
                    v = reg_table["p_dominant"][reg][h]
                    cell = ws12.cell(row=6+i, column=2+j, value=round(v, 6))
                    cell.border = brd
                    if v > 0.9:
                        cell.fill = PatternFill("solid", fgColor="D5F5E3")

            # Entropy table
            ws12.cell(row=10, column=1, value="H(ω|R,τ) — Entropía (bits)").font = XlFont(bold=True, size=11)
            hdr(ws12, ["Región"] + ["%dh" % h for h in reg_table["horizons"]], row=11)
            for i, reg in enumerate(reg_table["regions"]):
                ws12.cell(row=12+i, column=1, value=reg).font = XlFont(bold=True)
                ws12.cell(row=12+i, column=1).border = brd
                for j, h in enumerate(reg_table["horizons"]):
                    v = reg_table["entropy"][reg][h]
                    cell = ws12.cell(row=12+i, column=2+j, value=round(v, 4))
                    cell.border = brd

            # Distances table
            ws12.cell(row=16, column=1, value="Distancia huracán→región (km)").font = XlFont(bold=True, size=11)
            hdr(ws12, ["Región"] + ["%dh" % h for h in reg_table["horizons"]], row=17)
            for i, reg in enumerate(reg_table["regions"]):
                ws12.cell(row=18+i, column=1, value=reg).font = XlFont(bold=True)
                ws12.cell(row=18+i, column=1).border = brd
                for j, h in enumerate(reg_table["horizons"]):
                    v = reg_table["distances_to_regions"][reg][h]
                    ws12.cell(row=18+i, column=2+j, value=v).border = brd

            ws12.column_dimensions["A"].width = 18
            for col_i in range(2, 7):
                ws12.column_dimensions[get_column_letter(col_i)].width = 12

        wb.save(filepath)

# =============================================================================
# VENTANA PRINCIPAL
# =============================================================================

class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Modulo V - Generador de Escenarios de Huracan v2.2")
        self.setMinimumSize(1200, 800)
        if not ENGINE_OK:
            QMessageBox.critical(self, "Error",
                "No se pudo importar el motor:\n%s" % ENGINE_ERROR)
            sys.exit(1)
        self.engine = HurricaneScenarioEngine()
        self.resultado_actual = None
        self.cascada_actual = None
        self.full_analysis_data = None
        self.worker = None
        self._auto_syncing = False   # True while Tab 1 triggers background full_analysis
        self.meep_runner = MEEPRunner()  # MEEP - Seccion 3.3.6
        self.tab_meep = None             # se asigna en _init_ui
        self._init_ui()
        self._populate_storms()
        self.statusBar().showMessage(
            "Motor cargado: %d huracanes historicos" % self.engine.database_size)

    def _init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        self.setStyleSheet(STYLESHEET)
        ml = QVBoxLayout(central); ml.setContentsMargins(8,8,8,8); ml.setSpacing(6)

        # Header
        hf = QFrame()
        hf.setStyleSheet("QFrame{background-color:#1A5276;border-radius:6px;padding:8px;}")
        hl = QHBoxLayout(hf); hl.setContentsMargins(16,8,16,8)
        t = QLabel("  Modulo V: Generador de Escenarios Estocasticos de Huracan")
        t.setStyleSheet("color:white;font-size:16px;font-weight:bold;")
        hl.addWidget(t); hl.addStretch()
        st = QLabel("Cuba | %d huracanes | GMM/K-Means++ | Bayesian | MEEP | v2.3" % self.engine.database_size)
        st.setStyleSheet("color:#AED6F1;font-size:11px;"); hl.addWidget(st)
        ml.addWidget(hf)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_historico(), " 1. Analisis Historico ")
        # --- Pestana MEEP (Seccion 3.3.6) ---
        self.tab_meep = PoblacionExpuestaTab(self)
        self.tabs.addTab(self.tab_meep, " 2. Poblacion Expuesta ")
        self.tabs.addTab(self._tab_cascada(), " 3. Cascada Temporal ")
        self.tabs.addTab(self._tab_analysis(), " 4. Analisis y Reportes ")
        self.tabs.addTab(self._tab_realtime(), " 5. Tiempo Real NHC ")
        self.tabs.addTab(self._tab_catalogo(), " 6. Catalogo ")
        self.tabs.addTab(self._tab_database(), " 7. Base de Datos ")
        ml.addWidget(self.tabs, 1)

        self.progress = QProgressBar(); self.progress.setVisible(False)
        ml.addWidget(self.progress)
        self.setStatusBar(QStatusBar())

        # Menu
        menu = self.menuBar()
        arch = menu.addMenu("Archivo")
        a1 = QAction("Cargar HURDAT2...", self); a1.triggered.connect(self._load_hurdat2); arch.addAction(a1)
        arch.addSeparator()
        a2 = QAction("Salir", self); a2.triggered.connect(self.close); arch.addAction(a2)
        herr = menu.addMenu("Herramientas")
        a3 = QAction("Exportar Excel...", self); a3.triggered.connect(self._export_excel); herr.addAction(a3)
        a4 = QAction("Exportar PI^S JSON...", self); a4.triggered.connect(self._export_pis); herr.addAction(a4)

    # --- TAB 1 ---
    def _tab_historico(self):
        tab = QWidget(); layout = QHBoxLayout(tab)
        left = QGroupBox("Parametros"); left.setMaximumWidth(350)
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Huracan:"))
        self.combo_huracan = QComboBox()
        self.combo_huracan.currentIndexChanged.connect(self._on_hchange)
        ll.addWidget(self.combo_huracan)
        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setStyleSheet("background:#F8F9FA;border:1px solid #BDC3C7;border-radius:4px;padding:8px;font-size:11px;")
        ll.addWidget(self.lbl_info)
        ll.addWidget(QLabel("Region:"))
        self.combo_region = QComboBox(); self.combo_region.addItems(["(Auto)","Occidente","Centro","Oriente"])
        ll.addWidget(self.combo_region)
        ll.addWidget(QLabel("Horizonte:"))
        self.combo_h = QComboBox(); self.combo_h.addItems(["72h","48h","36h","24h","12h"]); self.combo_h.setCurrentIndex(1)
        self.combo_h.currentIndexChanged.connect(self._on_horizon_change)
        ll.addWidget(self.combo_h)
        ll.addWidget(QLabel("Metodo:"))
        self.combo_met = QComboBox(); self.combo_met.addItems(["GMM (EM)","K-Means++"])
        ll.addWidget(self.combo_met)
        ll.addWidget(QLabel("Escenarios (0=auto):"))
        self.spin_n = QSpinBox(); self.spin_n.setRange(0,8); self.spin_n.setValue(0)
        ll.addWidget(self.spin_n)
        ll.addSpacing(10)
        self.btn_gen = QPushButton("Generar Escenarios"); self.btn_gen.clicked.connect(self._run_analysis)
        ll.addWidget(self.btn_gen)
        self.btn_exp = QPushButton("Exportar PI^S (JSON)"); self.btn_exp.setObjectName("btnSuccess")
        self.btn_exp.clicked.connect(self._export_pis); self.btn_exp.setEnabled(False)
        ll.addWidget(self.btn_exp)
        ll.addStretch()
        layout.addWidget(left)

        right = QVBoxLayout()
        self.prob_bar = ProbabilityBar(); right.addWidget(self.prob_bar)
        self.tbl_sc = QTableWidget(); self.tbl_sc.setColumnCount(11)
        self.tbl_sc.setHorizontalHeaderLabels(["w","Etiqueta","P(w)","Cat","Viento(kt)","D_w",
            "Lat","Lon","Lugar Impacto","Analogos","Horizonte"])
        self.tbl_sc.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_sc.horizontalHeader().setSectionResizeMode(8, QHeaderView.ResizeMode.Stretch)
        self.tbl_sc.horizontalHeader().setSectionResizeMode(9, QHeaderView.ResizeMode.Stretch)
        self.tbl_sc.setAlternatingRowColors(True)
        right.addWidget(self.tbl_sc)

        g = QGroupBox("Coordenadas de Impacto y Referencia de Pronostico")
        gl = QVBoxLayout(g)
        self.tbl_coords = QTableWidget(); self.tbl_coords.setColumnCount(10)
        self.tbl_coords.setHorizontalHeaderLabels(
            ["Huracan","Ano","Lat","Lon","Region","Cat","Viento(kt)","Dist.Costa(km)","Landfall","Modelo Pronostico"])
        self.tbl_coords.horizontalHeader().setSectionResizeMode(9, QHeaderView.ResizeMode.Stretch)
        self.tbl_coords.setAlternatingRowColors(True); self.tbl_coords.setMaximumHeight(200)
        gl.addWidget(self.tbl_coords)
        right.addWidget(g)

        self.lbl_met = QLabel(""); self.lbl_met.setWordWrap(True)
        self.lbl_met.setStyleSheet("background:#F0F4F8;padding:8px;border-radius:4px;font-family:monospace;font-size:11px;")
        right.addWidget(self.lbl_met)
        layout.addLayout(right, 1)
        return tab

    # --- TAB 2 ---
    def _tab_cascada(self):
        tab = QWidget(); layout = QVBoxLayout(tab)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Huracan:"))
        self.combo_hc = QComboBox(); ctrl.addWidget(self.combo_hc)
        ctrl.addWidget(QLabel("Region:"))
        self.combo_rc = QComboBox(); self.combo_rc.addItems(["(Auto)","Occidente","Centro","Oriente"]); ctrl.addWidget(self.combo_rc)
        ctrl.addWidget(QLabel("Metodo:"))
        self.combo_mc = QComboBox(); self.combo_mc.addItems(["GMM (EM)","K-Means++"]); ctrl.addWidget(self.combo_mc)
        ctrl.addWidget(QLabel("Escenarios (0=auto):"))
        self.spin_nc = QSpinBox(); self.spin_nc.setRange(0, 8); self.spin_nc.setValue(0)
        self.spin_nc.setMaximumWidth(70); ctrl.addWidget(self.spin_nc)
        self.btn_cas = QPushButton("Generar Cascada (72-12h)"); self.btn_cas.clicked.connect(self._run_cascade)
        ctrl.addWidget(self.btn_cas)
        layout.addLayout(ctrl)
        sp = QSplitter(Qt.Orientation.Vertical)
        self.chart_conv = ChartLabel(); self.chart_conv.setMinimumHeight(300); sp.addWidget(self.chart_conv)
        self.tbl_cas = QTableWidget(); self.tbl_cas.setColumnCount(7)
        self.tbl_cas.setHorizontalHeaderLabels(["Horizonte","w","P(w)","Categoria","Viento(kt)","D_w","Entropia H"])
        self.tbl_cas.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_cas.setAlternatingRowColors(True); sp.addWidget(self.tbl_cas)
        sp.setSizes([350,350]); layout.addWidget(sp, 1)
        return tab

    # --- TAB 3 ---
    def _tab_analysis(self):
        tab = QWidget(); layout = QVBoxLayout(tab)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Huracan:"))
        self.combo_ha = QComboBox(); ctrl.addWidget(self.combo_ha)
        ctrl.addWidget(QLabel("Region:"))
        self.combo_ra = QComboBox(); self.combo_ra.addItems(["(Auto)","Occidente","Centro","Oriente"]); ctrl.addWidget(self.combo_ra)
        ctrl.addWidget(QLabel("Escenarios (0=auto):"))
        self.spin_na = QSpinBox(); self.spin_na.setRange(0, 8); self.spin_na.setValue(0)
        self.spin_na.setMaximumWidth(70); ctrl.addWidget(self.spin_na)
        self.btn_full = QPushButton("Ejecutar Analisis Completo"); self.btn_full.setObjectName("btnDanger")
        self.btn_full.clicked.connect(self._run_full); ctrl.addWidget(self.btn_full)
        self.btn_xlsx = QPushButton("Exportar Excel (.xlsx)"); self.btn_xlsx.setObjectName("btnSuccess")
        self.btn_xlsx.clicked.connect(self._export_excel); self.btn_xlsx.setEnabled(False); ctrl.addWidget(self.btn_xlsx)
        self.btn_jfull = QPushButton("Exportar JSON"); self.btn_jfull.setObjectName("btnWarning")
        self.btn_jfull.clicked.connect(self._export_json); self.btn_jfull.setEnabled(False); ctrl.addWidget(self.btn_jfull)
        layout.addLayout(ctrl)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        sc = QWidget(); grid = QGridLayout(sc); grid.setSpacing(8)
        self.chart_slots = {}
        names = [("prob","Distribucion de Probabilidad"),("bayes","Convergencia Bayesiana"),
                 ("ent","Entropia de Shannon"),("silk","Silhouette vs k"),
                 ("bick","BIC vs k"),("cmp","Comparacion de Metodos"),
                 ("heat","Mapa de Calor Categorias"),("dem","Factor de Demanda"),
                 ("impmap","Mapa de Impacto por Escenario"),("impcas","Evolucion Punto Impacto"),
                 ("radar","Perfil Multidimensional"),("pdom","Convergencia P* Dominante"),
                 ("viento","Perfil de Viento"),("andisp","Dispersión Análogos"),
                 ("regcond","P(ω|R,τ) Condicionamiento Regional")]
        for i, (key, title) in enumerate(names):
            gb = QGroupBox(title); gbl = QVBoxLayout(gb)
            cl = ChartLabel(); cl.setMinimumSize(420, 300); gbl.addWidget(cl)
            self.chart_slots[key] = cl; grid.addWidget(gb, i//2, i%2)
        scroll.setWidget(sc); layout.addWidget(scroll, 1)
        return tab

    # --- TAB 4 ---
    def _tab_realtime(self):
        tab = QWidget(); layout = QVBoxLayout(tab)
        ctrl = QHBoxLayout()
        self.btn_nhc = QPushButton("Consultar NHC Ahora"); self.btn_nhc.setObjectName("btnDanger")
        self.btn_nhc.clicked.connect(self._run_rt); ctrl.addWidget(self.btn_nhc)
        self.lbl_nhc = QLabel("No consultado"); ctrl.addWidget(self.lbl_nhc); ctrl.addStretch()
        layout.addLayout(ctrl)
        self.tbl_nhc = QTableWidget(); self.tbl_nhc.setColumnCount(8)
        self.tbl_nhc.setHorizontalHeaderLabels(["Nombre","Tipo","Cat","Lat","Lon","Viento(kt)","Dist Cuba(km)","Amenaza"])
        self.tbl_nhc.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl_nhc, 1)
        self.txt_adv = QTextEdit(); self.txt_adv.setReadOnly(True); self.txt_adv.setMaximumHeight(150)
        self.txt_adv.setPlaceholderText("Avisos NHC apareceran aqui.\nTemporada: Jun 1 - Nov 30.")
        layout.addWidget(self.txt_adv)
        return tab

    # --- TAB 5 ---
    def _tab_catalogo(self):
        tab = QWidget(); layout = QVBoxLayout(tab)
        sl = QHBoxLayout()
        cat = self.engine.storm_catalog
        lf = sum(1 for s in cat if s["landfall"])
        ymin = min(s["year"] for s in cat); ymax = max(s["year"] for s in cat)
        for label, value in [("Huracanes",str(self.engine.database_size)),("Landfalls",str(lf)),
                             ("Rango","%d-%d"%(ymin,ymax)),("Regiones","Occ|Cen|Ori")]:
            b = QGroupBox(label); bl = QVBoxLayout(b)
            l = QLabel(value); l.setObjectName("statLabel"); l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            bl.addWidget(l); sl.addWidget(b)
        layout.addLayout(sl)
        self.tbl_cat = QTableWidget(); self.tbl_cat.setColumnCount(8)
        self.tbl_cat.setHorizontalHeaderLabels(["Ano","Nombre","Cat","Region","Landfall","Dist(km)","Viento(kt)","Provincias"])
        self.tbl_cat.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.tbl_cat.setAlternatingRowColors(True); self._fill_cat()
        layout.addWidget(self.tbl_cat, 1)
        return tab

    # --- TAB 6: BASE DE DATOS ---
    def _tab_database(self):
        tab = QWidget(); layout = QVBoxLayout(tab)

        # --- Section 1: Status ---
        grp_status = QGroupBox("Estado de la Base de Datos")
        sl = QVBoxLayout(grp_status)
        self.lbl_db_status = QLabel("")
        self.lbl_db_status.setWordWrap(True)
        self.lbl_db_status.setStyleSheet(
            "background:#F8F9FA;border:1px solid #BDC3C7;border-radius:4px;padding:10px;font-size:11px;")
        self._refresh_db_status()
        sl.addWidget(self.lbl_db_status)
        layout.addWidget(grp_status)

        # --- Section 2: Sync NHC ---
        grp_sync = QGroupBox("Sincronizar con NHC (HURDAT2 Oficial)")
        sync_l = QVBoxLayout(grp_sync)
        sync_l.addWidget(QLabel(
            "Descarga el archivo HURDAT2 oficial del National Hurricane Center, "
            "filtra huracanes que afectan Cuba, y fusiona con la base actual. "
            "Los duplicados se ignoran automaticamente."))
        sync_btn_l = QHBoxLayout()
        self.btn_sync = QPushButton("Sincronizar NHC (Internet)")
        self.btn_sync.setObjectName("btnDanger"); self.btn_sync.clicked.connect(self._do_sync)
        sync_btn_l.addWidget(self.btn_sync)
        self.btn_save_db = QPushButton("Guardar BD Local")
        self.btn_save_db.setObjectName("btnSuccess"); self.btn_save_db.clicked.connect(self._do_save_db)
        sync_btn_l.addWidget(self.btn_save_db)
        self.btn_load_db = QPushButton("Cargar BD Local")
        self.btn_load_db.clicked.connect(self._do_load_db)
        sync_btn_l.addWidget(self.btn_load_db)
        sync_btn_l.addStretch()
        sync_l.addLayout(sync_btn_l)
        self.txt_sync_log = QTextEdit(); self.txt_sync_log.setReadOnly(True)
        self.txt_sync_log.setMaximumHeight(120)
        self.txt_sync_log.setPlaceholderText("Los resultados de sincronizacion apareceran aqui...")
        sync_l.addWidget(self.txt_sync_log)
        layout.addWidget(grp_sync)

        # --- Section 3: Manual entry ---
        grp_manual = QGroupBox("Agregar Huracan Manualmente")
        ml = QVBoxLayout(grp_manual)
        ml.addWidget(QLabel(
            "Para huracanes recientes aun no publicados en HURDAT2 (temporada actual). "
            "Ingrese los datos del track en formato: YYYYMMDD, HHMM, STATUS, LAT, LON, WIND_KT, PRESS_MB"))
        form = QGridLayout()
        form.addWidget(QLabel("ATCF ID:"), 0, 0)
        self.txt_atcf = QComboBox(); self.txt_atcf.setEditable(True)
        self.txt_atcf.setCurrentText("AL__2025")
        form.addWidget(self.txt_atcf, 0, 1)
        form.addWidget(QLabel("Nombre:"), 0, 2)
        self.txt_storm_name = QComboBox(); self.txt_storm_name.setEditable(True)
        form.addWidget(self.txt_storm_name, 0, 3)
        ml.addLayout(form)
        ml.addWidget(QLabel("Track points (una linea por punto, separados por coma):"))
        self.txt_track_points = QTextEdit()
        self.txt_track_points.setMaximumHeight(160)
        self.txt_track_points.setPlaceholderText(
            "20250912, 0000, HU, 18.0, -74.0, 85, 978\n"
            "20250912, 1200, HU, 19.0, -75.5, 95, 970\n"
            "20250913, 0000, HU, 20.0, -77.0, 110, 958\n"
            "20250913, 1200, HU, 20.8, -78.0, 120, 950\n"
            "20250914, 0000, HU, 21.5, -79.0, 125, 945\n"
            "20250914, 1200, HU, 22.5, -80.0, 115, 952\n"
            "20250915, 0000, HU, 23.5, -81.0, 100, 962\n"
            "20250915, 1200, TS, 24.5, -82.0, 60, 985")
        ml.addWidget(self.txt_track_points)
        btn_add_l = QHBoxLayout()
        self.btn_add_storm = QPushButton("Agregar a la Base de Datos")
        self.btn_add_storm.setObjectName("btnSuccess"); self.btn_add_storm.clicked.connect(self._do_add_storm)
        btn_add_l.addWidget(self.btn_add_storm)
        btn_add_l.addStretch()
        ml.addLayout(btn_add_l)
        self.txt_add_log = QTextEdit(); self.txt_add_log.setReadOnly(True)
        self.txt_add_log.setMaximumHeight(100)
        self.txt_add_log.setPlaceholderText("Resultado de la operacion...")
        ml.addWidget(self.txt_add_log)
        layout.addWidget(grp_manual)

        layout.addStretch()
        return tab

    def _refresh_db_status(self):
        rpt = self.engine.db_report()
        yr = rpt.get("year_range", (0, 0))
        regions = rpt.get("regions", {})
        cats = rpt.get("categories", {})
        cat_str = ", ".join("Cat%d: %d" % (c, n) for c, n in sorted(cats.items()))
        reg_str = ", ".join("%s: %d" % (r, n) for r, n in regions.items())
        db_path = DatabaseManager.DEFAULT_DB_PATH
        local_exists = os.path.exists(db_path)
        local_info = ""
        if local_exists:
            import json as _j
            with open(db_path, "r") as _f:
                meta = _j.load(_f).get("metadata", {})
            local_info = "  Archivo local: %s (actualizado: %s)" % (
                db_path, meta.get("last_sync", meta.get("saved", "?")))
        else:
            local_info = "  Sin archivo local (usando base embebida)"
        self.lbl_db_status.setText(
            "<b>Huracanes sobre Cuba:</b> %d<br>"
            "<b>Rango:</b> %d - %d<br>"
            "<b>Regiones:</b> %s<br>"
            "<b>Categorias:</b> %s<br>"
            "<b>Landfalls:</b> %d<br>"
            "<b>Persistencia:</b> %s" % (
                rpt["n_storms"], yr[0], yr[1], reg_str, cat_str,
                rpt["landfalls"], local_info))

    def _do_sync(self):
        self.btn_sync.setEnabled(False)
        self.txt_sync_log.setPlainText("Descargando HURDAT2 de NHC...\nURL: %s\n" %
            DatabaseManager.get_nhc_hurdat2_url())
        QApplication.processEvents()
        try:
            rpt = self.engine.sync_nhc()
            if rpt.get("error"):
                self.txt_sync_log.append("ERROR: %s" % rpt["error"])
            else:
                self.txt_sync_log.append("Sincronizacion exitosa:")
                self.txt_sync_log.append("  Tormentas en HURDAT2: %d" % rpt["nhc_total"])
                self.txt_sync_log.append("  Afectan Cuba: %d" % rpt["nhc_cuba"])
                self.txt_sync_log.append("  Nuevas agregadas: %d" % rpt["new_added"])
                self.txt_sync_log.append("  Duplicadas ignoradas: %d" % rpt["duplicates_skipped"])
                self.txt_sync_log.append("  BD total ahora: %d" % rpt.get("db_size_after", "?"))
                self.txt_sync_log.append("  Guardado en: %s" % rpt.get("saved_to", "?"))
                self._refresh_all()
        except Exception as e:
            self.txt_sync_log.append("EXCEPCION: %s" % str(e))
        self.btn_sync.setEnabled(True)

    def _do_save_db(self):
        fp, _ = QFileDialog.getSaveFileName(self, "Guardar BD",
            DatabaseManager.DEFAULT_DB_PATH, "JSON (*.json)")
        if not fp: return
        try:
            msg = self.engine.save_local_db(fp)
            self.txt_sync_log.setPlainText(msg)
            self._refresh_db_status()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _do_load_db(self):
        fp, _ = QFileDialog.getOpenFileName(self, "Cargar BD", "", "JSON (*.json)")
        if not fp: return
        try:
            msg = self.engine.load_local_db(fp)
            self.txt_sync_log.setPlainText(msg)
            self._refresh_all()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _do_add_storm(self):
        atcf = self.txt_atcf.currentText().strip()
        name = self.txt_storm_name.currentText().strip()
        if not atcf or not name:
            self.txt_add_log.setPlainText("ERROR: ATCF ID y Nombre son obligatorios")
            return
        raw = self.txt_track_points.toPlainText().strip()
        if not raw:
            self.txt_add_log.setPlainText("ERROR: Ingrese al menos 2 puntos de track")
            return
        track_points = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line: continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 7:
                self.txt_add_log.setPlainText(
                    "ERROR en linea: %s\nSe esperan 7 campos separados por coma" % line)
                return
            try:
                track_points.append((
                    parts[0], parts[1], parts[2],
                    float(parts[3]), float(parts[4]),
                    int(parts[5]), int(parts[6]),
                ))
            except ValueError as e:
                self.txt_add_log.setPlainText("ERROR parseando: %s\n%s" % (line, e))
                return
        try:
            msg = self.engine.add_storm(atcf, name, track_points)
            self.txt_add_log.setPlainText(msg)
            if msg.startswith("OK") or msg.startswith("ADVERTENCIA"):
                self._refresh_all()
        except Exception as e:
            self.txt_add_log.setPlainText("EXCEPCION: %s" % str(e))

    def _refresh_all(self):
        """Refresh all combos and tables after DB change."""
        for c in [self.combo_huracan, self.combo_hc, self.combo_ha]: c.clear()
        self._populate_storms()
        self._fill_cat()
        self._refresh_db_status()
        self.statusBar().showMessage("BD actualizada: %d huracanes" % self.engine.database_size)

    # --- POPULATE ---
    def _populate_storms(self):
        items = []
        for s in self.engine.storm_catalog:
            items.append("%s (%d) - Cat %d %s" % (s['name'], s['year'], s['category'], s['region']))
        for c in [self.combo_huracan, self.combo_hc, self.combo_ha]:
            c.addItems(items)
        if items: self._on_hchange(0)

    def _on_hchange(self, idx):
        if idx < 0: return
        cat = self.engine.storm_catalog
        if idx >= len(cat): return
        s = cat[idx]; imp = self.engine.generator.impacts[idx]
        lf_txt = '<span style="color:red;">LANDFALL</span>' if s['landfall'] else 'Sin landfall'
        prov = ', '.join(s['provinces'][:4])
        prov_etc = '...' if len(s['provinces']) > 4 else ''
        self.lbl_info.setText(
            "<b>%s (%d)</b><br>Cat: <b>%d</b> (%d kt)<br>Region: <b>%s</b><br>"
            "%s - %.0f km<br>Lat: <b>%.2f</b> Lon: <b>%.2f</b><br>"
            "Prov: %s%s<br>Transito: %.0fh | Rumbo: %.0f deg<br>"
            "<b>HURDAT2 Best Track (NHC)</b>" % (
                s['name'], s['year'], s['category'], s['wind_kt'], s['region'],
                lf_txt, s['closest_km'], imp.closest_point.lat, imp.closest_point.lon,
                prov, prov_etc, imp.transit_hours, imp.entry_bearing))

    def _fill_cat(self):
        cat = self.engine.storm_catalog; self.tbl_cat.setRowCount(len(cat))
        for i, s in enumerate(cat):
            self.tbl_cat.setItem(i, 0, QTableWidgetItem(str(s["year"])))
            self.tbl_cat.setItem(i, 1, QTableWidgetItem(s["name"]))
            ci = QTableWidgetItem(category_label(s["category"]))
            ci.setBackground(QColor(CAT_COLORS.get(s["category"], "#CCC")))
            self.tbl_cat.setItem(i, 2, ci)
            self.tbl_cat.setItem(i, 3, QTableWidgetItem(s["region"]))
            self.tbl_cat.setItem(i, 4, QTableWidgetItem("SI" if s["landfall"] else ""))
            self.tbl_cat.setItem(i, 5, QTableWidgetItem("%.0f" % s['closest_km']))
            self.tbl_cat.setItem(i, 6, QTableWidgetItem(str(s["wind_kt"])))
            self.tbl_cat.setItem(i, 7, QTableWidgetItem(", ".join(s["provinces"][:3])))

    # --- HELPERS ---
    def _sname(self, c):
        t = c.currentText(); return t.split(" (")[0] if " (" in t else t
    def _reg(self, c):
        r = c.currentText(); return None if r == "(Auto)" else r
    def _met(self, c):
        return "gmm" if "GMM" in c.currentText() else "kmeans"
    def _hor(self):
        return int(self.combo_h.currentText().replace("h",""))

    # --- ACTIONS ---
    def _run_analysis(self):
        p = {"hurricane_name": self._sname(self.combo_huracan), "horizon": self._hor(),
             "region": self._reg(self.combo_region), "method": self._met(self.combo_met)}
        n = self.spin_n.value()
        if n > 0: p["n_scenarios"] = n
        self._start("analyze", p)

    def _run_cascade(self):
        p = {"hurricane_name": self._sname(self.combo_hc),
             "region": self._reg(self.combo_rc), "method": self._met(self.combo_mc)}
        n = self.spin_nc.value()
        if n > 0: p["n_scenarios"] = n
        self._start("cascade", p)

    def _run_full(self):
        p = {"hurricane_name": self._sname(self.combo_ha),
             "region": self._reg(self.combo_ra),
             "horizon": self._hor(),                  # Tab 1 selected horizon
             "method": self._met(self.combo_met)}     # Tab 1 selected method
        n = self.spin_na.value()
        if n > 0: p["n_scenarios"] = n
        self._start("full_analysis", p)

    def _run_rt(self):
        self._start("realtime", {})

    def _start(self, task, params):
        self.progress.setVisible(True); self.progress.setValue(0)
        for b in [self.btn_gen, self.btn_cas, self.btn_full]: b.setEnabled(False)
        self.worker = WorkerThread(self.engine, task, params)
        self.worker.progress.connect(lambda m,v: (self.progress.setValue(v), self.statusBar().showMessage(m)))
        self.worker.finished.connect(self._done)
        self.worker.error.connect(self._err)
        self.worker.start()

    def _err(self, msg):
        self.progress.setVisible(False); self._enbtn()
        QMessageBox.warning(self, "Error", msg)

    def _enbtn(self):
        for b in [self.btn_gen, self.btn_cas, self.btn_full]: b.setEnabled(True)

    def _done(self, result):
        self.progress.setVisible(False); self._enbtn()
        if isinstance(result, ScenarioSet):
            self.resultado_actual = result; self._show_sc(result); self._show_coords(result)
            self.btn_exp.setEnabled(True)
            # --- Ejecutar MEEP automaticamente (Seccion 3.3.6) ---
            if self.meep_runner.disponible and self.tab_meep is not None:
                res_meep = self.meep_runner.ejecutar(result)
                self.tab_meep.actualizar(res_meep, result)
            self._sync_tabs_from_hist()          # sync + auto-run full_analysis
        elif isinstance(result, dict) and result.get("type") == "full_analysis":
            self.full_analysis_data = result; self.cascada_actual = result["cascade"]
            self._show_cascade(result["cascade"])
            self._show_charts(result, switch_tab=not self._auto_syncing)
            self._auto_syncing = False
            self.btn_xlsx.setEnabled(True); self.btn_jfull.setEnabled(True)
        elif isinstance(result, dict) and all(isinstance(v, ScenarioSet) for v in result.values()):
            self.cascada_actual = result; self._show_cascade(result)
        elif isinstance(result, list):
            self._show_rt(result)

    def _sync_tabs_from_hist(self):
        """Propagate Tab 1 selections to Tabs 2 and 3, then auto-run full_analysis
        so that when the user navigates to those tabs the results are already there."""
        idx   = self.combo_huracan.currentIndex()
        reg_i = self.combo_region.currentIndex()
        met_i = self.combo_met.currentIndex()
        n_val = self.spin_n.value()
        # Tab 2
        self.combo_hc.setCurrentIndex(idx)
        self.combo_rc.setCurrentIndex(reg_i)
        self.combo_mc.setCurrentIndex(met_i)
        self.spin_nc.setValue(n_val)
        # Tab 3
        self.combo_ha.setCurrentIndex(idx)
        self.combo_ra.setCurrentIndex(reg_i)
        self.spin_na.setValue(n_val)
        # Auto-run full analysis in background (populates Tabs 2 and 3)
        # switch_tab is suppressed so the user stays on Tab 1
        self._auto_syncing = True
        self._run_full()

    def _on_horizon_change(self, idx):
        """Dynamically update the horizon-specific charts in Tab 3 when the
        user changes the horizon selector in Tab 1, without re-running anything.
        Requires full_analysis_data (populated by the background auto-run)."""
        if not self.full_analysis_data:
            return
        cascade = self.full_analysis_data["cascade"]
        h_sel = self._hor()
        ss_h = cascade.get(h_sel, cascade.get(48, list(cascade.values())[0]))
        coast = CUBA_COASTLINE_POINTS if ENGINE_OK else None
        horizon_figs = {
            "prob":   Charts.prob_dist(ss_h),
            "impmap": Charts.impact_map(ss_h, coast),
            "radar":  Charts.radar_escenarios(ss_h),
        }
        for key, fig in horizon_figs.items():
            if key in self.chart_slots:
                self.chart_slots[key].set_figure(fig)
        self.statusBar().showMessage(
            "Horizonte → %dh: gráficas prob/impacto/radar actualizadas." % h_sel)

    # --- DISPLAY ---
    def _show_sc(self, ss):
        self.prob_bar.set_data(ss.scenarios)
        self.tbl_sc.setRowCount(len(ss.scenarios))
        for i, s in enumerate(ss.scenarios):
            self.tbl_sc.setItem(i, 0, QTableWidgetItem("w%d" % s.id))
            self.tbl_sc.setItem(i, 1, QTableWidgetItem(s.label))
            pi = QTableWidgetItem("%.4f" % s.probability)
            pi.setTextAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
            self.tbl_sc.setItem(i, 2, pi)
            ci = QTableWidgetItem(category_label(s.category))
            ci.setBackground(QColor(CAT_COLORS.get(s.category, "#CCC")))
            self.tbl_sc.setItem(i, 3, ci)
            self.tbl_sc.setItem(i, 4, QTableWidgetItem(str(s.max_wind_kt)))
            di = QTableWidgetItem("%.3f" % s.demand_factor)
            di.setTextAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
            self.tbl_sc.setItem(i, 5, di)
            # Impact coordinates and location
            self.tbl_sc.setItem(i, 6, QTableWidgetItem("%.4f" % s.impact_lat))
            self.tbl_sc.setItem(i, 7, QTableWidgetItem("%.4f" % s.impact_lon))
            loc_txt = s.impact_location
            if s.impact_province:
                loc_txt += " (%s)" % s.impact_province
            self.tbl_sc.setItem(i, 8, QTableWidgetItem(loc_txt))
            self.tbl_sc.setItem(i, 9, QTableWidgetItem(", ".join(s.reference_storms[:3])))
            self.tbl_sc.setItem(i, 10, QTableWidgetItem("%dh" % s.horizon_hours))
        ent = -sum(s.probability*math.log2(s.probability) for s in ss.scenarios if s.probability > 0)
        bic_txt = "BIC: %.1f | " % ss.bic if ss.bic else ""

        # Special message when the requested region is physically unreachable
        # at horizon τ (scenarios list is empty, ΣP = 0).
        if not ss.scenarios:
            self.lbl_met.setText(
                "%s (%d) | %s | %dh | %s | P(impacto | R, τ) ≈ 0  —  "
                "Región fuera del cono de pronóstico a τ=%dh "
                "(huracán fuera del alcance físico)." % (
                    ss.hurricane_name, ss.hurricane_year, ss.target_region.value,
                    ss.horizon_hours, ss.clustering_method, ss.horizon_hours))
        else:
            self.lbl_met.setText(
                "%s (%d) | %s | %dh | %s | Analogos: %d | Sil: %.3f | %sH=%.3f bits | SumP=%.6f" % (
                    ss.hurricane_name, ss.hurricane_year, ss.target_region.value,
                    ss.horizon_hours, ss.clustering_method, ss.n_analogs_used,
                    ss.silhouette_score, bic_txt, ent, ss.probability_sum))

    def _show_coords(self, ss):
        target = None
        for imp in self.engine.generator.impacts:
            if imp.track.name.upper() == ss.hurricane_name.upper():
                target = imp; break
        analogs = self.engine.generator.find_analogs(ss.hurricane_name, n_analogs=15)
        all_imp = []
        if target: all_imp.append((">>> " + target.track.name, target, True))
        for a, sim in analogs: all_imp.append((a.track.name, a, False))
        self.tbl_coords.setRowCount(len(all_imp))
        for i, (name, imp, is_t) in enumerate(all_imp):
            self.tbl_coords.setItem(i, 0, QTableWidgetItem(name))
            self.tbl_coords.setItem(i, 1, QTableWidgetItem(str(imp.track.year)))
            self.tbl_coords.setItem(i, 2, QTableWidgetItem("%.4f" % imp.closest_point.lat))
            self.tbl_coords.setItem(i, 3, QTableWidgetItem("%.4f" % imp.closest_point.lon))
            self.tbl_coords.setItem(i, 4, QTableWidgetItem(imp.region.value))
            ci = QTableWidgetItem(category_label(imp.category_at_closest))
            ci.setBackground(QColor(CAT_COLORS.get(imp.category_at_closest, "#CCC")))
            self.tbl_coords.setItem(i, 5, ci)
            self.tbl_coords.setItem(i, 6, QTableWidgetItem(str(imp.wind_at_closest)))
            self.tbl_coords.setItem(i, 7, QTableWidgetItem("%.1f" % imp.closest_approach_km))
            self.tbl_coords.setItem(i, 8, QTableWidgetItem("SI" if imp.landfall else "NO"))
            self.tbl_coords.setItem(i, 9, QTableWidgetItem("HURDAT2 Best Track (NHC)"))
            if is_t:
                for c in range(10):
                    cell = self.tbl_coords.item(i, c)
                    if cell:
                        cell.setBackground(QColor("#D5E8D4"))
                        cell.setFont(QFont("Arial", 9, QFont.Weight.Bold))

    def _show_cascade(self, cascade):
        fig = Charts.bayesian(cascade); self.chart_conv.set_figure(fig)
        rows = []
        for h in sorted(cascade.keys(), reverse=True):
            ss = cascade[h]
            ent = -sum(s.probability*math.log2(s.probability) for s in ss.scenarios if s.probability > 1e-15)
            for s in ss.scenarios: rows.append((h, s, ent))
        self.tbl_cas.setRowCount(len(rows))
        for i, (h, s, ent) in enumerate(rows):
            hi = QTableWidgetItem("%dh" % h); hi.setBackground(QColor(HORIZON_COLORS.get(h, "#CCC")))
            self.tbl_cas.setItem(i, 0, hi)
            self.tbl_cas.setItem(i, 1, QTableWidgetItem("w%d" % s.id))
            pi = QTableWidgetItem("%.4f" % s.probability)
            pi.setTextAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
            self.tbl_cas.setItem(i, 2, pi)
            ci = QTableWidgetItem(category_label(s.category))
            ci.setBackground(QColor(CAT_COLORS.get(s.category, "#CCC")))
            self.tbl_cas.setItem(i, 3, ci)
            self.tbl_cas.setItem(i, 4, QTableWidgetItem(str(s.max_wind_kt)))
            self.tbl_cas.setItem(i, 5, QTableWidgetItem("%.3f" % s.demand_factor))
            self.tbl_cas.setItem(i, 6, QTableWidgetItem("%.3f" % ent))

    def _show_charts(self, data, switch_tab=True):
        cascade = data["cascade"]; compare = data["compare"]
        k_sil = data["k_silhouettes"]; k_bic = data["k_bics"]
        analog_details = data.get("analog_details", [])
        target = data.get("target")
        reg_table = data.get("regional_table")
        # ref_horizon: stored by WorkerThread from Tab 1's selection
        ref_horizon = data.get("ref_horizon", 48)
        # Use the horizon currently selected in Tab 1 for horizon-specific charts
        h_sel = self._hor() if hasattr(self, 'combo_h') else ref_horizon
        ss_h = cascade.get(h_sel, cascade.get(48, list(cascade.values())[0]))
        coast = None
        if ENGINE_OK:
            coast = CUBA_COASTLINE_POINTS
        figs = {"prob": Charts.prob_dist(ss_h), "bayes": Charts.bayesian(cascade),
                "ent": Charts.entropy(cascade), "silk": Charts.sil_k(k_sil),
                "bick": Charts.bic_k(k_bic),
                "cmp": Charts.method_cmp(compare, horizon=ref_horizon),  # ← actual horizon
                "heat": Charts.cat_heat(cascade), "dem": Charts.demand(cascade),
                "impmap": Charts.impact_map(ss_h, coast),
                "impcas": Charts.impact_cascade(cascade, coast),
                "radar": Charts.radar_escenarios(ss_h),
                "pdom": Charts.convergencia_pdom(cascade),
                "viento": Charts.perfil_viento(cascade),
                "andisp": Charts.analogos_mapa(analog_details, target, coast),
                "regcond": Charts.regional_conditioning(reg_table)}
        for key, fig in figs.items():
            if key in self.chart_slots: self.chart_slots[key].set_figure(fig)
        if switch_tab:
            self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage("Analisis completo: 15 graficos + P(ω|R,τ). Listo para exportar.")

    def _show_rt(self, storms):
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        if not storms:
            self.lbl_nhc.setText("Sin amenazas - %s" % now)
            self.lbl_nhc.setStyleSheet("color:#27AE60;font-weight:bold;")
            self.tbl_nhc.setRowCount(0)
            self.txt_adv.setPlainText("NHC: %s\nSin ciclones activos amenazando Cuba." % now)
            return
        self.lbl_nhc.setText("%d amenaza(s) - %s" % (len(storms), now))
        self.lbl_nhc.setStyleSheet("color:#E74C3C;font-weight:bold;")
        self.tbl_nhc.setRowCount(len(storms))
        for i, s in enumerate(storms):
            self.tbl_nhc.setItem(i, 0, QTableWidgetItem(s.get("name","?")))
            self.tbl_nhc.setItem(i, 1, QTableWidgetItem(s.get("type","?")))
            cat = s.get("category", -1)
            ci = QTableWidgetItem(category_label(cat))
            ci.setBackground(QColor(CAT_COLORS.get(cat, "#CCC")))
            self.tbl_nhc.setItem(i, 2, ci)
            self.tbl_nhc.setItem(i, 3, QTableWidgetItem("%.1f" % s.get("lat",0)))
            self.tbl_nhc.setItem(i, 4, QTableWidgetItem("%.1f" % s.get("lon",0)))
            self.tbl_nhc.setItem(i, 5, QTableWidgetItem(str(s.get("wind_kt",0))))
            self.tbl_nhc.setItem(i, 6, QTableWidgetItem(str(s.get("distance_to_cuba_km","?"))))
            thr = s.get("threat_level","?")
            ti = QTableWidgetItem(thr)
            tc = {"ALTO":"#E74C3C","MEDIO":"#F39C12","BAJO":"#27AE60"}.get(thr, "#CCC")
            ti.setBackground(QColor(tc)); ti.setForeground(QColor("white"))
            self.tbl_nhc.setItem(i, 7, ti)

    # --- EXPORTS ---
    def _export_pis(self):
        if not self.resultado_actual:
            QMessageBox.information(self, "Info", "Primero genere escenarios."); return
        fp, _ = QFileDialog.getSaveFileName(self, "Exportar PI^S", "scenarios_PIS.json", "JSON (*.json)")
        if not fp: return
        ss = self.resultado_actual
        d = {"n_scenarios": ss.n_scenarios, "hurricane": ss.hurricane_name,
             "year": ss.hurricane_year, "horizon_hours": ss.horizon_hours,
             "region": ss.target_region.value,
             "scenarios": [s.to_dict() for s in ss.scenarios]}
        with open(fp, "w", encoding="utf-8") as f: json.dump(d, f, indent=2, ensure_ascii=False)
        self.statusBar().showMessage("Exportado: %s" % fp)

    def _export_excel(self):
        if not self.full_analysis_data:
            QMessageBox.information(self, "Info", "Primero ejecute Analisis Completo (pestana 3)."); return
        if not EXCEL_OK:
            QMessageBox.warning(self, "Error", "Instale openpyxl: pip install openpyxl"); return
        fp, _ = QFileDialog.getSaveFileName(self, "Exportar Excel", "hurricane_analysis.xlsx", "Excel (*.xlsx)")
        if not fp: return
        try:
            ExcelExporter.export(fp, self.full_analysis_data)
            self.statusBar().showMessage("Excel: %s (9 hojas)" % fp)
            QMessageBox.information(self, "OK",
                "Excel generado con 9 hojas:\n1.Resumen\n2.Escenarios\n3.Convergencia\n"
                "4.Comparacion\n5.Seleccion k\n6.Analogos\n7.Coordenadas\n8.Metricas ML\n"
                "9.Impacto por Escenario\n\n%s" % fp)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _export_json(self):
        if not self.full_analysis_data:
            QMessageBox.information(self, "Info", "Ejecute Analisis Completo."); return
        fp, _ = QFileDialog.getSaveFileName(self, "JSON", "full_analysis.json", "JSON (*.json)")
        if not fp: return
        d = self.full_analysis_data
        out = {"cascade": {str(h): ss.to_dict() for h, ss in d["cascade"].items()},
               "compare": {m: ss.to_dict() for m, ss in d["compare"].items()},
               "k_silhouettes": d["k_silhouettes"],
               "k_bics": {str(k): v for k, v in d["k_bics"].items()},
               "analog_details": d["analog_details"]}
        with open(fp, "w", encoding="utf-8") as f: json.dump(out, f, indent=2, ensure_ascii=False, default=str)
        self.statusBar().showMessage("JSON: %s" % fp)

    def _load_hurdat2(self):
        fp, _ = QFileDialog.getOpenFileName(self, "HURDAT2", "", "Text (*.txt);;All (*)")
        if not fp: return
        try:
            self.engine = HurricaneScenarioEngine(hurdat2_path=fp)
            for c in [self.combo_huracan, self.combo_hc, self.combo_ha]: c.clear()
            self._populate_storms(); self._fill_cat()
            self.statusBar().showMessage("HURDAT2: %d huracanes" % self.engine.database_size)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))


def main():
    app = QApplication(sys.argv); app.setStyle("Fusion")
    p = app.palette()
    p.setColor(QPalette.ColorRole.Window, QColor("#F0F4F8"))
    p.setColor(QPalette.ColorRole.WindowText, QColor("#2C3E50"))
    app.setPalette(p)
    w = VentanaPrincipal(); w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()