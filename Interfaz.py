"""
═══════════════════════════════════════════════════════════════════════════════
INTERFAZ.PY - SISTEMA INTEGRADO DE PLANIFICACIÓN DE EVACUACIÓN
═══════════════════════════════════════════════════════════════════════════════

ARQUITECTURA MODULAR:
    ┌─────────────────────────────────────────────────────────────┐
    │  VENTANA PRINCIPAL (MainFrame)                              │
    │  ├── Menú: Archivo | Módulos | Análisis | Ayuda            │
    │  └── Panel central de bienvenida                            │
    └─────────────────────────────────────────────────────────────┘
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
    ┌─────────┐         ┌─────────┐         ┌─────────┐
    │ MÓDULO  │         │ MÓDULO  │         │ MÓDULO  │
    │   I     │────────▶│   II    │────────▶│   III   │
    │  (PI^D) │         │(PII^D)  │         │ (PI^S)  │
    └─────────┘         └─────────┘         └─────────┘
        │                    │                    │
        └────────────────────┴────────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  ALMACENAMIENTO   │
                    │   casos.json      │
                    └───────────────────┘

MÓDULO I - DETERMINISTA (PI^D):
    ✓ Configuración de red A→R→F
    ✓ Geocoding integrado (búsqueda de coordenadas)
    ✓ Cálculo automático de distancias Haversine
    ✓ Visualización de grafo en mapa ANTES de optimizar
    ✓ Tabla editable para familias y capacidades
    ✓ Resolución del modelo de optimización
    ✓ Exportación: JSON, Excel, PDF
    ✓ Importación de casos previos

TECNOLOGÍAS:
    - wxPython: Interfaz gráfica multiplataforma
    - Folium: Mapas interactivos
    - geopy: Geocoding (Nominatim)
    - OR-Tools: Optimización
    - openpyxl: Exportación Excel
    - reportlab: Generación PDF
    - Nuitka: Compilación a ejecutable

AUTOR: Asere
VERSIÓN: 1.0.0
FECHA: Diciembre 2025
═══════════════════════════════════════════════════════════════════════════════
"""
INTERFAZ_VERSION = "2026-10-18 · W≤F · ζ por γ · N/R/ARO + reprogramación cruzada simétrica · ResumenTesis"
print(f"🟢 Interfaz.py versión {INTERFAZ_VERSION}")


import wx
import wx.lib.scrolledpanel
import wx.grid

# Módulo IA deshabilitado
MODULO_IA_DISPONIBLE = False
import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import webbrowser
import tempfile
import numpy as np

# Importaciones opcionales con manejo de errores
try:
    from geopy.geocoders import Nominatim
    GEOPY_AVAILABLE = True
except ImportError:
    GEOPY_AVAILABLE = False
    print("⚠️  geopy no disponible. Instalar: pip install geopy")

try:
    import folium
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    print("⚠️  folium no disponible. Instalar: pip install folium")

try:
    from ortools.linear_solver import pywraplp
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False
    print("⚠️  OR-Tools no disponible. Instalar: pip install ortools")

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False
    print("⚠️  openpyxl no disponible. Instalar: pip install openpyxl")

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠️  reportlab no disponible. Instalar: pip install reportlab")

# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO ARO (Adaptive Robust Optimization)
# ═══════════════════════════════════════════════════════════════════════════
try:
    from PII_Flota_Asig_Robusta_ARO import (
        PII_Flota_Asig_Robusta_ARO,
        ResultadosARO,
        ComparadorStaticVsARO
    )
    ARO_DISPONIBLE = True
except ImportError:
    ARO_DISPONIBLE = False
    print("⚠️  Módulo ARO no disponible - PII_Flota_Asig_Robusta_ARO.py no encontrado")


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTES Y CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════

ARCHIVO_CASOS = "casos_evacuacion.json"
CARPETA_REPORTES = "reportes"
VERSION = "1.0.0"

# Colores del tema
COLOR_PRIMARIO = wx.Colour(41, 128, 185)  # Azul profesional
COLOR_SECUNDARIO = wx.Colour(52, 152, 219)
COLOR_EXITO = wx.Colour(46, 204, 113)
COLOR_ADVERTENCIA = wx.Colour(241, 196, 15)
COLOR_PELIGRO = wx.Colour(231, 76, 60)
COLOR_FONDO = wx.Colour(236, 240, 241)

# Símbolos para tipos de nodos
SIMBOLOS_NODOS = {
    'A': '🟢',  # Origen (verde)
    'R': '🟠',  # Tránsito (naranja)
    'F': '🔵'   # Refugio (azul)
}


# ═══════════════════════════════════════════════════════════════════════════
# SERVICIOS: GEOCODING Y CÁLCULO DE DISTANCIAS
# ═══════════════════════════════════════════════════════════════════════════

class ServicioGeocoding:
    """
    Servicio de geocodificación usando Nominatim (OpenStreetMap).
    Permite buscar coordenadas por nombre de lugar.
    """
    
    def __init__(self):
        self.geocoder = None
        if GEOPY_AVAILABLE:
            self.geocoder = Nominatim(user_agent="sistema_evacuacion_v1", timeout=10)
        self.cache = {}
    
    def buscar_coordenadas(self, direccion: str) -> Optional[Dict]:
        """
        Busca coordenadas geográficas de una dirección.
        
        Args:
            direccion: Dirección textual (ej: "Vedado, La Habana, Cuba")
            
        Returns:
            Dict con 'lat', 'lon', 'nombre_completo' o None
        """
        if not self.geocoder:
            return None
        
        # Verificar cache
        if direccion in self.cache:
            return self.cache[direccion]
        
        try:
            ubicacion = self.geocoder.geocode(direccion)
            if ubicacion:
                resultado = {
                    'lat': ubicacion.latitude,
                    'lon': ubicacion.longitude,
                    'nombre_completo': ubicacion.address
                }
                self.cache[direccion] = resultado
                return resultado
        except Exception as e:
            print(f"Error geocodificando '{direccion}': {e}")
        
        return None
    
    @staticmethod
    def calcular_distancia_haversine(lat1: float, lon1: float, 
                                     lat2: float, lon2: float) -> float:
        """
        Calcula distancia geodésica (línea recta sobre la Tierra).
        Fórmula de Haversine.
        
        Returns:
            Distancia en kilómetros
        """
        import math
        
        R = 6371.0  # Radio de la Tierra en km
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_lat / 2) ** 2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * 
             math.sin(delta_lon / 2) ** 2)
        c = 2 * math.asin(math.sqrt(a))
        
        return R * c


# ═══════════════════════════════════════════════════════════════════════════
# DIÁLOGO DE GEOCODING: BÚSQUEDA DE COORDENADAS
# ═══════════════════════════════════════════════════════════════════════════

class DialogoGeocoding(wx.Dialog):
    """
    Diálogo para buscar coordenadas geográficas por nombre de lugar.
    Permite copiar lat/lon al portapapeles y aplicar al nodo.
    """
    
    def __init__(self, parent, nodo_id: str, tipo_nodo: str):
        super().__init__(parent, title=f"Buscar Coordenadas - {nodo_id}",
                        size=(600, 400))
        
        self.nodo_id = nodo_id
        self.tipo_nodo = tipo_nodo
        self.resultado_coords = None
        self.servicio = ServicioGeocoding()
        
        self._crear_interfaz()
        self.Centre()
    
    def _crear_interfaz(self):
        """Crea la interfaz del diálogo"""
        panel = wx.Panel(self)
        sizer_principal = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label=f"🌍 Geocodificación para {SIMBOLOS_NODOS[self.tipo_nodo]} {self.nodo_id}")
        font_titulo = wx.Font(12, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer_principal.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 10)
        
        # Cuadro de búsqueda
        sizer_busqueda = wx.BoxSizer(wx.HORIZONTAL)
        sizer_busqueda.Add(wx.StaticText(panel, label="Buscar:"), 0, 
                          wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        
        self.txt_busqueda = wx.TextCtrl(panel, size=(350, -1))
        self.txt_busqueda.SetHint("Ej: Vedado, La Habana, Cuba")
        self.txt_busqueda.Bind(wx.EVT_TEXT_ENTER, self.on_buscar)
        sizer_busqueda.Add(self.txt_busqueda, 1, wx.EXPAND | wx.RIGHT, 5)
        
        self.btn_buscar = wx.Button(panel, label="🔍 Buscar")
        self.btn_buscar.Bind(wx.EVT_BUTTON, self.on_buscar)
        sizer_busqueda.Add(self.btn_buscar, 0)
        
        sizer_principal.Add(sizer_busqueda, 0, wx.ALL | wx.EXPAND, 10)
        
        # Resultados
        sizer_resultado = wx.StaticBoxSizer(wx.VERTICAL, panel, "Resultado")
        
        self.txt_resultado = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY,
                                        size=(-1, 150))
        sizer_resultado.Add(self.txt_resultado, 1, wx.EXPAND | wx.ALL, 5)
        
        # Coordenadas encontradas
        sizer_coords = wx.FlexGridSizer(2, 4, 5, 10)
        sizer_coords.Add(wx.StaticText(panel, label="Latitud:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_lat = wx.TextCtrl(panel, size=(100, -1))
        sizer_coords.Add(self.txt_lat, 0)
        
        sizer_coords.Add(wx.StaticText(panel, label="Longitud:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_lon = wx.TextCtrl(panel, size=(100, -1))
        sizer_coords.Add(self.txt_lon, 0)
        
        sizer_resultado.Add(sizer_coords, 0, wx.ALL | wx.EXPAND, 5)
        sizer_principal.Add(sizer_resultado, 1, wx.ALL | wx.EXPAND, 10)
        
        # Botones de acción
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_aplicar = wx.Button(panel, wx.ID_OK, "✅ Aplicar Coordenadas")
        btn_aplicar.SetBackgroundColour(COLOR_EXITO)
        btn_aplicar.SetForegroundColour(wx.WHITE)
        btn_aplicar.Bind(wx.EVT_BUTTON, self.on_aplicar)
        
        btn_cancelar = wx.Button(panel, wx.ID_CANCEL, "❌ Cancelar")
        
        sizer_botones.Add(btn_aplicar, 0, wx.RIGHT, 5)
        sizer_botones.Add(btn_cancelar, 0)
        
        sizer_principal.Add(sizer_botones, 0, wx.ALL | wx.ALIGN_CENTER, 10)
        
        panel.SetSizer(sizer_principal)
    
    def on_buscar(self, event):
        """Busca coordenadas del lugar ingresado"""
        direccion = self.txt_busqueda.GetValue().strip()
        
        if not direccion:
            wx.MessageBox("Por favor ingrese una dirección", "Advertencia",
                         wx.OK | wx.ICON_WARNING)
            return
        
        if not GEOPY_AVAILABLE:
            wx.MessageBox("Servicio de geocoding no disponible.\nInstalar: pip install geopy",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Buscar
        self.btn_buscar.Enable(False)
        self.txt_resultado.SetValue("🔄 Buscando...")
        wx.SafeYield()
        
        resultado = self.servicio.buscar_coordenadas(direccion)
        
        if resultado:
            self.txt_lat.SetValue(f"{resultado['lat']:.6f}")
            self.txt_lon.SetValue(f"{resultado['lon']:.6f}")
            
            mensaje = f"✅ Ubicación encontrada:\n\n"
            mensaje += f"{resultado['nombre_completo']}\n\n"
            mensaje += f"Latitud: {resultado['lat']:.6f}\n"
            mensaje += f"Longitud: {resultado['lon']:.6f}"
            
            self.txt_resultado.SetValue(mensaje)
            self.resultado_coords = resultado
        else:
            self.txt_resultado.SetValue("❌ No se encontró la ubicación.\n\n"
                                       "Intente con una búsqueda más específica.")
            self.txt_lat.Clear()
            self.txt_lon.Clear()
            self.resultado_coords = None
        
        self.btn_buscar.Enable(True)
    
    def on_aplicar(self, event):
        """Aplica las coordenadas encontradas"""
        try:
            lat = float(self.txt_lat.GetValue())
            lon = float(self.txt_lon.GetValue())
            
            self.resultado_coords = {
                'lat': lat,
                'lon': lon,
                'nombre_completo': self.txt_busqueda.GetValue()
            }
            
            self.EndModal(wx.ID_OK)
        except ValueError:
            wx.MessageBox("Coordenadas inválidas", "Error", wx.OK | wx.ICON_ERROR)


# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO I: DETERMINISTA (PI^D)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO II: SCHEDULING VEHICULAR (PII^D)
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────
# 🚀 PARCHE ASIGNACIÓN ADAPTATIVA — wrapper dual checkbox/booleano
# ─────────────────────────────────────────────────────────────────────────
# Este wrapper permite que `asignacion_data` contenga indistintamente:
#   - wx.CheckBox real (cuando |V|×|O| es chico y se renderiza visualmente)
#   - _AsignacionDual (cuando |V|×|O| es grande, modo lógico sin UI)
# 
# Ambos exponen GetValue() y SetValue() — los puntos que usan asignacion_data
# (línea 1182, 1186, 1308, 1500, 1599, 1740, 1907) NO necesitan cambiar.
# 
# Para PII^D / PII^R / ARO el comportamiento es idéntico: el modelo recibe
# la matriz binaria V↔O sin importar si vino de checkboxes o de asignación
# masiva lógica.
# ─────────────────────────────────────────────────────────────────────────
class _AsignacionDual:
    """Stand-in lógico de wx.CheckBox para modos masivos sin UI."""
    __slots__ = ('_value',)
    
    def __init__(self, value=False):
        self._value = bool(value)
    
    def GetValue(self):
        return self._value
    
    def SetValue(self, v):
        self._value = bool(v)
    
    def __bool__(self):
        return self._value
    
    def __repr__(self):
        return f"_AsignacionDual({self._value})"
# ─── FIN PARCHE wrapper ───


class DialogoModuloPIID(wx.Dialog):
    """
    Diálogo del Módulo II: Scheduling Vehicular (PII^D).
    
    Se ancla a la solución de PI^D y permite:
    - Ver rutas generadas por PI^D
    - Configurar flota vehicular
    - Asignar vehículos a orígenes (matriz binaria)
    - Definir parámetros temporales
    - Resolver scheduling y generar Gantt charts
    """
    
    def __init__(self, parent, solucion_pid: Dict, datos_pid: Dict):
        # Tamaño al 90% de la pantalla
        display = wx.Display()
        geometria = display.GetGeometry()
        ancho = int(geometria.width * 0.9)
        alto = int(geometria.height * 0.9)
        
        super().__init__(parent, title="MÓDULO II: Scheduling Vehicular (PII^D)",
                        size=(ancho, alto))
        
        # ✅ Proteger contra None
        self.solucion_pid = solucion_pid if solucion_pid else {'rutas': {}, 'objetivo': 0}
        self.datos_pid = datos_pid if datos_pid else {'nodos_salida': [], 'familias': {}}
        self.vehiculos_data = []  # [{id, capacity, fixed_cost}]
        self.asignacion_data = {}  # {(vehiculo_id, origen_id): bool}
        self.parametros_tiempo = {
            'minutes_per_unit': 15,
            'makespan_weight': 10.0,
            'time_horizon_hours': 24,
            'start_hour': 8,
            'avg_speed_kmh': 30,
            'fuel_cost_per_km': 0.30,
            'service_time_per_person': 0.02,
            'max_trips_per_vehicle': 5
        }
        
        self._crear_interfaz()
        self.Centre()
    
    def _crear_interfaz(self):
        """Crea la interfaz completa del módulo"""
        panel = wx.Panel(self)
        sizer_principal = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="🚛 MÓDULO II: SCHEDULING VEHICULAR (PII^D)")
        font_titulo = wx.Font(14, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        titulo.SetForegroundColour(COLOR_SECUNDARIO)
        sizer_principal.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 15)
        
        # Info de PI^D (congelado)
        info_panel = self._crear_panel_info_pid(panel)
        sizer_principal.Add(info_panel, 0, wx.ALL | wx.EXPAND, 10)
        
        # Notebook con pestañas
        self.notebook = wx.Notebook(panel)
        
        # Pestaña 1: Rutas de PI^D (lectura)
        self.panel_rutas = self._crear_panel_rutas(self.notebook)
        self.notebook.AddPage(self.panel_rutas, "📋 Rutas PI^D")
        
        # Pestaña 2: Flota Vehicular (incluye asignación lógica V↔O)
        self.panel_flota = self._crear_panel_flota(self.notebook)
        self.notebook.AddPage(self.panel_flota, "🚛 Flota")
        
        # NOTA: La antigua pestaña "🔗 Asignación" fue eliminada.
        # La asignación V↔O ahora se maneja LÓGICAMENTE desde el panel Flota
        # (botones masivos + resumen). asignacion_data se puebla con
        # _AsignacionDual sin renderizar checkboxes individuales.
        
        # Pestaña 3: Parámetros Temporales (antes era pestaña 4)
        self.panel_temporal = self._crear_panel_temporal(self.notebook)
        self.notebook.AddPage(self.panel_temporal, "⏰ Temporal")
        
        # 🔧 FIX K-AUTO: refrescar K cada vez que el usuario abre pestaña Temporal.
        # Esto garantiza que aunque el panel se haya construido antes de que
        # vehiculos_data / solucion_pid existieran, el K se recalcule al verlo.
        self.notebook.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self._on_cambio_pestana)
        
        sizer_principal.Add(self.notebook, 1, wx.ALL | wx.EXPAND, 10)
        
        # Botones de acción + Control de estrategia
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        # 🔬 Checkbox para forzar monolítico (solo validación académica)
        self.chk_forzar_monolitico = wx.CheckBox(panel, label="🔬 Forzar monolítico")
        self.chk_forzar_monolitico.SetValue(False)  # DJO es el default
        self.chk_forzar_monolitico.SetToolTip(
            "Por defecto PII^D usa DJO (Descomposición Jerárquica por Orígenes).\n"
            "DJO es descomposición EXACTA que explota R1' (unicidad de origen):\n"
            "  Fase 1: MIP asignación V→O (CBC, ~40 vars, 0.03s)\n"
            "  Fase 2: |O| MIPs scheduling independientes (CBC)\n\n"
            "✅ DJO produce soluciones ÓPTIMAS (no es heurística).\n"
            "   La estructura block-diagonal de R1' garantiza equivalencia.\n\n"
            "Marcar esta opción SOLO para:\n"
            "  • Validación académica (comparar Z* monolítico vs DJO)\n"
            "  • Instancias pequeñas (<500 variables binarias)\n"
            "⚠️ El monolítico puede dar TIMEOUT en instancias grandes."
        )
        
        btn_optimizar = wx.Button(panel, label="⚡ OPTIMIZAR PII^D")
        btn_optimizar.SetBackgroundColour(COLOR_EXITO)
        btn_optimizar.SetForegroundColour(wx.WHITE)
        font_btn = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        btn_optimizar.SetFont(font_btn)
        btn_optimizar.Bind(wx.EVT_BUTTON, self.on_optimizar)
        
        btn_cerrar = wx.Button(panel, wx.ID_CANCEL, "🚪 Cerrar")
        
        sizer_botones.Add(self.chk_forzar_monolitico, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        sizer_botones.AddStretchSpacer()
        sizer_botones.Add(btn_optimizar, 0, wx.RIGHT, 10)
        sizer_botones.Add(btn_cerrar, 0)
        
        sizer_principal.Add(sizer_botones, 0, wx.ALL | wx.EXPAND, 15)
        
        panel.SetSizer(sizer_principal)
    
    def _crear_panel_info_pid(self, parent):
        """Crea panel con información congelada de PI^D"""
        panel = wx.Panel(parent)
        sizer = wx.StaticBoxSizer(wx.VERTICAL, panel, "📊 Información de PI^D (Congelado)")
        
        info_text = (
            f"✅ Status: {self.solucion_pid['status']}\n"
            f"💰 Costo Total: ${self.solucion_pid['objetivo']:.2f}\n"
            f"👥 Personas Evacuadas: {self.solucion_pid['personas_evacuadas']}\n"
            f"🛣️  Rutas Generadas: {len(self.solucion_pid['rutas'])}\n"
            f"⏱️  Tiempo PI^D: {self.solucion_pid['tiempo']:.2f}s"
        )
        
        txt = wx.TextCtrl(panel, value=info_text, style=wx.TE_MULTILINE | wx.TE_READONLY,
                         size=(-1, 120))
        txt.SetBackgroundColour(wx.Colour(240, 255, 240))  # Verde claro
        font_mono = wx.Font(10, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        txt.SetFont(font_mono)
        
        sizer.Add(txt, 1, wx.ALL | wx.EXPAND, 5)
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_rutas(self, parent):
        """Pestaña 1: Muestra rutas generadas por PI^D"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="📋 Rutas Generadas por PI^D (Para Asignación a Vehículos)")
        font_titulo = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer.Add(titulo, 0, wx.ALL, 10)
        
        # Grid de rutas
        self.grid_rutas = wx.grid.Grid(panel)
        rutas = self.solucion_pid['rutas']
        
        self.grid_rutas.CreateGrid(len(rutas), 6)
        self.grid_rutas.SetColLabelValue(0, "ID Ruta")
        self.grid_rutas.SetColLabelValue(1, "Origen")
        self.grid_rutas.SetColLabelValue(2, "Destino")
        self.grid_rutas.SetColLabelValue(3, "Ruta")
        self.grid_rutas.SetColLabelValue(4, "Personas")
        self.grid_rutas.SetColLabelValue(5, "Familias")
        
        for i, (rid, datos) in enumerate(sorted(rutas.items(), key=lambda x: int(x[0]))):
            self.grid_rutas.SetCellValue(i, 0, str(rid))
            self.grid_rutas.SetCellValue(i, 1, str(datos['origen']))
            self.grid_rutas.SetCellValue(i, 2, str(datos['destino']))
            self.grid_rutas.SetCellValue(i, 3, datos.get('ruta', datos.get('secuencia', 'N/A')))
            self.grid_rutas.SetCellValue(i, 4, str(datos['personas']))
            self.grid_rutas.SetCellValue(i, 5, str(datos['familias']))
            
            self.grid_rutas.SetReadOnly(i, 0)
            self.grid_rutas.SetReadOnly(i, 1)
            self.grid_rutas.SetReadOnly(i, 2)
            self.grid_rutas.SetReadOnly(i, 3)
            self.grid_rutas.SetReadOnly(i, 4)
            self.grid_rutas.SetReadOnly(i, 5)
        
        self.grid_rutas.AutoSizeColumns()
        sizer.Add(self.grid_rutas, 1, wx.ALL | wx.EXPAND, 10)
        
        # Info adicional
        info = wx.StaticText(panel, 
            label=f"Total Rutas: {len(rutas)} | Estas rutas serán las TAREAS a asignar a los vehículos")
        info.SetForegroundColour(wx.Colour(100, 100, 100))
        sizer.Add(info, 0, wx.ALL, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_flota(self, parent):
        """Pestaña 2: Configuración de flota vehicular"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="🚛 Configuración de Flota Vehicular")
        font_titulo = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer.Add(titulo, 0, wx.ALL, 10)
        
        # Botones de gestión - Fila 1
        sizer_botones1 = wx.BoxSizer(wx.HORIZONTAL)
        btn_agregar = wx.Button(panel, label="➕ Agregar Vehículo")
        btn_agregar_lote = wx.Button(panel, label="➕📦 Agregar Lote")
        btn_eliminar = wx.Button(panel, label="➖ Eliminar Seleccionado")
        btn_cargar_default = wx.Button(panel, label="📦 Cargar Flota Default")
        
        btn_agregar.Bind(wx.EVT_BUTTON, self.on_agregar_vehiculo)
        btn_agregar_lote.Bind(wx.EVT_BUTTON, self.on_agregar_vehiculos_lote)
        btn_eliminar.Bind(wx.EVT_BUTTON, self.on_eliminar_vehiculo)
        btn_cargar_default.Bind(wx.EVT_BUTTON, self.on_cargar_flota_default)
        
        sizer_botones1.Add(btn_agregar, 0, wx.RIGHT, 5)
        sizer_botones1.Add(btn_agregar_lote, 0, wx.RIGHT, 5)
        sizer_botones1.Add(btn_eliminar, 0, wx.RIGHT, 5)
        sizer_botones1.Add(btn_cargar_default, 0)
        sizer.Add(sizer_botones1, 0, wx.ALL, 10)
        
        # Botones de gestión - Fila 2 (Excel)
        sizer_botones2 = wx.BoxSizer(wx.HORIZONTAL)
        btn_guardar_excel = wx.Button(panel, label="💾 Guardar Flota (Excel)")
        btn_cargar_excel = wx.Button(panel, label="📂 Cargar Flota (Excel)")
        btn_ver_flota = wx.Button(panel, label="🔍 Ver Flota Actual")  # 🆕
        
        btn_guardar_excel.Bind(wx.EVT_BUTTON, self.on_guardar_flota_excel)
        btn_cargar_excel.Bind(wx.EVT_BUTTON, self.on_cargar_flota_excel)
        btn_ver_flota.Bind(wx.EVT_BUTTON, self.on_ver_flota_actual)  # 🆕
        btn_ver_flota.SetToolTip(
            "Muestra en tiempo real la flota cargada (agrupada por tipo y "
            "atributos) y advierte sobre mezclas/inconsistencias antes de optimizar.")
        
        sizer_botones2.Add(btn_guardar_excel, 0, wx.RIGHT, 5)
        sizer_botones2.Add(btn_cargar_excel, 0, wx.RIGHT, 5)
        sizer_botones2.Add(btn_ver_flota, 0)  # 🆕
        sizer.Add(sizer_botones2, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)
        
        # Grid de vehículos
        self.grid_vehiculos = wx.grid.Grid(panel)
        self.grid_vehiculos.CreateGrid(0, 6)  # 🆕 6 columnas (+velocidad, +máx viajes)
        self.grid_vehiculos.SetColLabelValue(0, "ID Vehículo")
        self.grid_vehiculos.SetColLabelValue(1, "Capacidad (pers)")
        self.grid_vehiculos.SetColLabelValue(2, "Costo Fijo ($)")
        self.grid_vehiculos.SetColLabelValue(3, "🚀 Vel (km/h)")   # 🆕
        self.grid_vehiculos.SetColLabelValue(4, "🔁 Máx viajes")   # 🆕
        self.grid_vehiculos.SetColLabelValue(5, "🔄 Retorna")
        
        self.grid_vehiculos.SetColSize(0, 120)
        self.grid_vehiculos.SetColSize(1, 130)
        self.grid_vehiculos.SetColSize(2, 110)
        self.grid_vehiculos.SetColSize(3, 100)  # 🆕
        self.grid_vehiculos.SetColSize(4, 100)  # 🆕
        self.grid_vehiculos.SetColSize(5, 90)
        
        # 🆕 Configurar columna de retorno (col 5) como checkbox editable
        attr = wx.grid.GridCellAttr()
        attr.SetEditor(wx.grid.GridCellBoolEditor())
        attr.SetRenderer(wx.grid.GridCellBoolRenderer())
        self.grid_vehiculos.SetColAttr(5, attr)
        # 🆕 Sincronización inmediata al editar una celda de la flota
        self.grid_vehiculos.Bind(wx.grid.EVT_GRID_CELL_CHANGED,
                                 self._on_celda_entrada_cambiada)
        
        sizer.Add(self.grid_vehiculos, 1, wx.ALL | wx.EXPAND, 10)
        
        # Info actualizada
        info = wx.StaticText(panel, 
            label="💡 Retorna: ✓=Vehículo vuelve al origen (ida+vuelta), ✗=Se queda en destino (solo ida)\n"
                  "    IMPACTO: ~50% menos costo variable y ~40% menos tiempo si NO retorna")
        info.SetForegroundColour(wx.Colour(0, 100, 200))
        sizer.Add(info, 0, wx.ALL, 10)
        
        # ═══════════════════════════════════════════════════════════════════
        # 🚀 SECCIÓN ASIGNACIÓN V↔O (movida desde la antigua pestaña Asignación)
        # ─────────────────────────────────────────────────────────────────────
        # Maneja asignación lógica vehículo→origen sin matriz visual.
        # Default automático: TODOS LOS VEHÍCULOS A TODOS LOS ORÍGENES.
        # ═══════════════════════════════════════════════════════════════════
        sizer_asignacion = wx.StaticBoxSizer(
            wx.VERTICAL, panel,
            "🔗 Asignación Vehículo ↔ Origen (lógica, sin matriz visual)"
        )
        
        info_asig = wx.StaticText(panel,
            label="Por defecto: todos los vehículos pueden servir a todos los orígenes.\n"
                  "Use los botones para asignaciones masivas (no requiere checkboxes individuales)."
        )
        info_asig.SetForegroundColour(wx.Colour(60, 60, 60))
        info_asig.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_ITALIC, wx.FONTWEIGHT_NORMAL))
        sizer_asignacion.Add(info_asig, 0, wx.ALL, 5)
        
        # Botones de asignación masiva
        sizer_btn_asig = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_todos_a_todos = wx.Button(panel, label="✅ Todos a todos", size=(140, -1))
        btn_todos_a_todos.SetBackgroundColour(wx.Colour(220, 240, 220))
        btn_todos_a_todos.Bind(wx.EVT_BUTTON, self.on_asignar_todos_a_todos)
        sizer_btn_asig.Add(btn_todos_a_todos, 0, wx.RIGHT, 5)
        
        btn_distribuir_unif = wx.Button(panel, label="📐 Distribuir uniforme", size=(150, -1))
        btn_distribuir_unif.Bind(wx.EVT_BUTTON, self.on_distribuir_uniforme)
        btn_distribuir_unif.SetToolTip(
            "Cada vehículo a UN origen en bloques contiguos.\n"
            "Si V=300K y O=3 → V1..V100K → A1, V100K+1..V200K → A2, etc."
        )
        sizer_btn_asig.Add(btn_distribuir_unif, 0, wx.RIGHT, 5)
        
        btn_limpiar_asig = wx.Button(panel, label="🗑️ Limpiar todo", size=(120, -1))
        btn_limpiar_asig.SetBackgroundColour(wx.Colour(255, 220, 220))
        btn_limpiar_asig.Bind(wx.EVT_BUTTON, self.on_limpiar_asignaciones)
        sizer_btn_asig.Add(btn_limpiar_asig, 0, wx.RIGHT, 5)
        
        btn_regenerar_asig = wx.Button(panel, label="🔄 Regenerar", size=(110, -1))
        btn_regenerar_asig.SetToolTip(
            "Reconstruye asignacion_data tras agregar/eliminar vehículos\n"
            "preservando memoria de selecciones previas."
        )
        btn_regenerar_asig.Bind(wx.EVT_BUTTON, self.on_regenerar_asignacion_logica)
        sizer_btn_asig.Add(btn_regenerar_asig, 0, wx.RIGHT, 5)
        
        sizer_asignacion.Add(sizer_btn_asig, 0, wx.ALL, 5)
        
        # Resumen de asignación (texto monoespaciado)
        self.lbl_resumen_asignacion = wx.StaticText(panel, label="(Sin asignaciones — agregue vehículos primero)")
        font_mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.lbl_resumen_asignacion.SetFont(font_mono)
        sizer_asignacion.Add(self.lbl_resumen_asignacion, 0, wx.ALL, 10)
        
        sizer.Add(sizer_asignacion, 0, wx.ALL | wx.EXPAND, 10)
        # ─── FIN SECCIÓN ASIGNACIÓN ───
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_asignacion(self, parent):
        """Pestaña 3: Matriz de asignación Origen × Vehículo"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="🔗 Asignación Origen → Vehículo (Matriz Binaria)")
        font_titulo = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer.Add(titulo, 0, wx.ALL, 10)
        
        # Instrucciones
        instrucciones = wx.StaticText(panel,
            label="✅ Marque los checkboxes para asignar vehículos a orígenes\n"
                  "⚠️  Cada origen debe tener AL MENOS un vehículo\n"
                  "📌 Un vehículo puede servir a MÚLTIPLES orígenes (secuencialmente)")
        instrucciones.SetForegroundColour(wx.Colour(0, 100, 0))
        sizer.Add(instrucciones, 0, wx.ALL, 10)
        
        # Panel scrollable para la matriz
        self.scroll_asignacion = wx.ScrolledWindow(panel)
        self.scroll_asignacion.SetScrollRate(10, 10)
        self.sizer_matriz = wx.FlexGridSizer(0, 2, 10, 10)  # Se ajustará dinámicamente
        self.scroll_asignacion.SetSizer(self.sizer_matriz)
        
        sizer.Add(self.scroll_asignacion, 1, wx.ALL | wx.EXPAND, 10)
        
        # Botón para regenerar matriz
        btn_regenerar = wx.Button(panel, label="🔄 Regenerar Matriz (después de editar flota)")
        btn_regenerar.Bind(wx.EVT_BUTTON, self.on_regenerar_matriz)
        sizer.Add(btn_regenerar, 0, wx.ALL | wx.CENTER, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _on_cambio_pestana(self, event):
        """
        🔧 FIX K-AUTO: cada vez que el usuario abre pestaña Temporal, refrescar K.
        
        Resuelve el caso donde el panel temporal se construyó antes de que
        vehiculos_data o solucion_pid estuvieran poblados (por ejemplo, cuando
        el diálogo se abrió pero la flota se cargó después).
        """
        try:
            page_idx = event.GetSelection()
            if page_idx >= 0:
                page_text = self.notebook.GetPageText(page_idx)
                print(f"\n🔄 Cambio a pestaña: '{page_text}'")
                if "Temporal" in page_text:
                    print(f"   Pestaña Temporal abierta. Estado:")
                    print(f"     vehiculos_data: {len(self.vehiculos_data)} vehículos")
                    print(f"     solucion_pid['rutas']: {len(self.solucion_pid.get('rutas', {}))} rutas")
                    
                    # Refrescar K si la flota ya está poblada
                    if self.vehiculos_data:
                        self._actualizar_K_recomendado()
                        # Forzar Layout completo del panel temporal
                        try:
                            if hasattr(self, 'panel_temporal'):
                                self.panel_temporal.Layout()
                                self.panel_temporal.Refresh()
                                self.panel_temporal.Update()
                        except Exception:
                            pass
                    else:
                        print(f"   ⚠️ vehiculos_data VACÍO — K-auto no se puede calcular")
                        print(f"   👉 Ve a pestaña Flota y agrega vehículos primero")
        except Exception as _e:
            print(f"   ⚠️ _on_cambio_pestana error: {_e}")
        event.Skip()
    
    def _calcular_K_seguro_temporal(self, params_tiempo_actuales=None):
        """
        ─── HELPER: Calcula K seguro recomendado (factibilidad temporal) ───
        
        Cota inferior:
            K_min_demanda = ⌈ Σpersonas / (|V| · cap_promedio) ⌉ + 1   (margen)
        
        Cota superior:
            K_max_tiempo = ⌊ T_max_unidades / τ_promedio ⌋
        
        K seguro = min(K_min_demanda, K_max_tiempo)
        
        Si K_min_demanda > K_max_tiempo → infactibilidad estructural
        (no hay tiempo suficiente aunque se usen todos los slots).
        
        Args:
            params_tiempo_actuales: dict con minutos_per_unit, time_horizon_hours,
                avg_speed_kmh, service_time_per_person. Si None, usa defaults.
        
        Returns:
            dict con keys: K_min_demanda, K_max_tiempo, K_seguro, infactible,
                demanda_total, n_vehiculos, cap_promedio, T_max_unidades, tau_prom_unidades
            o None si no hay datos suficientes (rutas o flota vacías).
        """
        try:
            import math as _m_kauto
            
            # Validar datos mínimos
            if not self.solucion_pid or not self.solucion_pid.get('rutas'):
                return None
            if not self.vehiculos_data:
                return None
            
            rutas_problema_I = self.solucion_pid['rutas']
            
            # Parámetros temporales (de UI o defaults)
            P = params_tiempo_actuales or {}
            min_per_unit = float(P.get('minutes_per_unit', 15))
            horizon_h = float(P.get('time_horizon_hours', 24))
            avg_speed = float(P.get('avg_speed_kmh', 30))
            srv_per_pers = float(P.get('service_time_per_person', 0.02))
            
            # Datos
            demanda_total = sum(
                rdata.get('personas', 0) for rdata in rutas_problema_I.values()
            )
            n_vehiculos = max(1, len(self.vehiculos_data))
            cap_lista = [int(v.get('capacity', 0)) for v in self.vehiculos_data 
                         if int(v.get('capacity', 0)) > 0]
            cap_promedio = (sum(cap_lista) / len(cap_lista)) if cap_lista else 30
            cap_agregada = sum(cap_lista)
            
            # T_max disponible en unidades temporales
            T_max_unidades = (horizon_h * 60.0) / max(1.0, min_per_unit)
            
            # Distancia promedio de rutas (km)
            distancias_rutas = []
            for rdata in rutas_problema_I.values():
                d_r = rdata.get('distancia', rdata.get('d_ida', None))
                if d_r is None or d_r <= 0:
                    d_r = 10.0  # fallback
                distancias_rutas.append(float(d_r))
            d_prom = (sum(distancias_rutas) / len(distancias_rutas)) if distancias_rutas else 10.0
            
            # Duración promedio por viaje (con regreso)
            tiempo_ida_h = d_prom / max(1.0, avg_speed)
            tiempo_servicio_h = (cap_promedio * srv_per_pers * min_per_unit) / 60.0
            tau_prom_h = 2 * tiempo_ida_h + tiempo_servicio_h
            tau_prom_unidades = max(1.0, (tau_prom_h * 60.0) / max(1.0, min_per_unit))
            
            # Cotas
            K_min_demanda = _m_kauto.ceil(demanda_total / max(1, n_vehiculos * cap_promedio)) + 1
            K_min_demanda = max(2, K_min_demanda)
            K_max_tiempo = int(T_max_unidades / tau_prom_unidades) if tau_prom_unidades > 0 else 999
            K_max_tiempo = max(1, K_max_tiempo)
            
            infactible = K_min_demanda > K_max_tiempo
            K_seguro = K_min_demanda if not infactible else K_min_demanda  # mostrar K_min aunque no quepa en tiempo
            
            return {
                'K_min_demanda': K_min_demanda,
                'K_max_tiempo': K_max_tiempo,
                'K_seguro': K_seguro,
                'infactible': infactible,
                'demanda_total': demanda_total,
                'n_vehiculos': n_vehiculos,
                'cap_promedio': cap_promedio,
                'cap_agregada': cap_agregada,
                'T_max_unidades': T_max_unidades,
                'tau_prom_unidades': tau_prom_unidades,
                'horizon_h': horizon_h,
            }
        except Exception as e:
            print(f"   ⚠️ _calcular_K_seguro_temporal falló: {e}")
            return None
    
    def _actualizar_K_recomendado(self):
        """
        Recalcula y actualiza el K recomendado en el panel temporal.
        Se llama cuando cambian datos relevantes (flota, horizonte, velocidad...).
        """
        if not hasattr(self, 'txt_params'):
            return
        
        # Leer parámetros temporales actuales (velocidad y K ya NO están aquí:
        # son por vehículo → se usa el default de flota para la estimación de K).
        params_actuales = {}
        for k in ('minutes_per_unit', 'time_horizon_hours', 'service_time_per_person'):
            if k in self.txt_params:
                try:
                    params_actuales[k] = float(self.txt_params[k].GetValue())
                except (ValueError, TypeError):
                    pass
        defaults_flota = getattr(self, '_defaults_flota', {'avg_speed_kmh': 30})
        params_actuales.setdefault('avg_speed_kmh', float(defaults_flota.get('avg_speed_kmh', 30)))
        
        K_info = self._calcular_K_seguro_temporal(params_actuales)
        if K_info is None:
            return
        
        # El campo global de K fue retirado de la pestaña Temporal (K es por
        # vehículo). Solo se refresca el label informativo de K seguro, si existe.
        if 'max_trips_per_vehicle' not in self.txt_params:
            if hasattr(self, 'lbl_k_recomendado'):
                self._refrescar_label_K(K_info)
            return
        
        print(f"   📐 K_seguro calculado: K_min={K_info['K_min_demanda']}, "
              f"K_max={K_info['K_max_tiempo']}, K_seguro={K_info['K_seguro']}")
        
        # Actualizar campo K si está en valor default (5) o menor que recomendado
        try:
            K_actual_str = self.txt_params['max_trips_per_vehicle'].GetValue().strip()
            K_actual = int(K_actual_str) if K_actual_str else 5
        except (ValueError, TypeError):
            K_actual = 5
        
        if K_actual < K_info['K_seguro']:
            self.txt_params['max_trips_per_vehicle'].SetValue(str(K_info['K_seguro']))
            print(f"   ✅ K actualizado: {K_actual} → {K_info['K_seguro']}")
        else:
            print(f"   ✅ K actual ({K_actual}) ya cubre K_seguro ({K_info['K_seguro']})")
        
        # Actualizar texto explicativo si existe
        if hasattr(self, 'lbl_k_recomendado'):
            self._refrescar_label_K(K_info)
        else:
            print(f"   ⚠️ lbl_k_recomendado no existe aún")
    
    def _refrescar_label_K(self, K_info):
        """Actualiza el texto verde con el cálculo de K seguro."""
        if not hasattr(self, 'lbl_k_recomendado'):
            print(f"   ⚠️ _refrescar_label_K: lbl_k_recomendado no existe")
            return
        
        if K_info['infactible']:
            txt = (
                f"⚠️ INFACTIBILIDAD TEMPORAL DETECTADA\n"
                f"   K_min por demanda = {K_info['K_min_demanda']}  >  "
                f"K_max por tiempo = {K_info['K_max_tiempo']}\n"
                f"   Demanda={K_info['demanda_total']:,.0f}p, |V|={K_info['n_vehiculos']}, "
                f"cap_prom={K_info['cap_promedio']:.0f}, T_max={K_info['T_max_unidades']:.0f} unid\n"
                f"   No hay tiempo suficiente aunque se usen todos los slots.\n"
                f"   Sugerencias: ↑ horizonte, ↑ velocidad, ↑ flota, ↓ servicio/persona"
            )
            self.lbl_k_recomendado.SetForegroundColour(wx.Colour(180, 0, 0))  # rojo
        else:
            txt = (
                f"📐 K SEGURO CALCULADO PARA ESTA INSTANCIA:\n"
                f"   Demanda={K_info['demanda_total']:,.0f}p, |V|={K_info['n_vehiculos']}, "
                f"cap_prom={K_info['cap_promedio']:.0f}, T_max={K_info['T_max_unidades']:.0f} unid\n"
                f"   K_min por demanda = ⌈{K_info['demanda_total']:.0f}/({K_info['n_vehiculos']}·"
                f"{K_info['cap_promedio']:.0f})⌉+1 = {K_info['K_min_demanda']}\n"
                f"   K_max por tiempo  = ⌊{K_info['T_max_unidades']:.0f}/"
                f"{K_info['tau_prom_unidades']:.1f}⌋ = {K_info['K_max_tiempo']}\n"
                f"   → K seguro = {K_info['K_seguro']}  (cubre demanda y respeta tiempo)"
            )
            self.lbl_k_recomendado.SetForegroundColour(wx.Colour(0, 100, 0))  # verde
        
        self.lbl_k_recomendado.SetLabel(txt)
        # Forzar redibujado del panel COMPLETO (incluye lbl + cuadro amarillo)
        try:
            parent = self.lbl_k_recomendado.GetParent()
            parent.Layout()
            parent.Refresh()
            parent.Update()
        except Exception as _e_layout:
            print(f"   ⚠️ Layout/Refresh falló: {_e_layout}")
        print(f"   ✅ lbl_k_recomendado actualizado: '{txt[:50]}...'")
    
    def _crear_panel_temporal(self, parent):
        """Pestaña 4: Parámetros temporales"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="⏰ Parámetros Temporales y Operacionales")
        font_titulo = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer.Add(titulo, 0, wx.ALL, 10)
        
        # ─── PARCHE A.PRECARGA: calcular K seguro ANTES de crear el campo ───
        K_info_inicial = self._calcular_K_seguro_temporal(None)
        K_default = "5"  # fallback original
        if K_info_inicial is not None:
            if not K_info_inicial['infactible']:
                K_default = str(K_info_inicial['K_seguro'])
            else:
                # Aún así mostramos K_min_demanda — el usuario decide
                K_default = str(K_info_inicial['K_min_demanda'])
        # ─── FIN PRECARGA ───
        
        # Grid para parámetros
        grid_sizer = wx.FlexGridSizer(10, 3, 10, 15)
        grid_sizer.AddGrowableCol(1, 1)
        
        self.txt_params = {}
        
        parametros = [
            ('minutes_per_unit', 'Minutos por unidad temporal:', '15', 'min'),
            ('makespan_weight', 'Peso makespan (α):', '10.0', ''),
            ('time_horizon_hours', 'Horizonte temporal:', '24', 'horas'),
            ('start_hour', 'Hora inicio:', '8', 'h'),
            ('fuel_cost_per_km', 'Costo combustible:', '0.30', '$/km'),
            ('service_time_per_person', 'Tiempo servicio/persona:', '0.02', 'unidades'),
        ]
        # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING (Asere 2026-05):
        # 'Velocidad promedio' y 'Máx viajes/vehículo' YA NO son parámetros
        # globales del scheduling: ahora son atributos de CADA vehículo/lote
        # (ver popups "Agregar Vehículo" / "Agregar Lote"). Aquí solo quedan
        # los parámetros verdaderamente globales (temporales y operacionales).
        # Se conservan como valores POR DEFECTO de flota para retrocompatibilidad
        # y para el cálculo de K recomendado, en self._defaults_flota.
        self._defaults_flota = {
            'avg_speed_kmh': float(getattr(self, '_default_speed', 30)),
            'max_trips_per_vehicle': int(K_default) if str(K_default).isdigit() else 5,
        }
        
        for key, label, default, unidad in parametros:
            grid_sizer.Add(wx.StaticText(panel, label=label), 0, wx.ALIGN_CENTER_VERTICAL)
            
            txt = wx.TextCtrl(panel, value=default)
            self.txt_params[key] = txt
            grid_sizer.Add(txt, 1, wx.EXPAND)
            
            grid_sizer.Add(wx.StaticText(panel, label=unidad), 0, wx.ALIGN_CENTER_VERTICAL)
            
            # Refrescar K cuando cambia un parámetro temporal relevante
            if key in ('minutes_per_unit', 'time_horizon_hours', 'avg_speed_kmh',
                       'service_time_per_person'):
                txt.Bind(wx.EVT_KILL_FOCUS, lambda evt: (self._actualizar_K_recomendado(), evt.Skip()))
        
        sizer.Add(grid_sizer, 0, wx.ALL | wx.EXPAND, 20)
        
        # ─── PARCHE A.PRECARGA: texto explicativo del K seguro ───
        self.lbl_k_recomendado = wx.StaticText(panel, label="")
        self.lbl_k_recomendado.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, 
                                                wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        if K_info_inicial is not None:
            self._refrescar_label_K(K_info_inicial)
        else:
            self.lbl_k_recomendado.SetLabel(
                "💡 K se ajustará automáticamente cuando configures la flota.\n"
                "   El K mostrado es un default conservador; al definir vehículos y horizonte\n"
                "   se calculará la cota teórica K_min ≤ K ≤ K_max basada en tu instancia."
            )
            self.lbl_k_recomendado.SetForegroundColour(wx.Colour(60, 60, 60))
        sizer.Add(self.lbl_k_recomendado, 0, wx.ALL | wx.EXPAND, 15)
        # ─── FIN PRECARGA ───
        
        # 🔧 FIX: si los datos ya están disponibles (flota + solucion_pid),
        # forzar un refresco INMEDIATO del K usando params actuales del grid.
        # Esto cubre el caso donde el panel se construye después de tener datos.
        try:
            if (self.solucion_pid and self.solucion_pid.get('rutas')
                    and self.vehiculos_data):
                # Releer los parámetros del grid recién construido
                params_post = {}
                for k in ('minutes_per_unit', 'time_horizon_hours',
                          'service_time_per_person'):
                    if k in self.txt_params:
                        try:
                            params_post[k] = float(self.txt_params[k].GetValue())
                        except (ValueError, TypeError):
                            pass
                # Velocidad ya no está en la pestaña: usar default de flota
                _df = getattr(self, '_defaults_flota', {'avg_speed_kmh': 30})
                params_post.setdefault('avg_speed_kmh', float(_df.get('avg_speed_kmh', 30)))
                K_info_post = self._calcular_K_seguro_temporal(params_post)
                if K_info_post is not None:
                    # El campo global de K ya no existe en la pestaña Temporal
                    # (K es por vehículo). Solo refrescar el label informativo.
                    if 'max_trips_per_vehicle' in self.txt_params:
                        try:
                            K_actual_str = self.txt_params['max_trips_per_vehicle'].GetValue().strip()
                            K_actual = int(K_actual_str) if K_actual_str else 5
                        except (ValueError, TypeError):
                            K_actual = 5
                        if K_actual < K_info_post['K_seguro']:
                            self.txt_params['max_trips_per_vehicle'].SetValue(
                                str(K_info_post['K_seguro'])
                            )
                    self._refrescar_label_K(K_info_post)
                    print(f"   📐 K-auto post-construcción: K_seguro={K_info_post['K_seguro']}")
        except Exception as _e_kpost:
            print(f"   ⚠️ Refresco post-construcción K falló (no crítico): {_e_kpost}")
        
        # Explicaciones
        explicacion = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY, size=(-1, 200))
        explicacion.SetValue(
            "📖 EXPLICACIÓN DE PARÁMETROS:\n\n"
            "• minutes_per_unit: Discretización temporal (15 min = 1 unidad)\n"
            "• makespan_weight (α): Penalización por tiempo total en función objetivo\n"
            "• time_horizon_hours: Tiempo máximo disponible antes del huracán\n"
            "• start_hour: Hora de inicio de operaciones (ej: 8am)\n"
            "• fuel_cost_per_km: Costo variable por distancia\n"
            "• service_time_per_person: Tiempo de carga/descarga por persona\n\n"
            "ℹ La VELOCIDAD y el MÁX. DE VIAJES (K) son ahora atributos de cada\n"
            "  vehículo/lote (ver botones 'Agregar Vehículo' / 'Agregar Lote'),\n"
            "  no parámetros globales del scheduling."
        )
        explicacion.SetBackgroundColour(wx.Colour(255, 255, 230))
        sizer.Add(explicacion, 1, wx.ALL | wx.EXPAND, 20)
        
        panel.SetSizer(sizer)
        return panel
    
    def on_agregar_vehiculo(self, event):
        """Agrega un vehículo a la flota (diálogo con todos los atributos)."""
        # ID primero
        dlg_id = wx.TextEntryDialog(self, "ID del vehículo (ej: V1, V2):", "Agregar Vehículo")
        if dlg_id.ShowModal() != wx.ID_OK:
            return
        vehiculo_id = dlg_id.GetValue().strip()
        if not vehiculo_id:
            wx.MessageBox("ID no puede estar vacío", "Error", wx.OK | wx.ICON_ERROR)
            return
        if any(v['id'] == vehiculo_id for v in self.vehiculos_data):
            wx.MessageBox(f"Vehículo {vehiculo_id} ya existe", "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Diálogo con TODOS los atributos del vehículo
        dlg = wx.Dialog(self, title=f"Atributos de {vehiculo_id}", size=(440, 360))
        panel = wx.Panel(dlg)
        sizer = wx.BoxSizer(wx.VERTICAL)
        titulo = wx.StaticText(panel, label=f"⚙ Configuración del vehículo {vehiculo_id}")
        titulo.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        sizer.Add(titulo, 0, wx.ALL | wx.CENTER, 10)
        
        grid = wx.FlexGridSizer(5, 2, 10, 10)
        grid.AddGrowableCol(1, 1)
        
        grid.Add(wx.StaticText(panel, label="Capacidad (personas):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_cap = wx.SpinCtrl(panel, value="30", min=1, max=200, initial=30)
        grid.Add(txt_cap, 1, wx.EXPAND)
        
        grid.Add(wx.StaticText(panel, label="Costo fijo ($):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_cf = wx.SpinCtrl(panel, value="100", min=0, max=100000, initial=100)
        grid.Add(txt_cf, 1, wx.EXPAND)
        
        # 🆕 Velocidad propia
        _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
        grid.Add(wx.StaticText(panel, label="Velocidad (km/h):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_spd = wx.SpinCtrl(panel, value=str(_spd_def), min=1, max=200, initial=_spd_def)
        grid.Add(txt_spd, 1, wx.EXPAND)
        
        # 🆕 Máx. viajes propio
        _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
        grid.Add(wx.StaticText(panel, label="Máx. viajes (K):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_kv = wx.SpinCtrl(panel, value=str(_kv_def), min=1, max=50, initial=_kv_def)
        grid.Add(txt_kv, 1, wx.EXPAND)
        
        grid.Add(wx.StaticText(panel, label="¿Retorna al origen?"), 0, wx.ALIGN_CENTER_VERTICAL)
        chk_ret = wx.CheckBox(panel, label="Sí, retorna (ida+vuelta)")
        chk_ret.SetValue(True)
        grid.Add(chk_ret, 1, wx.EXPAND)
        
        sizer.Add(grid, 0, wx.ALL | wx.EXPAND, 15)
        
        btns = wx.BoxSizer(wx.HORIZONTAL)
        btns.Add(wx.Button(panel, wx.ID_OK, "Agregar"), 0, wx.RIGHT, 5)
        btns.Add(wx.Button(panel, wx.ID_CANCEL, "Cancelar"), 0)
        sizer.Add(btns, 0, wx.ALL | wx.CENTER, 10)
        panel.SetSizer(sizer)
        
        if dlg.ShowModal() == wx.ID_OK:
            retorna = chk_ret.GetValue()
            self.vehiculos_data.append({
                'id': vehiculo_id,
                'capacity': txt_cap.GetValue(),
                'fixed_cost': txt_cf.GetValue(),
                'retorna_origen': retorna,
                'speed': txt_spd.GetValue(),        # 🆕 velocidad propia
                'max_trips': txt_kv.GetValue()       # 🆕 máx. viajes propio
            })
            self._actualizar_grid_vehiculos()
            status = "RETORNA al origen" if retorna else "SE QUEDA en destino"
            wx.MessageBox(f"Vehículo {vehiculo_id} agregado\n({status}, "
                          f"{txt_spd.GetValue()} km/h, K={txt_kv.GetValue()})",
                          "Éxito", wx.OK | wx.ICON_INFORMATION)
        dlg.Destroy()
    
    def on_eliminar_vehiculo(self, event):
        """Elimina el vehículo seleccionado"""
        fila_sel = self.grid_vehiculos.GetGridCursorRow()
        
        if fila_sel < 0 or fila_sel >= len(self.vehiculos_data):
            wx.MessageBox("Seleccione un vehículo para eliminar", "Advertencia", 
                         wx.OK | wx.ICON_WARNING)
            return
        
        vehiculo = self.vehiculos_data[fila_sel]
        respuesta = wx.MessageBox(f"¿Eliminar vehículo {vehiculo['id']}?", 
                                  "Confirmar", wx.YES_NO | wx.ICON_QUESTION)
        
        if respuesta == wx.YES:
            del self.vehiculos_data[fila_sel]
            self._actualizar_grid_vehiculos()
    
    def on_cargar_flota_default(self, event):
        """Carga una flota vehicular por defecto basada en la demanda"""
        personas = self.solucion_pid['personas_evacuadas']
        
        # Calcular número de vehículos necesarios (capacidad 30 por defecto)
        num_vehiculos = max(2, (personas // 30) + 1)
        
        self.vehiculos_data = []
        _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
        _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
        for i in range(1, num_vehiculos + 1):
            self.vehiculos_data.append({
                'id': f'V{i}',
                'capacity': 30,
                'fixed_cost': 100,
                'speed': _spd_def,          # 🆕 velocidad default de flota
                'max_trips': _kv_def,        # 🆕 máx. viajes default de flota
                'retorna_origen': True
            })
        
        self._actualizar_grid_vehiculos()
        
        wx.MessageBox(f"Flota default cargada:\n{num_vehiculos} vehículos de 30 personas\n"
                     f"Todos configurados para RETORNAR al origen",
                     "Éxito", wx.OK | wx.ICON_INFORMATION)
    
    def on_agregar_vehiculos_lote(self, event):
        """
        🆕 Agregar múltiples vehículos por lote con propiedades comunes.
        Los vehículos se nombran consecutivamente: veh_1, veh_2, veh_3, ...
        ✨ BIG DATA: Puede asignar el lote completo a un origen específico
        """
        # Obtener orígenes disponibles de PI^D
        if not self.datos_pid or 'nodos_salida' not in self.datos_pid:
            origenes_disponibles = []
        else:
            origenes_disponibles = sorted(self.datos_pid['nodos_salida'])
        
        # Diálogo personalizado para entrada de datos del lote
        dlg = wx.Dialog(self, title="Agregar Vehículos por Lote", size=(500, 500))
        panel = wx.Panel(dlg)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="📦 Configuración de Lote de Vehículos")
        font_titulo = wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        sizer.Add(titulo, 0, wx.ALL | wx.CENTER, 10)
        
        # Grid para inputs
        grid_sizer = wx.FlexGridSizer(8, 2, 10, 10)
        grid_sizer.AddGrowableCol(1, 1)
        
        # 1. Cantidad de vehículos
        grid_sizer.Add(wx.StaticText(panel, label="Cantidad de vehículos:"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_cantidad = wx.SpinCtrl(panel, value="5", min=1, max=100, initial=5)
        grid_sizer.Add(txt_cantidad, 1, wx.EXPAND)
        
        # 2. Prefijo del ID
        grid_sizer.Add(wx.StaticText(panel, label="Prefijo del ID:"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_prefijo = wx.TextCtrl(panel, value="veh")
        grid_sizer.Add(txt_prefijo, 1, wx.EXPAND)
        
        # 3. Capacidad
        grid_sizer.Add(wx.StaticText(panel, label="Capacidad (personas):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_capacidad = wx.SpinCtrl(panel, value="30", min=1, max=100, initial=30)
        grid_sizer.Add(txt_capacidad, 1, wx.EXPAND)
        
        # 4. Costo fijo
        grid_sizer.Add(wx.StaticText(panel, label="Costo fijo ($):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_costo = wx.SpinCtrl(panel, value="100", min=0, max=10000, initial=100)
        grid_sizer.Add(txt_costo, 1, wx.EXPAND)
        
        # 5. 🆕 Velocidad promedio (atributo del vehículo)
        _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
        grid_sizer.Add(wx.StaticText(panel, label="Velocidad (km/h):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_velocidad = wx.SpinCtrl(panel, value=str(_spd_def), min=1, max=200, initial=_spd_def)
        grid_sizer.Add(txt_velocidad, 1, wx.EXPAND)
        
        # 6. 🆕 Máx. viajes por vehículo (atributo del vehículo)
        _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
        grid_sizer.Add(wx.StaticText(panel, label="Máx. viajes (K):"), 0, wx.ALIGN_CENTER_VERTICAL)
        txt_maxviajes = wx.SpinCtrl(panel, value=str(_kv_def), min=1, max=50, initial=_kv_def)
        grid_sizer.Add(txt_maxviajes, 1, wx.EXPAND)
        
        # 7. Retorna al origen
        grid_sizer.Add(wx.StaticText(panel, label="¿Retornan al origen?"), 0, wx.ALIGN_CENTER_VERTICAL)
        chk_retorna = wx.CheckBox(panel, label="Sí, todos retornan (ida+vuelta)")
        chk_retorna.SetValue(True)  # Default: retornan
        grid_sizer.Add(chk_retorna, 1, wx.EXPAND)
        
        # 8. 🆕 BIG DATA: Asignar a origen específico
        grid_sizer.Add(wx.StaticText(panel, label="Asignación automática:"), 0, wx.ALIGN_CENTER_VERTICAL)
        chk_asignar_origen = wx.CheckBox(panel, label="Asignar a origen específico")
        chk_asignar_origen.SetValue(False)
        grid_sizer.Add(chk_asignar_origen, 1, wx.EXPAND)
        
        sizer.Add(grid_sizer, 0, wx.ALL | wx.EXPAND, 15)
        
        # 🆕 ComboBox para seleccionar origen (habilitado solo si checkbox marcado)
        sizer_origen = wx.BoxSizer(wx.HORIZONTAL)
        sizer_origen.Add(wx.StaticText(panel, label="Origen destino:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        
        if origenes_disponibles:
            combo_origen = wx.ComboBox(panel, choices=origenes_disponibles, style=wx.CB_READONLY)
            combo_origen.SetSelection(0)
            combo_origen.Enable(False)  # Inicialmente deshabilitado
        else:
            combo_origen = wx.ComboBox(panel, choices=["(Sin orígenes configurados)"], style=wx.CB_READONLY)
            combo_origen.SetSelection(0)
            combo_origen.Enable(False)
        
        sizer_origen.Add(combo_origen, 1, wx.EXPAND)
        sizer.Add(sizer_origen, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.EXPAND, 15)
        
        # 🆕 Evento para habilitar/deshabilitar ComboBox
        def on_toggle_asignacion(evt):
            combo_origen.Enable(chk_asignar_origen.GetValue() and len(origenes_disponibles) > 0)
        
        chk_asignar_origen.Bind(wx.EVT_CHECKBOX, on_toggle_asignacion)
        
        # Explicación
        explicacion = wx.StaticText(panel, 
            label="Los vehículos se nombrarán automáticamente:\n"
                  "Ej: Si prefijo='veh' y cantidad=5 → veh_1, veh_2, veh_3, veh_4, veh_5\n\n"
                  "🚀 BIG DATA: Si asigna a origen, se marcarán automáticamente en la matriz")
        explicacion.SetForegroundColour(wx.Colour(0, 100, 200))
        sizer.Add(explicacion, 0, wx.ALL | wx.CENTER, 10)
        
        # Botones OK y Cancelar
        btn_sizer = wx.BoxSizer(wx.HORIZONTAL)
        btn_ok = wx.Button(panel, wx.ID_OK, "Agregar Lote")
        btn_cancel = wx.Button(panel, wx.ID_CANCEL, "Cancelar")
        btn_sizer.Add(btn_ok, 0, wx.RIGHT, 5)
        btn_sizer.Add(btn_cancel, 0)
        sizer.Add(btn_sizer, 0, wx.ALL | wx.CENTER, 10)
        
        panel.SetSizer(sizer)
        
        # Mostrar diálogo
        if dlg.ShowModal() == wx.ID_OK:
            cantidad = txt_cantidad.GetValue()
            prefijo = txt_prefijo.GetValue().strip()
            capacidad = txt_capacidad.GetValue()
            costo = txt_costo.GetValue()
            velocidad = txt_velocidad.GetValue()        # 🆕 por vehículo
            max_viajes = txt_maxviajes.GetValue()        # 🆕 por vehículo
            retorna = chk_retorna.GetValue()
            asignar_a_origen = chk_asignar_origen.GetValue()
            origen_destino = combo_origen.GetStringSelection() if asignar_a_origen else None
            
            if not prefijo:
                wx.MessageBox("El prefijo no puede estar vacío", "Error", wx.OK | wx.ICON_ERROR)
                return
            
            # Determinar el siguiente número disponible
            existentes = [v['id'] for v in self.vehiculos_data]
            contador = 1
            
            vehiculos_agregados = []
            for i in range(cantidad):
                # Generar ID único consecutivo
                while f"{prefijo}_{contador}" in existentes:
                    contador += 1
                vehiculo_id = f"{prefijo}_{contador}"
                
                # Agregar vehículo
                self.vehiculos_data.append({
                    'id': vehiculo_id,
                    'capacity': capacidad,
                    'fixed_cost': costo,
                    'retorna_origen': retorna,
                    'speed': velocidad,        # 🆕 velocidad propia (km/h)
                    'max_trips': max_viajes    # 🆕 máx. viajes propio (K_v)
                })
                vehiculos_agregados.append(vehiculo_id)
                contador += 1
            
            # Actualizar grid
            self._actualizar_grid_vehiculos()
            
            # 🆕 BIG DATA: Guardar asignaciones completas para matriz
            if not hasattr(self, 'asignaciones_lote'):
                self.asignaciones_lote = {}
            
            # Obtener TODOS los orígenes disponibles
            if self.datos_pid and 'nodos_salida' in self.datos_pid:
                todos_origenes = sorted(self.datos_pid['nodos_salida'])
            else:
                todos_origenes = []
            
            if asignar_a_origen and origen_destino and origen_destino != "(Sin orígenes configurados)" and todos_origenes:
                # CASO 1: Asignación específica a UN origen
                # Guardar 1 (True) para origen seleccionado, 0 (False) para los demás
                for vid in vehiculos_agregados:
                    for origen in todos_origenes:
                        key = (vid, origen)
                        if origen == origen_destino:
                            self.asignaciones_lote[key] = 1  # ✅ Asignado
                        else:
                            self.asignaciones_lote[key] = 0  # ❌ NO asignado
                
                # Si la matriz ya existe, aplicar asignaciones inmediatamente
                if hasattr(self, 'asignacion_data') and self.asignacion_data:
                    for vid in vehiculos_agregados:
                        for origen in todos_origenes:
                            key = (vid, origen)
                            if key in self.asignacion_data:
                                self.asignacion_data[key].SetValue(bool(self.asignaciones_lote[key]))
                
                print(f"   🎯 Asignaciones guardadas: {len(vehiculos_agregados)} veh × {len(todos_origenes)} orígenes")
                print(f"      ✅ Asignado a: {origen_destino}")
                print(f"      ❌ NO asignados: {[o for o in todos_origenes if o != origen_destino]}")
            
            elif not asignar_a_origen and todos_origenes:
                # CASO 2: Sin asignación específica → Asignar a TODOS (default)
                # Guardar 1 (True) para TODOS los orígenes
                for vid in vehiculos_agregados:
                    for origen in todos_origenes:
                        key = (vid, origen)
                        self.asignaciones_lote[key] = 1  # ✅ Asignado a todos
                
                # Si la matriz ya existe, marcar todos
                if hasattr(self, 'asignacion_data') and self.asignacion_data:
                    for vid in vehiculos_agregados:
                        for origen in todos_origenes:
                            key = (vid, origen)
                            if key in self.asignacion_data:
                                self.asignacion_data[key].SetValue(True)
                
                print(f"   ✅ Asignaciones guardadas: {len(vehiculos_agregados)} veh asignados a TODOS los orígenes")
            
            # Mensaje de éxito
            status = "RETORNAN al origen" if retorna else "SE QUEDAN en destino"
            mensaje_asignacion = f"\n🎯 Asignados automáticamente a: {origen_destino}" if asignar_a_origen and origen_destino else ""
            
            wx.MessageBox(
                f"✅ Lote agregado exitosamente:\n\n"
                f"📋 Cantidad: {cantidad} vehículos\n"
                f"🚛 IDs: {', '.join(vehiculos_agregados)}\n"
                f"👥 Capacidad: {capacidad} personas\n"
                f"💰 Costo fijo: ${costo}\n"
                f"🔄 Configuración: {status}{mensaje_asignacion}",
                "Éxito",
                wx.OK | wx.ICON_INFORMATION
            )
        
        dlg.Destroy()
    
    def on_guardar_flota_excel(self, event):
        """
        🆕 Guardar la configuración actual de la flota en un archivo Excel.
        🔗 INCLUYE matriz de asignación Vehículo → Orígenes
        """
        if not self.vehiculos_data:
            wx.MessageBox("No hay vehículos para guardar", "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        if not EXCEL_AVAILABLE:
            wx.MessageBox("openpyxl no está instalado.\nInstale con: pip install openpyxl", 
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Sincronizar desde grid por si hubo ediciones manuales
        self._sincronizar_vehiculos_desde_grid()
        
        # Obtener orígenes disponibles
        if not self.datos_pid or 'nodos_salida' not in self.datos_pid:
            origenes = []
        else:
            origenes = sorted(self.datos_pid['nodos_salida'])
        
        # Diálogo para guardar archivo
        dlg = wx.FileDialog(
            self, 
            "Guardar Configuración de Flota",
            defaultFile="flota_vehicular.xlsx",
            wildcard="Excel files (*.xlsx)|*.xlsx",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        )
        
        if dlg.ShowModal() == wx.ID_OK:
            filepath = dlg.GetPath()
            
            try:
                # 🆕 FIX SCOPE Font (Asere 2026-05): import explícito al inicio
                # del try para garantizar nombres disponibles sin ambigüedad de
                # scope (algunas configuraciones de PYTHONPATH/launcher pueden
                # romper la importación del top-level dentro de wx event handlers).
                from openpyxl.styles import Font as _Font, PatternFill as _PatternFill, Alignment as _Alignment
                Font, PatternFill, Alignment = _Font, _PatternFill, _Alignment
                
                # Crear workbook
                wb = openpyxl.Workbook()
                ws = wb.active
                ws.title = "Flota Vehicular"
                
                # 🆕 Encabezados: Columnas fijas + Columnas dinámicas de orígenes
                headers = ["ID Vehículo", "Capacidad (pers)", "Costo Fijo ($)",
                           "Velocidad (km/h)", "Máx Viajes (K)", "Retorna al Origen"]
                
                # Agregar columna por cada origen
                for origen in origenes:
                    headers.append(f"Asignado_{origen}")
                
                ws.append(headers)
                
                # Aplicar estilo a encabezados
                for col_num, header in enumerate(headers, 1):
                    cell = ws.cell(row=1, column=col_num)
                    cell.font = Font(bold=True, color="FFFFFF")
                    
                    # Color diferente para columnas de asignación
                    if header.startswith("Asignado_"):
                        cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
                    else:
                        cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
                    
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                
                # 🆕 Datos de vehículos + asignaciones
                _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
                _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
                for vehiculo in self.vehiculos_data:
                    retorna_str = "SÍ" if vehiculo.get('retorna_origen', True) else "NO"
                    
                    # Columnas fijas
                    fila = [
                        vehiculo['id'],
                        vehiculo['capacity'],
                        vehiculo['fixed_cost'],
                        vehiculo.get('speed', _spd_def),        # 🆕 velocidad
                        vehiculo.get('max_trips', _kv_def),      # 🆕 máx. viajes
                        retorna_str
                    ]
                    
                    # 🆕 Columnas de asignación a orígenes (usar 0/1)
                    for origen in origenes:
                        key = (vehiculo['id'], origen)
                        
                        # Verificar si existe asignación en la matriz actual
                        if hasattr(self, 'asignacion_data') and self.asignacion_data and key in self.asignacion_data:
                            asignado = 1 if self.asignacion_data[key].GetValue() else 0
                        # Sino, verificar en asignaciones de lote
                        elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                            asignado = self.asignaciones_lote[key]  # Ya es 0 o 1
                        else:
                            # Default: asignado a todos
                            asignado = 1
                        
                        fila.append("SÍ" if asignado else "NO")
                    
                    ws.append(fila)
                
                # Ajustar anchos de columna
                ws.column_dimensions['A'].width = 15
                ws.column_dimensions['B'].width = 18
                ws.column_dimensions['C'].width = 15
                ws.column_dimensions['D'].width = 20
                
                # Ajustar anchos de columnas de asignación
                for i in range(len(origenes)):
                    col_letter = chr(ord('E') + i)  # E, F, G, ...
                    ws.column_dimensions[col_letter].width = 15
                
                # ═══════════════════════════════════════════════════════════════
                # 🆕 HOJA "Parametros_Temporales" — Persistencia de configuración
                # temporal junto con la flota (reproducibilidad de experimentos).
                # ═══════════════════════════════════════════════════════════════
                try:
                    if hasattr(self, 'parametros_tiempo') and self.parametros_tiempo:
                        ws_pt = wb.create_sheet("Parametros_Temporales")
                        ws_pt.append(["Parámetro", "Valor", "Descripción"])
                        descripciones = {
                            'minutes_per_unit': 'Minutos por unidad de tiempo',
                            'makespan_weight': 'Peso del makespan en F.O.',
                            'time_horizon_hours': 'Horizonte de planificación (h)',
                            'start_hour': 'Hora de inicio',
                            'avg_speed_kmh': 'Velocidad promedio (km/h)',
                            'fuel_cost_per_km': 'Costo combustible ($/km)',
                            'service_time_per_person': 'Servicio por persona (h)',
                            'max_trips_per_vehicle': 'Máx. viajes por vehículo (K)',
                        }
                        for key, val in self.parametros_tiempo.items():
                            ws_pt.append([key, val, descripciones.get(key, '')])
                        ws_pt.column_dimensions['A'].width = 28
                        ws_pt.column_dimensions['B'].width = 12
                        ws_pt.column_dimensions['C'].width = 42
                        # Encabezado con estilo (Font/PatternFill ya están en scope)
                        for c in ws_pt[1]:
                            c.fill = PatternFill(start_color="2E5496", end_color="2E5496", fill_type="solid")
                            c.font = Font(color="FFFFFF", bold=True)
                except Exception as _e_pt:
                    print(f"⚠️ Hoja Parametros_Temporales no añadida: {_e_pt}")
                # ═══════════════════════════════════════════════════════════════
                
                # Guardar
                wb.save(filepath)
                
                mensaje_asignaciones = f"\n🔗 Asignaciones guardadas: {len(origenes)} orígenes" if origenes else ""
                
                wx.MessageBox(
                    f"✅ Flota guardada exitosamente:\n\n"
                    f"📁 Archivo: {os.path.basename(filepath)}\n"
                    f"🚛 Vehículos: {len(self.vehiculos_data)}{mensaje_asignaciones}",
                    "Éxito",
                    wx.OK | wx.ICON_INFORMATION
                )
                
            except Exception as e:
                # 🆕 Traceback completo en consola para diagnóstico futuro
                import traceback as _tb
                _tb.print_exc()
                wx.MessageBox(f"Error al guardar Excel:\n{str(e)}\n\n(traceback completo impreso en consola)",
                              "Error", wx.OK | wx.ICON_ERROR)
        
        dlg.Destroy()
    
    def on_cargar_flota_excel(self, event):
        """
        🆕 Cargar configuración de flota desde un archivo Excel.
        🔗 INCLUYE carga de matriz de asignación Vehículo → Orígenes
        """
        if not EXCEL_AVAILABLE:
            wx.MessageBox("openpyxl no está instalado.\nInstale con: pip install openpyxl", 
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Diálogo para abrir archivo
        dlg = wx.FileDialog(
            self, 
            "Cargar Configuración de Flota",
            wildcard="Excel files (*.xlsx)|*.xlsx",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        )
        
        if dlg.ShowModal() == wx.ID_OK:
            filepath = dlg.GetPath()
            
            try:
                # Leer workbook
                wb = openpyxl.load_workbook(filepath)
                ws = wb.active
                
                # Leer TODOS los encabezados
                headers_archivo = [cell.value for cell in ws[1] if cell.value]
                
                # 🆕 Detección por NOMBRE de encabezado (compatible con formato
                # antiguo de 4 columnas y nuevo de 6 con Velocidad/Máx Viajes).
                def _col_idx(nombre, *alts):
                    for i_h, h in enumerate(headers_archivo):
                        if h and str(h).strip() == nombre:
                            return i_h
                    for a in alts:
                        for i_h, h in enumerate(headers_archivo):
                            if h and str(h).strip() == a:
                                return i_h
                    return None
                
                idx_id = _col_idx("ID Vehículo")
                idx_cap = _col_idx("Capacidad (pers)")
                idx_cf = _col_idx("Costo Fijo ($)")
                idx_ret = _col_idx("Retorna al Origen")
                idx_spd = _col_idx("Velocidad (km/h)")     # 🆕 puede no existir (formato viejo)
                idx_kv = _col_idx("Máx Viajes (K)")          # 🆕 puede no existir
                
                if None in (idx_id, idx_cap, idx_cf, idx_ret):
                    wx.MessageBox(
                        "Formato de archivo incorrecto.\n\n"
                        "Se requieren al menos las columnas:\n"
                        "ID Vehículo, Capacidad (pers), Costo Fijo ($), Retorna al Origen",
                        "Error de Formato", wx.OK | wx.ICON_ERROR
                    )
                    return
                
                # 🆕 Detectar columnas de asignación (Asignado_NombreOrigen)
                columnas_asignacion = {}
                for col_idx, header in enumerate(headers_archivo):
                    if header and str(header).startswith("Asignado_"):
                        nombre_origen = str(header).replace("Asignado_", "")
                        columnas_asignacion[col_idx] = nombre_origen
                
                tiene_asignaciones = len(columnas_asignacion) > 0
                print(f"   📊 Columnas de asignación detectadas: {columnas_asignacion}")
                
                # Leer datos de vehículos (desde fila 2 en adelante)
                nuevos_vehiculos = []
                asignaciones_cargadas = {}  # {(vehiculo_id, origen): bool}
                _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
                _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
                
                for row_num, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
                    if not row[idx_id]:  # Saltar filas vacías
                        continue
                    
                    vehiculo_id = str(row[idx_id]).strip()
                    try:
                        capacidad = int(row[idx_cap])
                        costo_fijo = int(row[idx_cf])
                    except (ValueError, TypeError):
                        wx.MessageBox(
                            f"Error en fila {row_num}:\n"
                            f"Capacidad y Costo Fijo deben ser números enteros",
                            "Error de Datos",
                            wx.OK | wx.ICON_ERROR
                        )
                        return
                    
                    # 🆕 Velocidad y máx. viajes (default de flota si la columna no existe)
                    velocidad = _spd_def
                    if idx_spd is not None and idx_spd < len(row) and row[idx_spd] is not None:
                        try:
                            velocidad = float(row[idx_spd])
                            if velocidad <= 0:
                                velocidad = _spd_def
                        except (ValueError, TypeError):
                            velocidad = _spd_def
                    max_viajes = _kv_def
                    if idx_kv is not None and idx_kv < len(row) and row[idx_kv] is not None:
                        try:
                            max_viajes = int(row[idx_kv])
                            if max_viajes < 1:
                                max_viajes = _kv_def
                        except (ValueError, TypeError):
                            max_viajes = _kv_def
                    
                    # Interpretar columna de retorno
                    ret_val = row[idx_ret] if idx_ret < len(row) else None
                    retorna_str = str(ret_val).strip().upper() if ret_val else "SI"
                    retorna = retorna_str in ["SÍ", "SI", "YES", "TRUE", "1", "✓"]
                    
                    nuevos_vehiculos.append({
                        'id': vehiculo_id,
                        'capacity': capacidad,
                        'fixed_cost': costo_fijo,
                        'speed': velocidad,          # 🆕
                        'max_trips': max_viajes,      # 🆕
                        'retorna_origen': retorna
                    })
                    
                    # 🆕 Leer asignaciones a orígenes (guardar como 0/1)
                    if tiene_asignaciones:
                        for col_idx, nombre_origen in columnas_asignacion.items():
                            if col_idx < len(row):
                                asignado_str = str(row[col_idx]).strip().upper() if row[col_idx] else "NO"
                                asignado = 1 if asignado_str in ["SÍ", "SI", "YES", "TRUE", "1", "✓"] else 0
                                
                                key = (vehiculo_id, nombre_origen)
                                asignaciones_cargadas[key] = asignado
                
                if not nuevos_vehiculos:
                    wx.MessageBox("No se encontraron vehículos válidos en el archivo", 
                                 "Advertencia", wx.OK | wx.ICON_WARNING)
                    return
                
                # Preguntar si reemplazar o agregar
                respuesta = wx.MessageBox(
                    f"Se encontraron {len(nuevos_vehiculos)} vehículos en el archivo.\n\n"
                    f"¿Desea REEMPLAZAR la flota actual o AGREGAR a la existente?\n\n"
                    f"SÍ = Reemplazar (borra vehículos actuales)\n"
                    f"NO = Agregar (mantiene vehículos actuales)",
                    "Modo de Carga",
                    wx.YES_NO | wx.ICON_QUESTION
                )
                
                if respuesta == wx.YES:
                    # Reemplazar
                    self.vehiculos_data = nuevos_vehiculos
                    modo = "REEMPLAZADA"
                    
                    # 🆕 Reemplazar asignaciones también
                    if tiene_asignaciones:
                        self.asignaciones_lote = asignaciones_cargadas.copy()
                    
                else:
                    # Agregar (verificando duplicados)
                    existentes = [v['id'] for v in self.vehiculos_data]
                    duplicados = []
                    agregados = 0
                    
                    for vehiculo in nuevos_vehiculos:
                        if vehiculo['id'] in existentes:
                            duplicados.append(vehiculo['id'])
                        else:
                            self.vehiculos_data.append(vehiculo)
                            agregados += 1
                    
                    modo = f"AGREGADOS {agregados}"
                    if duplicados:
                        modo += f"\n⚠️  Ignorados (duplicados): {', '.join(duplicados)}"
                    
                    # 🆕 Agregar asignaciones (solo de vehículos nuevos, no duplicados)
                    if tiene_asignaciones:
                        if not hasattr(self, 'asignaciones_lote'):
                            self.asignaciones_lote = {}
                        
                        for key, valor in asignaciones_cargadas.items():
                            vehiculo_id, origen = key
                            if vehiculo_id not in duplicados:  # Solo agregar si vehículo fue agregado
                                self.asignaciones_lote[key] = valor
                
                # Actualizar grid
                self._actualizar_grid_vehiculos()
                
                # 🆕 Si matriz ya existe, aplicar asignaciones inmediatamente (convertir 0/1 a bool)
                if tiene_asignaciones and hasattr(self, 'asignacion_data') and self.asignacion_data:
                    for key, valor in asignaciones_cargadas.items():
                        if key in self.asignacion_data:
                            self.asignacion_data[key].SetValue(bool(valor))  # Convertir 0/1 a False/True
                
                mensaje_asignaciones = f"\n🔗 {len(asignaciones_cargadas)} asignaciones cargadas" if tiene_asignaciones else ""
                
                # ═══════════════════════════════════════════════════════════════
                # 🆕 CARGA DE PARÁMETROS TEMPORALES (si la hoja existe)
                # ═══════════════════════════════════════════════════════════════
                mensaje_temporales = ""
                try:
                    if "Parametros_Temporales" in wb.sheetnames:
                        ws_pt = wb["Parametros_Temporales"]
                        cargados = 0
                        tipos = {
                            'minutes_per_unit': int, 'makespan_weight': float,
                            'time_horizon_hours': float, 'start_hour': int,
                            'avg_speed_kmh': float, 'fuel_cost_per_km': float,
                            'service_time_per_person': float,
                            'max_trips_per_vehicle': int,
                        }
                        for row in ws_pt.iter_rows(min_row=2, values_only=True):
                            if not row or row[0] is None: continue
                            k = str(row[0]).strip(); v = row[1]
                            if k in tipos and v is not None:
                                try:
                                    self.parametros_tiempo[k] = tipos[k](v)
                                    cargados += 1
                                except (ValueError, TypeError):
                                    pass
                        if cargados:
                            mensaje_temporales = f"\n⏰ {cargados} parámetros temporales restaurados"
                except Exception as _e_pt:
                    print(f"⚠️ No se pudieron cargar parámetros temporales: {_e_pt}")
                # ═══════════════════════════════════════════════════════════════
                
                wx.MessageBox(
                    f"✅ Flota cargada exitosamente:\n\n"
                    f"📁 Archivo: {os.path.basename(filepath)}\n"
                    f"🚛 Total vehículos en flota: {len(self.vehiculos_data)}\n"
                    f"📊 Modo: {modo}{mensaje_asignaciones}{mensaje_temporales}",
                    "Éxito",
                    wx.OK | wx.ICON_INFORMATION
                )
                
            except Exception as e:
                wx.MessageBox(f"Error al cargar Excel:\n{str(e)}", "Error", wx.OK | wx.ICON_ERROR)
        
        dlg.Destroy()
    
    def _actualizar_grid_vehiculos(self):
        """Actualiza el grid de vehículos incluyendo configuración de retorno"""
        # Limpiar grid
        if self.grid_vehiculos.GetNumberRows() > 0:
            self.grid_vehiculos.DeleteRows(0, self.grid_vehiculos.GetNumberRows())
        
        # Agregar filas
        self.grid_vehiculos.AppendRows(len(self.vehiculos_data))
        
        for i, vehiculo in enumerate(self.vehiculos_data):
            self.grid_vehiculos.SetCellValue(i, 0, vehiculo['id'])
            self.grid_vehiculos.SetCellValue(i, 1, str(vehiculo['capacity']))
            self.grid_vehiculos.SetCellValue(i, 2, str(vehiculo['fixed_cost']))
            # 🆕 Velocidad y máx. viajes (atributos del vehículo)
            spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
            kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
            self.grid_vehiculos.SetCellValue(i, 3, str(vehiculo.get('speed', spd_def)))
            self.grid_vehiculos.SetCellValue(i, 4, str(vehiculo.get('max_trips', kv_def)))
            # Columna de retorno a origen (col 5, default: True = retorna)
            retorna = vehiculo.get('retorna_origen', True)
            self.grid_vehiculos.SetCellValue(i, 5, "1" if retorna else "")
        
        # ─── PARCHE A.PRECARGA: refrescar K seguro al cambiar flota ───
        try:
            self._actualizar_K_recomendado()
        except Exception as _e:
            pass
        # ─── FIN ───
        
        # ─── 🚀 ASIGNACIÓN LÓGICA: auto-regenerar si hay datos pid ───
        # Cada vez que cambia la flota, asignacion_data se actualiza
        # automáticamente preservando memoria. Sin renderizar checkboxes.
        try:
            if (hasattr(self, 'datos_pid') and self.datos_pid 
                    and self.datos_pid.get('nodos_salida')
                    and self.vehiculos_data):
                self._regenerar_asignacion_silenciosa()
        except Exception as _e:
            pass
        # ─── FIN ───
    
    def _regenerar_asignacion_silenciosa(self):
        """
        Regenera asignacion_data sin diálogo (uso interno tras cambios de flota).
        
        🚀 DEFAULT SMART POR TAMAÑO (opción C):
        - |V| × |O| ≤ 100  →  "todos a todos"  (instancia chica, modelo manejable)
        - |V| × |O| > 100  →  "distribuir uniforme" (cada veh a UN origen, modelo más esparso)
        
        El umbral 100 viene del análisis: con flotas chicas el solver es rápido
        sin importar la matriz; con flotas grandes, "todos a todos" infla
        el modelo PII^D ~3-7× y demora linearmente más.
        
        Memoria de selecciones previas SIEMPRE se respeta sobre el default.
        Asignaciones de lote/Excel también se respetan.
        """
        if not self.vehiculos_data or not self.datos_pid.get('nodos_salida'):
            return
        
        origenes = sorted(self.datos_pid['nodos_salida'])
        
        # Memoria
        memoria = {}
        if hasattr(self, 'asignacion_data') and self.asignacion_data:
            for key, item in self.asignacion_data.items():
                try:
                    memoria[key] = item.GetValue()
                except Exception:
                    pass
        
        # 🚀 DEFAULT SMART: decidir según tamaño
        n_V = len(self.vehiculos_data)
        n_O = len(origenes)
        n_celdas = n_V * n_O
        UMBRAL_DEFAULT = 100  # |V|×|O| <= 100 → todos a todos; sino → distribuir uniforme
        
        if n_celdas <= UMBRAL_DEFAULT:
            modo_default = 'todos_a_todos'
        else:
            modo_default = 'distribuir_uniforme'
        
        # Pre-computar asignación de bloques contiguos (para distribución uniforme)
        # vehiculo_idx → origen asignado (índice en `origenes`)
        if modo_default == 'distribuir_uniforme':
            cuota = n_V // n_O
            residuo = n_V - cuota * n_O
            origen_de_vehiculo = {}  # idx_v → idx_o
            idx = 0
            for i_o, origen in enumerate(origenes):
                n_para_este = cuota + (1 if i_o < residuo else 0)
                for _ in range(n_para_este):
                    if idx < n_V:
                        origen_de_vehiculo[idx] = i_o
                        idx += 1
        
        self.asignacion_data = {}
        for i_v, vehiculo in enumerate(self.vehiculos_data):
            for i_o, origen in enumerate(origenes):
                key = (vehiculo['id'], origen)
                if key in memoria:
                    val = memoria[key]
                elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                    val = bool(self.asignaciones_lote[key])
                elif modo_default == 'todos_a_todos':
                    val = True
                else:
                    # distribuir_uniforme: vehículo i_v → origen origen_de_vehiculo[i_v]
                    val = (origen_de_vehiculo.get(i_v, -1) == i_o)
                self.asignacion_data[key] = _AsignacionDual(val)
        
        # Logging informativo (solo en silenciosa, sin MessageBox)
        try:
            n_activas = sum(1 for item in self.asignacion_data.values() if item.GetValue())
            print(f"   🔗 Asignación V↔O auto-poblada: {n_activas}/{n_celdas} celdas "
                  f"(modo: {modo_default}, |V|={n_V}, |O|={n_O})")
        except Exception:
            pass
        
        try:
            self._refrescar_resumen_asignacion()
        except Exception:
            pass
    
    def _sincronizar_vehiculos_desde_grid(self, silencioso=False):
        """
        🆕 Lee los datos actualizados del grid de vehículos (incluyendo columna de retorno).
        
        Esto permite que el usuario edite directamente en el grid y los cambios
        se reflejen en self.vehiculos_data antes de resolver el modelo.
        
        silencioso=True omite el resumen por consola (para sincronización por
        cada edición de celda, donde imprimir toda la flota sería ruidoso).
        """
        if self.grid_vehiculos.GetNumberRows() == 0:
            return
        
        # Actualizar vehiculos_data desde el grid
        for i in range(self.grid_vehiculos.GetNumberRows()):
            if i < len(self.vehiculos_data):
                # Leer valores del grid
                vid = self.grid_vehiculos.GetCellValue(i, 0).strip()
                try:
                    cap = int(self.grid_vehiculos.GetCellValue(i, 1))
                except:
                    cap = self.vehiculos_data[i].get('capacity', 30)
                try:
                    costo = int(self.grid_vehiculos.GetCellValue(i, 2))
                except:
                    costo = self.vehiculos_data[i].get('fixed_cost', 100)
                
                # 🆕 Velocidad (col 3) y máx. viajes (col 4)
                spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
                kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
                try:
                    velocidad = float(self.grid_vehiculos.GetCellValue(i, 3))
                    if velocidad <= 0:
                        velocidad = self.vehiculos_data[i].get('speed', spd_def)
                except:
                    velocidad = self.vehiculos_data[i].get('speed', spd_def)
                try:
                    max_viajes = int(self.grid_vehiculos.GetCellValue(i, 4))
                    if max_viajes < 1:
                        max_viajes = self.vehiculos_data[i].get('max_trips', kv_def)
                except:
                    max_viajes = self.vehiculos_data[i].get('max_trips', kv_def)
                
                # Leer columna de retorno (columna 5)
                retorna_str = self.grid_vehiculos.GetCellValue(i, 5).strip()
                retorna = retorna_str in ('1', 'True', 'true', 'TRUE', '✓')
                
                # Actualizar datos
                self.vehiculos_data[i]['id'] = vid if vid else self.vehiculos_data[i]['id']
                self.vehiculos_data[i]['capacity'] = cap
                self.vehiculos_data[i]['fixed_cost'] = costo
                self.vehiculos_data[i]['speed'] = velocidad        # 🆕
                self.vehiculos_data[i]['max_trips'] = max_viajes    # 🆕
                self.vehiculos_data[i]['retorna_origen'] = retorna
        
        # Mostrar resumen en consola (omitido en sincronización por celda)
        if not silencioso:
            print(f"\n   📋 Configuración de vehículos sincronizada desde grid:")
            for v in self.vehiculos_data:
                status = "🔄 RETORNA" if v.get('retorna_origen', True) else "📍 QUEDA"
                print(f"      {v['id']}: Cap={v['capacity']}, Costo=${v['fixed_cost']}, {status}")
    
    def _analizar_flota(self):
        """
        🆕 Analiza la flota actual y devuelve (grupos, advertencias, totales)
        sin imprimir. Reutilizable por el diagnóstico de consola y por el
        diálogo 'Ver Flota Actual'.
        """
        from collections import Counter, defaultdict
        # Sincronizar primero desde el grid para reflejar ediciones recientes
        try:
            if hasattr(self, '_sincronizar_vehiculos_desde_grid'):
                self._sincronizar_vehiculos_desde_grid(silencioso=True)
        except Exception:
            pass
        veh = self.vehiculos_data or []
        advertencias = []

        # IDs duplicados
        ids = [v['id'] for v in veh]
        dup = [i for i, n in Counter(ids).items() if n > 1]
        if dup:
            advertencias.append(f"IDs de vehículo DUPLICADOS: {dup}")

        def _prefijo(vid):
            s = str(vid)
            for t in ('Camiones', 'Camion', 'Buses', 'Bus'):
                if t in s:
                    return t.rstrip('es')
            return 'genérico'

        attrs_por_tipo = defaultdict(set)
        for v in veh:
            attrs_por_tipo[_prefijo(v['id'])].add(
                (v.get('capacity'), v.get('fixed_cost'),
                 v.get('speed'), v.get('max_trips'),
                 bool(v.get('retorna_origen', True)))
            )
        for tipo, attrs in attrs_por_tipo.items():
            if len(attrs) > 1:
                advertencias.append(
                    f"Vehículos tipo '{tipo}' con ATRIBUTOS MEZCLADOS "
                    f"({len(attrs)} variantes de cap/costo/vel/K/retorno) — "
                    f"posible carga AGREGADA sobre flota previa.")

        # Agrupar por atributos idénticos
        grupos = Counter(
            (v.get('capacity'), v.get('fixed_cost'), v.get('speed'),
             v.get('max_trips'), bool(v.get('retorna_origen', True)))
            for v in veh
        )
        totales = {
            'n_veh': len(veh),
            'cap_total': sum(v.get('capacity', 0) for v in veh),
            'n_retornan': sum(1 for v in veh if v.get('retorna_origen', True)),
            'n_no_retornan': sum(1 for v in veh if not v.get('retorna_origen', True)),
        }
        return grupos, advertencias, totales

    def _diagnosticar_flota(self):
        """
        🆕 Diagnóstico de consistencia de la flota ANTES de resolver (consola).
        Devuelve la lista de advertencias (vacía si todo está limpio).
        """
        grupos, advertencias, totales = self._analizar_flota()
        print("\n   ╔════════════════════════════════════════════════════════╗")
        print("   ║ 🚚 DIAGNÓSTICO DE FLOTA (lo que entrará al solver)      ║")
        print("   ╚════════════════════════════════════════════════════════╝")
        print(f"   Total vehículos: {totales['n_veh']}  |  "
              f"Cap. agregada: {totales['cap_total']}  |  "
              f"Retornan: {totales['n_retornan']}  No retornan: {totales['n_no_retornan']}")
        for (cap, cf, spd, kv, ret), n in sorted(grupos.items(),
                                                 key=lambda x: (x[0][1], x[0][0])):
            r = "retorna" if ret else "NO retorna"
            print(f"      {n:>3}× cap={cap}, costo_fijo=${cf}, vel={spd}, K={kv}, {r}")
        if advertencias:
            print("\n   ⚠️  ADVERTENCIAS DE CONSISTENCIA:")
            for a in advertencias:
                print(f"      • {a}")
            print("      → Si esperabas otra flota, recarga el Excel en modo "
                  "REEMPLAZAR (no AGREGAR).")
        else:
            print("   ✅ Flota consistente.")
        return advertencias

    def on_ver_flota_actual(self, event):
        """
        🆕 Muestra un diálogo con la flota actual en tiempo real: tabla de
        vehículos con sus características, resumen agrupado por tipo y
        advertencias de consistencia. Útil para verificar ANTES de optimizar.
        """
        grupos, advertencias, totales = self._analizar_flota()
        veh = self.vehiculos_data or []

        dlg = wx.Dialog(self, title="🔍 Flota Actual", size=(720, 560))
        panel = wx.Panel(dlg)
        sizer = wx.BoxSizer(wx.VERTICAL)

        # Encabezado con totales
        titulo = wx.StaticText(
            panel,
            label=(f"Flota actual: {totales['n_veh']} vehículos  |  "
                   f"Capacidad agregada: {totales['cap_total']} pers  |  "
                   f"Retornan: {totales['n_retornan']}  ·  "
                   f"No retornan: {totales['n_no_retornan']}"))
        titulo.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL,
                               wx.FONTWEIGHT_BOLD))
        sizer.Add(titulo, 0, wx.ALL, 10)

        # Resumen agrupado
        box_resumen = wx.StaticBoxSizer(wx.VERTICAL, panel,
                                        "Resumen agrupado (por características idénticas)")
        if veh:
            for (cap, cf, spd, kv, ret), n in sorted(
                    grupos.items(), key=lambda x: (x[0][1], x[0][0])):
                r = "🔄 retorna" if ret else "📍 NO retorna"
                txt = wx.StaticText(
                    panel,
                    label=f"   {n:>3}×   cap={cap} pers,  costo fijo=${cf},  "
                          f"vel={spd} km/h,  K={kv},  {r}")
                box_resumen.Add(txt, 0, wx.ALL, 2)
        else:
            box_resumen.Add(wx.StaticText(panel, label="   (flota vacía)"), 0, wx.ALL, 4)
        sizer.Add(box_resumen, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)

        # Advertencias
        if advertencias:
            box_adv = wx.StaticBoxSizer(wx.VERTICAL, panel, "⚠️ Advertencias")
            for a in advertencias:
                t = wx.StaticText(panel, label=f"   • {a}")
                t.SetForegroundColour(wx.Colour(180, 60, 0))
                box_adv.Add(t, 0, wx.ALL, 2)
            nota = wx.StaticText(
                panel,
                label="   → Si esperabas otra flota, recarga el Excel en modo "
                      "REEMPLAZAR (no AGREGAR).")
            nota.SetForegroundColour(wx.Colour(180, 60, 0))
            box_adv.Add(nota, 0, wx.ALL, 2)
            sizer.Add(box_adv, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)
        else:
            ok = wx.StaticText(panel, label="✅ Flota consistente.")
            ok.SetForegroundColour(wx.Colour(0, 130, 0))
            sizer.Add(ok, 0, wx.LEFT | wx.TOP, 12)

        # Tabla detallada (grid de solo lectura)
        # 🆕 Columna adicional "Orígenes": muestra a qué nodos A está anclado
        # cada vehículo, leído de la asignación V↔O activa.
        def _origenes_de_vid(vid):
            """Lee orígenes activos para vid desde checkboxes o lote."""
            orig = []
            try:
                if hasattr(self, 'asignacion_data') and self.asignacion_data:
                    for (v_, o_), chk in self.asignacion_data.items():
                        if v_ == vid:
                            try:
                                if chk.GetValue():
                                    orig.append(o_)
                            except Exception:
                                pass
                elif hasattr(self, 'asignaciones_lote') and self.asignaciones_lote:
                    for (v_, o_), val in self.asignaciones_lote.items():
                        if v_ == vid and bool(val):
                            orig.append(o_)
            except Exception:
                pass
            return sorted(set(orig))

        grid = wx.grid.Grid(panel)
        grid.CreateGrid(len(veh), 7)  # 6 → 7 columnas (añadida Orígenes)
        for c, h in enumerate(["ID", "Cap.", "Costo fijo $", "Vel km/h",
                               "Máx viajes", "Retorna", "Orígenes"]):
            grid.SetColLabelValue(c, h)
        _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
        _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
        for i, v in enumerate(veh):
            vid = str(v.get('id', ''))
            grid.SetCellValue(i, 0, vid)
            grid.SetCellValue(i, 1, str(v.get('capacity', '')))
            grid.SetCellValue(i, 2, str(v.get('fixed_cost', '')))
            grid.SetCellValue(i, 3, str(v.get('speed', _spd_def)))
            grid.SetCellValue(i, 4, str(v.get('max_trips', _kv_def)))
            grid.SetCellValue(i, 5, "Sí" if v.get('retorna_origen', True) else "No")
            # 🆕 Orígenes anclados al vehículo
            orig_list = _origenes_de_vid(vid)
            grid.SetCellValue(i, 6, ", ".join(orig_list) if orig_list else "— (sin asignar)")
            for c in range(7):
                grid.SetReadOnly(i, c)
        grid.AutoSizeColumns()
        grid.EnableEditing(False)
        sizer.Add(grid, 1, wx.EXPAND | wx.ALL, 10)

        btn_cerrar = wx.Button(panel, wx.ID_OK, "Cerrar")
        sizer.Add(btn_cerrar, 0, wx.ALL | wx.CENTER, 8)
        panel.SetSizer(sizer)
        dlg.ShowModal()
        dlg.Destroy()
    
    def _on_celda_entrada_cambiada(self, event):
        """
        🆕 Handler genérico (DialogoModuloPIID): confirma INMEDIATAMENTE una
        edición manual en el grid de vehículos y re-sincroniza self.vehiculos_data
        + el K recomendado, sin esperar a que el usuario dispare el solver.
        """
        try:
            grid = event.GetEventObject()
        except Exception:
            grid = None
        # Confirmar la edición pendiente para que GetCellValue lea el valor nuevo
        try:
            if grid is not None and grid.IsCellEditControlEnabled():
                grid.SaveEditControlValue()
        except Exception:
            pass
        # Re-sincronizar el dato del modelo según el grid editado
        try:
            if grid is getattr(self, 'grid_vehiculos', None):
                if hasattr(self, '_sincronizar_vehiculos_desde_grid'):
                    self._sincronizar_vehiculos_desde_grid(silencioso=True)
                if hasattr(self, '_actualizar_K_recomendado'):
                    self._actualizar_K_recomendado()
        except Exception as _e:
            print(f"   ⚠️ Re-sincronización tras edición no crítica: {_e}")
        event.Skip()
    
    def on_regenerar_matriz(self, event):
        """
        Regenera la matriz de asignación Origen × Vehículo (ADAPTATIVA).
        
        🚀 PARCHE ASIGNACIÓN ADAPTATIVA:
        Según el tamaño |V|×|O|, elige entre 3 modos:
        
        - n ≤ 200:    matriz visual con checkboxes (comportamiento original)
        - n ≤ 5000:   panel con botones de asignación masiva + tabla resumen
        - n > 5000:   solo botones lógicos (sin matriz visual; evita colgar wx)
        
        En TODOS los modos, `asignacion_data[(vid, oid)]` expone GetValue()
        y SetValue() — el resto del código (validaciones, exportaciones,
        modelos PII^D/PII^R/ARO) funciona igual sin cambios.
        
        🧠 MEMORIA: Guarda las selecciones previas y las restaura.
        """
        if not self.vehiculos_data:
            wx.MessageBox("Primero agregue vehículos en la pestaña 'Flota'", 
                         "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        # Obtener orígenes de PI^D
        origenes = sorted(self.datos_pid['nodos_salida'])
        
        # 🧠 GUARDAR MEMORIA: Estado actual antes de regenerar
        memoria_asignaciones = {}
        if hasattr(self, 'asignacion_data') and self.asignacion_data:
            for key, item in self.asignacion_data.items():
                try:
                    memoria_asignaciones[key] = item.GetValue()
                except Exception:
                    pass
            print(f"   💾 Memoria guardada: {len(memoria_asignaciones)} asignaciones previas")
        
        # Limpiar
        self.sizer_matriz.Clear(True)
        self.asignacion_data = {}
        
        # ─── DECISIÓN ADAPTATIVA ───
        n_celdas = len(self.vehiculos_data) * len(origenes)
        
        UMBRAL_VISUAL = 200      # ≤200 celdas → checkboxes visuales
        UMBRAL_RESUMEN = 5000    # ≤5000 celdas → botones masivos + resumen
        # >5000 celdas → solo botones masivos
        
        if n_celdas <= UMBRAL_VISUAL:
            self._regenerar_matriz_visual(origenes, memoria_asignaciones)
        elif n_celdas <= UMBRAL_RESUMEN:
            self._regenerar_matriz_resumen(origenes, memoria_asignaciones)
        else:
            self._regenerar_matriz_masiva(origenes, memoria_asignaciones)
        
        try:
            self.scroll_asignacion.Layout()
            self.scroll_asignacion.FitInside()
        except Exception:
            pass
    
    def _regenerar_matriz_visual(self, origenes, memoria):
        """Modo VISUAL: matriz tradicional con checkboxes (≤ 200 celdas)."""
        # Header: primera columna vacía, luego vehículos
        self.sizer_matriz.Add(
            wx.StaticText(self.scroll_asignacion, label="Origen \\ Vehículo"), 
            0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5
        )
        
        for vehiculo in self.vehiculos_data:
            txt = wx.StaticText(self.scroll_asignacion, label=vehiculo['id'])
            font_bold = wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
            txt.SetFont(font_bold)
            txt.SetForegroundColour(wx.BLUE)
            self.sizer_matriz.Add(txt, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        
        # Ajustar número de columnas
        self.sizer_matriz.SetCols(len(self.vehiculos_data) + 1)
        
        # Filas: cada origen
        asignaciones_restauradas = 0
        asignaciones_lote_aplicadas = 0
        
        for origen in origenes:
            # Etiqueta origen
            txt_origen = wx.StaticText(self.scroll_asignacion, label=origen)
            font_bold = wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
            txt_origen.SetFont(font_bold)
            txt_origen.SetForegroundColour(wx.Colour(0, 100, 0))
            self.sizer_matriz.Add(txt_origen, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
            
            # Checkboxes para cada vehículo
            for vehiculo in self.vehiculos_data:
                chk = wx.CheckBox(self.scroll_asignacion, label="")
                key = (vehiculo['id'], origen)
                self.asignacion_data[key] = chk
                
                # 🧠 RESTAURAR MEMORIA: Prioridad memoria > lote > default
                if key in memoria:
                    chk.SetValue(memoria[key])
                    asignaciones_restauradas += 1
                elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                    valor = bool(self.asignaciones_lote[key])
                    chk.SetValue(valor)
                    asignaciones_lote_aplicadas += 1
                else:
                    # Default: True a menos que el vehículo tenga asignaciones de lote
                    # SOLO para otros orígenes (entonces este se queda False)
                    tiene_asignaciones = False
                    if hasattr(self, 'asignaciones_lote'):
                        for k in self.asignaciones_lote.keys():
                            if k[0] == vehiculo['id']:
                                tiene_asignaciones = True
                                break
                    chk.SetValue(not tiene_asignaciones)
                
                self.sizer_matriz.Add(chk, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        
        # Mensaje
        mensaje = (f"Matriz visual generada: {len(origenes)} orígenes × "
                   f"{len(self.vehiculos_data)} vehículos = {len(self.asignacion_data)} celdas")
        if asignaciones_restauradas > 0:
            mensaje += f"\n🧠 {asignaciones_restauradas} asignaciones restauradas desde memoria"
        if asignaciones_lote_aplicadas > 0:
            mensaje += f"\n🎯 {asignaciones_lote_aplicadas} asignaciones de lote aplicadas"
        wx.MessageBox(mensaje, "Éxito", wx.OK | wx.ICON_INFORMATION)
    
    def _regenerar_matriz_resumen(self, origenes, memoria):
        """
        Modo RESUMEN: botones de asignación masiva + tabla resumen por origen.
        
        Para |V|×|O| entre 200 y 5000 celdas: demasiado para checkboxes
        cómodos pero todavía manejable como vista resumen.
        """
        self.sizer_matriz.SetCols(1)
        
        # Encabezado informativo
        info_txt = wx.StaticText(
            self.scroll_asignacion,
            label=(f"📊 MODO RESUMEN ADAPTATIVO\n"
                   f"   {len(self.vehiculos_data)} vehículos × {len(origenes)} orígenes "
                   f"= {len(self.vehiculos_data) * len(origenes):,} celdas\n"
                   f"   Excede umbral visual (200). Se usa asignación lógica.")
        )
        info_txt.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        info_txt.SetForegroundColour(wx.Colour(60, 60, 60))
        self.sizer_matriz.Add(info_txt, 0, wx.ALL, 10)
        
        # Botones masivos
        panel_btn = wx.Panel(self.scroll_asignacion)
        sb = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_todos = wx.Button(panel_btn, label="✅ Todos a todos")
        btn_todos.SetBackgroundColour(wx.Colour(220, 240, 220))
        btn_todos.Bind(wx.EVT_BUTTON, self.on_asignar_todos_a_todos)
        sb.Add(btn_todos, 0, wx.RIGHT, 5)
        
        btn_unif = wx.Button(panel_btn, label="📐 Distribuir uniformemente")
        btn_unif.Bind(wx.EVT_BUTTON, self.on_distribuir_uniforme)
        sb.Add(btn_unif, 0, wx.RIGHT, 5)
        
        btn_limpiar = wx.Button(panel_btn, label="🗑️ Limpiar todo")
        btn_limpiar.SetBackgroundColour(wx.Colour(255, 220, 220))
        btn_limpiar.Bind(wx.EVT_BUTTON, self.on_limpiar_asignaciones)
        sb.Add(btn_limpiar, 0, wx.RIGHT, 5)
        
        panel_btn.SetSizer(sb)
        self.sizer_matriz.Add(panel_btn, 0, wx.ALL, 10)
        
        # Inicializar asignacion_data con _AsignacionDual
        for vehiculo in self.vehiculos_data:
            for origen in origenes:
                key = (vehiculo['id'], origen)
                # Restaurar memoria si existe; sino default True (todos a todos)
                if key in memoria:
                    val = memoria[key]
                elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                    val = bool(self.asignaciones_lote[key])
                else:
                    val = True
                self.asignacion_data[key] = _AsignacionDual(val)
        
        # Tabla resumen por origen (lectura)
        sizer_resumen = wx.StaticBoxSizer(
            wx.VERTICAL, self.scroll_asignacion,
            "Resumen por origen (cuántos vehículos asignados)"
        )
        
        self.lbl_resumen_asignacion = wx.StaticText(self.scroll_asignacion, label="")
        font_mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.lbl_resumen_asignacion.SetFont(font_mono)
        sizer_resumen.Add(self.lbl_resumen_asignacion, 0, wx.ALL, 10)
        
        self.sizer_matriz.Add(sizer_resumen, 0, wx.ALL | wx.EXPAND, 10)
        
        self._refrescar_resumen_asignacion()
    
    def _regenerar_matriz_masiva(self, origenes, memoria):
        """
        Modo MASIVO: solo botones de asignación lógica, sin matriz visual.
        
        Para |V|×|O| > 5000 celdas: renderizar checkboxes cuelga wxPython.
        Toda la asignación se maneja por dict interno + botones masivos.
        """
        self.sizer_matriz.SetCols(1)
        
        info_txt = wx.StaticText(
            self.scroll_asignacion,
            label=(f"⚙️ MODO ASIGNACIÓN MASIVA (FLOTA GIGANTE)\n"
                   f"   {len(self.vehiculos_data):,} vehículos × {len(origenes)} orígenes "
                   f"= {len(self.vehiculos_data) * len(origenes):,} celdas\n"
                   f"   No se renderiza matriz visual (excede 5,000 celdas).\n"
                   f"   La asignación se maneja LÓGICAMENTE — el modelo PII^D recibe\n"
                   f"   la matriz V↔O sin necesidad de checkboxes individuales.")
        )
        info_txt.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        info_txt.SetForegroundColour(wx.Colour(180, 100, 0))
        self.sizer_matriz.Add(info_txt, 0, wx.ALL, 15)
        
        # Botones masivos
        panel_btn = wx.Panel(self.scroll_asignacion)
        sb = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_todos = wx.Button(panel_btn, label="✅ Todos los vehículos a todos los orígenes",
                              size=(280, 35))
        btn_todos.SetBackgroundColour(wx.Colour(200, 230, 200))
        btn_todos.Bind(wx.EVT_BUTTON, self.on_asignar_todos_a_todos)
        sb.Add(btn_todos, 0, wx.RIGHT, 5)
        
        btn_unif = wx.Button(panel_btn, label="📐 Distribuir |V|/|O| por origen", size=(220, 35))
        btn_unif.Bind(wx.EVT_BUTTON, self.on_distribuir_uniforme)
        sb.Add(btn_unif, 0, wx.RIGHT, 5)
        
        btn_limpiar = wx.Button(panel_btn, label="🗑️ Limpiar todo", size=(140, 35))
        btn_limpiar.SetBackgroundColour(wx.Colour(255, 220, 220))
        btn_limpiar.Bind(wx.EVT_BUTTON, self.on_limpiar_asignaciones)
        sb.Add(btn_limpiar, 0, wx.RIGHT, 5)
        
        panel_btn.SetSizer(sb)
        self.sizer_matriz.Add(panel_btn, 0, wx.ALL, 15)
        
        # Inicializar asignacion_data — DEFAULT: todos a todos (más conservador)
        for vehiculo in self.vehiculos_data:
            for origen in origenes:
                key = (vehiculo['id'], origen)
                if key in memoria:
                    val = memoria[key]
                elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                    val = bool(self.asignaciones_lote[key])
                else:
                    val = True  # default conservador
                self.asignacion_data[key] = _AsignacionDual(val)
        
        # Resumen
        sizer_resumen = wx.StaticBoxSizer(
            wx.VERTICAL, self.scroll_asignacion,
            "Resumen lógico de asignaciones"
        )
        self.lbl_resumen_asignacion = wx.StaticText(self.scroll_asignacion, label="")
        font_mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.lbl_resumen_asignacion.SetFont(font_mono)
        sizer_resumen.Add(self.lbl_resumen_asignacion, 0, wx.ALL, 10)
        self.sizer_matriz.Add(sizer_resumen, 0, wx.ALL | wx.EXPAND, 10)
        
        self._refrescar_resumen_asignacion()
    
    def _refrescar_resumen_asignacion(self):
        """Actualiza la etiqueta resumen con conteos por origen."""
        if not hasattr(self, 'lbl_resumen_asignacion'):
            return
        
        origenes = sorted(self.datos_pid['nodos_salida'])
        n_V = len(self.vehiculos_data)
        
        lineas = []
        total_asignaciones = 0
        for origen in origenes:
            n_asignados = sum(
                1 for v in self.vehiculos_data
                if (v['id'], origen) in self.asignacion_data
                and self.asignacion_data[(v['id'], origen)].GetValue()
            )
            total_asignaciones += n_asignados
            pct = (n_asignados / n_V * 100) if n_V > 0 else 0
            estado = "✅" if n_asignados > 0 else "⚠️ SIN VEHÍCULOS"
            lineas.append(f"  {origen:<8}  {n_asignados:>5} / {n_V:<5} vehículos asignados  ({pct:>5.1f}%)  {estado}")
        
        n_celdas = n_V * len(origenes)
        pct_global = (total_asignaciones / n_celdas * 100) if n_celdas > 0 else 0
        
        txt = (
            f"Total asignaciones activas: {total_asignaciones:,} / {n_celdas:,} celdas ({pct_global:.1f}%)\n"
            f"\n"
            + "\n".join(lineas)
        )
        self.lbl_resumen_asignacion.SetLabel(txt)
        try:
            self.lbl_resumen_asignacion.GetParent().Layout()
        except Exception:
            pass
    
    def on_regenerar_asignacion_logica(self, event=None):
        """
        🚀 ASIGNACIÓN LÓGICA (sin matriz visual) — botón manual.
        
        Puebla `asignacion_data[(vid, oid)] = _AsignacionDual(bool)` para todos
        los pares (vehículo, origen) sin renderizar checkboxes.
        
        🚀 DEFAULT SMART POR TAMAÑO (opción C):
        - |V| × |O| ≤ 100  →  "todos a todos"  (instancia chica)
        - |V| × |O| > 100  →  "distribuir uniforme" (modelo más esparso)
        
        Política de inicialización:
        1. Memoria previa de la sesión (si existe)
        2. Asignaciones de lote/Excel (si existen)
        3. Default según tamaño |V|×|O|
        
        Compatible con cualquier tamaño: 5 vehículos o 300,000.
        El modelo backend recibe `asignacion_data` exactamente igual que antes.
        """
        if not self.vehiculos_data:
            wx.MessageBox(
                "Primero agregue vehículos en la sección 'Configuración de Flota'.",
                "Aviso", wx.OK | wx.ICON_WARNING
            )
            return
        
        if not self.datos_pid or not self.datos_pid.get('nodos_salida'):
            wx.MessageBox(
                "No hay orígenes definidos en PI^D.",
                "Aviso", wx.OK | wx.ICON_WARNING
            )
            return
        
        origenes = sorted(self.datos_pid['nodos_salida'])
        
        # Memoria de sesión previa
        memoria = {}
        if hasattr(self, 'asignacion_data') and self.asignacion_data:
            for key, item in self.asignacion_data.items():
                try:
                    memoria[key] = item.GetValue()
                except Exception:
                    pass
        
        # 🚀 DEFAULT SMART por tamaño
        n_V = len(self.vehiculos_data)
        n_O = len(origenes)
        n_celdas = n_V * n_O
        UMBRAL_DEFAULT = 100
        modo_default = 'todos_a_todos' if n_celdas <= UMBRAL_DEFAULT else 'distribuir_uniforme'
        
        # Pre-computar bloques contiguos para distribución uniforme
        if modo_default == 'distribuir_uniforme':
            cuota = n_V // n_O
            residuo = n_V - cuota * n_O
            origen_de_vehiculo = {}
            idx = 0
            for i_o, origen in enumerate(origenes):
                n_para_este = cuota + (1 if i_o < residuo else 0)
                for _ in range(n_para_este):
                    if idx < n_V:
                        origen_de_vehiculo[idx] = i_o
                        idx += 1
        
        # Limpiar y re-poblar
        self.asignacion_data = {}
        n_restauradas = 0
        n_de_lote = 0
        n_default = 0
        
        for i_v, vehiculo in enumerate(self.vehiculos_data):
            for i_o, origen in enumerate(origenes):
                key = (vehiculo['id'], origen)
                if key in memoria:
                    val = memoria[key]
                    n_restauradas += 1
                elif hasattr(self, 'asignaciones_lote') and key in self.asignaciones_lote:
                    val = bool(self.asignaciones_lote[key])
                    n_de_lote += 1
                elif modo_default == 'todos_a_todos':
                    val = True
                    n_default += 1
                else:
                    val = (origen_de_vehiculo.get(i_v, -1) == i_o)
                    n_default += 1
                self.asignacion_data[key] = _AsignacionDual(val)
        
        # Refrescar etiqueta
        try:
            self._refrescar_resumen_asignacion()
        except Exception:
            pass
        
        n_total = len(self.asignacion_data)
        n_activas = sum(1 for item in self.asignacion_data.values() if item.GetValue())
        
        # Etiqueta humana del modo default
        modo_humano = ("todos los vehículos a todos los orígenes"
                       if modo_default == 'todos_a_todos'
                       else "distribución uniforme (1 vehículo → 1 origen)")
        
        msg = (
            f"✅ Asignación regenerada (modo {'CHICO' if modo_default == 'todos_a_todos' else 'GRANDE'})\n\n"
            f"Vehículos:        {n_V:,}\n"
            f"Orígenes:         {n_O}\n"
            f"Total celdas:     {n_total:,}\n"
            f"Celdas activas:   {n_activas:,} ({n_activas*100/max(1,n_total):.1f}%)\n\n"
            f"Default aplicado: {modo_humano}\n\n"
            f"De memoria:       {n_restauradas:,}\n"
            f"De lote/Excel:    {n_de_lote:,}\n"
            f"Default smart:    {n_default:,}\n\n"
            f"Umbral usado: |V|×|O| ≤ {UMBRAL_DEFAULT} → todos a todos; sino → distribuir."
        )
        wx.MessageBox(msg, "Asignación regenerada", wx.OK | wx.ICON_INFORMATION)
        print(f"   ✅ Asignación regenerada: {n_V}V × {n_O}O = {n_total:,} celdas, "
              f"{n_activas} activas ({modo_default})")
    
    def on_asignar_todos_a_todos(self, event):
        """Marca TODAS las celdas de la matriz V×O."""
        # Si asignacion_data está vacía, primero regenerarla
        if not self.asignacion_data and self.vehiculos_data:
            self.on_regenerar_asignacion_logica()
            return
        
        for key, item in self.asignacion_data.items():
            try:
                item.SetValue(True)
            except Exception:
                pass
        self._refrescar_resumen_asignacion()
        n = len(self.asignacion_data)
        wx.MessageBox(
            f"✅ {n:,} asignaciones marcadas\n"
            f"Todos los vehículos pueden servir a todos los orígenes.",
            "Asignación masiva", wx.OK | wx.ICON_INFORMATION
        )
        print(f"   ✅ Asignación masiva: todos a todos ({n:,} celdas)")
    
    def on_distribuir_uniforme(self, event):
        """
        Distribuye |V|/|O| vehículos por origen de forma round-robin.
        
        Si |V|=300 y |O|=3 → cada origen recibe 100 vehículos:
            V1..V100   → A1
            V101..V200 → A2
            V201..V300 → A3
        """
        origenes = sorted(self.datos_pid['nodos_salida'])
        n_O = len(origenes)
        n_V = len(self.vehiculos_data)
        
        if n_O == 0:
            return
        
        # Limpiar
        for item in self.asignacion_data.values():
            try:
                item.SetValue(False)
            except Exception:
                pass
        
        # Round-robin: vehículo i → origen[i % n_O]
        # Mejor: dividir en bloques contiguos para claridad
        cuota = n_V // n_O
        residuo = n_V - cuota * n_O
        
        idx = 0
        for i, origen in enumerate(origenes):
            n_para_este = cuota + (1 if i < residuo else 0)
            for _ in range(n_para_este):
                if idx < n_V:
                    vid = self.vehiculos_data[idx]['id']
                    key = (vid, origen)
                    if key in self.asignacion_data:
                        self.asignacion_data[key].SetValue(True)
                    idx += 1
        
        self._refrescar_resumen_asignacion()
        wx.MessageBox(
            f"📐 Distribución uniforme aplicada\n\n"
            f"Vehículos: {n_V:,}  |  Orígenes: {n_O}\n"
            f"Cada origen recibe ~{cuota}-{cuota+1} vehículos.",
            "Distribución uniforme", wx.OK | wx.ICON_INFORMATION
        )
        print(f"   📐 Distribución uniforme: ~{cuota}-{cuota+1} veh/origen")
    
    def on_limpiar_asignaciones(self, event):
        """Desmarca todas las asignaciones."""
        for item in self.asignacion_data.values():
            try:
                item.SetValue(False)
            except Exception:
                pass
        self._refrescar_resumen_asignacion()
        print(f"   🗑️ Asignaciones limpiadas")
    
    def on_optimizar(self, event):
        """Optimiza el modelo PII^D con los datos configurados"""
        # ─── PARCHE OPCIÓN B: Confirmar edición pendiente en grids ───
        for grid_attr in ('grid_vehiculos', 'grid_asignacion', 'grid_temporal',
                          'grid_distancias', 'grid_familias', 'grid_nodos_cap',
                          'grid_capacidades', 'grid_nodos'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        # ─── FIN PARCHE OPCIÓN B ───
        
        # Validar datos
        if not self.vehiculos_data:
            wx.MessageBox("Debe configurar la flota vehicular", "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # 🚀 Si asignacion_data está vacía (caso edge), regenerar silenciosa.
        # No bloqueamos al usuario pidiéndole que "vaya a la pestaña Asignación"
        # porque esa pestaña ya no existe — la asignación es lógica y automática.
        if not self.asignacion_data:
            try:
                self._regenerar_asignacion_silenciosa()
            except Exception as _e:
                pass
            if not self.asignacion_data:
                wx.MessageBox(
                    "No se pudo generar asignación V↔O.\n"
                    "Verifique que haya vehículos y orígenes definidos.",
                    "Error", wx.OK | wx.ICON_ERROR
                )
                return
        
        # Obtener parámetros temporales
        try:
            params_tiempo = {}
            # ⚡ OPTIMIZACIÓN 7: Configurar límite de vehículos por origen
            num_vehiculos = len(self.vehiculos_data)
            
            if num_vehiculos > 50:
                params_tiempo['max_vehiculos_por_origen'] = 10  # ⚡ CRÍTICO
                print(f"   ⚡ Flota grande: max=15 veh/origen")
            elif num_vehiculos > 30:
                params_tiempo['max_vehiculos_por_origen'] = 15
            else:
                params_tiempo['max_vehiculos_por_origen'] = None
            
            for key, txt in self.txt_params.items():
                valor = txt.GetValue().strip()
                if key == 'max_trips_per_vehicle':
                    params_tiempo[key] = int(valor)
                else:
                    params_tiempo[key] = float(valor)
            
            # 🆕 SEPARACIÓN VEHÍCULO/SCHEDULING: velocidad y máx. viajes ya NO
            # se leen de la pestaña Temporal (son por vehículo). Se inyectan como
            # DEFAULT de flota (fallback) para vehículos que no lo especifiquen y
            # para el cálculo de K. Cada vehículo puede sobreescribirlos.
            defaults_flota = getattr(self, '_defaults_flota',
                                     {'avg_speed_kmh': 30, 'max_trips_per_vehicle': 5})
            params_tiempo.setdefault('avg_speed_kmh', float(defaults_flota['avg_speed_kmh']))
            params_tiempo.setdefault('max_trips_per_vehicle',
                                     int(defaults_flota['max_trips_per_vehicle']))
            # v-2026-10b: v^med = velocidad media de la FLOTA cargada (una sola
            # fuente). Así P_II^D, P_II^R y ARO usan la misma τ̄ (Ec. 4.20).
            try:
                _vels = [float(v.get('speed')) for v in (self.vehiculos_data or [])
                         if v.get('speed') not in (None, '') and float(v.get('speed')) > 0]
                if _vels:
                    _vmed = sum(_vels) / len(_vels)
                    params_tiempo['avg_speed_kmh'] = _vmed
                    _homog = 'homogénea' if max(_vels) - min(_vels) < 1e-9 else 'heterogénea (media)'
                    print(f"   🚗 v^med = {_vmed:.1f} km/h tomada de la flota ({_homog})")
            except Exception as _e_v:
                print(f"   ⚠️ No se pudo derivar v^med de la flota: {_e_v}")
            
            # ✅ Timeout DESPUÉS del loop (no puede ser sobreescrito)
            params_tiempo['solver_time_limit_sec'] = 600  # 10 minutos
            print(f"   ⏱️  Timeout solver: {params_tiempo['solver_time_limit_sec']}s")
        except ValueError as e:
            wx.MessageBox(f"Error en parámetros temporales: {e}", "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Validar asignaciones (cada origen debe tener al menos un vehículo)
        origenes = sorted(self.datos_pid['nodos_salida'])
        for origen in origenes:
            tiene_vehiculo = any(
                chk.GetValue() 
                for (vid, oid), chk in self.asignacion_data.items() 
                if oid == origen
            )
            if not tiene_vehiculo:
                wx.MessageBox(f"Origen {origen} no tiene vehículos asignados", 
                             "Error", wx.OK | wx.ICON_ERROR)
                return
        
        # Preparar datos para PII_Flota_Asig
        rutas_problema_I = self.solucion_pid['rutas']
        
        # ═══════════════════════════════════════════════════════════════
        # 🚀 PARCHE A — VALIDACIÓN DE K (red de seguridad)
        # ─────────────────────────────────────────────────────────────
        # El K seguro YA se precargó en el panel temporal (al construir el
        # diálogo y al cambiar la flota). Esta validación es la última red
        # antes de invocar el solver: si el usuario bajó K manualmente a un
        # valor inseguro, le advertimos y le ofrecemos el K calculado.
        # ═══════════════════════════════════════════════════════════════
        try:
            K_info = self._calcular_K_seguro_temporal(params_tiempo)
            
            if K_info is not None:
                # K es por vehículo: para esta validación heurística usamos el
                # MÁXIMO K_v de la flota (el vehículo con más viajes disponibles).
                _kv_list = []
                for v in self.vehiculos_data:
                    try:
                        _kv_list.append(int(v.get('max_trips',
                            params_tiempo.get('max_trips_per_vehicle', 5))))
                    except (TypeError, ValueError):
                        pass
                K_actual = max(_kv_list) if _kv_list else params_tiempo.get('max_trips_per_vehicle', 5)
                
                print(f"\n{'─'*70}")
                print(f"🔍 PARCHE A — VALIDACIÓN DE K (slots/vehículo)")
                print(f"{'─'*70}")
                print(f"   Demanda total:           {K_info['demanda_total']:,} personas")
                print(f"   Vehículos:               {K_info['n_vehiculos']}")
                print(f"   Capacidad promedio:      {K_info['cap_promedio']:.1f}")
                print(f"   Capacidad agregada:      {K_info['cap_agregada']}")
                print(f"   T_max disponible:        {K_info['T_max_unidades']:.0f} unidades ({K_info['horizon_h']}h)")
                print(f"   τ promedio por viaje:    {K_info['tau_prom_unidades']:.1f} unidades")
                print(f"   ────────────────────────────────")
                print(f"   K_min por demanda:       {K_info['K_min_demanda']}")
                print(f"   K_max por tiempo:        {K_info['K_max_tiempo']}")
                print(f"   K seguro recomendado:    {K_info['K_seguro']}")
                print(f"   K actual (interfaz):     {K_actual}")
                print(f"{'─'*70}")
                
                # CASO 1: infactibilidad estructural (no hay tiempo)
                if K_info['infactible']:
                    msg = (
                        f"⚠️ INFACTIBILIDAD ESTRUCTURAL DETECTADA\n\n"
                        f"K mínimo por demanda    = {K_info['K_min_demanda']}\n"
                        f"K máximo por tiempo     = {K_info['K_max_tiempo']}\n"
                        f"K_min > K_max → IMPOSIBLE evacuar toda la demanda\n"
                        f"en el horizonte temporal disponible.\n\n"
                        f"Causas posibles:\n"
                        f"• Demasiada demanda ({K_info['demanda_total']} pers) para flota actual\n"
                        f"• Horizonte temporal insuficiente ({K_info['horizon_h']}h)\n\n"
                        f"Sugerencias:\n"
                        f"• Aumentar Horizonte temporal (h)\n"
                        f"• Aumentar Velocidad promedio (km/h)\n"
                        f"• Agregar más vehículos a la flota\n"
                        f"• Reducir Tiempo servicio/persona\n\n"
                        f"¿Continuar de todas formas? (puede dar INFEASIBLE o usar holguras μ)"
                    )
                    resp = wx.MessageBox(msg, "Infactibilidad estructural detectada",
                                         wx.YES_NO | wx.ICON_WARNING)
                    if resp != wx.YES:
                        print(f"   ❌ Usuario canceló — ajustar parámetros y reintentar")
                        return
                    else:
                        print(f"   ⚠️ Usuario forzó continuar pese a infactibilidad estructural")
                
                # CASO 2: K actual insuficiente (red de seguridad)
                elif K_actual < K_info['K_seguro']:
                    msg = (
                        f"💡 K SUGERIDO PARA EVITAR INFACTIBILIDAD\n\n"
                        f"K actual:                {K_actual}\n"
                        f"K seguro recomendado:    {K_info['K_seguro']}\n\n"
                        f"Subir K a {K_info['K_seguro']} evita que el modelo declare\n"
                        f"infactible o use holguras μ_r.\n\n"
                        f"¿Quieres usar K = {K_info['K_seguro']} (recomendado)?"
                    )
                    resp = wx.MessageBox(msg, "K sugerido por análisis temporal",
                                         wx.YES_NO | wx.ICON_INFORMATION)
                    if resp == wx.YES:
                        # K es por vehículo: subir el max_trips de CADA vehículo
                        # que esté por debajo del K seguro recomendado.
                        K_seg = int(K_info['K_seguro'])
                        n_subidos = 0
                        for v in self.vehiculos_data:
                            try:
                                kv = int(v.get('max_trips', K_seg))
                            except (TypeError, ValueError):
                                kv = K_seg
                            if kv < K_seg:
                                v['max_trips'] = K_seg
                                n_subidos += 1
                        params_tiempo['max_trips_per_vehicle'] = K_seg  # default de flota
                        try:
                            self._actualizar_grid_vehiculos()
                        except Exception:
                            pass
                        print(f"   ✅ K ajustado a {K_seg} en {n_subidos} vehículo(s)")
                    else:
                        print(f"   ⚠️ Usuario mantuvo K={K_actual} (puede dar infactible)")
                else:
                    print(f"   ✅ K actual ({K_actual}) cubre la cota mínima ({K_info['K_seguro']})")
        except Exception as e_kauto_pid:
            print(f"   ⚠️ Validación K-auto falló (no crítico): {e_kauto_pid}")
        # ─── FIN PARCHE A ───
        
        # ═══════════════════════════════════════════════════════════════
        # SELECCIÓN AUTOMÁTICA DE ESTRATEGIA: DJO (default) vs Monolítico
        # ═══════════════════════════════════════════════════════════════
        n_vehiculos = len(self.vehiculos_data)
        n_rutas = len(rutas_problema_I)
        K_est = params_tiempo.get('max_trips_per_vehicle', 10)
        n_vars_binarias = n_vehiculos * n_rutas * K_est  # |W[v,r,k]|
        
        forzar_monolitico = (hasattr(self, 'chk_forzar_monolitico') 
                             and self.chk_forzar_monolitico.GetValue())
        
        # DJO es el default — es descomposición EXACTA, no heurística
        usar_djo = not forzar_monolitico
        
        print(f"\n   ═══ SELECCIÓN DE ESTRATEGIA ═══")
        print(f"   Dimensiones: {n_vehiculos}V × {n_rutas}R × K={K_est} → {n_vars_binarias} vars binarias W[v,r,k]")
        
        if forzar_monolitico and n_vars_binarias > 2000:
            resp = wx.MessageBox(
                f"⚠️ Monolítico forzado con {n_vars_binarias} variables binarias.\n"
                f"Esto puede tardar >10 minutos o dar TIMEOUT.\n\n"
                f"DJO resuelve el mismo problema en fracción del tiempo\n"
                f"con solución equivalente (descomposición exacta de R1').\n\n"
                f"¿Continuar con monolítico?",
                "Advertencia: instancia grande",
                wx.YES_NO | wx.ICON_WARNING
            )
            if resp == wx.NO:
                usar_djo = True
        
        # Diálogo de progreso
        dlg_progreso = wx.ProgressDialog(
            "Resolviendo PII^D",
            "Inicializando solver...",
            maximum=100,
            parent=self,
            style=wx.PD_APP_MODAL | wx.PD_AUTO_HIDE
        )
        
        try:
            import sys
            import os
            dir_actual = os.path.dirname(os.path.abspath(__file__))
            if dir_actual not in sys.path:
                sys.path.insert(0, dir_actual)
            
            if usar_djo:
                dlg_progreso.Update(20, "Importando módulo DJO...")
                from PII_Flota_Asig_Benders import PII_Flota_Asig_Benders as ClasePIID
                print(f"   ⚡ Estrategia: DJO (Descomposición Jerárquica por Orígenes)")
                print(f"      Fase 1: MIP asignación V→O (CBC, ~{n_vehiculos * len(origenes)} vars)")
                print(f"      Fase 2: {len(origenes)} MIPs scheduling independientes (CBC)")
                print(f"      Reducción: {n_vars_binarias} → ~{n_vars_binarias // max(1, len(origenes))} vars/subproblema")
            else:
                dlg_progreso.Update(20, "Importando módulo monolítico...")
                from PII_Flota_Asig import PII_Flota_Asig as ClasePIID
                print(f"   🔬 Estrategia: Monolítico (forzado por usuario)")
                print(f"      MIP único: {n_vars_binarias} vars binarias W + F + T + U")
            
            dlg_progreso.Update(40, "Creando modelo PII^D...")
            
            # 🆕 Leer datos actualizados del grid (incluyendo configuración de retorno)
            self._sincronizar_vehiculos_desde_grid()
            # 🆕 Diagnóstico de consistencia de flota (advierte mezclas sospechosas)
            try:
                self._diagnosticar_flota()
            except Exception as _e_diag:
                print(f"   ⚠️ Diagnóstico de flota no disponible: {_e_diag}")
            
            # ✅ FIX: Construir asignacion_vo desde la matriz de asignaciones
            #    ANTES: No se pasaba → modelo permitía TODOS los vehículos en TODOS los orígenes
            #    AHORA: Solo pares explícitamente asignados → modelo 73% más pequeño
            asignacion_vo = {}
            origenes_pid = sorted(self.datos_pid.get('nodos_salida', []))
            
            # Fuente 1: Checkboxes de la UI (prioridad)
            if hasattr(self, 'asignacion_data') and self.asignacion_data:
                for (vid, o), chk in self.asignacion_data.items():
                    asignacion_vo[(vid, o)] = chk.GetValue()
            # Fuente 2: Asignaciones de lote (cargadas del Excel)
            elif hasattr(self, 'asignaciones_lote') and self.asignaciones_lote:
                for (vid, o), val in self.asignaciones_lote.items():
                    asignacion_vo[(vid, o)] = bool(val)
            
            # Log de asignaciones
            if asignacion_vo:
                n_true = sum(1 for v in asignacion_vo.values() if v)
                n_total = len(asignacion_vo)
                print(f"\n   🔗 Asignaciones V-O: {n_true} activas de {n_total} pares")
                _po = {}
                for (_vid, _o), _ok in asignacion_vo.items():
                    if _ok:
                        _po[_o] = _po.get(_o, 0) + 1
                print("      Vehículos autorizados por origen: " +
                      ", ".join(f"{o}={n}" for o, n in sorted(_po.items())))
            else:
                print(f"\n   ⚠️  Sin asignaciones V-O: todos los vehículos verán todos los orígenes")
            
            # Crear modelo (DJO o Monolítico - misma interfaz)
            modelo_piid = ClasePIID(
                rutas_problema_I=rutas_problema_I,
                vehiculos=self.vehiculos_data,
                parametros_tiempo=params_tiempo,
                asignacion_vo=asignacion_vo if asignacion_vo else None
            )
            
            # 🆕 Configurar retorno a origen por vehículo
            config_retorno = {v['id']: v.get('retorna_origen', True) for v in self.vehiculos_data}
            modelo_piid.configurar_retorno_vehiculos(config_retorno)
            
            dlg_progreso.Update(50, "Preprocesando rutas...")
            
            # Preprocesar rutas con empaquetamiento activado
            # El empaquetamiento consolida rutas con mismo origen-destino para minimizar viajes
            modelo_piid.preprocesar_rutas(
                distancias_arcos=self.datos_pid['arcos'],
                empaquetamiento='modelo',  # ✅ El modelo matemático decide
                split_grandes=True
            )
            
            dlg_progreso.Update(70, "Resolviendo scheduling...")
            
            # Resolver
            status = modelo_piid.resolver_scheduling_rutas(modo='rutas')
            
            dlg_progreso.Update(90, "Generando reportes...")
            
            # OR-Tools devuelve códigos numéricos: 0=OPTIMAL, 1=FEASIBLE
            from ortools.linear_solver import pywraplp
            if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
                # Generar reportes
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dir_reportes = os.path.join(os.getcwd(), f"PII_D_Reportes_{timestamp}")
                os.makedirs(dir_reportes, exist_ok=True)
                
                # Exportar XLSX (sin Gantt - solo datos)
                ruta_xlsx = os.path.join(dir_reportes, f"PII_D_Scheduling_{timestamp}.xlsx")
                self._exportar_excel_piid(ruta_xlsx, modelo_piid, status)
                
                # Generar PDF con Gantt
                ruta_pdf = os.path.join(dir_reportes, f"PII_D_Report_{timestamp}.pdf")
                self._generar_pdf_piid(ruta_pdf, modelo_piid, status)
                
                dlg_progreso.Update(100, "Completado")
                dlg_progreso.Destroy()
                
                makespan = f"{modelo_piid.makespan} unidades" if hasattr(modelo_piid, 'makespan') else "N/A"
                
                # Convertir status numérico a texto
                status_text = {0: 'OPTIMAL', 1: 'FEASIBLE', 2: 'INFEASIBLE', 3: 'UNBOUNDED', 4: 'ABNORMAL', 5: 'NOT_SOLVED'}.get(status, f'UNKNOWN')
                
                # Guardar en VentanaPrincipal
                # ─── PARCHE: búsqueda robusta del padre raíz por CLASE ───
                ventana_principal = None
                cursor = self.GetParent() if hasattr(self, 'GetParent') else None
                visitados = 0
                while cursor is not None and visitados < 10:
                    if type(cursor).__name__ == 'VentanaPrincipal':
                        ventana_principal = cursor
                        break
                    parent_next = cursor.GetParent() if hasattr(cursor, 'GetParent') else None
                    if parent_next is None or parent_next is cursor:
                        break
                    cursor = parent_next
                    visitados += 1
                if ventana_principal is None:
                    try:
                        for w in wx.GetTopLevelWindows():
                            if type(w).__name__ == 'VentanaPrincipal':
                                ventana_principal = w
                                break
                    except Exception:
                        pass
                if ventana_principal is None:
                    print("   ⚠️ VentanaPrincipal no localizada — usando self")
                    ventana_principal = self
                # ─── FIN PARCHE ───
                
                rutas_empaquetadas = {}
                if hasattr(modelo_piid, 'rutas_empaquetadas'):
                    rutas_empaquetadas = modelo_piid.rutas_empaquetadas
                
                # ✅ Guardar datos de PII^D
                datos_piid_completos = {
                    'datos_pid': self.datos_pid,
                    'rutas_problema_I': rutas_problema_I,
                    'vehiculos': self.vehiculos_data,
                    'parametros_tiempo': params_tiempo,
                    # 🆕 v-2026-10: la matriz VehOrig de P_II^D pasa a R y ARO (Ecs. 4.10, 4.31)
                    'asignacion_vo': asignacion_vo if asignacion_vo else None,
                    'modelo_piid': modelo_piid,
                    'dir_reportes': dir_reportes
                }
                
                ventana_principal.datos_piid = datos_piid_completos
                ventana_principal.solucion_piid = {
                    'status': status,
                    'status_text': status_text,
                    'makespan': modelo_piid.makespan if hasattr(modelo_piid, 'makespan') else None,
                    'costo_total': getattr(modelo_piid, 'costo_total', 0),
                    'vehiculos_usados': getattr(modelo_piid, 'vehiculos_usados', {}),
                    'modelo': modelo_piid,
                    'rutas_empaquetadas': rutas_empaquetadas
                }
                
                print(f"✅ PII^D resuelto y guardado: makespan={makespan}")
                print(f"   Status: {status_text}")
                print(f"   Costo total: ${getattr(modelo_piid, 'costo_total', 0):.2f}")
                print(f"   Reportes en: {dir_reportes}")
                
                # ✅ Solo mensaje en consola - sin diálogo modal
            else:
                dlg_progreso.Destroy()
                status_text = {0: 'OPTIMAL', 1: 'FEASIBLE', 2: 'INFEASIBLE', 3: 'UNBOUNDED', 4: 'ABNORMAL', 5: 'NOT_SOLVED'}.get(status, f'UNKNOWN({status})')
                wx.MessageBox(f"Modelo no tiene solución.\nStatus: {status_text} ({status})",
                             "Sin solución", wx.OK | wx.ICON_WARNING)
                
        except Exception as e:
            dlg_progreso.Destroy()
            wx.MessageBox(f"Error al resolver PII^D:\n{str(e)}", "Error",
                         wx.OK | wx.ICON_ERROR)
            import traceback
            traceback.print_exc()
    

    def _obtener_ruta_completa(self, modelo, ruta_id):
        """Convierte ID de ruta a secuencia completa de nodos"""
        try:
            if hasattr(modelo, 'rutas_procesadas') and ruta_id in modelo.rutas_procesadas:
                ruta_info = modelo.rutas_procesadas[ruta_id]
                if 'ruta' in ruta_info:
                    if isinstance(ruta_info['ruta'], list):
                        return '→'.join(ruta_info['ruta'])
                    else:
                        return str(ruta_info['ruta'])
            # Fallback: buscar en solucion_pid
            if ruta_id in self.solucion_pid['rutas']:
                return self.solucion_pid['rutas'][ruta_id].get('ruta', f'Ruta #{ruta_id}')
            return f'Ruta #{ruta_id}'
        except:
            return f'Ruta #{ruta_id}'

    def _exportar_excel_piid(self, ruta: str, modelo, status: int):
        """Exporta solución de PII^D a Excel con TODA la data del modelo"""
        if not EXCEL_AVAILABLE:
            return
        
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        
        wb = Workbook()
        
        # Convertir status a texto
        status_text = {0: 'OPTIMAL', 1: 'FEASIBLE', 2: 'INFEASIBLE', 3: 'UNBOUNDED', 4: 'ABNORMAL', 5: 'NOT_SOLVED'}.get(status, f'UNKNOWN')
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 1: RESUMEN EJECUTIVO
        # ═══════════════════════════════════════════════════════════════
        ws1 = wb.active
        ws1.title = "Resumen Ejecutivo"
        
        ws1['A1'] = "REPORTE PII^D: SCHEDULING VEHICULAR"
        ws1['A1'].font = Font(size=16, bold=True, color="FFFFFF")
        ws1['A1'].fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        ws1['A1'].alignment = Alignment(horizontal="center", vertical="center")
        ws1.merge_cells('A1:D1')
        
        row = 3
        # Calcular makespan con conversión a tiempo real
        makespan_units = modelo.makespan if hasattr(modelo, 'makespan') else 0
        # ✅ CORREGIDO: Obtener parámetros desde el MODELO, no desde self.parametros_tiempo
        minutes_per_unit = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 1
        start_hour = modelo.params.get('start_hour', 8) if hasattr(modelo, 'params') else 8
        
        total_minutes = makespan_units * minutes_per_unit
        hours_duration = total_minutes / 60.0
        end_hour = start_hour + total_minutes / 60
        end_hour_int = int(end_hour)
        end_mins = int((end_hour - end_hour_int) * 60)
        
        if makespan_units > 0:
            if minutes_per_unit == 1:
                makespan_str = f"{makespan_units} min ({hours_duration:.2f} h) → Fin: {end_hour_int:02d}:{end_mins:02d}"
            else:
                makespan_str = f"{makespan_units} ut ({hours_duration:.2f} h) → Fin: {end_hour_int:02d}:{end_mins:02d}"
        else:
            makespan_str = "N/A"
        
        # 🆕 COBERTURA REAL: usar lo realmente transportado por el modelo,
        # no la demanda del PI. Si el modelo expone self.cobertura, se reporta
        # la verdad (personas/familias transportadas y % de cobertura).
        demanda_pers = self.solucion_pid.get('personas_evacuadas', 0)
        if hasattr(modelo, 'cobertura') and modelo.cobertura:
            cob = modelo.cobertura
            pers_real = cob['pers_transp']
            pct = cob['pct']
            cobertura_label = (f"{pers_real} / {cob['pers_demanda']} "
                               f"({pct:.1f}%)")
            if cob['completa']:
                cobertura_estado = "✓ COBERTURA COMPLETA"
            else:
                diag = getattr(modelo, '_diag_factibilidad', {})
                if diag.get('infactible_por_tiempo'):
                    cobertura_estado = ("🔴 PARCIAL — INFACTIBILIDAD ESTRUCTURAL "
                                        f"(K_cap={diag.get('K_cap')} > K_tiempo={diag.get('K_tiempo')}: "
                                        "horizonte/velocidad insuficientes)")
                else:
                    cobertura_estado = (f"🟠 PARCIAL — faltan "
                                        f"{cob['fam_demanda'] - cob['fam_transp']} familias")
        else:
            pers_real = demanda_pers
            cobertura_label = str(demanda_pers)
            cobertura_estado = "N/A"
        
        resumen_data = [
            ['Status:', status_text],
            ['Fecha:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ['Costo Total:', f"${modelo.costo_total:.2f}" if hasattr(modelo, 'costo_total') else "N/A"],
            ['Makespan:', makespan_str],
            ['Vehículos Disponibles:', str(len(self.vehiculos_data))],
            ['Vehículos Utilizados:', str(sum(1 for v in modelo.vehiculos_usados.values() if v == 1)) if hasattr(modelo, 'vehiculos_usados') else "N/A"],
            ['Total Viajes:', str(sum(len(asig) for asig in modelo.asignaciones.values())) if hasattr(modelo, 'asignaciones') else "N/A"],
            ['Rutas Programadas:', str(len(self.solucion_pid['rutas']))],
            ['Demanda Total (personas):', str(demanda_pers)],
            ['Personas Evacuadas (REAL):', cobertura_label],
            ['Estado de Cobertura:', cobertura_estado],
        ]
        
        for label, valor in resumen_data:
            ws1[f'A{row}'] = label
            ws1[f'A{row}'].font = Font(bold=True)
            ws1[f'B{row}'] = valor
            row += 1
        
        ws1.column_dimensions['A'].width = 30
        ws1.column_dimensions['B'].width = 30
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 2: ASIGNACIÓN VEHÍCULO-ORIGEN
        # ═══════════════════════════════════════════════════════════════
        ws2 = wb.create_sheet("Asignación V-O")
        
        headers = ['Vehículo', 'Origen Asignado', 'Utilizado', 'Total Viajes', 'Total Personas']
        for col, header in enumerate(headers, 1):
            cell = ws2.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        if hasattr(modelo, 'asignaciones_origen') and hasattr(modelo, 'vehiculos_usados'):
            row = 2
            for vid in sorted([v['id'] for v in self.vehiculos_data]):
                origen = modelo.asignaciones_origen.get(vid, '-')
                utilizado = "Sí" if modelo.vehiculos_usados.get(vid, 0) == 1 else "No"
                num_viajes = len(modelo.asignaciones.get(vid, []))
                total_personas = sum(viaje.get('personas', 0) for viaje in modelo.asignaciones.get(vid, []))
                
                ws2.cell(row=row, column=1, value=vid)
                ws2.cell(row=row, column=2, value=origen)
                ws2.cell(row=row, column=3, value=utilizado)
                ws2.cell(row=row, column=4, value=num_viajes)
                ws2.cell(row=row, column=5, value=total_personas)
                row += 1
        
        for col in ['A', 'B', 'C', 'D', 'E']:
            ws2.column_dimensions[col].width = 20
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 3: PROGRAMACIÓN DE VIAJES (GANTT TABULAR)
        # ═══════════════════════════════════════════════════════════════
        ws3 = wb.create_sheet("Programación Viajes")
        
        # ═══════════════════════════════════════════════════════════════
        # USANDO modelo._F COMO FUENTE DE VERDAD (igual que Var F(v,r,k))
        # ═══════════════════════════════════════════════════════════════
        minutes_per_unit = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 1
        start_hour = modelo.params.get('start_hour', 8) if hasattr(modelo, 'params') else 8
        
        def units_to_time_str(units):
            total_minutes = units * minutes_per_unit
            hours = int(start_hour + total_minutes // 60)
            mins = int(total_minutes % 60)
            return f"{hours:02d}:{mins:02d}"
        
        # Headers
        headers = ['Vehículo', 'Viaje (k)', 'Ruta (r)', 'Secuencia', 'Destino', 'h', 'Familias', 'Personas',
                   'T Inicio', 'T Fin', 'Hora Inicio', 'Hora Fin']
        viaje_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        
        for col, header in enumerate(headers, 1):
            cell = ws3.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="FFC000", end_color="FFC000", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        row = 2
        
        # Construir datos desde modelo._F (igual que Var F)
        if hasattr(modelo, '_F'):
            # Agrupar F por (vehículo, viaje k)
            viajes_data = {}  # {(vid, k): [(r, fam, h, pers), ...]}
            
            for (vid, r, k), var in modelo._F.items():
                val = int(var.solution_value())
                if val > 0:
                    h_r = modelo.tamanos_familia.get(r, 4) if hasattr(modelo, 'tamanos_familia') else 4
                    personas = val * h_r
                    key = (vid, k)
                    if key not in viajes_data:
                        viajes_data[key] = []
                    viajes_data[key].append({'r': r, 'fam': val, 'h': h_r, 'pers': personas})
            
            # Ordenar por vehículo y viaje
            for (vid, k) in sorted(viajes_data.keys()):
                rutas_en_viaje = viajes_data[(vid, k)]
                
                # Calcular totales del viaje
                total_fam = sum(r['fam'] for r in rutas_en_viaje)
                total_pers = sum(r['pers'] for r in rutas_en_viaje)
                
                # Obtener tiempos
                t_ini = 0
                t_fin = 0
                if hasattr(modelo, '_T_inicio') and hasattr(modelo, '_T_fin'):
                    t_ini_var = modelo._T_inicio.get((vid, k))
                    t_fin_var = modelo._T_fin.get((vid, k))
                    if t_ini_var:
                        t_ini = int(t_ini_var.solution_value())
                    if t_fin_var:
                        t_fin = int(t_fin_var.solution_value())
                
                # Fila de RESUMEN del viaje (en verde)
                ws3.cell(row=row, column=1, value=vid).fill = viaje_fill
                ws3.cell(row=row, column=2, value=k).fill = viaje_fill
                ws3.cell(row=row, column=3, value=f"📦 TOTAL").fill = viaje_fill
                ws3.cell(row=row, column=4, value="-").fill = viaje_fill
                ws3.cell(row=row, column=5, value="-").fill = viaje_fill
                ws3.cell(row=row, column=6, value="-").fill = viaje_fill
                ws3.cell(row=row, column=7, value=total_fam).fill = viaje_fill
                ws3.cell(row=row, column=8, value=total_pers).fill = viaje_fill
                ws3.cell(row=row, column=9, value=t_ini).fill = viaje_fill
                ws3.cell(row=row, column=10, value=t_fin).fill = viaje_fill
                ws3.cell(row=row, column=11, value=units_to_time_str(t_ini)).fill = viaje_fill
                ws3.cell(row=row, column=12, value=units_to_time_str(t_fin)).fill = viaje_fill
                for c in range(1, 13):
                    ws3.cell(row=row, column=c).font = Font(bold=True)
                row += 1
                
                # Filas de DETALLE: cada ruta en el viaje
                for ruta_info in sorted(rutas_en_viaje, key=lambda x: x['r']):
                    r_id = ruta_info['r']
                    # Obtener secuencia y destino
                    secuencia = ''
                    destino = '?'
                    if hasattr(modelo, 'rutas_procesadas'):
                        rp_info = modelo.rutas_procesadas.get(r_id, {})
                        secuencia = '→'.join(rp_info.get('secuencia', []))
                    if hasattr(modelo, 'destinos_rutas'):
                        destino = modelo.destinos_rutas.get(r_id, '?')
                    
                    ws3.cell(row=row, column=1, value="")
                    ws3.cell(row=row, column=2, value="")
                    ws3.cell(row=row, column=3, value=f"R{r_id}")
                    ws3.cell(row=row, column=4, value=secuencia)
                    ws3.cell(row=row, column=5, value=destino)
                    ws3.cell(row=row, column=6, value=ruta_info['h'])
                    ws3.cell(row=row, column=7, value=ruta_info['fam'])
                    ws3.cell(row=row, column=8, value=ruta_info['pers'])
                    row += 1
        
        for col in ['A', 'B', 'C', 'F', 'G', 'H', 'I', 'J', 'K', 'L']:
            ws3.column_dimensions[col].width = 10
        ws3.column_dimensions['D'].width = 20
        ws3.column_dimensions['E'].width = 10
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 4: DESGLOSE DE COSTOS DE TRANSPORTE (SEGÚN CONFIGURACIÓN DE RETORNO)
        # ═══════════════════════════════════════════════════════════════
        ws_costos = wb.create_sheet("Desglose Costos")
        
        ws_costos['A1'] = "💰 DESGLOSE DE COSTOS DE TRANSPORTE (SEGÚN CONFIGURACIÓN DE RETORNO)"
        ws_costos['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        ws_costos['A1'].fill = PatternFill(start_color="C65911", end_color="C65911", fill_type="solid")
        ws_costos.merge_cells('A1:M1')
        
        # Parámetros de costo - ✅ CORREGIDO: Desde el MODELO
        costo_km = modelo.params.get('fuel_cost_per_km', 0.30) if hasattr(modelo, 'params') else 0.30
        velocidad = modelo.params.get('avg_speed_kmh', 30) if hasattr(modelo, 'params') else 30
        
        # Info de parámetros
        ws_costos['A3'] = f"Costo por km: ${costo_km:.2f}"
        ws_costos['D3'] = f"Velocidad promedio: {velocidad} km/h"
        ws_costos['G3'] = f"Unidad temporal: {minutes_per_unit} min"
        
        # 🆕 Crear diccionario de configuración de retorno
        config_retorno = {}
        for v in self.vehiculos_data:
            config_retorno[v['id']] = v.get('retorna_origen', True)
        
        # Headers - 🆕 Agregar columna "Retorna"
        headers_costos = ['Vehículo', 'Viaje', 'Ruta', 'Origen V.', 'Destino', '🔄 Retorna',
                         'Dist. IDA (km)', 'Dist. REGRESO (km)', 'Dist. TOTAL (km)',
                         'Costo IDA ($)', 'Costo REG. ($)', 'Costo TOTAL ($)', 'Tiempo Total (min)']
        row = 5
        for col, h in enumerate(headers_costos, 1):
            cell = ws_costos.cell(row=row, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="ED7D31", end_color="ED7D31", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        # Obtener arcos georeferenciados para calcular regreso
        arcos_geo = {}
        if hasattr(modelo, 'arcos_geo'):
            arcos_geo = modelo.arcos_geo
        elif 'arcos' in self.datos_pid:
            arcos_geo = self.datos_pid['arcos']
        
        # Totales
        total_dist_ida = 0
        total_dist_regreso = 0
        total_costo_ida = 0
        total_costo_regreso = 0
        total_tiempo = 0
        
        row = 6
        if hasattr(modelo, 'asignaciones'):
            # 🆕 Mapa de velocidad por vehículo (fallback al global del reporte)
            _vel_por_veh = {v['id']: float(v.get('speed', velocidad))
                            for v in self.vehiculos_data}
            for vid in sorted([v['id'] for v in self.vehiculos_data]):
                viajes = modelo.asignaciones.get(vid, [])
                origen_vehiculo = modelo.asignaciones_origen.get(vid, '-') if hasattr(modelo, 'asignaciones_origen') else '-'
                vel_veh = _vel_por_veh.get(vid, velocidad)  # 🆕 velocidad propia
                if vel_veh <= 0:
                    vel_veh = velocidad
                
                # 🆕 Obtener configuración de retorno para este vehículo
                retorna = config_retorno.get(vid, True)
                retorna_str = "✓ SÍ" if retorna else "✗ NO"
                
                for idx, viaje in enumerate(viajes):
                    ruta_id = viaje.get('ruta_id', '-')
                    dist_ida = viaje.get('distancia', 0)
                    
                    # Obtener destino final de la ruta (refugio)
                    destino_ruta = viaje.get('destino', '-')
                    if destino_ruta == '-':
                        secuencia = viaje.get('ruta', [])
                        if isinstance(secuencia, str) and '→' in secuencia:
                            partes = secuencia.split('→')
                            destino_ruta = partes[-1].strip()
                        elif isinstance(secuencia, list) and len(secuencia) > 0:
                            destino_ruta = secuencia[-1]
                    
                    # ═══════════════════════════════════════════════════════════
                    # 🆕 FIX RETORNO (Asere 2026-05): Distancia de REGRESO
                    # ───────────────────────────────────────────────────────────
                    # SEMÁNTICA CORRECTA (tesis §I-F):
                    #   retorna=True  → el vehículo regresa SIEMPRE → todos los
                    #                   viajes pagan regreso.
                    #   retorna=False → puede hacer ciclos sucesivos (ida+vuelta)
                    #                   mientras haya demanda; SOLO el ÚLTIMO ciclo
                    #                   no regresa al origen → solo ese paga ida.
                    # Antes: retorna=False ponía dist_regreso=0 en TODOS los viajes
                    #        (vehículo dando n viajes con regreso cero = imposible).
                    # ═══════════════════════════════════════════════════════════
                    es_ultimo_viaje = viaje.get('es_ultimo_viaje', (idx == len(viajes) - 1))
                    # ¿Este viaje contabiliza regreso?
                    #   - Si el vehículo retorna: SIEMPRE.
                    #   - Si no retorna: en todos MENOS el último ciclo.
                    contabiliza_regreso = retorna or (not es_ultimo_viaje)

                    if contabiliza_regreso:
                        dist_regreso = viaje.get('distancia_regreso', 0)
                        if dist_regreso == 0 and destino_ruta != '-' and origen_vehiculo != '-':
                            dist_regreso = arcos_geo.get((destino_ruta, origen_vehiculo), 0)
                            if dist_regreso == 0:
                                dist_regreso = arcos_geo.get((origen_vehiculo, destino_ruta), 0)
                            if dist_regreso == 0:
                                dist_regreso = dist_ida  # Estimación conservadora
                    else:
                        # Último ciclo de un vehículo que NO retorna → sin regreso
                        dist_regreso = 0
                    
                    # Calcular costos
                    costo_ida = dist_ida * costo_km
                    costo_regreso = dist_regreso * costo_km
                    dist_total = dist_ida + dist_regreso
                    costo_total = costo_ida + costo_regreso
                    
                    # Tiempo total (ida + regreso si aplica) — velocidad por vehículo
                    tiempo_ida = (dist_ida / vel_veh * 60) if vel_veh > 0 else 0
                    tiempo_regreso = (dist_regreso / vel_veh * 60) if vel_veh > 0 else 0
                    tiempo_total = tiempo_ida + tiempo_regreso
                    
                    # Acumular totales
                    total_dist_ida += dist_ida
                    total_dist_regreso += dist_regreso
                    total_costo_ida += costo_ida
                    total_costo_regreso += costo_regreso
                    total_tiempo += tiempo_total
                    
                    # Escribir fila - 🆕 Con columna de retorno
                    ws_costos.cell(row=row, column=1, value=vid)
                    ws_costos.cell(row=row, column=2, value=idx + 1)
                    ws_costos.cell(row=row, column=3, value=f"R{ruta_id}")
                    ws_costos.cell(row=row, column=4, value=origen_vehiculo)
                    ws_costos.cell(row=row, column=5, value=destino_ruta)
                    cell_retorna = ws_costos.cell(row=row, column=6, value=retorna_str)
                    # 🆕 Colorear según configuración
                    if retorna:
                        cell_retorna.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    else:
                        cell_retorna.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                    ws_costos.cell(row=row, column=7, value=f"{dist_ida:.2f}")
                    ws_costos.cell(row=row, column=8, value=f"{dist_regreso:.2f}")
                    ws_costos.cell(row=row, column=9, value=f"{dist_total:.2f}")
                    ws_costos.cell(row=row, column=10, value=f"${costo_ida:.2f}")
                    ws_costos.cell(row=row, column=11, value=f"${costo_regreso:.2f}")
                    ws_costos.cell(row=row, column=12, value=f"${costo_total:.2f}")
                    ws_costos.cell(row=row, column=13, value=f"{tiempo_total:.1f}")
                    row += 1
        
        # Fila de TOTALES
        row += 1
        ws_costos.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
        ws_costos.cell(row=row, column=7, value=f"{total_dist_ida:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=8, value=f"{total_dist_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=9, value=f"{total_dist_ida + total_dist_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=10, value=f"${total_costo_ida:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=11, value=f"${total_costo_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=12, value=f"${total_costo_ida + total_costo_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row, column=13, value=f"{total_tiempo:.1f}").font = Font(bold=True)
        
        # Resumen ejecutivo de costos
        row += 3
        ws_costos.cell(row=row, column=1, value="RESUMEN DE COSTOS DE TRANSPORTE").font = Font(bold=True, size=12)
        row += 1
        resumen_costos = [
            ("Costo Combustible IDA:", f"${total_costo_ida:.2f}"),
            ("Costo Combustible REGRESO:", f"${total_costo_regreso:.2f}"),
            ("Costo Combustible TOTAL:", f"${total_costo_ida + total_costo_regreso:.2f}"),
            ("", ""),
            ("Distancia Total IDA:", f"{total_dist_ida:.2f} km"),
            ("Distancia Total REGRESO:", f"{total_dist_regreso:.2f} km"),
            ("Distancia Total RECORRIDA:", f"{total_dist_ida + total_dist_regreso:.2f} km"),
            ("", ""),
            ("Tiempo Total en Tránsito:", f"{total_tiempo:.1f} min ({total_tiempo/60:.2f} h)"),
        ]
        for label, valor in resumen_costos:
            ws_costos.cell(row=row, column=1, value=label)
            ws_costos.cell(row=row, column=3, value=valor)
            row += 1
        
        # ═══════════════════════════════════════════════════════════════
        # DESGLOSE FUNCIÓN OBJETIVO: min Z = Σ C^f·U + Σ C^km·d·W + ω·T^ms
        # ═══════════════════════════════════════════════════════════════
        row += 2
        ws_costos.cell(row=row, column=1, value="DESGLOSE FUNCIÓN OBJETIVO Z*").font = Font(bold=True, size=12)
        row += 1
        
        # Calcular componentes
        costo_fijo_total = 0
        if hasattr(modelo, 'vehiculos_usados') and hasattr(modelo, 'vehiculos'):
            for v in modelo.vehiculos:
                if modelo.vehiculos_usados.get(v['id'], 0) == 1:
                    costo_fijo_total += v.get('fixed_cost', 0)
        
        costo_combustible = total_costo_ida + total_costo_regreso
        
        makespan_val = modelo.makespan if hasattr(modelo, 'makespan') else 0
        peso_ms = modelo.params.get('makespan_weight', 10) if hasattr(modelo, 'params') else 10
        penalizacion_ms = peso_ms * makespan_val
        
        z_total = modelo.costo_total if hasattr(modelo, 'costo_total') else 0
        
        desglose_fo = [
            ("Σ C^f·U (Costos fijos vehículos):", f"${costo_fijo_total:.2f}"),
            ("Σ C^km·d·W (Costos combustible):", f"${costo_combustible:.2f}"),
            (f"ω·T^ms (Penalización makespan, ω={peso_ms}):", f"${penalizacion_ms:.2f}"),
            ("", ""),
            ("Z* (Costo Total Óptimo):", f"${z_total:.2f}"),
        ]
        
        for label, valor in desglose_fo:
            ws_costos.cell(row=row, column=1, value=label)
            ws_costos.cell(row=row, column=3, value=valor)
            if "Z*" in label:
                ws_costos.cell(row=row, column=1).font = Font(bold=True)
                ws_costos.cell(row=row, column=3).font = Font(bold=True)
            row += 1
        
        # Ajustar anchos
        for col_letter in ['A', 'B', 'C', 'D', 'E']:
            ws_costos.column_dimensions[col_letter].width = 12
        for col_letter in ['F', 'G', 'H', 'I', 'J', 'K', 'L']:
            ws_costos.column_dimensions[col_letter].width = 15
        ws_costos.column_dimensions['A'].width = 40
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 5: DETALLE POR VEHÍCULO (USANDO modelo._F como fuente de verdad)
        # ═══════════════════════════════════════════════════════════════
        ws4 = wb.create_sheet("Detalle por Vehículo")
        
        ws4['A1'] = "DETALLE DE OPERACIÓN POR VEHÍCULO"
        ws4['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        ws4['A1'].fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
        ws4.merge_cells('A1:G1')
        
        row = 3
        
        # Construir datos desde modelo._F (igual que Var F)
        if hasattr(modelo, '_F'):
            # Agrupar F por vehículo
            vehiculos_data_F = {}  # {vid: {k: [(r, fam, h, pers), ...]}}
            
            for (vid, r, k), var in modelo._F.items():
                val = int(var.solution_value())
                if val > 0:
                    h_r = modelo.tamanos_familia.get(r, 4) if hasattr(modelo, 'tamanos_familia') else 4
                    personas = val * h_r
                    if vid not in vehiculos_data_F:
                        vehiculos_data_F[vid] = {}
                    if k not in vehiculos_data_F[vid]:
                        vehiculos_data_F[vid][k] = []
                    vehiculos_data_F[vid][k].append({'r': r, 'fam': val, 'h': h_r, 'pers': personas})
            
            for vid in sorted([v['id'] for v in self.vehiculos_data]):
                # Encabezado del vehículo
                origen_v = modelo.asignaciones_origen.get(vid, '-') if hasattr(modelo, 'asignaciones_origen') else '-'
                cap_v = next((v['capacity'] for v in self.vehiculos_data if v['id'] == vid), '?')
                
                ws4[f'A{row}'] = f"Vehículo: {vid}"
                ws4[f'A{row}'].font = Font(bold=True, size=12)
                ws4[f'B{row}'] = f"Origen: {origen_v}"
                ws4[f'C{row}'] = f"Capacidad: {cap_v}p"
                row += 1
                
                if vid in vehiculos_data_F and vehiculos_data_F[vid]:
                    # Headers de viajes
                    headers_viaje = ['Viaje (k)', 'Ruta (r)', 'Secuencia', 'Destino', 'h', 'Familias', 'Personas']
                    for col, header in enumerate(headers_viaje, 1):
                        cell = ws4.cell(row=row, column=col, value=header)
                        cell.font = Font(bold=True, color="FFFFFF")
                        cell.fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
                    row += 1
                    
                    total_familias = 0
                    total_personas = 0
                    
                    for k in sorted(vehiculos_data_F[vid].keys()):
                        rutas_en_viaje = vehiculos_data_F[vid][k]
                        
                        for ruta_info in sorted(rutas_en_viaje, key=lambda x: x['r']):
                            r_id = ruta_info['r']
                            # Obtener secuencia y destino
                            secuencia = ''
                            destino = '?'
                            if hasattr(modelo, 'rutas_procesadas'):
                                rp_info = modelo.rutas_procesadas.get(r_id, {})
                                secuencia = '→'.join(rp_info.get('secuencia', []))
                            if hasattr(modelo, 'destinos_rutas'):
                                destino = modelo.destinos_rutas.get(r_id, '?')
                            
                            ws4.cell(row=row, column=1, value=k)
                            ws4.cell(row=row, column=2, value=f"R{r_id}")
                            ws4.cell(row=row, column=3, value=secuencia)
                            ws4.cell(row=row, column=4, value=destino)
                            ws4.cell(row=row, column=5, value=ruta_info['h'])
                            ws4.cell(row=row, column=6, value=ruta_info['fam'])
                            ws4.cell(row=row, column=7, value=ruta_info['pers'])
                            
                            total_familias += ruta_info['fam']
                            total_personas += ruta_info['pers']
                            row += 1
                    
                    # Totales
                    ws4[f'A{row}'] = "TOTAL:"
                    ws4[f'A{row}'].font = Font(bold=True)
                    ws4[f'F{row}'] = total_familias
                    ws4[f'F{row}'].font = Font(bold=True)
                    ws4[f'G{row}'] = total_personas
                    ws4[f'G{row}'].font = Font(bold=True)
                    row += 1
                else:
                    ws4[f'A{row}'] = "  (Sin viajes asignados)"
                    ws4[f'A{row}'].font = Font(italic=True)
                    row += 1
                
                row += 1  # Espacio entre vehículos
        
        for col in ['A', 'B', 'D', 'E', 'F', 'G']:
            ws4.column_dimensions[col].width = 12
        ws4.column_dimensions['C'].width = 25
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 5: FLOTA VEHICULAR (CON CONFIGURACIÓN DE RETORNO)
        # ═══════════════════════════════════════════════════════════════
        ws5 = wb.create_sheet("Flota Vehicular")
        
        # 🆕 Headers con columna de retorno
        headers = ['ID Vehículo', 'Capacidad (personas)', 'Costo Fijo ($)', '🔄 Retorna Origen']
        for col, header in enumerate(headers, 1):
            cell = ws5.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        for row, vehiculo in enumerate(self.vehiculos_data, 2):
            ws5.cell(row=row, column=1, value=vehiculo['id'])
            ws5.cell(row=row, column=2, value=vehiculo['capacity'])
            ws5.cell(row=row, column=3, value=vehiculo['fixed_cost'])
            # 🆕 Columna de retorno
            retorna = vehiculo.get('retorna_origen', True)
            cell_ret = ws5.cell(row=row, column=4, value="✓ SÍ" if retorna else "✗ NO")
            if retorna:
                cell_ret.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            else:
                cell_ret.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
            cell_ret.alignment = Alignment(horizontal="center")
        
        for col in ['A', 'B', 'C', 'D']:
            ws5.column_dimensions[col].width = 22
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 6: RUTAS DE PI^D
        # ═══════════════════════════════════════════════════════════════
        ws6 = wb.create_sheet("Rutas PI^D")
        
        headers = ['ID Ruta', 'Origen', 'Destino', 'Ruta', 'h', 'Familias', 'Personas']
        for col, header in enumerate(headers, 1):
            cell = ws6.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="FFC000", end_color="FFC000", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        rutas = self.solucion_pid['rutas']
        for row, (rid, datos) in enumerate(sorted(rutas.items(), key=lambda x: int(x[0])), 2):
            h_val = datos.get('tamano_familia', datos.get('h', 4))
            ws6.cell(row=row, column=1, value=str(rid))
            ws6.cell(row=row, column=2, value=str(datos['origen']))
            ws6.cell(row=row, column=3, value=str(datos['destino']))
            ws6.cell(row=row, column=4, value=datos.get('ruta', datos.get('secuencia', 'N/A')))
            ws6.cell(row=row, column=5, value=h_val)
            ws6.cell(row=row, column=6, value=datos['familias'])
            ws6.cell(row=row, column=7, value=datos['personas'])
        
        for col in ['A', 'B', 'C', 'E', 'F', 'G']:
            ws6.column_dimensions[col].width = 12
        ws6.column_dimensions['D'].width = 35
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 7: PARÁMETROS TEMPORALES
        # ═══════════════════════════════════════════════════════════════
        ws7 = wb.create_sheet("Parámetros")
        
        ws7.cell(row=1, column=1, value="Parámetro").font = Font(bold=True, color="FFFFFF")
        ws7.cell(row=1, column=1).fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
        ws7.cell(row=1, column=2, value="Valor").font = Font(bold=True, color="FFFFFF")
        ws7.cell(row=1, column=2).fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
        
        row = 2
        # ✅ CORREGIDO: Obtener parámetros desde el MODELO
        params_modelo = modelo.params if hasattr(modelo, 'params') else {}
        for key, valor in params_modelo.items():
            nombre_legible = key.replace('_', ' ').title()
            ws7.cell(row=row, column=1, value=nombre_legible)
            ws7.cell(row=row, column=2, value=str(valor))
            row += 1
        
        ws7.column_dimensions['A'].width = 30
        ws7.column_dimensions['B'].width = 20
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 8: MÉTRICAS DE RUTAS (como tabla en consola)
        # ═══════════════════════════════════════════════════════════════
        ws8 = wb.create_sheet("Métricas Rutas")
        
        ws8['A1'] = "MÉTRICAS DE RUTAS PI^D"
        ws8['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        ws8['A1'].fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        ws8.merge_cells('A1:F1')
        
        # Headers
        headers = ['RUTA ID', 'SECUENCIA', 'h', 'FAMILIAS', 'PERSONAS', 'DIST (km)']
        for col, header in enumerate(headers, 1):
            cell = ws8.cell(row=3, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        # Datos de rutas
        row = 4
        total_personas = 0
        total_distancia = 0.0
        total_familias = 0
        
        rutas = self.solucion_pid['rutas']
        for rid, datos in sorted(rutas.items(), key=lambda x: int(x[0])):
            ruta_secuencia = datos.get('ruta', datos.get('secuencia', 'N/A'))
            personas = datos.get('personas', 0)
            familias = datos.get('familias', 0)
            h_val = datos.get('tamano_familia', datos.get('h', 4))
            distancia = datos.get('distancia_km', 0)
            
            ws8.cell(row=row, column=1, value=str(rid))
            ws8.cell(row=row, column=2, value=ruta_secuencia)
            ws8.cell(row=row, column=3, value=h_val)
            ws8.cell(row=row, column=4, value=familias)
            ws8.cell(row=row, column=5, value=personas)
            ws8.cell(row=row, column=6, value=f"{distancia:.2f}")
            
            total_personas += personas
            total_distancia += distancia
            total_familias += familias
            row += 1
        
        # Fila de totales
        ws8.cell(row=row, column=1, value="TOTAL").font = Font(bold=True)
        ws8.cell(row=row, column=2, value="---")
        ws8.cell(row=row, column=3, value="---")
        ws8.cell(row=row, column=4, value=total_familias).font = Font(bold=True)
        ws8.cell(row=row, column=5, value=total_personas).font = Font(bold=True)
        ws8.cell(row=row, column=6, value=f"{total_distancia:.2f}").font = Font(bold=True)
        
        # Styling de fila de totales
        for col in range(1, 7):
            ws8.cell(row=row, column=col).fill = PatternFill(start_color="DDDDDD", end_color="DDDDDD", fill_type="solid")
        
        # Ajustar anchos
        ws8.column_dimensions['A'].width = 12
        ws8.column_dimensions['B'].width = 35
        ws8.column_dimensions['C'].width = 8
        ws8.column_dimensions['D'].width = 12
        ws8.column_dimensions['E'].width = 12
        ws8.column_dimensions['F'].width = 12
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 9: DISTRIBUCIÓN POR ORIGEN
        # ═══════════════════════════════════════════════════════════════
        ws9 = wb.create_sheet("Distribución Origen")
        
        ws9['A1'] = "DISTRIBUCIÓN DE RUTAS POR ORIGEN"
        ws9['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        ws9['A1'].fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
        ws9.merge_cells('A1:D1')
        
        # Headers
        headers = ['Origen', 'Rutas', 'Personas', 'Distancia Total (km)']
        for col, header in enumerate(headers, 1):
            cell = ws9.cell(row=3, column=col, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="FFC000", end_color="FFC000", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        # Agrupar por origen
        origenes_stats = {}
        for rid, datos in rutas.items():
            origen = datos.get('origen', 'N/A')
            if origen not in origenes_stats:
                origenes_stats[origen] = {
                    'rutas': 0,
                    'personas': 0,
                    'distancia': 0.0
                }
            origenes_stats[origen]['rutas'] += 1
            origenes_stats[origen]['personas'] += datos.get('personas', 0)
            origenes_stats[origen]['distancia'] += datos.get('distancia_km', 0)
        
        # Llenar datos
        row = 4
        for origen, stats in sorted(origenes_stats.items()):
            ws9.cell(row=row, column=1, value=origen)
            ws9.cell(row=row, column=2, value=stats['rutas'])
            ws9.cell(row=row, column=3, value=stats['personas'])
            ws9.cell(row=row, column=4, value=f"{stats['distancia']:.2f}")
            row += 1
        
        # Ajustar anchos
        for col in ['A', 'B', 'C', 'D']:
            ws9.column_dimensions[col].width = 25
        
        # ═══════════════════════════════════════════════════════════════
        # HOJAS DE VARIABLES DE DECISIÓN DEL MODELO PII^D
        # ═══════════════════════════════════════════════════════════════
        
        # HOJA 10: OA[(v,o)] - Indicador de Origen Activo (DERIVADO, no variable)
        # En versión 3.0: Z fue eliminada, OA es indicador derivado de W
        ws_z = wb.create_sheet("OA(v,o) - Indicador")
        
        # Detectar si es indicador derivado o parámetro
        es_derivado = getattr(modelo, '_es_indicador_derivado', False)
        if es_derivado:
            titulo = "INDICADOR DERIVADO OA[(v,o)] - ORIGEN ACTIVO"
            subtitulo = "(Derivado de W: OA=1 ⟺ ∃r,k : W[v,r,k]=1 para origen o)"
        else:
            titulo = "PARÁMETRO VehOrig[(v,o)] - CONECTIVIDAD"
            subtitulo = "(Dato de entrada: 1 si vehículo v puede operar desde origen o)"
        
        ws_z['A1'] = titulo
        ws_z['A1'].font = Font(size=12, bold=True, color="FFFFFF")
        ws_z['A1'].fill = PatternFill(start_color="7030A0", end_color="7030A0", fill_type="solid")
        ws_z.merge_cells('A1:C1')
        
        ws_z['A2'] = subtitulo
        ws_z['A2'].font = Font(size=10, italic=True, color="666666")
        ws_z.merge_cells('A2:C2')
        
        headers_z = ['Vehículo (v)', 'Origen (o)', 'OA[(v,o)]' if es_derivado else 'VehOrig[(v,o)]']
        for col, h in enumerate(headers_z, 1):
            cell = ws_z.cell(row=3, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="9370DB", end_color="9370DB", fill_type="solid")
        
        row_z = 4
        if hasattr(modelo, '_Z') or hasattr(modelo, '_OA'):
            oa_dict = getattr(modelo, '_OA', getattr(modelo, '_Z', {}))
            for (vid, o), var in sorted(oa_dict.items()):
                val = int(var.solution_value()) if var.solution_value() > 0.5 else 0
                ws_z.cell(row=row_z, column=1, value=vid)
                ws_z.cell(row=row_z, column=2, value=o)
                ws_z.cell(row=row_z, column=3, value=val)
                if val == 1:
                    ws_z.cell(row=row_z, column=3).fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                row_z += 1
        for col in ['A', 'B', 'C']:
            ws_z.column_dimensions[col].width = 20
        
        # HOJA 11: W[(v,r,k)] - Asignación Vehículo-Ruta-Viaje
        ws_w = wb.create_sheet("Var W(v,r,k)")
        ws_w['A1'] = "VARIABLE W[(v,r,k)] - ASIGNACIÓN VEHÍCULO-RUTA-VIAJE"
        ws_w['A1'].font = Font(size=12, bold=True, color="FFFFFF")
        ws_w['A1'].fill = PatternFill(start_color="C65911", end_color="C65911", fill_type="solid")
        ws_w.merge_cells('A1:D1')
        
        headers_w = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'W[(v,r,k)]']
        for col, h in enumerate(headers_w, 1):
            cell = ws_w.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="ED7D31", end_color="ED7D31", fill_type="solid")
        
        row_w = 3
        if hasattr(modelo, '_W'):
            for (vid, r, k), var in sorted(modelo._W.items()):
                val = int(var.solution_value()) if var.solution_value() > 0.5 else 0
                if val == 1:  # Solo mostrar asignaciones activas
                    ws_w.cell(row=row_w, column=1, value=vid)
                    ws_w.cell(row=row_w, column=2, value=r)
                    ws_w.cell(row=row_w, column=3, value=k)
                    ws_w.cell(row=row_w, column=4, value=val)
                    ws_w.cell(row=row_w, column=4).fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    row_w += 1
        for col in ['A', 'B', 'C', 'D']:
            ws_w.column_dimensions[col].width = 18
        
        # HOJA 12: F[(v,r,k)] - Familias Transportadas
        ws_p = wb.create_sheet("Var F(v,r,k)")
        ws_p['A1'] = "VARIABLE F[(v,r,k)] - FAMILIAS TRANSPORTADAS POR VIAJE"
        ws_p['A1'].font = Font(size=12, bold=True, color="FFFFFF")
        ws_p['A1'].fill = PatternFill(start_color="375623", end_color="375623", fill_type="solid")
        ws_p.merge_cells('A1:E1')
        
        headers_p = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'F[(v,r,k)]', 'h_r', 'Personas']
        for col, h in enumerate(headers_p, 1):
            cell = ws_p.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
        
        row_p = 3
        if hasattr(modelo, '_F'):
            for (vid, r, k), var in sorted(modelo._F.items()):
                val = int(var.solution_value())
                if val > 0:  # Solo mostrar viajes con familias
                    h_r = modelo.tamanos_familia.get(r, 4) if hasattr(modelo, 'tamanos_familia') else 4
                    personas = val * h_r
                    ws_p.cell(row=row_p, column=1, value=vid)
                    ws_p.cell(row=row_p, column=2, value=r)
                    ws_p.cell(row=row_p, column=3, value=k)
                    ws_p.cell(row=row_p, column=4, value=val)
                    ws_p.cell(row=row_p, column=5, value=h_r)
                    ws_p.cell(row=row_p, column=6, value=personas)
                    row_p += 1
        for col in ['A', 'B', 'C', 'D', 'E', 'F']:
            ws_p.column_dimensions[col].width = 15
        
        # HOJA 13: T_ini, T_fin - Tiempos de Viajes
        ws_t = wb.create_sheet("Var T(v,k)")
        ws_t['A1'] = "VARIABLES T_ini[(v,k)] y T_fin[(v,k)] - TIEMPOS DE VIAJES"
        ws_t['A1'].font = Font(size=12, bold=True, color="FFFFFF")
        ws_t['A1'].fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        ws_t.merge_cells('A1:D1')
        
        headers_t = ['Vehículo (v)', 'Viaje (k)', 'T_ini[(v,k)]', 'T_fin[(v,k)]']
        for col, h in enumerate(headers_t, 1):
            cell = ws_t.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
        
        row_t = 3
        if hasattr(modelo, '_T_inicio') and hasattr(modelo, '_T_fin'):
            for (vid, k), var_ini in sorted(modelo._T_inicio.items()):
                var_fin = modelo._T_fin.get((vid, k))
                t_ini = int(var_ini.solution_value())
                t_fin = int(var_fin.solution_value()) if var_fin else 0
                # Solo mostrar si hay actividad (t_fin > t_ini)
                if t_fin > t_ini:
                    ws_t.cell(row=row_t, column=1, value=vid)
                    ws_t.cell(row=row_t, column=2, value=k)
                    ws_t.cell(row=row_t, column=3, value=t_ini)
                    ws_t.cell(row=row_t, column=4, value=t_fin)
                    row_t += 1
        for col in ['A', 'B', 'C', 'D']:
            ws_t.column_dimensions[col].width = 18
        
        # HOJA 14: U[v] y T_makespan
        ws_u = wb.create_sheet("Var U(v) y Makespan")
        ws_u['A1'] = "VARIABLE U[v] - USO DE VEHÍCULO"
        ws_u['A1'].font = Font(size=12, bold=True, color="FFFFFF")
        ws_u['A1'].fill = PatternFill(start_color="833C0C", end_color="833C0C", fill_type="solid")
        ws_u.merge_cells('A1:B1')
        
        headers_u = ['Vehículo (v)', 'U[v]']
        for col, h in enumerate(headers_u, 1):
            cell = ws_u.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="C65911", end_color="C65911", fill_type="solid")
        
        row_u = 3
        if hasattr(modelo, '_U'):
            for vid, var in sorted(modelo._U.items()):
                val = int(var.solution_value()) if var.solution_value() > 0.5 else 0
                ws_u.cell(row=row_u, column=1, value=vid)
                ws_u.cell(row=row_u, column=2, value=val)
                if val == 1:
                    ws_u.cell(row=row_u, column=2).fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                row_u += 1
        
        # Makespan
        row_u += 2
        ws_u.cell(row=row_u, column=1, value="T_MAKESPAN").font = Font(bold=True, size=12)
        ws_u.cell(row=row_u, column=1).fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        ws_u.cell(row=row_u, column=1).font = Font(bold=True, color="FFFFFF")
        if hasattr(modelo, '_T_makespan_var'):
            makespan_val = int(modelo._T_makespan_var.solution_value())
        elif hasattr(modelo, 'makespan'):
            makespan_val = modelo.makespan
        else:
            makespan_val = 0
        ws_u.cell(row=row_u, column=2, value=makespan_val)
        ws_u.cell(row=row_u, column=2).fill = PatternFill(start_color="BDD7EE", end_color="BDD7EE", fill_type="solid")
        ws_u.cell(row=row_u, column=2).font = Font(bold=True)
        
        for col in ['A', 'B']:
            ws_u.column_dimensions[col].width = 20
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 15: E[(r_corta, r_larga)] - Empaquetamiento (si modo='modelo')
        # ═══════════════════════════════════════════════════════════════
        if hasattr(modelo, '_E') and modelo._E:
            ws_e = wb.create_sheet("Var E(r1,r2)")
            ws_e['A1'] = "VARIABLE E[(r_corta, r_larga)] - EMPAQUETAMIENTO"
            ws_e['A1'].font = Font(size=12, bold=True, color="FFFFFF")
            ws_e['A1'].fill = PatternFill(start_color="8E44AD", end_color="8E44AD", fill_type="solid")
            ws_e.merge_cells('A1:D1')
            
            headers_e = ['Ruta Corta (r₁)', 'Ruta Larga (r₂)', 'Tipo Relación', 'E[(r₁,r₂)]']
            for col, h in enumerate(headers_e, 1):
                cell = ws_e.cell(row=2, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="9B59B6", end_color="9B59B6", fill_type="solid")
            
            row_e = 3
            # Obtener tipos de relación
            relaciones_tipos = {}
            if hasattr(modelo, 'relaciones_rutas'):
                for (r1, r2, tipo) in modelo.relaciones_rutas:
                    relaciones_tipos[(r1, r2)] = tipo
            
            for (r_corta, r_larga), var in sorted(modelo._E.items()):
                val = int(var.solution_value()) if var.solution_value() > 0.5 else 0
                tipo = relaciones_tipos.get((r_corta, r_larga), '?')
                ws_e.cell(row=row_e, column=1, value=f"R{r_corta}")
                ws_e.cell(row=row_e, column=2, value=f"R{r_larga}")
                ws_e.cell(row=row_e, column=3, value=tipo)
                ws_e.cell(row=row_e, column=4, value=val)
                if val == 1:
                    for c in range(1, 5):
                        ws_e.cell(row=row_e, column=c).fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                row_e += 1
            
            for col in ['A', 'B', 'C', 'D']:
                ws_e.column_dimensions[col].width = 18
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 16: Y[(v,d,k)] - Variable de Empaquetamiento por Destino
        # ═══════════════════════════════════════════════════════════════
        if hasattr(modelo, '_Y') and modelo._Y:
            ws_y = wb.create_sheet("Var Y(v,d,k)")
            ws_y['A1'] = "VARIABLE Y[(v,d,k)] - EMPAQUETAMIENTO POR DESTINO"
            ws_y['A1'].font = Font(size=12, bold=True, color="FFFFFF")
            ws_y['A1'].fill = PatternFill(start_color="2E75B6", end_color="2E75B6", fill_type="solid")
            ws_y.merge_cells('A1:D1')
            
            headers_y = ['Vehículo (v)', 'Destino (d)', 'Viaje (k)', 'Y[(v,d,k)]']
            for col, h in enumerate(headers_y, 1):
                cell = ws_y.cell(row=2, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid")
            
            row_y = 3
            for (vid, destino, k), var in sorted(modelo._Y.items()):
                val = int(var.solution_value()) if var.solution_value() > 0.5 else 0
                if val == 1:  # Solo mostrar destinos activos
                    ws_y.cell(row=row_y, column=1, value=vid)
                    ws_y.cell(row=row_y, column=2, value=destino)
                    ws_y.cell(row=row_y, column=3, value=k)
                    ws_y.cell(row=row_y, column=4, value=val)
                    ws_y.cell(row=row_y, column=4).fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    row_y += 1
            for col in ['A', 'B', 'C', 'D']:
                ws_y.column_dimensions[col].width = 18
        else:
            # Versión 3.0 REFORMULADA: Y fue eliminada
            ws_y = wb.create_sheet("R8 Reformulada")
            ws_y['A1'] = "RESTRICCIÓN R8 REFORMULADA - EMPAQUETAMIENTO SIN VARIABLE Y"
            ws_y['A1'].font = Font(size=12, bold=True, color="FFFFFF")
            ws_y['A1'].fill = PatternFill(start_color="2E75B6", end_color="2E75B6", fill_type="solid")
            ws_y.merge_cells('A1:E1')
            
            ws_y['A3'] = "En la versión 3.0 (reformulada), la variable Y[v,d,k] fue ELIMINADA."
            ws_y['A4'] = "El empaquetamiento se logra con restricciones de INCOMPATIBILIDAD entre pares de rutas:"
            ws_y['A5'] = ""
            ws_y['A6'] = "W[v,r₁,k] + W[v,r₂,k] ≤ 1    ∀r₁,r₂ : dest(r₁) ≠ dest(r₂)"
            ws_y['A6'].font = Font(size=12, bold=True, name="Cambria Math")
            ws_y['A7'] = ""
            ws_y['A8'] = "Interpretación: Rutas con destinos diferentes NO pueden estar activas en el mismo viaje."
            ws_y['A9'] = "Esto garantiza que cada viaje va a UN SOLO destino, permitiendo empaquetar rutas con el MISMO destino."
            
            for col in ['A']:
                ws_y.column_dimensions[col].width = 80
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 17: Cont(r) - Rutas Contenedoras
        # ═══════════════════════════════════════════════════════════════
        if hasattr(modelo, 'contenedoras') and modelo.contenedoras:
            ws_cont = wb.create_sheet("Cont(r)")
            ws_cont['A1'] = "PARÁMETRO Cont(r) - RUTAS CONTENEDORAS"
            ws_cont['A1'].font = Font(size=12, bold=True, color="FFFFFF")
            ws_cont['A1'].fill = PatternFill(start_color="7030A0", end_color="7030A0", fill_type="solid")
            ws_cont.merge_cells('A1:D1')
            
            # Explicación
            ws_cont['A2'] = "Cont(r) = {r' ∈ Ω : r ⊂ r'} donde r ⊂ r' significa que la secuencia de r es PREFIJO de r'"
            ws_cont['A2'].font = Font(italic=True, size=10, color="666666")
            ws_cont.merge_cells('A2:D2')
            
            headers_cont = ['Ruta (r)', 'Secuencia', 'Destino', 'Rutas Contenedoras Cont(r)']
            for col, h in enumerate(headers_cont, 1):
                cell = ws_cont.cell(row=3, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="9B59B6", end_color="9B59B6", fill_type="solid")
            
            row_cont = 4
            for rid in sorted(modelo.contenedoras.keys()):
                cont_list = modelo.contenedoras[rid]
                secuencia_raw = modelo.rutas_procesadas.get(rid, {}).get('secuencia', '')
                # Convertir secuencia a string si es lista
                if isinstance(secuencia_raw, list):
                    secuencia = '→'.join(secuencia_raw)
                else:
                    secuencia = str(secuencia_raw).replace('->', '→')
                destino = modelo.destinos_rutas.get(rid, '')
                cont_str = ", ".join([f"R{c}" for c in cont_list]) if cont_list else "∅ (ninguna)"
                
                ws_cont.cell(row=row_cont, column=1, value=f"R{rid}")
                ws_cont.cell(row=row_cont, column=2, value=secuencia)
                ws_cont.cell(row=row_cont, column=3, value=destino)
                ws_cont.cell(row=row_cont, column=4, value=cont_str)
                
                # Resaltar si tiene contenedoras
                if cont_list:
                    ws_cont.cell(row=row_cont, column=4).fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
                row_cont += 1
            
            ws_cont.column_dimensions['A'].width = 10
            ws_cont.column_dimensions['B'].width = 25
            ws_cont.column_dimensions['C'].width = 12
            ws_cont.column_dimensions['D'].width = 30
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 18: dist(r) - Distancias de Rutas
        # ═══════════════════════════════════════════════════════════════
        if hasattr(modelo, 'distancias_rutas') and modelo.distancias_rutas:
            ws_dist = wb.create_sheet("dist(r)")
            ws_dist['A1'] = "PARÁMETRO dist(r) - DISTANCIA DE CADA RUTA"
            ws_dist['A1'].font = Font(size=12, bold=True, color="FFFFFF")
            ws_dist['A1'].fill = PatternFill(start_color="C65911", end_color="C65911", fill_type="solid")
            ws_dist.merge_cells('A1:F1')
            
            # Explicación
            ws_dist['A2'] = "dist(r) = Σ d(nᵢ, nᵢ₊₁) para cada arco de la secuencia de la ruta"
            ws_dist['A2'].font = Font(italic=True, size=10, color="666666")
            ws_dist.merge_cells('A2:F2')
            
            headers_dist = ['Ruta (r)', 'Secuencia', 'Origen', 'Destino', 'dist(r) IDA (km)', 'dist(r) REGRESO (km)']
            for col, h in enumerate(headers_dist, 1):
                cell = ws_dist.cell(row=3, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="ED7D31", end_color="ED7D31", fill_type="solid")
            
            row_dist = 4
            for rid in sorted(modelo.distancias_rutas.keys()):
                dist_ida = modelo.distancias_rutas.get(rid, 0)
                dist_reg = modelo.distancias_regreso.get(rid, 0) if hasattr(modelo, 'distancias_regreso') else 0
                secuencia_raw = modelo.rutas_procesadas.get(rid, {}).get('secuencia', '')
                # Convertir secuencia a string si es lista
                if isinstance(secuencia_raw, list):
                    secuencia = '→'.join(secuencia_raw)
                else:
                    secuencia = str(secuencia_raw).replace('->', '→')
                origen = modelo.rutas_procesadas.get(rid, {}).get('origen', '')
                destino = modelo.destinos_rutas.get(rid, '')
                
                ws_dist.cell(row=row_dist, column=1, value=f"R{rid}")
                ws_dist.cell(row=row_dist, column=2, value=secuencia)
                ws_dist.cell(row=row_dist, column=3, value=origen)
                ws_dist.cell(row=row_dist, column=4, value=destino)
                ws_dist.cell(row=row_dist, column=5, value=round(dist_ida, 2))
                ws_dist.cell(row=row_dist, column=6, value=round(dist_reg, 2))
                row_dist += 1
            
            # Fila de totales
            row_dist += 1
            ws_dist.cell(row=row_dist, column=1, value="TOTAL").font = Font(bold=True)
            ws_dist.cell(row=row_dist, column=5, value=round(sum(modelo.distancias_rutas.values()), 2)).font = Font(bold=True)
            if hasattr(modelo, 'distancias_regreso'):
                ws_dist.cell(row=row_dist, column=6, value=round(sum(modelo.distancias_regreso.values()), 2)).font = Font(bold=True)
            
            ws_dist.column_dimensions['A'].width = 10
            ws_dist.column_dimensions['B'].width = 25
            ws_dist.column_dimensions['C'].width = 10
            ws_dist.column_dimensions['D'].width = 10
            ws_dist.column_dimensions['E'].width = 18
            ws_dist.column_dimensions['F'].width = 20
        
        # Guardar
        wb.save(ruta)

    def _generar_pdf_piid(self, ruta: str, modelo, status: int):
        """Genera reporte PDF del scheduling PII^D con Gantt Chart como imagen"""
        if not PDF_AVAILABLE:
            return
        
        from reportlab.lib.pagesizes import letter, landscape
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        import os
        
        doc = SimpleDocTemplate(ruta, pagesize=landscape(letter))
        elementos = []
        estilos = getSampleStyleSheet()
        
        # Título
        titulo = Paragraph("<b>REPORTE PII^D: SCHEDULING VEHICULAR</b>", estilos['Title'])
        elementos.append(titulo)
        elementos.append(Spacer(1, 0.3*inch))
        
        # Convertir status numérico a texto
        status_text = {0: 'OPTIMAL', 1: 'FEASIBLE', 2: 'INFEASIBLE', 3: 'UNBOUNDED', 4: 'ABNORMAL', 5: 'NOT_SOLVED'}.get(status, f'UNKNOWN')
        
        # Calcular makespan con conversión a horas
        makespan_units = modelo.makespan if hasattr(modelo, 'makespan') else 0
        # ✅ CORREGIDO: Obtener desde el MODELO
        minutes_per_unit_pdf = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 15
        makespan_hours = makespan_units * (minutes_per_unit_pdf / 60.0)
        makespan_str = f"{makespan_units} unidades ({makespan_hours:.2f} horas)" if makespan_units > 0 else "N/A"
        
        info_data = [
            ['Status:', status_text],
            ['Fecha:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ['Vehículos:', str(len(self.vehiculos_data))],
            ['Rutas programadas:', str(len(self.solucion_pid['rutas']))],
            ['Makespan:', makespan_str]
        ]
        
        tabla_info = Table(info_data, colWidths=[2*inch, 4*inch])
        tabla_info.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ]))
        elementos.append(tabla_info)
        elementos.append(Spacer(1, 0.3*inch))
        
        # Flota vehicular
        elementos.append(Paragraph("<b>Flota Vehicular</b>", estilos['Heading2']))
        
        vehiculos_data = [['ID', 'Capacidad', 'Costo Fijo']]
        for v in self.vehiculos_data:
            vehiculos_data.append([v['id'], str(v['capacity']), f"${v['fixed_cost']}"])
        
        tabla_vehiculos = Table(vehiculos_data)
        tabla_vehiculos.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elementos.append(tabla_vehiculos)
        elementos.append(Spacer(1, 0.5*inch))
        
        # Generar Gantt Chart como imagen en el mismo directorio del PDF
        elementos.append(PageBreak())
        elementos.append(Paragraph("<b>GANTT CHART: PROGRAMACIÓN VEHICULAR</b>", estilos['Heading2']))
        elementos.append(Spacer(1, 0.2*inch))
        
        gantt_path = None
        try:
            # Configurar matplotlib para modo no-interactivo
            import matplotlib
            matplotlib.use('Agg')  # Backend sin GUI
            
            # Generar Gantt en el mismo directorio del PDF (no temporal)
            gantt_path = ruta.replace('.pdf', '_gantt.png')
            
            # Generar Gantt usando el método del modelo
            if hasattr(modelo, 'generar_gantt'):
                modelo.generar_gantt(archivo_salida=gantt_path)
                
                # Insertar imagen en PDF
                if os.path.exists(gantt_path):
                    # Ajustar tamaño para landscape letter (11x8.5 inches)
                    img = Image(gantt_path, width=9*inch, height=5*inch)
                    elementos.append(img)
                else:
                    elementos.append(Paragraph(
                        "<i>Gantt Chart no disponible (imagen no generada)</i>",
                        estilos['Normal']
                    ))
            else:
                elementos.append(Paragraph(
                    "<i>Gantt Chart no disponible (método no encontrado en modelo)</i>",
                    estilos['Normal']
                ))
        except Exception as e:
            elementos.append(Paragraph(
                f"<i>Error al generar Gantt Chart: {str(e)}</i>",
                estilos['Normal']
            ))
        
        # Parámetros temporales usados
        elementos.append(Spacer(1, 0.3*inch))
        elementos.append(Paragraph("<b>Parámetros Temporales Usados</b>", estilos['Heading2']))
        
        params_data = [['Parámetro', 'Valor']]
        # ✅ CORREGIDO: Obtener parámetros desde el MODELO
        params_modelo_pdf = modelo.params if hasattr(modelo, 'params') else {}
        for key, valor in params_modelo_pdf.items():
            nombre_legible = key.replace('_', ' ').title()
            params_data.append([nombre_legible, str(valor)])
        
        tabla_params = Table(params_data, colWidths=[3*inch, 2*inch])
        tabla_params.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black)
        ]))
        elementos.append(tabla_params)
        
        doc.build(elementos)




# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO I: DETERMINISTA (PI^D)
# ═══════════════════════════════════════════════════════════════════════════

class DialogoModuloDeterminista(wx.Dialog):
    """
    Diálogo principal del Módulo Determinista (PI^D).
    
    Permite:
    - Configurar red A→R→F
    - Asignar coordenadas geográficas
    - Definir familias y capacidades
    - Visualizar grafo en mapa
    - Resolver modelo de optimización
    - Exportar resultados
    """
    
    def __init__(self, parent):
        # Tamaño al 90% de la pantalla
        display = wx.Display()
        geometria = display.GetGeometry()
        ancho = int(geometria.width * 0.9)
        alto = int(geometria.height * 0.9)
        
        super().__init__(parent, title="MÓDULO I: Determinista (PI^D)",
                        size=(ancho, alto))
        
        self.servicio_geo = ServicioGeocoding()
        self.nodos_data = {}  # {nodo_id: {tipo, lat, lon, nombre}}
        self.familias_data = {}  # {(h, ns): cantidad}
        self.capacidades_data = {}  # {(tipo, nodo): valor}
        
        self._crear_interfaz()
        self.Centre()
    
    def _crear_interfaz(self):
        """Crea la interfaz completa del módulo"""
        panel = wx.Panel(self)
        sizer_principal = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="📊 MÓDULO I: PLANIFICACIÓN DETERMINISTA (PI^D)")
        font_titulo = wx.Font(14, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        titulo.SetForegroundColour(COLOR_PRIMARIO)
        sizer_principal.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 15)
        
        # Notebook con pestañas
        self.notebook = wx.Notebook(panel)
        
        # Pestaña 1: Configuración de Red
        self.panel_red = self._crear_panel_red(self.notebook)
        self.notebook.AddPage(self.panel_red, "🗺️  Red A→R→F")
        
        # Pestaña 2: Matriz de Conectividad (NUEVA)
        self.panel_conectividad = self._crear_panel_conectividad(self.notebook)
        self.notebook.AddPage(self.panel_conectividad, "🔗 Conectividad")
        
        # Pestaña 3: Familias
        self.panel_familias = self._crear_panel_familias(self.notebook)
        self.notebook.AddPage(self.panel_familias, "👨‍👩‍👧‍👦 Familias")
        
        # Pestaña 3: Costos y Capacidades
        self.panel_capacidades = self._crear_panel_capacidades(self.notebook)
        self.notebook.AddPage(self.panel_capacidades, "💰 Costos y Capacidades")
        
        sizer_principal.Add(self.notebook, 1, wx.ALL | wx.EXPAND, 10)
        
        # Barra de botones
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_abrir = wx.Button(panel, label="📂 Abrir Caso")
        btn_abrir.Bind(wx.EVT_BUTTON, self.on_abrir_caso)
        btn_abrir.SetToolTip("Carga un caso guardado previamente (XLSX)")
        
        btn_guardar = wx.Button(panel, label="💾 Guardar Caso")
        btn_guardar.Bind(wx.EVT_BUTTON, self.on_guardar_caso)
        btn_guardar.SetToolTip("Guarda el caso completo en XLSX para abrirlo después")
        
        btn_visualizar = wx.Button(panel, label="🗺️  Visualizar Grafo")
        btn_visualizar.Bind(wx.EVT_BUTTON, self.on_visualizar_grafo)
        btn_visualizar.SetBackgroundColour(COLOR_SECUNDARIO)
        btn_visualizar.SetForegroundColour(wx.WHITE)
        
        btn_resolver = wx.Button(panel, label="🚀 Resolver Modelo")
        btn_resolver.Bind(wx.EVT_BUTTON, self.on_resolver_modelo)
        btn_resolver.SetBackgroundColour(COLOR_EXITO)
        btn_resolver.SetForegroundColour(wx.WHITE)
        
        # ✅ BOTÓN PARA ABRIR PII^D (deshabilitado hasta resolver PI^D)
        self.btn_abrir_piid = wx.Button(panel, label="➡️ Abrir PII^D")
        self.btn_abrir_piid.Bind(wx.EVT_BUTTON, lambda e: self._abrir_modulo_piid())
        self.btn_abrir_piid.SetBackgroundColour(wx.Colour(155, 89, 182))
        self.btn_abrir_piid.SetForegroundColour(wx.WHITE)
        self.btn_abrir_piid.Enable(False)
        self.btn_abrir_piid.SetToolTip("Resuelva PI^D primero")
        
        btn_exportar = wx.Button(panel, label="📊 Exportar Datos")
        btn_exportar.Bind(wx.EVT_BUTTON, self.on_exportar)
        btn_exportar.SetToolTip("Exporta solo los datos (sin solución)")
        
        btn_cerrar = wx.Button(panel, wx.ID_CLOSE, "🚪 Cerrar")
        btn_cerrar.Bind(wx.EVT_BUTTON, self.on_cerrar)
        
        sizer_botones.Add(btn_abrir, 0, wx.RIGHT, 5)
        sizer_botones.Add(btn_guardar, 0, wx.RIGHT, 5)
        sizer_botones.Add(btn_visualizar, 0, wx.RIGHT, 5)
        sizer_botones.Add(btn_resolver, 0, wx.RIGHT, 5)
        sizer_botones.Add(self.btn_abrir_piid, 0, wx.RIGHT, 5)
        sizer_botones.Add(btn_exportar, 0, wx.RIGHT, 5)
        sizer_botones.AddStretchSpacer()
        sizer_botones.Add(btn_cerrar, 0)
        
        sizer_principal.Add(sizer_botones, 0, wx.ALL | wx.EXPAND, 10)
        
        panel.SetSizer(sizer_principal)
    
    def _crear_panel_red(self, parent):
        """Crea el panel de configuración de red"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Instrucciones
        texto_info = ("Defina la estructura de la red de evacuación.\n"
                     "A = Zonas de salida (origen) 🟢\n"
                     "R = Puntos de tránsito (intermedios) 🟠\n"
                     "F = Refugios finales (destino) 🔵\n\n"
                     "💡 Escriba la ubicación en 'Nombre/Ubicación' y presione Enter para buscar coordenadas automáticamente.")
        
        info = wx.StaticText(panel, label=texto_info)
        sizer.Add(info, 0, wx.ALL, 10)
        
        # Cantidad de nodos
        sizer_cantidad = wx.FlexGridSizer(3, 3, 10, 20)
        
        sizer_cantidad.Add(wx.StaticText(panel, label="🟢 Nodos A (origen):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.spin_nodos_a = wx.SpinCtrl(panel, min=1, max=20, initial=2)
        self.spin_nodos_a.Bind(wx.EVT_SPINCTRL, self.on_cambiar_nodos)
        sizer_cantidad.Add(self.spin_nodos_a, 0)
        sizer_cantidad.Add(wx.StaticText(panel, label=""), 0)
        
        sizer_cantidad.Add(wx.StaticText(panel, label="🟠 Nodos R (tránsito):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.spin_nodos_r = wx.SpinCtrl(panel, min=0, max=20, initial=1)
        self.spin_nodos_r.Bind(wx.EVT_SPINCTRL, self.on_cambiar_nodos)
        sizer_cantidad.Add(self.spin_nodos_r, 0)
        sizer_cantidad.Add(wx.StaticText(panel, label=""), 0)
        
        sizer_cantidad.Add(wx.StaticText(panel, label="🔵 Nodos F (refugios):"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.spin_nodos_f = wx.SpinCtrl(panel, min=1, max=20, initial=2)
        self.spin_nodos_f.Bind(wx.EVT_SPINCTRL, self.on_cambiar_nodos)
        sizer_cantidad.Add(self.spin_nodos_f, 0)
        sizer_cantidad.Add(wx.StaticText(panel, label=""), 0)
        
        sizer.Add(sizer_cantidad, 0, wx.ALL, 10)
        
        # Tabla de nodos con coordenadas
        sizer_tabla = wx.StaticBoxSizer(wx.VERTICAL, panel, "Nodos y Coordenadas")
        
        self.grid_nodos = wx.grid.Grid(panel)
        self.grid_nodos.CreateGrid(0, 5)
        self.grid_nodos.SetColLabelValue(0, "Nodo")
        self.grid_nodos.SetColLabelValue(1, "Tipo")
        self.grid_nodos.SetColLabelValue(2, "Nombre/Ubicación")
        self.grid_nodos.SetColLabelValue(3, "Latitud")
        self.grid_nodos.SetColLabelValue(4, "Longitud")
        
        self.grid_nodos.SetColSize(0, 80)
        self.grid_nodos.SetColSize(1, 60)
        self.grid_nodos.SetColSize(2, 300)
        self.grid_nodos.SetColSize(3, 120)
        self.grid_nodos.SetColSize(4, 120)
        
        self.grid_nodos.EnableEditing(True)
        self.grid_nodos.Bind(wx.grid.EVT_GRID_CELL_RIGHT_CLICK, self.on_menu_contextual_nodo)
        self.grid_nodos.Bind(wx.grid.EVT_GRID_CELL_CHANGED, self.on_celda_nodo_cambiada)
        
        sizer_tabla.Add(self.grid_nodos, 1, wx.EXPAND | wx.ALL, 5)
        
        # Instrucciones de uso
        texto_ayuda = wx.StaticText(panel, label="💡 TIP: Escriba el nombre de la ubicación y presione Enter para buscar coordenadas automáticamente")
        texto_ayuda.SetForegroundColour(wx.Colour(100, 100, 100))
        font_ayuda = wx.Font(8, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_ITALIC, wx.FONTWEIGHT_NORMAL)
        texto_ayuda.SetFont(font_ayuda)
        sizer_tabla.Add(texto_ayuda, 0, wx.ALL, 5)
        
        # Botón para buscar todas las coordenadas
        btn_buscar_todas = wx.Button(panel, label="🌍 Buscar TODAS las Coordenadas")
        btn_buscar_todas.Bind(wx.EVT_BUTTON, self.on_buscar_todas_coordenadas)
        btn_buscar_todas.SetToolTip("Busca automáticamente las coordenadas de todos los nodos que tengan ubicación definida")
        sizer_tabla.Add(btn_buscar_todas, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        
        sizer.Add(sizer_tabla, 1, wx.ALL | wx.EXPAND, 10)
        
        # Inicializar tabla
        self.actualizar_tabla_nodos()
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_conectividad(self, parent):
        """Crea el panel de matriz de adyacencia Y matriz de distancias manuales"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # ═══════════════════════════════════════════════════════════════
        # MODO DE DISTANCIAS: Auto (coordenadas) vs Manual
        # ═══════════════════════════════════════════════════════════════
        sizer_modo = wx.StaticBoxSizer(wx.HORIZONTAL, panel, "📐 Modo de Cálculo de Distancias")
        
        self.radio_dist_auto = wx.RadioButton(panel, label="🌍 Automático (coordenadas)", style=wx.RB_GROUP)
        self.radio_dist_manual = wx.RadioButton(panel, label="📏 Manual (ingresar km)")
        self.radio_dist_auto.SetValue(True)
        
        self.radio_dist_auto.Bind(wx.EVT_RADIOBUTTON, self._on_cambiar_modo_distancia)
        self.radio_dist_manual.Bind(wx.EVT_RADIOBUTTON, self._on_cambiar_modo_distancia)
        
        sizer_modo.Add(self.radio_dist_auto, 0, wx.ALL, 5)
        sizer_modo.Add(self.radio_dist_manual, 0, wx.ALL, 5)
        
        # Separador vertical
        sizer_modo.Add(wx.StaticLine(panel, style=wx.LI_VERTICAL), 0, wx.EXPAND | wx.ALL, 5)
        
        # ═══════════════════════════════════════════════════════════════
        # OPCIONES DE RUTAS POR CARRETERA (mutuamente excluyentes)
        # ═══════════════════════════════════════════════════════════════
        sizer_rutas = wx.BoxSizer(wx.VERTICAL)
        
        # Checkbox: Ruta más RÁPIDA (optimiza tiempo) - OSRM
        self.chk_ruta_rapida = wx.CheckBox(panel, label="🚗 Ruta más rápida (tiempo)")
        self.chk_ruta_rapida.SetToolTip(
            "OSRM - Ruta óptima por TIEMPO de viaje\n"
            "• Considera velocidades típicas por tipo de vía\n"
            "• Autopistas > carreteras secundarias\n"
            "• Recomendado para evacuación (menor tiempo)\n"
            "• Requiere conexión a internet"
        )
        self.chk_ruta_rapida.Bind(wx.EVT_CHECKBOX, self._on_cambiar_tipo_ruta)
        sizer_rutas.Add(self.chk_ruta_rapida, 0, wx.ALL, 2)
        
        # Checkbox: Ruta más CORTA (optimiza distancia) - GraphHopper
        self.chk_ruta_corta = wx.CheckBox(panel, label="📏 Ruta más corta (distancia)")
        self.chk_ruta_corta.SetToolTip(
            "GraphHopper - Ruta óptima por DISTANCIA en km\n"
            "• Minimiza kilómetros recorridos\n"
            "• Puede usar carreteras más lentas\n"
            "• Útil para análisis de costos de transporte\n"
            "• Requiere conexión a internet"
        )
        self.chk_ruta_corta.Bind(wx.EVT_CHECKBOX, self._on_cambiar_tipo_ruta)
        sizer_rutas.Add(self.chk_ruta_corta, 0, wx.ALL, 2)
        
        sizer_modo.Add(sizer_rutas, 0, wx.ALL, 5)
        
        sizer.Add(sizer_modo, 0, wx.ALL | wx.EXPAND, 5)
        
        # Instrucciones (dinámicas según modo)
        self.texto_info_conectividad = wx.StaticText(panel, label="")
        self.texto_info_conectividad.SetForegroundColour(wx.Colour(0, 100, 0))
        sizer.Add(self.texto_info_conectividad, 0, wx.ALL, 10)
        
        # Botón para actualizar matriz
        btn_actualizar = wx.Button(panel, label="🔄 Actualizar Matriz desde Red")
        btn_actualizar.Bind(wx.EVT_BUTTON, self.on_actualizar_matriz_conectividad)
        btn_actualizar.SetToolTip("Regenera la matriz con los nodos actuales")
        sizer.Add(btn_actualizar, 0, wx.ALL, 10)
        
        # ═══════════════════════════════════════════════════════════════
        # Panel para MATRIZ DE ADYACENCIA (modo automático) - checkboxes
        # ═══════════════════════════════════════════════════════════════
        self.panel_matriz_adyacencia = wx.Panel(panel)
        sizer_adj = wx.StaticBoxSizer(wx.VERTICAL, self.panel_matriz_adyacencia, 
                                       "✓ Matriz de Adyacencia (marque conexiones)")
        
        self.scroll_conectividad = wx.ScrolledWindow(self.panel_matriz_adyacencia, style=wx.VSCROLL | wx.HSCROLL)
        self.scroll_conectividad.SetScrollRate(20, 20)
        self.sizer_conectividad = wx.FlexGridSizer(0, 1, 5, 5)
        self.scroll_conectividad.SetSizer(self.sizer_conectividad)
        sizer_adj.Add(self.scroll_conectividad, 1, wx.EXPAND | wx.ALL, 5)
        
        self.panel_matriz_adyacencia.SetSizer(sizer_adj)
        sizer.Add(self.panel_matriz_adyacencia, 1, wx.ALL | wx.EXPAND, 5)
        
        # ═══════════════════════════════════════════════════════════════
        # Panel para MATRIZ DE DISTANCIAS MANUALES (modo manual) - Grid
        # ═══════════════════════════════════════════════════════════════
        self.panel_matriz_distancias = wx.Panel(panel)
        sizer_dist = wx.StaticBoxSizer(wx.VERTICAL, self.panel_matriz_distancias,
                                        "📏 Matriz de Distancias (km)")
        
        self.grid_distancias = wx.grid.Grid(self.panel_matriz_distancias)
        self.grid_distancias.CreateGrid(0, 0)
        self.grid_distancias.SetDefaultCellAlignment(wx.ALIGN_CENTER, wx.ALIGN_CENTER)
        self.grid_distancias.Bind(wx.grid.EVT_GRID_CELL_CHANGED, self._on_distancia_manual_changed)
        sizer_dist.Add(self.grid_distancias, 1, wx.EXPAND | wx.ALL, 5)
        
        txt_help = wx.StaticText(self.panel_matriz_distancias, 
                                  label="💡 Ingrese distancias en km. Valor > 0 crea la conexión automáticamente.")
        txt_help.SetForegroundColour(wx.Colour(100, 100, 100))
        sizer_dist.Add(txt_help, 0, wx.ALL, 5)
        
        self.panel_matriz_distancias.SetSizer(sizer_dist)
        sizer.Add(self.panel_matriz_distancias, 1, wx.ALL | wx.EXPAND, 5)
        self.panel_matriz_distancias.Hide()  # Oculto por defecto (modo auto)
        
        # Diccionarios para datos
        self.checkboxes_conectividad = {}
        self.distancias_manuales = {}
        
        # Etiqueta de estado
        self.label_estado_conectividad = wx.StaticText(panel, label="Estado: Sin conexiones definidas")
        self.label_estado_conectividad.SetForegroundColour(wx.Colour(150, 150, 150))
        sizer.Add(self.label_estado_conectividad, 0, wx.ALL, 10)
        
        # Inicializar texto de instrucciones
        self._actualizar_texto_info_conectividad()
        
        panel.SetSizer(sizer)
        return panel
    
    def _actualizar_texto_info_conectividad(self):
        """Actualiza el texto de instrucciones según el modo seleccionado"""
        if hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue():
            texto = ("📏 MODO MANUAL - Ingrese distancias en km directamente.\n"
                    "Un valor > 0 indica conexión. Útil sin coordenadas o para distancias personalizadas.\n"
                    "Colores: 🟢 Origen (A)  🟠 Tránsito (R)  🔵 Refugio (F)")
        else:
            # Verificar tipo de ruta seleccionado
            tipo_ruta = self._get_tipo_ruta_seleccionado() if hasattr(self, '_get_tipo_ruta_seleccionado') else None
            
            if tipo_ruta == 'rapida':
                info_ruta = "🚗 RUTA MÁS RÁPIDA activa (OSRM - optimiza tiempo de viaje)"
            elif tipo_ruta == 'corta':
                info_ruta = "📏 RUTA MÁS CORTA activa (GraphHopper - minimiza kilómetros)"
            else:
                info_ruta = "Usando distancia Haversine (línea recta geodésica)"
            
            texto = (f"🔗 MODO AUTOMÁTICO - Marque casillas para conectar nodos.\n"
                    f"{info_ruta}\n"
                    f"Colores: 🟢 Origen (A)  🟠 Tránsito (R)  🔵 Refugio (F)")
        
        if hasattr(self, 'texto_info_conectividad'):
            self.texto_info_conectividad.SetLabel(texto)
    
    def _on_cambiar_modo_distancia(self, event=None):
        """Cambia entre modo automático y manual de distancias"""
        modo_manual = hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue()
        
        # Mostrar/ocultar paneles según modo
        if hasattr(self, 'panel_matriz_adyacencia'):
            self.panel_matriz_adyacencia.Show(not modo_manual)
        if hasattr(self, 'panel_matriz_distancias'):
            self.panel_matriz_distancias.Show(modo_manual)
        
        # Habilitar/deshabilitar checkboxes de rutas según modo
        if hasattr(self, 'chk_ruta_rapida'):
            self.chk_ruta_rapida.Enable(not modo_manual)
        if hasattr(self, 'chk_ruta_corta'):
            self.chk_ruta_corta.Enable(not modo_manual)
        
        # Actualizar texto de ayuda
        self._actualizar_texto_info_conectividad()
        
        # Si cambiamos a modo manual, actualizar la matriz de distancias
        if modo_manual:
            self._actualizar_grid_distancias()
        
        # Re-layout
        if hasattr(self, 'panel_conectividad'):
            self.panel_conectividad.Layout()
            self.panel_conectividad.Refresh()
    
    def _on_cambiar_tipo_ruta(self, event):
        """Hace los checkboxes de tipo de ruta mutuamente excluyentes"""
        checkbox = event.GetEventObject()
        
        if checkbox == self.chk_ruta_rapida and self.chk_ruta_rapida.GetValue():
            # Si activa ruta rápida, desactiva ruta corta
            self.chk_ruta_corta.SetValue(False)
        elif checkbox == self.chk_ruta_corta and self.chk_ruta_corta.GetValue():
            # Si activa ruta corta, desactiva ruta rápida
            self.chk_ruta_rapida.SetValue(False)
        
        # Actualizar texto informativo
        self._actualizar_texto_info_conectividad()
    
    def _get_tipo_ruta_seleccionado(self):
        """Retorna el tipo de ruta seleccionado: 'rapida', 'corta', o None"""
        if hasattr(self, 'chk_ruta_rapida') and self.chk_ruta_rapida.GetValue():
            return 'rapida'
        elif hasattr(self, 'chk_ruta_corta') and self.chk_ruta_corta.GetValue():
            return 'corta'
        return None
    
    def _actualizar_grid_distancias(self):
        """Actualiza el grid de distancias manuales con los nodos actuales"""
        if not hasattr(self, 'grid_distancias'):
            return
            
        # Obtener nodos
        nodos = []
        nodos_info = {}
        for fila in range(self.grid_nodos.GetNumberRows()):
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            if nodo_id:
                nodos.append(nodo_id)
                nodos_info[nodo_id] = tipo
        
        if not nodos:
            return
        
        # Guardar valores existentes
        valores_anteriores = dict(self.distancias_manuales)
        for i in range(self.grid_distancias.GetNumberRows()):
            origen = self.grid_distancias.GetRowLabelValue(i)
            for j in range(self.grid_distancias.GetNumberCols()):
                destino = self.grid_distancias.GetColLabelValue(j)
                val = self.grid_distancias.GetCellValue(i, j)
                if val and val != "—":
                    try:
                        valores_anteriores[(origen, destino)] = float(val)
                    except:
                        pass
        
        # Redimensionar grid
        if self.grid_distancias.GetNumberRows() > 0:
            self.grid_distancias.DeleteRows(0, self.grid_distancias.GetNumberRows())
        if self.grid_distancias.GetNumberCols() > 0:
            self.grid_distancias.DeleteCols(0, self.grid_distancias.GetNumberCols())
        
        n = len(nodos)
        self.grid_distancias.AppendRows(n)
        self.grid_distancias.AppendCols(n)
        
        # Colores según tipo (consistentes con toda la interfaz)
        # A = Verde, R = Naranja, F = Azul
        colores = {'A': wx.Colour(200, 255, 200), 'R': wx.Colour(255, 230, 200), 
                   'F': wx.Colour(200, 220, 255)}
        
        for i, nodo in enumerate(nodos):
            tipo = nodos_info.get(nodo, '?')
            self.grid_distancias.SetRowLabelValue(i, f"{nodo}")
            self.grid_distancias.SetColLabelValue(i, f"{nodo}")
            
            color = colores.get(tipo, wx.WHITE)
            for j in range(n):
                if i == j:
                    # Diagonal: no editable
                    self.grid_distancias.SetCellValue(i, j, "—")
                    self.grid_distancias.SetCellBackgroundColour(i, j, wx.Colour(200, 200, 200))
                    self.grid_distancias.SetReadOnly(i, j, True)
                else:
                    # Restaurar valor anterior si existe
                    origen = nodos[i]
                    destino = nodos[j]
                    if (origen, destino) in valores_anteriores:
                        self.grid_distancias.SetCellValue(i, j, f"{valores_anteriores[(origen, destino)]:.2f}")
                    else:
                        self.grid_distancias.SetCellValue(i, j, "")
                    self.grid_distancias.SetCellBackgroundColour(i, j, color)
        
        self.grid_distancias.AutoSize()
    
    def _on_distancia_manual_changed(self, event):
        """Cuando se cambia una distancia manual, actualizar el diccionario"""
        fila = event.GetRow()
        col = event.GetCol()
        
        if fila == col:
            return
        
        origen = self.grid_distancias.GetRowLabelValue(fila)
        destino = self.grid_distancias.GetColLabelValue(col)
        valor = self.grid_distancias.GetCellValue(fila, col)
        
        try:
            dist = float(valor)
            if dist > 0:
                self.distancias_manuales[(origen, destino)] = dist
                # Sincronizar con checkbox de adyacencia
                if (origen, destino) in self.checkboxes_conectividad:
                    self.checkboxes_conectividad[(origen, destino)].SetValue(True)
            else:
                if (origen, destino) in self.distancias_manuales:
                    del self.distancias_manuales[(origen, destino)]
                if (origen, destino) in self.checkboxes_conectividad:
                    self.checkboxes_conectividad[(origen, destino)].SetValue(False)
        except ValueError:
            if (origen, destino) in self.distancias_manuales:
                del self.distancias_manuales[(origen, destino)]
        
        # Actualizar estado
        n_conexiones = len([d for d in self.distancias_manuales.values() if d > 0])
        self.label_estado_conectividad.SetLabel(f"Estado: {n_conexiones} conexiones definidas")
    
    def on_actualizar_matriz_conectividad(self, event=None):
        """Actualiza la matriz de conectividad basándose en los nodos definidos"""
        # Obtener nodos de la tabla
        nodos_a = []
        nodos_r = []
        nodos_f = []
        nodos_info = {}
        
        for fila in range(self.grid_nodos.GetNumberRows()):
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            nombre = self.grid_nodos.GetCellValue(fila, 2)
            
            if tipo == 'A':
                nodos_a.append(nodo_id)
            elif tipo == 'R':
                nodos_r.append(nodo_id)
            elif tipo == 'F':
                nodos_f.append(nodo_id)
            
            nodos_info[nodo_id] = {'tipo': tipo, 'nombre': nombre}
        
        # Guardar estado anterior de checkboxes
        estado_anterior = {}
        for (origen, destino), chk in self.checkboxes_conectividad.items():
            if chk and chk.GetValue():
                estado_anterior[(origen, destino)] = True
        
        # Limpiar matriz anterior
        self.sizer_conectividad.Clear(True)
        self.checkboxes_conectividad = {}
        
        # MATRIZ COMPLETA: Todos los nodos pueden conectarse con cualquier otro
        todos_nodos = nodos_a + nodos_r + nodos_f
        columnas = todos_nodos
        filas = todos_nodos
        
        if not todos_nodos:
            self.label_estado_conectividad.SetLabel("Estado: Defina nodos en 'Red A→R→F' primero")
            return
        
        # Crear grid de conectividad
        n_cols = len(columnas) + 1  # +1 para etiqueta de fila
        self.sizer_conectividad.SetCols(n_cols)
        
        # Encabezado
        self.sizer_conectividad.Add(wx.StaticText(self.scroll_conectividad, label="Origen \\ Destino"), 
                                   0, wx.ALL | wx.ALIGN_CENTER, 3)
        for col_id in columnas:
            nombre_col = nodos_info.get(col_id, {}).get('nombre', col_id)
            tipo_col = nodos_info.get(col_id, {}).get('tipo', '?')
            # Color según tipo
            color_col = {'A': wx.Colour(255, 200, 200), 'R': wx.Colour(200, 220, 255), 
                        'F': wx.Colour(255, 220, 180)}.get(tipo_col, wx.Colour(255, 255, 255))
            etiqueta = f"{col_id}\n({nombre_col[:10]})" if len(nombre_col) > 10 else f"{col_id}\n({nombre_col})"
            txt = wx.StaticText(self.scroll_conectividad, label=etiqueta)
            txt.SetBackgroundColour(color_col)
            txt.SetToolTip(f"{col_id} [{tipo_col}]: {nombre_col}")
            self.sizer_conectividad.Add(txt, 0, wx.ALL | wx.ALIGN_CENTER, 3)
        
        # Filas con checkboxes
        for fila_id in filas:
            tipo_fila = nodos_info.get(fila_id, {}).get('tipo', '?')
            nombre_fila = nodos_info.get(fila_id, {}).get('nombre', fila_id)
            # Color según tipo
            color_fila = {'A': wx.Colour(255, 200, 200), 'R': wx.Colour(200, 220, 255), 
                         'F': wx.Colour(255, 220, 180)}.get(tipo_fila, wx.Colour(255, 255, 255))
            etiqueta = f"{fila_id} ({nombre_fila[:10]})" if len(nombre_fila) > 10 else f"{fila_id} ({nombre_fila})"
            
            txt_fila = wx.StaticText(self.scroll_conectividad, label=etiqueta)
            txt_fila.SetBackgroundColour(color_fila)
            txt_fila.SetToolTip(f"{fila_id} [{tipo_fila}]: {nombre_fila}")
            self.sizer_conectividad.Add(txt_fila, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 3)
            
            for col_id in columnas:
                tipo_col = nodos_info.get(col_id, {}).get('tipo', '?')
                
                # CONEXIÓN VÁLIDA: Cualquier par de nodos distintos
                conexion_valida = (fila_id != col_id)
                
                if conexion_valida:
                    chk = wx.CheckBox(self.scroll_conectividad, label="")
                    chk.SetToolTip(f"Conectar {fila_id} → {col_id}")
                    
                    # Restaurar estado anterior si existía
                    if (fila_id, col_id) in estado_anterior:
                        chk.SetValue(True)
                    
                    self.checkboxes_conectividad[(fila_id, col_id)] = chk
                    self.sizer_conectividad.Add(chk, 0, wx.ALL | wx.ALIGN_CENTER, 3)
                else:
                    # Celda no válida (gris)
                    txt_vacio = wx.StaticText(self.scroll_conectividad, label="—")
                    txt_vacio.SetForegroundColour(wx.Colour(200, 200, 200))
                    self.sizer_conectividad.Add(txt_vacio, 0, wx.ALL | wx.ALIGN_CENTER, 3)
        
        # Actualizar estado
        n_conexiones = sum(1 for chk in self.checkboxes_conectividad.values() if chk.GetValue())
        self.label_estado_conectividad.SetLabel(f"Estado: {n_conexiones} conexiones marcadas de {len(self.checkboxes_conectividad)} posibles")
        
        self.scroll_conectividad.FitInside()
        self.scroll_conectividad.Layout()
        
        # Sincronizar con grid de distancias si está en modo manual
        if hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue():
            self._actualizar_grid_distancias()
    
    def _obtener_arcos_desde_matriz(self):
        """Obtiene los arcos con sus distancias según el modo seleccionado"""
        arcos = {}
        
        # ═══════════════════════════════════════════════════════════════
        # MODO MANUAL: Usar distancias ingresadas directamente
        # ═══════════════════════════════════════════════════════════════
        if hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue():
            # Leer distancias del grid
            if hasattr(self, 'grid_distancias'):
                for fila in range(self.grid_distancias.GetNumberRows()):
                    origen = self.grid_distancias.GetRowLabelValue(fila)
                    for col in range(self.grid_distancias.GetNumberCols()):
                        if fila == col:
                            continue
                        destino = self.grid_distancias.GetColLabelValue(col)
                        valor = self.grid_distancias.GetCellValue(fila, col)
                        try:
                            dist = float(valor)
                            if dist > 0:
                                arcos[(origen, destino)] = dist
                        except (ValueError, TypeError):
                            pass
            # También incluir distancias_manuales
            for (o, d), dist in getattr(self, 'distancias_manuales', {}).items():
                if dist > 0:
                    arcos[(o, d)] = dist
            return arcos
        
        # ═══════════════════════════════════════════════════════════════
        # MODO AUTOMÁTICO: Calcular desde coordenadas
        # ═══════════════════════════════════════════════════════════════
        
        # Obtener nodos con coordenadas
        nodos = {}
        for fila in range(self.grid_nodos.GetNumberRows()):
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            try:
                lat = float(self.grid_nodos.GetCellValue(fila, 3))
                lon = float(self.grid_nodos.GetCellValue(fila, 4))
                nodos[nodo_id] = {'tipo': tipo, 'lat': lat, 'lon': lon}
            except (ValueError, TypeError):
                continue
        
        # Verificar tipo de ruta seleccionado
        tipo_ruta = self._get_tipo_ruta_seleccionado() if hasattr(self, '_get_tipo_ruta_seleccionado') else None
        
        # Iterar sobre checkboxes marcados
        for (origen, destino), chk in self.checkboxes_conectividad.items():
            if chk and chk.GetValue():
                if origen in nodos and destino in nodos:
                    try:
                        lat1, lon1 = nodos[origen]['lat'], nodos[origen]['lon']
                        lat2, lon2 = nodos[destino]['lat'], nodos[destino]['lon']
                        
                        if tipo_ruta == 'rapida':
                            # Ruta más rápida (OSRM - optimiza tiempo)
                            dist = self._calcular_distancia_osrm(lat1, lon1, lat2, lon2)
                            if dist is None:
                                dist = self.servicio_geo.calcular_distancia_haversine(lat1, lon1, lat2, lon2)
                                print(f"   ⚠️ OSRM falló para {origen}→{destino}, usando haversine: {dist:.2f} km")
                        elif tipo_ruta == 'corta':
                            # Ruta más corta (GraphHopper - optimiza distancia)
                            dist = self._calcular_distancia_graphhopper(lat1, lon1, lat2, lon2)
                            if dist is None:
                                dist = self.servicio_geo.calcular_distancia_haversine(lat1, lon1, lat2, lon2)
                                print(f"   ⚠️ GraphHopper falló para {origen}→{destino}, usando haversine: {dist:.2f} km")
                        else:
                            # Usar haversine (línea recta geodésica)
                            dist = self.servicio_geo.calcular_distancia_haversine(lat1, lon1, lat2, lon2)
                        
                        arcos[(origen, destino)] = dist
                    except Exception as e:
                        print(f"Error calculando distancia {origen}→{destino}: {e}")
        
        return arcos
    
    def _calcular_distancia_osrm(self, lat1, lon1, lat2, lon2):
        """
        Calcula distancia por RUTA MÁS RÁPIDA usando OSRM.
        OSRM optimiza por TIEMPO de viaje (considera velocidades por tipo de vía).
        """
        try:
            import urllib.request
            import json
            
            # API pública de OSRM (gratuita, sin API key)
            url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=false"
            
            # Timeout de 5 segundos
            with urllib.request.urlopen(url, timeout=5) as response:
                data = json.loads(response.read().decode())
                
                if data.get('code') == 'Ok' and data.get('routes'):
                    dist_metros = data['routes'][0]['distance']
                    tiempo_seg = data['routes'][0]['duration']
                    dist_km = dist_metros / 1000.0
                    tiempo_min = tiempo_seg / 60.0
                    print(f"   🚗 OSRM (rápida): {dist_km:.2f} km, {tiempo_min:.1f} min")
                    return dist_km
                else:
                    print(f"   ⚠️ OSRM no encontró ruta: {data.get('code')}")
                    return None
                    
        except Exception as e:
            print(f"   ⚠️ Error OSRM: {e}")
            return None
    
    def _calcular_distancia_graphhopper(self, lat1, lon1, lat2, lon2):
        """
        Calcula distancia por RUTA MÁS CORTA usando GraphHopper.
        GraphHopper con weighting=shortest optimiza por DISTANCIA en km.
        """
        try:
            import urllib.request
            import json
            
            # API pública de GraphHopper (gratuita para uso limitado)
            # Nota: Para uso intensivo se requiere API key
            url = (f"https://graphhopper.com/api/1/route?"
                   f"point={lat1},{lon1}&point={lat2},{lon2}"
                   f"&vehicle=car&weighting=shortest&calc_points=false"
                   f"&key=")  # API key vacía para demo público
            
            # Timeout de 5 segundos
            with urllib.request.urlopen(url, timeout=5) as response:
                data = json.loads(response.read().decode())
                
                if 'paths' in data and len(data['paths']) > 0:
                    dist_metros = data['paths'][0]['distance']
                    dist_km = dist_metros / 1000.0
                    print(f"   📏 GraphHopper (corta): {dist_km:.2f} km")
                    return dist_km
                else:
                    # Fallback: usar OSRM si GraphHopper falla
                    print(f"   ⚠️ GraphHopper no disponible, intentando OSRM...")
                    return self._calcular_distancia_osrm(lat1, lon1, lat2, lon2)
                    
        except Exception as e:
            print(f"   ⚠️ Error GraphHopper: {e}, intentando OSRM...")
            # Fallback a OSRM si GraphHopper falla
            return self._calcular_distancia_osrm(lat1, lon1, lat2, lon2)
    
    def _crear_panel_familias(self, parent):
        """Crea el panel de configuración de familias con matriz Origen × Tamaño"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Instrucciones
        info = wx.StaticText(panel, 
                            label="Define la demanda de evacuación por tamaño de familia y zona de origen.\n"
                                  "Formato: Filas = Orígenes (A1, A2, ...), Columnas = Tamaños (h=1, 2, 3, ...)")
        sizer.Add(info, 0, wx.ALL, 10)
        
        # ═══════════════════════════════════════════════════════════════════
        # 🚀 PARCHE ESCALA: panel de escalado de población al inicio
        # ─────────────────────────────────────────────────────────────────
        # Permite trabajar con un % de la población real como caso nominal.
        # Σπ se RECALIBRA al nuevo D_nominal (no se escala proporcionalmente).
        # El usuario elige distribución Uniforme o Proporcional.
        # ═══════════════════════════════════════════════════════════════════
        sizer_escala = wx.StaticBoxSizer(
            wx.HORIZONTAL, panel,
            "🔬 Escalado de población (toma un % de la realidad como caso nominal)"
        )
        
        # Campo de porcentaje
        sizer_escala.Add(
            wx.StaticText(panel, label="Factor (%):"),
            0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 5
        )
        self.txt_factor_escala = wx.TextCtrl(panel, value="100", size=(60, -1))
        self.txt_factor_escala.SetToolTip(
            "100% = caso real completo. 10% = trabajar con la décima parte como caso nominal."
        )
        sizer_escala.Add(self.txt_factor_escala, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)
        
        # Radio: distribución de π
        sizer_escala.Add(
            wx.StaticText(panel, label="Distribución de π:"),
            0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5
        )
        self.radio_pi_uniforme = wx.RadioButton(panel, label="Uniforme", style=wx.RB_GROUP)
        self.radio_pi_proporcional = wx.RadioButton(panel, label="Proporcional")
        self.radio_pi_proporcional.SetValue(True)  # default
        self.radio_pi_uniforme.SetToolTip(
            "Cada refugio recibe Σπ/|F| (intercambiables, simple)"
        )
        self.radio_pi_proporcional.SetToolTip(
            "Cada refugio mantiene su proporción del total (preserva geografía real)"
        )
        sizer_escala.Add(self.radio_pi_uniforme, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_escala.Add(self.radio_pi_proporcional, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)
        
        # Botones
        btn_aplicar_escala = wx.Button(panel, label="Aplicar escala", size=(110, -1))
        btn_aplicar_escala.SetBackgroundColour(wx.Colour(220, 240, 220))
        btn_aplicar_escala.Bind(wx.EVT_BUTTON, self.on_aplicar_escala_poblacion)
        sizer_escala.Add(btn_aplicar_escala, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        
        btn_restaurar_escala = wx.Button(panel, label="Restaurar 100%", size=(110, -1))
        btn_restaurar_escala.Bind(wx.EVT_BUTTON, self.on_restaurar_escala_poblacion)
        sizer_escala.Add(btn_restaurar_escala, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        
        # 🔧 FIX ROBUSTO: botón Sincronizar — fuerza coherencia P=Σπ=Cap.Flujo
        # según los valores ACTUALES del grid_familias (sin tocar familias).
        btn_sincronizar = wx.Button(panel, label="🔄 Sincronizar todo", size=(140, -1))
        btn_sincronizar.SetBackgroundColour(wx.Colour(255, 240, 200))
        btn_sincronizar.SetToolTip(
            "Recalcula P desde grid_familias actual y fuerza:\n"
            "  Σπ = D_nominal_actual\n"
            "  Cap.Flujo (todos los nodos) = D_nominal_actual\n"
            "  lbl_P = D_nominal_actual\n"
            "Útil para corregir inconsistencias detectadas."
        )
        btn_sincronizar.Bind(wx.EVT_BUTTON, self.on_sincronizar_todo)
        sizer_escala.Add(btn_sincronizar, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        
        sizer.Add(sizer_escala, 0, wx.ALL | wx.EXPAND, 10)
        
        # Etiqueta de estado de escala (verde cuando 100%, rojo cuando hay escala)
        self.lbl_estado_escala = wx.StaticText(panel, label="")
        self.lbl_estado_escala.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, 
                                                wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        self._refrescar_lbl_estado_escala()
        sizer.Add(self.lbl_estado_escala, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 15)
        # ─── FIN PARCHE ESCALA ───
        
        # Control de tamaño máximo de familia
        sizer_control = wx.BoxSizer(wx.HORIZONTAL)
        label_h_max = wx.StaticText(panel, label="Tamaño máximo de familia (h):")
        self.spin_h_max = wx.SpinCtrl(panel, value="5", min=1, max=20)
        self.spin_h_max.Bind(wx.EVT_SPINCTRL, self.on_cambiar_h_max)
        sizer_control.Add(label_h_max, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_control.Add(self.spin_h_max, 0)
        sizer.Add(sizer_control, 0, wx.ALL, 10)
        
        # Tabla de familias (matriz)
        sizer_tabla = wx.StaticBoxSizer(wx.VERTICAL, panel, "Familias: Cantidad por (Origen, Tamaño)")
        
        self.grid_familias = wx.grid.Grid(panel)
        # 🆕 Sincronización inmediata al editar nº de familias por origen/h
        self.grid_familias.Bind(wx.grid.EVT_GRID_CELL_CHANGED,
                                self._on_celda_entrada_cambiada)
        
        # Inicializar con h_max=5 y nodos de la pestaña 1
        self._actualizar_grid_familias()
        
        sizer_tabla.Add(self.grid_familias, 1, wx.EXPAND | wx.ALL, 5)
        
        # Botón actualizar
        btn_actualizar = wx.Button(panel, label="🔄 Actualizar desde Red")
        btn_actualizar.Bind(wx.EVT_BUTTON, lambda e: self._actualizar_grid_familias())
        btn_actualizar.SetToolTip("Actualiza orígenes desde la pestaña Red A→R→F")
        sizer_tabla.Add(btn_actualizar, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        
        sizer.Add(sizer_tabla, 1, wx.ALL | wx.EXPAND, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🚀 PARCHE ESCALA: helpers para aplicar/restaurar escala de población
    # ═══════════════════════════════════════════════════════════════════════
    def _refrescar_lbl_estado_escala(self):
        """Actualiza el texto del estado de escala (verde si 100%, rojo si <100%)."""
        if not hasattr(self, 'lbl_estado_escala'):
            return
        factor_actual = getattr(self, '_factor_escala_aplicado', 1.0)
        if factor_actual >= 1.0 - 1e-9:
            self.lbl_estado_escala.SetLabel("✅ MODO REAL (100%): trabajando con la población completa")
            self.lbl_estado_escala.SetForegroundColour(wx.Colour(0, 100, 0))
        else:
            D_esc = getattr(self, '_D_nominal_escalado', None)
            sumpi = getattr(self, '_sum_pi_escalado', None)
            txt = (f"⚠️ MODO ESCALA: {factor_actual*100:.1f}% — "
                   f"resultados representan {factor_actual*100:.1f}% de la población real.")
            if D_esc is not None and sumpi is not None:
                txt += f"  (D_nom escalado={D_esc:,}, Σπ recalibrado={sumpi:,})"
            self.lbl_estado_escala.SetLabel(txt)
            self.lbl_estado_escala.SetForegroundColour(wx.Colour(180, 0, 0))
        try:
            self.lbl_estado_escala.GetParent().Layout()
        except Exception:
            pass
    
    def _capturar_originales_para_escala(self):
        """Cachea la matriz de familias y los π originales (solo la primera vez)."""
        # Familias originales
        if not hasattr(self, '_familias_originales') or self._familias_originales is None:
            self._familias_originales = {}
            try:
                for fila in range(self.grid_familias.GetNumberRows()):
                    origen = self.grid_familias.GetRowLabelValue(fila)
                    for col in range(self.grid_familias.GetNumberCols()):
                        h = col + 1
                        try:
                            val = int(self.grid_familias.GetCellValue(fila, col) or '0')
                        except (ValueError, TypeError):
                            val = 0
                        self._familias_originales[(origen, h)] = val
            except Exception as e:
                print(f"   ⚠️ No se pudo cachear familias originales: {e}")
        
        # π originales
        if not hasattr(self, '_pi_originales') or self._pi_originales is None:
            self._pi_originales = {}
            try:
                for fila in range(self.grid_capacidades.GetNumberRows()):
                    refugio = self.grid_capacidades.GetCellValue(fila, 0)
                    try:
                        pi = int(self.grid_capacidades.GetCellValue(fila, 1) or '0')
                    except (ValueError, TypeError):
                        pi = 0
                    self._pi_originales[refugio] = pi
            except Exception as e:
                print(f"   ⚠️ No se pudo cachear π originales: {e}")
        
        # ─── Capacidades de flujo (col 3) y costos (col 2) del grid_nodos_cap ───
        # cap_flujo: dimensionada a P → SE ESCALA
        # costos:    se cachean para restauración pero AL APLICAR ESCALA se ponen a 0
        #            (el usuario los pone a mano sobre el caso escalado)
        if (not hasattr(self, '_grid_nodos_cap_originales')
                or self._grid_nodos_cap_originales is None):
            self._grid_nodos_cap_originales = {}
            try:
                for fila in range(self.grid_nodos_cap.GetNumberRows()):
                    nodo = self.grid_nodos_cap.GetCellValue(fila, 0)
                    tipo = self.grid_nodos_cap.GetCellValue(fila, 1)
                    costo_str = self.grid_nodos_cap.GetCellValue(fila, 2)
                    cap_str = self.grid_nodos_cap.GetCellValue(fila, 3)
                    try:
                        cap = int(cap_str or '0')
                    except (ValueError, TypeError):
                        cap = 0
                    self._grid_nodos_cap_originales[nodo] = {
                        'tipo': tipo,
                        'costo_str': costo_str,  # str: "0", "—", o número manual
                        'cap_flujo': cap,
                    }
            except Exception as e:
                print(f"   ⚠️ No se pudo cachear grid_nodos_cap original: {e}")
    
    def on_aplicar_escala_poblacion(self, event):
        """
        Aplica el factor de escala a la matriz de familias y RECALIBRA Σπ
        para que iguale el nuevo D_nominal escalado.
        """
        # Forzar confirmación de ediciones pendientes
        for grid_attr in ('grid_familias', 'grid_capacidades'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        
        # Leer factor
        try:
            factor = float(self.txt_factor_escala.GetValue()) / 100.0
        except (ValueError, TypeError):
            wx.MessageBox("Factor de escala inválido. Use un número entre 0 y 100.",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        if factor <= 0 or factor > 1.0:
            wx.MessageBox(
                f"Factor {factor*100:.1f}% fuera de rango. Use 0 < factor ≤ 100.",
                "Error", wx.OK | wx.ICON_ERROR
            )
            return
        
        # 🔧 FIX ROBUSTO: Detectar caché sospechosa ANTES de aplicar.
        # Si la caché de familias originales NO coincide con lo que muestra
        # el grid Y no estamos en estado escalado activo, asumimos que el
        # usuario manipuló el grid y necesitamos refrescar la caché.
        try:
            factor_actual = getattr(self, '_factor_escala_aplicado', 1.0)
            esta_en_modo_real = (factor_actual >= 1.0 - 1e-9)
            
            if esta_en_modo_real and hasattr(self, '_familias_originales') \
                    and self._familias_originales:
                # Comparar caché con grid. Si no coinciden → recachear.
                P_cache = sum(h * v for (_, h), v in self._familias_originales.items())
                P_grid_actual = 0
                for fila in range(self.grid_familias.GetNumberRows()):
                    for col in range(self.grid_familias.GetNumberCols()):
                        h = col + 1
                        try:
                            c = int(self.grid_familias.GetCellValue(fila, col) or '0')
                            P_grid_actual += h * c
                        except (ValueError, TypeError):
                            pass
                
                if P_cache != P_grid_actual:
                    print(f"\n⚠️ Caché sospechosa: P_cache={P_cache:,}, P_grid={P_grid_actual:,}")
                    print(f"   Refrescando caché desde grid actual...")
                    self._familias_originales = None
                    self._pi_originales = None
                    self._grid_nodos_cap_originales = None
        except Exception as e:
            print(f"   ⚠️ Detección de caché sospechosa falló (no crítico): {e}")
        
        # Cachear originales si aún no se hizo
        self._capturar_originales_para_escala()
        
        if not self._familias_originales:
            wx.MessageBox(
                "No hay matriz de familias para escalar.\n"
                "Defina familias primero en la pestaña Familias.",
                "Aviso", wx.OK | wx.ICON_INFORMATION
            )
            return
        
        # 🔧 FIX: NO bloquear si falta π. Si el grid de refugios está vacío
        # (todavía no se ha popularizado desde la red), simplemente saltamos
        # la recalibración de π. Lo mismo con grid_nodos_cap.
        # El usuario podrá refrescar π más tarde con "Sincronizar todo".
        tiene_pi = bool(self._pi_originales)
        tiene_nodos_cap = bool(self._grid_nodos_cap_originales)
        
        if not tiene_pi:
            print("   ℹ️ Grid de refugios π vacío — se escala solo familias y D_nominal")
        if not tiene_nodos_cap:
            print("   ℹ️ Grid de nodos/cap vacío — no se escalan Cap.Flujo ni costos")
        
        # ─── 1) Escalar matriz de familias ───
        familias_escaladas = {}
        for (origen, h), val_orig in self._familias_originales.items():
            val_escalado = int(round(val_orig * factor))
            familias_escaladas[(origen, h)] = val_escalado
        
        # Calcular nuevo D_nominal escalado
        D_nominal_escalado = sum(h * v for (_, h), v in familias_escaladas.items())
        
        # ─── 2) Recalibrar Σπ = D_nominal_escalado (SOLO si hay refugios) ───
        pi_nuevos = {}
        modo_dist = "N/A (sin refugios)"
        sum_pi_nuevo = 0
        
        if tiene_pi:
            refugios = list(self._pi_originales.keys())
            n_F = len(refugios)
            
            usar_proporcional = self.radio_pi_proporcional.GetValue()
            sum_pi_orig = sum(self._pi_originales.values())
            
            if usar_proporcional and sum_pi_orig > 0:
                # Distribución PROPORCIONAL: cada refugio mantiene su proporción
                #   π_f' = (π_f_orig / Σπ_orig) × D_nominal_escalado
                asignado = 0
                for f in refugios[:-1]:
                    prop = self._pi_originales[f] / sum_pi_orig
                    pi_nuevos[f] = int(round(prop * D_nominal_escalado))
                    asignado += pi_nuevos[f]
                # Último refugio absorbe el residuo de redondeo
                pi_nuevos[refugios[-1]] = max(0, D_nominal_escalado - asignado)
                modo_dist = "PROPORCIONAL"
            else:
                # Distribución UNIFORME: Σπ/|F| con redondeo final
                cuota = D_nominal_escalado // n_F
                residuo = D_nominal_escalado - cuota * n_F
                for i, f in enumerate(refugios):
                    pi_nuevos[f] = cuota + (1 if i < residuo else 0)
                modo_dist = "UNIFORME"
            
            sum_pi_nuevo = sum(pi_nuevos.values())
        
        # ─── 3) Escribir en grids ───
        # Familias
        try:
            for fila in range(self.grid_familias.GetNumberRows()):
                origen = self.grid_familias.GetRowLabelValue(fila)
                for col in range(self.grid_familias.GetNumberCols()):
                    h = col + 1
                    if (origen, h) in familias_escaladas:
                        v = familias_escaladas[(origen, h)]
                        self.grid_familias.SetCellValue(fila, col, str(v))
        except Exception as e:
            wx.MessageBox(f"Error escribiendo grid de familias: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # π refugios (solo si hay)
        if tiene_pi and pi_nuevos:
            try:
                for fila in range(self.grid_capacidades.GetNumberRows()):
                    refugio = self.grid_capacidades.GetCellValue(fila, 0)
                    if refugio in pi_nuevos:
                        self.grid_capacidades.SetCellValue(fila, 1, str(pi_nuevos[refugio]))
            except Exception as e:
                wx.MessageBox(f"Error escribiendo grid de π: {e}",
                             "Error", wx.OK | wx.ICON_ERROR)
                return
        
        # ─── grid_nodos_cap: capacidades de flujo + costos a 0 ───
        # 🔧 FIX ROBUSTO: Usar D_nominal_escalado DIRECTAMENTE como cap.flujo.
        # 
        # Razón: usar `cap_orig × factor` requería caché coherente de cap.flujo,
        # que se podía contaminar entre aplicaciones consecutivas (causa del bug
        # donde Cap.Flujo=5128 con P=51).
        # 
        # Ahora: cap.flujo = D_nominal_escalado para TODOS los nodos (igual que
        # ─── grid_nodos_cap: capacidades de flujo + costos (SOLO si grid no vacío) ───
        capacidades_escaladas_log = []
        if tiene_nodos_cap and self.grid_nodos_cap.GetNumberRows() > 0:
            try:
                for fila in range(self.grid_nodos_cap.GetNumberRows()):
                    nodo = self.grid_nodos_cap.GetCellValue(fila, 0)
                    tipo = self.grid_nodos_cap.GetCellValue(fila, 1)  # "α (salida)", etc.
                    
                    # Capacidad de flujo: D_nominal_escalado para todos
                    cap_nueva = max(1, int(D_nominal_escalado))
                    self.grid_nodos_cap.SetCellValue(fila, 3, str(cap_nueva))
                    capacidades_escaladas_log.append((nodo, tipo, cap_nueva))
                    
                    # Costo: A queda con "—", R y F se ponen a "0"
                    if 'salida' in tipo or tipo.startswith('α'):
                        # Nodo de tipo A — sin costo (read-only "—")
                        self.grid_nodos_cap.SetCellValue(fila, 2, "—")
                        self.grid_nodos_cap.SetReadOnly(fila, 2)
                    else:
                        # R o F — resetear a 0 para que usuario lo ponga a mano
                        self.grid_nodos_cap.SetCellValue(fila, 2, "0")
            except Exception as e:
                wx.MessageBox(
                    f"Error escribiendo capacidades de flujo: {e}",
                    "Error", wx.OK | wx.ICON_ERROR
                )
                return
        
        # Actualizar etiqueta P (SIEMPRE coherente con D_nominal_escalado)
        try:
            if hasattr(self, 'lbl_P_valor'):
                self.lbl_P_valor.SetLabel(str(D_nominal_escalado))
        except Exception:
            pass
        
        # ─── 4) VALIDACIÓN DE COHERENCIA POST-APLICACIÓN ───
        # Verifica que las 4 entidades (P, familias, π, cap.flujo) estén alineadas.
        # Si detecta inconsistencia, avisa al usuario.
        inconsistencias = []
        try:
            # P real desde grid_familias actual
            P_grid = 0
            for fila in range(self.grid_familias.GetNumberRows()):
                for col in range(self.grid_familias.GetNumberCols()):
                    h = col + 1
                    try:
                        c = int(self.grid_familias.GetCellValue(fila, col) or '0')
                        P_grid += h * c
                    except (ValueError, TypeError):
                        pass
            if P_grid != D_nominal_escalado:
                inconsistencias.append(
                    f"P_grid_familias={P_grid:,} ≠ D_nominal_escalado={D_nominal_escalado:,}"
                )
            
            # Σπ desde grid_capacidades actual (SOLO si tiene_pi)
            if tiene_pi:
                sum_pi_grid = 0
                for fila in range(self.grid_capacidades.GetNumberRows()):
                    try:
                        p = int(self.grid_capacidades.GetCellValue(fila, 1) or '0')
                        sum_pi_grid += p
                    except (ValueError, TypeError):
                        pass
                if sum_pi_grid != D_nominal_escalado:
                    inconsistencias.append(
                        f"Σπ_grid={sum_pi_grid:,} ≠ D_nominal_escalado={D_nominal_escalado:,}"
                    )
            
            # Cap.flujo desde grid_nodos_cap actual (SOLO si tiene_nodos_cap)
            if tiene_nodos_cap:
                caps_grid = []
                for fila in range(self.grid_nodos_cap.GetNumberRows()):
                    try:
                        c = int(self.grid_nodos_cap.GetCellValue(fila, 3) or '0')
                        caps_grid.append(c)
                    except (ValueError, TypeError):
                        pass
                if caps_grid and (max(caps_grid) != D_nominal_escalado or min(caps_grid) != D_nominal_escalado):
                    inconsistencias.append(
                        f"Cap.Flujo={min(caps_grid):,}-{max(caps_grid):,} ≠ {D_nominal_escalado:,}"
                    )
        except Exception as e:
            print(f"   ⚠️ Validación post-aplicación falló: {e}")
        
        if inconsistencias:
            print(f"\n⚠️ INCONSISTENCIAS DETECTADAS POST-APLICACIÓN:")
            for inc in inconsistencias:
                print(f"   • {inc}")
            wx.MessageBox(
                f"⚠️ Detectadas inconsistencias post-aplicación:\n\n" +
                "\n".join(f"• {i}" for i in inconsistencias) +
                "\n\nEl modelo PI^D puede dar INFEASIBLE.\n"
                "Recomendado: pulsar 'Restaurar 100%' y volver a aplicar la escala "
                "una sola vez sin tocar otros botones.",
                "Inconsistencia detectada", wx.OK | wx.ICON_WARNING
            )
        else:
            print(f"\n✅ Post-aplicación COHERENTE: P=Σπ=Cap.Flujo={D_nominal_escalado:,}")
        
        # ─── 4) Guardar estado de escala ───
        self._factor_escala_aplicado = factor
        self._D_nominal_escalado = D_nominal_escalado
        self._sum_pi_escalado = sum_pi_nuevo
        self._distribucion_pi = modo_dist
        
        # Refrescar etiqueta de estado
        self._refrescar_lbl_estado_escala()
        
        # Confirmación al usuario (adaptativo según qué se aplicó)
        msg = f"✅ ESCALA APLICADA: {factor*100:.1f}%\n\n"
        msg += f"D_nominal escalado:   {D_nominal_escalado:,} personas\n"
        msg += f"P (lbl):              {D_nominal_escalado:,}\n"
        
        if tiene_pi:
            msg += f"Σπ recalibrado:       {sum_pi_nuevo:,} personas\n"
            msg += f"Distribución π:       {modo_dist}\n"
        else:
            msg += f"Σπ:                   (sin recalibrar — grid de refugios vacío)\n"
        
        if tiene_nodos_cap:
            msg += f"Cap. flujo α/β/γ:     escaladas a P escalado\n"
            msg += f"Costos R/F:           reseteados a 0 (póngalos a mano)\n"
        else:
            msg += f"Cap. flujo / costos:  (sin tocar — grid de costos vacío)\n"
        
        if tiene_pi and pi_nuevos:
            msg += f"\nRefugios resultantes:\n"
            for f, p in pi_nuevos.items():
                pct = (p / sum_pi_nuevo * 100) if sum_pi_nuevo > 0 else 0
                msg += f"   • {f}: π = {p:,} ({pct:.1f}%)\n"
        
        msg += (
            f"\nA partir de este momento, el metamodelo opera con esta escala.\n"
        )
        if tiene_nodos_cap:
            msg += (
                f"\n⚠️ RECUERDE poner manualmente los costos de R y F en la pestaña\n"
                f"   'Costos y Capacidades' antes de resolver.\n"
            )
        if not tiene_pi or not tiene_nodos_cap:
            msg += (
                f"\nℹ️ Algunos grids estaban vacíos al aplicar escala. Cuando los\n"
                f"   pueble (Actualizar π / Cap.Flujo desde Red), pulse el botón\n"
                f"   '🔄 Sincronizar todo' para coherencia completa.\n"
            )
        msg += f"\nPara volver al caso real (100%), use 'Restaurar 100%'."
        wx.MessageBox(msg, "Escala aplicada", wx.OK | wx.ICON_INFORMATION)
        
        print(f"\n{'═'*70}")
        print(f"🔬 ESCALA DE POBLACIÓN APLICADA")
        print(f"{'═'*70}")
        print(f"   Factor:                {factor*100:.1f}%")
        print(f"   D_nominal escalado:    {D_nominal_escalado:,}")
        print(f"   Σπ recalibrado:        {sum_pi_nuevo:,}")
        print(f"   Distribución π:        {modo_dist}")
        print(f"{'═'*70}\n")
    
    def on_restaurar_escala_poblacion(self, event):
        """Restaura los valores ORIGINALES de familias y π."""
        if not hasattr(self, '_familias_originales') or not self._familias_originales:
            wx.MessageBox(
                "No hay valores originales cacheados — la escala nunca se aplicó.",
                "Aviso", wx.OK | wx.ICON_INFORMATION
            )
            return
        
        # Restaurar familias
        try:
            for fila in range(self.grid_familias.GetNumberRows()):
                origen = self.grid_familias.GetRowLabelValue(fila)
                for col in range(self.grid_familias.GetNumberCols()):
                    h = col + 1
                    if (origen, h) in self._familias_originales:
                        v = self._familias_originales[(origen, h)]
                        self.grid_familias.SetCellValue(fila, col, str(v))
        except Exception as e:
            wx.MessageBox(f"Error restaurando familias: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Restaurar π
        try:
            for fila in range(self.grid_capacidades.GetNumberRows()):
                refugio = self.grid_capacidades.GetCellValue(fila, 0)
                if refugio in self._pi_originales:
                    v = self._pi_originales[refugio]
                    self.grid_capacidades.SetCellValue(fila, 1, str(v))
        except Exception as e:
            wx.MessageBox(f"Error restaurando π: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # ─── Restaurar grid_nodos_cap (cap. flujo + costos) ───
        try:
            if (hasattr(self, '_grid_nodos_cap_originales')
                    and self._grid_nodos_cap_originales):
                for fila in range(self.grid_nodos_cap.GetNumberRows()):
                    nodo = self.grid_nodos_cap.GetCellValue(fila, 0)
                    if nodo in self._grid_nodos_cap_originales:
                        orig = self._grid_nodos_cap_originales[nodo]
                        # Costo (col 2): restaurar el str original
                        # Si era "—" sigue read-only; si era costo manual, restituir
                        costo_orig = orig.get('costo_str', '0')
                        if costo_orig == '—':
                            self.grid_nodos_cap.SetReadOnly(fila, 2)
                        self.grid_nodos_cap.SetCellValue(fila, 2, costo_orig)
                        # Cap. flujo (col 3)
                        self.grid_nodos_cap.SetCellValue(fila, 3, str(orig.get('cap_flujo', 0)))
        except Exception as e:
            wx.MessageBox(f"Error restaurando grid_nodos_cap: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Restaurar etiqueta P al valor original
        try:
            if hasattr(self, 'lbl_P_valor') and hasattr(self, '_familias_originales'):
                P_orig = sum(h * v for (_, h), v in self._familias_originales.items())
                self.lbl_P_valor.SetLabel(str(P_orig))
        except Exception:
            pass
        
        # Actualizar campo y estado
        self.txt_factor_escala.SetValue("100")
        self._factor_escala_aplicado = 1.0
        self._D_nominal_escalado = None
        self._sum_pi_escalado = None
        
        # Limpiar caché para que próxima aplicación recapture
        self._familias_originales = None
        self._pi_originales = None
        self._grid_nodos_cap_originales = None
        
        self._refrescar_lbl_estado_escala()
        
        wx.MessageBox(
            "✅ Restaurado al 100% (caso real).\n\n"
            "Familias, π, capacidades de flujo y costos recuperados\n"
            "a sus valores originales.",
            "Restaurado", wx.OK | wx.ICON_INFORMATION
        )
        print(f"\n🔬 ESCALA RESTAURADA AL 100% (caso real)\n")
    
    def on_sincronizar_todo(self, event):
        """
        🔧 FIX ROBUSTO: Sincroniza P, π y Cap.Flujo según los valores ACTUALES
        del grid_familias.
        
        Útil cuando se detectan inconsistencias o el usuario manipuló grids
        manualmente y quiere forzar coherencia.
        
        Operación:
        1. P_actual = Σ h × familias en grid_familias (lo que SÍ está)
        2. Σπ_grid = se recalibra a P_actual (proporcional o uniforme según radio)
        3. Cap.Flujo de TODOS los nodos = P_actual
        4. lbl_P_valor = P_actual
        5. Costos R/F se mantienen (no se tocan)
        
        NO modifica grid_familias — esa es la fuente de verdad.
        NO actualiza el factor_escala_aplicado — solo sincroniza.
        """
        # Forzar confirmación de ediciones pendientes en grids
        for grid_attr in ('grid_familias', 'grid_capacidades', 'grid_nodos_cap'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        
        # 1) P_actual = lo que dice el grid_familias HOY
        P_actual = 0
        try:
            for fila in range(self.grid_familias.GetNumberRows()):
                for col in range(self.grid_familias.GetNumberCols()):
                    h = col + 1
                    try:
                        c = int(self.grid_familias.GetCellValue(fila, col) or '0')
                        P_actual += h * c
                    except (ValueError, TypeError):
                        pass
        except Exception as e:
            wx.MessageBox(f"Error leyendo familias: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        if P_actual <= 0:
            wx.MessageBox(
                "P_actual = 0 — no hay familias en el grid.\n"
                "Defina familias antes de sincronizar.",
                "Aviso", wx.OK | wx.ICON_INFORMATION
            )
            return
        
        # 2) Recalibrar Σπ
        try:
            refugios_grid = []
            pi_actuales = {}
            for fila in range(self.grid_capacidades.GetNumberRows()):
                ref = self.grid_capacidades.GetCellValue(fila, 0)
                refugios_grid.append(ref)
                try:
                    pi_actuales[ref] = int(self.grid_capacidades.GetCellValue(fila, 1) or '0')
                except (ValueError, TypeError):
                    pi_actuales[ref] = 0
            
            n_F = len(refugios_grid)
            if n_F == 0:
                wx.MessageBox("No hay refugios definidos.",
                             "Aviso", wx.OK | wx.ICON_WARNING)
                return
            
            usar_proporcional = self.radio_pi_proporcional.GetValue()
            sum_pi_actuales = sum(pi_actuales.values())
            pi_nuevos = {}
            
            if usar_proporcional and sum_pi_actuales > 0:
                # Proporcional respecto a los π actualmente en grid
                asignado = 0
                for f in refugios_grid[:-1]:
                    prop = pi_actuales[f] / sum_pi_actuales
                    pi_nuevos[f] = int(round(prop * P_actual))
                    asignado += pi_nuevos[f]
                pi_nuevos[refugios_grid[-1]] = max(0, P_actual - asignado)
                modo_dist = "PROPORCIONAL"
            else:
                cuota = P_actual // n_F
                residuo = P_actual - cuota * n_F
                for i, f in enumerate(refugios_grid):
                    pi_nuevos[f] = cuota + (1 if i < residuo else 0)
                modo_dist = "UNIFORME"
            
            # Escribir π
            for fila in range(self.grid_capacidades.GetNumberRows()):
                ref = self.grid_capacidades.GetCellValue(fila, 0)
                if ref in pi_nuevos:
                    self.grid_capacidades.SetCellValue(fila, 1, str(pi_nuevos[ref]))
        except Exception as e:
            wx.MessageBox(f"Error sincronizando π: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # 3) Cap.Flujo = P_actual en TODOS los nodos
        try:
            for fila in range(self.grid_nodos_cap.GetNumberRows()):
                self.grid_nodos_cap.SetCellValue(fila, 3, str(P_actual))
        except Exception as e:
            wx.MessageBox(f"Error sincronizando Cap.Flujo: {e}",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # 4) Etiqueta P
        try:
            if hasattr(self, 'lbl_P_valor'):
                self.lbl_P_valor.SetLabel(str(P_actual))
        except Exception:
            pass
        
        sum_pi_nuevo = sum(pi_nuevos.values())
        
        msg = (
            f"🔄 SINCRONIZACIÓN APLICADA\n\n"
            f"P_actual (desde familias): {P_actual:,}\n"
            f"Σπ recalibrado:            {sum_pi_nuevo:,}  ({modo_dist})\n"
            f"Cap.Flujo (todos):         {P_actual:,}\n\n"
            f"Costos R/F NO se modificaron.\n"
            f"Familias NO se modificaron (son la fuente de verdad)."
        )
        wx.MessageBox(msg, "Sincronizado", wx.OK | wx.ICON_INFORMATION)
        print(f"\n🔄 Sincronización: P=Σπ=Cap.Flujo={P_actual:,}\n")
    # ═══════════════════════════════════════════════════════════════════════
    # FIN PARCHE ESCALA
    # ═══════════════════════════════════════════════════════════════════════
    
    def on_cambiar_h_max(self, event):
        """Actualiza la tabla cuando cambia h_max"""
        self._actualizar_grid_familias()
    
    def _actualizar_grid_familias(self):
        """Actualiza la tabla de familias con la matriz Origen × Tamaño"""
        # Obtener h_max
        if not hasattr(self, 'spin_h_max'):
            h_max = 5  # Default
        else:
            h_max = self.spin_h_max.GetValue()
        
        # Obtener orígenes desde la tabla de nodos
        origenes = []
        for fila in range(self.grid_nodos.GetNumberRows()):
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            if tipo == 'A':
                nodo_id = self.grid_nodos.GetCellValue(fila, 0)
                origenes.append(nodo_id)
        
        if not origenes:
            origenes = ['A1', 'A2']  # Default
        
        # Guardar datos actuales si existen
        datos_antiguos = {}
        if self.grid_familias.GetNumberRows() > 0:
            for fila in range(self.grid_familias.GetNumberRows()):
                origen = self.grid_familias.GetRowLabelValue(fila)
                for col in range(self.grid_familias.GetNumberCols()):
                    h = col + 1
                    try:
                        valor = int(self.grid_familias.GetCellValue(fila, col))
                        if valor > 0:
                            datos_antiguos[(origen, h)] = valor
                    except:
                        pass
        
        # Detectar si es la primera vez (grid vacío sin crear)
        primera_vez = (self.grid_familias.GetNumberRows() == 0 and 
                      self.grid_familias.GetNumberCols() == 0)
        
        if primera_vez:
            # Primera vez: crear grid
            self.grid_familias.CreateGrid(len(origenes), h_max)
        else:
            # Ya existe: ajustar tamaño
            # Ajustar filas
            filas_actuales = self.grid_familias.GetNumberRows()
            if filas_actuales < len(origenes):
                self.grid_familias.AppendRows(len(origenes) - filas_actuales)
            elif filas_actuales > len(origenes):
                self.grid_familias.DeleteRows(len(origenes), filas_actuales - len(origenes))
            
            # Ajustar columnas
            cols_actuales = self.grid_familias.GetNumberCols()
            if cols_actuales < h_max:
                self.grid_familias.AppendCols(h_max - cols_actuales)
            elif cols_actuales > h_max:
                self.grid_familias.DeleteCols(h_max, cols_actuales - h_max)
        
        # Configurar etiquetas de columnas (h=1, h=2, ...)
        for h in range(h_max):
            self.grid_familias.SetColLabelValue(h, f"h={h+1}")
            self.grid_familias.SetColSize(h, 60)
        
        # Configurar etiquetas de filas (Orígenes)
        for i, origen in enumerate(origenes):
            self.grid_familias.SetRowLabelValue(i, origen)
            # Inicializar celdas en 0
            for h in range(h_max):
                # Restaurar datos antiguos si existen
                valor_antiguo = datos_antiguos.get((origen, h+1), 0)
                self.grid_familias.SetCellValue(i, h, str(valor_antiguo))
                # Centrar texto
                self.grid_familias.SetCellAlignment(i, h, wx.ALIGN_CENTER, wx.ALIGN_CENTER)
        
        self.grid_familias.AutoSize()
    
    def _crear_panel_capacidades(self, parent):
        """Crea el panel de configuración de costos y capacidades"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Instrucciones compactas
        info = wx.StaticText(panel, label="Costos (R,F), Capacidades flujo α,β,γ (todos), y Hospedaje π (refugios)")
        info.SetForegroundColour(wx.Colour(80, 80, 80))
        sizer.Add(info, 0, wx.ALL, 5)
        
        # ═══════════════════════════════════════════════════════════════════
        # COSTO DE TRANSPORTE (una línea compacta)
        # ═══════════════════════════════════════════════════════════════════
        sizer_costo = wx.BoxSizer(wx.HORIZONTAL)
        sizer_costo.Add(wx.StaticText(panel, label="Costo transporte (c):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.txt_costo_por_km = wx.TextCtrl(panel, value="0.36", size=(60, -1))
        self.txt_costo_por_km.SetToolTip("Costo $/km·persona para función objetivo")
        sizer_costo.Add(self.txt_costo_por_km, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_costo.Add(wx.StaticText(panel, label="$/km·persona"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 20)
        
        lbl_formula = wx.StaticText(panel, label="Z = Σ c·d·h·x + Σ cⱼ·yⱼ")
        lbl_formula.SetForegroundColour(wx.Colour(100, 100, 100))
        sizer_costo.Add(lbl_formula, 0, wx.ALIGN_CENTER_VERTICAL)
        
        sizer.Add(sizer_costo, 0, wx.ALL | wx.EXPAND, 5)
        
        # ═══════════════════════════════════════════════════════════════════
        # TABLA UNIFICADA: Costos de Nodos + Capacidades de Flujo
        # ═══════════════════════════════════════════════════════════════════
        sizer_nodos = wx.StaticBoxSizer(wx.VERTICAL, panel, "Nodos: Costos (R,F) y Capacidades de Flujo α,β,γ (A,R,F)")
        
        self.grid_nodos_cap = wx.grid.Grid(panel)
        self.grid_nodos_cap.CreateGrid(0, 4)
        self.grid_nodos_cap.SetColLabelValue(0, "Nodo")
        self.grid_nodos_cap.SetColLabelValue(1, "Tipo")
        self.grid_nodos_cap.SetColLabelValue(2, "Costo ($)")
        self.grid_nodos_cap.SetColLabelValue(3, "Cap. Flujo")
        self.grid_nodos_cap.SetColSize(0, 80)
        self.grid_nodos_cap.SetColSize(1, 100)
        self.grid_nodos_cap.SetColSize(2, 80)
        self.grid_nodos_cap.SetColSize(3, 80)
        self.grid_nodos_cap.SetDefaultRowSize(22)
        self.grid_nodos_cap.SetToolTip(
            "Costo: Solo para R y F (acondicionamiento)\n"
            "Cap. Flujo: α(A)=salida, β(R)=tránsito, γ(F)=entrada\n"
            "Por defecto Cap.Flujo = P (suma demanda)"
        )
        # 🆕 Sincronización inmediata al editar costo/capacidad de un nodo
        self.grid_nodos_cap.Bind(wx.grid.EVT_GRID_CELL_CHANGED,
                                 self._on_celda_entrada_cambiada)
        
        sizer_nodos.Add(self.grid_nodos_cap, 1, wx.EXPAND | wx.ALL, 3)
        
        # Botones en línea horizontal
        sizer_btns = wx.BoxSizer(wx.HORIZONTAL)
        btn_actualizar_nodos = wx.Button(panel, label="🔄 Actualizar desde Red", size=(-1, 25))
        btn_actualizar_nodos.Bind(wx.EVT_BUTTON, self.on_actualizar_nodos_capacidades)
        sizer_btns.Add(btn_actualizar_nodos, 0, wx.RIGHT, 10)
        
        # Mostrar P calculado
        sizer_btns.Add(wx.StaticText(panel, label="P ="), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 3)
        self.lbl_P_valor = wx.StaticText(panel, label="0")
        self.lbl_P_valor.SetForegroundColour(wx.Colour(0, 100, 0))
        font_bold = self.lbl_P_valor.GetFont()
        font_bold.SetWeight(wx.FONTWEIGHT_BOLD)
        self.lbl_P_valor.SetFont(font_bold)
        sizer_btns.Add(self.lbl_P_valor, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_btns.Add(wx.StaticText(panel, label="personas (suma demanda)"), 0, wx.ALIGN_CENTER_VERTICAL)
        
        sizer_nodos.Add(sizer_btns, 0, wx.ALL, 3)
        
        sizer.Add(sizer_nodos, 1, wx.ALL | wx.EXPAND, 5)
        
        # ═══════════════════════════════════════════════════════════════════
        # CAPACIDADES DE REFUGIOS π (tabla compacta)
        # ═══════════════════════════════════════════════════════════════════
        sizer_cap = wx.StaticBoxSizer(wx.VERTICAL, panel, "Capacidad de Hospedaje π (solo refugios F)")
        
        self.grid_capacidades = wx.grid.Grid(panel)
        self.grid_capacidades.CreateGrid(0, 2)
        self.grid_capacidades.SetColLabelValue(0, "Refugio")
        self.grid_capacidades.SetColLabelValue(1, "π (personas)")
        self.grid_capacidades.SetColSize(0, 100)
        self.grid_capacidades.SetColSize(1, 100)
        self.grid_capacidades.SetDefaultRowSize(22)
        # 🆕 Sincronización inmediata al editar π de un refugio
        self.grid_capacidades.Bind(wx.grid.EVT_GRID_CELL_CHANGED,
                                   self._on_celda_entrada_cambiada)
        
        sizer_cap.Add(self.grid_capacidades, 1, wx.EXPAND | wx.ALL, 3)
        
        btn_actualizar_cap = wx.Button(panel, label="🔄 Actualizar π desde Red", size=(-1, 25))
        btn_actualizar_cap.Bind(wx.EVT_BUTTON, self.on_actualizar_capacidades)
        sizer_cap.Add(btn_actualizar_cap, 0, wx.ALL, 3)
        
        sizer.Add(sizer_cap, 1, wx.ALL | wx.EXPAND, 5)
        
        # Variable para compatibilidad (grid_costos ya no existe separado)
        self.grid_costos = self.grid_nodos_cap
        
        panel.SetSizer(sizer)
        return panel
    
    def on_cambiar_nodos(self, event):
        """Actualiza la tabla cuando cambia la cantidad de nodos"""
        self.actualizar_tabla_nodos()
    
    def actualizar_tabla_nodos(self):
        """Actualiza la tabla de nodos según la configuración"""
        n_a = self.spin_nodos_a.GetValue()
        n_r = self.spin_nodos_r.GetValue()
        n_f = self.spin_nodos_f.GetValue()
        
        total_nodos = n_a + n_r + n_f
        filas_actuales = self.grid_nodos.GetNumberRows()
        
        # Ajustar filas
        if total_nodos > filas_actuales:
            self.grid_nodos.AppendRows(total_nodos - filas_actuales)
        elif total_nodos < filas_actuales:
            self.grid_nodos.DeleteRows(0, filas_actuales - total_nodos)
        
        # Llenar IDs y tipos
        fila = 0
        for i in range(1, n_a + 1):
            self.grid_nodos.SetCellValue(fila, 0, f"A{i}")
            self.grid_nodos.SetCellValue(fila, 1, "A")
            self.grid_nodos.SetReadOnly(fila, 0)
            self.grid_nodos.SetReadOnly(fila, 1)
            self.grid_nodos.SetCellBackgroundColour(fila, 0, wx.Colour(255, 200, 200))
            self.grid_nodos.SetCellBackgroundColour(fila, 1, wx.Colour(255, 200, 200))
            fila += 1
        
        for i in range(1, n_r + 1):
            self.grid_nodos.SetCellValue(fila, 0, f"R{i}")
            self.grid_nodos.SetCellValue(fila, 1, "R")
            self.grid_nodos.SetReadOnly(fila, 0)
            self.grid_nodos.SetReadOnly(fila, 1)
            self.grid_nodos.SetCellBackgroundColour(fila, 0, wx.Colour(200, 220, 255))
            self.grid_nodos.SetCellBackgroundColour(fila, 1, wx.Colour(200, 220, 255))
            fila += 1
        
        for i in range(1, n_f + 1):
            self.grid_nodos.SetCellValue(fila, 0, f"F{i}")
            self.grid_nodos.SetCellValue(fila, 1, "F")
            self.grid_nodos.SetReadOnly(fila, 0)
            self.grid_nodos.SetReadOnly(fila, 1)
            self.grid_nodos.SetCellBackgroundColour(fila, 0, wx.Colour(255, 220, 180))
            self.grid_nodos.SetCellBackgroundColour(fila, 1, wx.Colour(255, 220, 180))
            fila += 1
        
        self.grid_nodos.AutoSizeColumns()
        
        # Actualizar matriz de conectividad si existe
        if hasattr(self, 'checkboxes_conectividad'):
            # Diferir la actualización para evitar problemas de inicialización
            wx.CallAfter(self.on_actualizar_matriz_conectividad)
    
    def on_menu_contextual_nodo(self, event):
        """Muestra menú contextual para geocoding"""
        fila = event.GetRow()
        nodo_id = self.grid_nodos.GetCellValue(fila, 0)
        tipo = self.grid_nodos.GetCellValue(fila, 1)
        
        menu = wx.Menu()
        item_geocoding = menu.Append(wx.ID_ANY, f"🌍 Buscar coordenadas de {nodo_id}")
        self.Bind(wx.EVT_MENU, lambda e: self.on_buscar_geocoding(fila, nodo_id, tipo), item_geocoding)
        
        self.grid_nodos.PopupMenu(menu)
        menu.Destroy()
    
    def _on_celda_entrada_cambiada(self, event):
        """
        🆕 Handler genérico: confirma INMEDIATAMENTE una edición manual en
        cualquier tabla de entrada y re-sincroniza el dato derivado, sin esperar
        a que el usuario dispare un solver.

        Garantiza que "editar celda → parámetro del modelo actualizado" sea
        instantáneo. Para grids leídos bajo demanda (familias, capacidades,
        nodos_cap) basta con confirmar la edición y refrescar indicadores
        dependientes (K recomendado, escala). Para el grid de vehículos,
        re-sincroniza self.vehiculos_data.
        """
        try:
            grid = event.GetEventObject()
        except Exception:
            grid = None

        # Confirmar la edición pendiente para que GetCellValue lea el valor nuevo
        try:
            if grid is not None and grid.IsCellEditControlEnabled():
                grid.SaveEditControlValue()
        except Exception:
            pass

        # Re-sincronizar el dato del modelo según el grid editado
        try:
            if grid is getattr(self, 'grid_vehiculos', None):
                # Flota: actualizar vehiculos_data desde el grid
                if hasattr(self, '_sincronizar_vehiculos_desde_grid'):
                    self._sincronizar_vehiculos_desde_grid(silencioso=True)
                # Refrescar K recomendado (depende de la flota)
                if hasattr(self, '_actualizar_K_recomendado'):
                    self._actualizar_K_recomendado()
            elif grid in (getattr(self, 'grid_familias', None),
                          getattr(self, 'grid_capacidades', None),
                          getattr(self, 'grid_nodos_cap', None)):
                # Datos de demanda/red: refrescar indicadores dependientes.
                # La lectura para el modelo es bajo demanda (al resolver), pero
                # refrescamos el K seguro que depende de la demanda total.
                if hasattr(self, '_actualizar_K_recomendado'):
                    self._actualizar_K_recomendado()
        except Exception as _e:
            print(f"   ⚠️ Re-sincronización tras edición no crítica: {_e}")

        event.Skip()

    def on_celda_nodo_cambiada(self, event):
        """
        Se ejecuta cuando el usuario edita una celda de la tabla de nodos.
        Si edita la columna de Nombre/Ubicación (col 2), busca coordenadas automáticamente.
        """
        fila = event.GetRow()
        col = event.GetCol()
        
        # Solo procesar si se editó la columna "Nombre/Ubicación" (col 2)
        if col == 2:
            ubicacion = self.grid_nodos.GetCellValue(fila, col).strip()
            
            if ubicacion:
                # Buscar coordenadas automáticamente
                self._buscar_coordenadas_automatico(fila, ubicacion)
        
        event.Skip()
    
    def _buscar_coordenadas_automatico(self, fila: int, ubicacion: str):
        """
        Busca coordenadas automáticamente en segundo plano.
        Muestra progreso y rellena lat/lon si encuentra resultados.
        """
        # Verificar si ya tiene coordenadas
        lat_actual = self.grid_nodos.GetCellValue(fila, 3).strip()
        lon_actual = self.grid_nodos.GetCellValue(fila, 4).strip()
        
        # Si ya tiene coordenadas, preguntar si quiere sobrescribir
        if lat_actual and lon_actual:
            respuesta = wx.MessageBox(
                f"El nodo ya tiene coordenadas.\n¿Desea buscar nuevas coordenadas para '{ubicacion}'?",
                "Confirmar búsqueda",
                wx.YES_NO | wx.ICON_QUESTION
            )
            if respuesta != wx.YES:
                return
        
        if not GEOPY_AVAILABLE:
            wx.MessageBox(
                "Servicio de geocoding no disponible.\n\n"
                "Para usar búsqueda automática instale:\n"
                "pip install geopy",
                "Advertencia",
                wx.OK | wx.ICON_WARNING
            )
            return
        
        # Cambiar cursor a espera
        wx.BeginBusyCursor()
        
        # Indicar búsqueda en la celda
        self.grid_nodos.SetCellValue(fila, 3, "🔄 Buscando...")
        self.grid_nodos.SetCellValue(fila, 4, "")
        wx.SafeYield()
        
        # Buscar coordenadas
        resultado = self.servicio_geo.buscar_coordenadas(ubicacion)
        
        wx.EndBusyCursor()
        
        if resultado:
            # Éxito: rellenar coordenadas
            self.grid_nodos.SetCellValue(fila, 2, resultado['nombre_completo'])
            self.grid_nodos.SetCellValue(fila, 3, f"{resultado['lat']:.6f}")
            self.grid_nodos.SetCellValue(fila, 4, f"{resultado['lon']:.6f}")
            
            # Color de fondo verde claro para indicar éxito
            self.grid_nodos.SetCellBackgroundColour(fila, 3, wx.Colour(200, 255, 200))
            self.grid_nodos.SetCellBackgroundColour(fila, 4, wx.Colour(200, 255, 200))
            
            self.grid_nodos.ForceRefresh()
            
            # Mensaje de éxito discreto en la barra de estado
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            wx.LogStatus(f"✅ Coordenadas encontradas para {nodo_id}")
        else:
            # No encontrado
            self.grid_nodos.SetCellValue(fila, 3, "❌ No encontrado")
            self.grid_nodos.SetCellValue(fila, 4, "")
            
            # Color de fondo rojo claro
            self.grid_nodos.SetCellBackgroundColour(fila, 3, wx.Colour(255, 200, 200))
            self.grid_nodos.SetCellBackgroundColour(fila, 4, wx.Colour(255, 200, 200))
            
            self.grid_nodos.ForceRefresh()
            
            wx.MessageBox(
                f"No se encontró la ubicación:\n'{ubicacion}'\n\n"
                "Intente con una búsqueda más específica.\n"
                "Ejemplos:\n"
                "  • Vedado, La Habana, Cuba\n"
                "  • Plaza de la Revolución, Cuba\n"
                "  • Miramar, La Habana\n\n"
                "O ingrese coordenadas manualmente.",
                "Ubicación no encontrada",
                wx.OK | wx.ICON_INFORMATION
            )
    
    def on_buscar_geocoding(self, fila: int, nodo_id: str, tipo: str):
        """Abre diálogo de geocoding para un nodo"""
        dialogo = DialogoGeocoding(self, nodo_id, tipo)
        
        if dialogo.ShowModal() == wx.ID_OK and dialogo.resultado_coords:
            coords = dialogo.resultado_coords
            self.grid_nodos.SetCellValue(fila, 2, coords['nombre_completo'])
            self.grid_nodos.SetCellValue(fila, 3, f"{coords['lat']:.6f}")
            self.grid_nodos.SetCellValue(fila, 4, f"{coords['lon']:.6f}")
            
            # Color de fondo verde claro
            self.grid_nodos.SetCellBackgroundColour(fila, 3, wx.Colour(200, 255, 200))
            self.grid_nodos.SetCellBackgroundColour(fila, 4, wx.Colour(200, 255, 200))
            self.grid_nodos.ForceRefresh()
        
        dialogo.Destroy()
    
    def on_buscar_todas_coordenadas(self, event):
        """
        Busca automáticamente las coordenadas de todos los nodos
        que tengan ubicación definida pero no coordenadas.
        """
        if not GEOPY_AVAILABLE:
            wx.MessageBox(
                "Servicio de geocoding no disponible.\n\n"
                "Para usar búsqueda automática instale:\n"
                "pip install geopy",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
            return
        
        # Contar cuántos nodos necesitan coordenadas
        nodos_pendientes = []
        for fila in range(self.grid_nodos.GetNumberRows()):
            ubicacion = self.grid_nodos.GetCellValue(fila, 2).strip()
            lat = self.grid_nodos.GetCellValue(fila, 3).strip()
            lon = self.grid_nodos.GetCellValue(fila, 4).strip()
            
            # Si tiene ubicación pero no coordenadas
            if ubicacion and (not lat or not lon or lat.startswith("❌")):
                nodo_id = self.grid_nodos.GetCellValue(fila, 0)
                nodos_pendientes.append((fila, nodo_id, ubicacion))
        
        if not nodos_pendientes:
            wx.MessageBox(
                "Todos los nodos ya tienen coordenadas asignadas.\n\n"
                "O no hay ubicaciones definidas.",
                "Información",
                wx.OK | wx.ICON_INFORMATION
            )
            return
        
        # Confirmar búsqueda
        respuesta = wx.MessageBox(
            f"Se buscarán coordenadas para {len(nodos_pendientes)} nodo(s):\n\n" +
            "\n".join([f"  • {nodo_id}: {ubi[:50]}" for fila, nodo_id, ubi in nodos_pendientes[:5]]) +
            (f"\n  ... y {len(nodos_pendientes)-5} más" if len(nodos_pendientes) > 5 else "") +
            "\n\n¿Continuar?",
            "Confirmar búsqueda masiva",
            wx.YES_NO | wx.ICON_QUESTION
        )
        
        if respuesta != wx.YES:
            return
        
        # Crear diálogo de progreso
        dlg_progreso = wx.ProgressDialog(
            "Buscando Coordenadas",
            "Buscando coordenadas geográficas...",
            maximum=len(nodos_pendientes),
            parent=self,
            style=wx.PD_APP_MODAL | wx.PD_AUTO_HIDE | wx.PD_ELAPSED_TIME
        )
        
        # Buscar coordenadas para cada nodo
        exitosos = 0
        fallidos = 0
        
        for idx, (fila, nodo_id, ubicacion) in enumerate(nodos_pendientes):
            # Actualizar progreso
            dlg_progreso.Update(
                idx,
                f"Buscando {nodo_id}: {ubicacion[:40]}..."
            )
            
            # Buscar
            resultado = self.servicio_geo.buscar_coordenadas(ubicacion)
            
            if resultado:
                # Éxito
                self.grid_nodos.SetCellValue(fila, 2, resultado['nombre_completo'])
                self.grid_nodos.SetCellValue(fila, 3, f"{resultado['lat']:.6f}")
                self.grid_nodos.SetCellValue(fila, 4, f"{resultado['lon']:.6f}")
                
                # Color verde
                self.grid_nodos.SetCellBackgroundColour(fila, 3, wx.Colour(200, 255, 200))
                self.grid_nodos.SetCellBackgroundColour(fila, 4, wx.Colour(200, 255, 200))
                
                exitosos += 1
            else:
                # Fallo
                self.grid_nodos.SetCellValue(fila, 3, "❌ No encontrado")
                self.grid_nodos.SetCellValue(fila, 4, "")
                
                # Color rojo
                self.grid_nodos.SetCellBackgroundColour(fila, 3, wx.Colour(255, 200, 200))
                self.grid_nodos.SetCellBackgroundColour(fila, 4, wx.Colour(255, 200, 200))
                
                fallidos += 1
        
        dlg_progreso.Update(len(nodos_pendientes))
        dlg_progreso.Destroy()
        
        self.grid_nodos.ForceRefresh()
        
        # Mensaje resumen
        mensaje = f"Búsqueda completada:\n\n"
        mensaje += f"✅ Exitosos: {exitosos}\n"
        mensaje += f"❌ Fallidos: {fallidos}\n\n"
        
        if fallidos > 0:
            mensaje += "Los nodos fallidos están marcados en rojo.\n"
            mensaje += "Puede editarlos manualmente o intentar con búsquedas más específicas."
        
        wx.MessageBox(mensaje, "Resumen de Búsqueda",
                     wx.OK | wx.ICON_INFORMATION)
    
    def on_eliminar_fila_familias(self, event):
        """Elimina la fila seleccionada de familias"""
        fila = self.grid_familias.GetGridCursorRow()
        if fila >= 0:
            self.grid_familias.DeleteRows(fila, 1)
    
    def on_actualizar_costos(self, event):
        """Redirige a la función unificada"""
        self.on_actualizar_nodos_capacidades(event)
    
    def on_actualizar_nodos_capacidades(self, event):
        """Actualiza tabla unificada con TODOS los nodos: costos y capacidades de flujo"""
        # Calcular P desde familias
        P = 0
        for fila in range(self.grid_familias.GetNumberRows()):
            for col in range(self.grid_familias.GetNumberCols()):
                h = col + 1
                try:
                    cantidad = int(self.grid_familias.GetCellValue(fila, col))
                    P += h * cantidad
                except:
                    pass
        
        if P == 0:
            wx.MessageBox("Primero defina las familias en la pestaña 'Familias'",
                         "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        # Actualizar etiqueta de P
        if hasattr(self, 'lbl_P_valor'):
            self.lbl_P_valor.SetLabel(str(P))
        
        # Limpiar tabla
        if self.grid_nodos_cap.GetNumberRows() > 0:
            self.grid_nodos_cap.DeleteRows(0, self.grid_nodos_cap.GetNumberRows())
        
        # Colores por tipo
        colores = {
            'A': wx.Colour(200, 255, 200),  # Verde claro
            'R': wx.Colour(255, 220, 180),  # Naranja claro
            'F': wx.Colour(200, 220, 255)   # Azul claro
        }
        tipos_nombre = {
            'A': 'α (salida)',
            'R': 'β (tránsito)',
            'F': 'γ (entrada)'
        }
        
        # Leer TODOS los nodos desde grid_nodos
        fila_idx = 0
        for fila in range(self.grid_nodos.GetNumberRows()):
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            
            if nodo_id and tipo:
                self.grid_nodos_cap.AppendRows(1)
                self.grid_nodos_cap.SetCellValue(fila_idx, 0, nodo_id)
                self.grid_nodos_cap.SetCellValue(fila_idx, 1, tipos_nombre.get(tipo, tipo))
                
                # Costo: solo para R y F
                if tipo in ['R', 'F']:
                    self.grid_nodos_cap.SetCellValue(fila_idx, 2, "0")
                else:
                    self.grid_nodos_cap.SetCellValue(fila_idx, 2, "—")
                    self.grid_nodos_cap.SetReadOnly(fila_idx, 2)
                
                # Capacidad de flujo: P para todos
                self.grid_nodos_cap.SetCellValue(fila_idx, 3, str(P))
                
                # Colores
                color = colores.get(tipo, wx.WHITE)
                self.grid_nodos_cap.SetCellBackgroundColour(fila_idx, 0, color)
                self.grid_nodos_cap.SetCellBackgroundColour(fila_idx, 1, color)
                
                # Read-only para nodo y tipo
                self.grid_nodos_cap.SetReadOnly(fila_idx, 0)
                self.grid_nodos_cap.SetReadOnly(fila_idx, 1)
                
                fila_idx += 1
        
        self.grid_nodos_cap.AutoSizeColumns()
        
        wx.MessageBox(
            f"✅ Tabla actualizada\n\n"
            f"P = {P} personas\n"
            f"Nodos cargados: {fila_idx}\n\n"
            f"Edite 'Cap. Flujo' para cambiar α, β, γ individuales",
            "Éxito", wx.OK | wx.ICON_INFORMATION
        )
    
    def on_actualizar_capacidades(self, event):
        """Actualiza tabla de capacidades desde nodos F y calcula P desde familias"""
        # Calcular P desde familias
        P = 0
        for fila in range(self.grid_familias.GetNumberRows()):
            for col in range(self.grid_familias.GetNumberCols()):
                h = col + 1
                try:
                    cantidad = int(self.grid_familias.GetCellValue(fila, col))
                    P += h * cantidad
                except:
                    pass
        
        if P == 0:
            wx.MessageBox("Primero defina las familias en la pestaña 'Familias'",
                         "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        # Limpiar tabla
        if self.grid_capacidades.GetNumberRows() > 0:
            self.grid_capacidades.DeleteRows(0, self.grid_capacidades.GetNumberRows())
        
        # Leer refugios F desde grid_nodos
        refugios = []
        for fila in range(self.grid_nodos.GetNumberRows()):
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            if tipo == 'F':
                nodo_id = self.grid_nodos.GetCellValue(fila, 0)
                refugios.append(nodo_id)
        
        if not refugios:
            wx.MessageBox("No hay refugios (F) definidos en la pestaña Red",
                         "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        # Calcular capacidad por refugio
        n_f = len(refugios)
        cap_por_refugio = P // n_f
        resto = P % n_f
        
        # Llenar tabla
        for i, refugio in enumerate(refugios):
            fila = self.grid_capacidades.GetNumberRows()
            self.grid_capacidades.AppendRows(1)
            self.grid_capacidades.SetCellValue(fila, 0, refugio)
            cap = cap_por_refugio + (resto if i == n_f - 1 else 0)
            self.grid_capacidades.SetCellValue(fila, 1, str(cap))
            self.grid_capacidades.SetReadOnly(fila, 0)  # Refugio read-only
        
        wx.MessageBox(
            f"✅ Capacidades calculadas:\n\n"
            f"P (total personas): {P}\n"
            f"Refugios: {n_f}\n"
            f"Capacidad por refugio: ~{cap_por_refugio}\n\n"
            f"💡 α, β, γ usan P automáticamente",
            "Éxito", wx.OK | wx.ICON_INFORMATION
        )
    
    def on_eliminar_fila_capacidades(self, event):
        """Elimina la fila seleccionada de capacidades"""
        fila = self.grid_capacidades.GetGridCursorRow()
        if fila >= 0:
            self.grid_capacidades.DeleteRows(fila, 1)


    def on_visualizar_grafo(self, event):
        """Visualiza el grafo de la red en un mapa"""
        # Recolectar datos de nodos
        nodos = self._recolectar_datos_nodos()
        
        if not nodos:
            wx.MessageBox("Configure los nodos primero", "Advertencia",
                         wx.OK | wx.ICON_WARNING)
            return
        
        # Verificar que hay coordenadas
        nodos_con_coords = [n for n in nodos.values() if n.get('lat') and n.get('lon')]
        if not nodos_con_coords:
            wx.MessageBox("Asigne coordenadas a los nodos primero\n"
                         "(Click derecho → Buscar coordenadas)",
                         "Advertencia", wx.OK | wx.ICON_WARNING)
            return
        
        self._mostrar_mapa(nodos)
    
    def _recolectar_datos_nodos(self) -> Dict:
        """Recolecta datos de la tabla de nodos"""
        nodos = {}
        
        for fila in range(self.grid_nodos.GetNumberRows()):
            nodo_id = self.grid_nodos.GetCellValue(fila, 0)
            tipo = self.grid_nodos.GetCellValue(fila, 1)
            nombre = self.grid_nodos.GetCellValue(fila, 2)
            
            try:
                lat = float(self.grid_nodos.GetCellValue(fila, 3))
                lon = float(self.grid_nodos.GetCellValue(fila, 4))
            except:
                lat, lon = None, None
            
            nodos[nodo_id] = {
                'tipo': tipo,
                'nombre': nombre or nodo_id,
                'lat': lat,
                'lon': lon
            }
        
        return nodos
    
    def _mostrar_mapa(self, nodos: Dict):
        """Crea y muestra mapa interactivo con Folium"""
        if not FOLIUM_AVAILABLE:
            wx.MessageBox("folium no disponible.\nInstalar: pip install folium",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        # Calcular centro del mapa
        lats = [n['lat'] for n in nodos.values() if n.get('lat')]
        lons = [n['lon'] for n in nodos.values() if n.get('lon')]
        
        if not lats:
            return
        
        centro_lat = sum(lats) / len(lats)
        centro_lon = sum(lons) / len(lons)
        
        # Crear mapa
        mapa = folium.Map(location=[centro_lat, centro_lon], zoom_start=12)
        
        # Colores por tipo
        colores = {'A': 'green', 'R': 'orange', 'F': 'blue'}
        iconos = {'A': 'home', 'R': 'exchange', 'F': 'flag'}
        
        # Agregar nodos
        for nodo_id, datos in nodos.items():
            if datos.get('lat') and datos.get('lon'):
                folium.Marker(
                    location=[datos['lat'], datos['lon']],
                    popup=f"<b>{nodo_id}</b><br>{datos['nombre']}",
                    tooltip=nodo_id,
                    icon=folium.Icon(color=colores[datos['tipo']], icon=iconos[datos['tipo']])
                ).add_to(mapa)
        
        # Calcular y mostrar arcos (A→R, R→F)
        nodos_a = [k for k, v in nodos.items() if v['tipo'] == 'A' and v.get('lat')]
        nodos_r = [k for k, v in nodos.items() if v['tipo'] == 'R' and v.get('lat')]
        nodos_f = [k for k, v in nodos.items() if v['tipo'] == 'F' and v.get('lat')]
        
        # A → R (o directo A → F si no hay R)
        if nodos_r:
            for a in nodos_a:
                for r in nodos_r:
                    coord_a = [nodos[a]['lat'], nodos[a]['lon']]
                    coord_r = [nodos[r]['lat'], nodos[r]['lon']]
                    dist = self.servicio_geo.calcular_distancia_haversine(
                        coord_a[0], coord_a[1], coord_r[0], coord_r[1]
                    )
                    folium.PolyLine(
                        [coord_a, coord_r],
                        color='gray',
                        weight=2,
                        opacity=0.6,
                        popup=f"{a}→{r}: {dist:.2f} km"
                    ).add_to(mapa)
            
            # R → F
            for r in nodos_r:
                for f in nodos_f:
                    coord_r = [nodos[r]['lat'], nodos[r]['lon']]
                    coord_f = [nodos[f]['lat'], nodos[f]['lon']]
                    dist = self.servicio_geo.calcular_distancia_haversine(
                        coord_r[0], coord_r[1], coord_f[0], coord_f[1]
                    )
                    folium.PolyLine(
                        [coord_r, coord_f],
                        color='green',
                        weight=3,
                        opacity=0.7,
                        popup=f"{r}→{f}: {dist:.2f} km"
                    ).add_to(mapa)
        else:
            # Conexión directa A → F
            for a in nodos_a:
                for f in nodos_f:
                    coord_a = [nodos[a]['lat'], nodos[a]['lon']]
                    coord_f = [nodos[f]['lat'], nodos[f]['lon']]
                    dist = self.servicio_geo.calcular_distancia_haversine(
                        coord_a[0], coord_a[1], coord_f[0], coord_f[1]
                    )
                    folium.PolyLine(
                        [coord_a, coord_f],
                        color='blue',
                        weight=3,
                        opacity=0.7,
                        popup=f"{a}→{f}: {dist:.2f} km"
                    ).add_to(mapa)
        
        # Guardar y abrir en navegador
        archivo_temp = tempfile.NamedTemporaryFile(delete=False, suffix='.html')
        mapa.save(archivo_temp.name)
        webbrowser.open('file://' + archivo_temp.name)
    
    def on_resolver_modelo(self, event):
        """Resuelve el modelo de optimización y genera reportes"""
        # ─── PARCHE OPCIÓN B: Confirmar edición pendiente en TODOS los grids ───
        # Si el usuario dejó una celda en modo edición sin pulsar Enter/Tab,
        # GetCellValue devuelve "" o el valor desactualizado. SaveEditControlValue()
        # fuerza a wxPython a confirmar la edición pendiente antes de leer.
        for grid_attr in ('grid_distancias', 'grid_familias', 'grid_nodos_cap',
                          'grid_capacidades', 'grid_nodos'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        # ─── FIN PARCHE OPCIÓN B ───
        
        # Recolectar datos
        nodos = self._recolectar_datos_nodos()
        familias = self._recolectar_datos_familias()
        costos_cap = self._recolectar_datos_capacidades()
        
        if not nodos or not familias:
            wx.MessageBox("Configure nodos y familias primero", "Error",
                         wx.OK | wx.ICON_ERROR)
            return
        
        # Preparar parámetros
        try:
            nodos_salida = [n for n, info in nodos.items() if info['tipo'] == 'A']
            nodos_transito = [n for n, info in nodos.items() if info['tipo'] == 'R']
            nodos_llegada = [n for n, info in nodos.items() if info['tipo'] == 'F']
            
            # ═══════════════════════════════════════════════════════════════
            # OBTENER ARCOS DESDE MATRIZ DE CONECTIVIDAD
            # ═══════════════════════════════════════════════════════════════
            arcos = self._obtener_arcos_desde_matriz()
            
            # Si no hay conexiones definidas en la matriz, mostrar advertencia
            if not arcos:
                # Verificar si la matriz tiene checkboxes
                if not self.checkboxes_conectividad:
                    wx.MessageBox(
                        "⚠️ MATRIZ DE CONECTIVIDAD VACÍA\n\n"
                        "Debe definir las conexiones entre nodos:\n"
                        "1. Vaya a la pestaña '🔗 Conectividad'\n"
                        "2. Haga clic en 'Actualizar Matriz desde Red'\n"
                        "3. Marque las conexiones que existen entre nodos\n\n"
                        "Solo se crearán rutas entre nodos conectados.",
                        "Matriz de Conectividad Requerida",
                        wx.OK | wx.ICON_WARNING
                    )
                    return
                else:
                    # Hay matriz pero no hay marcas o no hay coordenadas
                    n_marcados = sum(1 for chk in self.checkboxes_conectividad.values() if chk.GetValue())
                    if n_marcados == 0:
                        wx.MessageBox(
                            "⚠️ SIN CONEXIONES MARCADAS\n\n"
                            "No ha marcado ninguna conexión en la matriz.\n"
                            "Marque al menos una conexión (✓) entre nodos.",
                            "Sin Conexiones",
                            wx.OK | wx.ICON_WARNING
                        )
                        return
                    else:
                        wx.MessageBox(
                            "⚠️ NO SE PUEDEN CALCULAR DISTANCIAS\n\n"
                            f"Hay {n_marcados} conexiones marcadas pero no se pudieron calcular distancias.\n"
                            "Verifique que todos los nodos tengan coordenadas válidas.",
                            "Error de Coordenadas",
                            wx.OK | wx.ICON_ERROR
                        )
                        return
            
            # Mostrar resumen de arcos
            print(f"\n✓ Arcos desde matriz de conectividad: {len(arcos)}")
            for (i, j), dist in sorted(arcos.items()):
                print(f"   {i} → {j}: {dist:.2f} km")
            
            # Preparar idf
            idf = {}
            for key_str, cant in familias.items():
                # key_str es "(h, 'ns')"
                h_str = key_str.split(',')[0].strip('(')
                ns_str = key_str.split("'")[1]
                h = int(h_str)
                # id_fam único por cada combinación
                id_fam = f"fam_{h}_{ns_str}"
                idf[(id_fam, h, ns_str)] = cant
            
            # Preparar capacidades (pi + alpha, beta, gamma por nodo)
            capacidades = {}
            for refugio, cap in costos_cap.get('capacidades', {}).items():
                capacidades[('pi', refugio)] = cap
            
            # Agregar capacidades de flujo α, β, γ por nodo
            cap_flujo = costos_cap.get('cap_flujo', {})
            for nodo, cap in cap_flujo.get('alpha', {}).items():
                capacidades[('alpha', nodo)] = cap
            for nodo, cap in cap_flujo.get('beta', {}).items():
                capacidades[('beta', nodo)] = cap
            for nodo, cap in cap_flujo.get('gamma', {}).items():
                capacidades[('gamma', nodo)] = cap
            
            # Validar datos (arcos ya validado arriba)
            if not idf:
                wx.MessageBox("No hay familias definidas.", "Error", wx.OK | wx.ICON_ERROR)
                return
            
        except Exception as e:
            wx.MessageBox(f"Error al preparar datos:\n{str(e)}", "Error",
                         wx.OK | wx.ICON_ERROR)
            return
        
        # Mostrar diálogo de progreso
        dlg_progreso = wx.ProgressDialog(
            "Resolviendo Modelo",
            "Inicializando solver...",
            maximum=100,
            parent=self,
            style=wx.PD_APP_MODAL | wx.PD_AUTO_HIDE
        )
        
        try:
            dlg_progreso.Update(20, "Creando modelo de optimización...")
            
            # Importar PI_Plan_Flujo
            import sys
            import os
            
            # Agregar directorio actual al path
            dir_actual = os.path.dirname(os.path.abspath(__file__))
            if dir_actual not in sys.path:
                sys.path.insert(0, dir_actual)
            
            from PI_Plan_Flujo import ModeloAIMMS
            
            dlg_progreso.Update(40, "Resolviendo con OR-Tools...")
            
            # Crear y resolver modelo
            modelo = ModeloAIMMS(
                nodos_salida, nodos_transito, nodos_llegada,
                arcos, idf, capacidades
            )
            modelo.crear_variables()
            modelo.agregar_restricciones()
            
            # Obtener costo por km desde la interfaz
            try:
                costo_km = float(self.txt_costo_por_km.GetValue())
            except ValueError:
                costo_km = 0.36  # valor por defecto
            
            # Obtener costos de nodos (R y F) desde costos_cap
            costos_nodos = costos_cap.get('costos', {})
            
            modelo.establecer_objetivo(costo_por_km=costo_km, costos_nodos=costos_nodos)
            
            status = modelo.resolver()
            
            dlg_progreso.Update(60, "Extrayendo solución...")
            
            if status != 'OPTIMAL':
                dlg_progreso.Destroy()
                wx.MessageBox(f"Modelo no tiene solución óptima.\nStatus: {status}",
                             "Sin solución", wx.OK | wx.ICON_WARNING)
                return
            
            # Obtener solución
            solucion_raw = modelo.obtener_solucion()
            
            dlg_progreso.Update(70, "Procesando rutas...")
            
            # Importar ConstructorRutas
            from PI_Plan_Flujo import ConstructorRutas
            
            # Construir rutas desde la solución
            constructor = ConstructorRutas(
                solucion_raw['X'], idf,
                nodos_salida, nodos_transito, nodos_llegada,
                list(arcos.keys()),
                distancias_arcos=arcos
            )
            rutas = constructor.construir_rutas()
            
            # Preparar solución completa para reportes
            solucion = {
                'status': status,
                'objetivo': solucion_raw['objetivo'],
                'tiempo': solucion_raw['tiempo'],
                'X': solucion_raw['X'],
                'Y': solucion_raw['Y'],
                'rutas': rutas,
                'personas_evacuadas': sum(h * q for (id_f, h, origen), q in idf.items())
            }
            
            dlg_progreso.Update(80, "Generando reportes...")
            
            # Generar reportes
            self._generar_reportes(solucion, nodos, idf, costos_cap, arcos, 
                                  nodos_salida, nodos_transito, nodos_llegada)
            
            dlg_progreso.Update(100, "Completado")
            dlg_progreso.Destroy()
            
            # Guardar solución COMPLETA
            self.solucion_pid = solucion
            
            coordenadas = {}
            for nodo_id, info in nodos.items():
                if 'lat' in info and 'lon' in info:
                    coordenadas[nodo_id] = (info['lat'], info['lon'])
            
            fi_nominal = {}
            for (id_f, h, ns), cantidad in idf.items():
                key = (h, ns)
                if key not in fi_nominal:
                    fi_nominal[key] = 0
                fi_nominal[key] += cantidad
            
            self.datos_pid = {
                'nodos': nodos,
                'idf': idf,
                'arcos': arcos,
                'nodos_salida': nodos_salida,
                'nodos_transito': nodos_transito,
                'nodos_llegada': nodos_llegada,
                'capacidades': capacidades,  # ✅ CORREGIDO: formato {('pi',nodo):cap, ...}
                'costos_cap': costos_cap,    # ✅ AÑADIDO: raw para acceso a costos de nodos
                'coordenadas': coordenadas,
                'fi_nominal': fi_nominal,
                'solucion_completa': solucion
            }
            
            # Guardar TAMBIÉN en VentanaPrincipal para acceso global
            ventana_principal = self.GetParent()
            ventana_principal.solucion_pid = self.solucion_pid
            ventana_principal.datos_pid = self.datos_pid
            print("✅ Datos PI^D guardados en VentanaPrincipal")
            
            # Obtener directorio para mostrar
            dir_reportes = os.path.dirname(self.ultima_ruta_xlsx)
            
            # ✅ Habilitar botón de PII^D
            if hasattr(self, 'btn_abrir_piid'):
                self.btn_abrir_piid.Enable(True)
                self.btn_abrir_piid.SetToolTip("Abrir módulo de asignación de flota")
            
            # ✅ Mostrar éxito
            wx.MessageBox(
                f"✅ Modelo PI^D resuelto exitosamente\n\n"
                f"Status: {status}\n"
                f"Objetivo: ${solucion['objetivo']:.2f}\n"
                f"Personas evacuadas: {solucion['personas_evacuadas']}\n"
                f"Rutas generadas: {len(rutas)}\n"
                f"Tiempo: {solucion['tiempo']:.2f}s\n\n"
                f"Reportes en: {dir_reportes}",
                "Éxito - PI^D Completado", 
                wx.OK | wx.ICON_INFORMATION
            )
            
        except Exception as e:
            dlg_progreso.Destroy()
            wx.MessageBox(f"Error al resolver:\n{str(e)}", "Error",
                         wx.OK | wx.ICON_ERROR)
    
    def _generar_reportes(self, solucion, nodos, idf, costos_cap, arcos,
                         nodos_salida, nodos_transito, nodos_llegada):
        """Genera reportes XLSX y PDF profesionales de la solución"""
        from datetime import datetime
        import os
        
        # Obtener directorio actual del script
        dir_script = os.path.dirname(os.path.abspath(__file__))
        
        # Crear nombre base
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_nombre = f"Informe_PI_Determinista_{timestamp}"
        
        # CALCULAR NODOS ACTIVOS DESDE LAS RUTAS (no confiar solo en Y)
        nodos_activos = set()
        for ruta_info in solucion.get('rutas', {}).values():
            # Extraer nodos de la ruta (formato "A1->R1->F1")
            ruta_str = ruta_info.get('ruta', '')
            nodos_en_ruta = ruta_str.split('->')
            nodos_activos.update(nodos_en_ruta)
        
        # Agregar información de nodos activos a la solución
        solucion['nodos_activos_real'] = nodos_activos
        solucion['cantidad_nodos_activos'] = len(nodos_activos)
        
        # Generar XLSX detallado
        ruta_xlsx = os.path.join(dir_script, f"{base_nombre}.xlsx")
        self._generar_reporte_xlsx(
            ruta_xlsx,
            solucion, nodos, idf, costos_cap, arcos,
            nodos_salida, nodos_transito, nodos_llegada
        )
        
        # Generar PDF profesional
        ruta_pdf = os.path.join(dir_script, f"{base_nombre}.pdf")
        self._generar_reporte_pdf(
            ruta_pdf,
            solucion, nodos, idf, arcos,
            nodos_salida, nodos_transito, nodos_llegada
        )
        
        # Guardar rutas para el mensaje
        self.ultima_ruta_xlsx = ruta_xlsx
        self.ultima_ruta_pdf = ruta_pdf
    
    def _generar_reporte_xlsx(self, ruta, solucion, nodos, idf, costos_cap, arcos,
                              nodos_salida, nodos_transito, nodos_llegada):
        """Genera reporte XLSX profesional y detallado"""
        if not EXCEL_AVAILABLE:
            return
        
        from datetime import datetime
        wb = openpyxl.Workbook()
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 1: RESUMEN EJECUTIVO
        # ═══════════════════════════════════════════════════════════════
        ws_res = wb.active
        ws_res.title = "Resumen Ejecutivo"
        
        # Título
        ws_res.append(["INFORME DE PLANIFICACIÓN DE EVACUACIÓN"])
        ws_res.append(["Módulo I: Planificación Determinista de Flujo (PI^D)"])
        ws_res.append([])
        ws_res.append(["Fecha del Informe", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        ws_res.append([])
        
        # Métricas clave
        ws_res.append(["MÉTRICAS DE LA SOLUCIÓN"])
        ws_res.append(["Parámetro", "Valor"])
        ws_res.append(["Estado de la Solución", solucion.get('status', 'N/A')])
        ws_res.append(["Costo Total (Objetivo)", f"${solucion.get('objetivo', 0):.2f}"])
        ws_res.append(["Personas Evacuadas", solucion.get('personas_evacuadas', 0)])
        ws_res.append(["Familias Evacuadas", len(idf)])
        ws_res.append(["Nodos Utilizados", solucion.get('cantidad_nodos_activos', 0)])
        ws_res.append(["Rutas Generadas", len(solucion.get('rutas', {}))])
        ws_res.append(["Tiempo de Solución", f"{solucion.get('tiempo', 0):.3f}s"])
        ws_res.append([])
        
        # Distribución de la red
        ws_res.append(["ESTRUCTURA DE LA RED"])
        ws_res.append(["Tipo de Nodo", "Cantidad"])
        ws_res.append(["Orígenes (A)", len(nodos_salida)])
        ws_res.append(["Tránsitos (R)", len(nodos_transito)])
        ws_res.append(["Refugios (F)", len(nodos_llegada)])
        ws_res.append(["Total de Nodos", len(nodos)])
        ws_res.append(["Total de Arcos", len(arcos)])
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 2: RED GEOREFERENCIADA
        # ═══════════════════════════════════════════════════════════════
        ws_red = wb.create_sheet("Red Georeferenciada")
        ws_red.append(["RED DE EVACUACIÓN"])
        ws_red.append([])
        ws_red.append(["ID Nodo", "Tipo", "Nombre/Ubicación", "Latitud", "Longitud", "Estado"])
        
        for nodo_id in sorted(nodos.keys()):
            info = nodos[nodo_id]
            nodos_activos_real = solucion.get('nodos_activos_real', set())
            estado = "Activo" if nodo_id in nodos_activos_real else "No utilizado"
            ws_red.append([
                nodo_id,
                info.get('tipo', ''),
                info.get('nombre', ''),
                info.get('lat', ''),
                info.get('lon', ''),
                estado
            ])
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 3: MATRIZ DE DISTANCIAS
        # ═══════════════════════════════════════════════════════════════
        ws_dist = wb.create_sheet("Matriz Distancias")
        ws_dist.append(["MATRIZ DE DISTANCIAS DE LA RED (km)"])
        ws_dist.append([])
        ws_dist.append(["Origen", "Destino", "Distancia (km)", "Nombre Origen", "Nombre Destino"])
        
        for (origen, destino), dist in sorted(arcos.items()):
            nombre_orig = nodos.get(origen, {}).get('nombre', origen)
            nombre_dest = nodos.get(destino, {}).get('nombre', destino)
            ws_dist.append([origen, destino, f"{dist:.2f}", nombre_orig, nombre_dest])
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 4: RUTAS ÓPTIMAS DE EVACUACIÓN
        # ═══════════════════════════════════════════════════════════════
        ws_rutas = wb.create_sheet("Rutas Óptimas")
        ws_rutas.append(["RUTAS ÓPTIMAS DE EVACUACIÓN"])
        ws_rutas.append([])
        ws_rutas.append([
            "# Ruta", 
            "ID Familia", 
            "Tamaño Familia", 
            "Cantidad Familias",
            "Personas",
            "Origen", 
            "Destino", 
            "Ruta Completa",
            "Distancia (km)"
        ])
        
        total_pers_km = 0
        for ruta_info in solucion.get('rutas', {}).values():
            dist_km = ruta_info.get('distancia_km', 0)
            personas = ruta_info.get('personas', 0)
            total_pers_km += dist_km * personas
            
            ws_rutas.append([
                ruta_info.get('id_ruta', ''),
                ruta_info.get('id_familia', ''),
                ruta_info.get('tamano_familia', ''),
                ruta_info.get('familias', 0),
                personas,
                ruta_info.get('origen', ''),
                ruta_info.get('destino', ''),
                ruta_info.get('ruta', ''),
                f"{dist_km:.2f}"
            ])
        
        ws_rutas.append([])
        ws_rutas.append(["TOTALES"])
        ws_rutas.append(["Total Personas-Kilómetro", f"{total_pers_km:.2f}"])
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 5: FLUJOS POR ARCO (Variables X)
        # ═══════════════════════════════════════════════════════════════
        ws_flujos = wb.create_sheet("Flujos por Arco")
        ws_flujos.append(["FLUJOS DE FAMILIAS POR ARCO"])
        ws_flujos.append([])
        ws_flujos.append([
            "ID Familia",
            "Tamaño (h)",
            "Origen (i)",
            "Destino (j)",
            "Familias",
            "Personas",
            "Distancia (km)"
        ])
        
        for (id_fam, h, i, j), cant in sorted(solucion.get('X', {}).items()):
            dist = arcos.get((i, j), 0)
            ws_flujos.append([
                id_fam,
                h,
                i,
                j,
                cant,
                cant * h,
                f"{dist:.2f}"
            ])
        
        # ═══════════════════════════════════════════════════════════════
        # HOJA 6: NODOS ACTIVOS (Variables Y)
        # ═══════════════════════════════════════════════════════════════
        ws_nodos = wb.create_sheet("Nodos Activos")
        ws_nodos.append(["UTILIZACIÓN DE NODOS"])
        ws_nodos.append([])
        ws_nodos.append(["Nodo", "Tipo", "Nombre", "Estado", "Valor Y"])
        
        for nodo_id, valor_y in sorted(solucion.get('Y', {}).items()):
            info = nodos.get(nodo_id, {})
            nodos_activos_real = solucion.get('nodos_activos_real', set())
            estado = "Activo" if nodo_id in nodos_activos_real else "No utilizado"
            ws_nodos.append([
                nodo_id,
                info.get('tipo', ''),
                info.get('nombre', ''),
                estado,
                valor_y
            ])
        
        # Guardar archivo
        wb.save(ruta)
    
    def _generar_reporte_pdf(self, ruta, solucion, nodos, idf, arcos,
                             nodos_salida, nodos_transito, nodos_llegada):
        """Genera reporte PDF profesional para el decisor"""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
            from datetime import datetime
            
            doc = SimpleDocTemplate(ruta, pagesize=A4,
                                   topMargin=0.75*inch, bottomMargin=0.75*inch)
            elementos = []
            estilos = getSampleStyleSheet()
            
            # ═══════════════════════════════════════════════════════════════
            # PORTADA
            # ═══════════════════════════════════════════════════════════════
            titulo_portada = ParagraphStyle(
                'TituloPortada',
                parent=estilos['Heading1'],
                fontSize=20,
                textColor=colors.HexColor('#1976D2'),
                spaceAfter=20,
                alignment=TA_CENTER,
                fontName='Helvetica-Bold'
            )
            
            subtitulo_portada = ParagraphStyle(
                'SubtituloPortada',
                parent=estilos['Heading2'],
                fontSize=14,
                textColor=colors.HexColor('#424242'),
                spaceAfter=40,
                alignment=TA_CENTER
            )
            
            elementos.append(Spacer(1, 2*inch))
            elementos.append(Paragraph("INFORME DE PLANIFICACIÓN<br/>DE EVACUACIÓN", titulo_portada))
            elementos.append(Paragraph("Módulo I: Planificación Determinista de Flujo (PI^D)", subtitulo_portada))
            elementos.append(Spacer(1, 1*inch))
            
            info_style = ParagraphStyle(
                'Info',
                parent=estilos['Normal'],
                fontSize=11,
                alignment=TA_CENTER,
                spaceAfter=10
            )
            elementos.append(Paragraph(f"<b>Fecha:</b> {datetime.now().strftime('%d de %B de %Y, %H:%M')}", info_style))
            elementos.append(Paragraph(f"<b>Estado de la Solución:</b> {solucion.get('status', 'N/A')}", info_style))
            elementos.append(PageBreak())
            
            # ═══════════════════════════════════════════════════════════════
            # RESUMEN EJECUTIVO
            # ═══════════════════════════════════════════════════════════════
            titulo_seccion = ParagraphStyle(
                'TituloSeccion',
                parent=estilos['Heading1'],
                fontSize=14,
                textColor=colors.HexColor('#1976D2'),
                spaceAfter=15,
                spaceBefore=10,
                fontName='Helvetica-Bold'
            )
            
            elementos.append(Paragraph("1. RESUMEN EJECUTIVO", titulo_seccion))
            
            texto_intro = ParagraphStyle(
                'TextoIntro',
                parent=estilos['Normal'],
                fontSize=10,
                alignment=TA_JUSTIFY,
                spaceAfter=15
            )
            
            elementos.append(Paragraph(
                f"El presente informe presenta los resultados de la optimización determinista "
                f"del plan de evacuación. El modelo ha identificado la configuración óptima de rutas "
                f"que minimiza el costo total de evacuación, garantizando la seguridad de "
                f"{solucion.get('personas_evacuadas', 0)} personas distribuidas en "
                f"{len(idf)} grupos familiares.",
                texto_intro
            ))
            
            # Tabla de métricas principales
            datos_metricas = [
                ["Métrica", "Valor"],
                ["Costo Total de Evacuación", f"${solucion.get('objetivo', 0):.2f}"],
                ["Personas Evacuadas", f"{solucion.get('personas_evacuadas', 0)} personas"],
                ["Familias Evacuadas", f"{len(idf)} grupos"],
                ["Rutas Generadas", f"{len(solucion.get('rutas', {}))} rutas"],
                ["Nodos Utilizados", f"{solucion.get('cantidad_nodos_activos', 0)} de {len(nodos)}"],
                ["Tiempo de Cómputo", f"{solucion.get('tiempo', 0):.3f} segundos"]
            ]
            
            tabla_metricas = Table(datos_metricas, colWidths=[3.5*inch, 2.5*inch])
            tabla_metricas.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1976D2')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('TOPPADDING', (0, 1), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
            ]))
            elementos.append(tabla_metricas)
            elementos.append(Spacer(1, 0.3*inch))
            
            # ═══════════════════════════════════════════════════════════════
            # RED DE EVACUACIÓN GEORREFERENCIADA
            # ═══════════════════════════════════════════════════════════════
            elementos.append(Paragraph("2. RED DE EVACUACIÓN GEOREFERENCIADA", titulo_seccion))
            
            elementos.append(Paragraph(
                f"La red de evacuación está compuesta por {len(nodos_salida)} punto(s) de origen, "
                f"{len(nodos_transito)} punto(s) de tránsito y {len(nodos_llegada)} refugio(s) final(es). "
                f"Todos los nodos han sido georeferenciados para permitir un cálculo preciso de distancias.",
                texto_intro
            ))
            
            # Tabla de nodos con georeferencias
            datos_nodos = [["ID", "Tipo", "Ubicación", "Coordenadas", "Estado"]]
            
            for nodo_id in sorted(nodos.keys()):
                info = nodos[nodo_id]
                tipo_nombre = {"A": "Origen", "R": "Tránsito", "F": "Refugio"}.get(info.get('tipo', ''), info.get('tipo', ''))
                coords = f"({info.get('lat', '')}°, {info.get('lon', '')}°)"
                nodos_activos_real = solucion.get('nodos_activos_real', set())
                estado = "✓ Activo" if nodo_id in nodos_activos_real else "No utilizado"
                
                datos_nodos.append([
                    nodo_id,
                    tipo_nombre,
                    info.get('nombre', nodo_id)[:30],
                    coords,
                    estado
                ])
            
            tabla_nodos = Table(datos_nodos, colWidths=[0.6*inch, 0.9*inch, 2.2*inch, 1.6*inch, 1.1*inch])
            tabla_nodos.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1976D2')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('TOPPADDING', (0, 1), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ]))
            elementos.append(tabla_nodos)
            elementos.append(Spacer(1, 0.3*inch))
            
            # ═══════════════════════════════════════════════════════════════
            # MATRIZ DE DISTANCIAS
            # ═══════════════════════════════════════════════════════════════
            elementos.append(Paragraph("3. MATRIZ DE DISTANCIAS", titulo_seccion))
            
            elementos.append(Paragraph(
                f"La matriz de distancias muestra las {len(arcos)} conexiones disponibles en la red, "
                f"calculadas mediante la fórmula de Haversine para coordenadas geográficas.",
                texto_intro
            ))
            
            datos_distancias = [["Origen", "Destino", "Distancia (km)", "Ubicaciones"]]
            
            for (origen, destino), dist in sorted(arcos.items(), key=lambda x: x[1]):
                nombre_orig = nodos.get(origen, {}).get('nombre', origen)[:15]
                nombre_dest = nodos.get(destino, {}).get('nombre', destino)[:15]
                ubicaciones = f"{nombre_orig} → {nombre_dest}"
                
                datos_distancias.append([
                    origen,
                    destino,
                    f"{dist:.2f}",
                    ubicaciones
                ])
            
            tabla_distancias = Table(datos_distancias, colWidths=[0.8*inch, 0.8*inch, 1.2*inch, 3.6*inch])
            tabla_distancias.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1976D2')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (2, -1), 'CENTER'),
                ('ALIGN', (3, 1), (3, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('TOPPADDING', (0, 1), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ]))
            elementos.append(tabla_distancias)
            elementos.append(Spacer(1, 0.3*inch))
            
            # ═══════════════════════════════════════════════════════════════
            # GRAFO DE LA RED CON FLUJOS
            # ═══════════════════════════════════════════════════════════════
            elementos.append(Paragraph("Diagrama de Red y Flujos", titulo_seccion))
            
            elementos.append(Paragraph(
                "El siguiente diagrama muestra la estructura de la red de evacuación con los flujos "
                "de personas entre nodos. Los nodos activos están resaltados y se muestran las "
                "cantidades de personas que transitan por cada conexión.",
                texto_intro
            ))
            
            # Crear grafo usando drawing de reportlab
            from reportlab.graphics.shapes import Drawing, Circle, Line, String, Rect, Polygon
            from reportlab.graphics import renderPDF
            
            # Calcular flujos agregados por arco
            flujos_por_arco = {}
            for (id_fam, h, i, j), cant in solucion.get('X', {}).items():
                personas = cant * h
                if (i, j) in flujos_por_arco:
                    flujos_por_arco[(i, j)] += personas
                else:
                    flujos_por_arco[(i, j)] = personas
            
            # Dimensiones del grafo
            ancho_grafo = 6*inch
            alto_grafo = 4*inch
            d = Drawing(ancho_grafo, alto_grafo)
            
            # Posiciones de nodos (layout en capas: A → R → F)
            posiciones = {}
            nodos_activos_real = solucion.get('nodos_activos_real', set())
            
            # Orígenes (A) a la izquierda
            y_inicial_a = alto_grafo - 0.5*inch
            espacio_y_a = (alto_grafo - 1*inch) / max(len(nodos_salida), 1)
            for idx, nodo in enumerate(sorted(nodos_salida)):
                posiciones[nodo] = (1*inch, y_inicial_a - idx * espacio_y_a)
            
            # Tránsitos (R) en el centro
            y_inicial_r = alto_grafo - 0.5*inch
            espacio_y_r = (alto_grafo - 1*inch) / max(len(nodos_transito), 1) if nodos_transito else 0
            for idx, nodo in enumerate(sorted(nodos_transito)):
                posiciones[nodo] = (3*inch, y_inicial_r - idx * espacio_y_r)
            
            # Refugios (F) a la derecha
            y_inicial_f = alto_grafo - 0.5*inch
            espacio_y_f = (alto_grafo - 1*inch) / max(len(nodos_llegada), 1)
            for idx, nodo in enumerate(sorted(nodos_llegada)):
                posiciones[nodo] = (5*inch, y_inicial_f - idx * espacio_y_f)
            
            # Dibujar arcos primero (para que queden debajo)
            for (origen, destino), personas in flujos_por_arco.items():
                if origen in posiciones and destino in posiciones:
                    x1, y1 = posiciones[origen]
                    x2, y2 = posiciones[destino]
                    
                    # Línea del arco
                    d.add(Line(x1, y1, x2, y2, 
                              strokeColor=colors.HexColor('#1976D2'),
                              strokeWidth=max(1, min(5, personas/10))))  # Grosor según flujo
                    
                    # Etiqueta con flujo
                    x_mid = (x1 + x2) / 2
                    y_mid = (y1 + y2) / 2 + 5
                    d.add(String(x_mid, y_mid, f"{personas}p",
                                fontSize=8, fillColor=colors.HexColor('#1976D2'),
                                textAnchor='middle'))
            
            # Dibujar nodos con formas según tipo
            radio_nodo = 0.15*inch
            for nodo, (x, y) in posiciones.items():
                # Determinar color según tipo y estado
                if nodo in nodos_activos_real:
                    if nodo in nodos_salida:
                        color_nodo = colors.HexColor('#4CAF50')  # Verde para orígenes activos
                    elif nodo in nodos_transito:
                        color_nodo = colors.HexColor('#FF9800')  # Naranja para tránsitos activos
                    else:
                        color_nodo = colors.HexColor('#2196F3')  # Azul para refugios activos
                else:
                    color_nodo = colors.HexColor('#BDBDBD')  # Gris para no utilizados
                
                # Dibujar forma según tipo de nodo
                
                if nodo in nodos_salida:
                    # CÍRCULO para orígenes (A)
                    d.add(Circle(x, y, radio_nodo, 
                               fillColor=color_nodo,
                               strokeColor=colors.black,
                               strokeWidth=1.5))
                
                elif nodo in nodos_transito:
                    # CUADRADO para tránsitos (R)
                    lado = radio_nodo * 1.4  # Cuadrado un poco más grande
                    d.add(Rect(x - lado, y - lado, lado * 2, lado * 2,
                              fillColor=color_nodo,
                              strokeColor=colors.black,
                              strokeWidth=1.5))
                
                else:  # nodos_llegada (refugios)
                    # ROMBO para refugios (F)
                    # Puntos del rombo: arriba, derecha, abajo, izquierda
                    tamano = radio_nodo * 1.5  # Rombo un poco más grande
                    puntos = [
                        x, y + tamano,      # Arriba
                        x + tamano, y,      # Derecha
                        x, y - tamano,      # Abajo
                        x - tamano, y       # Izquierda
                    ]
                    d.add(Polygon(puntos,
                                 fillColor=color_nodo,
                                 strokeColor=colors.black,
                                 strokeWidth=1.5))
                
                # Etiqueta del nodo
                d.add(String(x, y - 0.3*inch, nodo,
                            fontSize=10, fillColor=colors.black,
                            textAnchor='middle', fontName='Helvetica-Bold'))
                
                # Nombre de ubicación (truncado)
                nombre = nodos.get(nodo, {}).get('nombre', '')[:20]
                d.add(String(x, y - 0.45*inch, nombre,
                            fontSize=7, fillColor=colors.HexColor('#424242'),
                            textAnchor='middle'))
            
            # Leyenda con formas según tipo
            leyenda_y = 0.4*inch
            
            # Origen = Círculo verde
            d.add(Circle(0.5*inch, leyenda_y, 0.08*inch, 
                        fillColor=colors.HexColor('#4CAF50'), 
                        strokeColor=colors.black, strokeWidth=1))
            d.add(String(0.7*inch, leyenda_y - 0.03*inch, "Origen", fontSize=7))
            
            # Tránsito = Cuadrado naranja
            lado_ley = 0.07*inch
            d.add(Rect(1.5*inch - lado_ley, leyenda_y - lado_ley, lado_ley*2, lado_ley*2,
                      fillColor=colors.HexColor('#FF9800'), 
                      strokeColor=colors.black, strokeWidth=1))
            d.add(String(1.7*inch, leyenda_y - 0.03*inch, "Tránsito", fontSize=7))
            
            # Refugio = Rombo azul
            tamano_ley = 0.08*inch
            puntos_ley = [
                2.5*inch, leyenda_y + tamano_ley,      # Arriba
                2.5*inch + tamano_ley, leyenda_y,      # Derecha
                2.5*inch, leyenda_y - tamano_ley,      # Abajo
                2.5*inch - tamano_ley, leyenda_y       # Izquierda
            ]
            d.add(Polygon(puntos_ley,
                         fillColor=colors.HexColor('#2196F3'), 
                         strokeColor=colors.black, strokeWidth=1))
            d.add(String(2.7*inch, leyenda_y - 0.03*inch, "Refugio", fontSize=7))
            
            # No utilizado = Círculo gris
            d.add(Circle(3.6*inch, leyenda_y, 0.08*inch, 
                        fillColor=colors.HexColor('#BDBDBD'), 
                        strokeColor=colors.black, strokeWidth=1))
            d.add(String(3.8*inch, leyenda_y - 0.03*inch, "No utilizado", fontSize=7))
            
            # Agregar drawing al PDF
            elementos.append(d)
            elementos.append(PageBreak())
            
            # ═══════════════════════════════════════════════════════════════
            # RUTAS ÓPTIMAS DE EVACUACIÓN
            # ═══════════════════════════════════════════════════════════════
            elementos.append(Paragraph("4. RUTAS ÓPTIMAS DE EVACUACIÓN", titulo_seccion))
            
            total_pers_km = sum(
                r.get('distancia_km', 0) * r.get('personas', 0) 
                for r in solucion.get('rutas', {}).values()
            )
            
            elementos.append(Paragraph(
                f"El modelo ha generado {len(solucion.get('rutas', {}))} rutas óptimas que minimizan "
                f"el costo total de evacuación. El total de personas-kilómetro es de {total_pers_km:.2f} km, "
                f"lo que representa la métrica agregada de desplazamiento de la población.",
                texto_intro
            ))
            
            datos_rutas = [["#", "Tamaño", "Familias", "Personas", "Ruta", "Dist. (km)"]]
            
            for idx, ruta_info in enumerate(sorted(solucion.get('rutas', {}).values(), 
                                                   key=lambda x: x.get('id_ruta', 0)), 1):
                datos_rutas.append([
                    str(idx),
                    str(ruta_info.get('tamano_familia', '')),
                    str(ruta_info.get('familias', 0)),
                    str(ruta_info.get('personas', 0)),
                    ruta_info.get('ruta', '').replace('->', ' → '),
                    f"{ruta_info.get('distancia_km', 0):.2f}"
                ])
            
            tabla_rutas = Table(datos_rutas, colWidths=[0.4*inch, 0.6*inch, 0.7*inch, 0.7*inch, 2.8*inch, 0.9*inch])
            tabla_rutas.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1976D2')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 7),
                ('TOPPADDING', (0, 1), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 5),
            ]))
            elementos.append(tabla_rutas)
            elementos.append(Spacer(1, 0.2*inch))
            
            elementos.append(Paragraph(
                f"<b>Total Personas-Kilómetro:</b> {total_pers_km:.2f} km",
                texto_intro
            ))
            
            # ═══════════════════════════════════════════════════════════════
            # CONCLUSIONES Y RECOMENDACIONES
            # ═══════════════════════════════════════════════════════════════
            elementos.append(PageBreak())
            elementos.append(Paragraph("5. CONCLUSIONES Y RECOMENDACIONES", titulo_seccion))
            
            elementos.append(Paragraph(
                f"<b>Viabilidad de la Solución:</b> El modelo ha encontrado una solución óptima "
                f"({solucion.get('status', 'N/A')}) que garantiza la evacuación completa de todas las "
                f"personas en riesgo utilizando los recursos disponibles.",
                texto_intro
            ))
            
            elementos.append(Paragraph(
                f"<b>Utilización de Recursos:</b> De los {len(nodos)} nodos disponibles en la red, "
                f"{solucion.get('cantidad_nodos_activos', 0)} están siendo utilizados "
                f"en el plan óptimo. Esto indica una distribución eficiente de los flujos de evacuación.",
                texto_intro
            ))
            
            elementos.append(Paragraph(
                f"<b>Recomendaciones Operativas:</b>",
                texto_intro
            ))
            
            recomendaciones = [
                "Verificar la capacidad operativa de todos los nodos activos en el plan.",
                "Establecer protocolos de comunicación para cada ruta identificada.",
                "Considerar la integración con el Módulo II (Flota Vehicular) para determinar "
                "el número y tipo de vehículos necesarios.",
                "Realizar simulacros siguiendo las rutas óptimas identificadas.",
                "Mantener actualizada la información georeferenciada de todos los nodos."
            ]
            
            for rec in recomendaciones:
                elementos.append(Paragraph(f"• {rec}", texto_intro))
            
            elementos.append(Spacer(1, 0.3*inch))
            elementos.append(Paragraph(
                "<b>Nota:</b> Este informe corresponde al Módulo I (Planificación Determinista). "
                "Para un análisis completo del sistema de evacuación, se recomienda integrar con "
                "los módulos de Flota Vehicular (PII^D), Planificación Estocástica (PI^S) y "
                "Robustez (PII^R).",
                texto_intro
            ))
            
            # Construir PDF
            doc.build(elementos)
            
        except ImportError:
            # Fallback si reportlab no está disponible
            with open(ruta.replace('.pdf', '.txt'), 'w', encoding='utf-8') as f:
                f.write("="*80 + "\n")
                f.write("INFORME DE PLANIFICACIÓN DE EVACUACIÓN\n")
                f.write("Módulo I: Planificación Determinista (PI^D)\n")
                f.write("="*80 + "\n\n")
                f.write(f"Estado: {solucion.get('status', 'N/A')}\n")
                f.write(f"Costo Total: ${solucion.get('objetivo', 0):.2f}\n")
                f.write(f"Personas Evacuadas: {solucion.get('personas_evacuadas', 0)}\n")
                f.write(f"Rutas Generadas: {len(solucion.get('rutas', {}))}\n")
    
    def on_exportar(self, event):
        """Exporta la configuración a JSON/Excel"""
        dialogo = wx.FileDialog(
            self, "Guardar configuración",
            defaultFile="caso_determinista.json",
            wildcard="JSON (*.json)|*.json|Excel (*.xlsx)|*.xlsx",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        )
        
        if dialogo.ShowModal() == wx.ID_OK:
            ruta = dialogo.GetPath()
            
            # Recolectar datos
            datos = {
                'fecha': datetime.now().isoformat(),
                'modulo': 'Determinista',
                'version': 'v1.1',
                'nodos': self._recolectar_datos_nodos(),
                'familias': self._recolectar_datos_familias(),
                'costos_y_capacidades': self._recolectar_datos_capacidades()
            }
            
            # Calcular P automáticamente
            P = sum(h * cant for fam_str, cant in datos['familias'].items() 
                   for h_str in [fam_str.split(',')[0].strip('(')]
                   for h in [int(h_str)] if h_str.isdigit())
            datos['P_auto_calculado'] = P
            datos['nota'] = 'Las restricciones α, β, γ usan P automáticamente'
            
            if ruta.endswith('.json'):
                with open(ruta, 'w', encoding='utf-8') as f:
                    json.dump(datos, f, indent=2, ensure_ascii=False)
                wx.MessageBox(f"Configuración guardada en:\n{ruta}",
                             "Éxito", wx.OK | wx.ICON_INFORMATION)
            elif ruta.endswith('.xlsx'):
                self._exportar_excel(ruta, datos)
        
        dialogo.Destroy()
    
    def on_guardar_caso(self, event):
        """Guarda el caso completo en XLSX para abrirlo después"""
        dialogo = wx.FileDialog(
            self, "Guardar Caso Completo",
            wildcard="Archivo Excel (*.xlsx)|*.xlsx",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        )
        
        if dialogo.ShowModal() == wx.ID_OK:
            ruta = dialogo.GetPath()
            
            # Recolectar TODOS los datos
            datos = {
                'fecha': datetime.now().isoformat(),
                'modulo': 'Determinista',
                'version': VERSION,
                'nodos': self._recolectar_datos_nodos(),
                'familias': self._recolectar_datos_familias(),
                'costos_y_capacidades': self._recolectar_datos_capacidades()
            }
            
            # Calcular P
            P = sum(h * cant for key, cant in datos['familias'].items()
                   for h_str in [key.split(',')[0].strip('(')]
                   for h in [int(h_str)] if h_str.isdigit())
            datos['P_auto_calculado'] = P
            
            # Guardar en XLSX con todas las hojas
            self._guardar_caso_xlsx(ruta, datos)
            
            wx.MessageBox(f"✅ Caso guardado en:\n{ruta}\n\n"
                         f"Puede abrirlo con '📂 Abrir Caso'",
                         "Éxito", wx.OK | wx.ICON_INFORMATION)
        
        dialogo.Destroy()
    
    def on_abrir_caso(self, event):
        """Carga un caso guardado previamente desde XLSX"""
        dialogo = wx.FileDialog(
            self, "Abrir Caso Guardado",
            wildcard="Archivo Excel (*.xlsx)|*.xlsx",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        )
        
        if dialogo.ShowModal() == wx.ID_OK:
            ruta = dialogo.GetPath()
            
            try:
                self._cargar_caso_xlsx(ruta)
                wx.MessageBox(f"✅ Caso cargado exitosamente desde:\n{ruta}",
                             "Éxito", wx.OK | wx.ICON_INFORMATION)
            except Exception as e:
                wx.MessageBox(f"Error al cargar caso:\n{str(e)}",
                             "Error", wx.OK | wx.ICON_ERROR)
        
        dialogo.Destroy()
    
    def _guardar_caso_xlsx(self, ruta, datos):
        """Guarda caso completo en XLSX"""
        if not EXCEL_AVAILABLE:
            wx.MessageBox("openpyxl no disponible", "Error", wx.OK | wx.ICON_ERROR)
            return
        
        wb = openpyxl.Workbook()
        
        # Hoja 1: Nodos
        ws = wb.active
        ws.title = "Nodos"
        ws.append(["Nodo", "Tipo", "Nombre", "Latitud", "Longitud"])
        for nodo_id, info in datos['nodos'].items():
            ws.append([nodo_id, info['tipo'], info['nombre'],
                      info.get('lat', ''), info.get('lon', '')])
        
        # Hoja 2: Familias
        ws = wb.create_sheet("Familias")
        ws.append(["(h, origen)", "Cantidad"])
        for key, cant in datos['familias'].items():
            ws.append([key, cant])
        
        # Hoja 3: Costos
        ws = wb.create_sheet("Costos")
        ws.append(["Nodo", "Costo"])
        for nodo, costo in datos['costos_y_capacidades'].get('costos', {}).items():
            ws.append([nodo, costo])
        
        # Hoja 4: Capacidades
        ws = wb.create_sheet("Capacidades")
        ws.append(["Refugio", "Capacidad"])
        for ref, cap in datos['costos_y_capacidades'].get('capacidades', {}).items():
            ws.append([ref, cap])
        
        # Hoja 5: Info
        ws = wb.create_sheet("Info")
        ws.append(["Parámetro", "Valor"])
        ws.append(["Fecha", datos['fecha']])
        ws.append(["P", datos.get('P_auto_calculado', 0)])
        ws.append(["Versión", datos['version']])
        # Guardar costo por km
        try:
            costo_km = float(self.txt_costo_por_km.GetValue())
        except (ValueError, AttributeError):
            costo_km = 0.36
        ws.append(["Costo_por_km", costo_km])
        
        # Hoja 6: Conectividad (incluye distancias manuales)
        ws = wb.create_sheet("Conectividad")
        ws.append(["Origen", "Destino", "Conectado", "Distancia_Manual_km"])
        
        pares_guardados = set()
        for (origen, destino), chk in self.checkboxes_conectividad.items():
            conectado = 1 if chk.GetValue() else 0
            dist_manual = getattr(self, 'distancias_manuales', {}).get((origen, destino), "")
            ws.append([origen, destino, conectado, dist_manual if dist_manual else ""])
            pares_guardados.add((origen, destino))
        
        # Guardar distancias manuales que no estén en checkboxes
        for (origen, destino), dist in getattr(self, 'distancias_manuales', {}).items():
            if (origen, destino) not in pares_guardados and dist > 0:
                ws.append([origen, destino, 1, dist])
        
        # Hoja 7: Configuración de modo de distancias
        ws_config = wb.create_sheet("Config_Distancias")
        ws_config.append(["Parametro", "Valor"])
        modo_manual = hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue()
        ws_config.append(["ModoManual", 1 if modo_manual else 0])
        
        # Guardar tipo de ruta seleccionado
        tipo_ruta = self._get_tipo_ruta_seleccionado() if hasattr(self, '_get_tipo_ruta_seleccionado') else None
        ws_config.append(["TipoRuta", tipo_ruta if tipo_ruta else "ninguna"])
        
        wb.save(ruta)
    
    def _cargar_caso_xlsx(self, ruta):
        """Carga caso completo desde XLSX"""
        if not EXCEL_AVAILABLE:
            raise Exception("openpyxl no disponible")
        
        wb = openpyxl.load_workbook(ruta)
        
        # Limpiar grids actuales
        if self.grid_nodos.GetNumberRows() > 0:
            self.grid_nodos.DeleteRows(0, self.grid_nodos.GetNumberRows())
        
        # Cargar Nodos
        ws_nodos = wb["Nodos"]
        for fila in ws_nodos.iter_rows(min_row=2, values_only=True):
            if fila[0]:  # Si hay nodo_id
                row = self.grid_nodos.GetNumberRows()
                self.grid_nodos.AppendRows(1)
                self.grid_nodos.SetCellValue(row, 0, str(fila[0]))
                self.grid_nodos.SetCellValue(row, 1, str(fila[1]))
                self.grid_nodos.SetCellValue(row, 2, str(fila[2] or ''))
                self.grid_nodos.SetCellValue(row, 3, str(fila[3] or ''))
                self.grid_nodos.SetCellValue(row, 4, str(fila[4] or ''))
        
        # Actualizar familias desde nodos
        self._actualizar_grid_familias()
        
        # Cargar Familias
        ws_fam = wb["Familias"]
        for fila in ws_fam.iter_rows(min_row=2, values_only=True):
            if fila[0]:  # Si hay key
                key = fila[0]  # "(h, 'origen')"
                cant = fila[1]
                # Parsear key
                h_str = key.split(',')[0].strip('(')
                origen = key.split("'")[1]
                h = int(h_str)
                # Buscar fila de origen
                for row in range(self.grid_familias.GetNumberRows()):
                    if self.grid_familias.GetRowLabelValue(row) == origen:
                        col = h - 1  # h=1 → col=0
                        if col < self.grid_familias.GetNumberCols():
                            self.grid_familias.SetCellValue(row, col, str(cant))
                        break
        
        # Actualizar costos
        self.on_actualizar_costos(None)
        ws_costos = wb["Costos"]
        for fila in ws_costos.iter_rows(min_row=2, values_only=True):
            if fila[0]:
                nodo = str(fila[0])
                costo = fila[1]
                # Buscar nodo en grid_costos
                for row in range(self.grid_costos.GetNumberRows()):
                    if self.grid_costos.GetCellValue(row, 0) == nodo:
                        self.grid_costos.SetCellValue(row, 2, str(costo))
                        break
        
        # Actualizar capacidades
        self.on_actualizar_capacidades(None)
        ws_cap = wb["Capacidades"]
        for fila in ws_cap.iter_rows(min_row=2, values_only=True):
            if fila[0]:
                refugio = str(fila[0])
                cap = fila[1]
                # Buscar refugio en grid_capacidades
                for row in range(self.grid_capacidades.GetNumberRows()):
                    if self.grid_capacidades.GetCellValue(row, 0) == refugio:
                        self.grid_capacidades.SetCellValue(row, 1, str(cap))
                        break
        
        # Cargar Costo por km desde hoja Info
        try:
            if "Info" in wb.sheetnames:
                ws_info = wb["Info"]
                for fila in ws_info.iter_rows(min_row=2, values_only=True):
                    if fila[0] == "Costo_por_km" and fila[1] is not None:
                        self.txt_costo_por_km.SetValue(str(fila[1]))
                        break
        except Exception as e:
            print(f"Nota: No se pudo cargar costo por km: {e}")
        
        # Cargar Conectividad (incluye distancias manuales y modo)
        try:
            # Primero actualizar la matriz con los nodos cargados
            self.on_actualizar_matriz_conectividad()
            
            # Cargar configuración de modo si existe
            if "Config_Distancias" in wb.sheetnames:
                ws_config = wb["Config_Distancias"]
                for fila in ws_config.iter_rows(min_row=2, values_only=True):
                    if fila[0] == "ModoManual" and fila[1]:
                        if int(fila[1]) == 1 and hasattr(self, 'radio_dist_manual'):
                            self.radio_dist_manual.SetValue(True)
                            self._on_cambiar_modo_distancia()
                    elif fila[0] == "TipoRuta" and fila[1]:
                        tipo_ruta = str(fila[1])
                        if tipo_ruta == "rapida" and hasattr(self, 'chk_ruta_rapida'):
                            self.chk_ruta_rapida.SetValue(True)
                            self.chk_ruta_corta.SetValue(False)
                        elif tipo_ruta == "corta" and hasattr(self, 'chk_ruta_corta'):
                            self.chk_ruta_corta.SetValue(True)
                            self.chk_ruta_rapida.SetValue(False)
                    # Compatibilidad con formato antiguo
                    elif fila[0] == "RutasReales" and fila[1]:
                        if int(fila[1]) == 1 and hasattr(self, 'chk_ruta_rapida'):
                            self.chk_ruta_rapida.SetValue(True)
            
            # Luego cargar los valores de conectividad si existe la hoja
            if "Conectividad" in wb.sheetnames:
                ws_conect = wb["Conectividad"]
                conexiones_a_marcar = {}
                for fila in ws_conect.iter_rows(min_row=2, values_only=True):
                    if fila[0] and fila[1]:
                        origen = str(fila[0])
                        destino = str(fila[1])
                        conectado = int(fila[2]) if fila[2] else 0
                        
                        # Leer distancia manual si existe (columna 4)
                        dist_manual = None
                        if len(fila) > 3 and fila[3]:
                            try:
                                dist_manual = float(fila[3])
                            except:
                                pass
                        
                        if conectado:
                            conexiones_a_marcar[(origen, destino)] = True
                        
                        # Guardar distancia manual
                        if dist_manual and dist_manual > 0:
                            if not hasattr(self, 'distancias_manuales'):
                                self.distancias_manuales = {}
                            self.distancias_manuales[(origen, destino)] = dist_manual
                
                # Marcar las conexiones en los checkboxes
                for (origen, destino), chk in self.checkboxes_conectividad.items():
                    if (origen, destino) in conexiones_a_marcar:
                        chk.SetValue(True)
                
                # Actualizar grid de distancias si está en modo manual
                if hasattr(self, 'radio_dist_manual') and self.radio_dist_manual.GetValue():
                    self._actualizar_grid_distancias()
                
                # Actualizar etiqueta de estado
                n_conexiones = sum(1 for chk in self.checkboxes_conectividad.values() if chk.GetValue())
                self.label_estado_conectividad.SetLabel(
                    f"Estado: {n_conexiones} conexiones cargadas"
                )
        except Exception as e:
            print(f"Nota: No se pudo cargar conectividad: {e}")
    
    def _recolectar_datos_familias(self) -> Dict:
        """Recolecta datos de familias desde matriz Origen × Tamaño"""
        familias = {}
        for fila in range(self.grid_familias.GetNumberRows()):
            origen = self.grid_familias.GetRowLabelValue(fila)
            for col in range(self.grid_familias.GetNumberCols()):
                h = col + 1  # h=1, h=2, ...
                try:
                    cantidad = int(self.grid_familias.GetCellValue(fila, col))
                    if cantidad > 0:
                        familias[f"({h}, '{origen}')"] = cantidad
                except:
                    pass
        return familias
    
    def _recolectar_datos_capacidades(self) -> Dict:
        """Recolecta datos de costos y capacidades desde las tablas"""
        datos = {
            'costos': {},  # {nodo: costo} para R y F
            'capacidades': {},  # {refugio: capacidad} solo para F (π)
            'cap_flujo': {  # Capacidades de flujo α, β, γ por nodo
                'alpha': {},  # {nodo_A: capacidad}
                'beta': {},   # {nodo_R: capacidad}
                'gamma': {}   # {nodo_F: capacidad}
            }
        }
        
        # Leer desde tabla unificada grid_nodos_cap
        # Columnas: 0=Nodo, 1=Tipo, 2=Costo, 3=Cap.Flujo
        if hasattr(self, 'grid_nodos_cap'):
            for fila in range(self.grid_nodos_cap.GetNumberRows()):
                try:
                    nodo = self.grid_nodos_cap.GetCellValue(fila, 0)
                    tipo_str = self.grid_nodos_cap.GetCellValue(fila, 1)
                    costo_str = self.grid_nodos_cap.GetCellValue(fila, 2)
                    cap_str = self.grid_nodos_cap.GetCellValue(fila, 3)
                    
                    # Determinar tipo base (A, R, F)
                    if 'α' in tipo_str or 'salida' in tipo_str.lower():
                        tipo = 'A'
                    elif 'β' in tipo_str or 'tránsito' in tipo_str.lower():
                        tipo = 'R'
                    elif 'γ' in tipo_str or 'entrada' in tipo_str.lower():
                        tipo = 'F'
                    else:
                        tipo = tipo_str[0] if tipo_str else ''
                    
                    # Costos (solo R y F)
                    if tipo in ['R', 'F'] and costo_str and costo_str != '—':
                        try:
                            datos['costos'][nodo] = float(costo_str)
                        except:
                            pass
                    
                    # Capacidades de flujo
                    if cap_str:
                        try:
                            cap = int(cap_str)
                            if tipo == 'A':
                                datos['cap_flujo']['alpha'][nodo] = cap
                            elif tipo == 'R':
                                datos['cap_flujo']['beta'][nodo] = cap
                            elif tipo == 'F':
                                datos['cap_flujo']['gamma'][nodo] = cap
                        except:
                            pass
                except:
                    pass
        
        # Leer capacidades π (tabla separada de refugios)
        for fila in range(self.grid_capacidades.GetNumberRows()):
            try:
                refugio = self.grid_capacidades.GetCellValue(fila, 0)
                capacidad = int(self.grid_capacidades.GetCellValue(fila, 1))
                datos['capacidades'][refugio] = capacidad
            except:
                pass
        
        return datos
    
    def _exportar_excel(self, ruta: str, datos: Dict):
        """Exporta datos a Excel"""
        if not EXCEL_AVAILABLE:
            wx.MessageBox("openpyxl no disponible.\nInstalar: pip install openpyxl",
                         "Error", wx.OK | wx.ICON_ERROR)
            return
        
        wb = openpyxl.Workbook()
        
        # Hoja 1: Nodos
        ws_nodos = wb.active
        ws_nodos.title = "Nodos"
        ws_nodos.append(["Nodo", "Tipo", "Nombre", "Latitud", "Longitud"])
        
        for nodo_id, info in datos['nodos'].items():
            ws_nodos.append([
                nodo_id,
                info['tipo'],
                info['nombre'],
                info.get('lat', ''),
                info.get('lon', '')
            ])
        
        # Hoja 2: Familias
        ws_fam = wb.create_sheet("Familias")
        ws_fam.append(["Tamaño (h)", "Origen (ns)", "Cantidad"])
        
        for key, cant in datos['familias'].items():
            ws_fam.append([key, "", cant])
        
        # Hoja 3: Costos (R y F juntos)
        ws_costos = wb.create_sheet("Costos")
        ws_costos.append(["Nodo", "Costo"])
        
        costos = datos.get('costos_y_capacidades', {}).get('costos', {})
        for nodo, costo in costos.items():
            ws_costos.append([nodo, costo])
        
        # Hoja 4: Capacidades (solo F)
        ws_cap = wb.create_sheet("Capacidades")
        ws_cap.append(["Refugio", "Capacidad (π)"])
        
        caps = datos.get('costos_y_capacidades', {}).get('capacidades', {})
        for refugio, cap in caps.items():
            ws_cap.append([refugio, cap])
        
        # Hoja 5: Información del modelo
        ws_info = wb.create_sheet("Info")
        ws_info.append(["Parámetro", "Valor"])
        ws_info.append(["Fecha", datos.get('fecha', '')])
        ws_info.append(["P (total personas)", datos.get('P_auto_calculado', 'N/A')])
        ws_info.append(["Nota", datos.get('nota', '')])
        
        wb.save(ruta)
        wx.MessageBox(f"Excel guardado en:\n{ruta}", "Éxito",
                     wx.OK | wx.ICON_INFORMATION)

    def on_cerrar(self, event):
        """Cierra el diálogo de forma segura"""
        try:
            if self.IsModal():
                self.EndModal(wx.ID_CANCEL)
            else:
                self.Close()
        except:
            self.Destroy()

    def _abrir_modulo_piid(self):
        """Abre el diálogo del Módulo II (PII^D)"""
        # El botón solo se habilita después de resolver PI^D, así que los datos existen
        try:
            dlg = DialogoModuloPIID(self, self.solucion_pid, self.datos_pid)
            dlg.ShowModal()
            dlg.Destroy()
        except Exception as e:
            import traceback
            error_completo = traceback.format_exc()
            wx.MessageBox(f"Error al abrir PII^D:\n\n{error_completo}", 
                         "Error", wx.OK | wx.ICON_ERROR)

# ═══════════════════════════════════════════════════════════════════════════
# VENTANA PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

class DialogoModuloPIS(wx.Dialog):
    """
    Diálogo del Módulo III: Planificación Estocástica (PI^S).
    
    Recibe la solución de PII^D y permite:
    - Configurar escenarios de demanda incierta
    - Definir parámetros estocásticos (θ+, θ-, CVaR)
    - Resolver el modelo de programación estocástica
    - Pasar a PII^R con la solución robusta
    """
    
    def __init__(self, parent, solucion_piid: Dict, datos_piid: Dict):
        display = wx.Display()
        geometria = display.GetGeometry()
        ancho = int(geometria.width * 0.9)
        alto = int(geometria.height * 0.9)
        
        super().__init__(parent, title="MÓDULO III: Planificación Estocástica (PI^S)",
                        size=(ancho, alto))
        
        # ✅ Proteger contra None
        self.solucion_piid = solucion_piid if solucion_piid else {}
        self.datos_piid = datos_piid if datos_piid else {}
        self.solucion_pis = None
        self.modelo_pis = None
        
        # ✅ Extraer vehículos de la estructura anidada para acceso directo
        self.vehiculos_piid = self._extraer_vehiculos(self.datos_piid)
        
        self._crear_interfaz()
        self.Centre()
    
    def _extraer_vehiculos(self, datos):
        """Extrae vehículos de la estructura de datos de PII^D"""
        if not datos:
            return None
        
        # Buscar en nivel directo
        vehiculos = datos.get('vehiculos', None)
        if vehiculos:
            print(f"✅ Vehículos encontrados en nivel directo: {len(vehiculos)}")
            return vehiculos
        
        # Buscar en nivel anidado (datos_piid dentro de datos_piid)
        if 'datos_piid' in datos:
            vehiculos = datos['datos_piid'].get('vehiculos', None)
            if vehiculos:
                print(f"✅ Vehículos encontrados en nivel anidado: {len(vehiculos)}")
                return vehiculos
        
        # Buscar en parent (VentanaPrincipal)
        parent = self.GetParent()
        if parent and hasattr(parent, 'datos_piid') and parent.datos_piid:
            vehiculos = parent.datos_piid.get('vehiculos', None)
            if not vehiculos and 'datos_piid' in parent.datos_piid:
                vehiculos = parent.datos_piid['datos_piid'].get('vehiculos', None)
            if vehiculos:
                print(f"✅ Vehículos encontrados en VentanaPrincipal: {len(vehiculos)}")
                return vehiculos
        
        print("⚠️ No se encontraron vehículos de PII^D")
        return None
    
    def _crear_interfaz(self):
        """Crea la interfaz del módulo PI^S"""
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="🎲 MÓDULO III: PLANIFICACIÓN ESTOCÁSTICA (PI^S)")
        font = wx.Font(14, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font)
        titulo.SetForegroundColour(wx.Colour(241, 196, 15))  # COLOR_ADVERTENCIA
        sizer.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 15)
        
        # Info de PII^D (congelado)
        info_text = (
            f"📊 Datos de entrada desde PII^D:\n\n"
            f"Makespan: {self.solucion_piid.get('makespan', 'N/A')} unidades\n"
            f"Costo total: ${self.solucion_piid.get('costo_total', 0):.2f}\n"
            f"Vehículos usados: {self.solucion_piid.get('vehiculos_usados', 0)}"
        )
        info_panel = wx.StaticText(panel, label=info_text)
        info_panel.SetBackgroundColour(wx.Colour(236, 240, 241))
        sizer.Add(info_panel, 0, wx.ALL | wx.EXPAND, 10)
        
        # Notebook
        notebook = wx.Notebook(panel)
        # 🔧 FIX: guardar referencia para acceder desde _on_cambio_pestana_pis
        self.notebook_pis = notebook
        
        # Pestaña 1: Escenarios
        panel_escenarios = self._crear_panel_escenarios(notebook)
        notebook.AddPage(panel_escenarios, "📊 Escenarios")
        
        # Pestaña 2: Parámetros
        panel_params = self._crear_panel_parametros(notebook)
        notebook.AddPage(panel_params, "⚙️ Parámetros")
        
        # Pestaña 3: Resultados
        self.panel_resultados = self._crear_panel_resultados(notebook)
        notebook.AddPage(self.panel_resultados, "📈 Resultados")
        
        # 🔧 FIX: refrescar cobertura cuando se abre pestaña Parámetros
        notebook.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self._on_cambio_pestana_pis)
        
        sizer.Add(notebook, 1, wx.EXPAND | wx.ALL, 10)
        
        # Botones
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_resolver = wx.Button(panel, label="⚡ RESOLVER PI^S")
        btn_resolver.SetBackgroundColour(wx.Colour(46, 204, 113))  # COLOR_EXITO
        btn_resolver.SetForegroundColour(wx.WHITE)
        font_btn = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        btn_resolver.SetFont(font_btn)
        btn_resolver.Bind(wx.EVT_BUTTON, self.on_resolver)
        
        # ✅ Botón PII^R deshabilitado hasta resolver PI^S
        self.btn_piir = wx.Button(panel, label="➡️ Abrir PII^R")
        self.btn_piir.Bind(wx.EVT_BUTTON, self.on_abrir_piir)
        self.btn_piir.SetBackgroundColour(wx.Colour(155, 89, 182))
        self.btn_piir.SetForegroundColour(wx.WHITE)
        self.btn_piir.Enable(False)
        self.btn_piir.SetToolTip("Resuelva PI^S primero")
        
        btn_exportar = wx.Button(panel, label="📊 Exportar Resultados")
        btn_exportar.Bind(wx.EVT_BUTTON, self.on_exportar)
        
        btn_cerrar = wx.Button(panel, wx.ID_CANCEL, "🚪 Cerrar")
        
        sizer_botones.AddStretchSpacer()
        sizer_botones.Add(btn_resolver, 0, wx.RIGHT, 10)
        sizer_botones.Add(self.btn_piir, 0, wx.RIGHT, 10)
        sizer_botones.Add(btn_exportar, 0, wx.RIGHT, 10)
        sizer_botones.Add(btn_cerrar, 0)
        
        sizer.Add(sizer_botones, 0, wx.ALL | wx.EXPAND, 15)
        panel.SetSizer(sizer)
        
        # ✅ Cargar resultados previos si existen
        self._cargar_resultados_previos()
    
    def _crear_panel_escenarios(self, parent):
        """Panel de configuración de escenarios"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        info = wx.StaticText(panel, 
                            label="Defina los escenarios de demanda incierta.\n"
                                  "Los factores se multiplican por la demanda nominal de PI^D.")
        sizer.Add(info, 0, wx.ALL, 10)
        
        # Tipo de escenarios
        sizer_tipo = wx.BoxSizer(wx.HORIZONTAL)
        label_tipo = wx.StaticText(panel, label="Tipo de escenarios:")
        self.choice_tipo = wx.Choice(panel, choices=["Discreto", "Uniforme", "Triangular"])
        self.choice_tipo.SetSelection(0)
        sizer_tipo.Add(label_tipo, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_tipo.Add(self.choice_tipo, 0)
        sizer.Add(sizer_tipo, 0, wx.ALL, 10)
        
        # Control de número de escenarios
        sizer_control = wx.BoxSizer(wx.HORIZONTAL)
        label_n = wx.StaticText(panel, label="Número de escenarios:")
        self.spin_escenarios = wx.SpinCtrl(panel, value="3", min=1, max=20)
        self.spin_escenarios.Bind(wx.EVT_SPINCTRL, self.on_cambiar_n_escenarios)
        sizer_control.Add(label_n, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_control.Add(self.spin_escenarios, 0)
        sizer.Add(sizer_control, 0, wx.ALL, 10)
        
        # Variación
        sizer_var = wx.BoxSizer(wx.HORIZONTAL)
        label_var = wx.StaticText(panel, label="Variación (%):")
        self.text_variacion = wx.TextCtrl(panel, value="20", size=(60, -1))
        sizer_var.Add(label_var, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        sizer_var.Add(self.text_variacion, 0)
        sizer.Add(sizer_var, 0, wx.ALL, 10)
        
        # Grid de escenarios
        self.grid_escenarios = wx.grid.Grid(panel)
        self.grid_escenarios.CreateGrid(3, 3)
        self.grid_escenarios.SetColLabelValue(0, "Escenario")
        self.grid_escenarios.SetColLabelValue(1, "Probabilidad")
        self.grid_escenarios.SetColLabelValue(2, "Factor Demanda")
        
        # Datos iniciales
        self._actualizar_grid_escenarios()
        
        sizer.Add(self.grid_escenarios, 1, wx.EXPAND | wx.ALL, 10)
        
        # ═══════════════════════════════════════════════════════════════════
        # BOTONES: GENERADOR, IMPORTAR Y LIMPIAR
        # ═══════════════════════════════════════════════════════════════════
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        # Botón 1: Abrir módulo generador de escenarios de huracán
        self.btn_abrir_generador = wx.Button(
            panel, 
            label="🌀 Abrir Generador de Escenarios de Huracán"
        )
        self.btn_abrir_generador.SetToolTip(
            "Abre el Módulo de Generación de Escenarios de Huracán (PyQt6).\n"
            "Allí podrá generar escenarios basados en análisis histórico ML,\n"
            "exportarlos como JSON y luego importarlos aquí."
        )
        self.btn_abrir_generador.Bind(wx.EVT_BUTTON, self.on_abrir_generador_huracan)
        
        # Botón 2: Importar escenarios desde JSON
        self.btn_importar_huracan = wx.Button(
            panel, 
            label="📥 Importar Escenarios (JSON)"
        )
        self.btn_importar_huracan.SetToolTip(
            "Importa escenarios generados por el Módulo de Generación de Escenarios.\n"
            "Formato esperado: scenarios_PIS.json con campos probability y demand_factor."
        )
        self.btn_importar_huracan.Bind(wx.EVT_BUTTON, self.on_importar_escenarios_huracan)
        
        # Botón 3: Limpiar grid
        self.btn_limpiar_grid = wx.Button(panel, label="🗑️ Limpiar Grid")
        self.btn_limpiar_grid.SetToolTip("Resetea el grid a valores por defecto (3 escenarios discretos)")
        self.btn_limpiar_grid.Bind(wx.EVT_BUTTON, self.on_limpiar_grid_escenarios)
        
        sizer_botones.Add(self.btn_abrir_generador, 0, wx.RIGHT, 10)
        sizer_botones.Add(self.btn_importar_huracan, 0, wx.RIGHT, 10)
        sizer_botones.Add(self.btn_limpiar_grid, 0)
        
        sizer.Add(sizer_botones, 0, wx.ALL | wx.ALIGN_CENTER, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _calcular_cobertura_maxima_teorica(self):
        """
        ─── PARCHE: cota teórica ρ_max para evitar infactibilidad ───
        
        Calcula ρ_max = min(cota_amplificacion, cota_estructural):
        
            Cota A (amplificación temporal):  ρ ≤ 1 / γ_max
            Cota B (insuficiencia estructural): ρ ≤ Σπ / (γ_max · D_nominal)
        
        donde:
            Σπ        = capacidad total de refugios
            γ_max     = factor de demanda del escenario más pesimista (≥1)
            D_nominal = demanda nominal (sin amplificación de escenario)
        
        Razonamiento:
        - Si pides cobertura ρ y el escenario peor amplifica γ_max, debes
          satisfacer ρ·γ_max·D_nominal personas (no ρ·D_nominal).
        - Cota A: para que ρ·γ_max ≤ 1 (cobertura efectiva ≤ 100% de la nominal),
          se requiere ρ ≤ 1/γ_max. Esta es la cota natural de "amplificación".
        - Cota B: si Σπ < D_nominal, los refugios no alcanzan ni siquiera para
          la demanda nominal. Entonces ρ debe respetar también ρ ≤ Σπ/(γ_max·D_nom).
        - La cota efectiva es el mínimo de ambas.
        
        Casos de referencia:
        - Σπ ≥ D_nom (refugios suficientes): domina A → ρ_max = 1/γ_max
            * γ_max=1.41 → ρ_max = 70.92%
            * γ_max=1.20 → ρ_max = 83.33%
        - Σπ = 0.7·D_nom (refugios cortos): domina B → ρ_max = 0.7/γ_max
        
        Se aplica margen de 5% al sugerido para holgura numérica.
        Devuelve None si no hay datos suficientes.
        """
        try:
            pid_data = self.datos_piid.get('datos_pid', {}) if self.datos_piid else {}
            
            # 1) D_nominal (demanda total nominal)
            idf_nominal = pid_data.get('idf', {})
            if not idf_nominal:
                return None
            D_nominal = sum(h * cant for (_, h, _), cant in idf_nominal.items())
            if D_nominal <= 0:
                return None
            
            # 2) Σπ (capacidad total refugios)
            sum_pi = 0
            cap_raw = pid_data.get('capacidades', {})
            if cap_raw:
                sample = next(iter(cap_raw.keys()), None)
                if isinstance(sample, tuple):
                    sum_pi = sum(v for k, v in cap_raw.items() 
                                 if k[0] == 'pi' and v < float('inf'))
                else:
                    sum_pi = sum(cap_raw.get('capacidades', {}).values())
            if sum_pi <= 0:
                return None
            
            # ═══════════════════════════════════════════════════════════════
            # 🚀 PARCHE B — γ_max desde escenarios MEEP/MGEA/PI^S
            # ─────────────────────────────────────────────────────────────
            # PRIORIDAD DE FUENTES (de más físicamente fundamentado a fallback):
            # 
            # 1) self.solucion_pis['escenarios'] con campos de PI^S resuelto
            #    - Cada escenario tiene 'fi' (demanda absoluta amplificada).
            #    - Derivamos factor_efectivo = Σ(h·fi_s) / Σ(h·fi_nominal)
            #    - Si MEEP corrió, fi_s incorpora eta_s naturalmente.
            # 
            # 2) Escenarios con campo 'demand_factor' o 'eta_s' explícito
            #    (cuando vienen importados desde JSON MEEP/MGEA)
            # 
            # 3) Grid manual del usuario (col 2 = factor demanda)
            # 
            # 4) text_variacion (default 20% → γ=1.2)
            # ═══════════════════════════════════════════════════════════════
            gamma_max = None
            fuente_gamma = "ninguna"
            
            # ─── PRIORIDAD 1: derivar de fi_s en escenarios PI^S ya resueltos ───
            try:
                sol_pis = getattr(self, 'solucion_pis', None) or \
                          getattr(self, 'datos_piid', {}).get('solucion_pis', {})
                if isinstance(sol_pis, dict):
                    escenarios_pis = sol_pis.get('escenarios', [])
                    if escenarios_pis and idf_nominal:
                        # idf_nominal usa (id_f, h, ns); fi_s en PI^S usa (h, ns)
                        # Calculamos D_nominal con el mismo agrupamiento (por h)
                        D_nom_check = sum(h * c for (_, h, _), c in idf_nominal.items())
                        if D_nom_check > 0:
                            factores_derivados = []
                            for esc in escenarios_pis:
                                fi_s = esc.get('fi', {}) if isinstance(esc, dict) else None
                                if fi_s:
                                    # fi_s puede tener claves (h, ns) o (id_f, h, ns)
                                    D_s = 0
                                    for k_fi, v_fi in fi_s.items():
                                        if isinstance(k_fi, tuple):
                                            if len(k_fi) == 2:        # (h, ns)
                                                h_fi = k_fi[0]
                                            elif len(k_fi) == 3:      # (id_f, h, ns)
                                                h_fi = k_fi[1]
                                            else:
                                                continue
                                            try:
                                                D_s += int(h_fi) * float(v_fi)
                                            except (TypeError, ValueError):
                                                continue
                                    if D_s > 0:
                                        factores_derivados.append(D_s / D_nom_check)
                            if factores_derivados:
                                gamma_max = max(factores_derivados)
                                fuente_gamma = "PI^S resuelto (derivado de fi_s)"
            except Exception as _e_fis:
                pass
            
            # ─── PRIORIDAD 2: escenarios con demand_factor/eta_s explícitos ───
            if gamma_max is None:
                try:
                    sol_pis = getattr(self, 'solucion_pis', None) or {}
                    if isinstance(sol_pis, dict):
                        escenarios_pis = sol_pis.get('escenarios', [])
                        factores_meep = []
                        for esc in escenarios_pis:
                            if isinstance(esc, dict):
                                # Buscar varios alias del factor de demanda físico
                                f_esc = (esc.get('demand_factor')
                                         or esc.get('eta_s')
                                         or esc.get('factor_demanda'))
                                if f_esc is not None:
                                    try:
                                        f_val = float(f_esc)
                                        if f_val > 0:
                                            factores_meep.append(f_val)
                                    except (TypeError, ValueError):
                                        pass
                        if factores_meep:
                            gamma_max = max(factores_meep)
                            fuente_gamma = "MEEP/MGEA (demand_factor explícito)"
                except Exception:
                    pass
            
            # ─── PRIORIDAD 3: lectura del grid manual ───
            if gamma_max is None:
                try:
                    if hasattr(self, 'grid_escenarios') and self.grid_escenarios:
                        n_rows = self.grid_escenarios.GetNumberRows()
                        factores = []
                        for i in range(n_rows):
                            try:
                                f = float(self.grid_escenarios.GetCellValue(i, 2))
                                if f > 0:
                                    factores.append(f)
                            except (ValueError, TypeError):
                                pass
                        if factores:
                            gamma_max = max(factores)
                            fuente_gamma = "grid manual (columna factor)"
                except Exception:
                    pass
            
            # ─── PRIORIDAD 4: text_variacion (default 20%) ───
            if gamma_max is None or gamma_max <= 1.0:
                try:
                    if hasattr(self, 'text_variacion'):
                        var = float(self.text_variacion.GetValue()) / 100.0
                        gamma_max = 1.0 + max(var, 0.0)
                        fuente_gamma = "text_variacion (fallback)"
                except Exception:
                    pass
            
            # Garantía final: nunca dejar gamma_max en None
            if gamma_max is None or gamma_max <= 0:
                gamma_max = 1.20  # default 20%
                fuente_gamma = "default 20% (último fallback)"
            
            print(f"   📐 γ_max = {gamma_max:.3f}  (fuente: {fuente_gamma})")
            # ─── FIN PARCHE B ───
            
            # 4) Cota teórica correcta: min de dos cotas
            # 
            # Cota A (amplificación temporal): ρ ≤ 1/γ_max
            #   Si pides ρ y γ_max amplifica la demanda, debes cubrir ρ·γ_max·D_nom.
            #   Para que eso sea ≤ D_nom (tomando D_nom como referencia base):
            #   ρ·γ_max ≤ 1  →  ρ ≤ 1/γ_max
            # 
            # Cota B (insuficiencia estructural): ρ ≤ Σπ / (γ_max · D_nom)
            #   Para que la demanda amplificada quepa en los refugios:
            #   ρ·γ_max·D_nom ≤ Σπ  →  ρ ≤ Σπ/(γ_max·D_nom)
            # 
            # Cota verdadera = min(A, B), donde:
            # - Si Σπ ≥ D_nom: domina A (1/γ_max es la restrictiva)
            # - Si Σπ < D_nom: domina B (la falta de refugios es restrictiva)
            cota_amplificacion = 1.0 / gamma_max if gamma_max > 0 else 1.0
            cota_estructural = sum_pi / (gamma_max * D_nominal) if (gamma_max * D_nominal) > 0 else 1.0
            rho_max_teorico = min(cota_amplificacion, cota_estructural)
            rho_max_teorico = min(rho_max_teorico, 1.0)  # cap absoluto en 100%
            
            # ρ_sugerido: aplicar 5% de margen de seguridad (sin capar artificialmente)
            margen_seguridad = 0.05
            rho_sugerido = max(0.0, rho_max_teorico * (1.0 - margen_seguridad))
            
            # Identificar cuál cota domina
            if cota_amplificacion <= cota_estructural:
                cota_dominante = 'amplificacion'
            else:
                cota_dominante = 'estructural'
            
            return {
                'rho_max_teorico': rho_max_teorico,
                'rho_sugerido': rho_sugerido,
                'sum_pi': sum_pi,
                'D_nominal': D_nominal,
                'gamma_max': gamma_max,
                'cota_amplificacion': cota_amplificacion,
                'cota_estructural': cota_estructural,
                'cota_dominante': cota_dominante,
                'fuente_gamma': fuente_gamma,
            }
        except Exception as e:
            print(f"   ⚠️ No se pudo calcular cobertura máxima teórica: {e}")
            return None
    
    def on_recalcular_cobertura(self, event=None):
        """
        🔧 FIX: Botón para recalcular cobertura mínima manualmente.
        
        Flujo:
        1. Recalcula γ_max desde escenarios actuales (MEEP, MGEA, manual)
        2. Recalcula cotas A/B y ρ_max efectivo
        3. Actualiza el campo "Cobertura mínima" con el nuevo default sugerido
        4. Actualiza el texto verde con la nueva cota
        """
        cob_calc = self._calcular_cobertura_maxima_teorica()
        if cob_calc is None:
            wx.MessageBox(
                "No se pudo calcular cobertura máxima.\n"
                "Verifique que haya escenarios y datos PI^D válidos.",
                "Aviso", wx.OK | wx.ICON_WARNING
            )
            return
        
        # Actualizar campo "Cobertura mínima"
        try:
            cobertura_actual_str = self.controles["Cobertura mínima:"].GetValue().strip()
            cobertura_actual = float(cobertura_actual_str) if cobertura_actual_str else 0.95
        except (ValueError, TypeError, KeyError):
            cobertura_actual = 0.95
        
        rho_max = cob_calc['rho_max_teorico']
        rho_sugerido = cob_calc['rho_sugerido']
        
        # Si la cobertura actual excede la cota teórica, actualizar al sugerido
        # Si está dentro del rango, dejar el valor del usuario
        cambio_msg = ""
        if cobertura_actual > rho_max:
            try:
                self.controles["Cobertura mínima:"].SetValue(f"{rho_sugerido:.3f}")
                cambio_msg = (
                    f"\n⚠️ Cobertura actual ({cobertura_actual*100:.2f}%) > ρ_max ({rho_max*100:.2f}%)\n"
                    f"   Actualizada a default sugerido: {rho_sugerido*100:.2f}%"
                )
            except Exception:
                pass
        else:
            cambio_msg = (
                f"\n✅ Cobertura actual ({cobertura_actual*100:.2f}%) está dentro de ρ_max "
                f"({rho_max*100:.2f}%)\n"
                f"   No se modifica el valor del usuario."
            )
        
        # Refrescar texto verde
        self._refrescar_cota_lbl(cob_calc)
        
        # Mensaje al usuario
        msg = (
            f"🔄 Cobertura recalculada\n\n"
            f"γ_max = {cob_calc['gamma_max']:.3f} ({cob_calc['fuente_gamma']})\n"
            f"D_nominal = {cob_calc['D_nominal']:,}\n"
            f"Σπ = {cob_calc['sum_pi']:,}\n\n"
            f"Cota A (amplificación): {cob_calc['cota_amplificacion']*100:.2f}%\n"
            f"Cota B (estructural):   {cob_calc['cota_estructural']*100:.2f}%\n"
            f"Cota dominante: {cob_calc['cota_dominante']}\n\n"
            f"ρ_max efectivo: {rho_max*100:.2f}%\n"
            f"Default sugerido: {rho_sugerido*100:.2f}%"
            f"{cambio_msg}"
        )
        wx.MessageBox(msg, "Cobertura recalculada", wx.OK | wx.ICON_INFORMATION)
        print(f"\n🔄 Cobertura recalculada: γ_max={cob_calc['gamma_max']:.3f}, "
              f"ρ_max={rho_max*100:.2f}%, sugerido={rho_sugerido*100:.2f}%")
    
    def _refrescar_cota_lbl(self, cob_calc):
        """
        🔧 FIX: Actualiza el texto verde de la cota teórica.
        Llamado desde on_recalcular_cobertura y desde _on_cambio_pestana_pis.
        """
        if not hasattr(self, '_cota_lbl') or self._cota_lbl is None:
            return
        
        try:
            cota_amp = cob_calc.get('cota_amplificacion', 1.0/cob_calc['gamma_max'])
            cota_est = cob_calc.get('cota_estructural',
                                    cob_calc['sum_pi']/(cob_calc['gamma_max']*cob_calc['D_nominal']))
            dom = cob_calc.get('cota_dominante', 'amplificacion')
            fuente_gamma_txt = cob_calc.get('fuente_gamma', 'desconocida')
            
            marca_amp = " ◄ DOMINA" if dom == 'amplificacion' else ""
            marca_est = " ◄ DOMINA" if dom == 'estructural' else ""
            
            cota_txt = (
                f"📐 COBERTURA MÁXIMA TEÓRICA (cota anticipada):\n"
                f"   γ_max = {cob_calc['gamma_max']:.3f}  (fuente: {fuente_gamma_txt})\n"
                f"   • Cota A (amplificación):  ρ ≤ 1/γ_max = "
                f"1/{cob_calc['gamma_max']:.2f} = {cota_amp*100:.2f}%{marca_amp}\n"
                f"   • Cota B (estructural):   ρ ≤ Σπ/(γ_max·D_nom) = "
                f"{cob_calc['sum_pi']}/({cob_calc['gamma_max']:.2f}×"
                f"{cob_calc['D_nominal']}) = {cota_est*100:.2f}%{marca_est}\n"
                f"   → ρ_max efectivo = min(A, B) = {cob_calc['rho_max_teorico']*100:.2f}%\n"
                f"   → Default sugerido (con 5% margen): "
                f"{cob_calc['rho_sugerido']*100:.2f}%\n"
                f"   Si pides más, el modelo recortará automáticamente."
            )
            self._cota_lbl.SetLabel(cota_txt)
            self._cota_lbl.SetForegroundColour(wx.Colour(0, 100, 0))
            
            # Forzar redibujado
            try:
                parent = self._cota_lbl.GetParent()
                parent.Layout()
                parent.Refresh()
                parent.Update()
            except Exception:
                pass
        except Exception as e:
            print(f"   ⚠️ _refrescar_cota_lbl falló: {e}")
    
    def _on_cambio_pestana_pis(self, event):
        """
        🔧 FIX: cada vez que el usuario abre pestaña Parámetros, refrescar cobertura.
        """
        try:
            page_idx = event.GetSelection()
            if page_idx >= 0 and hasattr(self, 'notebook_pis'):
                page_text = self.notebook_pis.GetPageText(page_idx)
                if "Parámetros" in page_text:
                    cob_calc = self._calcular_cobertura_maxima_teorica()
                    if cob_calc is not None:
                        self._refrescar_cota_lbl(cob_calc)
                        # NO actualizar el campo "Cobertura mínima" automáticamente
                        # (eso lo hace solo el botón manual o si excede ρ_max)
                        try:
                            cob_actual = float(self.controles["Cobertura mínima:"].GetValue() or '0.95')
                            if cob_actual > cob_calc['rho_max_teorico']:
                                self.controles["Cobertura mínima:"].SetValue(
                                    f"{cob_calc['rho_sugerido']:.3f}"
                                )
                                print(f"   📐 Cobertura ajustada al cambiar a Parámetros: "
                                      f"{cob_actual*100:.2f}% → {cob_calc['rho_sugerido']*100:.2f}%")
                        except Exception:
                            pass
        except Exception as _e:
            pass
        event.Skip()
    
    def _crear_panel_parametros(self, parent):
        """Panel de parámetros estocásticos"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        info = wx.StaticText(panel, label="Parámetros del modelo estocástico")
        sizer.Add(info, 0, wx.ALL, 10)
        
        # ─── PARCHE: calcular cobertura sugerida según γ_max y Σπ ───
        cob_calc = self._calcular_cobertura_maxima_teorica()
        if cob_calc is not None:
            cob_default = f"{cob_calc['rho_sugerido']:.3f}"
        else:
            cob_default = "0.95"
        # ─── FIN PARCHE ───
        
        # Formulario
        form_sizer = wx.FlexGridSizer(6, 2, 15, 20)
        form_sizer.AddGrowableCol(1)
        
        self.controles = {}
        params = [
            ("Penalización déficit (θ+):", "10000.0"),
            ("Penalización exceso (θ-):", "100.0"),
            ("Costo transporte (c):", "1.0"),
            ("Cobertura mínima:", cob_default),
            ("Tiempo límite (s):", "300"),
            ("Verbose:", "True")
        ]
        
        for lbl, val in params:
            label = wx.StaticText(panel, label=lbl)
            if lbl == "Verbose:":
                ctrl = wx.CheckBox(panel)
                ctrl.SetValue(True)
            else:
                ctrl = wx.TextCtrl(panel, value=val)
            form_sizer.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            form_sizer.Add(ctrl, 1, wx.EXPAND)
            self.controles[lbl] = ctrl
        
        sizer.Add(form_sizer, 0, wx.EXPAND | wx.ALL, 20)
        
        # ─── PARCHE: Mostrar cota teórica como referencia visual ───
        if cob_calc is not None:
            # Determinar cuál cota es la dominante para destacarla
            cota_amp = cob_calc.get('cota_amplificacion', 1.0/cob_calc['gamma_max'])
            cota_est = cob_calc.get('cota_estructural', 
                                    cob_calc['sum_pi']/(cob_calc['gamma_max']*cob_calc['D_nominal']))
            dom = cob_calc.get('cota_dominante', 'amplificacion')
            fuente_gamma_txt = cob_calc.get('fuente_gamma', 'desconocida')
            
            marca_amp = " ◄ DOMINA" if dom == 'amplificacion' else ""
            marca_est = " ◄ DOMINA" if dom == 'estructural' else ""
            
            cota_txt = (
                f"📐 COBERTURA MÁXIMA TEÓRICA (cota anticipada):\n"
                f"   γ_max = {cob_calc['gamma_max']:.3f}  (fuente: {fuente_gamma_txt})\n"
                f"   • Cota A (amplificación):  ρ ≤ 1/γ_max = "
                f"1/{cob_calc['gamma_max']:.2f} = {cota_amp*100:.2f}%{marca_amp}\n"
                f"   • Cota B (estructural):   ρ ≤ Σπ/(γ_max·D_nom) = "
                f"{cob_calc['sum_pi']}/({cob_calc['gamma_max']:.2f}×"
                f"{cob_calc['D_nominal']}) = {cota_est*100:.2f}%{marca_est}\n"
                f"   → ρ_max efectivo = min(A, B) = {cob_calc['rho_max_teorico']*100:.2f}%\n"
                f"   → Default sugerido (con 5% margen): "
                f"{cob_calc['rho_sugerido']*100:.2f}%\n"
                f"   Si pides más, el modelo recortará automáticamente."
            )
            cota_lbl = wx.StaticText(panel, label=cota_txt)
            cota_lbl.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, 
                                     wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
            cota_lbl.SetForegroundColour(wx.Colour(0, 100, 0))
            sizer.Add(cota_lbl, 0, wx.ALL, 15)
            # 🔧 FIX: guardar referencia para poder refrescarlo después
            self._cota_lbl = cota_lbl
        else:
            # Aún así crear el label con texto vacío para poder rellenar después
            self._cota_lbl = wx.StaticText(panel, label="")
            self._cota_lbl.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT,
                                            wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
            self._cota_lbl.SetForegroundColour(wx.Colour(0, 100, 0))
            sizer.Add(self._cota_lbl, 0, wx.ALL, 15)
        # ─── FIN PARCHE ───
        
        # 🔧 FIX: botón para recalcular cobertura manualmente
        btn_recalcular = wx.Button(panel, label="🔄 Recalcular cobertura desde escenarios")
        btn_recalcular.SetBackgroundColour(wx.Colour(255, 240, 200))
        btn_recalcular.SetToolTip(
            "Recalcula γ_max desde los escenarios actuales (MEEP, MGEA, manual)\n"
            "y actualiza:\n"
            "  • Cobertura mínima sugerida\n"
            "  • Cota teórica ρ_max\n"
            "Útil tras cambiar familias, π, o cargar nuevos escenarios."
        )
        btn_recalcular.Bind(wx.EVT_BUTTON, self.on_recalcular_cobertura)
        sizer.Add(btn_recalcular, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        
        # Nota explicativa
        nota = wx.StaticText(panel,
                            label="💡 Notas:\n"
                                  "• θ+ penaliza NO evacuar (déficit)\n"
                                  "• θ- penaliza SOBRE-evacuar (exceso)\n"
                                  "• θ+ >> θ- garantiza prioridad a evacuar")
        nota.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_ITALIC, wx.FONTWEIGHT_NORMAL))
        sizer.Add(nota, 0, wx.ALL, 20)
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_resultados(self, parent):
        """Panel de resultados"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        self.text_resultados = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP)
        font_mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.text_resultados.SetFont(font_mono)
        self.text_resultados.SetValue("Los resultados aparecerán aquí después de resolver el modelo PI^S...\n")
        
        sizer.Add(self.text_resultados, 1, wx.EXPAND | wx.ALL, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _cargar_resultados_previos(self):
        """Carga resultados previos si existen en VentanaPrincipal"""
        ventana_principal = self.GetParent()
        if ventana_principal and hasattr(ventana_principal, 'solucion_pis') and ventana_principal.solucion_pis:
            # Hay resultados previos - mostrarlos
            self.solucion_pis = ventana_principal.solucion_pis
            self.modelo_pis = getattr(ventana_principal, 'modelo_pis', None)
            self._mostrar_resultados(self.solucion_pis)
            # Habilitar botón PII^R
            if hasattr(self, 'btn_piir'):
                self.btn_piir.Enable(True)
                self.btn_piir.SetToolTip("Abrir módulo de flota robusta")
            print("✅ Resultados PI^S previos cargados")
    
    def _actualizar_grid_escenarios(self):
        """
        Actualiza el grid de escenarios según el tipo seleccionado.
        
        LÓGICA DE AUTOGENERACIÓN:
        - Si n_esc <= 3: Comportamiento estándar (discreto, uniforme, triangular)
        - Si n_esc > 3: 
          * Primeros 3: Pesimista (ω1), Nominal (ω2), Optimista (ω3)
          * Restantes: Alternativo_1, Alternativo_2, ...
          * Probabilidades: Proporción 1:2:1 para primeros 3 + equitativas para alternativos
          * Factores primeros 3: 1.2, 1.0, 0.8
          * Factores alternativos: 10% menor que el menor de los 3 primeros (0.8 - 0.1 = 0.70)
        """
        n_esc = self.spin_escenarios.GetValue()
        
        # Ajustar filas
        current_rows = self.grid_escenarios.GetNumberRows()
        if n_esc > current_rows:
            self.grid_escenarios.AppendRows(n_esc - current_rows)
        elif n_esc < current_rows:
            self.grid_escenarios.DeleteRows(n_esc, current_rows - n_esc)
        
        tipo = self.choice_tipo.GetStringSelection()
        
        # ═══════════════════════════════════════════════════════════════════
        # CASO 1: n_esc > 3 → AUTOGENERACIÓN CON ALTERNATIVOS
        # ═══════════════════════════════════════════════════════════════════
        if n_esc > 3:
            # Factores de los primeros 3 escenarios base
            factores_base = [1.2, 1.0, 0.8]  # Pesimista, Nominal, Optimista
            nombres_base = ["ω1 (pesimista)", "ω2 (nominal)", "ω3 (optimista)"]
            
            # Factor para alternativos: 10% menor que el menor de los base
            factor_min_base = min(factores_base)  # 0.8
            factor_alternativo = factor_min_base - 0.1  # 0.70
            
            # Calcular probabilidades que sumen 1.0
            # Proporción: 1:2:1 para base + 1 para cada alternativo
            n_alternativos = n_esc - 3
            total_unidades = 1 + 2 + 1 + n_alternativos  # 4 + n_alt
            
            prob_pesimista = 1.0 / total_unidades
            prob_nominal = 2.0 / total_unidades
            prob_optimista = 1.0 / total_unidades
            prob_alternativo = 1.0 / total_unidades
            
            # Llenar primeros 3 escenarios base
            probs_base = [prob_pesimista, prob_nominal, prob_optimista]
            
            for i in range(3):
                self.grid_escenarios.SetCellValue(i, 0, nombres_base[i])
                self.grid_escenarios.SetReadOnly(i, 0, False)
                self.grid_escenarios.SetCellValue(i, 1, f"{probs_base[i]:.3f}")
                self.grid_escenarios.SetCellValue(i, 2, f"{factores_base[i]:.3f}")
            
            # Llenar escenarios alternativos (del 4 en adelante)
            for i in range(3, n_esc):
                idx_alternativo = i - 3 + 1  # 1, 2, 3, ...
                nombre_alt = f"Alternativo_{idx_alternativo}"
                
                self.grid_escenarios.SetCellValue(i, 0, nombre_alt)
                self.grid_escenarios.SetReadOnly(i, 0, False)
                self.grid_escenarios.SetCellValue(i, 1, f"{prob_alternativo:.3f}")
                self.grid_escenarios.SetCellValue(i, 2, f"{factor_alternativo:.3f}")
            
            # Log de autogeneración
            print(f"\n   🔄 Autogeneración de {n_esc} escenarios:")
            print(f"      Base (3): {nombres_base}")
            print(f"      Alternativos ({n_alternativos}): {[f'Alternativo_{j+1}' for j in range(n_alternativos)]}")
            print(f"      Probabilidades suman: {3*prob_pesimista + n_alternativos*prob_alternativo:.6f}")
            print(f"      Factor alternativos: {factor_alternativo:.2f} (10% < {factor_min_base:.2f})")
        
        # ═══════════════════════════════════════════════════════════════════
        # CASO 2: n_esc <= 3 → COMPORTAMIENTO ESTÁNDAR
        # ═══════════════════════════════════════════════════════════════════
        elif tipo == "Discreto":
            # Pesimista, Nominal, Optimista
            probs = [0.25, 0.50, 0.25]
            factores = [1.2, 1.0, 0.8]
            nombres = ["ω1 (pesimista)", "ω2 (nominal)", "ω3 (optimista)"]
            
            for i in range(min(3, n_esc)):
                self.grid_escenarios.SetCellValue(i, 0, nombres[i])
                self.grid_escenarios.SetReadOnly(i, 0, False)
                self.grid_escenarios.SetCellValue(i, 1, f"{probs[i]:.3f}")
                self.grid_escenarios.SetCellValue(i, 2, f"{factores[i]:.3f}")
        
        elif tipo == "Uniforme":
            prob = 1.0 / n_esc
            for i in range(n_esc):
                self.grid_escenarios.SetCellValue(i, 0, f"ω{i+1}")
                self.grid_escenarios.SetReadOnly(i, 0, False)
                self.grid_escenarios.SetCellValue(i, 1, f"{prob:.3f}")
                factor = 0.8 + i * 0.4 / (n_esc - 1) if n_esc > 1 else 1.0
                self.grid_escenarios.SetCellValue(i, 2, f"{factor:.3f}")
        
        elif tipo == "Triangular":
            # Distribución triangular con mayor peso al centro
            if n_esc == 1:
                probs = [1.0]
                factores = [1.0]
            elif n_esc == 2:
                probs = [0.4, 0.6]
                factores = [0.9, 1.1]
            elif n_esc == 3:
                probs = [0.25, 0.50, 0.25]
                factores = [0.8, 1.0, 1.2]
            
            for i in range(n_esc):
                self.grid_escenarios.SetCellValue(i, 0, f"ω{i+1}")
                self.grid_escenarios.SetReadOnly(i, 0, False)
                self.grid_escenarios.SetCellValue(i, 1, f"{probs[i]:.3f}")
                self.grid_escenarios.SetCellValue(i, 2, f"{factores[i]:.3f}")
        
        self.grid_escenarios.ForceRefresh()
    
    def on_cambiar_n_escenarios(self, event):
        """Handler cuando cambia el número de escenarios"""
        self._actualizar_grid_escenarios()
    
    def on_abrir_generador_huracan(self, event):
        """
        Abre el Módulo de Generación de Escenarios de Huracán.
        Usa subprocess para ejecutar ModuloGeneradorEscenarios.py
        """
        # Buscar el archivo ModuloGeneradorEscenarios.py
        dir_actual = os.path.dirname(os.path.abspath(__file__))
        archivo_generador = os.path.join(dir_actual, "ModuloGeneradorEscenarios.py")
        
        if not os.path.exists(archivo_generador):
            wx.MessageBox(
                f"No se encontró el archivo:\n{archivo_generador}\n\n"
                f"Asegúrese de que ModuloGeneradorEscenarios.py esté en la misma carpeta que Interfaz.py",
                "Archivo no encontrado",
                wx.OK | wx.ICON_ERROR
            )
            return
        
        try:
            # Abrir el módulo generador en un proceso separado
            print(f"\n🌀 Abriendo Módulo de Generación de Escenarios de Huracán...")
            print(f"   Archivo: {archivo_generador}")
            
            # Usar subprocess.Popen para no bloquear la interfaz
            if sys.platform.startswith('win'):
                # Windows
                subprocess.Popen([sys.executable, archivo_generador], 
                               creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                # Linux/Mac
                subprocess.Popen([sys.executable, archivo_generador])
            
            print(f"   ✅ Módulo generador abierto exitosamente")
            print(f"\n   📋 INSTRUCCIONES:")
            print(f"   1. En el módulo generador, seleccione un huracán")
            print(f"   2. Configure región y horizonte temporal")
            print(f"   3. Genere escenarios con el método ML de su elección")
            print(f"   4. Presione 'Exportar PI^S (JSON)' y guarde el archivo")
            print(f"   5. Vuelva a esta interfaz y presione 'Importar Escenarios (JSON)'")
            print(f"   6. Seleccione el archivo JSON exportado\n")
            
            # Mensaje informativo al usuario
            wx.MessageBox(
                "✅ Módulo de Generación de Escenarios abierto.\n\n"
                "PASOS A SEGUIR:\n"
                "1. Seleccione un huracán (ej: IRMA, MARÍA)\n"
                "2. Configure región y horizonte temporal\n"
                "3. Genere escenarios con el método ML\n"
                "4. Exporte como JSON (botón 'Exportar PI^S')\n"
                "5. Vuelva aquí y presione 'Importar Escenarios'\n"
                "6. Seleccione el archivo JSON exportado",
                "Módulo Generador Abierto",
                wx.OK | wx.ICON_INFORMATION
            )
            
        except Exception as e:
            wx.MessageBox(
                f"Error al abrir el módulo generador:\n{str(e)}\n\n"
                f"Asegúrese de que:\n"
                f"• Python esté en el PATH\n"
                f"• PyQt6 esté instalado (pip install PyQt6)\n"
                f"• GeneradorEscenariosHuracan.py esté disponible",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
    
    def on_importar_escenarios_huracan(self, event):
        """
        Importa escenarios desde JSON generado por ModuloGeneradorEscenarios.
        
        Formato esperado:
        {
          "n_scenarios": N,
          "hurricane": "NOMBRE",
          "year": YYYY,
          "region": "...",
          "horizon_hours": HH,
          "scenarios": [
            {"label": "...", "probability": 0.XX, "demand_factor": X.XX, ...},
            ...
          ]
        }
        """
        # Abrir diálogo de selección de archivo
        dlg = wx.FileDialog(
            self,
            message="Seleccionar archivo de escenarios de huracán",
            defaultDir=os.getcwd(),
            defaultFile="scenarios_PIS.json",
            wildcard="JSON files (*.json)|*.json|All files (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        )
        
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        
        filepath = dlg.GetPath()
        dlg.Destroy()
        
        try:
            # Leer JSON
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Validar estructura
            if 'scenarios' not in data:
                wx.MessageBox(
                    "El archivo JSON no contiene el campo 'scenarios'.\n"
                    "Asegúrese de usar un archivo generado por el Módulo de Escenarios.",
                    "Error de formato",
                    wx.OK | wx.ICON_ERROR
                )
                return
            
            scenarios = data['scenarios']
            n_scenarios = len(scenarios)
            
            if n_scenarios == 0:
                wx.MessageBox(
                    "El archivo no contiene escenarios.",
                    "Sin datos",
                    wx.OK | wx.ICON_WARNING
                )
                return
            
            if n_scenarios > 20:
                wx.MessageBox(
                    f"El archivo contiene {n_scenarios} escenarios.\n"
                    f"La interfaz actual soporta máximo 20.\n"
                    f"Se importarán solo los primeros 20.",
                    "Advertencia",
                    wx.OK | wx.ICON_WARNING
                )
                scenarios = scenarios[:20]
                n_scenarios = 20
            
            # ═══════════════════════════════════════════════════════════════
            # ACTUALIZAR GRID CON ESCENARIOS IMPORTADOS
            # ═══════════════════════════════════════════════════════════════
            
            # 1. Actualizar spin control
            self.spin_escenarios.SetValue(n_scenarios)
            
            # 2. Ajustar número de filas en el grid
            current_rows = self.grid_escenarios.GetNumberRows()
            if n_scenarios > current_rows:
                self.grid_escenarios.AppendRows(n_scenarios - current_rows)
            elif n_scenarios < current_rows:
                self.grid_escenarios.DeleteRows(n_scenarios, current_rows - n_scenarios)
            
            # 3. Llenar grid con datos importados
            print("\n" + "="*80)
            print("📥 IMPORTANDO ESCENARIOS DE HURACÁN")
            print("="*80)
            print(f"   Archivo: {os.path.basename(filepath)}")
            print(f"   Huracán: {data.get('hurricane', 'N/A')} {data.get('year', '')}")
            print(f"   Región: {data.get('region', 'N/A')}")
            print(f"   Horizonte: {data.get('horizon_hours', 'N/A')}h")
            print(f"   Escenarios: {n_scenarios}")
            print()
            
            for i, scenario in enumerate(scenarios):
                # Columna 0: Nombre del escenario
                label = scenario.get('label', f"ω{i+1}")
                self.grid_escenarios.SetCellValue(i, 0, label)
                self.grid_escenarios.SetReadOnly(i, 0, False)  # Permitir edición
                
                # Columna 1: Probabilidad
                prob = scenario.get('probability', 1.0 / n_scenarios)
                self.grid_escenarios.SetCellValue(i, 1, f"{prob:.3f}")
                
                # Columna 2: Factor de demanda
                # Si el JSON tiene demand_factor, usarlo; sino calcular automáticamente
                if 'demand_factor' in scenario:
                    factor = scenario['demand_factor']
                else:
                    # Calcular factor basado en probabilidad
                    # Estrategia: escenarios con alta probabilidad → factor cercano a 1.0
                    #             escenarios con baja probabilidad → factor alto (peor caso)
                    if prob > 0.4:
                        factor = 1.0  # Nominal
                    elif prob > 0.2:
                        factor = 1.1  # Ligeramente alto
                    else:
                        factor = 1.2  # Alto (peor caso poco probable)
                
                self.grid_escenarios.SetCellValue(i, 2, f"{factor:.3f}")
                
                print(f"   [{i+1}] {label}: prob={prob:.3f}, factor={factor:.3f}")
            
            # Normalizar probabilidades si no suman 1.0
            suma_probs = sum(float(self.grid_escenarios.GetCellValue(i, 1)) 
                            for i in range(n_scenarios))
            
            if abs(suma_probs - 1.0) > 0.01:
                print(f"\n   ⚠️  Suma de probabilidades: {suma_probs:.6f}")
                print(f"   ⚠️  Normalizando a 1.0...")
                
                for i in range(n_scenarios):
                    prob_old = float(self.grid_escenarios.GetCellValue(i, 1))
                    prob_new = prob_old / suma_probs
                    self.grid_escenarios.SetCellValue(i, 1, f"{prob_new:.3f}")
            
            print(f"\n   ✅ {n_scenarios} escenarios importados exitosamente")
            print("   ℹ️  Puede editar los valores manualmente antes de resolver")
            print("="*80 + "\n")
            
            # Forzar actualización visual
            self.grid_escenarios.ForceRefresh()
            
            # Mensaje al usuario
            wx.MessageBox(
                f"✅ Importados {n_scenarios} escenarios del huracán {data.get('hurricane', 'N/A')}\n\n"
                f"Región: {data.get('region', 'N/A')}\n"
                f"Horizonte: {data.get('horizon_hours', 'N/A')}h\n\n"
                f"Los escenarios están listos en el grid.\n"
                f"Puede editarlos manualmente o presionar 'Resolver' directamente.",
                "Importación exitosa",
                wx.OK | wx.ICON_INFORMATION
            )
            
        except json.JSONDecodeError as e:
            wx.MessageBox(
                f"Error al leer el archivo JSON:\n{str(e)}\n\n"
                f"Asegúrese de que el archivo tenga formato JSON válido.",
                "Error de formato",
                wx.OK | wx.ICON_ERROR
            )
        except Exception as e:
            wx.MessageBox(
                f"Error al importar escenarios:\n{str(e)}",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
    
    def on_limpiar_grid_escenarios(self, event):
        """Limpia el grid y lo resetea a valores por defecto"""
        respuesta = wx.MessageBox(
            "¿Desea limpiar el grid de escenarios y volver a los valores por defecto?",
            "Confirmar limpieza",
            wx.YES_NO | wx.ICON_QUESTION
        )
        
        if respuesta == wx.YES:
            # Resetear a 3 escenarios discretos por defecto
            self.spin_escenarios.SetValue(3)
            self.choice_tipo.SetSelection(0)  # Discreto
            self._actualizar_grid_escenarios()
            
            print("\n   🗑️  Grid de escenarios limpiado (vuelto a valores por defecto)")
    
    def on_resolver(self, event):
        """Resuelve el modelo PI^S"""
        # ─── PARCHE OPCIÓN B: Confirmar edición pendiente en grids ───
        for grid_attr in ('grid_escenarios', 'grid_distancias', 'grid_familias',
                          'grid_nodos_cap', 'grid_capacidades', 'grid_nodos',
                          'grid_vehiculos'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        # ─── FIN PARCHE OPCIÓN B ───
        try:
            import sys
            import os
            
            # Mostrar diálogo de progreso
            dlg_progreso = wx.ProgressDialog(
                "Resolviendo PI^S",
                "Inicializando...",
                maximum=100,
                parent=self,
                style=wx.PD_APP_MODAL | wx.PD_AUTO_HIDE | wx.PD_ELAPSED_TIME
            )
            
            dlg_progreso.Update(10, "Importando módulo PI_Estoc_Esc...")
            
            # Agregar directorio al path
            dir_actual = os.path.dirname(os.path.abspath(__file__))
            if dir_actual not in sys.path:
                sys.path.insert(0, dir_actual)
            
            from PI_Estoc_Esc import ModeloEstocasticoPI_TwoStage
            
            dlg_progreso.Update(20, "Creando modelo estocástico...")
            
            # Crear modelo
            self.modelo_pis = ModeloEstocasticoPI_TwoStage()
            
            # Obtener datos de PI^D original
            pid_data = self.datos_piid.get('datos_pid', {})
            nodos_salida = pid_data.get('nodos_salida', [])
            nodos_transito = pid_data.get('nodos_transito', [])
            nodos_llegada = pid_data.get('nodos_llegada', [])
            arcos = pid_data.get('arcos', {})
            idf_nominal = pid_data.get('idf', {})
            capacidades_raw = pid_data.get('capacidades', {})
            
            # ✅ CORREGIDO: Validar formato de capacidades
            if capacidades_raw:
                sample_key = next(iter(capacidades_raw.keys()), None)
                if isinstance(sample_key, tuple):
                    # Ya está en formato correcto {('tipo', nodo): cap, ...}
                    capacidades = capacidades_raw
                    print(f"   ✅ Capacidades en formato correcto: {len(capacidades)} entradas")
                else:
                    # Formato antiguo (costos_cap raw) - transformar
                    print("   ⚠️ Capacidades en formato antiguo, transformando...")
                    capacidades = {}
                    if 'capacidades' in capacidades_raw:
                        for refugio, cap in capacidades_raw['capacidades'].items():
                            capacidades[('pi', refugio)] = cap
                    if 'cap_flujo' in capacidades_raw:
                        cap_flujo = capacidades_raw['cap_flujo']
                        for nodo, cap in cap_flujo.get('alpha', {}).items():
                            capacidades[('alpha', nodo)] = cap
                        for nodo, cap in cap_flujo.get('beta', {}).items():
                            capacidades[('beta', nodo)] = cap
                        for nodo, cap in cap_flujo.get('gamma', {}).items():
                            capacidades[('gamma', nodo)] = cap
                    print(f"   ✅ Capacidades transformadas: {len(capacidades)} entradas")
            else:
                capacidades = {}
                print("   ⚠️ No se encontraron capacidades en datos de PI^D")
            
            dlg_progreso.Update(30, "Generando escenarios...")
            
            # Obtener configuración de escenarios
            n_esc = self.spin_escenarios.GetValue()
            tipo = self.choice_tipo.GetStringSelection().lower()
            variacion = float(self.text_variacion.GetValue()) / 100.0
            
            # Preparar fi_nominal desde IDF
            fi_nominal = {}
            for (id_f, h, ns), cantidad in idf_nominal.items():
                key = (h, ns)
                if key not in fi_nominal:
                    fi_nominal[key] = 0
                fi_nominal[key] += cantidad
            
            # ═══════════════════════════════════════════════════════════════════
            # ✅ CORRECCIÓN QUIRÚRGICA: LEER VALORES DEL GRID
            # ═══════════════════════════════════════════════════════════════════
            print("\n" + "="*80)
            print("📊 LEYENDO ESCENARIOS DEL GRID DE LA INTERFAZ")
            print("="*80)
            
            escenarios_personalizados = []
            for i in range(n_esc):
                try:
                    nombre = self.grid_escenarios.GetCellValue(i, 0)
                    prob_str = self.grid_escenarios.GetCellValue(i, 1)
                    factor_str = self.grid_escenarios.GetCellValue(i, 2)
                    
                    # Convertir a float, con valores por defecto si hay error
                    prob = float(prob_str) if prob_str else (1.0 / n_esc)
                    factor = float(factor_str) if factor_str else 1.0
                    
                    escenarios_personalizados.append({
                        'nombre': nombre if nombre else f'ω{i+1}',
                        'probabilidad': prob,
                        'factor_demanda': factor
                    })
                    
                    print(f"   Escenario {i+1}: {nombre} → prob={prob:.3f}, factor={factor:.3f}")
                    
                except (ValueError, IndexError) as e:
                    print(f"   ⚠️ Error leyendo escenario {i+1}: {e}, usando valores por defecto")
                    escenarios_personalizados.append({
                        'nombre': f'ω{i+1}',
                        'probabilidad': 1.0 / n_esc,
                        'factor_demanda': 1.0
                    })
            
            # Verificar suma de probabilidades
            suma_probs = sum(esc['probabilidad'] for esc in escenarios_personalizados)
            print(f"\n   Suma de probabilidades (antes de normalizar): {suma_probs:.6f}")
            
            if abs(suma_probs - 1.0) > 0.01:
                print(f"   ⚠️ Probabilidades serán normalizadas a 1.0")
            
            print(f"   ✅ {len(escenarios_personalizados)} escenarios leídos del grid")
            print("="*80 + "\n")
            
            # Generar escenarios CON datos personalizados del grid
            self.modelo_pis.generar_escenarios_demanda(
                fi_nominal=fi_nominal,
                tipo=tipo,
                num_scenarios=n_esc,
                variacion=variacion,
                escenarios_custom=escenarios_personalizados  # ← NUEVO PARÁMETRO
            )
            
            dlg_progreso.Update(50, "Resolviendo modelo estocástico...")
            
            # Obtener parámetros
            theta_plus = float(self.controles["Penalización déficit (θ+):"].GetValue())
            theta_minus = float(self.controles["Penalización exceso (θ-):"].GetValue())
            c = float(self.controles["Costo transporte (c):"].GetValue())
            cobertura = float(self.controles["Cobertura mínima:"].GetValue())
            verbose = self.controles["Verbose:"].GetValue()
            
            # ─── PARCHE: Autorecorte de cobertura según cota teórica ───
            # ρ_max = min(1/γ_max, Σπ/(γ_max·D_nominal))
            # Si la cobertura solicitada excede ρ_max, recortar automáticamente
            # para evitar infactibilidad. Acepta también valores en porcentaje.
            if cobertura > 1.0:
                if cobertura <= 100.0:
                    print(f"   ⚠️ Cobertura {cobertura} interpretada como % → {cobertura/100:.4f}")
                    cobertura = cobertura / 100.0
                else:
                    cobertura = 0.95  # fallback seguro
            
            cob_calc = self._calcular_cobertura_maxima_teorica()
            if cob_calc is not None:
                rho_max = cob_calc['rho_max_teorico']
                if cobertura > rho_max:
                    cob_recortada = max(0.0, rho_max * 0.95)  # 5% de holgura
                    cota_a = cob_calc.get('cota_amplificacion', 1.0)
                    cota_b = cob_calc.get('cota_estructural', 1.0)
                    dom = cob_calc.get('cota_dominante', 'amplificacion')
                    print(f"\n⚠️  RECORTE AUTOMÁTICO DE COBERTURA")
                    print(f"   Solicitada:                    {cobertura*100:.2f}%")
                    print(f"   Cota A (amplificación 1/γ_max): {cota_a*100:.2f}%")
                    print(f"   Cota B (Σπ/(γ_max·D_nom)):     {cota_b*100:.2f}%")
                    print(f"   Domina: {dom.upper()}")
                    print(f"   → ρ_max = min(A,B) = {rho_max*100:.2f}%")
                    print(f"   → Recortada a {cob_recortada*100:.2f}% "
                          f"(con 5% de holgura)")
                    cobertura = cob_recortada
            # ─── FIN PARCHE ───
            
            # Obtener costos de nodos desde datos de PI^D
            # ✅ CORREGIDO: Buscar en pid_data (que viene de datos_piid['datos_pid'])
            costos_nodos = {}
            if 'costos_cap' in pid_data:
                costos_nodos = pid_data['costos_cap'].get('costos', {})
            elif 'capacidades' in pid_data:
                cap_dict = pid_data.get('capacidades', {})
                if isinstance(cap_dict, dict) and 'costos' in cap_dict:
                    costos_nodos = cap_dict.get('costos', {})
            
            if costos_nodos:
                print(f"   ✅ Costos de nodos encontrados: {len(costos_nodos)} nodos")
            
            # Resolver
            solucion = self.modelo_pis.resolver_estocastico(
                nodos_salida=nodos_salida,
                nodos_transito=nodos_transito,
                nodos_llegada=nodos_llegada,
                arcos=arcos,
                capacidades=capacidades,
                c=c,
                theta_plus=theta_plus,
                theta_minus=theta_minus,
                cobertura_minima=cobertura,
                verbose=verbose,
                costos_nodos=costos_nodos
            )
            
            dlg_progreso.Update(90, "Procesando resultados...")
            
            # Guardar solución
            self.solucion_pis = solucion
            
            # ══════════════════════════════════════════════════════════════
            # GUARDA CONTRA INFACTIBILIDAD
            # ══════════════════════════════════════════════════════════════
            if solucion is None:
                dlg_progreso.Destroy()
                wx.MessageBox(
                    "El modelo estocástico resultó INFACTIBLE.\n\n"
                    "Causa probable: la demanda del escenario pesimista\n"
                    "excede la capacidad total de refugios (Σπ),\n"
                    "haciendo imposible la cobertura mínima solicitada.\n\n"
                    "Sugerencias:\n"
                    "• Reducir cobertura mínima\n"
                    "• Aumentar capacidad de refugios\n"
                    "• Reducir variación de escenarios",
                    "Modelo Infactible",
                    wx.OK | wx.ICON_WARNING
                )
                return
            
            # ══════════════════════════════════════════════════════════════
            # CONSTRUIR RUTAS DE PRIMERA ETAPA (algoritmo DFS)
            # ══════════════════════════════════════════════════════════════
            if hasattr(self.modelo_pis, 'construir_rutas'):
                try:
                    self.modelo_pis.construir_rutas()
                    print(f"   ✅ Rutas construidas: {len(getattr(self.modelo_pis, 'rutas', {}))}")
                except Exception as e:
                    print(f"   ⚠️ Error construyendo rutas: {e}")
            
            # ══════════════════════════════════════════════════════════════
            # ENRIQUECER solución con datos de escenarios desde el modelo
            # ══════════════════════════════════════════════════════════════
            if hasattr(self.modelo_pis, 'scenarios'):
                self.solucion_pis['escenarios'] = self.modelo_pis.scenarios
            if hasattr(self.modelo_pis, 'cantidades_por_escenario'):
                self.solucion_pis['cantidades_por_escenario'] = self.modelo_pis.cantidades_por_escenario
            
            # Guardar parámetros theta
            self.solucion_pis['theta_plus'] = theta_plus
            self.solucion_pis['theta_minus'] = theta_minus
            
            # Calcular costos por escenario
            if hasattr(self.modelo_pis, 'scenarios') and 'X' in solucion:
                costos_por_escenario = []
                costo_op = solucion.get('costo_transporte', 0) + solucion.get('costo_fijo', 0)
                
                for s, esc in enumerate(self.modelo_pis.scenarios):
                    deficit = sum(v for (s_idx, ns), v in solucion.get('delta_plus', {}).items() if s_idx == s)
                    exceso = sum(v for (s_idx, ns), v in solucion.get('delta_minus', {}).items() if s_idx == s)
                    costo_recurso = theta_plus * deficit + theta_minus * exceso
                    costos_por_escenario.append(costo_op + costo_recurso)
                
                self.solucion_pis['costos_por_escenario'] = costos_por_escenario
            
            # Calcular personas evacuadas
            personas_evacuadas = 0
            for (id_fam, h, i, j), flujo in solucion.get('X', {}).items():
                if flujo > 0 and j.startswith('F'):
                    personas_evacuadas += h * flujo
            self.solucion_pis['personas_evacuadas'] = int(personas_evacuadas)
            
            print(f"   ✅ Datos de escenarios enriquecidos: {len(self.solucion_pis.get('escenarios', []))} escenarios")
            
            # ✅ CRÍTICO: Llamar a seleccionar_solucion_robusta()
            print("\n" + "="*80)
            print("📊 SELECCIONANDO SOLUCIÓN ROBUSTA GANADORA")
            print("="*80)
            
            # ✅ Resolver modelo nominal para comparación
            # IMPORTANTE: resolver_nominal() solo acepta: fi_nominal, nodos, arcos, capacidades, c
            solucion_nominal = self.modelo_pis.resolver_nominal(
                fi_nominal=fi_nominal,
                nodos_salida=nodos_salida,
                nodos_transito=nodos_transito,
                nodos_llegada=nodos_llegada,
                arcos=arcos,
                capacidades=capacidades,
                c=c
            )
            
            # ✅ Seleccionar solución robusta
            solucion_robusta = self.modelo_pis.seleccionar_solucion_robusta()
            
            if solucion_robusta:
                print(f"\n✅ Solución robusta seleccionada: {solucion_robusta.get('tipo_solucion', 'N/A')}")
                print(f"   E[Z]: ${solucion_robusta.get('valor_criterio', 0):.2f}")
            else:
                print("\n⚠️  No se pudo seleccionar solución robusta")
            
            # Mostrar resultados
            self._mostrar_resultados(solucion)
            
            dlg_progreso.Update(100, "Completado")
            dlg_progreso.Destroy()
            
            # ✅ Guardar datos
            ventana_principal = self.GetParent()
            ventana_principal.solucion_pis = self.solucion_pis
            ventana_principal.modelo_pis = self.modelo_pis
            
            # ✅ Asegurar que datos_piid tenga vehículos accesibles
            datos_piid_final = self.datos_piid.copy() if self.datos_piid else {}
            if self.vehiculos_piid and 'vehiculos' not in datos_piid_final:
                datos_piid_final['vehiculos'] = self.vehiculos_piid
            ventana_principal.datos_piid = datos_piid_final
            
            print(f"✅ Datos PI^S guardados en ventana_principal")
            if self.vehiculos_piid:
                print(f"   Vehículos incluidos: {len(self.vehiculos_piid)}")
            
            # ✅ Habilitar botón PII^R
            if hasattr(self, 'btn_piir'):
                self.btn_piir.Enable(True)
                self.btn_piir.SetToolTip("Abrir módulo de flota robusta")
            
            # ✅ Mostrar éxito
            wx.MessageBox(
                f"✅ PI^S resuelto exitosamente\n\n"
                f"Status: {solucion.get('status', 'N/A')}\n"
                f"E[Z]: ${solucion.get('costo_total', 0):.2f}\n"
                f"Tiempo: {solucion.get('tiempo', 0):.2f}s",
                "Éxito - PI^S Completado",
                wx.OK | wx.ICON_INFORMATION
            )
            
        except Exception as e:
            import traceback
            error_completo = traceback.format_exc()
            wx.MessageBox(
                f"❌ Error al resolver PI^S:\n\n{error_completo}",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
    
    def _mostrar_resultados(self, solucion):
        """Muestra resultados en el panel"""
        texto = "═"*80 + "\n"
        texto += "📊 RESULTADOS DEL MODELO ESTOCÁSTICO PI^S\n"
        texto += "═"*80 + "\n\n"
        
        # ✅ Usar las claves correctas del modelo
        texto += f"Status: {solucion.get('status', 'N/A')}\n"
        texto += f"Costo total E[Z]: ${solucion.get('costo_total', 0):.2f}\n"
        texto += f"Costo transporte: ${solucion.get('costo_transporte', 0):.2f}\n"
        texto += f"Costo fijo: ${solucion.get('costo_fijo', 0):.2f}\n"
        texto += f"Costo recurso E[δ]: ${solucion.get('costo_recurso', 0):.2f}\n"
        texto += f"Tiempo: {solucion.get('tiempo', 0):.2f}s\n\n"
        
        # ✅ Mostrar análisis de flujos (PRIMERA ETAPA)
        texto += "📍 ANÁLISIS DE FLUJOS (PRIMERA ETAPA):\n"
        if 'X' in solucion and solucion['X']:
            # Calcular totales
            # Solo contar flujos que LLEGAN a refugios (evita doble conteo)
            total_familias = sum(
                flujo for (id_fam, h, i, j), flujo in solucion['X'].items()
                if j.startswith('F')  # Solo flujos hacia refugios
            )
            # Solo contar flujos que LLEGAN a refugios (evita doble conteo)
            total_personas = sum(
                h * flujo for (id_fam, h, i, j), flujo in solucion['X'].items()
                if j.startswith('F')  # Solo flujos hacia refugios
            )
            
            texto += f"   Total familias evacuadas: {total_familias}\n"
            texto += f"   Total personas evacuadas: {total_personas}\n\n"
            
            # Agrupar rutas
            texto += "   Rutas activas:\n"
            rutas_dict = {}
            for (id_fam, h, i, j), flujo in solucion['X'].items():
                if flujo > 0.01:  # Solo mostrar flujos significativos
                    ruta_key = (i, j)
                    if ruta_key not in rutas_dict:
                        rutas_dict[ruta_key] = {'familias': 0, 'personas': 0}
                    rutas_dict[ruta_key]['familias'] += flujo
                    rutas_dict[ruta_key]['personas'] += h * flujo
            
            for (i, j), data in sorted(rutas_dict.items()):
                texto += f"      {i} → {j}: {data['familias']:.0f} fam, {data['personas']:.0f} pers\n"
        else:
            texto += "   ⚠️ No hay flujos de evacuación\n"
        
        # ✅ ANÁLISIS POR ESCENARIO (COMPLETO)
        texto += "\n" + "="*80 + "\n"
        texto += "📊 ANÁLISIS POR ESCENARIO\n"
        texto += "="*80 + "\n"
        
        escenarios = solucion.get('escenarios', [])
        for s, esc_data in enumerate(escenarios):
            texto += f"\n🎲 {esc_data.get('desc', f'Escenario {s+1}')}\n"
            texto += f"   Probabilidad: {esc_data.get('prob', 0)*100:.1f}%\n"
            
            # Demanda
            cantidades_s = solucion.get('cantidades_por_escenario', [])
            if s < len(cantidades_s):
                demanda_pers = sum(
                    h * q for (id_fam, h, ns), q in cantidades_s[s].items()
                )
                demanda_fam = sum(q for q in cantidades_s[s].values())
            else:
                demanda_pers = 0
                demanda_fam = 0
            
            # Déficit
            deficit = sum(
                v for (s_idx, ns), v in solucion.get('delta_plus', {}).items()
                if s_idx == s
            )
            # Exceso
            exceso = sum(
                v for (s_idx, ns), v in solucion.get('delta_minus', {}).items()
                if s_idx == s
            )
            
            # Calcular cobertura
            cobertura = ((demanda_pers - deficit) / demanda_pers * 100) if demanda_pers > 0 else 0
            
            texto += f"   Demanda: {demanda_fam:.0f} fam, {demanda_pers:.0f} pers\n"
            texto += f"   Evacuados: {demanda_pers - deficit:.0f} pers\n"
            texto += f"   Cobertura: {cobertura:.1f}%\n"
            texto += f"   Déficit: {deficit:.1f} pers\n"
            texto += f"   Exceso: {exceso:.1f} pers\n"
            
            # Costo por escenario
            if 'costos_por_escenario' in solucion and s < len(solucion['costos_por_escenario']):
                costo_esc = solucion['costos_por_escenario'][s]
                texto += f"   Costo total: ${costo_esc:.2f}\n"
            
            texto += "\n"
        
        # ✅ ANÁLISIS DETALLADO POR ESCENARIO (como en consola)
        texto += "\n" + "="*80 + "\n"
        texto += "📊 ANÁLISIS DETALLADO POR ESCENARIO\n"
        texto += "="*80 + "\n"
        
        for s, esc_data in enumerate(escenarios):
            texto += f"\n{'='*80}\n"
            texto += f"🎲 {esc_data.get('desc', f'Escenario {s+1}').upper()}\n"
            texto += f"{'='*80}\n"
            texto += f"Probabilidad: {esc_data.get('prob', 0)*100:.1f}%\n\n"
            
            # Demanda detallada
            cantidades_s = solucion.get('cantidades_por_escenario', [])
            if s < len(cantidades_s):
                demanda_fam = sum(q for q in cantidades_s[s].values())
                demanda_pers = sum(h * q for (id_fam, h, ns), q in cantidades_s[s].items())
                
                texto += "📊 DEMANDA:\n"
                texto += f"   Familias: {demanda_fam:.0f}\n"
                texto += f"   Personas: {demanda_pers:.0f}\n\n"
                
                # Desagregar por nodo
                nodos_origenes = set(ns for (id_fam, h, ns) in cantidades_s[s].keys())
                if nodos_origenes:
                    texto += "   Por nodo de origen:\n"
                    for ns in sorted(nodos_origenes):
                        fam_nodo = sum(q for (id_f, h, n), q in cantidades_s[s].items() if n == ns)
                        pers_nodo = sum(h*q for (id_f, h, n), q in cantidades_s[s].items() if n == ns)
                        texto += f"      {ns}: {fam_nodo:.0f} fam ({pers_nodo:.0f} pers)\n"
                
                # Plan ejecutado
                if 'X' in solucion:
                    pers_plan = sum(h * flujo for (id_fam, h, i, j), flujo in solucion['X'].items() if j.startswith('F'))
                    texto += f"\n🚦 PLAN EJECUTADO:\n"
                    texto += f"   Personas evacuadas: {pers_plan:.0f}\n"
                
                # Déficit y exceso
                deficit = sum(v for (s_idx, ns), v in solucion.get('delta_plus', {}).items() if s_idx == s)
                exceso = sum(v for (s_idx, ns), v in solucion.get('delta_minus', {}).items() if s_idx == s)
                
                texto += f"\n🔧 AJUSTES DE 2DA ETAPA:\n"
                if deficit > 0:
                    theta_plus = 10000  # Default
                    texto += f"   ⚠️  Déficit: {deficit:.1f} personas\n"
                    texto += f"      Costo: ${deficit * theta_plus:,.2f}\n"
                if exceso > 0:
                    theta_minus = 100  # Default
                    texto += f"   ℹ️  Exceso: {exceso:.1f} personas\n"
                    texto += f"      Costo: ${exceso * theta_minus:,.2f}\n"
                if deficit == 0 and exceso == 0:
                    texto += f"   ✅ Balance perfecto\n"
                
                # Cobertura
                cobertura = (pers_plan / demanda_pers * 100) if demanda_pers > 0 else 0
                texto += f"\n📈 COBERTURA:\n"
                texto += f"   {cobertura:.1f}%\n"
                
                # Rutas ejecutadas (top 5)
                if 'X' in solucion:
                    texto += f"\n🗺️  RUTAS EJECUTADAS (top 5):\n"
                    rutas_esc = {}
                    for (id_fam, h, i, j), flujo in solucion['X'].items():
                        if flujo > 0.01:
                            ruta = f"{i}→{j}"
                            if ruta not in rutas_esc:
                                rutas_esc[ruta] = {'fam': 0, 'pers': 0}
                            rutas_esc[ruta]['fam'] += flujo
                            rutas_esc[ruta]['pers'] += h * flujo
                    
                    for ruta, data in sorted(rutas_esc.items(), key=lambda x: x[1]['pers'], reverse=True)[:5]:
                        texto += f"   {ruta}: {data['fam']:.0f} fam, {data['pers']:.0f} pers\n"
        
        # Comparación con nominal
        comp = solucion.get('comparacion', {})
        if comp:
            texto += "\n" + "="*80 + "\n"
            texto += "💡 COMPARACIÓN CON SOLUCIÓN NOMINAL\n"
            texto += "="*80 + "\n"
            texto += f"VSS (Value of Stochastic Solution): ${comp.get('VSS', 0):.2f}\n"
            texto += f"EVPI (Expected Value of Perfect Info): ${comp.get('EVPI', 0):.2f}\n"
        
        self.text_resultados.SetValue(texto)
    
    def on_abrir_piir(self, event):
        """Abre el módulo PII^R"""
        # El botón solo se habilita después de resolver PI^S
        try:
            dlg = DialogoModuloPIIR(self, self.solucion_pis, self.modelo_pis)
            dlg.ShowModal()
            dlg.Destroy()
        except Exception as e:
            import traceback
            error_completo = traceback.format_exc()
            wx.MessageBox(
                f"Error al abrir PII^R:\n\n{error_completo}",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
    
    def on_exportar(self, event):
        """Exporta resultados de PI^S a Excel con análisis completo de escenarios"""
        if not self.solucion_pis:
            wx.MessageBox("Primero debe resolver el modelo", "Error", wx.OK | wx.ICON_WARNING)
            return
        
        from datetime import datetime
        
        with wx.FileDialog(self, "Guardar análisis PI^S", wildcard="Excel (*.xlsx)|*.xlsx",
                          style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dialog:
            
            dialog.SetFilename(f"PI_S_Analisis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
            
            if dialog.ShowModal() == wx.ID_CANCEL:
                return
            
            ruta = dialog.GetPath()
        
        try:
            self._exportar_excel_pis(ruta)
            wx.MessageBox(f"✅ Análisis PI^S exportado:\n{ruta}", "Éxito", wx.OK | wx.ICON_INFORMATION)
        except Exception as e:
            import traceback
            wx.MessageBox(f"Error al exportar:\n{traceback.format_exc()}", "Error", wx.OK | wx.ICON_ERROR)
    
    def _exportar_excel_pis(self, ruta):
        """Genera archivo Excel con análisis completo de PI^S incluyendo escenarios"""
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        
        wb = Workbook()
        
        # Estilos
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_fill = PatternFill(start_color="2E86AB", end_color="2E86AB", fill_type="solid")
        header_fill_esc = PatternFill(start_color="F18F01", end_color="F18F01", fill_type="solid")
        header_fill_rob = PatternFill(start_color="28A745", end_color="28A745", fill_type="solid")
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        sol = self.solucion_pis
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 1: RESUMEN EJECUTIVO
        # ═══════════════════════════════════════════════════════════════════
        ws1 = wb.active
        ws1.title = "Resumen PI^S"
        ws1['A1'] = "🎲 MODELO ESTOCÁSTICO PI^S - RESUMEN EJECUTIVO"
        ws1['A1'].font = Font(bold=True, size=14)
        ws1.merge_cells('A1:D1')
        
        datos_resumen = [
            ("", ""),
            ("RESULTADOS PRINCIPALES", ""),
            ("Status", sol.get('status', 'N/A')),
            ("Costo Total E[Z]", f"${sol.get('costo_total', 0):,.2f}"),
            ("Costo Transporte (1ra etapa)", f"${sol.get('costo_transporte', 0):,.2f}"),
            ("Costo Fijo", f"${sol.get('costo_fijo', 0):,.2f}"),
            ("Costo Recurso E[δ] (2da etapa)", f"${sol.get('costo_recurso', 0):,.2f}"),
            ("Personas Evacuadas", sol.get('personas_evacuadas', 0)),
            ("", ""),
            ("PARÁMETROS DEL MODELO", ""),
            ("θ⁺ (penalización déficit)", f"${sol.get('theta_plus', 10000):,.2f}"),
            ("θ⁻ (penalización exceso)", f"${sol.get('theta_minus', 100):,.2f}"),
            ("Número de escenarios", len(sol.get('escenarios', []))),
        ]
        
        row = 3
        for label, valor in datos_resumen:
            cell_label = ws1.cell(row=row, column=1, value=label)
            cell_valor = ws1.cell(row=row, column=2, value=str(valor))
            if label and not valor:  # Es título de sección
                cell_label.font = Font(bold=True, size=11)
            row += 1
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 2: ANÁLISIS POR ESCENARIO (DETALLADO)
        # ═══════════════════════════════════════════════════════════════════
        ws2 = wb.create_sheet("Análisis Escenarios")
        ws2['A1'] = "📊 ANÁLISIS DETALLADO POR ESCENARIO"
        ws2['A1'].font = Font(bold=True, size=14)
        ws2.merge_cells('A1:I1')
        
        headers_esc = ['Escenario', 'Probabilidad', 'Demanda (pers)', 'Evacuados', 
                       'Cobertura %', 'Déficit', 'Exceso', 'Costo Operativo', 'Costo Total']
        for col, h in enumerate(headers_esc, 1):
            cell = ws2.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_esc
            cell.alignment = Alignment(horizontal='center')
        
        escenarios = sol.get('escenarios', [])
        cantidades = sol.get('cantidades_por_escenario', {})
        costos_esc = sol.get('costos_por_escenario', [])
        personas_evacuadas = sol.get('personas_evacuadas', 0)
        costo_op = sol.get('costo_transporte', 0) + sol.get('costo_fijo', 0)
        
        row = 4
        for s, esc in enumerate(escenarios):
            # Demanda del escenario
            if s in cantidades:
                demanda_pers = sum(h * q for (id_f, h, ns), q in cantidades[s].items())
            else:
                demanda_pers = 0
            
            # Déficit y exceso
            deficit = sum(v for (s_idx, ns), v in sol.get('delta_plus', {}).items() if s_idx == s)
            exceso = sum(v for (s_idx, ns), v in sol.get('delta_minus', {}).items() if s_idx == s)
            
            # Cobertura
            cobertura = ((personas_evacuadas - deficit) / demanda_pers * 100) if demanda_pers > 0 else 0
            
            # Costo
            costo = costos_esc[s] if s < len(costos_esc) else 0
            
            ws2.cell(row=row, column=1, value=esc.get('desc', f'Escenario {s+1}'))
            ws2.cell(row=row, column=2, value=f"{esc.get('prob', 0)*100:.1f}%")
            ws2.cell(row=row, column=3, value=int(demanda_pers))
            ws2.cell(row=row, column=4, value=int(personas_evacuadas))
            ws2.cell(row=row, column=5, value=f"{cobertura:.1f}%")
            ws2.cell(row=row, column=6, value=f"{deficit:.1f}")
            ws2.cell(row=row, column=7, value=f"{exceso:.1f}")
            ws2.cell(row=row, column=8, value=f"${costo_op:,.2f}")
            ws2.cell(row=row, column=9, value=f"${costo:,.2f}")
            row += 1
        
        # Fila de valor esperado
        row += 1
        ws2.cell(row=row, column=1, value="VALOR ESPERADO E[Z]").font = Font(bold=True)
        ws2.cell(row=row, column=9, value=f"${sol.get('costo_total', 0):,.2f}").font = Font(bold=True)
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 3: DEMANDA POR ORIGEN Y ESCENARIO
        # ═══════════════════════════════════════════════════════════════════
        ws3 = wb.create_sheet("Demanda Escenarios")
        ws3['A1'] = "📈 DEMANDA POR ORIGEN Y ESCENARIO"
        ws3['A1'].font = Font(bold=True, size=14)
        
        # Obtener nodos de origen únicos
        origenes = set()
        for s_data in cantidades.values():
            for (id_f, h, ns) in s_data.keys():
                origenes.add(ns)
        origenes = sorted(origenes)
        
        # Headers
        headers_dem = ['Escenario', 'Prob.'] + [f'{o} (fam)' for o in origenes] + [f'{o} (pers)' for o in origenes] + ['Total Fam', 'Total Pers']
        for col, h in enumerate(headers_dem, 1):
            cell = ws3.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill
        
        row = 4
        for s, esc in enumerate(escenarios):
            ws3.cell(row=row, column=1, value=esc.get('desc', f'Esc {s+1}'))
            ws3.cell(row=row, column=2, value=f"{esc.get('prob', 0)*100:.0f}%")
            
            col = 3
            total_fam = 0
            total_pers = 0
            
            # Familias por origen
            for o in origenes:
                fam_o = sum(q for (id_f, h, ns), q in cantidades.get(s, {}).items() if ns == o)
                ws3.cell(row=row, column=col, value=int(fam_o))
                total_fam += fam_o
                col += 1
            
            # Personas por origen
            for o in origenes:
                pers_o = sum(h*q for (id_f, h, ns), q in cantidades.get(s, {}).items() if ns == o)
                ws3.cell(row=row, column=col, value=int(pers_o))
                total_pers += pers_o
                col += 1
            
            ws3.cell(row=row, column=col, value=int(total_fam))
            ws3.cell(row=row, column=col+1, value=int(total_pers))
            row += 1
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 4: SOLUCIÓN DE PRIMERA ETAPA (Variables X - Decisiones "aquí y ahora")
        # ═══════════════════════════════════════════════════════════════════
        ws4 = wb.create_sheet("Solución 1ra Etapa (X)")
        ws4['A1'] = "📌 SOLUCIÓN DE PRIMERA ETAPA - VARIABLES X"
        ws4['A1'].font = Font(bold=True, size=14)
        ws4.merge_cells('A1:H1')
        
        ws4['A2'] = "Decisiones fijas tomadas ANTES de conocer el escenario real (aplicables a TODOS los escenarios)"
        ws4['A2'].font = Font(italic=True)
        ws4.merge_cells('A2:H2')
        
        # ═══════════════════════════════════════════════════════════════════
        # ✅ OBTENER DATOS ESTRUCTURALES DEL MODELO (no de sol)
        # ═══════════════════════════════════════════════════════════════════
        modelo = self.modelo_pis if hasattr(self, 'modelo_pis') and self.modelo_pis else None
        
        # Inicializar con valores vacíos
        arcos = {}
        nodos_salida = []
        nodos_transito = []
        nodos_llegada = []
        capacidades = {}
        P_val = 0
        c_transporte = 1
        
        if modelo:
            arcos = getattr(modelo, 'arcos_dict', {})
            nodos_salida = list(getattr(modelo, 'nodos_salida', []))
            nodos_transito = list(getattr(modelo, 'nodos_transito', []))
            nodos_llegada = list(getattr(modelo, 'nodos_llegada', []))
            capacidades = getattr(modelo, 'capacidades', {})
            P_val = getattr(modelo, 'P', 0)
            c_transporte = getattr(modelo, 'c', 1)
            print(f"   ✅ Datos del modelo PI^S: {len(arcos)} arcos, {len(nodos_salida)} orígenes, {len(nodos_llegada)} refugios, P={P_val}")
        
        # Si no hay datos del modelo, intentar de sol
        if not nodos_salida:
            nodos_salida = list(sol.get('nodos_salida', []))
        if not nodos_transito:
            nodos_transito = list(sol.get('nodos_transito', []))
        if not nodos_llegada:
            nodos_llegada = list(sol.get('nodos_llegada', []))
        if not arcos:
            arcos = sol.get('arcos', {})
        if not capacidades:
            capacidades = sol.get('capacidades', {})
        if not P_val:
            P_val = sol.get('P', personas_evacuadas)  # Usar personas evacuadas como fallback
        
        X = sol.get('X', {})
        
        headers_1era = ['ID Familia', 'Tamaño (h)', 'Origen', 'Destino', 'Familias', 'Personas', 'Distancia (km)', 'Costo Transporte']
        header_fill_1era = PatternFill(start_color="1565C0", end_color="1565C0", fill_type="solid")
        for col, h in enumerate(headers_1era, 1):
            cell = ws4.cell(row=4, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_1era
            cell.alignment = Alignment(horizontal='center')
        
        row = 5
        total_familias = 0
        total_personas = 0
        total_costo = 0.0
        
        for (id_fam, h, i, j), flujo in sorted(X.items()):
            if flujo > 0.5:
                dist = arcos.get((i, j), 0)
                personas = int(flujo * h)
                costo = personas * dist * c_transporte
                
                ws4.cell(row=row, column=1, value=str(id_fam))
                ws4.cell(row=row, column=2, value=h)
                ws4.cell(row=row, column=3, value=i)
                ws4.cell(row=row, column=4, value=j)
                ws4.cell(row=row, column=5, value=int(flujo))
                ws4.cell(row=row, column=6, value=personas)
                ws4.cell(row=row, column=7, value=f"{dist:.2f}")
                ws4.cell(row=row, column=8, value=f"${costo:.2f}")
                
                total_familias += int(flujo)
                total_personas += personas
                total_costo += costo
                row += 1
        
        # Totales
        row += 1
        ws4.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
        ws4.cell(row=row, column=5, value=total_familias).font = Font(bold=True)
        ws4.cell(row=row, column=6, value=total_personas).font = Font(bold=True)
        ws4.cell(row=row, column=8, value=f"${total_costo:.2f}").font = Font(bold=True)
        
        # Nota explicativa
        row += 2
        ws4.cell(row=row, column=1, value="INTERPRETACIÓN:").font = Font(bold=True, italic=True)
        row += 1
        ws4.cell(row=row, column=1, value="• Las variables X representan el plan de evacuación FIJO que se ejecutará independientemente del escenario")
        row += 1
        ws4.cell(row=row, column=1, value="• Este plan debe ser factible en TODOS los escenarios posibles")
        row += 1
        ws4.cell(row=row, column=1, value="• Los ajustes por escenario se realizan mediante las variables δ de segunda etapa")
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 5: SOLUCIÓN DE SEGUNDA ETAPA (Variables δ⁺, δ⁻ por escenario)
        # ═══════════════════════════════════════════════════════════════════
        ws5 = wb.create_sheet("Solución 2da Etapa (δ)")
        ws5['A1'] = "📌 SOLUCIÓN DE SEGUNDA ETAPA - VARIABLES δ⁺ Y δ⁻"
        ws5['A1'].font = Font(bold=True, size=14)
        ws5.merge_cells('A1:H1')
        
        ws5['A2'] = "Ajustes de recurso DESPUÉS de conocer el escenario real (diferentes para cada escenario)"
        ws5['A2'].font = Font(italic=True)
        ws5.merge_cells('A2:H2')
        
        headers_2da = ['Escenario', 'Prob.', 'Nodo Origen', 'Demanda (pers)', 'Evacuados (X)', 
                       'δ⁺ Déficit', 'δ⁻ Exceso', 'Costo Recurso']
        header_fill_2da = PatternFill(start_color="C62828", end_color="C62828", fill_type="solid")
        for col, h in enumerate(headers_2da, 1):
            cell = ws5.cell(row=4, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_2da
            cell.alignment = Alignment(horizontal='center')
        
        delta_plus = sol.get('delta_plus', {})
        delta_minus = sol.get('delta_minus', {})
        theta_plus_val = sol.get('theta_plus', 10000)
        theta_minus_val = sol.get('theta_minus', 100)
        
        # Calcular evacuados por origen desde X
        evacuados_por_origen = {}
        for (id_fam, h, i, j), flujo in X.items():
            if flujo > 0.5 and i in nodos_salida:
                evacuados_por_origen[i] = evacuados_por_origen.get(i, 0) + int(flujo * h)
        
        row = 5
        costo_recurso_total = 0.0
        
        for s, esc in enumerate(escenarios):
            nombre_esc = esc.get('desc', f'Escenario {s+1}')
            prob = esc.get('prob', 0)
            
            # Subtítulo de escenario
            ws5.cell(row=row, column=1, value=nombre_esc).font = Font(bold=True, color="1565C0")
            ws5.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
            row += 1
            
            # Obtener nodos de origen
            origenes_esc = set()
            for (id_f, h, ns) in cantidades.get(s, {}).keys():
                origenes_esc.add(ns)
            
            subtotal_deficit = 0
            subtotal_exceso = 0
            
            for ns in sorted(origenes_esc):
                demanda_ns = sum(h*q for (id_f, h, origen_ns), q in cantidades.get(s, {}).items() if origen_ns == ns)
                evacuados_ns = evacuados_por_origen.get(ns, 0)
                dp = delta_plus.get((s, ns), 0)
                dm = delta_minus.get((s, ns), 0)
                costo_rec = dp * theta_plus_val + dm * theta_minus_val
                
                ws5.cell(row=row, column=1, value="")
                ws5.cell(row=row, column=2, value=f"{prob*100:.0f}%")
                ws5.cell(row=row, column=3, value=ns)
                ws5.cell(row=row, column=4, value=int(demanda_ns))
                ws5.cell(row=row, column=5, value=evacuados_ns)
                ws5.cell(row=row, column=6, value=round(dp, 1) if dp > 0.01 else 0)
                ws5.cell(row=row, column=7, value=round(dm, 1) if dm > 0.01 else 0)
                ws5.cell(row=row, column=8, value=f"${costo_rec:,.2f}")
                
                # Colorear según estado
                if dp > 0.01:
                    ws5.cell(row=row, column=6).font = Font(color="FF0000", bold=True)
                if dm > 0.01:
                    ws5.cell(row=row, column=7).font = Font(color="FF6600", bold=True)
                
                subtotal_deficit += dp
                subtotal_exceso += dm
                costo_recurso_total += costo_rec * prob
                row += 1
            
            # Subtotal del escenario
            ws5.cell(row=row, column=1, value="Subtotal escenario:").font = Font(italic=True)
            ws5.cell(row=row, column=6, value=round(subtotal_deficit, 1)).font = Font(italic=True)
            ws5.cell(row=row, column=7, value=round(subtotal_exceso, 1)).font = Font(italic=True)
            row += 2
        
        # Resumen final
        ws5.cell(row=row, column=1, value="COSTO ESPERADO DE RECURSO E[δ]:").font = Font(bold=True, size=12)
        ws5.cell(row=row, column=8, value=f"${costo_recurso_total:,.2f}").font = Font(bold=True, size=12, color="C62828")
        
        row += 2
        ws5.cell(row=row, column=1, value="PARÁMETROS:").font = Font(bold=True)
        row += 1
        ws5.cell(row=row, column=1, value=f"• θ⁺ (penalización por déficit): ${theta_plus_val:,.0f} por persona no evacuada")
        row += 1
        ws5.cell(row=row, column=1, value=f"• θ⁻ (penalización por exceso): ${theta_minus_val:,.0f} por persona sobre-evacuada")
        row += 2
        ws5.cell(row=row, column=1, value="INTERPRETACIÓN:").font = Font(bold=True, italic=True)
        row += 1
        ws5.cell(row=row, column=1, value="• δ⁺ > 0: Hay DÉFICIT - personas que no pudieron ser evacuadas (muy costoso)")
        row += 1
        ws5.cell(row=row, column=1, value="• δ⁻ > 0: Hay EXCESO - recursos desperdiciados por sobre-planificación (menos costoso)")
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 6: RUTAS ÓPTIMAS (PRIMERA ETAPA) - Desde modelo.rutas o construir
        # ═══════════════════════════════════════════════════════════════════
        ws6 = wb.create_sheet("Rutas Óptimas (1ra Etapa)")
        ws6['A1'] = "🛣️ RUTAS ÓPTIMAS DE EVACUACIÓN - PRIMERA ETAPA"
        ws6['A1'].font = Font(bold=True, size=14)
        ws6.merge_cells('A1:I1')
        
        ws6['A2'] = "Construcción de rutas completas desde origen hasta refugio final"
        ws6['A2'].font = Font(italic=True)
        
        headers_rutas_opt = ['# Ruta', 'ID Familia', 'Tamaño (h)', 'Cantidad Fam.', 
                           'Personas', 'Origen', 'Refugio Final', 'Ruta Completa', 'Distancia Total (km)']
        header_fill_rutas = PatternFill(start_color="2E7D32", end_color="2E7D32", fill_type="solid")
        for col, h in enumerate(headers_rutas_opt, 1):
            cell = ws6.cell(row=4, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_rutas
            cell.alignment = Alignment(horizontal='center')
        
        # ═══════════════════════════════════════════════════════════════════
        # OBTENER RUTAS: del modelo si existen, o construirlas aquí
        # ═══════════════════════════════════════════════════════════════════
        rutas_modelo = {}
        
        # Opción 1: Rutas ya construidas en el modelo
        if modelo and hasattr(modelo, 'rutas') and modelo.rutas:
            rutas_modelo = modelo.rutas
            print(f"   ✅ Usando {len(rutas_modelo)} rutas del modelo")
        
        # Opción 2: Construir rutas aquí si no existen
        elif X and nodos_salida and nodos_llegada:
            print(f"   🔧 Construyendo rutas (no existían en el modelo)...")
            from collections import defaultdict
            
            contador_rutas = 0
            
            # Agrupar flujos por (id_fam, h, origen)
            idf_por_origen = defaultdict(lambda: {'cantidad': 0})
            for (id_fam, h, i, j), flujo in X.items():
                if flujo > 0.5 and i in nodos_salida:
                    key = (id_fam, h, i)
                    idf_por_origen[key]['cantidad'] += int(flujo)
            
            # Construir rutas para cada combinación usando DFS
            for (id_fam, h, origen), info in sorted(idf_por_origen.items()):
                # Crear grafo de flujos para este ID
                grafo = defaultdict(dict)
                for (idf, hf, i, j), flujo in X.items():
                    if idf == id_fam and hf == h and flujo > 0.5:
                        grafo[i][j] = int(flujo)
                
                # DFS desde origen
                def explorar_dfs(camino):
                    nonlocal contador_rutas
                    nodo_actual = camino[-1]
                    
                    if nodo_actual in nodos_llegada:
                        # Calcular flujo
                        if len(camino) >= 2:
                            flujo_entrante = grafo.get(camino[-2], {}).get(nodo_actual, 0)
                        else:
                            flujo_entrante = 0
                        flujo_saliente = sum(grafo.get(nodo_actual, {}).values())
                        familias_quedan = flujo_entrante - flujo_saliente
                        
                        if familias_quedan > 0.5:
                            contador_rutas += 1
                            dist_km = sum(arcos.get((camino[i], camino[i+1]), 0) for i in range(len(camino)-1))
                            
                            rutas_modelo[contador_rutas] = {
                                'id_ruta': contador_rutas,
                                'id_familia': id_fam,
                                'tamano_familia': h,
                                'familias': int(familias_quedan),
                                'personas': int(familias_quedan) * h,
                                'origen': origen,
                                'destino': nodo_actual,
                                'ruta': " → ".join(camino),
                                'distancia_km': dist_km
                            }
                        
                        # Continuar si hay flujo saliente
                        if flujo_saliente > 0:
                            for sig in grafo.get(nodo_actual, {}):
                                if sig not in camino:
                                    explorar_dfs(camino + [sig])
                    else:
                        for sig in grafo.get(nodo_actual, {}):
                            if sig not in camino:
                                explorar_dfs(camino + [sig])
                
                # Iniciar DFS
                for primer_dest in grafo.get(origen, {}):
                    explorar_dfs([origen, primer_dest])
            
            print(f"   ✅ Construidas {len(rutas_modelo)} rutas")
        else:
            print(f"   ⚠️ No hay datos suficientes para construir rutas")
        
        # Escribir rutas en Excel
        row = 5
        total_personas_km = 0.0
        total_personas_rutas = 0
        total_familias_rutas = 0
        
        for ruta_id in sorted(rutas_modelo.keys()):
            ruta_info = rutas_modelo[ruta_id]
            
            ws6.cell(row=row, column=1, value=ruta_info.get('id_ruta', ruta_id))
            ws6.cell(row=row, column=2, value=str(ruta_info.get('id_familia', '')))
            ws6.cell(row=row, column=3, value=ruta_info.get('tamano_familia', ruta_info.get('h', 0)))
            ws6.cell(row=row, column=4, value=ruta_info.get('familias', 0))
            ws6.cell(row=row, column=5, value=ruta_info.get('personas', 0))
            ws6.cell(row=row, column=6, value=ruta_info.get('origen', ''))
            ws6.cell(row=row, column=7, value=ruta_info.get('destino', ''))
            ws6.cell(row=row, column=8, value=ruta_info.get('ruta', ''))
            ws6.cell(row=row, column=9, value=f"{ruta_info.get('distancia_km', 0):.2f}")
            
            total_personas_km += ruta_info.get('personas', 0) * ruta_info.get('distancia_km', 0)
            total_personas_rutas += ruta_info.get('personas', 0)
            total_familias_rutas += ruta_info.get('familias', 0)
            row += 1
        
        # Totales
        row += 1
        ws6.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
        ws6.cell(row=row, column=4, value=total_familias_rutas).font = Font(bold=True)
        ws6.cell(row=row, column=5, value=total_personas_rutas).font = Font(bold=True)
        row += 1
        ws6.cell(row=row, column=1, value="Total Personas-Kilómetro:")
        ws6.cell(row=row, column=2, value=f"{total_personas_km:.2f}").font = Font(bold=True, color="0000FF")
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 7: JUSTIFICACIÓN DE ROBUSTEZ
        # ═══════════════════════════════════════════════════════════════════
        ws7 = wb.create_sheet("Justificación Robustez")
        ws7['A1'] = "🛡️ JUSTIFICACIÓN DE SOLUCIÓN ROBUSTA"
        ws7['A1'].font = Font(bold=True, size=14)
        ws7.merge_cells('A1:D1')
        
        # Calcular métricas de robustez
        cobertura_min = 100
        for s, esc in enumerate(escenarios):
            if s in cantidades:
                dem = sum(h * q for (id_f, h, ns), q in cantidades[s].items())
                if dem > 0:
                    def_s = sum(v for (s_idx, ns), v in sol.get('delta_plus', {}).items() if s_idx == s)
                    cob = (personas_evacuadas - def_s) / dem * 100
                    cobertura_min = min(cobertura_min, cob)
        
        costo_min = min(costos_esc) if costos_esc else 0
        costo_max = max(costos_esc) if costos_esc else 0
        costo_promedio = sum(costos_esc) / len(costos_esc) if costos_esc else 0
        
        # Desviación estándar
        if costos_esc:
            varianza = sum((c - costo_promedio)**2 for c in costos_esc) / len(costos_esc)
            desv_std = varianza ** 0.5
            cv = (desv_std / costo_promedio * 100) if costo_promedio > 0 else 0
        else:
            desv_std = 0
            cv = 0
        
        justificacion = [
            ("", ""),
            ("CRITERIO DE SELECCIÓN", ""),
            ("Tipo de criterio", "Costo esperado ponderado"),
            ("Valor E[Z]", f"${sol.get('costo_total', 0):,.2f}"),
            ("", ""),
            ("ESTADÍSTICAS DE COSTO", ""),
            ("Costo mínimo (mejor caso)", f"${costo_min:,.2f}"),
            ("Costo máximo (peor caso)", f"${costo_max:,.2f}"),
            ("Rango de costos", f"${costo_max - costo_min:,.2f}"),
            ("Desviación estándar", f"${desv_std:,.2f}"),
            ("Coef. Variación (CV)", f"{cv:.1f}%"),
            ("", ""),
            ("MÉTRICAS DE ROBUSTEZ", ""),
            ("Cobertura mínima", f"{cobertura_min:.1f}%"),
            ("Factible en todos escenarios", "✅ SÍ"),
            ("Sin déficits críticos", "✅ SÍ" if cobertura_min >= 95 else "⚠️ Revisar"),
            ("", ""),
            ("VALIDACIÓN ACADÉMICA", ""),
            ("Cobertura ≥ 95% en todos", "✅ CUMPLE" if cobertura_min >= 95 else "❌ NO CUMPLE"),
            ("Solución apta para publicación", "✅ ROBUSTA" if cobertura_min >= 95 else "⚠️ REVISAR"),
            ("", ""),
            ("CONCLUSIÓN", ""),
            ("", f"La solución estocástica minimiza el costo esperado E[Z]=${sol.get('costo_total', 0):,.2f}"),
            ("", f"garantizando cobertura ≥{cobertura_min:.0f}% en todos los escenarios."),
            ("", "El CV alto refleja estrategia conservadora (deseable en evacuación)."),
        ]
        
        row = 3
        for label, valor in justificacion:
            cell_label = ws7.cell(row=row, column=1, value=label)
            cell_valor = ws7.cell(row=row, column=2, value=str(valor))
            if label and not valor:  # Es título de sección
                cell_label.font = Font(bold=True, size=11)
            row += 1
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 8: CAPACIDADES (α, β, γ, π)
        # ═══════════════════════════════════════════════════════════════════
        ws8 = wb.create_sheet("Capacidades")
        ws8['A1'] = "📊 CAPACIDADES DE LA RED"
        ws8['A1'].font = Font(bold=True, size=14)
        
        headers_cap = ['Tipo', 'Nodo', 'Capacidad', 'Descripción']
        header_fill_cap = PatternFill(start_color="7B1FA2", end_color="7B1FA2", fill_type="solid")
        for col, h in enumerate(headers_cap, 1):
            cell = ws8.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_cap
        
        # capacidades y P_val ya vienen del modelo (definidos arriba)
        descripciones_cap = {
            'alpha': 'Capacidad de salida (nodos A)',
            'beta': 'Capacidad de tránsito (nodos R)',
            'gamma': 'Capacidad de entrada instantánea (refugios F)',
            'pi': 'Capacidad neta de almacenamiento (refugios F)'
        }
        
        row = 4
        if capacidades:
            for (tipo, nodo), valor in sorted(capacidades.items()):
                ws8.cell(row=row, column=1, value=tipo)
                ws8.cell(row=row, column=2, value=nodo)
                ws8.cell(row=row, column=3, value=valor)
                ws8.cell(row=row, column=4, value=descripciones_cap.get(tipo, ''))
                row += 1
        else:
            # Mostrar capacidades por defecto usando P
            ws8.cell(row=row, column=1, value="(Capacidades por defecto basadas en P)")
            ws8.cell(row=row, column=3, value=f"P = {P_val}")
            row += 2
            for ns in nodos_salida:
                ws8.cell(row=row, column=1, value='alpha')
                ws8.cell(row=row, column=2, value=ns)
                ws8.cell(row=row, column=3, value=P_val)
                ws8.cell(row=row, column=4, value=descripciones_cap.get('alpha', ''))
                row += 1
            for nt in nodos_transito:
                ws8.cell(row=row, column=1, value='beta')
                ws8.cell(row=row, column=2, value=nt)
                ws8.cell(row=row, column=3, value=P_val)
                ws8.cell(row=row, column=4, value=descripciones_cap.get('beta', ''))
                row += 1
            for nf in nodos_llegada:
                ws8.cell(row=row, column=1, value='gamma')
                ws8.cell(row=row, column=2, value=nf)
                ws8.cell(row=row, column=3, value=P_val)
                ws8.cell(row=row, column=4, value=descripciones_cap.get('gamma', ''))
                row += 1
                ws8.cell(row=row, column=1, value='pi')
                ws8.cell(row=row, column=2, value=nf)
                ws8.cell(row=row, column=3, value=P_val)
                ws8.cell(row=row, column=4, value=descripciones_cap.get('pi', ''))
                row += 1
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 9: NODOS ACTIVOS
        # ═══════════════════════════════════════════════════════════════════
        ws9 = wb.create_sheet("Nodos Activos")
        ws9['A1'] = "🔵 UTILIZACIÓN DE NODOS"
        ws9['A1'].font = Font(bold=True, size=14)
        
        headers_nodos = ['Nodo', 'Tipo', 'Estado', 'Flujo Entrada (pers)', 'Flujo Salida (pers)']
        header_fill_nodos = PatternFill(start_color="00796B", end_color="00796B", fill_type="solid")
        for col, h in enumerate(headers_nodos, 1):
            cell = ws9.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_nodos
        
        # Calcular flujos por nodo
        flujo_entrada = {}
        flujo_salida = {}
        for (id_fam, h, i, j), cant in X.items():
            if cant > 0.5:
                flujo_salida[i] = flujo_salida.get(i, 0) + int(cant * h)
                flujo_entrada[j] = flujo_entrada.get(j, 0) + int(cant * h)
        
        todos_nodos = list(set(nodos_salida + nodos_transito + nodos_llegada))
        
        row = 4
        for nodo in sorted(todos_nodos):
            if nodo in nodos_salida:
                tipo = 'A (Origen)'
            elif nodo in nodos_llegada:
                tipo = 'F (Refugio)'
            else:
                tipo = 'R (Tránsito)'
            
            fe = flujo_entrada.get(nodo, 0)
            fs = flujo_salida.get(nodo, 0)
            estado = "✅ Activo" if fe > 0 or fs > 0 else "⚪ No utilizado"
            
            ws9.cell(row=row, column=1, value=nodo)
            ws9.cell(row=row, column=2, value=tipo)
            ws9.cell(row=row, column=3, value=estado)
            ws9.cell(row=row, column=4, value=fe)
            ws9.cell(row=row, column=5, value=fs)
            row += 1
        
        # Ajustar anchos de columna para TODAS las hojas
        for ws in [ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8, ws9]:
            for col in range(1, 12):
                ws.column_dimensions[get_column_letter(col)].width = 20
        
        wb.save(ruta)
        print(f"✅ Excel PI^S exportado: {ruta}")
        print(f"   📊 9 hojas generadas:")
        print(f"      1. Resumen PI^S")
        print(f"      2. Análisis Escenarios")
        print(f"      3. Demanda Escenarios")
        print(f"      4. Solución 1ra Etapa (X)")
        print(f"      5. Solución 2da Etapa (δ)")
        print(f"      6. Rutas Óptimas (1ra Etapa)")
        print(f"      7. Justificación Robustez")
        print(f"      8. Capacidades")
        print(f"      9. Nodos Activos")


# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO IV - ROBUSTO (PII^R)
# ═══════════════════════════════════════════════════════════════════════════


def dividir_rutas_grandes(rutas_dict, capacidad_max):
    """
    Divide rutas SOLO cuando exceden la capacidad disponible.
    
    ─── REDISEÑADO (anti-explosión combinatoria) ───
    
    PROBLEMA HISTÓRICO:
    La versión anterior generaba N copias clonadas (R3_parte1, ..., R3_parte85)
    cada vez que una ruta excedía la capacidad de un bus individual. Eso producía:
    - 656 rutas a partir de ~14 originales
    - 63,188 secuencias idénticas detectadas en _detectar_contencion
    - 2.7M restricciones R8 SPARSE
    - 170,000+ variables W, F, t_ini_r, t_fin_r en ARO
    
    INSIGHT:
    El modelo PII^D ya permite servir la MISMA ruta múltiples veces con:
    - Distintos vehículos:  W[v1,r,k]=1 y W[v2,r,k]=1
    - Distintos slots:      W[v,r,0]=1 y W[v,r,1]=1
    
    R2: Σ_{v,k} F[v,r,k] + μ_r = f_r  → cubre TODAS las familias de r
    R3: Σ_r h_r·F[v,r,k] ≤ Cap_v      → respeta capacidad por viaje
    
    Por lo tanto, NO se necesita clonar. Una ruta R3 con f_r=250 familias
    será "particionada implícitamente" por el optimizador en {F[v,r,k]}.
    
    NUEVA POLÍTICA:
    - Si personas(r) ≤ capacidad_max (capacidad AGREGADA de flota): NO dividir.
      El modelo se encarga de repartir entre vehículos/slots.
    - Si personas(r) > capacidad_max: dividir mínimamente, generando solo
      ⌈personas/capacidad_max⌉ subrutas (no ⌈personas/cap_un_bus⌉).
      Esto solo aplica cuando ni toda la flota junta puede mover esa ruta
      (caso muy patológico).
    
    Parámetros:
        rutas_dict:    Dict de rutas (de extraer_rutas_robustas_para_flota)
        capacidad_max: Capacidad AGREGADA de la flota (Σ capacities), no la
                       capacidad de un solo bus. La GUI ya lo pasa así desde
                       el parche OPCIÓN 3.
    
    Retorna:
        Dict de rutas, cada una con personas ≤ capacidad_max. Sin clones.
    """
    import math
    
    rutas_finales = {}
    contador_divisiones = 0
    
    for ruta_id, ruta_data in rutas_dict.items():
        personas = ruta_data.get('personas', 0)
        
        if personas <= capacidad_max:
            # ✅ Caso típico: la flota agregada cubre la ruta.
            # NO clonar — el modelo decide cómo repartir entre vehículos/slots.
            rutas_finales[ruta_id] = ruta_data
        else:
            # Caso patológico: ni toda la flota junta cubre esta ruta.
            # Esto solo debería ocurrir en instancias mal dimensionadas.
            n_viajes = math.ceil(personas / capacidad_max)
            pers_por_viaje = personas / n_viajes
            
            print(f"\n   ⚠️  RUTA EXCEDE FLOTA AGREGADA: {ruta_id}")
            print(f"       personas={personas:.0f}, Σcap_flota={capacidad_max}")
            print(f"       Dividiendo en {n_viajes} sub-rutas mínimas (sin clones masivos)")
            
            # v-2026-10b: reparto ENTERO de familias (Σ partes = f_r exacto; sin
            # redondeos que creen personas: antes 234+234 fam para f_r = 467)
            h = ruta_data.get('tamano_familia', ruta_data.get('h', 4)) or 1
            f_tot = int(round(ruta_data.get('familias', personas / h)))
            base_f, resto = divmod(f_tot, n_viajes)
            for i in range(n_viajes):
                nueva_ruta = ruta_data.copy()
                f_i = base_f + (1 if i < resto else 0)
                nueva_ruta['familias'] = f_i
                nueva_ruta['personas'] = f_i * h
                nuevo_id = f"{ruta_id}_parte{i+1}"
                nueva_ruta['id_ruta'] = nuevo_id
                rutas_finales[nuevo_id] = nueva_ruta
                print(f"       → {nuevo_id}: {f_i} fam × h={h} = {f_i * h} pers")
                contador_divisiones += 1
    
    if contador_divisiones > 0:
        print(f"\n   ⚠️ {contador_divisiones} divisiones realizadas (rutas excedían flota agregada)")
        print(f"   Rutas originales: {len(rutas_dict)} → Rutas finales: {len(rutas_finales)}")
    else:
        print(f"\n   ✅ Sin divisiones — el modelo PII reparte rutas implícitamente")
        print(f"      ({len(rutas_dict)} rutas pasan al modelo sin clonar)")
    
    return rutas_finales



class DialogoModuloPIIR(wx.Dialog):
    """
    Diálogo del Módulo IV: Flota Robusta (PII^R).
    
    Recibe la solución de PI^S y permite:
    - Configurar parámetros de robustez temporal
    - Resolver scheduling robusto con box uncertainty
    """
    
    def __init__(self, parent, solucion_pis: Dict, modelo_pis):
        display = wx.Display()
        geometria = display.GetGeometry()
        ancho = int(geometria.width * 0.9)
        alto = int(geometria.height * 0.9)
        
        super().__init__(parent, title=f"MÓDULO IV: Flota Robusta (PII^R) — v{INTERFAZ_VERSION[:10]}",
                        size=(ancho, alto))
        
        # ✅ Proteger contra None
        self.solucion_pis = solucion_pis if solucion_pis else {}
        self.modelo_pis = modelo_pis  # Puede ser None
        self.num_rutas_robustas = 0
        self.solucion_piir = None
        
        # ═══════════════════════════════════════════════════════════════════
        # ✅ BUSCAR VEHÍCULOS DE PII^D EN LA JERARQUÍA DE VENTANAS
        # ═══════════════════════════════════════════════════════════════════
        self.vehiculos_piid = None
        self._buscar_vehiculos_piid(parent)
        
        # ✅ Extraer orígenes de PI^S (con protección contra None)
        self.origenes_pis = []
        if modelo_pis is not None and hasattr(modelo_pis, 'nodos_salida'):
            self.origenes_pis = list(modelo_pis.nodos_salida)
        elif solucion_pis and 'nodos_salida' in solucion_pis:
            self.origenes_pis = list(solucion_pis['nodos_salida'])
        else:
            # Buscar en parent
            parent_window = parent
            while parent_window and not hasattr(parent_window, 'datos_pid'):
                parent_window = parent_window.GetParent() if hasattr(parent_window, 'GetParent') else None
            if parent_window and hasattr(parent_window, 'datos_pid') and parent_window.datos_pid:
                self.origenes_pis = parent_window.datos_pid.get('nodos_salida', ['A1', 'A2'])
            else:
                self.origenes_pis = ['A1', 'A2']
        
        print(f"✅ Orígenes extraídos de PI^S: {self.origenes_pis}")
        
        # ═══════════════════════════════════════════════════════════════════
        # ✅ Extraer rutas robustas AL INICIALIZAR para mostrar en UI
        # ═══════════════════════════════════════════════════════════════════
        self.rutas_robustas_cache = None
        self._preparar_solucion_robusta()
        self._extraer_rutas_al_iniciar()
        
        self._crear_interfaz()
        self.Centre()
    
    def _buscar_vehiculos_piid(self, parent):
        """Busca los vehículos de PII^D en la jerarquía de ventanas"""
        import sys
        print(f"\n{'='*60}")
        print(f"🔍 BUSCANDO VEHÍCULOS DE PII^D...")
        print(f"{'='*60}")
        print(f"   Parent type: {parent.__class__.__name__ if parent else 'None'}")
        sys.stdout.flush()
        
        # Método 1: Buscar en el parent (DialogoModuloPIS)
        if parent:
            print(f"   Parent tiene datos_piid: {hasattr(parent, 'datos_piid')}")
            if hasattr(parent, 'datos_piid') and parent.datos_piid:
                datos = parent.datos_piid
                print(f"   Claves en datos_piid: {list(datos.keys())}")
                
                # Buscar vehículos directamente
                vehiculos = datos.get('vehiculos', None)
                
                # ✅ CORRECCIÓN: Si no hay vehiculos directamente, buscar en nivel anidado
                if not vehiculos and 'datos_piid' in datos:
                    print(f"   → Buscando en nivel anidado datos_piid['datos_piid']...")
                    datos_anidado = datos.get('datos_piid', {})
                    if datos_anidado:
                        print(f"   → Claves en datos_piid anidado: {list(datos_anidado.keys())}")
                        vehiculos = datos_anidado.get('vehiculos', None)
                
                if vehiculos:
                    self.vehiculos_piid = vehiculos
                    print(f"✅ Encontrados en parent (PI^S): {len(vehiculos)} vehículos")
                    for v in vehiculos:
                        print(f"   - {v['id']}: capacidad={v['capacity']}")
                    print(f"{'='*60}\n")
                    return
        
        # Método 2: Buscar subiendo la jerarquía
        current = parent
        nivel = 0
        while current:
            nivel += 1
            print(f"   Nivel {nivel}: {current.__class__.__name__}")
            
            if hasattr(current, 'datos_piid') and current.datos_piid:
                datos = current.datos_piid
                print(f"   → Tiene datos_piid con claves: {list(datos.keys())}")
                
                vehiculos = datos.get('vehiculos', None)
                # Buscar en nivel anidado
                if not vehiculos and 'datos_piid' in datos:
                    vehiculos = datos.get('datos_piid', {}).get('vehiculos', None)
                
                if vehiculos:
                    self.vehiculos_piid = vehiculos
                    print(f"✅ Encontrados en nivel {nivel}: {len(vehiculos)} vehículos")
                    for v in vehiculos:
                        print(f"   - {v['id']}: capacidad={v['capacity']}")
                    print(f"{'='*60}\n")
                    return
            
            # Siguiente nivel
            if hasattr(current, 'GetParent'):
                current = current.GetParent()
            else:
                break
        
        # Método 3: Buscar en ventanas top-level
        print(f"   Buscando en ventanas top-level...")
        for window in wx.GetTopLevelWindows():
            window_name = window.__class__.__name__
            has_datos = hasattr(window, 'datos_piid') and window.datos_piid is not None
            print(f"   → {window_name}: tiene datos_piid={has_datos}")
            if has_datos:
                datos = window.datos_piid
                print(f"      Claves: {list(datos.keys())}")
                
                vehiculos = datos.get('vehiculos', None)
                # Buscar en nivel anidado
                if not vehiculos and 'datos_piid' in datos:
                    vehiculos = datos.get('datos_piid', {}).get('vehiculos', None)
                
                if vehiculos:
                    self.vehiculos_piid = vehiculos
                    print(f"✅ Encontrados en {window_name}: {len(vehiculos)} vehículos")
                    for v in vehiculos:
                        print(f"   - {v['id']}: capacidad={v['capacity']}")
                    print(f"{'='*60}\n")
                    return
        
        print(f"⚠️ No se encontraron vehículos de PII^D")
        print(f"{'='*60}\n")
    
    def _preparar_solucion_robusta(self):
        """Prepara solucion_robusta_final si no existe"""
        # ✅ Proteger contra modelo_pis None
        if self.modelo_pis is None:
            print("\n⚠️  WARNING: modelo_pis es None - no hay datos de PI^S")
            return
            
        if not hasattr(self.modelo_pis, 'solucion_robusta_final') or not self.modelo_pis.solucion_robusta_final:
            print("\n⚠️  WARNING: solucion_robusta_final no disponible")
            print("   Creando solucion_robusta_final desde solucion_estocastica...")
            
            if hasattr(self.modelo_pis, 'solucion_estocastica') and self.modelo_pis.solucion_estocastica:
                self.modelo_pis.solucion_robusta_final = {
                    'tipo_solucion': 'estocastica',
                    'X': self.modelo_pis.solucion_estocastica.get('X', {}),
                    'Y': self.modelo_pis.solucion_estocastica.get('Y', {}),
                    'nodos_salida': self.origenes_pis,
                    'valor_criterio': self.modelo_pis.solucion_estocastica.get('costo_total', 0),
                    'costo_total': self.modelo_pis.solucion_estocastica.get('costo_total', 0)
                }
                print("   ✅ solucion_robusta_final creada desde solucion_estocastica")
            elif self.solucion_pis and 'X' in self.solucion_pis:
                self.modelo_pis.solucion_robusta_final = {
                    'tipo_solucion': 'estocastica',
                    'X': self.solucion_pis.get('X', {}),
                    'Y': self.solucion_pis.get('Y', {}),
                    'nodos_salida': self.origenes_pis,
                    'valor_criterio': self.solucion_pis.get('costo_total', 0),
                    'costo_total': self.solucion_pis.get('costo_total', 0)
                }
                print("   ✅ solucion_robusta_final creada desde solucion_pis")
        else:
            # ✅ Asegurar que nodos_salida esté en solucion_robusta_final
            if 'nodos_salida' not in self.modelo_pis.solucion_robusta_final:
                self.modelo_pis.solucion_robusta_final['nodos_salida'] = self.origenes_pis
            print("✅ solucion_robusta_final ya disponible")
    
    def _extraer_rutas_al_iniciar(self):
        """Extrae rutas robustas al inicializar para mostrar en la UI"""
        # ✅ Proteger contra modelo_pis None
        if self.modelo_pis is None:
            print("⚠️ No se pueden extraer rutas: modelo_pis es None")
            self.num_rutas_robustas = 0
            self.personas_robustas = 0
            self.rutas_robustas_cache = None
            return
            
        try:
            from PII_Flota_Asig_Robusta import extraer_rutas_robustas_para_flota
            
            self.rutas_robustas_cache = extraer_rutas_robustas_para_flota(self.modelo_pis)
            self.num_rutas_robustas = len(self.rutas_robustas_cache)
            
            # Calcular personas totales
            personas_total = sum(r.get('personas', 0) for r in self.rutas_robustas_cache.values())
            self.personas_robustas = personas_total
            print(f"✅ Rutas robustas pre-extraídas: {self.num_rutas_robustas} rutas, {personas_total} personas")
            
        except Exception as e:
            print(f"⚠️ No se pudieron extraer rutas al iniciar: {e}")
            import traceback
            traceback.print_exc()
            self.num_rutas_robustas = 0
            self.personas_robustas = 0
            self.rutas_robustas_cache = None
    
    def _crear_interfaz(self):
        """Crea interfaz del módulo PII^R"""
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Título
        titulo = wx.StaticText(panel, label="🛡️ MÓDULO IV: FLOTA ROBUSTA (PII^R)")
        font = wx.Font(14, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font)
        titulo.SetForegroundColour(wx.Colour(231, 76, 60))  # COLOR_PELIGRO
        sizer.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 15)
        
        # Info de PI^S
        personas_rob = getattr(self, 'personas_robustas', 0)
        info_text = (
            f"📊 Datos de entrada desde PI^S:\n\n"
            f"Status: {self.solucion_pis.get('status', 'N/A')}\n"
            f"Valor esperado E[Z]: ${self.solucion_pis.get('costo_total', 0):.2f}\n"
            f"Orígenes: {', '.join(self.origenes_pis)}\n"
            f"Rutas robustas: {self.num_rutas_robustas} ({personas_rob} personas)"
        )
        info_panel = wx.StaticText(panel, label=info_text)
        info_panel.SetBackgroundColour(wx.Colour(236, 240, 241))
        sizer.Add(info_panel, 0, wx.ALL | wx.EXPAND, 10)
        
        # Notebook
        notebook = wx.Notebook(panel)
        
        # Pestaña: Robustez
        panel_robustez = self._crear_panel_robustez(notebook)
        notebook.AddPage(panel_robustez, "🛡️ Robustez")
        
        # Pestaña: Flota
        panel_flota = self._crear_panel_flota(notebook)
        notebook.AddPage(panel_flota, "🚗 Flota")
        
        # Pestaña: Resultados
        self.panel_resultados = self._crear_panel_resultados(notebook)
        notebook.AddPage(self.panel_resultados, "📈 Resultados")
        
        # Pestaña: ARO (Adaptive Robust Optimization)
        if ARO_DISPONIBLE:
            self.panel_aro = self._crear_panel_aro(notebook)
            notebook.AddPage(self.panel_aro, "🎯 ARO")
        
        # Pestaña: Caracterización intuicionista a posteriori (§4.5)
        # (sustituye a la antigua «Conversión Neutrosófica», ya obsoleta)
        self.panel_intuicionista = self._crear_panel_intuicionista(notebook)
        notebook.AddPage(self.panel_intuicionista, "🧭 Caracterización intuicionista")
        
        sizer.Add(notebook, 1, wx.EXPAND | wx.ALL, 10)
        
        # Botones
        sizer_botones = wx.BoxSizer(wx.HORIZONTAL)
        
        btn_resolver = wx.Button(panel, label="⚡ RESOLVER PII^R")
        btn_resolver.SetBackgroundColour(wx.Colour(46, 204, 113))
        btn_resolver.SetForegroundColour(wx.WHITE)
        font_btn = wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        btn_resolver.SetFont(font_btn)
        btn_resolver.Bind(wx.EVT_BUTTON, self.on_resolver)
        
        btn_exportar = wx.Button(panel, label="📊 Exportar")
        btn_exportar.Bind(wx.EVT_BUTTON, self.on_exportar)
        
        btn_cerrar = wx.Button(panel, wx.ID_CANCEL, "🚪 Cerrar")
        
        sizer_botones.AddStretchSpacer()
        sizer_botones.Add(btn_resolver, 0, wx.RIGHT, 10)
        sizer_botones.Add(btn_exportar, 0, wx.RIGHT, 10)
        sizer_botones.Add(btn_cerrar, 0)
        
        sizer.Add(sizer_botones, 0, wx.ALL | wx.EXPAND, 15)
        panel.SetSizer(sizer)
        
        # ✅ Cargar resultados previos si existen
        self._cargar_resultados_previos()
    
    def _crear_panel_robustez(self, parent):
        """Panel de parámetros de robustez"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        info = wx.StaticText(panel,
                            label="Parámetros de incertidumbre temporal\n"
                                  "Box uncertainty: τ^rob = (1 + ρ) · τ^nominal")
        sizer.Add(info, 0, wx.ALL, 10)
        
        # Formulario
        form_sizer = wx.FlexGridSizer(3, 2, 15, 20)
        form_sizer.AddGrowableCol(1)
        
        self.controles = {}
        params = [
            ("ρ_duracion (incertidumbre duración):", "0.25"),
            ("ρ_reposicion (incertidumbre reposición):", "0.25"),
            ("Tiempo límite (s):", "300")
        ]
        
        for lbl, val in params:
            label = wx.StaticText(panel, label=lbl)
            ctrl = wx.TextCtrl(panel, value=val)
            form_sizer.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            form_sizer.Add(ctrl, 1, wx.EXPAND)
            self.controles[lbl] = ctrl
        
        sizer.Add(form_sizer, 0, wx.EXPAND | wx.ALL, 20)
        
        # Explicación
        explicacion = wx.StaticText(panel, label="")
        explicacion.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_ITALIC, wx.FONTWEIGHT_NORMAL))
        sizer.Add(explicacion, 0, wx.ALL, 20)

        # 🆕 v-2026-10-13: la interpretación sigue a los valores escritos (antes fija en 25 %)
        def _actualizar_interpretacion(evt=None):
            def _val(clave):
                try:
                    return float(self.controles[clave].GetValue().replace(',', '.'))
                except Exception:
                    return None
            rd = _val("ρ_duracion (incertidumbre duración):")
            rr = _val("ρ_reposicion (incertidumbre reposición):")
            txt = "💡 Interpretación (caja de factor uniforme, Ec. 4.5):\n"
            txt += (f"• ρ_duracion = {rd:.2f} → cada duración se protege a ⌈(1 + {rd:.2f})·τ̄_r⌉, "
                    f"es decir, hasta {rd*100:.0f} % mayor\n") if rd is not None else "• ρ_duracion: valor no válido\n"
            txt += (f"• ρ_reposicion = {rr:.2f} → tiempos de reposición hasta {rr*100:.0f} % mayores\n"
                    ) if rr is not None else "• ρ_reposicion: valor no válido\n"
            txt += ("• El plan es factible para toda duración dentro de la caja (Proposición 4.1); "
                    "la capa ARO usa la envolvente de los escenarios de P_I^S (Ec. 4.58)")
            explicacion.SetLabel(txt)
            panel.Layout()
            if evt is not None:
                evt.Skip()
        for _c in self.controles.values():
            _c.Bind(wx.EVT_TEXT, _actualizar_interpretacion)
        _actualizar_interpretacion()
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_flota(self, parent):
        """Panel de configuración de flota - USA VEHÍCULOS DE PII^D SI ESTÁN DISPONIBLES"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # ═══════════════════════════════════════════════════════════════════
        # ✅ CORREGIDO: USAR VEHÍCULOS DE PII^D SI ESTÁN DISPONIBLES
        # ═══════════════════════════════════════════════════════════════════
        personas = getattr(self, 'personas_robustas', 0)
        num_origenes = len(self.origenes_pis) if self.origenes_pis else 1
        
        # Verificar si tenemos vehículos de PII^D (buscados en __init__)
        if self.vehiculos_piid and len(self.vehiculos_piid) > 0:
            # ═══════════════════════════════════════════════════════════════
            # ✅ USAR VEHÍCULOS DE PII^D (configuración original del usuario)
            # ═══════════════════════════════════════════════════════════════
            vehiculos_a_usar = self.vehiculos_piid
            print(f"✅ _crear_panel_flota: Usando {len(vehiculos_a_usar)} vehículos de PII^D")
            
            info_text = f"Configuración de flota vehicular\n"
            info_text += f"📍 Orígenes detectados de PI^S: {', '.join(self.origenes_pis)}\n"
            info_text += f"✅ Usando {len(vehiculos_a_usar)} vehículos de PII^D (capacidades originales)"
        else:
            # ═══════════════════════════════════════════════════════════════
            # Calcular flota sugerida (solo si NO hay vehículos de PII^D)
            # ═══════════════════════════════════════════════════════════════
            print(f"⚠️ _crear_panel_flota: Sin vehículos de PII^D, calculando flota sugerida")
            
            capacidad_vehiculo = 30
            vehiculos_por_capacidad = max(1, (personas + 59) // 60)
            num_vehiculos = max(num_origenes, vehiculos_por_capacidad)
            num_vehiculos = max(4, num_vehiculos)
            
            # Crear lista de vehículos sugeridos
            vehiculos_a_usar = []
            for i in range(num_vehiculos):
                origen = self.origenes_pis[i % len(self.origenes_pis)] if self.origenes_pis else "Depot"
                vehiculos_a_usar.append({
                    'id': f"V{i+1}",
                    'capacity': capacidad_vehiculo,
                    'fixed_cost': 100.0,
                    'origin': origen
                })
            
            info_text = f"Configuración de flota vehicular\n"
            info_text += f"📍 Orígenes detectados de PI^S: {', '.join(self.origenes_pis)}\n"
            info_text += f"⚠️ Sin vehículos de PII^D → Flota sugerida: {num_vehiculos} vehículos de {capacidad_vehiculo}p"
        
        info = wx.StaticText(panel, label=info_text)
        sizer.Add(info, 0, wx.ALL, 10)
        
        # Grid de vehículos
        self.grid_vehiculos = wx.grid.Grid(panel)
        # 🆕 v-2026-10: layout IDÉNTICO al que lee la resolución del robusto
        #    (0 ID, 1 Cap, 2 Costo, 3 Vel, 4 MáxViajes, 5 Retorna). Antes el grid
        #    se creaba con 3=Origen y 4=Retorna, y la lectura tomaba el '1' de
        #    Retorna como K=1 y dejaba a todos los vehículos sin retorno.
        self.grid_vehiculos.CreateGrid(len(vehiculos_a_usar), 6)
        self.grid_vehiculos.SetColLabelValue(0, "ID")
        self.grid_vehiculos.SetColLabelValue(1, "Capacidad")
        self.grid_vehiculos.SetColLabelValue(2, "Costo Fijo")
        self.grid_vehiculos.SetColLabelValue(3, "Velocidad (km/h)")
        self.grid_vehiculos.SetColLabelValue(4, "Máx. viajes (K)")
        self.grid_vehiculos.SetColLabelValue(5, "🔄 Retorna")
        
        attr = wx.grid.GridCellAttr()
        attr.SetEditor(wx.grid.GridCellBoolEditor())
        attr.SetRenderer(wx.grid.GridCellBoolRenderer())
        self.grid_vehiculos.SetColAttr(5, attr)
        
        # Llenar con datos de vehículos (de PII^D o sugeridos)
        for i, v in enumerate(vehiculos_a_usar):
            self.grid_vehiculos.SetCellValue(i, 0, str(v.get('id', f"V{i+1}")))
            self.grid_vehiculos.SetCellValue(i, 1, str(v.get('capacity', 30)))
            self.grid_vehiculos.SetCellValue(i, 2, str(v.get('fixed_cost', 100.0)))
            # 🆕 v-2026-10: velocidad y K propios del vehículo de P_II^D
            self.grid_vehiculos.SetCellValue(i, 3, str(v.get('speed', v.get('avg_speed_kmh', 30))))
            self.grid_vehiculos.SetCellValue(i, 4, str(v.get('max_trips', v.get('max_viajes', 5))))
            retorna = v.get('retorna_origen', True)
            self.grid_vehiculos.SetCellValue(i, 5, "1" if retorna else "")
        
        sizer.Add(self.grid_vehiculos, 1, wx.EXPAND | wx.ALL, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_resultados(self, parent):
        """Panel de resultados"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        self.text_resultados = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP)
        font_mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.text_resultados.SetFont(font_mono)
        self.text_resultados.SetValue("Los resultados aparecerán aquí después de resolver PII^R...\n")
        
        sizer.Add(self.text_resultados, 1, wx.EXPAND | wx.ALL, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _crear_panel_aro(self, parent):
        """Panel de configuración y resultados ARO (Adaptive Robust Optimization)"""
        panel = wx.Panel(parent)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # ═══════════════════════════════════════════════════════════════
        # SECCIÓN 1: CONFIGURACIÓN ARO
        # ═══════════════════════════════════════════════════════════════
        titulo = wx.StaticText(panel, label="🎯 ADAPTIVE ROBUST OPTIMIZATION (ARO)")
        titulo.SetFont(wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        titulo.SetForegroundColour(wx.Colour(142, 68, 173))
        sizer.Add(titulo, 0, wx.ALL, 10)
        
        # Checkbox para activar ARO
        self.check_usar_aro = wx.CheckBox(panel, label="✅ Activar enfoque ARO (se ejecuta junto con Static RO)")
        self.check_usar_aro.SetValue(False)
        self.check_usar_aro.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        sizer.Add(self.check_usar_aro, 0, wx.ALL, 10)
        
        # Parámetros ARO en horizontal
        params_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # σ_relativo
        params_sizer.Add(wx.StaticText(panel, label="σ_relativo % (sin anclaje):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.ctrl_sigma_aro = wx.TextCtrl(panel, value="15", size=(60, -1))
        params_sizer.Add(self.ctrl_sigma_aro, 0, wx.RIGHT, 20)
        
        # Γ (Gamma)
        params_sizer.Add(wx.StaticText(panel, label="Γ (solo modo afín genérico):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.ctrl_gamma_aro = wx.TextCtrl(panel, value="auto", size=(60, -1))
        params_sizer.Add(self.ctrl_gamma_aro, 0, wx.RIGHT, 20)
        
        # Costo peor caso
        self.check_costo_peor_aro = wx.CheckBox(panel, label="Usar distancias peor caso")
        self.check_costo_peor_aro.SetValue(True)
        params_sizer.Add(self.check_costo_peor_aro, 0, wx.ALIGN_CENTER_VERTICAL)
        
        sizer.Add(params_sizer, 0, wx.ALL, 10)
        
        # Separador
        sizer.Add(wx.StaticLine(panel), 0, wx.EXPAND | wx.ALL, 5)
        
        # ═══════════════════════════════════════════════════════════════
        # SECCIÓN 2: RESULTADOS ARO Y COMPARACIÓN
        # ═══════════════════════════════════════════════════════════════
        lbl_resultados = wx.StaticText(panel, label="📊 RESULTADOS ARO Y COMPARACIÓN CON STATIC RO")
        lbl_resultados.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        lbl_resultados.SetForegroundColour(wx.Colour(41, 128, 185))
        sizer.Add(lbl_resultados, 0, wx.ALL, 10)
        
        # Área de texto para resultados ARO
        self.text_resultados_aro = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP)
        self.text_resultados_aro.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        self.text_resultados_aro.SetValue(
            "Los resultados de ARO aparecerán aquí después de resolver.\n\n"
            "Para usar ARO:\n"
            "1. Active la casilla 'Activar enfoque ARO'\n"
            "2. El conjunto de incertidumbre es la envolvente de los escenarios de P_I^S\n"
            "   (Ec. 4.58): una restricción de duración por escenario (Ec. 4.59).\n"
            "   σ y Γ solo intervienen si no hay anclaje (modo afín genérico).\n"
            "3. Presione 'RESOLVER PII^R'\n\n"
            "Se resolverán AMBOS enfoques (Static RO y ARO) y se mostrará\n"
            "una comparación automática de los resultados."
        )
        sizer.Add(self.text_resultados_aro, 1, wx.EXPAND | wx.ALL, 10)
        
        panel.SetSizer(sizer)
        return panel
    
    def _mostrar_resultados_aro(self, resultado_static, resultado_aro, comparador):
        """Muestra resultados ARO en la pestaña dedicada"""
        if not hasattr(self, 'text_resultados_aro'):
            return
        
        texto = []
        texto.append("═" * 70)
        texto.append("         COMPARACIÓN: STATIC RO vs ARO")
        texto.append("═" * 70)
        texto.append("")
        
        # Desglose de costos COMPLETO
        texto.append("┌─────────────────────────┬────────────────┬────────────────┐")
        texto.append("│      COSTOS             │   STATIC RO    │      ARO       │")
        texto.append("├─────────────────────────┼────────────────┼────────────────┤")
        
        cf_s = resultado_static.get('costo_fijo', 0)
        cf_a = resultado_aro.costo_fijo if resultado_aro else 0
        texto.append(f"│ Costo Fijo (vehículos)  │ ${cf_s:>12,.2f} │ ${cf_a:>12,.2f} │")
        
        cv_s = resultado_static.get('costo_variable', 0)
        cv_a = resultado_aro.costo_variable if resultado_aro else 0
        texto.append(f"│ Costo Variable (transp) │ ${cv_s:>12,.2f} │ ${cv_a:>12,.2f} │")
        
        texto.append("├─────────────────────────┼────────────────┼────────────────┤")
        co_s = resultado_static.get('costo_operacional', cf_s + cv_s)
        co_a = resultado_aro.costo_operacional if resultado_aro else 0
        texto.append(f"│ Costo Operacional       │ ${co_s:>12,.2f} │ ${co_a:>12,.2f} │")
        
        texto.append("├─────────────────────────┼────────────────┼────────────────┤")
        ms_s = resultado_static.get('makespan', 0)
        ms_a = resultado_aro.makespan_peor_caso if resultado_aro else 0
        # Calcular costo del makespan (peso=10)
        peso_ms = 10.0
        cm_s = peso_ms * ms_s
        cm_a = peso_ms * ms_a
        texto.append(f"│ Costo Makespan (×{peso_ms:.0f})   │ ${cm_s:>12,.2f} │ ${cm_a:>12,.2f} │")
        
        texto.append("├─────────────────────────┼────────────────┼────────────────┤")
        costo_s = resultado_static.get('costo_total', 0)
        costo_a = resultado_aro.costo_total if resultado_aro else 0
        texto.append(f"│ COSTO TOTAL             │ ${costo_s:>12,.2f} │ ${costo_a:>12,.2f} │")
        texto.append("└─────────────────────────┴────────────────┴────────────────┘")
        texto.append("")
        
        # Tabla de makespan y recursos
        texto.append("┌─────────────────────────┬────────────────┬────────────────┐")
        texto.append("│      MÉTRICAS           │   STATIC RO    │      ARO       │")
        texto.append("├─────────────────────────┼────────────────┼────────────────┤")
        
        texto.append(f"│ Makespan (peor caso)    │ {ms_s:>12.1f} ut │ {ms_a:>12.1f} ut │")
        
        ms_a_nom = resultado_aro.makespan_nominal if resultado_aro else 0
        texto.append(f"│ Makespan (nominal)      │       -        │ {ms_a_nom:>12.1f} ut │")
        
        veh_s = resultado_static.get('vehiculos_usados', 0)
        veh_a = resultado_aro.vehiculos_usados if resultado_aro else 0
        texto.append(f"│ Vehículos usados        │ {veh_s:>14} │ {veh_a:>14} │")
        
        viajes_s = resultado_static.get('viajes_totales', 0)
        viajes_a = resultado_aro.viajes_totales if resultado_aro else 0
        texto.append(f"│ Viajes (slots únicos)   │ {viajes_s:>14} │ {viajes_a:>14} │")
        
        rutas_a = resultado_aro.rutas_servidas if resultado_aro and hasattr(resultado_aro, 'rutas_servidas') else viajes_a
        texto.append(f"│ Rutas servidas          │       -        │ {rutas_a:>14} │")
        
        texto.append("└─────────────────────────┴────────────────┴────────────────┘")
        texto.append("")
        
        # Análisis de diferencias
        comp = comparador.comparar()
        texto.append("─" * 70)
        texto.append("ANÁLISIS DE DIFERENCIAS")
        texto.append("─" * 70)
        texto.append(f"   Diferencia en costo total:       ${comp['costos']['diferencia']:+,.2f} ({comp['costos']['mejora_pct']:+.1f}%)")
        texto.append(f"   Diferencia en costo operacional: ${comp['costos'].get('diferencia_operacional', co_s-co_a):+,.2f}")
        texto.append(f"   Diferencia en costo fijo:        ${cf_s - cf_a:+,.2f}")
        texto.append(f"   Diferencia en costo variable:    ${cv_s - cv_a:+,.2f}")
        texto.append(f"   Diferencia en makespan:          {ms_s - ms_a:+.1f} ut ({comp['makespan']['mejora_pct']:+.1f}%)")
        texto.append("")
        
        # Métricas de adaptabilidad ARO
        texto.append("─" * 70)
        texto.append("MÉTRICAS DE ADAPTABILIDAD ARO")
        texto.append("─" * 70)
        if resultado_aro:
            texto.append(f"   σ_relativo:          {resultado_aro.sigma_relativo:.1%}")
            texto.append(f"   Conjunto:            envolvente de escenarios (Ec. 4.58); Γ no interviene (Prop. 4.4)")
            texto.append(f"   Rango de adaptación: {resultado_aro.rango_adaptacion_pct:.1f}%")
            texto.append(f"   Sensibilidad prom:   {resultado_aro.sensibilidad_promedio:.4f}")
            texto.append(f"   Sensibilidad máx:    {resultado_aro.sensibilidad_maxima:.4f}")
        texto.append("")
        
        # Recomendación
        texto.append("═" * 70)
        texto.append(f"RECOMENDACIÓN: {comp['recomendacion']}")
        texto.append("═" * 70)
        
        self.text_resultados_aro.SetValue("\n".join(texto))
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🧭 CARACTERIZACIÓN INTUICIONISTA A POSTERIORI (§4.5 de la tesis)
    #    Sustituye a la antigua «Conversión Neutrosófica» (Neutrosofico.py y
    #    VentanasNeutrosoficas.py quedan OBSOLETOS y ya no se importan).
    # ═══════════════════════════════════════════════════════════════════════
    def _mapa_nombres_nodos(self):
        """{código de nodo: nombre real} desde la tabla de nodos (columna Nombre/Ubicación)."""
        mapa = {}
        try:
            g = self.grid_nodos
            for fila in range(g.GetNumberRows()):
                nid = g.GetCellValue(fila, 0).strip()
                nom = g.GetCellValue(fila, 2).strip()
                if nid and nom:
                    mapa[nid] = nom.split(',')[0].strip()
        except Exception:
            pass
        return mapa

    def _crear_panel_intuicionista(self, parent):
        panel = wx.lib.scrolledpanel.ScrolledPanel(parent, -1)
        sizer = wx.BoxSizer(wx.VERTICAL)
        titulo = wx.StaticText(panel, label="🧭 CARACTERIZACIÓN INTUICIONISTA A POSTERIORI (§4.5)")
        titulo.SetFont(wx.Font(13, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        titulo.SetForegroundColour(wx.Colour(31, 78, 120))
        sizer.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 12)
        desc = wx.StaticText(panel, label=(
            "Sobre el plan P_II^ARO resuelto, cada ruta r recibe ⟨μ, ν⟩ y π = 1 − μ − ν (Ecs. 4.67–4.70):\n"
            "  μ = 1 − Δτ(r)/τ̄_r          fracción de la duración nominal que ningún escenario altera\n"
            "  π = min{Δτ(r), T_max − τ̄_r}/τ̄_r   desviación que el horizonte todavía absorbe\n"
            "  ν = max{0, τ̄_r + Δτ(r) − T_max}/τ̄_r   desviación que excede el horizonte\n"
            "No introduce variables ni modifica ningún modelo. Ranking de refuerzo: ν↓, luego π↓."))
        desc.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        sizer.Add(desc, 0, wx.ALL | wx.ALIGN_CENTER, 6)
        sizer.Add(wx.StaticLine(panel), 0, wx.EXPAND | wx.ALL, 8)

        fila = wx.BoxSizer(wx.HORIZONTAL)
        fila.Add(wx.StaticText(panel, label="Etiqueta de la instancia:"), 0,
                 wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.ctrl_etiqueta_intu = wx.TextCtrl(panel, value="I-01", size=(90, -1))
        fila.Add(self.ctrl_etiqueta_intu, 0, wx.RIGHT, 18)
        self.btn_generar_intu = wx.Button(panel, label="🧭 GENERAR CARACTERIZACIÓN", size=(260, 44))
        self.btn_generar_intu.SetBackgroundColour(wx.Colour(31, 78, 120))
        self.btn_generar_intu.SetForegroundColour(wx.WHITE)
        self.btn_generar_intu.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        self.btn_generar_intu.Bind(wx.EVT_BUTTON, self.on_generar_intuicionista)
        fila.Add(self.btn_generar_intu, 0)
        sizer.Add(fila, 0, wx.ALL | wx.ALIGN_CENTER, 8)

        botones = wx.GridSizer(rows=2, cols=3, hgap=10, vgap=10)
        self.btns_intu = {}
        for clave, rotulo in (('composicion', "📊 Composición por ruta"),
                              ('triangulo', "📐 Triángulo intuicionista"),
                              ('exposicion', "⏱️ Exposición al horizonte"),
                              ('por_origen', "🏠 Por origen"),
                              ('excel', "💾 Exportar Excel + PNG"),
                              ('texto', "📋 Resumen y verificaciones")):
            b = wx.Button(panel, label=rotulo, size=(230, 40))
            b.Bind(wx.EVT_BUTTON, lambda e, c=clave: self.on_accion_intuicionista(c))
            b.Enable(False)
            self.btns_intu[clave] = b
            botones.Add(b, 0, wx.EXPAND)
        sizer.Add(botones, 0, wx.ALL | wx.ALIGN_CENTER, 10)

        self.text_intu = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP,
                                     size=(-1, 300))
        self.text_intu.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        self.text_intu.SetValue("Resuelva primero P_II^R con ARO activado y presione «GENERAR CARACTERIZACIÓN».")
        sizer.Add(self.text_intu, 1, wx.EXPAND | wx.ALL, 10)
        panel.SetSizer(sizer)
        panel.SetupScrolling(scroll_x=False, scroll_y=True)
        return panel

    def _modelo_aro_resuelto(self):
        sp = getattr(self, 'solucion_piir', None)
        return sp.get('aro_modelo') if isinstance(sp, dict) else None

    def on_generar_intuicionista(self, event=None):
        modelo = self._modelo_aro_resuelto()
        if modelo is None:
            wx.MessageBox("Debe resolver P_II^R con «Activar enfoque ARO» antes de caracterizar las rutas.",
                          "P_II^ARO no resuelto", wx.OK | wx.ICON_WARNING)
            return
        try:
            from Intuicionista import analisis_intuicionista_completo
        except ImportError as e:
            wx.MessageBox(f"No se pudo importar Intuicionista.py:\n{e}\n\n"
                          "Colóquelo en la misma carpeta que Interfaz.py.",
                          "Error de importación", wx.OK | wx.ICON_ERROR)
            return
        import os, tempfile
        etq = self.ctrl_etiqueta_intu.GetValue().strip() if hasattr(self, 'ctrl_etiqueta_intu') else ""
        carpeta = os.path.join(tempfile.gettempdir(), "_intuicionista_" + (etq or "inst"))
        try:
            self.caracterizacion_intu = analisis_intuicionista_completo(modelo, carpeta, etiqueta=etq)
        except Exception as e:
            import traceback
            wx.MessageBox(f"Error en la caracterización:\n{e}\n\n{traceback.format_exc()}",
                          "Error", wx.OK | wx.ICON_ERROR)
            return
        self.text_intu.SetValue(self.caracterizacion_intu.texto())
        for b in self.btns_intu.values():
            b.Enable(True)

    def on_accion_intuicionista(self, clave):
        ci = getattr(self, 'caracterizacion_intu', None)
        if ci is None:
            return
        import os, shutil
        archivos = getattr(ci, 'archivos', {}) or {}
        if clave == 'texto':
            self.text_intu.SetValue(ci.texto())
            return
        if clave == 'excel':
            dlg = wx.DirDialog(self, "Carpeta donde guardar el Excel y los gráficos (PNG 300 ppp)")
            if dlg.ShowModal() == wx.ID_OK:
                destino = dlg.GetPath()
                copiados = []
                for ruta in archivos.values():
                    if ruta and os.path.exists(ruta):
                        shutil.copy2(ruta, destino)
                        copiados.append(os.path.basename(ruta))
                txt = os.path.splitext(archivos.get('excel', ''))[0] + ".txt"
                if os.path.exists(txt):
                    shutil.copy2(txt, destino)
                    copiados.append(os.path.basename(txt))
                wx.MessageBox("Guardados en:\n" + destino + "\n\n" + "\n".join(copiados),
                              "Exportación completa", wx.OK | wx.ICON_INFORMATION)
            dlg.Destroy()
            return
        ruta = archivos.get(clave)
        if not ruta or not os.path.exists(ruta):
            wx.MessageBox("Gráfico no disponible para esta instancia.", "Aviso", wx.OK | wx.ICON_INFORMATION)
            return
        dlg = wx.Dialog(self, title=os.path.basename(ruta), size=(980, 760),
                        style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        img = wx.Image(ruta, wx.BITMAP_TYPE_PNG)
        esc = min(940 / img.GetWidth(), 680 / img.GetHeight(), 1.0)
        img = img.Scale(int(img.GetWidth() * esc), int(img.GetHeight() * esc), wx.IMAGE_QUALITY_HIGH)
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(wx.StaticBitmap(dlg, -1, wx.Bitmap(img)), 1, wx.ALL | wx.ALIGN_CENTER, 8)
        s.Add(dlg.CreateButtonSizer(wx.OK), 0, wx.ALL | wx.ALIGN_CENTER, 8)
        dlg.SetSizer(s)
        dlg.ShowModal()
        dlg.Destroy()


    def _cargar_resultados_previos(self):
        """Carga resultados previos si existen en VentanaPrincipal"""
        ventana_principal = None
        current = self.GetParent()
        while current:
            if current.__class__.__name__ == 'VentanaPrincipal':
                ventana_principal = current
                break
            current = current.GetParent() if hasattr(current, 'GetParent') else None
        
        if ventana_principal and hasattr(ventana_principal, 'solucion_piir') and ventana_principal.solucion_piir:
            # Hay resultados previos - mostrarlos
            self.solucion_piir = ventana_principal.solucion_piir
            modelo_previo = self.solucion_piir.get('modelo', None)
            if modelo_previo:
                self._mostrar_resultados(modelo_previo)
                print("✅ Resultados PII^R previos cargados")
    
    def on_resolver(self, event):
        """Resuelve el modelo PII^R"""
        # ─── PARCHE OPCIÓN B: Confirmar edición pendiente en grids ───
        for grid_attr in ('grid_vehiculos', 'grid_escenarios',
                          'grid_distancias', 'grid_familias', 'grid_nodos_cap',
                          'grid_capacidades', 'grid_nodos'):
            grid = getattr(self, grid_attr, None)
            if grid is not None:
                try:
                    if grid.IsCellEditControlEnabled():
                        grid.SaveEditControlValue()
                        grid.HideCellEditControl()
                except Exception:
                    pass
        # ─── FIN PARCHE OPCIÓN B ───
        try:
            import sys
            import os
            
            dlg_progreso = wx.ProgressDialog(
                "Resolviendo PII^R",
                "Inicializando...",
                maximum=100,
                parent=self,
                style=wx.PD_APP_MODAL | wx.PD_AUTO_HIDE | wx.PD_ELAPSED_TIME
            )
            
            dlg_progreso.Update(10, "Importando módulos...")
            
            # Agregar directorio al path
            dir_actual = os.path.dirname(os.path.abspath(__file__))
            if dir_actual not in sys.path:
                sys.path.insert(0, dir_actual)
            
            from PII_Flota_Asig_Robusta import PII_Flota_Asig_Robusta, extraer_rutas_robustas_para_flota
            
            dlg_progreso.Update(20, "Extrayendo rutas robustas de PI^S...")
            
            # ✅ USAR CACHE SI ESTÁ DISPONIBLE, sino extraer
            if self.rutas_robustas_cache and len(self.rutas_robustas_cache) > 0:
                rutas_robustas = self.rutas_robustas_cache.copy()
                print(f"✅ Usando {len(rutas_robustas)} rutas del cache")
            else:
                # Preparar solucion_robusta_final si es necesario
                self._preparar_solucion_robusta()
                # Extraer rutas robustas
                rutas_robustas = extraer_rutas_robustas_para_flota(self.modelo_pis)
                self.rutas_robustas_cache = rutas_robustas
            
            # ✅ Actualizar contador
            self.num_rutas_robustas = len(rutas_robustas)
            print(f"✅ Rutas robustas a procesar: {self.num_rutas_robustas}")
            
            dlg_progreso.Update(40, "Configurando flota...")
            
            # Obtener configuración de flota
            vehiculos_data = []
            capacidad_max = 15  # Default
            _spd_def = int(getattr(self, '_defaults_flota', {}).get('avg_speed_kmh', 30))
            _kv_def = int(getattr(self, '_defaults_flota', {}).get('max_trips_per_vehicle', 5))
            
            for i in range(self.grid_vehiculos.GetNumberRows()):
                vid = self.grid_vehiculos.GetCellValue(i, 0)
                if vid:
                    cap = int(self.grid_vehiculos.GetCellValue(i, 1))
                    capacidad_max = max(capacidad_max, cap)  # Tomar máxima capacidad
                    
                    # 🆕 Nuevo layout de columnas: 3=Vel, 4=MáxViajes, 5=Retorna
                    try:
                        velocidad = float(self.grid_vehiculos.GetCellValue(i, 3))
                        if velocidad <= 0:
                            velocidad = _spd_def
                    except (ValueError, TypeError):
                        velocidad = _spd_def
                    try:
                        max_viajes = int(self.grid_vehiculos.GetCellValue(i, 4))
                        if max_viajes < 1:
                            max_viajes = _kv_def
                    except (ValueError, TypeError):
                        max_viajes = _kv_def
                    retorna_str = self.grid_vehiculos.GetCellValue(i, 5).strip()
                    retorna = retorna_str in ('1', 'True', 'true', 'TRUE', '✓')
                    
                    vehiculos_data.append({
                        'id': vid,
                        'capacity': cap,
                        'fixed_cost': float(self.grid_vehiculos.GetCellValue(i, 2)),
                        'speed': velocidad,        # 🆕 velocidad propia
                        'max_trips': max_viajes,    # 🆕 máx. viajes propio
                        'retorna_origen': retorna
                    })
            
            # ✅ CRÍTICO: Dividir rutas grandes ANTES de crear modelo
            print(f"\n{'='*80}")
            print(f"🔪 DIVISIÓN AUTOMÁTICA DE RUTAS GRANDES")
            print(f"{'='*80}")

            # ─── PARCHE OPCIÓN 3: capacidad agregada (Σ buses) ───
            capacidad_agregada = sum(v.get('capacity', 0) for v in vehiculos_data)
            if capacidad_agregada <= 0:
                capacidad_agregada = capacidad_max
            print(f"   Capacidad de bus máximo (referencia): {capacidad_max} pers")
            print(f"   Capacidad AGREGADA de flota (Σ cap):  {capacidad_agregada} pers")
            print(f"   → División por cap. agregada (evita explosión combinatoria)")
            print(f"   Rutas antes de división: {len(rutas_robustas)}")

            for rid, rdata in rutas_robustas.items():
                pers = rdata.get('personas', 0)
                orig = rdata.get('origen', 'N/A')
                marca = " ⚠️ EXCEDE Σcap" if pers > capacidad_agregada else ""
                print(f"      {rid}: {pers:.1f}p, origen={orig}{marca}")

            rutas_robustas = dividir_rutas_grandes(rutas_robustas, capacidad_agregada)
            # ─── FIN PARCHE OPCIÓN 3 ───

            print(f"\n   Rutas después de división: {len(rutas_robustas)}")
            
            # ✅ NUEVO: Verificar orígenes de vehículos vs rutas
            origenes_rutas = set(r.get('origen', '') for r in rutas_robustas.values())
            origenes_vehiculos = set(v.get('origin', '') for v in vehiculos_data)
            print(f"\n   Orígenes de rutas: {sorted(origenes_rutas)}")
            print(f"   Orígenes de vehículos: {sorted(origenes_vehiculos)}")
            
            # Verificar compatibilidad
            origenes_sin_vehiculo = origenes_rutas - origenes_vehiculos
            if origenes_sin_vehiculo:
                print(f"   ⚠️ ORÍGENES SIN VEHÍCULO: {origenes_sin_vehiculo}")
            
            print(f"{'='*80}\n")
            
            dlg_progreso.Update(50, "Creando modelo robusto...")
            
            # Parámetros de robustez
            rho_duracion = float(self.controles["ρ_duracion (incertidumbre duración):"].GetValue())
            rho_reposicion = float(self.controles["ρ_reposicion (incertidumbre reposición):"].GetValue())
            
            parametros_robustos = {
                'rho_duracion': rho_duracion,
                'rho_reposicion': rho_reposicion
            }
            
            # ✅ CORREGIDO: Heredar parámetros temporales de PI^S/PII^D
            parametros_tiempo = {
                'minutes_per_unit': 1,     # Default más conservador
                'makespan_weight': 10.0,
                'time_horizon_hours': 24,
                'start_hour': 8,
                'avg_speed_kmh': 30,
                'fuel_cost_per_km': 0.30,
                'service_time_per_person': 0.02
            }
            
            # Intentar heredar de modelo_pis
            if hasattr(self.modelo_pis, 'params') and self.modelo_pis.params:
                print(f"✅ Heredando parámetros de PI^S:")
                for key in parametros_tiempo.keys():
                    if key in self.modelo_pis.params:
                        parametros_tiempo[key] = self.modelo_pis.params[key]
                        print(f"   - {key}: {parametros_tiempo[key]}")
            
            # Intentar heredar de modelo_base (PII^D) si existe en el parent
            parent = self.GetParent()
            if hasattr(parent, 'datos_piid') and parent.datos_piid:
                datos_piid = parent.datos_piid
                # Buscar en nivel anidado si es necesario
                if 'datos_piid' in datos_piid:
                    datos_piid = datos_piid['datos_piid']
                
                if 'parametros_tiempo' in datos_piid:
                    params_piid = datos_piid['parametros_tiempo']
                    print(f"✅ Heredando parámetros de PII^D:")
                    for key in parametros_tiempo.keys():
                        if key in params_piid:
                            parametros_tiempo[key] = params_piid[key]
                            print(f"   - {key}: {parametros_tiempo[key]}")
            
            print(f"\n📊 Parámetros de tiempo finales:")
            for k, v in parametros_tiempo.items():
                print(f"   - {k}: {v}")
            
            # Crear modelo
            # 🆕 v-2026-10: matriz vehículo–origen de P_II^D (Ecs. 4.10 y 4.31)
            asignacion_vo_piid = None
            # Tras PI^S, datos_piid queda ANIDADO ({'datos_piid': {...}}): se busca a cualquier profundidad.
            def _buscar_vo(_d, _prof=0):
                if not isinstance(_d, dict) or _prof > 4:
                    return None
                if _d.get('asignacion_vo'):
                    return _d['asignacion_vo']
                return _buscar_vo(_d.get('datos_piid'), _prof + 1)
            try:
                _fuentes = [self, self.GetParent()] + list(wx.GetTopLevelWindows())
                for _w in _fuentes:
                    _r = _buscar_vo(getattr(_w, 'datos_piid', None) if _w else None)
                    if _r:
                        asignacion_vo_piid = _r
                        break
            except Exception:
                asignacion_vo_piid = None
            if not asignacion_vo_piid:
                print("   ⚠️  NO se encontró la matriz vehículo–origen de P_II^D: "
                      "R y ARO permitirán TODOS los pares (modelo más grande y lento). "
                      "Corra P_II^D antes que el robusto.")
            print(f"   🔗 Matriz vehículo–origen heredada de P_II^D: "
                  f"{sum(1 for x in (asignacion_vo_piid or {}).values() if x)} pares activos")
            self._asignacion_vo_piid = asignacion_vo_piid
            modelo_piir = PII_Flota_Asig_Robusta(
                rutas_problema_I=rutas_robustas,
                vehiculos=vehiculos_data,
                parametros_tiempo=parametros_tiempo,
                parametros_robustos=parametros_robustos,
                asignacion_vo=asignacion_vo_piid
            )
            
            # 🆕 Configurar retorno a origen por vehículo
            config_retorno = {v['id']: v.get('retorna_origen', True) for v in vehiculos_data}
            modelo_piir.configurar_retorno_vehiculos(config_retorno)
            
            dlg_progreso.Update(60, "Preprocesando rutas robustas...")
            
            # ✅ CRÍTICO: Obtener distancias y coordenadas de PI^S
            distancias_arcos = {}
            coordenadas = {}
            
            if hasattr(self.modelo_pis, 'arcos_dict'):
                distancias_arcos = self.modelo_pis.arcos_dict
                print(f"✅ Distancias heredadas de PI^S: {len(distancias_arcos)} arcos")
            else:
                print("⚠️  No se encontraron distancias en modelo_pis")
            
            if hasattr(self.modelo_pis, 'coordenadas'):
                coordenadas = self.modelo_pis.coordenadas
                print(f"✅ Coordenadas heredadas de PI^S: {len(coordenadas)} nodos")
                # Pasar coordenadas al modelo
                modelo_piir.coordenadas = coordenadas
            else:
                print("⚠️  No se encontraron coordenadas en modelo_pis")
            
            # ✅ Preprocesar con distancias reales
            # ✅ IMPORTANTE: Para PII^R usamos empaquetamiento='ninguno' porque:
            #    - Las rutas ya vienen optimizadas de PI^S (solución robusta)
            #    - El empaquetamiento adicional puede crear demandas infactibles
            #    - El modelo PII^R solo necesita asignar vehículos y programar viajes
            modelo_piir.preprocesar_rutas(
                distancias_arcos=distancias_arcos,
                empaquetamiento='ninguno',  # Las rutas de PI^S ya están optimizadas
                split_grandes=True
            )
            
            dlg_progreso.Update(70, "Construyendo parámetros robustos...")
            
            # ═══════════════════════════════════════════════════════════
            # 🆕 v3.2 — ANCLAR CAJA DEL PII^R A ESCENARIOS DE PI^S
            # (Tutora Principal): las distancias —y por tanto el tiempo—
            # varían según los escenarios del Modelo 1 estocástico, que
            # permanece sin variación. Solo el SOPORTE (sin probabilidades).
            # Si falla o no hay escenarios, se conserva el ρ_duración del
            # formulario (comportamiento heredado, nada se rompe).
            # ═══════════════════════════════════════════════════════════
            try:
                escenarios_pis_caja = []
                if hasattr(self, 'solucion_pis') and isinstance(getattr(self, 'solucion_pis', None), dict):
                    escenarios_pis_caja = self.solucion_pis.get('escenarios', []) or []
                if not escenarios_pis_caja and hasattr(self.modelo_pis, 'escenarios'):
                    escenarios_pis_caja = getattr(self.modelo_pis, 'escenarios', []) or []
                if escenarios_pis_caja and hasattr(modelo_piir, 'anclar_caja_a_escenarios_pis'):
                    print(f"\n🔗 Anclando caja robusta a {len(escenarios_pis_caja)} escenarios de PI^S...")
                    modelo_piir.anclar_caja_a_escenarios_pis(
                        escenarios_pis=escenarios_pis_caja,
                        correlacion_dist_demanda='positiva',
                        variacion_distancia=None  # 0.75 × var. demanda (coherente con ARO)
                    )
                else:
                    print("ℹ️  Sin escenarios de PI^S disponibles: caja con ρ_duración del formulario.")
            except Exception as e_anclar_caja:
                print(f"⚠️ Anclaje de caja a escenarios falló: {e_anclar_caja}")
                print("   Se usa el ρ_duración del formulario (comportamiento heredado).")
            
            # Construir parámetros robustos
            modelo_piir.construir_parametros_robustos()
            
            dlg_progreso.Update(80, "Resolviendo scheduling robusto...")
            
            # Resolver
            status = modelo_piir.resolver_scheduling_rutas(modo='rutas')
            
            dlg_progreso.Update(100, "Completado")
            dlg_progreso.Destroy()
            
            # Mostrar resultados
            from ortools.linear_solver import pywraplp
            if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
                self.solucion_piir = {
                    'status': status,
                    'makespan': modelo_piir.makespan if hasattr(modelo_piir, 'makespan') else None,
                    'modelo': modelo_piir
                }
                
                self._mostrar_resultados(modelo_piir)
                
                # ✅ Guardar datos (SIN PREGUNTAR por IA)
                ventana_principal = None
                current = self.GetParent()
                while current is not None:
                    if current.__class__.__name__ == 'VentanaPrincipal':
                        ventana_principal = current
                        break
                    current = current.GetParent()
                
                if ventana_principal is None:
                    top = wx.GetTopLevelParent(self)
                    if top and top.__class__.__name__ == 'VentanaPrincipal':
                        ventana_principal = top
                
                if ventana_principal:
                    ventana_principal.solucion_piir = self.solucion_piir
                    print(f"✅ Datos PII^R guardados: makespan={self.solucion_piir.get('makespan', 'N/A')}")
                    print(f"   Status: OPTIMAL")
                    print(f"   Protección: {rho_duracion*100:.0f}% duración, {rho_reposicion*100:.0f}% repos.")
                
                # ═══════════════════════════════════════════════════════════
                # RESOLVER ARO SI ESTÁ HABILITADO
                # ═══════════════════════════════════════════════════════════
                usar_aro = hasattr(self, 'check_usar_aro') and self.check_usar_aro.GetValue()
                if usar_aro and ARO_DISPONIBLE:
                    try:
                        print(f"\n{'='*70}")
                        print(f"🎯 RESOLVIENDO TAMBIÉN CON ARO...")
                        print(f"{'='*70}")
                        
                        # Obtener parámetros ARO
                        sigma_text = self.ctrl_sigma_aro.GetValue().strip()
                        gamma_text = self.ctrl_gamma_aro.GetValue().strip()
                        
                        sigma_rel = float(sigma_text) / 100.0 if sigma_text else 0.15
                        Gamma_val = None if gamma_text.lower() == 'auto' else float(gamma_text)
                        usar_peor = self.check_costo_peor_aro.GetValue() if hasattr(self, 'check_costo_peor_aro') else True
                        
                        parametros_aro = {
                            'sigma_relativo': sigma_rel,
                            'Gamma': Gamma_val,
                            'usar_costo_peor_caso': usar_peor
                        }
                        
                        # ═══════════════════════════════════════════════════════════
                        # 🚀 PARCHE ARO-OPT: Optimización del rendimiento ARO
                        # 4 estrategias quirúrgicas SIN tocar la formulación matemática:
                        # (1) K_auto según oferta/demanda  
                        # (2) Verificación de modo lean (anclaje a escenarios)
                        # (3) Dos pasadas: rápida (gap 15%) + refinamiento (gap 5%)
                        # (4) Diagnóstico previo del tamaño del problema
                        # ═══════════════════════════════════════════════════════════
                        
                        # ── (1) K_AUTO: estimar K según oferta/demanda ──
                        # 🆕 FIX K-AUTO (Asere 2026-05): respetar el max_trips por vehículo
                        # del grid de flota. Antes solo leía parametros_tiempo (default 10),
                        # ignorando el K=6 explícito de la metadata de cada vehículo.
                        K_param_global = parametros_tiempo.get('max_trips_per_vehicle', 10)
                        try:
                            # K_actual = el MENOR de (a) parámetro global y (b) max_trips
                            # configurado por vehículo en el grid. Así, si el usuario puso
                            # K=6 en la flota, ese es el techo que respetamos.
                            ks_vehiculos = [
                                int(v.get('max_trips', v.get('max_viajes', K_param_global)))
                                for v in vehiculos_data
                                if v.get('max_trips') is not None or v.get('max_viajes') is not None
                            ]
                            if ks_vehiculos:
                                K_grid = max(ks_vehiculos)  # techo entre los configurados
                                K_actual = min(K_param_global, K_grid)
                                if K_grid < K_param_global:
                                    print(f"   📌 K configurado en grid de flota: {K_grid} (override sobre global {K_param_global})")
                            else:
                                K_actual = K_param_global

                            cap_total_flota = sum(int(v.get('capacity', 0)) for v in vehiculos_data)
                            cap_min_flota = min(
                                (int(v.get('capacity', 0)) for v in vehiculos_data 
                                 if int(v.get('capacity', 0)) > 0),
                                default=15
                            )
                            personas_totales = sum(
                                rdata.get('personas', 0) 
                                for rdata in rutas_robustas.values()
                            )
                            n_vehiculos = max(1, len(vehiculos_data))
                            
                            # K_auto: ceil(personas / capacidad_min) repartido entre vehículos + margen
                            import math
                            if cap_min_flota > 0 and personas_totales > 0:
                                viajes_min_total = math.ceil(personas_totales / cap_min_flota)
                                K_auto = max(2, math.ceil(viajes_min_total / n_vehiculos) + 1)
                                K_auto = min(K_auto, K_actual)  # Nunca más que el original
                            else:
                                K_auto = K_actual
                            
                            if K_auto < K_actual:
                                print(f"\n⚡ K-AUTO: ajustando max_trips_per_vehicle de {K_actual} a {K_auto}")
                                print(f"   Personas totales: {personas_totales}")
                                print(f"   Capacidad agregada flota: {cap_total_flota}")
                                print(f"   Capacidad mínima de un vehículo: {cap_min_flota}")
                                print(f"   Vehículos: {n_vehiculos}")
                                print(f"   → K reducido reduce variables W,F en factor {K_actual/K_auto:.1f}×")
                                # Inyectar en parametros_tiempo (copia para no mutar el original)
                                parametros_tiempo_aro = dict(parametros_tiempo)
                                parametros_tiempo_aro['max_trips_per_vehicle'] = K_auto
                            else:
                                # 🆕 Aun cuando K_auto == K_actual, si K_actual bajó por el grid
                                # debemos inyectarlo en parametros_tiempo para que el solver lo use
                                if K_actual < K_param_global:
                                    parametros_tiempo_aro = dict(parametros_tiempo)
                                    parametros_tiempo_aro['max_trips_per_vehicle'] = K_actual
                                    print(f"\n⚡ K-AUTO: K={K_actual} (heredado del grid de flota, era {K_param_global} en global)")
                                else:
                                    parametros_tiempo_aro = parametros_tiempo
                                    print(f"\n⚡ K-AUTO: K={K_actual} ya es apropiado para esta instancia")
                        except Exception as e_kauto:
                            print(f"⚠️ K-AUTO falló: {e_kauto} — usando K original {K_param_global}")
                            parametros_tiempo_aro = parametros_tiempo
                            K_auto = K_param_global
                        # ── FIN K-AUTO ──
                        
                        # Crear modelo ARO con parametros_tiempo ajustado
                        modelo_aro = PII_Flota_Asig_Robusta_ARO(
                            rutas_problema_I=rutas_robustas,
                            vehiculos=vehiculos_data,
                            parametros_tiempo=parametros_tiempo_aro,
                            parametros_robustos=parametros_robustos,
                            parametros_aro=parametros_aro,
                            asignacion_vo=getattr(self, '_asignacion_vo_piid', None)
                        )
                        
                        # 🆕 Configurar retorno a origen por vehículo
                        config_retorno = {v['id']: v.get('retorna_origen', True) for v in vehiculos_data}
                        modelo_aro.configurar_retorno_vehiculos(config_retorno)
                        # v2026-10-15: nombres reales de los nodos (informes y gráficas)
                        modelo_aro.nombres_nodos = self._mapa_nombres_nodos()
                        
                        # Preprocesar
                        modelo_aro.preprocesar_rutas(
                            distancias_arcos=distancias_arcos,
                            empaquetamiento='ninguno',
                            split_grandes=True
                        )
                        
                        # ═══════════════════════════════════════════════════════════
                        # ✅ ANCLAR d(ω,i,j) A ESCENARIOS DE PI^S
                        # ═══════════════════════════════════════════════════════════
                        # Esto garantiza que σ(λ) se derive de los escenarios reales
                        # en lugar de usar un σ_relativo genérico
                        escenarios_pis = self.solucion_pis.get('escenarios', [])
                        anclaje_exitoso = False
                        if escenarios_pis:
                            print(f"\n🔗 Anclando distancias a {len(escenarios_pis)} escenarios de PI^S...")
                            try:
                                modelo_aro.anclar_a_escenarios_pis(
                                    escenarios_pis=escenarios_pis,
                                    correlacion_dist_demanda='positiva',  # Alta demanda → más distancia
                                    variacion_distancia=None  # Derivar automáticamente
                                )
                                anclaje_exitoso = (
                                    getattr(modelo_aro, 'anclado_a_escenarios', False)
                                    and bool(getattr(modelo_aro, 'tau_escenario', {}))
                                )
                            except Exception as e_anclar:
                                print(f"⚠️ No se pudo anclar a escenarios PI^S: {e_anclar}")
                                print("   Usando método tradicional con σ_relativo genérico")
                        else:
                            print("⚠️ No hay escenarios PI^S disponibles, usando σ_relativo genérico")
                        
                        # ── (2) VERIFICACIÓN MODO LEAN ──
                        print(f"\n{'─'*70}")
                        print(f"📊 DIAGNÓSTICO ARO PRE-RESOLUCIÓN")
                        print(f"{'─'*70}")
                        print(f"   Vehículos:                {len(vehiculos_data)}")
                        print(f"   Rutas tras división:      {len(rutas_robustas)}")
                        print(f"   K (slots/vehículo):       {K_auto}")
                        print(f"   Escenarios PI^S:          {len(escenarios_pis)}")
                        if anclaje_exitoso:
                            print(f"   ✅ MODO LEAN activo (anclado a escenarios)")
                            n_R = len(rutas_robustas)
                            n_V = len(vehiculos_data)
                            vars_estim = n_V * n_R * K_auto * 2 + n_V * (1 + K_auto)  # W, F, U, t_ini_0
                            cons_estim = n_V * K_auto * len(escenarios_pis) * n_R + n_V * n_R * K_auto * 2
                            print(f"   Variables estimadas:      ~{vars_estim:,}")
                            print(f"   Restricciones estimadas:  ~{cons_estim:,}")
                            print(f"   ⚡ Sin variables afines/duales (~{n_V*K_auto*n_R*4:,} variables ahorradas)")
                        else:
                            print(f"   ⚠️  MODO AFÍN (Bertsimas-Sim) — más lento")
                            print(f"   Razón: anclaje a escenarios no se pudo aplicar")
                            n_R = len(rutas_robustas)
                            n_V = len(vehiculos_data)
                            vars_estim = n_V * n_R * K_auto * 2 + n_V * K_auto * n_R * 4
                            print(f"   Variables estimadas:      ~{vars_estim:,} (incluye afines+duales)")
                            print(f"   Sugerencia: verificar que self.solucion_pis['escenarios'] esté completo")
                        print(f"{'─'*70}\n")
                        # ── FIN DIAGNÓSTICO ──
                        
                        # ── (3) ESTRATEGIA DE TIEMPO ESCALONADA ──
                        # NOTA: resolver_scheduling_aro reconstruye el modelo cada llamada
                        # (no hay warm start cross-llamada en OR-Tools cuando se recrea el
                        # solver). Por eso en lugar de "dos pasadas reales", usamos una
                        # estrategia adaptativa: time_limit completo desde el inicio, pero
                        # SCIP con gap 5% retorna FEASIBLE rápido y refina hasta OPTIMAL
                        # o agotar el tiempo. Esto ya está optimizado en el módulo ARO.
                        # 
                        # Lo que SÍ podemos hacer: si el time_limit es muy largo (>300s)
                        # y la flota es chica, recortarlo automáticamente.
                        time_limit_orig = parametros_tiempo_aro.get('time_limit_seconds', 600)
                        
                        # Estimar tiempo razonable según tamaño del problema
                        n_vars_estim_str = "lean" if anclaje_exitoso else "afín"
                        size_factor = (
                            len(vehiculos_data) * len(rutas_robustas) * K_auto
                        )
                        if size_factor < 5_000 and time_limit_orig > 180:
                            # Problema chico: 180s sobran
                            t_ajustado = 180
                            print(f"\n⚡ TIEMPO-AUTO: problema chico (factor={size_factor:,}, modo {n_vars_estim_str})")
                            print(f"   time_limit ajustado: {time_limit_orig}s → {t_ajustado}s")
                            pass  # v-2026-10b: con gap 0 NO se reduce el tiempo fijado por el usuario
                        elif size_factor < 50_000 and time_limit_orig > 300:
                            t_ajustado = 300
                            print(f"\n⚡ TIEMPO-AUTO: problema mediano (factor={size_factor:,}, modo {n_vars_estim_str})")
                            print(f"   time_limit ajustado: {time_limit_orig}s → {t_ajustado}s")
                            pass  # v-2026-10b: con gap 0 NO se reduce el tiempo fijado por el usuario
                        else:
                            print(f"\n⚡ TIEMPO-AUTO: problema grande (factor={size_factor:,}, modo {n_vars_estim_str})")
                            print(f"   time_limit conservado: {time_limit_orig}s")
                        
                        # v-2026-10b: copia del modelo ANTES de resolver → P_II^R certificado
                        # (misma DJO, mismos cortes, misma cota) con el escenario único de la caja
                        try:
                            import copy as _copy
                            modelo_caja = _copy.deepcopy(modelo_aro)
                            modelo_nom = _copy.deepcopy(modelo_aro)   # v2026-10-15: referencia N (ρ = 0)
                        except Exception as _e_cp:
                            modelo_caja = None
                            modelo_nom = None
                            print(f"   ⚠️ No se pudo preparar P_II^R certificado: {_e_cp}")
                        status_aro = modelo_aro.resolver_scheduling_aro(modo='rutas')
                        # ── FIN ESTRATEGIA DE TIEMPO ──
                        
                        if status_aro in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
                            # Comparar resultados - calcular costos correctamente
                            vehiculos_static = sum(1 for v in modelo_piir.U.values() if v > 0.5) if hasattr(modelo_piir, 'U') else 0
                            viajes_static = 0
                            costo_fijo_static = 0
                            costo_variable_static = 0
                            
                            # Obtener costo por km de los parámetros del modelo
                            costo_km = modelo_piir.params.get('fuel_cost_per_km', 0.30) if hasattr(modelo_piir, 'params') else 0.30
                            
                            # Calcular costos fijos del Static RO
                            if hasattr(modelo_piir, 'U') and modelo_piir.U:
                                for v in vehiculos_data:
                                    vid = v['id']
                                    if modelo_piir.U.get(vid, 0) > 0.5:
                                        costo_fijo_static += v.get('fixed_cost', 100.0)
                            
                            # Calcular viajes y costos variables del Static RO
                            if hasattr(modelo_piir, 'solucion') and modelo_piir.solucion:
                                for vid, info in modelo_piir.solucion.get('vehiculos', {}).items():
                                    for viaje in info.get('viajes', []):
                                        viajes_static += 1
                                        # Obtener distancia de la ruta
                                        ruta_id = viaje.get('ruta_id', '')
                                        dist_ida = modelo_piir.distancias_rutas.get(ruta_id, 0) if hasattr(modelo_piir, 'distancias_rutas') else 0
                                        dist_reg = modelo_piir.distancias_regreso.get(ruta_id, dist_ida) if hasattr(modelo_piir, 'distancias_regreso') else dist_ida
                                        costo_variable_static += costo_km * (dist_ida + dist_reg)
                            
                            # Costo operacional = fijo + variable (sin makespan)
                            costo_operacional_static = costo_fijo_static + costo_variable_static
                            makespan_static = modelo_piir.makespan if hasattr(modelo_piir, 'makespan') else 0
                            
                            # v-2026-10b: P_II^R CERTIFICADO por el mismo procedimiento que el ARO
                            _costo_total_r_cert = None
                            _ms_suma_static = None
                            if modelo_caja is not None:
                                try:
                                    _rho = float(parametros_robustos.get('rho_duracion', 0.15))
                                    print(f"\n{'═'*60}\n🛡️  P_II^R (caja ρ={_rho:.2f}) por DJO certificada — mismo método que el ARO\n{'═'*60}")
                                    modelo_caja.convertir_a_caja(_rho)
                                    _st_c = modelo_caja.resolver_scheduling_aro(modo='rutas')
                                    _rc = modelo_caja.resultados_aro
                                    if _st_c in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE] and _rc:
                                        costo_fijo_static = _rc.costo_fijo
                                        costo_variable_static = _rc.costo_variable
                                        costo_operacional_static = _rc.costo_operacional
                                        makespan_static = _rc.makespan_peor_caso
                                        _ms_suma_static = getattr(_rc, 'makespan_suma_origenes', _rc.makespan_peor_caso)
                                        vehiculos_static = _rc.vehiculos_usados
                                        viajes_static = _rc.viajes_totales
                                        _costo_total_r_cert = _rc.costo_total
                                        self.solucion_piir['r_certificado'] = {
                                            'costo_total': _rc.costo_total, 'makespan': _rc.makespan_peor_caso,
                                            'valor_objetivo': _rc.valor_objetivo, 'cota_inferior': _rc.cota_inferior,
                                            'brecha_optimalidad': _rc.gap_relativo, 'vehiculos': _rc.vehiculos_usados,
                                            'personas': _rc.personas_evacuadas}
                                        print(f"   ✅ P_II^R certificado: makespan={_rc.makespan_peor_caso} | "
                                              f"costo=${_rc.costo_total:,.2f} | BO={_rc.gap_relativo*100:.2f}%")
                                        print("   ℹ️  Las hojas 'Plan Vehicular'/'Var *' del R muestran el plan DJO heurístico;"
                                              " la comparación usa el P_II^R certificado.")
                                except Exception as _e_c:
                                    import traceback as _tb
                                    print(f"   ⚠️ P_II^R certificado falló: {_e_c}"); _tb.print_exc()
                            resultado_static = {
                                'costo_total': (_costo_total_r_cert if _costo_total_r_cert is not None else
                                                (modelo_piir.costo_total if hasattr(modelo_piir, 'costo_total') else 0)),
                                'costo_fijo': costo_fijo_static,
                                'costo_variable': costo_variable_static,
                                'costo_operacional': costo_operacional_static,  # Sin makespan
                                'makespan': makespan_static,
                                'vehiculos_usados': vehiculos_static,
                                'viajes_totales': viajes_static
                            }
                            
                            # Debug detallado
                            peso_ms = modelo_piir.params.get('peso_makespan', 10.0) if hasattr(modelo_piir, 'params') else 10.0
                            print(f"\n{'═'*60}")
                            print(f"📊 COMPARACIÓN STATIC RO vs ARO")
                            print(f"{'═'*60}")
                            print(f"   STATIC RO:")
                            print(f"      Costo Fijo:        ${costo_fijo_static:>10,.2f}")
                            print(f"      Costo Variable:    ${costo_variable_static:>10,.2f}")
                            print(f"      Costo Operacional: ${costo_operacional_static:>10,.2f}")
                            _msS = _ms_suma_static if _ms_suma_static is not None else makespan_static
                            print(f"      Costo Makespan:    ${peso_ms * _msS:>10,.2f} ({peso_ms:.0f} × Σ_o T_o = {_msS:.1f}; máx = {makespan_static:.1f})")
                            print(f"      Costo TOTAL:       ${resultado_static['costo_total']:>10,.2f}")
                            print(f"   ARO:")
                            print(f"      Costo Fijo:        ${modelo_aro.resultados_aro.costo_fijo:>10,.2f}")
                            print(f"      Costo Variable:    ${modelo_aro.resultados_aro.costo_variable:>10,.2f}")
                            print(f"      Costo Operacional: ${modelo_aro.resultados_aro.costo_operacional:>10,.2f}")
                            _msA = getattr(modelo_aro.resultados_aro, 'makespan_suma_origenes', 0) or modelo_aro.resultados_aro.makespan_peor_caso
                            costo_ms_aro = peso_ms * _msA
                            print(f"      Costo Makespan:    ${costo_ms_aro:>10,.2f} ({peso_ms:.0f} × Σ_o T_o = {_msA:.1f}; máx = {modelo_aro.resultados_aro.makespan_peor_caso:.1f})")
                            print(f"      Costo TOTAL:       ${modelo_aro.resultados_aro.costo_total:>10,.2f}")
                            print(f"{'═'*60}")
                            
                            # v2026-10-15: referencia nominal N (ρ = 0) por el MISMO procedimiento
                            # certificado y resumen JSON para el Capítulo V
                            if modelo_nom is not None:
                                try:
                                    print(f"\n{'═'*60}\n📏  P_II^N (duraciones nominales, ρ = 0) por DJO certificada — referencia del precio de la robustez\n{'═'*60}")
                                    modelo_nom.convertir_a_caja(0.0, etiqueta='P_II^N (nominal)')
                                    _st_n = modelo_nom.resolver_scheduling_aro(modo='rutas')
                                    if _st_n not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
                                        print("   ⚠️ P_II^N sin solución; PR^c no se calculará")
                                        modelo_nom = None
                                except Exception as _e_n:
                                    print(f"   ⚠️ P_II^N falló: {_e_n}")
                                    modelo_nom = None
                            # v2026-10-18: reprogramación cruzada SIMÉTRICA. Las tres capas comparten
                            # rutas, flota y cobertura; solo difieren en las duraciones, de modo que el
                            # plan (U, W, F) de cualquiera es factible para las otras si respeta T_max.
                            # Cada capa conserva el mejor plan conocido reprogramado con SUS duraciones
                            # (cota superior válida); se itera hasta que ninguna capa mejora.
                            try:
                                _capas = [(m, n) for m, n in ((modelo_nom, 'P_II^N'), (modelo_caja, 'P_II^R'),
                                                              (modelo_aro, 'P_II^ARO'))
                                          if m is not None and getattr(m, 'resultados_aro', None)]
                                if len(_capas) >= 2:
                                    print(f"\n{'═'*60}\n🔁  Reprogramación cruzada simétrica de planes (N ↔ R ↔ ARO)\n{'═'*60}")
                                    for _ronda in range(4):
                                        _cambio = False
                                        for _dst, _nd in _capas:
                                            for _src, _ns in _capas:
                                                if _src is not _dst:
                                                    _cambio = bool(_dst.adoptar_plan(_src, _ns)) or _cambio
                                        if not _cambio:
                                            break
                            except Exception as _e_ad:
                                print(f"   ⚠️ Reprogramación cruzada no aplicada: {_e_ad}")
                            try:
                                from ResumenTesis import generar_resumen
                                _rho_res = float(parametros_robustos.get('rho_duracion', 0.15))
                                self.solucion_piir['resumen_tesis'] = generar_resumen(
                                    modelo_nom, modelo_caja, modelo_aro, _rho_res)
                            except Exception as _e_rt:
                                import traceback as _tb
                                print(f"   ⚠️ Resumen para el Capítulo V no generado: {_e_rt}"); _tb.print_exc()

                            comparador = ComparadorStaticVsARO(resultado_static, modelo_aro.resultados_aro)
                            
                            # Mostrar en pestaña ARO dedicada
                            self._mostrar_resultados_aro(resultado_static, modelo_aro.resultados_aro, comparador)
                            
                            # También agregar resumen a pestaña de resultados general
                            texto_actual = self.text_resultados.GetValue()
                            texto_actual += "\n\n" + "═"*60 + "\n"
                            texto_actual += "✅ ARO TAMBIÉN RESUELTO - Ver pestaña ARO para comparación\n"
                            texto_actual += f"   Makespan ARO: {modelo_aro.resultados_aro.makespan_peor_caso:.1f} ut\n"
                            texto_actual += f"   Costo ARO: ${modelo_aro.resultados_aro.costo_total:,.2f}\n"
                            texto_actual += "═"*60
                            self.text_resultados.SetValue(texto_actual)
                            
                            # ✅ NUEVO: Evaluar plan ARO en escenarios de distancia d(ω,i,j)
                            print("\n📊 Evaluando plan ARO en escenarios de distancia...")
                            evaluaciones = modelo_aro.evaluar_en_escenarios_distancias()
                            
                            # Guardar resultado ARO y modelo completo
                            self.solucion_piir['aro'] = modelo_aro.obtener_solucion_detallada()
                            self.solucion_piir['aro_modelo'] = modelo_aro  # ✅ Guardar modelo para Excel
                            # 🧭 §4.5: caracterización intuicionista a posteriori (solo consola;
                            #    Excel y PNG desde la pestaña «Caracterización intuicionista»)
                            try:
                                from Intuicionista import CaracterizacionIntuicionista
                                _ci = CaracterizacionIntuicionista.desde_modelo_aro(modelo_aro)
                                _ci.calcular()
                                print("\n" + _ci.texto())
                            except Exception as _e_intu:
                                print(f"   ⚠️ Caracterización intuicionista no disponible: {_e_intu}")
                            self.solucion_piir['comparacion'] = comparador.comparar()
                            
                            print(f"\n✅ ARO completado: makespan={modelo_aro.resultados_aro.makespan_peor_caso:.1f}")
                        else:
                            print(f"⚠️ ARO no encontró solución factible")
                            if hasattr(self, 'text_resultados_aro'):
                                self.text_resultados_aro.SetValue("❌ ARO no encontró solución factible.\n\nPosibles causas:\n• Horizonte temporal insuficiente\n• Flota muy limitada\n• Parámetros ARO muy restrictivos")
                            
                    except Exception as e_aro:
                        import traceback
                        print(f"⚠️ Error al resolver ARO: {e_aro}")
                        traceback.print_exc()
                        if hasattr(self, 'text_resultados_aro'):
                            self.text_resultados_aro.SetValue(f"❌ Error al resolver ARO:\n\n{e_aro}\n\n{traceback.format_exc()}")
                
                # ✅ Solo mensaje en consola - sin diálogo modal
            else:
                # ═══════════════════════════════════════════════════════════
                # DIAGNÓSTICO DETALLADO DE INFACTIBILIDAD
                # ═══════════════════════════════════════════════════════════
                print(f"\n{'='*80}")
                print(f"❌ DIAGNÓSTICO DE INFACTIBILIDAD PII^R (Status={status})")
                print(f"{'='*80}")
                
                # Información de vehículos
                print(f"\n📊 FLOTA CONFIGURADA:")
                for v in vehiculos_data:
                    print(f"   - {v['id']}: capacidad={v['capacity']}, origen={v.get('origin', 'N/A')}")
                cap_total = sum(v['capacity'] for v in vehiculos_data)
                cap_max = max(v['capacity'] for v in vehiculos_data)
                print(f"   Capacidad total (1 viaje): {cap_total} personas")
                print(f"   Capacidad máxima individual: {cap_max} personas")
                
                # Información de rutas
                print(f"\n📊 RUTAS ROBUSTAS:")
                personas_total = 0
                rutas_exceden = []
                for rid, rdata in rutas_robustas.items():
                    personas = rdata.get('personas', 0)
                    personas_total += personas
                    print(f"   - {rid}: {personas:.1f} personas, origen={rdata.get('origen', 'N/A')}")
                    if personas > cap_max:
                        rutas_exceden.append((rid, personas))
                
                print(f"\n   Total personas a evacuar: {personas_total:.1f}")
                
                if rutas_exceden:
                    print(f"\n⚠️ RUTAS QUE EXCEDEN CAPACIDAD MÁXIMA ({cap_max}p):")
                    for rid, pers in rutas_exceden:
                        print(f"   - {rid}: {pers:.1f} personas (necesita división)")
                
                # Verificar duraciones robustas
                if hasattr(modelo_piir, 'duraciones_robustas'):
                    print(f"\n📊 DURACIONES ROBUSTAS:")
                    for rid, dur in modelo_piir.duraciones_robustas.items():
                        print(f"   - {rid}: {dur} unidades")
                    max_dur = max(modelo_piir.duraciones_robustas.values()) if modelo_piir.duraciones_robustas else 0
                    horizonte = modelo_piir.max_time_units if hasattr(modelo_piir, 'max_time_units') else 0
                    print(f"\n   Duración máxima: {max_dur} unidades")
                    print(f"   Horizonte temporal: {horizonte} unidades")
                    if max_dur > horizonte:
                        print(f"   ⚠️ ¡DURACIÓN EXCEDE HORIZONTE!")
                
                # Verificar viajes posibles
                if hasattr(modelo_piir, 'max_time_units') and hasattr(modelo_piir, 'duraciones_robustas'):
                    horizonte = modelo_piir.max_time_units
                    if modelo_piir.duraciones_robustas:
                        dur_prom = sum(modelo_piir.duraciones_robustas.values()) / len(modelo_piir.duraciones_robustas)
                        viajes_por_veh = int(horizonte / dur_prom) if dur_prom > 0 else 0
                        viajes_total = viajes_por_veh * len(vehiculos_data)
                        personas_posibles = viajes_total * cap_max
                        
                        print(f"\n📊 CAPACIDAD DE EVACUACIÓN:")
                        print(f"   Viajes posibles por vehículo: ~{viajes_por_veh}")
                        print(f"   Viajes totales posibles: ~{viajes_total}")
                        print(f"   Personas evacuables: ~{personas_posibles:.0f}")
                        
                        if personas_total > personas_posibles:
                            print(f"\n   ⚠️ ¡CAPACIDAD INSUFICIENTE!")
                            print(f"   Déficit: {personas_total - personas_posibles:.0f} personas")
                
                print(f"{'='*80}\n")
                
                # Mostrar mensaje más informativo
                msg = (f"⚠️ Modelo PII^R no tiene solución factible\n"
                       f"Status: {status}\n\n"
                       f"Posibles causas:\n"
                       f"• Capacidad de vehículos insuficiente\n"
                       f"• Horizonte temporal muy corto\n"
                       f"• Factor de robustez muy alto\n\n"
                       f"Revise la consola para ver el diagnóstico detallado.")
                
                wx.MessageBox(msg, "Sin solución", wx.OK | wx.ICON_WARNING)
            
        except Exception as e:
            import traceback
            error_completo = traceback.format_exc()
            wx.MessageBox(
                f"❌ Error al resolver PII^R:\n\n{error_completo}",
                "Error",
                wx.OK | wx.ICON_ERROR
            )
    
    def _mostrar_resultados(self, modelo):
        """Muestra resultados de PII^R en el panel de texto.

        Usa atributos de alto nivel (asignaciones, vehiculos_usados, solucion)
        que son idénticos tanto en el solver monolítico como en DJO.
        """
        texto = "═"*80 + "\n"
        texto += "📊 RESULTADOS DEL MODELO ROBUSTO PII^R\n"
        texto += "═"*80 + "\n\n"

        # Makespan
        makespan = getattr(modelo, 'makespan', 0)
        minutes_per_unit = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 1
        start_hour = modelo.params.get('start_hour', 8) if hasattr(modelo, 'params') else 8
        makespan_min = makespan * minutes_per_unit
        makespan_h = makespan_min / 60.0
        end_hour = start_hour + makespan_h
        end_h = int(end_hour)
        end_m = int((end_hour - end_h) * 60)
        texto += f"⏱️  Makespan robusto: {makespan} ut ({makespan_h:.2f} h) → Fin: {end_h:02d}:{end_m:02d}\n\n"

        # Vehículos utilizados
        vehiculos_usados = 0
        total_vehiculos = len(modelo.vehiculos) if hasattr(modelo, 'vehiculos') else 0
        if hasattr(modelo, 'vehiculos_usados'):
            vehiculos_usados = sum(1 for u in modelo.vehiculos_usados.values() if u > 0.5)
        elif hasattr(modelo, 'U'):
            vehiculos_usados = sum(1 for u in modelo.U.values()
                                   if (u.solution_value() if hasattr(u, 'solution_value') else u) > 0.5)
        texto += f"🚛 Vehículos utilizados: {vehiculos_usados}/{total_vehiculos}\n"

        # Costo total
        if hasattr(modelo, 'costo_total'):
            texto += f"💰 Costo total: ${modelo.costo_total:,.2f}\n"

        # Parámetros de robustez
        if hasattr(modelo, 'params_robustos'):
            rho_d = modelo.params_robustos.get('rho_duracion', 0.25)
            rho_r = modelo.params_robustos.get('rho_reposicion', 0.25)
            texto += f"🛡️  Robustez: ρ_τ={rho_d*100:.0f}%, ρ_ρ={rho_r*100:.0f}%\n"

        texto += "\n"

        # Asignaciones desde modelo.asignaciones (compatible monolítico y DJO)
        if hasattr(modelo, 'asignaciones') and modelo.asignaciones:
            texto += "📋 ASIGNACIONES VEHÍCULO → RUTA:\n"
            for vid in sorted(modelo.asignaciones.keys()):
                viajes = modelo.asignaciones[vid]
                if not viajes:
                    continue
                origen = modelo.asignaciones_origen.get(vid, '-') if hasattr(modelo, 'asignaciones_origen') else '-'
                texto += f"\n  🚛 {vid} (Origen: {origen}):\n"
                total_personas = 0
                for vj in viajes:
                    k = vj.get('viaje', vj.get('k', '?'))
                    ruta = vj.get('ruta', vj.get('ruta_id', '?'))
                    pers = vj.get('personas', 0)
                    ti = vj.get('T_inicio', vj.get('tiempo_inicio', 0))
                    tf = vj.get('T_fin', vj.get('tiempo_fin', 0))
                    total_personas += pers

                    # Convertir a hora real
                    ti_min = ti * minutes_per_unit
                    tf_min = tf * minutes_per_unit
                    h_ini = int(start_hour + ti_min // 60)
                    m_ini = int(ti_min % 60)
                    h_fin = int(start_hour + tf_min // 60)
                    m_fin = int(tf_min % 60)

                    texto += (f"    Viaje {k}: {ruta} | {pers}p | "
                              f"T=[{ti}→{tf}] ut ({h_ini:02d}:{m_ini:02d}-{h_fin:02d}:{m_fin:02d})\n")
                texto += f"    ── Total: {len(viajes)} viajes, {total_personas} personas\n"

        self.text_resultados.SetValue(texto)
    
    def on_exportar(self, event):
        """Exporta resultados de PII^R a Excel"""
        if not self.solucion_piir:
            wx.MessageBox("Primero debe resolver el modelo", "Error", wx.OK | wx.ICON_WARNING)
            return
        
        from datetime import datetime
        
        dialog = wx.FileDialog(
            self, "Guardar análisis PII^R", "", 
            f"PII_R_Analisis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel files (*.xlsx)|*.xlsx",
            wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        )
        
        if dialog.ShowModal() == wx.ID_OK:
            ruta = dialog.GetPath()
            try:
                self._exportar_excel_piir(ruta)
                wx.MessageBox(f"✅ Archivo guardado:\n{ruta}", "Exportación exitosa", wx.OK | wx.ICON_INFORMATION)
            except Exception as e:
                import traceback
                wx.MessageBox(f"❌ Error al exportar:\n{str(e)}\n\n{traceback.format_exc()}", "Error", wx.OK | wx.ICON_ERROR)
        
        dialog.Destroy()
    
    def _exportar_excel_piir(self, ruta):
        """Genera archivo Excel con análisis completo de PII^R"""
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        
        wb = Workbook()
        
        # Estilos
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_fill = PatternFill(start_color="8E44AD", end_color="8E44AD", fill_type="solid")
        header_fill_rob = PatternFill(start_color="28A745", end_color="28A745", fill_type="solid")
        header_fill_nom = PatternFill(start_color="2E86AB", end_color="2E86AB", fill_type="solid")
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        modelo = self.solucion_piir.get('modelo')
        if not modelo:
            raise ValueError("No hay modelo en la solución")
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 1: RESUMEN EJECUTIVO
        # ═══════════════════════════════════════════════════════════════════
        ws1 = wb.active
        ws1.title = "Resumen PII^R"
        ws1['A1'] = "🛡️ MODELO ROBUSTO PII^R - RESUMEN EJECUTIVO"
        ws1['A1'].font = Font(bold=True, size=14)
        ws1.merge_cells('A1:D1')
        
        # Extraer datos del modelo
        makespan = getattr(modelo, 'makespan', 0)
        costo_total = getattr(modelo, 'costo_total', 0)
        num_vehiculos = len(modelo.vehiculos) if hasattr(modelo, 'vehiculos') else 0
        
        # Contar vehículos usados
        vehiculos_usados = 0
        try:
            if hasattr(modelo, 'U') and modelo.U:
                # modelo.U es un diccionario {vid: valor} donde valor es 0.0 o 1.0
                vehiculos_usados = sum(1 for u in modelo.U.values() if u > 0.5)
        except:
            pass
        
        # Parámetros de robustez
        rho_dur = modelo.params_robustos.get('rho_duracion', 0.25) if hasattr(modelo, 'params_robustos') else 0.25
        rho_rep = modelo.params_robustos.get('rho_reposicion', 0.25) if hasattr(modelo, 'params_robustos') else 0.25
        
        # Parámetros temporales para conversión
        minutes_per_unit = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 1
        start_hour = modelo.params.get('start_hour', 8) if hasattr(modelo, 'params') else 8
        
        # Calcular hora de finalización
        makespan_min = makespan * minutes_per_unit
        end_hour = start_hour + makespan_min / 60
        end_h = int(end_hour)
        end_m = int((end_hour - end_h) * 60)
        
        datos_resumen = [
            ("", ""),
            ("RESULTADOS PRINCIPALES", ""),
            ("Status", "OPTIMAL" if self.solucion_piir.get('status') == 0 else "FEASIBLE"),
            ("Makespan Robusto", f"{makespan} ut ({makespan_min / 60:.2f} h) → Fin: {end_h:02d}:{end_m:02d}"),
            ("Costo Total", f"${costo_total:,.2f}" if costo_total else "N/A"),
            ("Vehículos Utilizados", f"{vehiculos_usados} de {num_vehiculos}"),
            ("", ""),
            ("PARÁMETROS DE ROBUSTEZ (Conjunto Caja)", ""),
            ("ρ_τ (radio duración)", f"{rho_dur*100:.0f}% (+{rho_dur*100:.0f}% sobre nominal)"),
            ("ρ_ρ (radio reposición)", f"{rho_rep*100:.0f}% (+{rho_rep*100:.0f}% sobre nominal)"),
            ("", ""),
            ("INTERPRETACIÓN ROBUSTEZ", ""),
            ("Protección temporal", f"Plan factible si tiempos aumentan hasta {rho_dur*100:.0f}%"),
            ("Enfoque", "Soyster (1973) - Peor caso del conjunto de incertidumbre"),
        ]
        
        row = 3
        for label, valor in datos_resumen:
            cell_label = ws1.cell(row=row, column=1, value=label)
            cell_valor = ws1.cell(row=row, column=2, value=str(valor))
            if label and not valor:
                cell_label.font = Font(bold=True, size=11)
            row += 1
        
        ws1.column_dimensions['A'].width = 35
        ws1.column_dimensions['B'].width = 50
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 2: COMPARACIÓN NOMINAL VS ROBUSTO
        # ═══════════════════════════════════════════════════════════════════
        ws2 = wb.create_sheet("Nominal vs Robusto")
        ws2['A1'] = "📊 COMPARACIÓN PARÁMETROS NOMINALES VS ROBUSTOS"
        ws2['A1'].font = Font(bold=True, size=14)
        ws2.merge_cells('A1:F1')
        
        headers_comp = ['Ruta', 'Origen', 'Dur. Nominal', 'Dur. Robusta', 'Incremento', 'Personas']
        for col, h in enumerate(headers_comp, 1):
            cell = ws2.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center')
            cell.border = thin_border
        
        row = 4
        total_personas = 0
        if hasattr(modelo, 'rutas_procesadas'):
            for r_id, r_info in modelo.rutas_procesadas.items():
                dur_nom = modelo.duraciones_rutas.get(r_id, 0) if hasattr(modelo, 'duraciones_rutas') else 0
                dur_rob = int(round((1 + rho_dur) * dur_nom)) if dur_nom else 0
                personas = r_info.get('personas', 0)
                origen = r_info.get('origen', 'N/A')
                total_personas += personas
                
                ws2.cell(row=row, column=1, value=str(r_id)).border = thin_border
                ws2.cell(row=row, column=2, value=str(origen)).border = thin_border
                ws2.cell(row=row, column=3, value=dur_nom).border = thin_border
                ws2.cell(row=row, column=4, value=dur_rob).border = thin_border
                ws2.cell(row=row, column=5, value=f"+{dur_rob - dur_nom}").border = thin_border
                ws2.cell(row=row, column=6, value=personas).border = thin_border
                row += 1
        
        # Totales
        row += 1
        ws2.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
        if hasattr(modelo, 'duraciones_rutas') and modelo.duraciones_rutas:
            total_nom = sum(modelo.duraciones_rutas.values())
            total_rob = int(round((1 + rho_dur) * total_nom))
            ws2.cell(row=row, column=3, value=total_nom).font = Font(bold=True)
            ws2.cell(row=row, column=4, value=total_rob).font = Font(bold=True)
            ws2.cell(row=row, column=5, value=f"+{total_rob - total_nom}").font = Font(bold=True)
        ws2.cell(row=row, column=6, value=total_personas).font = Font(bold=True)
        
        for col in range(1, 7):
            ws2.column_dimensions[get_column_letter(col)].width = 15
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 3: PROGRAMACIÓN DE VIAJES ROBUSTO (formato idéntico a PII^D)
        # ═══════════════════════════════════════════════════════════════════
        ws3 = wb.create_sheet("Plan Vehicular")
        ws3['A1'] = "🚛 PROGRAMACIÓN DE VIAJES ROBUSTO (formato PII^D)"
        ws3['A1'].font = Font(bold=True, size=14)
        ws3.merge_cells('A1:L1')
        
        # Funciones helper para conversión de tiempo
        minutes_per_unit = modelo.MINUTES_PER_UNIT if hasattr(modelo, 'MINUTES_PER_UNIT') else 1
        start_hour = modelo.params.get('start_hour', 8) if hasattr(modelo, 'params') else 8
        
        def units_to_time_str(units):
            total_minutes = units * minutes_per_unit
            hours = int(start_hour + total_minutes // 60)
            mins = int(total_minutes % 60)
            return f"{hours:02d}:{mins:02d}"
        
        # Headers (idénticos a PII^D)
        headers_plan = ['Vehículo', 'Viaje (k)', 'Ruta (r)', 'Secuencia', 'Destino', 'h', 'Familias', 'Personas',
                       'T Inicio', 'T Fin', 'Hora Inicio', 'Hora Fin']
        viaje_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        
        for col, h in enumerate(headers_plan, 1):
            cell = ws3.cell(row=3, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill_rob
            cell.alignment = Alignment(horizontal='center')
        
        row = 4
        total_viajes = 0
        total_personas_global = 0
        
        # ═══════════════════════════════════════════════════════════════════
        # USAR modelo._F COMO FUENTE DE VERDAD (idéntico a PII^D)
        # ═══════════════════════════════════════════════════════════════════
        if hasattr(modelo, '_F') and modelo._F:
            # Agrupar F por (vehículo, viaje k)
            viajes_data = {}  # {(vid, k): [{'r': r, 'fam': val, 'h': h_r, 'pers': personas}, ...]}
            
            for (vid, r, k), var in modelo._F.items():
                val = int(var.solution_value())
                if val > 0:
                    h_r = modelo.tamanos_familia.get(r, 4) if hasattr(modelo, 'tamanos_familia') else 4
                    personas = val * h_r
                    key = (vid, k)
                    if key not in viajes_data:
                        viajes_data[key] = []
                    viajes_data[key].append({'r': r, 'fam': val, 'h': h_r, 'pers': personas})
            
            # Ordenar por vehículo y viaje
            for (vid, k) in sorted(viajes_data.keys()):
                rutas_en_viaje = viajes_data[(vid, k)]
                
                # Calcular totales del viaje
                total_fam = sum(r['fam'] for r in rutas_en_viaje)
                total_pers = sum(r['pers'] for r in rutas_en_viaje)
                
                # Obtener tiempos
                t_ini = 0
                t_fin = 0
                if hasattr(modelo, '_T_inicio') and hasattr(modelo, '_T_fin'):
                    t_ini_var = modelo._T_inicio.get((vid, k))
                    t_fin_var = modelo._T_fin.get((vid, k))
                    if t_ini_var:
                        t_ini = int(t_ini_var.solution_value())
                    if t_fin_var:
                        t_fin = int(t_fin_var.solution_value())
                
                # Fila de RESUMEN del viaje (en verde) - formato PII^D
                ws3.cell(row=row, column=1, value=vid).fill = viaje_fill
                ws3.cell(row=row, column=2, value=k).fill = viaje_fill
                ws3.cell(row=row, column=3, value=f"📦 TOTAL").fill = viaje_fill
                ws3.cell(row=row, column=4, value="-").fill = viaje_fill
                ws3.cell(row=row, column=5, value="-").fill = viaje_fill
                ws3.cell(row=row, column=6, value="-").fill = viaje_fill
                ws3.cell(row=row, column=7, value=total_fam).fill = viaje_fill
                ws3.cell(row=row, column=8, value=total_pers).fill = viaje_fill
                ws3.cell(row=row, column=9, value=t_ini).fill = viaje_fill
                ws3.cell(row=row, column=10, value=t_fin).fill = viaje_fill
                ws3.cell(row=row, column=11, value=units_to_time_str(t_ini)).fill = viaje_fill
                ws3.cell(row=row, column=12, value=units_to_time_str(t_fin)).fill = viaje_fill
                for c in range(1, 13):
                    ws3.cell(row=row, column=c).font = Font(bold=True)
                row += 1
                total_viajes += 1
                total_personas_global += total_pers
                
                # Filas de DETALLE: cada ruta en el viaje (con h, familias, personas)
                for ruta_info in sorted(rutas_en_viaje, key=lambda x: x['r']):
                    r_id = ruta_info['r']
                    # Obtener secuencia y destino
                    secuencia = ''
                    destino = '?'
                    if hasattr(modelo, 'rutas_procesadas'):
                        rp_info = modelo.rutas_procesadas.get(r_id, {})
                        secuencia = '→'.join(rp_info.get('secuencia', []))
                    if hasattr(modelo, 'destinos_rutas'):
                        destino = modelo.destinos_rutas.get(r_id, '?')
                    
                    ws3.cell(row=row, column=1, value="")
                    ws3.cell(row=row, column=2, value="")
                    ws3.cell(row=row, column=3, value=f"R{r_id}")
                    ws3.cell(row=row, column=4, value=secuencia)
                    ws3.cell(row=row, column=5, value=destino)
                    ws3.cell(row=row, column=6, value=ruta_info['h'])
                    ws3.cell(row=row, column=7, value=ruta_info['fam'])
                    ws3.cell(row=row, column=8, value=ruta_info['pers'])
                    row += 1
        else:
            ws3.cell(row=row, column=1, value="⚠️ No hay variables _F - verificar modelo")
        
        # Resumen
        row += 1
        ws3.cell(row=row, column=1, value="Total viajes programados:").font = Font(bold=True)
        ws3.cell(row=row, column=2, value=total_viajes)
        row += 1
        ws3.cell(row=row, column=1, value="Total personas evacuadas:").font = Font(bold=True)
        ws3.cell(row=row, column=2, value=int(total_personas_global))
        row += 1
        
        makespan_min = makespan * minutes_per_unit
        end_total = start_hour + makespan_min / 60
        end_h = int(end_total)
        end_m = int((end_total - end_h) * 60)
        ws3.cell(row=row, column=1, value="Makespan robusto:").font = Font(bold=True)
        ws3.cell(row=row, column=2, value=f"{makespan} ut ({makespan_min:.0f} min) → Fin: {end_h:02d}:{end_m:02d}")
        
        # Ajustar anchos
        for col in ['A', 'B', 'C', 'F', 'G', 'H', 'I', 'J', 'K', 'L']:
            ws3.column_dimensions[col].width = 10
        ws3.column_dimensions['D'].width = 20
        ws3.column_dimensions['E'].width = 10
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 4: DESGLOSE DE COSTOS DE TRANSPORTE ROBUSTO (SEGÚN CONFIG. RETORNO)
        # ═══════════════════════════════════════════════════════════════════
        ws_costos = wb.create_sheet("Desglose Costos")
        ws_costos['A1'] = "💰 DESGLOSE DE COSTOS DE TRANSPORTE ROBUSTO (SEGÚN CONFIGURACIÓN DE RETORNO)"
        ws_costos['A1'].font = Font(bold=True, size=14, color="FFFFFF")
        ws_costos['A1'].fill = PatternFill(start_color="C65911", end_color="C65911", fill_type="solid")
        ws_costos.merge_cells('A1:M1')
        
        # Parámetros
        costo_km = modelo.params.get('fuel_cost_per_km', 0.30) if hasattr(modelo, 'params') else 0.30
        velocidad = modelo.params.get('avg_speed_kmh', 30) if hasattr(modelo, 'params') else 30
        
        ws_costos['A3'] = f"Costo por km: ${costo_km:.2f}"
        ws_costos['D3'] = f"Velocidad promedio: {velocidad} km/h"
        ws_costos['G3'] = f"Unidad temporal: {minutes_per_unit} min"
        ws_costos['J3'] = f"Robustez ρ_τ: {rho_dur*100:.0f}%"
        
        # 🆕 Obtener configuración de retorno desde el modelo
        config_retorno = {}
        if hasattr(modelo, 'retorna_origen'):
            config_retorno = modelo.retorna_origen
        
        # Headers con columna de retorno
        headers_costos = ['Vehículo', 'Viaje', 'Ruta ID', 'Origen', 'Destino', '🔄 Retorna',
                         'Dist IDA (km)', 'Dist REG (km)', 'Dist TOTAL',
                         'Costo IDA', 'Costo REG', 'Costo TOTAL', 'Tiempo (min)']
        row_c = 5
        for col, h in enumerate(headers_costos, 1):
            cell = ws_costos.cell(row=row_c, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="ED7D31", end_color="ED7D31", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        # Totales
        total_dist_ida = 0
        total_dist_regreso = 0
        total_costo_ida = 0
        total_costo_regreso = 0
        total_tiempo = 0
        
        row_c = 6
        
        # ✅ USAR modelo.asignaciones para costos
        if hasattr(modelo, 'asignaciones') and modelo.asignaciones:
            # 🆕 Velocidad por vehículo (fallback al global del reporte)
            _vel_por_veh2 = {v['id']: float(v.get('speed', velocidad))
                             for v in self.vehiculos_data} if hasattr(self, 'vehiculos_data') else {}
            for vid in sorted(modelo.asignaciones.keys()):
                viajes = modelo.asignaciones.get(vid, [])
                origen_v = modelo.asignaciones_origen.get(vid, '-') if hasattr(modelo, 'asignaciones_origen') else '-'
                vel_veh = _vel_por_veh2.get(vid, velocidad)  # 🆕
                if vel_veh <= 0:
                    vel_veh = velocidad
                
                # 🆕 Obtener configuración de retorno para este vehículo
                retorna = config_retorno.get(vid, True)
                retorna_str = "✓ SÍ" if retorna else "✗ NO"
                
                for idx_v, viaje in enumerate(viajes):
                    num_viaje = viaje.get('viaje', 0)
                    ruta_id = viaje.get('ruta_id', '-')
                    ruta_secuencia = viaje.get('ruta', '-')
                    dist_ida = viaje.get('distancia', 0)
                    
                    # Obtener destino de la secuencia
                    destino = '-'
                    if isinstance(ruta_secuencia, str) and '→' in ruta_secuencia:
                        partes = ruta_secuencia.replace(' ', '').split('→')
                        destino = partes[-1] if partes else '-'
                    
                    # ═══════════════════════════════════════════════════════════
                    # 🆕 FIX RETORNO (último viaje): el regreso se contabiliza en
                    # TODO ciclo menos el último de los vehículos no-retorna.
                    # ═══════════════════════════════════════════════════════════
                    es_ultimo_viaje = viaje.get('es_ultimo_viaje', (idx_v == len(viajes) - 1))
                    contabiliza_regreso = retorna or (not es_ultimo_viaje)
                    if contabiliza_regreso:
                        dist_regreso = modelo.distancias_regreso.get(ruta_id, dist_ida) if hasattr(modelo, 'distancias_regreso') else dist_ida
                    else:
                        dist_regreso = 0
                    
                    # Costos
                    costo_ida = dist_ida * costo_km
                    costo_regreso = dist_regreso * costo_km
                    dist_total = dist_ida + dist_regreso
                    costo_total = costo_ida + costo_regreso
                    
                    # Tiempo con robustez (solo tiempo real, no el de regreso si no retorna)
                    tiempo_ida = (dist_ida / vel_veh * 60) if vel_veh > 0 else 0
                    tiempo_regreso = (dist_regreso / vel_veh * 60) if vel_veh > 0 else 0
                    tiempo_total = (tiempo_ida + tiempo_regreso) * (1 + rho_dur)
                    
                    # Acumular
                    total_dist_ida += dist_ida
                    total_dist_regreso += dist_regreso
                    total_costo_ida += costo_ida
                    total_costo_regreso += costo_regreso
                    total_tiempo += tiempo_total
                    
                    # Escribir fila con columna de retorno
                    ws_costos.cell(row=row_c, column=1, value=str(vid))
                    ws_costos.cell(row=row_c, column=2, value=num_viaje)
                    ws_costos.cell(row=row_c, column=3, value=str(ruta_id))
                    ws_costos.cell(row=row_c, column=4, value=str(origen_v))
                    ws_costos.cell(row=row_c, column=5, value=str(destino))
                    # 🆕 Columna de retorno con color
                    cell_ret = ws_costos.cell(row=row_c, column=6, value=retorna_str)
                    if retorna:
                        cell_ret.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    else:
                        cell_ret.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                    cell_ret.alignment = Alignment(horizontal="center")
                    
                    ws_costos.cell(row=row_c, column=7, value=f"{dist_ida:.2f}")
                    ws_costos.cell(row=row_c, column=8, value=f"{dist_regreso:.2f}")
                    ws_costos.cell(row=row_c, column=9, value=f"{dist_total:.2f}")
                    ws_costos.cell(row=row_c, column=10, value=f"${costo_ida:.2f}")
                    ws_costos.cell(row=row_c, column=11, value=f"${costo_regreso:.2f}")
                    ws_costos.cell(row=row_c, column=12, value=f"${costo_total:.2f}")
                    ws_costos.cell(row=row_c, column=13, value=f"{tiempo_total:.1f}")
                    row_c += 1
        
        # Fila de TOTALES
        row_c += 1
        ws_costos.cell(row=row_c, column=1, value="TOTALES").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=7, value=f"{total_dist_ida:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=8, value=f"{total_dist_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=9, value=f"{total_dist_ida + total_dist_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=10, value=f"${total_costo_ida:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=11, value=f"${total_costo_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=12, value=f"${total_costo_ida + total_costo_regreso:.2f}").font = Font(bold=True)
        ws_costos.cell(row=row_c, column=13, value=f"{total_tiempo:.1f}").font = Font(bold=True)
        
        # Resumen de costos
        row_c += 3
        ws_costos.cell(row=row_c, column=1, value="RESUMEN COSTOS TRANSPORTE ROBUSTO").font = Font(bold=True, size=12)
        row_c += 1
        resumen = [
            ("Costo Combustible IDA:", f"${total_costo_ida:.2f}"),
            ("Costo Combustible REGRESO:", f"${total_costo_regreso:.2f}"),
            ("COSTO COMBUSTIBLE TOTAL:", f"${total_costo_ida + total_costo_regreso:.2f}"),
            ("", ""),
            ("Distancia Total IDA:", f"{total_dist_ida:.2f} km"),
            ("Distancia Total REGRESO:", f"{total_dist_regreso:.2f} km"),
            ("DISTANCIA TOTAL:", f"{total_dist_ida + total_dist_regreso:.2f} km"),
            ("", ""),
            (f"Tiempo Robusto (+{rho_dur*100:.0f}%):", f"{total_tiempo:.1f} min ({total_tiempo/60:.2f} h)"),
        ]
        for label, valor in resumen:
            ws_costos.cell(row=row_c, column=1, value=label)
            ws_costos.cell(row=row_c, column=3, value=valor)
            row_c += 1
        
        # Ajustar anchos
        for col_num in range(1, 14):
            ws_costos.column_dimensions[get_column_letter(col_num)].width = 14
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 5: PRECIO DE LA ROBUSTEZ (antes era HOJA 4)
        # ═══════════════════════════════════════════════════════════════════
        ws4 = wb.create_sheet("Precio Robustez")
        ws4['A1'] = "💰 ANÁLISIS DEL PRECIO DE LA ROBUSTEZ (PoR)"
        ws4['A1'].font = Font(bold=True, size=14)
        ws4.merge_cells('A1:C1')
        
        explicaciones = [
            ("", "", ""),
            ("DEFINICIÓN FORMAL", "", ""),
            ("Precio de la Robustez", "PoR = (Z_rob - Z_nom) / Z_nom × 100%", ""),
            ("", "", ""),
            ("PARÁMETROS UTILIZADOS", "", ""),
            ("Radio duración (ρ_τ)", f"{rho_dur*100:.0f}%", "Tiempos de viaje pueden aumentar hasta este %"),
            ("Radio reposición (ρ_ρ)", f"{rho_rep*100:.0f}%", "Tiempos entre viajes pueden aumentar hasta este %"),
            ("", "", ""),
            ("IMPACTO EN SOLUCIÓN", "", ""),
            ("Makespan robusto", f"{makespan} unidades", f"≈ {rho_dur*100:.0f}% mayor que nominal"),
            ("Vehículos requeridos", f"{vehiculos_usados}", "Pueden requerirse más vehículos"),
            ("", "", ""),
            ("JUSTIFICACIÓN TEÓRICA", "", ""),
            ("Enfoque Soyster (1973)", "Optimización contra peor caso", "Garantiza factibilidad completa"),
            ("Conjunto tipo caja", "U = {τ: τ ∈ [τ_nom, (1+ρ)τ_nom]}", "Producto cartesiano de intervalos"),
            ("", "", ""),
            ("RECOMENDACIÓN", "", ""),
            ("Para evacuaciones", "Priorizar robustez sobre eficiencia", "Vidas humanas > Costo económico"),
        ]
        
        row = 3
        for col1, col2, col3 in explicaciones:
            ws4.cell(row=row, column=1, value=col1)
            ws4.cell(row=row, column=2, value=col2)
            ws4.cell(row=row, column=3, value=col3)
            if col1 and not col2:
                ws4.cell(row=row, column=1).font = Font(bold=True, size=11)
            row += 1
        
        ws4.column_dimensions['A'].width = 28
        ws4.column_dimensions['B'].width = 40
        ws4.column_dimensions['C'].width = 45
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 5: FORMULACIÓN MATEMÁTICA
        # ═══════════════════════════════════════════════════════════════════
        ws5 = wb.create_sheet("Formulación PII^R")
        ws5['A1'] = "📐 FORMULACIÓN MATEMÁTICA DEL MODELO PII^R (Scheduling Vehicular Robusto)"
        ws5['A1'].font = Font(bold=True, size=14)
        ws5.merge_cells('A1:B1')
        
        formulacion = [
            ("", ""),
            ("VARIABLES DE DECISIÓN", ""),
            ("Wᵥ,ᵣ,ₖ ∈ {0,1}", "1 si vehículo v ejecuta ruta r en viaje k"),
            ("Fᵥ,ᵣ,ₖ ∈ ℤ⁺", "Familias de ruta r transportadas por v en viaje k"),
            ("Tᵥ,ₖⁱⁿⁱ, Tᵥ,ₖᶠⁱⁿ ∈ ℤ⁺", "Tiempos de inicio y fin del viaje k de v"),
            ("Uᵥ ∈ {0,1}", "1 si vehículo v es utilizado"),
            ("Tᵐˢ ∈ ℤ⁺", "Makespan (tiempo total de evacuación)"),
            ("", ""),
            ("FUNCIÓN OBJETIVO", ""),
            ("min Z =", "Σᵥ Cᵥᶠ·Uᵥ + Σᵥ,ᵣ,ₖ Cᵏᵐ·(dᵣⁱᵈᵃ + dᵣʳᵉᵍ)·Wᵥ,ᵣ,ₖ + α·Tᵐˢ"),
            ("", ""),
            ("RESTRICCIONES NOMINALES (del modelo PIID)", ""),
            ("[R2] Cobertura familias", "Σᵥ,ₖ Fᵥ,ᵣ,ₖ = fᵣ  ∀r ∈ Ω"),
            ("[R2a'] Consolidación", "Fᵥ,ᵣ,ₖ ≤ fᵣ·(Wᵥ,ᵣ,ₖ + Σᵣ'∈Cont(r) Wᵥ,ᵣ',ₖ)  ∀v,r,k"),
            ("[R3] Capacidad vehicular", "Σᵣ hᵣ·Fᵥ,ᵣ,ₖ ≤ Capᵥ  ∀v,k"),
            ("[R4] Consistencia O-R", "Wᵥ,ᵣ,ₖ solo existe si VehOrig(v,origen(r))=1"),
            ("[R8] Destino único", "Wᵥ,ᵣ₁,ₖ + Wᵥ,ᵣ₂,ₖ ≤ 1  ∀r₁,r₂: dest(r₁)≠dest(r₂)"),
            ("[R9] Activación vehículos", "Uᵥ ≥ Wᵥ,ᵣ,ₖ  ∀v,r,k"),
            ("[R10] Continuidad slots", "Σᵣ Wᵥ,ᵣ,ₖ₊₁ ≤ Σᵣ Wᵥ,ᵣ,ₖ  ∀v, k<Kₘₐₓ-1"),
            ("", ""),
            ("RESTRICCIONES ROBUSTAS (modificadas con incertidumbre)", ""),
            ("[R5-Rob] Duración ROBUSTA", "Tᵥ,ₖᶠⁱⁿ ≥ Tᵥ,ₖⁱⁿⁱ + τᵣʳᵒᵇ·Wᵥ,ᵣ,ₖ  ∀v,r,k"),
            ("[R6-Rob] Secuenciación ROBUSTA", "Tᵥ,ₖⁱⁿⁱ ≥ Tᵥ,ₖ₋₁ᶠⁱⁿ + ρʳᵒᵇ  ∀v, k>0"),
            ("[R7] Horizonte temporal", "Tᵥ,ₖᶠⁱⁿ ≤ Tₘₐₓ  ∀v,k"),
            ("[MS] Makespan", "Tᵐˢ ≥ Tᵥ,ₖᶠⁱⁿ  ∀v,k"),
            ("", ""),
            ("PARÁMETROS ROBUSTOS (Enfoque Soyster)", ""),
            ("τᵣʳᵒᵇ =", "⌈(1 + ρ_τ) · τᵣⁿᵒᵐ⌉  (duración peor caso)"),
            ("ρʳᵒᵇ =", "⌈(1 + ρ_ρ) · ρⁿᵒᵐ⌉  (reposición peor caso)"),
            ("", ""),
            ("NOTACIÓN", ""),
            ("Ω", "Conjunto de rutas generadas por PIᴰ"),
            ("Cont(r)", "Rutas contenedoras: Cont(r) = {r' ∈ Ω : r ⊂ r'}"),
            ("r ⊂ r'", "seq(r) es prefijo de seq(r') (consolidación)"),
            ("fᵣ", "Número de familias en la ruta r"),
            ("hᵣ", "Tamaño de familia para la ruta r (personas/familia)"),
        ]
        
        row = 3
        for label, formula in formulacion:
            ws5.cell(row=row, column=1, value=label)
            ws5.cell(row=row, column=2, value=formula)
            if label and not formula:
                ws5.cell(row=row, column=1).font = Font(bold=True, size=11)
            row += 1
        
        ws5.column_dimensions['A'].width = 32
        ws5.column_dimensions['B'].width = 60
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJAS DE VARIABLES DE DECISIÓN PII^R (formato idéntico a PII^D)
        # ═══════════════════════════════════════════════════════════════════
        
        # --- HOJA: Var W(v,r,k) PII^R ---
        ws_w = wb.create_sheet("Var W(v,r,k)")
        ws_w['A1'] = "VARIABLE W[(v,r,k)] - ASIGNACIÓN VEHÍCULO-RUTA-VIAJE (PII^R)"
        ws_w['A1'].font = Font(bold=True, size=12)
        ws_w.merge_cells('A1:D1')
        
        headers_w = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'W[(v,r,k)]']
        for col, h in enumerate(headers_w, 1):
            cell = ws_w.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="2E86AB", end_color="2E86AB", fill_type="solid")
        
        row_w = 3
        if hasattr(modelo, '_W') and modelo._W:
            for (vid, r, k), var in sorted(modelo._W.items()):
                val = int(var.solution_value())
                if val > 0:
                    ws_w.cell(row=row_w, column=1, value=vid)
                    ws_w.cell(row=row_w, column=2, value=r)
                    ws_w.cell(row=row_w, column=3, value=k)
                    ws_w.cell(row=row_w, column=4, value=val)
                    row_w += 1
        
        for col in ['A', 'B', 'C', 'D']:
            ws_w.column_dimensions[col].width = 15
        
        # --- HOJA: Var F(v,r,k) PII^R ---
        ws_f = wb.create_sheet("Var F(v,r,k)")
        ws_f['A1'] = "VARIABLE F[(v,r,k)] - FAMILIAS TRANSPORTADAS (PII^R)"
        ws_f['A1'].font = Font(bold=True, size=12)
        ws_f.merge_cells('A1:F1')
        
        headers_f = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'F[(v,r,k)]', 'h_r', 'Personas']
        for col, h in enumerate(headers_f, 1):
            cell = ws_f.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="A23B72", end_color="A23B72", fill_type="solid")
        
        row_f = 3
        if hasattr(modelo, '_F') and modelo._F:
            for (vid, r, k), var in sorted(modelo._F.items()):
                val = int(var.solution_value())
                if val > 0:
                    h_r = modelo.tamanos_familia.get(r, 4) if hasattr(modelo, 'tamanos_familia') else 4
                    personas = val * h_r
                    ws_f.cell(row=row_f, column=1, value=vid)
                    ws_f.cell(row=row_f, column=2, value=r)
                    ws_f.cell(row=row_f, column=3, value=k)
                    ws_f.cell(row=row_f, column=4, value=val)
                    ws_f.cell(row=row_f, column=5, value=h_r)
                    ws_f.cell(row=row_f, column=6, value=personas)
                    row_f += 1
        
        for col in ['A', 'B', 'C', 'D', 'E', 'F']:
            ws_f.column_dimensions[col].width = 12
        
        # --- HOJA: Var T(v,k) PII^R ---
        ws_t = wb.create_sheet("Var T(v,k)")
        ws_t['A1'] = "VARIABLES T_ini[(v,k)] y T_fin[(v,k)] - TIEMPOS (PII^R)"
        ws_t['A1'].font = Font(bold=True, size=12)
        ws_t.merge_cells('A1:D1')
        
        headers_t = ['Vehículo (v)', 'Viaje (k)', 'T_ini[(v,k)]', 'T_fin[(v,k)]']
        for col, h in enumerate(headers_t, 1):
            cell = ws_t.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="F18F01", end_color="F18F01", fill_type="solid")
        
        row_t = 3
        if hasattr(modelo, '_T_inicio') and modelo._T_inicio:
            viajes_con_tiempo = set()
            for (vid, k), var in modelo._T_inicio.items():
                viajes_con_tiempo.add((vid, k))
            
            for (vid, k) in sorted(viajes_con_tiempo):
                t_ini_var = modelo._T_inicio.get((vid, k))
                t_fin_var = modelo._T_fin.get((vid, k)) if hasattr(modelo, '_T_fin') else None
                if t_ini_var:
                    t_ini = int(t_ini_var.solution_value())
                    t_fin = int(t_fin_var.solution_value()) if t_fin_var else 0
                    ws_t.cell(row=row_t, column=1, value=vid)
                    ws_t.cell(row=row_t, column=2, value=k)
                    ws_t.cell(row=row_t, column=3, value=t_ini)
                    ws_t.cell(row=row_t, column=4, value=t_fin)
                    row_t += 1
        
        for col in ['A', 'B', 'C', 'D']:
            ws_t.column_dimensions[col].width = 15
        
        # --- HOJA: Var U(v) y Makespan PII^R ---
        ws_u = wb.create_sheet("Var U(v) y Makespan")
        ws_u['A1'] = "VARIABLES U[(v)] - USO DE VEHÍCULOS Y MAKESPAN (PII^R)"
        ws_u['A1'].font = Font(bold=True, size=12)
        ws_u.merge_cells('A1:C1')
        
        headers_u = ['Vehículo (v)', 'U[(v)]', 'Costo Fijo']
        for col, h in enumerate(headers_u, 1):
            cell = ws_u.cell(row=2, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="C73E1D", end_color="C73E1D", fill_type="solid")
        
        row_u = 3
        if hasattr(modelo, '_U') and modelo._U:
            # v-2026-10b: U=1 solo si el vehículo realiza al menos un viaje (W=1);
            # en DJO, _U marca la asignación a un origen, no el uso. Costo fijo real.
            _usados = set()
            try:
                for (_v, _r, _k), _w in (getattr(modelo, '_W', {}) or {}).items():
                    if _w.solution_value() > 0.5:
                        _usados.add(_v)
            except Exception:
                _usados = None
            _cf = {v['id']: v.get('fixed_cost', v.get('costo_fijo', 0))
                   for v in (getattr(modelo, 'vehiculos', []) or []) if isinstance(v, dict)}
            for vid, var in sorted(modelo._U.items()):
                val = int(var.solution_value())
                if _usados is not None:
                    val = 1 if vid in _usados else 0
                costo_fijo_v = _cf.get(vid, 0)
                ws_u.cell(row=row_u, column=1, value=vid)
                ws_u.cell(row=row_u, column=2, value=val)
                ws_u.cell(row=row_u, column=3, value=f"${val * costo_fijo_v:.2f}")
                row_u += 1
        
        row_u += 1
        ws_u.cell(row=row_u, column=1, value="MAKESPAN ROBUSTO:").font = Font(bold=True)
        ws_u.cell(row=row_u, column=2, value=makespan)
        ws_u.cell(row=row_u, column=3, value=f"{makespan} ut")
        
        for col in ['A', 'B', 'C']:
            ws_u.column_dimensions[col].width = 18
        
        # ═══════════════════════════════════════════════════════════════════
        # HOJA 6: COMPARACIÓN STATIC RO vs ARO (si existe)
        # ═══════════════════════════════════════════════════════════════════
        if 'aro' in self.solucion_piir and self.solucion_piir['aro']:
            aro_data = self.solucion_piir['aro']
            comp_data = self.solucion_piir.get('comparacion', {})
            
            # 🆕 Obtener modelo ARO para acceder a retorna_origen
            modelo_aro = self.solucion_piir.get('aro_modelo', None)
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6A: COMPARACIÓN EJECUTIVA
            # ═══════════════════════════════════════════════════════════════
            ws6 = wb.create_sheet("ARO - Comparación")
            ws6['A1'] = "🎯 COMPARACIÓN: STATIC RO vs ADAPTIVE ROBUST OPTIMIZATION (ARO)"
            ws6['A1'].font = Font(bold=True, size=14, color="FFFFFF")
            ws6['A1'].fill = PatternFill(start_color="8E44AD", end_color="8E44AD", fill_type="solid")
            ws6.merge_cells('A1:E1')
            
            # Tabla comparativa de costos
            row = 3
            ws6.cell(row=row, column=1, value="ANÁLISIS DE COSTOS").font = Font(bold=True, size=12)
            row += 1
            headers = ['Componente', 'Static RO', 'ARO', 'Diferencia', '% Cambio']
            for col, h in enumerate(headers, 1):
                cell = ws6.cell(row=row, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="9B59B6", end_color="9B59B6", fill_type="solid")
                cell.alignment = Alignment(horizontal="center")
            
            costos = comp_data.get('costos', {})
            cf_s = costos.get('static_fijo', 0)
            cf_a = costos.get('aro_fijo', 0)
            cv_s = costos.get('static_variable', 0)
            cv_a = costos.get('aro_variable', 0)
            ct_s = costos.get('static_ro', 0)
            ct_a = costos.get('aro', 0)
            
            def pct_change(old, new):
                if old == 0: return "N/A"
                return f"{((new - old) / old * 100):+.1f}%"
            
            datos_costos = [
                ('Costo Fijo (vehículos)', f"${cf_s:,.2f}", f"${cf_a:,.2f}", f"${cf_a - cf_s:+,.2f}", pct_change(cf_s, cf_a)),
                ('Costo Variable (transporte)', f"${cv_s:,.2f}", f"${cv_a:,.2f}", f"${cv_a - cv_s:+,.2f}", pct_change(cv_s, cv_a)),
                ('COSTO TOTAL', f"${ct_s:,.2f}", f"${ct_a:,.2f}", f"${ct_a - ct_s:+,.2f}", pct_change(ct_s, ct_a)),
            ]
            
            row += 1
            for i, (metrica, static, aro, diff, pct) in enumerate(datos_costos):
                ws6.cell(row=row, column=1, value=metrica)
                ws6.cell(row=row, column=2, value=static)
                ws6.cell(row=row, column=3, value=aro)
                ws6.cell(row=row, column=4, value=diff)
                ws6.cell(row=row, column=5, value=pct)
                if i == len(datos_costos) - 1:  # Total
                    for col in range(1, 6):
                        ws6.cell(row=row, column=col).font = Font(bold=True)
                row += 1
            
            # Tabla de makespan
            row += 2
            ws6.cell(row=row, column=1, value="ANÁLISIS DE MAKESPAN").font = Font(bold=True, size=12)
            row += 1
            ms = comp_data.get('makespan', {})
            ms_s = ms.get('static_ro', 0)
            ms_a_nom = ms.get('aro_nominal', 0)
            ms_a_peor = ms.get('aro_peor_caso', 0)
            
            datos_ms = [
                ('Makespan Static RO', f"{int(ms_s)} ut", '-', '-'),
                ('Makespan ARO (escenario más probable)', '-', f"{int(ms_a_nom)} ut", 'Escenario de mayor probabilidad de PI^S'),
                ('Makespan ARO (peor caso)', '-', f"{int(ms_a_peor)} ut", 'Máximo garantizado'),
                ('Margen de protección ARO', '-', f"+{int(ms_a_peor - ms_a_nom)} ut", f"+{((ms_a_peor - ms_a_nom) / ms_a_nom * 100) if ms_a_nom > 0 else 0:.1f}%"),
            ]
            
            for metrica, static, aro, nota in datos_ms:
                ws6.cell(row=row, column=1, value=metrica)
                ws6.cell(row=row, column=2, value=static)
                ws6.cell(row=row, column=3, value=aro)
                ws6.cell(row=row, column=4, value=nota)
                row += 1
            
            # Parámetros ARO
            row += 2
            ws6.cell(row=row, column=1, value="PARÁMETROS ARO").font = Font(bold=True, size=12)
            row += 1
            params_aro = [
                ('Δτ/τ̄ máxima (Ec. 4.21)', f"{aro_data.get('sigma_relativo', 0):.1%}", 'Desviación anclada relativa máxima entre rutas'),
                ('Conjunto de incertidumbre', 'Envolvente de escenarios (Ec. 4.58)', 'Una restricción de duración por escenario (Ec. 4.59); Γ no interviene (Prop. 4.4)'),
                ('Rango de adaptación', f"{aro_data.get('rango_adaptacion_pct', 0):.1f}%", 'Capacidad de ajuste temporal'),
                ('Sensibilidad promedio', f"{aro_data.get('sensibilidad_promedio', 0):.4f}", 'Coeficientes tʳ promedio'),
                ('Sensibilidad máxima', f"{aro_data.get('sensibilidad_maxima', 0):.4f}", 'Coeficiente tʳ máximo'),
            ]
            
            for param, valor, desc in params_aro:
                ws6.cell(row=row, column=1, value=param)
                ws6.cell(row=row, column=2, value=valor)
                ws6.cell(row=row, column=3, value=desc)
                row += 1
            
            # Recomendación
            row += 2
            rec = comp_data.get('recomendacion', 'N/A')
            ws6.cell(row=row, column=1, value="RECOMENDACIÓN:").font = Font(bold=True, size=12)
            ws6.cell(row=row, column=2, value=rec)
            ws6.merge_cells(f'B{row}:E{row}')
            
            # Anchos
            ws6.column_dimensions['A'].width = 30
            ws6.column_dimensions['B'].width = 18
            ws6.column_dimensions['C'].width = 18
            ws6.column_dimensions['D'].width = 20
            ws6.column_dimensions['E'].width = 40
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6B: DETALLE DE VEHÍCULOS ARO (CON CONFIGURACIÓN DE RETORNO)
            # ═══════════════════════════════════════════════════════════════
            if 'detalle_vehiculos' in aro_data and aro_data['detalle_vehiculos']:
                ws7 = wb.create_sheet("ARO - Vehículos")
                ws7['A1'] = "🚛 DETALLE DE VEHÍCULOS ARO (CON CONFIGURACIÓN DE RETORNO)"
                ws7['A1'].font = Font(bold=True, size=14, color="FFFFFF")
                ws7['A1'].fill = PatternFill(start_color="27AE60", end_color="27AE60", fill_type="solid")
                ws7.merge_cells('A1:G1')
                
                # 🆕 Obtener configuración de retorno del modelo ARO
                config_retorno_aro = {}
                if hasattr(modelo_aro, 'retorna_origen'):
                    config_retorno_aro = modelo_aro.retorna_origen
                
                row = 3
                headers = ['Vehículo', 'Usado', 'U(valor)', 'Costo Fijo', 'Capacidad', 'Origen', '🔄 Retorna']
                for col, h in enumerate(headers, 1):
                    cell = ws7.cell(row=row, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="2ECC71", end_color="2ECC71", fill_type="solid")
                
                row += 1
                for v in aro_data['detalle_vehiculos']:
                    vid = v.get('id', '')
                    ws7.cell(row=row, column=1, value=vid)
                    ws7.cell(row=row, column=2, value='✅ Sí' if v.get('usado') else '⬜ No')
                    ws7.cell(row=row, column=3, value=f"{v.get('U_valor', 0):.2f}")
                    ws7.cell(row=row, column=4, value=f"${v.get('costo_fijo', 0):.2f}")
                    ws7.cell(row=row, column=5, value=v.get('capacidad', 0))
                    ws7.cell(row=row, column=6, value=v.get('origen', ''))
                    # 🆕 Columna de retorno con color
                    retorna = config_retorno_aro.get(vid, True)
                    retorna_str = "✓ SÍ" if retorna else "✗ NO"
                    cell_ret = ws7.cell(row=row, column=7, value=retorna_str)
                    if retorna:
                        cell_ret.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    else:
                        cell_ret.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                    cell_ret.alignment = Alignment(horizontal="center")
                    row += 1
                
                row += 1
                ws7.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
                ws7.cell(row=row, column=2, value=f"{aro_data.get('vehiculos_usados', 0)} usados")
                ws7.cell(row=row, column=4, value=f"${aro_data.get('costo_fijo', 0):.2f}").font = Font(bold=True)
                
                for col in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
                    ws7.column_dimensions[col].width = 15
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6C: DETALLE DE VIAJES ARO (CONSOLIDADO POR VIAJE ÚNICO)
            # ═══════════════════════════════════════════════════════════════
            if 'detalle_viajes' in aro_data and aro_data['detalle_viajes']:
                ws8 = wb.create_sheet("ARO - Viajes")
                ws8['A1'] = "🗺️ DETALLE DE VIAJES ARO (CONSOLIDADO POR VIAJE)"
                ws8['A1'].font = Font(bold=True, size=14, color="FFFFFF")
                ws8['A1'].fill = PatternFill(start_color="3498DB", end_color="3498DB", fill_type="solid")
                ws8.merge_cells('A1:I1')
                
                # 🆕 Obtener configuración de retorno del modelo ARO
                config_retorno_aro = {}
                if modelo_aro and hasattr(modelo_aro, 'retorna_origen'):
                    config_retorno_aro = modelo_aro.retorna_origen
                
                # ═══════════════════════════════════════════════════════════════
                # 🆕 AGRUPAR POR (vid, slot) - VIAJES ÚNICOS
                # ═══════════════════════════════════════════════════════════════
                viajes_consolidados = {}  # {(vid, k): {'rutas': [...], 'dist': X, 't_ini': Y, 't_fin': Z}}
                
                for viaje in aro_data['detalle_viajes']:
                    vid = viaje.get('vehiculo', '')
                    k = viaje.get('slot', 0)
                    key = (vid, k)
                    
                    if key not in viajes_consolidados:
                        viajes_consolidados[key] = {
                            'rutas_ids': [],
                            'secuencias': [],
                            'distancia': viaje.get('distancia', 0),  # Distancia del viaje (solo una vez)
                            't_inicio': viaje.get('t_inicio', 0),
                            't_fin': viaje.get('t_fin', 0),
                            'destino': viaje.get('destino', '-'),
                            'familias': 0,
                            'personas': 0
                        }
                    
                    # Agregar info de esta ruta al viaje
                    viajes_consolidados[key]['rutas_ids'].append(str(viaje.get('ruta_id', '')))
                    viajes_consolidados[key]['secuencias'].append(viaje.get('ruta', ''))
                    viajes_consolidados[key]['familias'] += viaje.get('familias', 0)
                    viajes_consolidados[key]['personas'] += viaje.get('personas', 0)
                    
                    # La distancia es la máxima (por si hay diferencia entre rutas empaquetadas)
                    if viaje.get('distancia', 0) > viajes_consolidados[key]['distancia']:
                        viajes_consolidados[key]['distancia'] = viaje.get('distancia', 0)
                
                row = 3
                headers = ['Vehículo', 'Viaje (k)', 'Rutas Empaq.', 'Destino', '🔄 Retorna', 
                          'T_inicio', 'T_fin', 'Dist. IDA (km)', 'Costo Viaje']
                for col, h in enumerate(headers, 1):
                    cell = ws8.cell(row=row, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="5DADE2", end_color="5DADE2", fill_type="solid")
                    cell.alignment = Alignment(horizontal="center")
                
                row += 1
                total_dist_ida = 0
                total_dist_real = 0
                total_costo = 0
                
                # Parámetros para cálculo de costo
                costo_km = 0.30
                rho_d = 0.25
                if modelo_aro and hasattr(modelo_aro, 'params'):
                    costo_km = modelo_aro.params.get('fuel_cost_per_km', 0.30)
                if modelo_aro and hasattr(modelo_aro, 'params_robustos'):
                    rho_d = modelo_aro.params_robustos.get('rho_duracion', 0.25)
                
                for (vid, k) in sorted(viajes_consolidados.keys()):
                    info = viajes_consolidados[(vid, k)]
                    
                    # Configuración de retorno
                    retorna = config_retorno_aro.get(vid, True)
                    retorna_str = "✓ SÍ" if retorna else "✗ NO"
                    
                    # Distancia real según retorno
                    dist_ida = info['distancia']
                    if retorna:
                        dist_real = dist_ida * 2  # Ida + vuelta
                    else:
                        dist_real = dist_ida  # Solo ida
                    
                    # Costo del viaje
                    costo_viaje = costo_km * dist_real * (1 + rho_d)
                    
                    # Rutas empaquetadas
                    rutas_str = '+'.join(f"R{r}" for r in info['rutas_ids'])
                    if len(info['rutas_ids']) == 1:
                        rutas_str = f"R{info['rutas_ids'][0]}"
                    
                    ws8.cell(row=row, column=1, value=vid)
                    ws8.cell(row=row, column=2, value=k)
                    ws8.cell(row=row, column=3, value=rutas_str)
                    ws8.cell(row=row, column=4, value=info['destino'])
                    
                    # Columna de retorno con color
                    cell_ret = ws8.cell(row=row, column=5, value=retorna_str)
                    if retorna:
                        cell_ret.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                    else:
                        cell_ret.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                    cell_ret.alignment = Alignment(horizontal="center")
                    
                    ws8.cell(row=row, column=6, value=f"{info['t_inicio']:.0f}")
                    ws8.cell(row=row, column=7, value=f"{info['t_fin']:.0f}")
                    ws8.cell(row=row, column=8, value=f"{dist_ida:.2f}")
                    ws8.cell(row=row, column=9, value=f"${costo_viaje:.2f}")
                    
                    total_dist_ida += dist_ida
                    total_dist_real += dist_real
                    total_costo += costo_viaje
                    row += 1
                
                # Fila de TOTALES
                row += 1
                ws8.cell(row=row, column=1, value="TOTALES").font = Font(bold=True)
                ws8.cell(row=row, column=2, value=f"{len(viajes_consolidados)} viajes")
                ws8.cell(row=row, column=8, value=f"{total_dist_ida:.2f}").font = Font(bold=True)
                ws8.cell(row=row, column=9, value=f"${total_costo:.2f}").font = Font(bold=True)
                
                # Nota explicativa
                row += 2
                ws8.cell(row=row, column=1, value="NOTA: Dist. IDA es la distancia del viaje (rutas empaquetadas van juntas).").font = Font(italic=True)
                row += 1
                ws8.cell(row=row, column=1, value="El costo considera: IDA+VUELTA si retorna, SOLO IDA si no retorna.").font = Font(italic=True)
                
                for col in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']:
                    ws8.column_dimensions[col].width = 14
                ws8.column_dimensions['C'].width = 18
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6D: TEORÍA Y JUSTIFICACIÓN ARO
            # ═══════════════════════════════════════════════════════════════
            ws9 = wb.create_sheet("ARO - Teoría")
            ws9['A1'] = "📐 MODELO MATEMÁTICO PII^R-ARO: ADAPTIVE ROBUST OPTIMIZATION"
            ws9['A1'].font = Font(bold=True, size=14, color="FFFFFF")
            ws9['A1'].fill = PatternFill(start_color="E74C3C", end_color="E74C3C", fill_type="solid")
            ws9.merge_cells('A1:B1')
            
            sigma_val = aro_data.get('sigma_relativo', 0.15)
            Gamma_val = aro_data.get('Gamma', 0)
            ms_nom = aro_data.get('makespan_nominal', 0)
            ms_peor = aro_data.get('makespan_peor_caso', 0)
            
            teoria = [
                ("", ""),
                ("═══ 1. CONJUNTOS ════════════════════════════════════════════════════════════════", ""),
                ("V", "Conjunto de vehículos disponibles"),
                ("R", "Conjunto de rutas de evacuación (secuencias A→R→F)"),
                ("K = {0,1,...,K_max}", "Conjunto de slots de viaje por vehículo"),
                ("A = {(i,j)}", "Conjunto de arcos de la red de evacuación"),
                ("", ""),
                ("═══ 2. PARÁMETROS ═══════════════════════════════════════════════════════════════", ""),
                ("dᵣ = Σ_{(i,j)∈r} dᵢⱼ", "Distancia total de la ruta r (suma de arcos)"),
                ("τᵣ = 2dᵣ/v + tₛₑᵣᵥ", "Duración del viaje (ida + servicio + regreso)"),
                ("fᵣ", "Familias a evacuar en la ruta r"),
                ("hᵣ", "Tamaño de familia en ruta r (personas/familia)"),
                ("Cᵥ", "Capacidad del vehículo v (personas)"),
                ("cᵥᶠ", "Costo fijo de usar el vehículo v"),
                ("cᵈ", "Costo por km recorrido"),
                ("w", "Peso del makespan en función objetivo"),
                ("", ""),
                ("═══ 3. INCERTIDUMBRE EN TIEMPOS (Cap. IV, §4.3–§4.4.5) ══════════════════════════", ""),
                ("τᵣˢ = τ̄ᵣ + (ζˢ − 1)·τ̄ᵣᵗʳᵃⁿˢ", "Duración de la ruta r en el escenario s (Ec. 4.20, estimador 4.2a)"),
                ("Δτ(r) = maxₛ |τᵣˢ − τ̄ᵣ|", "Desviación anclada (Ec. 4.21)"),
                (f"máx Δτ/τ̄ = {sigma_val:.1%}", "Amplitud relativa máxima entre rutas"),
                ("", ""),
                ("ENVOLVENTE DE ESCENARIOS:", ""),
                ("𝒰ˢ = conv{τˢ : s ∈ 𝒮 ∪ {0}}", "Menor conjunto convexo con todas las realizaciones (Ec. 4.58)"),
                ("Γ < |Ω| excluye el escenario s*", "Presupuesto incompatible con el ensemble comonótono (Prop. 4.4)"),
                ("", ""),
                ("═══ 4. VARIABLES DE DECISIÓN ════════════════════════════════════════════════════", ""),
                ("PRIMERA ETAPA (here-and-now) - FIJAS:", ""),
                ("Uᵥ ∈ {0,1}", "1 si el vehículo v es usado"),
                ("Wᵥᵣₖ ∈ {0,1}", "1 si v sirve la ruta r en el slot k"),
                ("Fᵥᵣₖ ∈ ℤ⁺", "Familias transportadas por v en ruta r, slot k"),
                ("", ""),
                ("SEGUNDA ETAPA (adaptativas) - REGLAS AFINES:", ""),
                ("tⁱⁿⁱᵥₖ(ξ) = t⁰ᵥₖ + Σᵣ tʳᵥₖ·ξᵣ", "Tiempo de inicio adaptativo"),
                ("tᶠⁱⁿᵥₖ(ξ) = tⁱⁿⁱᵥₖ(ξ) + τᵣ(ξ)", "Tiempo de fin adaptativo"),
                ("tᵐˢ(ξ) = t⁰ₘₛ + Σᵣ tʳₘₛ·ξᵣ", "Makespan adaptativo"),
                ("", ""),
                ("═══ 5. FUNCIÓN OBJETIVO ═════════════════════════════════════════════════════════", ""),
                ("min Σᵥ cᵥᶠ·Uᵥ + Σᵥᵣₖ cᵈ·dᵣ·Wᵥᵣₖ + w·tᵐˢ_peor", ""),
                ("", "Minimiza: costos fijos + costos variables + makespan ponderado"),
                ("", ""),
                ("═══ 6. RESTRICCIONES ════════════════════════════════════════════════════════════", ""),
                ("R1: Wᵥᵣₖ ≤ Uᵥ  ∀v,r,k", "Solo asignar rutas a vehículos usados"),
                ("R2: Σᵥₖ Fᵥᵣₖ = fᵣ  ∀r", "Cobertura completa de familias"),
                ("R3: Σᵣ hᵣ·Fᵥᵣₖ ≤ Cᵥ·Σᵣ Wᵥᵣₖ  ∀v,k", "Capacidad vehicular"),
                ("R4: tᶠⁱⁿᵥ,ₖ₋₁(ξ) ≤ tⁱⁿⁱᵥₖ(ξ)  ∀v,k>0, ∀ξ∈U", "Secuenciación temporal"),
                ("R5: tᶠⁱⁿᵥₖ(ξ) ≤ tᵐˢ(ξ)  ∀v,k, ∀ξ∈U", "Definición de makespan"),
                ("R6: tᵐˢ(ξ) ≤ T_max  ∀ξ∈U", "Horizonte temporal"),
                ("", ""),
                ("═══ 7. CONTRAPARTE ROBUSTA SOBRE LA ENVOLVENTE ══════════════════════════════════", ""),
                ("Tᶠⁱⁿᵥₖ ≥ Tⁱⁿⁱᵥₖ + τᵣˢ·Wᵥᵣₖ  ∀v,r,k,s", "Una restricción por escenario (Prop. 4.5, Ec. 4.59)"),
                ("Equivale a τᵣ⁺ = τ̄ᵣ + (ζ^{s⁺} − 1)τ̄ᵣᵗʳᵃⁿˢ", "Escenario superior s⁺ bajo comonotonía (Ec. 4.60)"),
                ("Z^ARO(𝒰ˢ) = Z^D(τ⁺)", "Sin ganancia adaptativa en la envolvente (Prop. 4.6)"),
                ("Z^ARO(𝒰ˢ) ≤ Z^R si τᵣ⁺ ≤ τᵣʳᵒᵇ", "Dominancia por inclusión de conjuntos (Teorema 4.3, Ec. 4.61)"),
                ("", ""),
                ("═══ 8. RESULTADOS ═══════════════════════════════════════════════════════════════", ""),
                (f"Makespan nominal: {ms_nom:.1f} ut", "Tiempo si ξ=0 (sin incertidumbre)"),
                (f"Makespan peor caso: {ms_peor:.1f} ut", "max_{ξ∈U} tᵐˢ(ξ)"),
                (f"Rango adaptación: {(ms_peor-ms_nom)/ms_nom*100 if ms_nom > 0 else 0:.1f}%", "Capacidad de ajuste"),
                ("", ""),
                ("═══ 9. RELACIÓN CON P_II^R ══════════════════════════════════════════════════════", ""),
                ("1. ORIGEN DE LA VENTAJA", "Inclusión 𝒰ˢ ⊆ caja: la caja protege el servicio y alargamientos que ningún escenario produce"),
                ("2. CERTIFICADO", "BO = (Z^sup − Z^inf)/Z^sup (Ec. 4.62); BO = 0 certifica optimalidad"),
                ("3. TRACTABILIDAD", "MILP resuelto por DJO exacta (Corolario 4.2) con SCIP"),
            ]
            
            row = 3
            for label, desc in teoria:
                if "═══" in label:  # Línea separadora/título
                    ws9.cell(row=row, column=1, value=label).font = Font(bold=True, size=10, color="E74C3C")
                    ws9.merge_cells(f'A{row}:B{row}')
                elif label:
                    cell_a = ws9.cell(row=row, column=1, value=label)
                    cell_a.font = Font(name='Consolas', size=10)
                    ws9.cell(row=row, column=2, value=desc)
                row += 1
            
            ws9.column_dimensions['A'].width = 45
            ws9.column_dimensions['B'].width = 60
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6E: PROGRAMACIÓN DE VIAJES ARO (formato idéntico a PII^D)
            # ═══════════════════════════════════════════════════════════════
            modelo_aro = self.solucion_piir.get('aro_modelo', None)
            
            if modelo_aro and hasattr(modelo_aro, 'F') and modelo_aro.F:
                ws_plan = wb.create_sheet("ARO - Plan Vehicular")
                ws_plan['A1'] = "🚛 PROGRAMACIÓN DE VIAJES ARO (formato PII^D)"
                ws_plan['A1'].font = Font(bold=True, size=14, color="FFFFFF")
                ws_plan['A1'].fill = PatternFill(start_color="1ABC9C", end_color="1ABC9C", fill_type="solid")
                ws_plan.merge_cells('A1:L1')
                
                # Parámetros de tiempo
                minutes_per_unit = modelo_aro.MINUTES_PER_UNIT if hasattr(modelo_aro, 'MINUTES_PER_UNIT') else 1
                hora_inicio = modelo_aro.params.get('start_hour', 8) if hasattr(modelo_aro, 'params') else 8
                
                def units_to_time_str_aro(units):
                    total_minutes = units * minutes_per_unit
                    hours = int(hora_inicio + total_minutes // 60)
                    mins = int(total_minutes % 60)
                    return f"{hours:02d}:{mins:02d}"
                
                # Headers (idénticos a PII^D)
                row = 3
                headers = ['Vehículo', 'Viaje (k)', 'Ruta (r)', 'Secuencia', 'Destino', 'h', 'Familias', 'Personas',
                          'T Inicio', 'T Fin', 'Hora Inicio', 'Hora Fin']
                viaje_fill = PatternFill(start_color="D5F5E3", end_color="D5F5E3", fill_type="solid")
                
                for col, h in enumerate(headers, 1):
                    cell = ws_plan.cell(row=row, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="16A085", end_color="16A085", fill_type="solid")
                    cell.alignment = Alignment(horizontal="center")
                
                row += 1
                total_viajes = 0
                total_personas_global = 0
                
                # ═══════════════════════════════════════════════════════════════
                # USAR modelo_aro.F COMO FUENTE DE VERDAD (idéntico a PII^D)
                # ═══════════════════════════════════════════════════════════════
                # Agrupar F por (vehículo, viaje k)
                viajes_data = {}  # {(vid, k): [{'r': r, 'fam': val, 'h': h_r, 'pers': personas}, ...]}
                
                for (vid, r, k), var in modelo_aro.F.items():
                    val = int(var.solution_value())
                    if val > 0:
                        h_r = modelo_aro.tamanos_familia.get(r, 4) if hasattr(modelo_aro, 'tamanos_familia') else 4
                        personas = val * h_r
                        key = (vid, k)
                        if key not in viajes_data:
                            viajes_data[key] = []
                        viajes_data[key].append({'r': r, 'fam': val, 'h': h_r, 'pers': personas})
                
                # Ordenar por vehículo y viaje
                for (vid, k) in sorted(viajes_data.keys()):
                    rutas_en_viaje = viajes_data[(vid, k)]
                    
                    # Calcular totales del viaje
                    total_fam = sum(r['fam'] for r in rutas_en_viaje)
                    total_pers = sum(r['pers'] for r in rutas_en_viaje)
                    
                    # Obtener tiempos
                    t_ini = 0
                    t_fin = 0
                    if hasattr(modelo_aro, 't_ini_0') and hasattr(modelo_aro, 't_fin_0'):
                        t_ini_var = modelo_aro.t_ini_0.get((vid, k))
                        t_fin_var = modelo_aro.t_fin_0.get((vid, k))
                        if t_ini_var:
                            t_ini = int(t_ini_var.solution_value())
                        if t_fin_var:
                            t_fin = int(t_fin_var.solution_value())
                    
                    # Fila de RESUMEN del viaje (en verde) - formato PII^D
                    ws_plan.cell(row=row, column=1, value=vid).fill = viaje_fill
                    ws_plan.cell(row=row, column=2, value=k).fill = viaje_fill
                    ws_plan.cell(row=row, column=3, value=f"📦 TOTAL").fill = viaje_fill
                    ws_plan.cell(row=row, column=4, value="-").fill = viaje_fill
                    ws_plan.cell(row=row, column=5, value="-").fill = viaje_fill
                    ws_plan.cell(row=row, column=6, value="-").fill = viaje_fill
                    ws_plan.cell(row=row, column=7, value=total_fam).fill = viaje_fill
                    ws_plan.cell(row=row, column=8, value=total_pers).fill = viaje_fill
                    ws_plan.cell(row=row, column=9, value=t_ini).fill = viaje_fill
                    ws_plan.cell(row=row, column=10, value=t_fin).fill = viaje_fill
                    ws_plan.cell(row=row, column=11, value=units_to_time_str_aro(t_ini)).fill = viaje_fill
                    ws_plan.cell(row=row, column=12, value=units_to_time_str_aro(t_fin)).fill = viaje_fill
                    for c in range(1, 13):
                        ws_plan.cell(row=row, column=c).font = Font(bold=True)
                    row += 1
                    total_viajes += 1
                    total_personas_global += total_pers
                    
                    # Filas de DETALLE: cada ruta en el viaje (con h, familias, personas)
                    for ruta_info in sorted(rutas_en_viaje, key=lambda x: x['r']):
                        r_id = ruta_info['r']
                        # Obtener secuencia y destino
                        secuencia = ''
                        destino = '?'
                        if hasattr(modelo_aro, 'rutas_procesadas'):
                            rp_info = modelo_aro.rutas_procesadas.get(r_id, {})
                            secuencia = '→'.join(rp_info.get('secuencia', []))
                        if hasattr(modelo_aro, 'destinos_rutas'):
                            destino = modelo_aro.destinos_rutas.get(r_id, '?')
                        
                        ws_plan.cell(row=row, column=1, value="")
                        ws_plan.cell(row=row, column=2, value="")
                        ws_plan.cell(row=row, column=3, value=f"R{r_id}")
                        ws_plan.cell(row=row, column=4, value=secuencia)
                        ws_plan.cell(row=row, column=5, value=destino)
                        ws_plan.cell(row=row, column=6, value=ruta_info['h'])
                        ws_plan.cell(row=row, column=7, value=ruta_info['fam'])
                        ws_plan.cell(row=row, column=8, value=ruta_info['pers'])
                        row += 1
                
                # Resumen
                row += 1
                ws_plan.cell(row=row, column=1, value="Total viajes programados:").font = Font(bold=True)
                ws_plan.cell(row=row, column=2, value=total_viajes)
                row += 1
                ws_plan.cell(row=row, column=1, value="Total personas evacuadas:").font = Font(bold=True)
                ws_plan.cell(row=row, column=2, value=int(total_personas_global))
                row += 1
                
                ms_nom = aro_data.get('makespan_nominal', 0)
                ms_peor = aro_data.get('makespan_peor_caso', 0)
                hora_fin_str = units_to_time_str_aro(ms_peor)
                
                ws_plan.cell(row=row, column=1, value="Makespan ARO (peor caso):").font = Font(bold=True)
                ws_plan.cell(row=row, column=2, value=f"{ms_peor:.0f} ut ({ms_peor * minutes_per_unit:.0f} min) → Fin: {hora_fin_str}")
                
                # Ajustar anchos
                for col in ['A', 'B', 'C', 'F', 'G', 'H', 'I', 'J', 'K', 'L']:
                    ws_plan.column_dimensions[col].width = 10
                ws_plan.column_dimensions['D'].width = 20
                ws_plan.column_dimensions['E'].width = 10
                ws_plan.column_dimensions['F'].width = 18
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6F: ARO - ESCENARIOS DE DISTANCIA d(ω,i,j)
            # ═══════════════════════════════════════════════════════════════
            if 'evaluacion_escenarios' in aro_data and aro_data['evaluacion_escenarios']:
                ws_esc = wb.create_sheet("ARO - Escenarios")
                
                # Verificar si los escenarios están anclados a PI^S
                anclado = modelo_aro.anclado_a_escenarios if modelo_aro and hasattr(modelo_aro, 'anclado_a_escenarios') else False
                n_esc_pis = len(modelo_aro.escenarios_pis) if modelo_aro and hasattr(modelo_aro, 'escenarios_pis') and modelo_aro.escenarios_pis else 0
                
                # Título según tipo de escenarios
                if anclado:
                    titulo = f"📊 EVALUACIÓN ARO EN ESCENARIOS REALES DE PI^S ({n_esc_pis} escenarios)"
                    color_titulo = "27AE60"  # Verde
                else:
                    titulo = "📊 EVALUACIÓN ARO EN ESCENARIOS GENÉRICOS"
                    color_titulo = "9B59B6"  # Púrpura
                
                ws_esc['A1'] = titulo
                ws_esc['A1'].font = Font(bold=True, size=14, color="FFFFFF")
                ws_esc['A1'].fill = PatternFill(start_color=color_titulo, end_color=color_titulo, fill_type="solid")
                ws_esc.merge_cells('A1:I1')
                
                # Explicación del enfoque
                row = 3
                if anclado:
                    ws_esc.cell(row=row, column=1, value="✅ ESCENARIOS ANCLADOS A PI^S:").font = Font(bold=True, size=11, color="27AE60")
                    row += 1
                    ws_esc.cell(row=row, column=1, value="Las distancias d(ω,i,j) están DERIVADAS de los escenarios del modelo estocástico PI^S:")
                    row += 1
                    ws_esc.cell(row=row, column=1, value="   d(ω,i,j) = d̄(i,j) × factor_distancia(ω)    donde factor_distancia se deriva de PI^S")
                    row += 1
                    ws_esc.cell(row=row, column=1, value="   σ(λ) = max_{ω∈Ω} |τ(ω,λ) - τ̄(λ)|    ← SENSIBILIDAD ANCLADA A ESCENARIOS REALES")
                    row += 2
                    ws_esc.cell(row=row, column=1, value="Esto GARANTIZA que la solución ARO es factible para TODOS los escenarios de PI^S.").font = Font(bold=True, color="27AE60")
                else:
                    ws_esc.cell(row=row, column=1, value="⚠️ ESCENARIOS GENÉRICOS (NO ANCLADOS A PI^S):").font = Font(bold=True, size=11, color="E67E22")
                    row += 1
                    ws_esc.cell(row=row, column=1, value="La incertidumbre está en las DISTANCIAS de los arcos de la red A→R→F:")
                    row += 1
                    ws_esc.cell(row=row, column=1, value="   d̃(i,j) = d̄(i,j) × (1 + σ × ξ)    donde ξ ∈ [-1, +1]")
                    row += 2
                    ws_esc.cell(row=row, column=1, value="Para anclar a escenarios reales, use el método anclar_a_escenarios_pis() antes de resolver.").font = Font(italic=True)
                
                row += 1
                
                # Fórmulas comunes
                ws_esc.cell(row=row, column=1, value="Para cada ruta λ que atraviesa arcos (i,j):")
                row += 1
                ws_esc.cell(row=row, column=1, value="   d(ω,λ) = Σ_{(i,j)∈λ} d(ω,i,j)    (distancia total)")
                row += 1
                ws_esc.cell(row=row, column=1, value="   τ(ω,λ) = d(ω,λ)/v + t_servicio   (tiempo de viaje)")
                row += 2
                ws_esc.cell(row=row, column=1, value="El plan ARO (U, W) es FIJO. Los TIEMPOS τ(ω,λ) se ADAPTAN según d(ω,i,j).").font = Font(bold=True, color="1ABC9C")
                
                # Tabla de escenarios
                row += 2
                
                # Headers según si es anclado o no
                if anclado:
                    headers_esc = ['Escenario PI^S', 'p(ω)', 'factor_dist', 'Distancia Total', 
                                  'Δ Distancia', 'Makespan (ut)', 'Δ Makespan', 'Costo Variable', 'Costo Total']
                else:
                    headers_esc = ['Escenario', 'Factor (1+σξ)', 'ξ', 'Distancia Total', 
                                  'Δ Distancia', 'Makespan (ut)', 'Δ Makespan', 'Costo Variable', 'Costo Total']
                
                for col, h in enumerate(headers_esc, 1):
                    cell = ws_esc.cell(row=row, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    color_header = "27AE60" if anclado else "8E44AD"
                    cell.fill = PatternFill(start_color=color_header, end_color=color_header, fill_type="solid")
                    cell.alignment = Alignment(horizontal="center")
                
                row += 1
                for esc in aro_data['evaluacion_escenarios']:
                    ws_esc.cell(row=row, column=1, value=esc.get('nombre', ''))
                    
                    # Columna 2: p(ω) si anclado, factor si no
                    if anclado:
                        ws_esc.cell(row=row, column=2, value=f"{esc.get('prob', 0):.3f}")
                    else:
                        ws_esc.cell(row=row, column=2, value=f"{esc.get('factor', 1.0):.2f}")
                    
                    # Columna 3: factor_dist si anclado, ξ si no
                    if anclado:
                        ws_esc.cell(row=row, column=3, value=f"{esc.get('factor', 1.0):.3f}")
                    else:
                        ws_esc.cell(row=row, column=3, value=f"{esc.get('xi', 0):.1f}")
                    
                    ws_esc.cell(row=row, column=4, value=f"{esc.get('distancia_total', 0):.2f} km")
                    delta_d = esc.get('distancia_delta', 0)
                    ws_esc.cell(row=row, column=5, value=f"{delta_d:+.2f} km")
                    # 🆕 Makespan ahora es ENTERO (discretizado)
                    ws_esc.cell(row=row, column=6, value=f"{esc.get('makespan', 0):.0f}")
                    delta_ms = esc.get('makespan_delta', 0)
                    ws_esc.cell(row=row, column=7, value=f"{delta_ms:+.0f}")
                    ws_esc.cell(row=row, column=8, value=f"${esc.get('costo_variable', 0):.2f}")
                    ws_esc.cell(row=row, column=9, value=f"${esc.get('costo_total', 0):.2f}")
                    row += 1
                
                # Tabla de distancias por ruta y escenario
                row += 2
                ws_esc.cell(row=row, column=1, value="DISTANCIAS POR RUTA dᵣ(ω) EN CADA ESCENARIO:").font = Font(bold=True, size=11)
                row += 1
                
                # Headers: Ruta | Nominal | otros escenarios
                ws_esc.cell(row=row, column=1, value="Ruta").font = Font(bold=True)
                ws_esc.cell(row=row, column=2, value="d̄ᵣ (Nominal)").font = Font(bold=True)
                col_idx = 3
                for esc in aro_data['evaluacion_escenarios']:
                    esc_nombre = esc.get('nombre', '')
                    # FIX: Usar misma lógica flexible que en los datos
                    if 'nominal' not in esc_nombre.lower():
                        ws_esc.cell(row=row, column=col_idx, value=f"dᵣ({esc_nombre})").font = Font(bold=True)
                        col_idx += 1
                
                row += 1
                
                # Obtener distancias por ruta del escenario nominal
                dist_nominal = {}
                dist_por_esc = {}
                for esc in aro_data['evaluacion_escenarios']:
                    esc_nombre = esc.get('nombre', '')
                    dist_rutas = esc.get('distancias_rutas', {})
                    # Buscar escenario nominal (case-insensitive)
                    if 'nominal' in esc_nombre.lower():
                        dist_nominal = dist_rutas
                    dist_por_esc[esc_nombre] = dist_rutas
                
                # Si no se encontró nominal, usar el primero que tenga factor=1.0
                if not dist_nominal:
                    for esc in aro_data['evaluacion_escenarios']:
                        if abs(esc.get('factor', 0) - 1.0) < 0.01:
                            dist_nominal = esc.get('distancias_rutas', {})
                            break
                
                # Si aún no hay nominal, usar las distancias del modelo directamente
                if not dist_nominal and modelo_aro and hasattr(modelo_aro, 'distancias_rutas'):
                    dist_nominal = modelo_aro.distancias_rutas
                
                # Mostrar distancias por ruta
                if dist_nominal:
                    for rid in sorted(dist_nominal.keys()):
                        ws_esc.cell(row=row, column=1, value=rid)
                        ws_esc.cell(row=row, column=2, value=f"{dist_nominal.get(rid, 0):.2f}")
                        col_idx = 3
                        for esc in aro_data['evaluacion_escenarios']:
                            esc_nombre = esc.get('nombre', '')
                            if 'nominal' not in esc_nombre.lower():
                                d_esc = dist_por_esc.get(esc_nombre, {}).get(rid, 0)
                                ws_esc.cell(row=row, column=col_idx, value=f"{d_esc:.2f}")
                                col_idx += 1
                        row += 1
                else:
                    ws_esc.cell(row=row, column=1, value="⚠️ No hay datos de distancias por ruta disponibles")
                    row += 1
                
                # Interpretación
                row += 2
                ws_esc.cell(row=row, column=1, value="INTERPRETACIÓN:").font = Font(bold=True, size=11)
                row += 1
                ws_esc.cell(row=row, column=1, value="• Optimista (ξ=-1): Carreteras despejadas, distancias mínimas, tiempos cortos")
                row += 1
                ws_esc.cell(row=row, column=1, value="• Nominal (ξ=0): Condiciones normales de tráfico")
                row += 1
                ws_esc.cell(row=row, column=1, value="• Pesimista (ξ=+1): Congestión, desvíos, distancias máximas, tiempos largos")
                row += 2
                ws_esc.cell(row=row, column=1, value="El modelo ARO garantiza que el plan (U,W) sea factible en TODOS los escenarios.").font = Font(bold=True, color="27AE60")
                row += 1
                ws_esc.cell(row=row, column=1, value="Los tiempos de servicio se ADAPTAN automáticamente según la realización de d(ω,i,j).").font = Font(bold=True, color="27AE60")
                
                # Ajustar anchos de columna
                for col in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']:
                    ws_esc.column_dimensions[col].width = 15
                ws_esc.column_dimensions['A'].width = 20
            
            # ═══════════════════════════════════════════════════════════════
            # HOJA 6G: ARO - PLAN VEHICULAR POR ESCENARIO
            # ═══════════════════════════════════════════════════════════════
            if modelo_aro and hasattr(modelo_aro, 'generar_plan_por_escenario'):
                try:
                    plan_por_escenario = modelo_aro.generar_plan_por_escenario()
                    
                    if plan_por_escenario:
                        ws_plan_esc = wb.create_sheet("ARO - Plan x Escenario")
                        
                        # Título
                        ws_plan_esc['A1'] = "🚛 PLAN VEHICULAR ARO POR ESCENARIO - TIEMPOS ADAPTADOS"
                        ws_plan_esc['A1'].font = Font(bold=True, size=14, color="FFFFFF")
                        ws_plan_esc['A1'].fill = PatternFill(start_color="8E44AD", end_color="8E44AD", fill_type="solid")
                        ws_plan_esc.merge_cells('A1:J1')
                        
                        row = 3
                        ws_plan_esc.cell(row=row, column=1, value="El plan (U, W) es FIJO. Los TIEMPOS τ(ω,λ) se ADAPTAN según d(ω,i,j):").font = Font(bold=True)
                        row += 2
                        
                        # Para cada escenario
                        for esc_nombre, esc_data in plan_por_escenario.items():
                            # Header del escenario
                            factor = esc_data['factor']
                            prob = esc_data.get('prob', 0)
                            makespan = esc_data['makespan']
                            
                            ws_plan_esc.cell(row=row, column=1, 
                                value=f"═══ ESCENARIO: {esc_nombre} (factor={factor:.2f}, p(ω)={prob:.3f}) ═══").font = Font(bold=True, size=11, color="8E44AD")
                            row += 1
                            ws_plan_esc.cell(row=row, column=1, 
                                value=f"    Makespan en este escenario: {makespan:.1f} ut").font = Font(italic=True)
                            row += 2
                            
                            # Headers de la tabla
                            headers = ['Vehículo', 'Slot (k)', 'Rutas', 'Personas', 'Dist (km)', 
                                      'T_inicio', 'T_fin', 'Duración', 'factor_dist']
                            for col, h in enumerate(headers, 1):
                                cell = ws_plan_esc.cell(row=row, column=col, value=h)
                                cell.font = Font(bold=True, color="FFFFFF")
                                cell.fill = PatternFill(start_color="9B59B6", end_color="9B59B6", fill_type="solid")
                                cell.alignment = Alignment(horizontal="center")
                            row += 1
                            
                            # Viajes del escenario
                            for viaje in esc_data['viajes']:
                                ws_plan_esc.cell(row=row, column=1, value=viaje['vehiculo'])
                                ws_plan_esc.cell(row=row, column=2, value=viaje['slot_k'])
                                ws_plan_esc.cell(row=row, column=3, value=viaje['rutas_str'])
                                ws_plan_esc.cell(row=row, column=4, value=viaje['personas'])
                                ws_plan_esc.cell(row=row, column=5, value=f"{viaje['distancia_km']:.2f}")
                                ws_plan_esc.cell(row=row, column=6, value=f"{viaje['t_inicio']:.1f}")
                                ws_plan_esc.cell(row=row, column=7, value=f"{viaje['t_fin']:.1f}")
                                ws_plan_esc.cell(row=row, column=8, value=f"{viaje['duracion']:.1f}")
                                ws_plan_esc.cell(row=row, column=9, value=f"{viaje['factor_dist']:.3f}")
                                row += 1
                            
                            row += 2  # Espacio entre escenarios
                        
                        # Resumen comparativo
                        ws_plan_esc.cell(row=row, column=1, value="═══ RESUMEN COMPARATIVO DE MAKESPAN ═══").font = Font(bold=True, size=11)
                        row += 1
                        
                        for esc_nombre, esc_data in plan_por_escenario.items():
                            ws_plan_esc.cell(row=row, column=1, value=f"  {esc_nombre}:")
                            ws_plan_esc.cell(row=row, column=3, value=f"{esc_data['makespan']:.1f} ut")
                            row += 1
                        
                        row += 1
                        ws_plan_esc.cell(row=row, column=1, 
                            value="✅ El plan ARO garantiza factibilidad en TODOS los escenarios").font = Font(bold=True, color="27AE60")
                        
                        # Ajustar anchos
                        ws_plan_esc.column_dimensions['A'].width = 12
                        ws_plan_esc.column_dimensions['B'].width = 10
                        ws_plan_esc.column_dimensions['C'].width = 25
                        ws_plan_esc.column_dimensions['D'].width = 10
                        ws_plan_esc.column_dimensions['E'].width = 12
                        ws_plan_esc.column_dimensions['F'].width = 10
                        ws_plan_esc.column_dimensions['G'].width = 10
                        ws_plan_esc.column_dimensions['H'].width = 10
                        ws_plan_esc.column_dimensions['I'].width = 12
                        
                except Exception as e_plan:
                    print(f"⚠️ Error generando plan por escenario: {e_plan}")
            
            # ═══════════════════════════════════════════════════════════════
            # HOJAS DE VARIABLES DE DECISIÓN ARO (formato idéntico a PII^D)
            # ═══════════════════════════════════════════════════════════════
            if modelo_aro:
                # --- HOJA: ARO Var W(v,r,k) ---
                ws_w_aro = wb.create_sheet("ARO Var W(v,r,k)")
                ws_w_aro['A1'] = "VARIABLE W[(v,r,k)] ARO - ASIGNACIÓN VEHÍCULO-RUTA-VIAJE"
                ws_w_aro['A1'].font = Font(bold=True, size=12)
                ws_w_aro.merge_cells('A1:D1')
                
                headers_w = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'W[(v,r,k)]']
                for col, h in enumerate(headers_w, 1):
                    cell = ws_w_aro.cell(row=2, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="1ABC9C", end_color="1ABC9C", fill_type="solid")
                
                row_w = 3
                if hasattr(modelo_aro, 'W') and modelo_aro.W:
                    for (vid, r, k), var in sorted(modelo_aro.W.items()):
                        val = int(var.solution_value())
                        if val > 0:
                            ws_w_aro.cell(row=row_w, column=1, value=vid)
                            ws_w_aro.cell(row=row_w, column=2, value=r)
                            ws_w_aro.cell(row=row_w, column=3, value=k)
                            ws_w_aro.cell(row=row_w, column=4, value=val)
                            row_w += 1
                
                for col in ['A', 'B', 'C', 'D']:
                    ws_w_aro.column_dimensions[col].width = 15
                
                # --- HOJA: ARO Var F(v,r,k) ---
                ws_f_aro = wb.create_sheet("ARO Var F(v,r,k)")
                ws_f_aro['A1'] = "VARIABLE F[(v,r,k)] ARO - FAMILIAS TRANSPORTADAS"
                ws_f_aro['A1'].font = Font(bold=True, size=12)
                ws_f_aro.merge_cells('A1:F1')
                
                headers_f = ['Vehículo (v)', 'Ruta (r)', 'Viaje (k)', 'F[(v,r,k)]', 'h_r', 'Personas']
                for col, h in enumerate(headers_f, 1):
                    cell = ws_f_aro.cell(row=2, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="16A085", end_color="16A085", fill_type="solid")
                
                row_f = 3
                if hasattr(modelo_aro, 'F') and modelo_aro.F:
                    for (vid, r, k), var in sorted(modelo_aro.F.items()):
                        val = int(var.solution_value())
                        if val > 0:
                            h_r = modelo_aro.tamanos_familia.get(r, 4) if hasattr(modelo_aro, 'tamanos_familia') else 4
                            personas = val * h_r
                            ws_f_aro.cell(row=row_f, column=1, value=vid)
                            ws_f_aro.cell(row=row_f, column=2, value=r)
                            ws_f_aro.cell(row=row_f, column=3, value=k)
                            ws_f_aro.cell(row=row_f, column=4, value=val)
                            ws_f_aro.cell(row=row_f, column=5, value=h_r)
                            ws_f_aro.cell(row=row_f, column=6, value=personas)
                            row_f += 1
                
                for col in ['A', 'B', 'C', 'D', 'E', 'F']:
                    ws_f_aro.column_dimensions[col].width = 12
                
                # --- HOJA: ARO Var t(v,k) ---
                ws_t_aro = wb.create_sheet("ARO Var t(v,k)")
                ws_t_aro['A1'] = "VARIABLES t⁰_ini[(v,k)] y t⁰_fin[(v,k)] ARO - TIEMPOS"
                ws_t_aro['A1'].font = Font(bold=True, size=12)
                ws_t_aro.merge_cells('A1:E1')
                
                headers_t = ['Vehículo (v)', 'Viaje (k)', 't⁰_ini', 't⁰_fin', 'Nota']
                for col, h in enumerate(headers_t, 1):
                    cell = ws_t_aro.cell(row=2, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="27AE60", end_color="27AE60", fill_type="solid")
                
                row_t = 3
                if hasattr(modelo_aro, 't_ini_0') and modelo_aro.t_ini_0:
                    viajes_con_tiempo = set()
                    for (vid, k), var in modelo_aro.t_ini_0.items():
                        viajes_con_tiempo.add((vid, k))
                    
                    for (vid, k) in sorted(viajes_con_tiempo):
                        t_ini_var = modelo_aro.t_ini_0.get((vid, k))
                        t_fin_var = modelo_aro.t_fin_0.get((vid, k)) if hasattr(modelo_aro, 't_fin_0') else None
                        if t_ini_var:
                            t_ini = t_ini_var.solution_value()
                            t_fin = t_fin_var.solution_value() if t_fin_var else 0
                            ws_t_aro.cell(row=row_t, column=1, value=vid)
                            ws_t_aro.cell(row=row_t, column=2, value=k)
                            ws_t_aro.cell(row=row_t, column=3, value=f"{t_ini:.1f}")
                            ws_t_aro.cell(row=row_t, column=4, value=f"{t_fin:.1f}")
                            ws_t_aro.cell(row=row_t, column=5, value="Componente nominal de regla afín")
                            row_t += 1
                
                for col in ['A', 'B', 'C', 'D', 'E']:
                    ws_t_aro.column_dimensions[col].width = 15
                ws_t_aro.column_dimensions['E'].width = 30
                
                # --- HOJA: ARO Var U(v) ---
                ws_u_aro = wb.create_sheet("ARO Var U(v)")
                ws_u_aro['A1'] = "VARIABLES U[(v)] ARO - USO DE VEHÍCULOS Y MAKESPAN"
                ws_u_aro['A1'].font = Font(bold=True, size=12)
                ws_u_aro.merge_cells('A1:C1')
                
                headers_u = ['Vehículo (v)', 'U[(v)]', 'Costo Fijo']
                for col, h in enumerate(headers_u, 1):
                    cell = ws_u_aro.cell(row=2, column=col, value=h)
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill(start_color="E74C3C", end_color="E74C3C", fill_type="solid")
                
                row_u = 3
                if hasattr(modelo_aro, 'U') and modelo_aro.U:
                    costo_fijo_v = modelo_aro.params.get('fixed_cost_per_vehicle', 1.0) if hasattr(modelo_aro, 'params') else 1.0
                    for vid, var in sorted(modelo_aro.U.items()):
                        val = int(var.solution_value())
                        ws_u_aro.cell(row=row_u, column=1, value=vid)
                        ws_u_aro.cell(row=row_u, column=2, value=val)
                        ws_u_aro.cell(row=row_u, column=3, value=f"${val * costo_fijo_v:.2f}")
                        row_u += 1
                
                row_u += 1
                ws_u_aro.cell(row=row_u, column=1, value="MAKESPAN NOMINAL:").font = Font(bold=True)
                ws_u_aro.cell(row=row_u, column=2, value=f"{int(aro_data.get('makespan_nominal', 0))}")
                row_u += 1
                ws_u_aro.cell(row=row_u, column=1, value="MAKESPAN PEOR CASO:").font = Font(bold=True, color="E74C3C")
                ws_u_aro.cell(row=row_u, column=2, value=f"{int(aro_data.get('makespan_peor_caso', 0))}")
                
                for col in ['A', 'B', 'C']:
                    ws_u_aro.column_dimensions[col].width = 20
        
        # ═══════════════════════════════════════════════════════════════════════════
        # HOJA FINAL: ANÁLISIS DE RIESGO Y VARIABILIDAD (CONSOLIDADO)
        # ═══════════════════════════════════════════════════════════════════════════
        ws_risk = wb.create_sheet("📊 Análisis de Riesgo")
        
        # Título principal
        ws_risk['A1'] = "📊 ANÁLISIS INTEGRAL DE RIESGO Y VARIABILIDAD"
        ws_risk['A1'].font = Font(bold=True, size=16, color="FFFFFF")
        ws_risk['A1'].fill = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")
        ws_risk.merge_cells('A1:G1')
        
        row = 3
        ws_risk.cell(row=row, column=1, value="Este análisis consolida la variabilidad capturada en los tres niveles del metamodelo:").font = Font(italic=True)
        row += 1
        ws_risk.cell(row=row, column=1, value="   • PI^S: Incertidumbre en DEMANDA (escenarios estocásticos)")
        row += 1
        ws_risk.cell(row=row, column=1, value="   • PII^R: Incertidumbre en TIEMPOS (robustez temporal - Soyster)")
        row += 1
        ws_risk.cell(row=row, column=1, value="   • ARO: Incertidumbre ADAPTATIVA (budget uncertainty - Bertsimas)")
        
        # ═══════════════════════════════════════════════════════════════════════════
        # SECCIÓN 1: RESUMEN DE ESCENARIOS Y PROBABILIDADES
        # ═══════════════════════════════════════════════════════════════════════════
        row += 3
        ws_risk.cell(row=row, column=1, value="═══ 1. ESCENARIOS DE INCERTIDUMBRE ═══").font = Font(bold=True, size=12, color="1ABC9C")
        row += 2
        
        # Obtener datos de escenarios si existen
        escenarios_data = []
        if 'aro' in self.solucion_piir and self.solucion_piir['aro']:
            aro = self.solucion_piir['aro']
            if 'evaluacion_escenarios' in aro:
                escenarios_data = aro['evaluacion_escenarios']
        
        if escenarios_data:
            headers_esc = ['Escenario', 'Prob.', 'Factor Dist.', 'Distancia', 'Makespan', 'Costo Total']
            for col, h in enumerate(headers_esc, 1):
                cell = ws_risk.cell(row=row, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="16A085", end_color="16A085", fill_type="solid")
            row += 1
            
            total_prob = 0
            esperado_dist = 0
            esperado_ms = 0
            esperado_costo = 0
            
            for esc in escenarios_data:
                prob = esc.get('prob', 0)
                dist = esc.get('distancia_total', 0)
                ms = esc.get('makespan', 0)
                costo = esc.get('costo_total', 0)
                
                ws_risk.cell(row=row, column=1, value=esc.get('nombre', ''))
                ws_risk.cell(row=row, column=2, value=f"{prob:.1%}")
                ws_risk.cell(row=row, column=3, value=f"{esc.get('factor', 1.0):.2f}")
                ws_risk.cell(row=row, column=4, value=f"{dist:.2f} km")
                ws_risk.cell(row=row, column=5, value=f"{int(ms)} ut")
                ws_risk.cell(row=row, column=6, value=f"${costo:,.2f}")
                row += 1
                
                total_prob += prob
                esperado_dist += prob * dist
                esperado_ms += prob * ms
                esperado_costo += prob * costo
            
            # Fila de valores esperados
            row += 1
            ws_risk.cell(row=row, column=1, value="E[·] (Valor Esperado)").font = Font(bold=True, color="2980B9")
            ws_risk.cell(row=row, column=2, value=f"{total_prob:.1%}").font = Font(bold=True)
            ws_risk.cell(row=row, column=4, value=f"{esperado_dist:.2f} km").font = Font(bold=True)
            ws_risk.cell(row=row, column=5, value=f"{esperado_ms:.1f} ut").font = Font(bold=True)
            ws_risk.cell(row=row, column=6, value=f"${esperado_costo:,.2f}").font = Font(bold=True)
        
        # ═══════════════════════════════════════════════════════════════════════════
        # SECCIÓN 2: MÉTRICAS DE RIESGO
        # ═══════════════════════════════════════════════════════════════════════════
        row += 3
        ws_risk.cell(row=row, column=1, value="═══ 2. MÉTRICAS DE RIESGO ═══").font = Font(bold=True, size=12, color="E74C3C")
        row += 2
        
        # Calcular métricas
        if escenarios_data:
            costos = [esc.get('costo_total', 0) for esc in escenarios_data]
            probs = [esc.get('prob', 1/len(escenarios_data)) for esc in escenarios_data]
            makespans = [esc.get('makespan', 0) for esc in escenarios_data]
            
            # Ordenar para VaR y CVaR
            sorted_costs = sorted(zip(costos, probs), key=lambda x: x[0])
            
            # VaR 75% (percentil 75)
            var_75 = max(costos)  # Aproximación simplificada
            cvar_75 = max(costos)  # Para 3 escenarios, CVaR ≈ peor caso
            
            metricas = [
                ("Costo Mínimo (Optimista)", f"${min(costos):,.2f}", "Mejor escenario posible"),
                ("Costo Esperado E[Z]", f"${esperado_costo:,.2f}", "Promedio ponderado por probabilidad"),
                ("Costo Máximo (Pesimista)", f"${max(costos):,.2f}", "Peor escenario posible"),
                ("", "", ""),
                ("Rango de Variación", f"${max(costos) - min(costos):,.2f}", f"Máx - Mín = ${max(costos):,.2f} - ${min(costos):,.2f}"),
                ("Coeficiente de Variación", f"{((max(costos)-min(costos))/esperado_costo)*100:.1f}%", "(Rango / Media) × 100"),
                ("", "", ""),
                ("Makespan Mínimo", f"{int(min(makespans))} ut", "Escenario optimista"),
                ("Makespan Esperado", f"{esperado_ms:.1f} ut", "Promedio ponderado"),
                ("Makespan Máximo", f"{int(max(makespans))} ut", "Escenario pesimista"),
            ]
            
            headers_met = ['Métrica', 'Valor', 'Descripción']
            for col, h in enumerate(headers_met, 1):
                cell = ws_risk.cell(row=row, column=col, value=h)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="C0392B", end_color="C0392B", fill_type="solid")
            row += 1
            
            for metrica, valor, desc in metricas:
                ws_risk.cell(row=row, column=1, value=metrica)
                ws_risk.cell(row=row, column=2, value=valor)
                ws_risk.cell(row=row, column=3, value=desc)
                if "Esperado" in metrica or metrica == "":
                    pass
                elif "Máximo" in metrica or "Pesimista" in metrica:
                    ws_risk.cell(row=row, column=2).font = Font(color="E74C3C", bold=True)
                elif "Mínimo" in metrica or "Optimista" in metrica:
                    ws_risk.cell(row=row, column=2).font = Font(color="27AE60", bold=True)
                row += 1
        
        # ═══════════════════════════════════════════════════════════════════════════
        # SECCIÓN 3: COMPARACIÓN DE ENFOQUES
        # ═══════════════════════════════════════════════════════════════════════════
        row += 2
        ws_risk.cell(row=row, column=1, value="═══ 3. COMPARACIÓN DE ENFOQUES DE DECISIÓN ═══").font = Font(bold=True, size=12, color="9B59B6")
        row += 2
        
        # Obtener datos de comparación
        makespan_static = modelo.makespan if hasattr(modelo, 'makespan') else 0
        costo_static = modelo.costo_total if hasattr(modelo, 'costo_total') else 0
        _rcert = (self.solucion_piir or {}).get('r_certificado') if isinstance(getattr(self, 'solucion_piir', None), dict) else None
        if _rcert:   # v2026-10-15: comparar con el P_II^R CERTIFICADO (mismo objetivo Ec. 2.21 que el ARO)
            makespan_static = _rcert.get('makespan', makespan_static)
            costo_static = _rcert.get('costo_total', costo_static)
        
        aro_ms_nom = 0
        aro_ms_peor = 0
        aro_costo = 0
        if 'aro' in self.solucion_piir and self.solucion_piir['aro']:
            aro = self.solucion_piir['aro']
            aro_ms_nom = aro.get('makespan_nominal', 0)
            aro_ms_peor = aro.get('makespan_peor_caso', 0)
            aro_costo = aro.get('costo_total', 0)
        
        headers_comp = ['Enfoque', 'Makespan', 'Costo Total', 'Característica']
        for col, h in enumerate(headers_comp, 1):
            cell = ws_risk.cell(row=row, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="8E44AD", end_color="8E44AD", fill_type="solid")
        row += 1
        
        comparaciones = [
            ("Static RO (Soyster)", f"{int(makespan_static)} ut", f"${costo_static:,.2f}", "Peor caso absoluto, muy conservador"),
            ("ARO Nominal", f"{int(aro_ms_nom)} ut", "-", "Sin incertidumbre"),
            ("ARO Peor Caso", f"{int(aro_ms_peor)} ut", f"${aro_costo:,.2f}", "Envolvente de escenarios (Ec. 4.58)"),
        ]
        
        for enf, ms, costo, carac in comparaciones:
            ws_risk.cell(row=row, column=1, value=enf)
            ws_risk.cell(row=row, column=2, value=ms)
            ws_risk.cell(row=row, column=3, value=costo)
            ws_risk.cell(row=row, column=4, value=carac)
            row += 1
        
        # ═══════════════════════════════════════════════════════════════════════════
        # SECCIÓN 4: RECOMENDACIONES
        # ═══════════════════════════════════════════════════════════════════════════
        row += 2
        ws_risk.cell(row=row, column=1, value="═══ 4. RECOMENDACIONES DE DECISIÓN ═══").font = Font(bold=True, size=12, color="F39C12")
        row += 2
        
        # Calcular diferencias y recomendaciones
        if aro_costo > 0 and costo_static > 0:
            ahorro_aro = costo_static - aro_costo
            ahorro_pct = (ahorro_aro / costo_static) * 100 if costo_static > 0 else 0
            
            if ahorro_pct > 5:
                recom = "✅ ARO RECOMENDADO"
                recom_color = "27AE60"
                recom_texto = f"ARO ofrece {ahorro_pct:.1f}% de ahorro con protección adaptativa"
            elif ahorro_pct < -5:
                recom = "✅ STATIC RO RECOMENDADO"
                recom_color = "2980B9"
                recom_texto = f"Static RO es más económico en este caso ({-ahorro_pct:.1f}% menos)"
            else:
                recom = "⚖️ ENFOQUES COMPARABLES"
                recom_color = "F39C12"
                recom_texto = f"Diferencia < 5%: elegir según perfil de riesgo"
            
            ws_risk.cell(row=row, column=1, value=recom).font = Font(bold=True, size=14, color=recom_color)
            row += 1
            ws_risk.cell(row=row, column=1, value=recom_texto)
            row += 2
            
            # Criterios de decisión
            criterios = [
                ("Si prioriza SEGURIDAD máxima:", "Static RO (protección contra peor caso absoluto)"),
                ("Si prioriza EFICIENCIA con protección:", "ARO (protección adaptativa, menor costo)"),
                ("Si prioriza COSTO mínimo:", "Evaluar escenario optimista (pero alto riesgo)"),
            ]
            
            for criterio, accion in criterios:
                ws_risk.cell(row=row, column=1, value=criterio).font = Font(bold=True)
                ws_risk.cell(row=row, column=2, value=accion)
                ws_risk.merge_cells(start_row=row, start_column=2, end_row=row, end_column=4)
                row += 1
        
        # ═══════════════════════════════════════════════════════════════════════════
        # SECCIÓN 5: PARÁMETROS DE INCERTIDUMBRE
        # ═══════════════════════════════════════════════════════════════════════════
        row += 2
        ws_risk.cell(row=row, column=1, value="═══ 5. PARÁMETROS DE INCERTIDUMBRE UTILIZADOS ═══").font = Font(bold=True, size=12, color="3498DB")
        row += 2
        
        rho_dur = modelo.params_robustos.get('rho_duracion', 0.25) if hasattr(modelo, 'params_robustos') else 0.25
        sigma = 0.15
        Gamma = 2.0
        if 'aro' in self.solucion_piir and self.solucion_piir['aro']:
            aro = self.solucion_piir['aro']
            sigma = aro.get('sigma_relativo', 0.15)
            Gamma = aro.get('Gamma', 2.0)
        
        params_incert = [
            ("PII^R - ρ_τ (radio temporal)", f"{rho_dur*100:.0f}%", "Margen de seguridad para tiempos de viaje"),
            ("ARO - σ (desviación relativa)", f"{sigma*100:.0f}%", "Desviación máxima de distancias por ruta"),
            ("ARO - conjunto", "Envolvente de escenarios", "Restricción de duración por escenario (Ec. 4.59); Γ no interviene"),
        ]
        
        headers_par = ['Parámetro', 'Valor', 'Interpretación']
        for col, h in enumerate(headers_par, 1):
            cell = ws_risk.cell(row=row, column=col, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="2980B9", end_color="2980B9", fill_type="solid")
        row += 1
        
        for param, val, interp in params_incert:
            ws_risk.cell(row=row, column=1, value=param)
            ws_risk.cell(row=row, column=2, value=val)
            ws_risk.cell(row=row, column=3, value=interp)
            row += 1
        
        # Nota final
        row += 2
        ws_risk.cell(row=row, column=1, value="NOTA: Este análisis asume que los escenarios de PI^S son representativos de la incertidumbre real.").font = Font(italic=True, color="7F8C8D")
        row += 1
        ws_risk.cell(row=row, column=1, value="Para mayor precisión, considere aumentar el número de escenarios o usar datos históricos.").font = Font(italic=True, color="7F8C8D")
        
        # Ajustar anchos
        ws_risk.column_dimensions['A'].width = 35
        ws_risk.column_dimensions['B'].width = 18
        ws_risk.column_dimensions['C'].width = 18
        ws_risk.column_dimensions['D'].width = 45
        ws_risk.column_dimensions['E'].width = 15
        ws_risk.column_dimensions['F'].width = 15
        ws_risk.column_dimensions['G'].width = 15
        
        # Guardar
        wb.save(ruta)
        print(f"✅ Excel PII^R guardado en: {ruta}")


# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO ANÁLISIS IA# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# VENTANA PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

class VentanaPrincipal(wx.Frame):
    """
    Ventana principal del sistema.
    Contiene menú de acceso a todos los módulos.
    """
    
    def __init__(self):
        super().__init__(None, title=f"Sistema de Evacuación v{VERSION}",
                        size=(1000, 700))
        
        self._crear_interfaz()
        self.Centre()
    
    def _crear_interfaz(self):
        """Crea la interfaz de la ventana principal"""
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Banner de bienvenida
        banner = wx.Panel(panel)
        banner.SetBackgroundColour(COLOR_PRIMARIO)
        sizer_banner = wx.BoxSizer(wx.VERTICAL)
        
        titulo = wx.StaticText(banner, label="🚨 SISTEMA DE PLANIFICACIÓN DE EVACUACIÓN")
        font_titulo = wx.Font(18, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        titulo.SetFont(font_titulo)
        titulo.SetForegroundColour(wx.WHITE)
        
        subtitulo = wx.StaticText(banner, label=f"Versión {VERSION} - Metamodelo Jerárquico bajo Incertidumbre")
        font_subtitulo = wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_ITALIC, wx.FONTWEIGHT_NORMAL)
        subtitulo.SetFont(font_subtitulo)
        subtitulo.SetForegroundColour(wx.Colour(200, 230, 255))
        
        sizer_banner.Add(titulo, 0, wx.ALL | wx.ALIGN_CENTER, 10)
        sizer_banner.Add(subtitulo, 0, wx.ALL | wx.ALIGN_CENTER, 5)
        banner.SetSizer(sizer_banner)
        
        sizer.Add(banner, 0, wx.EXPAND)
        
        # Panel de módulos - FLUJOS SEPARADOS: PI^D→PII^D y PI^S→PII^R
        panel_modulos = wx.Panel(panel)
        panel_modulos.SetBackgroundColour(COLOR_FONDO)
        sizer_modulos = wx.GridSizer(2, 3, 20, 20)
        
        # === FLUJO DETERMINISTA ===
        # Botón Módulo I
        btn_modulo1 = wx.Button(panel_modulos, label="📊 MÓDULO I\nDeterminista (PI^D)",
                               size=(200, 100))
        btn_modulo1.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        btn_modulo1.SetBackgroundColour(COLOR_SECUNDARIO)
        btn_modulo1.SetForegroundColour(wx.WHITE)
        btn_modulo1.Bind(wx.EVT_BUTTON, self.on_abrir_modulo_determinista)
        
        # Botón Módulo II - PII^D
        btn_modulo2 = wx.Button(panel_modulos, label="🚗 MÓDULO II\nFlota (PII^D)",
                               size=(200, 100))
        btn_modulo2.SetBackgroundColour(COLOR_SECUNDARIO)
        btn_modulo2.SetForegroundColour(wx.WHITE)
        btn_modulo2.Bind(wx.EVT_BUTTON, self.on_abrir_modulo_flota)
        
        # === FLUJO ESTOCÁSTICO ===
        # Botón Módulo III - PI^S
        btn_modulo3 = wx.Button(panel_modulos, label="🎲 MÓDULO III\nEstocástico (PI^S)",
                               size=(200, 100))
        btn_modulo3.SetBackgroundColour(COLOR_ADVERTENCIA)
        btn_modulo3.SetForegroundColour(wx.WHITE)
        btn_modulo3.Bind(wx.EVT_BUTTON, self.on_abrir_modulo_estocastico)
        
        # Botón Módulo IV - PII^R
        btn_modulo4 = wx.Button(panel_modulos, label="🛡️ MÓDULO IV\nRobusto (PII^R)",
                               size=(200, 100))
        btn_modulo4.SetBackgroundColour(wx.Colour(155, 89, 182))
        btn_modulo4.SetForegroundColour(wx.WHITE)
        btn_modulo4.Bind(wx.EVT_BUTTON, self.on_abrir_modulo_robusto)
        
        # === UTILIDADES ===
        # Botón de limpieza
        btn_limpiar = wx.Button(panel_modulos, label="🗑️ LIMPIAR\nTodas las variables",
                               size=(200, 100))
        btn_limpiar.SetBackgroundColour(wx.Colour(231, 76, 60))
        btn_limpiar.SetForegroundColour(wx.WHITE)
        btn_limpiar.Bind(wx.EVT_BUTTON, self.on_limpiar_todo)
        
        # Espacio vacío o estado
        btn_estado = wx.Button(panel_modulos, label="📋 ESTADO\nVer soluciones",
                              size=(200, 100))
        btn_estado.SetBackgroundColour(wx.Colour(149, 165, 166))
        btn_estado.SetForegroundColour(wx.WHITE)
        btn_estado.Bind(wx.EVT_BUTTON, self.on_ver_estado)
        
        sizer_modulos.Add(btn_modulo1, 0, wx.EXPAND)
        sizer_modulos.Add(btn_modulo2, 0, wx.EXPAND)
        sizer_modulos.Add(btn_limpiar, 0, wx.EXPAND)
        sizer_modulos.Add(btn_modulo3, 0, wx.EXPAND)
        sizer_modulos.Add(btn_modulo4, 0, wx.EXPAND)
        sizer_modulos.Add(btn_estado, 0, wx.EXPAND)
        
        panel_modulos.SetSizer(sizer_modulos)
        sizer.Add(panel_modulos, 1, wx.ALL | wx.ALIGN_CENTER, 30)
        
        # Barra de estado
        self.CreateStatusBar()
        self.SetStatusText("Listo")
        
        # Menú
        self._crear_menu()
        
        panel.SetSizer(sizer)
    
    def _crear_menu(self):
        """Crea la barra de menú"""
        menubar = wx.MenuBar()
        
        # Menú Archivo
        menu_archivo = wx.Menu()
        item_abrir = menu_archivo.Append(wx.ID_OPEN, "&Abrir Caso...\tCtrl+O")
        item_guardar = menu_archivo.Append(wx.ID_SAVE, "&Guardar Caso\tCtrl+S")
        menu_archivo.AppendSeparator()
        item_salir = menu_archivo.Append(wx.ID_EXIT, "&Salir\tCtrl+Q")
        
        self.Bind(wx.EVT_MENU, self.on_salir, item_salir)
        
        # Menú Módulos
        menu_modulos = wx.Menu()
        item_mod1 = menu_modulos.Append(wx.ID_ANY, "Módulo &I: Determinista (PI^D)")
        item_mod2 = menu_modulos.Append(wx.ID_ANY, "Módulo &II: Flota (PII^D)")
        menu_modulos.AppendSeparator()
        item_mod3 = menu_modulos.Append(wx.ID_ANY, "Módulo I&II: Estocástico (PI^S)")
        item_mod4 = menu_modulos.Append(wx.ID_ANY, "Módulo I&V: Robusto (PII^R)")
        menu_modulos.AppendSeparator()
        item_limpiar = menu_modulos.Append(wx.ID_ANY, "&Limpiar todo\tCtrl+L")
        item_estado = menu_modulos.Append(wx.ID_ANY, "&Ver estado\tCtrl+E")
        
        self.Bind(wx.EVT_MENU, self.on_abrir_modulo_determinista, item_mod1)
        self.Bind(wx.EVT_MENU, self.on_abrir_modulo_flota, item_mod2)
        self.Bind(wx.EVT_MENU, self.on_abrir_modulo_estocastico, item_mod3)
        self.Bind(wx.EVT_MENU, self.on_abrir_modulo_robusto, item_mod4)
        self.Bind(wx.EVT_MENU, self.on_limpiar_todo, item_limpiar)
        self.Bind(wx.EVT_MENU, self.on_ver_estado, item_estado)
        
        # Menú Ayuda
        menu_ayuda = wx.Menu()
        item_acerca = menu_ayuda.Append(wx.ID_ABOUT, "&Acerca de...")
        
        self.Bind(wx.EVT_MENU, self.on_acerca_de, item_acerca)
        
        menubar.Append(menu_archivo, "&Archivo")
        menubar.Append(menu_modulos, "&Módulos")
        menubar.Append(menu_ayuda, "A&yuda")
        
        self.SetMenuBar(menubar)
    
    def on_abrir_modulo_determinista(self, event):
        """Abre el módulo determinista (PI^D → PII^D)"""
        dialogo = DialogoModuloDeterminista(self)
        dialogo.ShowModal()
        dialogo.Destroy()
    
    def on_abrir_modulo_flota(self, event):
        """Abre el módulo de flota (PII^D) directamente"""
        # ✅ Sin validación - el módulo puede abrirse siempre
        # Si no hay datos de PI^D, mostrará valores por defecto
        try:
            solucion_pid = getattr(self, 'solucion_pid', {})
            datos_pid = getattr(self, 'datos_pid', {})
            
            if not solucion_pid:
                # Crear estructura mínima para que el diálogo funcione
                solucion_pid = {'rutas': {}, 'objetivo': 0, 'personas_evacuadas': 0}
            if not datos_pid:
                datos_pid = {'nodos_salida': [], 'familias': {}}
            
            dlg = DialogoModuloPIID(self, solucion_pid, datos_pid)
            dlg.ShowModal()
            dlg.Destroy()
        except Exception as e:
            import traceback
            wx.MessageBox(f"Error al abrir PII^D:\n{e}", "Error", wx.OK | wx.ICON_ERROR)
    
    def on_abrir_modulo_estocastico(self, event):
        """Abre el módulo estocástico (PI^S) - FLUJO INDEPENDIENTE"""
        # PI^S puede funcionar independientemente
        try:
            solucion_piid = getattr(self, 'solucion_piid', {})
            datos_piid = getattr(self, 'datos_piid', {})
            
            datos_piid_completos = {
                'solucion_piid': solucion_piid,
                'datos_pid': getattr(self, 'datos_pid', {}),
                'datos_piid': datos_piid
            }
            
            dialogo = DialogoModuloPIS(self, solucion_piid, datos_piid_completos)
            dialogo.ShowModal()
            dialogo.Destroy()
                
        except Exception as e:
            import traceback
            wx.MessageBox(f"Error al abrir PI^S:\n{traceback.format_exc()}", "Error", wx.OK | wx.ICON_ERROR)
    
    def on_abrir_modulo_robusto(self, event):
        """Abre el módulo robusto (PII^R) directamente"""
        # ✅ Sin validación - el módulo puede abrirse siempre
        # Si no hay datos de PI^S, mostrará valores por defecto
        try:
            solucion_pis = getattr(self, 'solucion_pis', {})
            modelo_pis = getattr(self, 'modelo_pis', None)
            
            if not solucion_pis:
                # Crear estructura mínima
                solucion_pis = {}
            
            dialogo = DialogoModuloPIIR(self, solucion_pis, modelo_pis)
            dialogo.ShowModal()
            dialogo.Destroy()
        except Exception as e:
            import traceback
            wx.MessageBox(f"Error al abrir PII^R:\n{e}", "Error", wx.OK | wx.ICON_ERROR)
    
    def on_limpiar_todo(self, event):
        """Limpia todas las variables del sistema"""
        respuesta = wx.MessageBox(
            "¿Está seguro de limpiar todas las soluciones?\n\n"
            "Esto eliminará:\n"
            "• Solución PI^D\n"
            "• Solución PII^D\n"
            "• Solución PI^S\n"
            "• Solución PII^R",
            "Confirmar limpieza",
            wx.YES_NO | wx.ICON_QUESTION
        )
        
        if respuesta == wx.YES:
            # Limpiar todas las variables
            for attr in ['solucion_pid', 'datos_pid', 'solucion_piid', 'datos_piid',
                        'solucion_pis', 'modelo_pis', 'solucion_piir']:
                if hasattr(self, attr):
                    delattr(self, attr)
            
            self.SetStatusText("✅ Variables limpiadas")
            wx.MessageBox("Todas las soluciones han sido limpiadas.", "Limpieza completada", wx.OK | wx.ICON_INFORMATION)
    
    def on_ver_estado(self, event):
        """Muestra el estado actual de las soluciones"""
        estado = "═" * 50 + "\n"
        estado += "📊 ESTADO DEL SISTEMA\n"
        estado += "═" * 50 + "\n\n"
        
        # Verificar PI^D
        if hasattr(self, 'solucion_pid') and self.solucion_pid:
            estado += "✅ PI^D: RESUELTO\n"
            estado += f"   Rutas: {len(self.solucion_pid.get('rutas', {}))}\n"
        else:
            estado += "❌ PI^D: No resuelto\n"
        
        # Verificar PII^D  
        if hasattr(self, 'solucion_piid') and self.solucion_piid:
            estado += "✅ PII^D: RESUELTO\n"
            estado += f"   Makespan: {self.solucion_piid.get('makespan', 'N/A')}\n"
        else:
            estado += "❌ PII^D: No resuelto\n"
        
        # Verificar PI^S
        if hasattr(self, 'solucion_pis') and self.solucion_pis:
            estado += "✅ PI^S: RESUELTO\n"
            estado += f"   Costo: ${self.solucion_pis.get('costo_total', 0):.2f}\n"
        else:
            estado += "❌ PI^S: No resuelto\n"
        
        # Verificar PII^R
        if hasattr(self, 'solucion_piir') and self.solucion_piir:
            estado += "✅ PII^R: RESUELTO\n"
            estado += f"   Makespan: {self.solucion_piir.get('makespan', 'N/A')}\n"
        else:
            estado += "❌ PII^R: No resuelto\n"
        
        wx.MessageBox(estado, "Estado del Sistema", wx.OK | wx.ICON_INFORMATION)
    
    def on_acerca_de(self, event):
        """Muestra información del sistema"""
        info = wx.adv.AboutDialogInfo()
        info.SetName("Sistema de Evacuación")
        info.SetVersion(VERSION)
        info.SetDescription(
            "Sistema integrado para planificación de evacuación\n"
            "basado en metamodelos jerárquicos bajo incertidumbre.\n\n"
            "Arquitectura modular:\n"
            "• Módulo I: Planificación Determinista (PI^D)\n"
            "• Módulo II: Asignación de Flota (PII^D)\n"
            "• Módulo III: Optimización Estocástica (PI^S)\n"
            "• Módulo IV: Flota Robusta (PII^R)\n\n"
            "Flujos independientes:\n"
            "• Determinista: PI^D → PII^D\n"
            "• Estocástico: PI^S → PII^R"
        )
        info.SetWebSite("https://upec.edu.ec")
        info.AddDeveloper("Asere - UPEC")
        
        wx.adv.AboutBox(info)
    
    def on_salir(self, event):
        """Cierra la aplicación"""
        self.Close(True)


# ═══════════════════════════════════════════════════════════════════════════
# APLICACIÓN
# ═══════════════════════════════════════════════════════════════════════════

class App(wx.App):
    """Aplicación principal"""
    
    def OnInit(self):
        # ─── PARCHE: Suprimir aserciones C++ no-fatales de wxPython ───
        # Evita el error "wxEventLoopBase::Exit() Use ScheduleExit() on not
        # running loop" cuando se invoca wx.MessageBox dentro de Spyder
        # mientras un event loop secundario está siendo cerrado.
        # No afecta la funcionalidad — solo silencia las assertions de debug.
        try:
            wx.DisableAsserts()
        except Exception:
            pass
        # ─── FIN PARCHE ───
        self.ventana_principal = VentanaPrincipal()
        self.ventana_principal.Show()
        return True


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # Verificar dependencias críticas
    dependencias_faltantes = []
    
    if not GEOPY_AVAILABLE:
        dependencias_faltantes.append("geopy")
    if not FOLIUM_AVAILABLE:
        dependencias_faltantes.append("folium")
    if not ORTOOLS_AVAILABLE:
        dependencias_faltantes.append("ortools")
    if not EXCEL_AVAILABLE:
        dependencias_faltantes.append("openpyxl")
    if not PDF_AVAILABLE:
        dependencias_faltantes.append("reportlab")
    
    if dependencias_faltantes:
        print("\n⚠️  ADVERTENCIA: Dependencias opcionales faltantes:")
        for dep in dependencias_faltantes:
            print(f"   • {dep}")
        print("\nPara instalar todas las dependencias:")
        print(f"   pip install {' '.join(dependencias_faltantes)}")
        print("\nLa aplicación funcionará con funcionalidad limitada.\n")
    
    # Iniciar aplicación
    # ─── PARCHE: detectar app de wx existente (Spyder u otro IDE) ───
    # Si ya hay un wx.App vivo (caso típico de Spyder con %runfile), no crear
    # uno nuevo: solo abrir VentanaPrincipal en el loop existente. Esto evita
    # conflictos de event loops y el assertion "IsRunning() failed" al cerrar.
    existing_app = wx.GetApp()
    if existing_app is None:
        app = App()
        app.MainLoop()
    else:
        try:
            wx.DisableAsserts()
        except Exception:
            pass
        ventana = VentanaPrincipal()
        ventana.Show()
        # No llamar a MainLoop — Spyder ya tiene uno corriendo
    # ─── FIN PARCHE ───

# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO II: SCHEDULING VEHICULAR (PII^D)
# ═══════════════════════════════════════════════════════════════════════════