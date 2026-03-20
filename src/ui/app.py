import tkinter as tk
from tkinter import ttk, messagebox
import threading

from src.model.predictor import IrisPredictor, PredictionResult, IRIS_CLASSES
from src.utils.validators import validate_inputs, ValidationError
from src.utils.paths import MODEL_PATH, SCALER_PATH


COLORES_CLASE: dict = {
    "Iris Setosa":     "#2E7D32",
    "Iris Versicolor": "#1565C0",
    "Iris Virginica":  "#6A1B9A",
}

DESCRIPCION_CLASE: dict = {
    "Iris Setosa":     "Pétalos muy cortos y estrechos — la especie más diferenciable.",
    "Iris Versicolor": "Medidas intermedias — especie de transición.",
    "Iris Virginica":  "Pétalos largos y anchos — la especie más grande.",
}

EJEMPLOS: dict = {
    "sepal_length": "ej: 5.1",
    "sepal_width":  "ej: 3.5",
    "petal_length": "ej: 1.4",
    "petal_width":  "ej: 0.2",
}

_BG        = "#F4F6FA"
_HEADER_BG = "#1A237E"
_HEADER_FG = "#FFFFFF"
_HEADER_SUB = "#90CAF9"
_ACCENT    = "#283593"
_CLEAR     = "#546E7A"
_BAR_EMPTY = "#CFD8DC"
_STATUS_BG = "#E8EAF6"
_STATUS_FG = "#3949AB"

_F_TITLE  = ("Helvetica", 15, "bold")
_F_LABEL  = ("Helvetica", 11)
_F_RESULT = ("Helvetica", 20, "bold")
_F_SMALL  = ("Helvetica", 9)
_F_HINT   = ("Helvetica", 9, "italic")

_BAR_W = 240
_BAR_H = 16


class IrisApp(tk.Tk):

    _TITULO   = "Iris Classifier — Red Neuronal"
    _GEOMETRY = "540x700"

    def __init__(self) -> None:
        super().__init__()
        self.title(self._TITULO)
        self.geometry(self._GEOMETRY)
        self.resizable(False, False)
        self.configure(bg=_BG)

        self._predictor = IrisPredictor(MODEL_PATH, SCALER_PATH)

        self._vars: dict = {
            clave: tk.StringVar() for clave in EJEMPLOS
        }

        self._build_ui()
        self._cargar_modelo_async()

    def _build_ui(self) -> None:
        self._build_header()
        self._build_form()
        self._build_buttons()
        self._build_result_panel()
        self._build_status_bar()

    def _build_header(self) -> None:
        frame = tk.Frame(self, bg=_HEADER_BG, pady=16)
        frame.pack(fill=tk.X)
        tk.Label(
            frame, text="🌸  Iris Classifier",
            font=_F_TITLE, bg=_HEADER_BG, fg=_HEADER_FG,
        ).pack()
        tk.Label(
            frame,
            text="Modelo: Input(4) → Dense(16,ReLU) → Dropout → Dense(16,ReLU) → Softmax(3)",
            font=_F_SMALL, bg=_HEADER_BG, fg=_HEADER_SUB,
        ).pack(pady=(3, 0))

    def _build_form(self) -> None:
        marco = tk.LabelFrame(
            self, text="  Medidas de la flor (cm)  ",
            font=_F_LABEL, bg=_BG, padx=24, pady=10,
        )
        marco.pack(fill=tk.X, padx=22, pady=(14, 4))

        campos = [
            ("Largo Sépalo (cm)", "sepal_length"),
            ("Ancho Sépalo (cm)", "sepal_width"),
            ("Largo Pétalo (cm)", "petal_length"),
            ("Ancho Pétalo (cm)", "petal_width"),
        ]

        for i, (etiqueta, clave) in enumerate(campos):
            tk.Label(
                marco, text=etiqueta + ":",
                font=_F_LABEL, bg=_BG, anchor="w", width=20,
            ).grid(row=i, column=0, sticky="w", pady=7)

            entry = ttk.Entry(
                marco, textvariable=self._vars[clave],
                font=_F_LABEL, width=12,
            )
            entry.grid(row=i, column=1, sticky="w", padx=(6, 0))

            tk.Label(
                marco, text=EJEMPLOS[clave],
                font=_F_HINT, bg=_BG, fg="#90A4AE",
            ).grid(row=i, column=2, sticky="w", padx=(10, 0))

            entry.bind("<Return>", lambda _e: self._on_predict())

    def _build_buttons(self) -> None:
        frame = tk.Frame(self, bg=_BG)
        frame.pack(pady=10)

        self._btn_predict = tk.Button(
            frame,
            text="  🔍  Clasificar  ",
            font=("Helvetica", 12, "bold"),
            bg=_ACCENT, fg="white",
            activebackground="#1A237E",
            relief=tk.FLAT, cursor="hand2",
            padx=14, pady=8,
            command=self._on_predict,
        )
        self._btn_predict.pack(side=tk.LEFT, padx=8)

        tk.Button(
            frame,
            text="  ✖  Limpiar  ",
            font=("Helvetica", 12),
            bg=_CLEAR, fg="white",
            activebackground="#37474F",
            relief=tk.FLAT, cursor="hand2",
            padx=14, pady=8,
            command=self._on_clear,
        ).pack(side=tk.LEFT, padx=8)

    def _build_result_panel(self) -> None:
        panel = tk.LabelFrame(
            self, text="  Resultado  ",
            font=_F_LABEL, bg=_BG,
            padx=18, pady=12,
        )
        panel.pack(fill=tk.X, padx=22, pady=(4, 6))

        self._lbl_clase = tk.Label(
            panel, text="—",
            font=_F_RESULT, bg=_BG, fg="#424242",
        )
        self._lbl_clase.pack()

        self._lbl_desc = tk.Label(
            panel, text="",
            font=_F_HINT, bg=_BG, fg="#757575",
        )
        self._lbl_desc.pack(pady=(2, 10))

        self._barras: dict = {}
        for especie in IRIS_CLASSES:
            fila = tk.Frame(panel, bg=_BG)
            fila.pack(fill=tk.X, pady=3)

            tk.Label(
                fila, text=especie,
                font=_F_SMALL, bg=_BG, width=18, anchor="w",
            ).pack(side=tk.LEFT)

            canvas = tk.Canvas(
                fila, height=_BAR_H, width=_BAR_W,
                bg=_BAR_EMPTY, highlightthickness=0,
            )
            canvas.pack(side=tk.LEFT, padx=(4, 6))

            lbl_pct = tk.Label(
                fila, text="0.0%",
                font=_F_SMALL, bg=_BG, width=7, anchor="w",
            )
            lbl_pct.pack(side=tk.LEFT)

            self._barras[especie] = (canvas, lbl_pct)

    def _build_status_bar(self) -> None:
        self._status_var = tk.StringVar(value="⏳ Cargando modelo…")
        tk.Label(
            self,
            textvariable=self._status_var,
            font=_F_SMALL, bg=_STATUS_BG, fg=_STATUS_FG,
            anchor="w", padx=12, pady=5,
        ).pack(fill=tk.X, side=tk.BOTTOM)

    def _on_predict(self) -> None:
        try:
            sl, sw, pl, pw = validate_inputs(
                self._vars["sepal_length"].get(),
                self._vars["sepal_width"].get(),
                self._vars["petal_length"].get(),
                self._vars["petal_width"].get(),
            )
        except ValidationError as exc:
            messagebox.showerror("Dato inválido", str(exc))
            return

        self._set_status("🔄 Clasificando…")
        self._btn_predict.config(state=tk.DISABLED)

        def worker() -> None:
            try:
                resultado = self._predictor.predict(sl, sw, pl, pw)
                self.after(0, lambda: self._show_result(resultado))
            except Exception as exc:
                self.after(0, lambda: self._show_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_clear(self) -> None:
        for var in self._vars.values():
            var.set("")
        self._lbl_clase.config(text="—", fg="#424242")
        self._lbl_desc.config(text="")
        for canvas, lbl in self._barras.values():
            canvas.delete("barra")
            lbl.config(text="0.0%")
        self._set_status("✅ Listo para clasificar.")

    def _show_result(self, resultado: PredictionResult) -> None:
        color = COLORES_CLASE.get(resultado.class_name, "#424242")
        self._lbl_clase.config(text=resultado.class_name, fg=color)
        self._lbl_desc.config(
            text=DESCRIPCION_CLASE.get(resultado.class_name, "")
        )
        self._actualizar_barras(resultado)
        self._set_status(
            f"✅  Clase predicha: {resultado.class_name}  "
            f"·  Confianza: {resultado.confidence:.1%}"
        )
        self._btn_predict.config(state=tk.NORMAL)

    def _actualizar_barras(self, resultado: PredictionResult) -> None:
        for especie, (canvas, lbl) in self._barras.items():
            prob    = resultado.probabilities.get(especie, 0.0)
            relleno = int(_BAR_W * prob)
            color   = COLORES_CLASE.get(especie, "#9E9E9E")
            canvas.delete("barra")
            if relleno > 0:
                canvas.create_rectangle(
                    0, 0, relleno, _BAR_H,
                    fill=color, outline="", tags="barra",
                )
            lbl.config(text=f"{prob:.1%}")

    def _show_error(self, mensaje: str) -> None:
        messagebox.showerror("Error de predicción", mensaje)
        self._set_status("❌ Error durante la clasificación.")
        self._btn_predict.config(state=tk.NORMAL)

    def _cargar_modelo_async(self) -> None:
        def loader() -> None:
            try:
                self._predictor.load()
                self.after(
                    0,
                    lambda: self._set_status(
                        "✅ Modelo cargado correctamente · Listo para clasificar."
                    ),
                )
            except Exception as exc:
                self.after(
                    0,
                    lambda: self._set_status(
                        f"❌ Error al cargar el modelo: {exc}"
                    ),
                )
        threading.Thread(target=loader, daemon=True).start()

    def _set_status(self, texto: str) -> None:
        self._status_var.set(texto)