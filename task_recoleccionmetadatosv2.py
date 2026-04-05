import os
import json
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from datetime import datetime

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

CANCELLED = object()


def ask_text(title, prompt, initial=""):
    value = simpledialog.askstring(title, prompt, initialvalue=initial)
    if value is None:
        return CANCELLED
    return value.strip()


def ask_float(title, prompt, initial=""):
    value = simpledialog.askstring(title, prompt, initialvalue=str(initial))
    if value is None:
        return CANCELLED
    value = value.strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"Valor no válido para número: {value}")


def ask_int(title, prompt, initial=""):
    value = simpledialog.askstring(title, prompt, initialvalue=str(initial))
    if value is None:
        return CANCELLED
    value = value.strip()
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Valor no válido para entero: {value}")


def ask_choice(title, prompt, options, initial=""):
    options_text = ", ".join(options)
    default_value = initial if initial else options[0]

    value = simpledialog.askstring(
        title,
        f"{prompt}\nOpciones válidas: {options_text}\n"
        f"(También puede dejarlo en blanco si no lo conoce)",
        initialvalue=default_value
    )

    if value is None:
        return CANCELLED

    value = value.strip()
    if value == "":
        return ""

    for opt in options:
        if value.lower() == opt.lower():
            return opt

    raise ValueError(f"Valor no válido: {value}\nOpciones permitidas: {options_text}")


def ask_date(title, prompt, initial=""):
    value = simpledialog.askstring(
        title,
        f"{prompt}\n(Formato: YYYY-MM-DD. Puede dejarlo en blanco si no lo conoce)",
        initialvalue=initial
    )
    if value is None:
        return CANCELLED

    value = value.strip()
    if value == "":
        return ""

    try:
        datetime.strptime(value, "%Y-%m-%d")
        return value
    except ValueError:
        raise ValueError(f"Fecha no válida: {value}. Use el formato YYYY-MM-DD")


def ask_time(title, prompt, initial=""):
    value = simpledialog.askstring(
        title,
        f"{prompt}\n(Formato: HH:MM o HH:MM:SS. Puede dejarlo en blanco si no lo conoce)",
        initialvalue=initial
    )
    if value is None:
        return CANCELLED

    value = value.strip()
    if value == "":
        return ""

    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            datetime.strptime(value, fmt)
            return value
        except ValueError:
            pass

    raise ValueError(f"Hora no válida: {value}. Use HH:MM o HH:MM:SS")


def was_cancelled(value):
    return value is CANCELLED


def main():
    root = tk.Tk()
    root.withdraw()

    try:
        messagebox.showinfo("Paso 1", "Seleccione la carpeta donde están las imágenes")
        images_dir = filedialog.askdirectory(title="Seleccione la carpeta de imágenes")
        if not images_dir:
            return

        image_files = sorted([
            f for f in os.listdir(images_dir)
            if os.path.isfile(os.path.join(images_dir, f)) and f.lower().endswith(VALID_EXTENSIONS)
        ])

        if not image_files:
            messagebox.showerror("Error", "No se encontraron imágenes en la carpeta seleccionada.")
            return

        messagebox.showinfo("Paso 2", "Seleccione dónde guardar el tasks.json")
        output_file = filedialog.asksaveasfilename(
            title="Guardar tasks.json como...",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile="tasks.json"
        )
        if not output_file:
            return

        relative_dataset_path = ask_text(
            "Ruta relativa",
            "Ruta relativa dentro de DOCUMENT_ROOT\nEjemplo: dataset2",
            "dataset2"
        )
        if was_cancelled(relative_dataset_path):
            return
        if relative_dataset_path == "":
            messagebox.showerror("Error", "Debe indicar la ruta relativa, por ejemplo: dataset2")
            return

        # -------------------------
        # IDENTIFICACIÓN
        # -------------------------
        fecha_iso = ask_date(
            "Identificación - fecha_iso",
            "fecha_iso:",
            datetime.now().strftime("%Y-%m-%d")
        )
        if was_cancelled(fecha_iso):
            return

        hora_captura = ask_time(
            "Identificación - hora_captura",
            "hora_captura:",
            datetime.now().strftime("%H:%M")
        )
        if was_cancelled(hora_captura):
            return

        operador = ask_text("Identificación - operador", "operador:", "")
        if was_cancelled(operador):
            return

        nombre_finca = ask_text("Identificación - nombre_finca", "nombre_finca:", "")
        if was_cancelled(nombre_finca):
            return

        parcela_tramo_id = ask_text(
            "Identificación - parcela_tramo_id",
            "parcela_tramo_id:",
            "P01"
        )
        if was_cancelled(parcela_tramo_id):
            return

        # -------------------------
        # UBICACIÓN
        # -------------------------
        latitud = ask_float("Ubicación - latitud", "latitud:", "")
        if was_cancelled(latitud):
            return

        longitud = ask_float("Ubicación - longitud", "longitud:", "")
        if was_cancelled(longitud):
            return

        provincia = ask_text("Ubicación - provincia", "provincia:", "Alajuela")
        if was_cancelled(provincia):
            return

        canton = ask_text("Ubicación - canton", "canton:", "")
        if was_cancelled(canton):
            return

        pais = ask_text("Ubicación - pais", "pais:", "Costa Rica")
        if was_cancelled(pais):
            return

        altitud_msnm = ask_float("Ubicación - altitud_msnm", "altitud_msnm:", "")
        if was_cancelled(altitud_msnm):
            return

        # -------------------------
        # CAPTURA DE IMAGEN
        # -------------------------
        marca_camara = ask_text("Captura - marca_camara", "marca_camara:", "")
        if was_cancelled(marca_camara):
            return

        lente_camara = ask_text("Captura - lente_camara", "lente_camara:", "")
        if was_cancelled(lente_camara):
            return

        longitud_focal_mm = ask_float(
            "Captura - longitud_focal_mm",
            "longitud_focal_mm:",
            ""
        )
        if was_cancelled(longitud_focal_mm):
            return

        campo_vision_grados = ask_float(
            "Captura - campo_vision_grados",
            "campo_vision_grados:",
            ""
        )
        if was_cancelled(campo_vision_grados):
            return

        altura_captura_m = ask_float(
            "Captura - altura_captura_m",
            "altura_captura_m:",
            "1.5"
        )
        if was_cancelled(altura_captura_m):
            return

        resolucion_ancho_px = ask_int(
            "Captura - resolucion_ancho_px",
            "resolucion_ancho_px:",
            ""
        )
        if was_cancelled(resolucion_ancho_px):
            return

        resolucion_alto_px = ask_int(
            "Captura - resolucion_alto_px",
            "resolucion_alto_px:",
            ""
        )
        if was_cancelled(resolucion_alto_px):
            return

        resolucion_sensor_mp = ask_float(
            "Captura - resolucion_sensor_mp",
            "resolucion_sensor_mp:",
            ""
        )
        if was_cancelled(resolucion_sensor_mp):
            return

        velocidad_captura_m_s = ask_float(
            "Captura - velocidad_captura_m_s",
            "velocidad_captura_m_s:",
            ""
        )
        if was_cancelled(velocidad_captura_m_s):
            return

        angulo_captura_grados = ask_float(
            "Captura - angulo_captura_grados",
            "angulo_captura_grados:",
            ""
        )
        if was_cancelled(angulo_captura_grados):
            return

        luz = ask_choice(
            "Captura - luz",
            "luz:",
            ["artificial", "natural"],
            "natural"
        )
        if was_cancelled(luz):
            return

        bandas = ask_choice(
            "Captura - bandas",
            "bandas:",
            ["RGB", "NIR-Multiespectral"],
            "RGB"
        )
        if was_cancelled(bandas):
            return

        # -------------------------
        # AGRONÓMICO
        # -------------------------
        cultivo = ask_text("Agronómico - cultivo", "cultivo:", "cafe")
        if was_cancelled(cultivo):
            return

        nombre_cientifico = ask_text(
            "Agronómico - nombre_cientifico",
            "nombre_cientifico:",
            "Coffea arabica"
        )
        if was_cancelled(nombre_cientifico):
            return

        bbch = ask_text("Agronómico - bbch", "bbch:", "19")
        if was_cancelled(bbch):
            return

        condiciones_atmosfericas = ask_choice(
            "Agronómico - condiciones_atmosfericas",
            "condiciones_atmosfericas:",
            ["soleado", "nublado", "parcialmente nublado", "lluvioso"],
            "parcialmente nublado"
        )
        if was_cancelled(condiciones_atmosfericas):
            return

        cobertura_superficial = ask_choice(
            "Agronómico - cobertura_superficial",
            "cobertura_superficial:",
            ["suelo desnudo", "hojarasca", "cobertura viva", "cobertura nativa", "malezas"],
            "hojarasca"
        )
        if was_cancelled(cobertura_superficial):
            return

        color_suelo = ask_choice(
            "Agronómico - color_suelo",
            "color_suelo:",
            [
                "Pardo rojizo a rojizo",
                "Negro a pardo oscuro",
                "Amarillento a pardo amarillento"
            ],
            "Negro a pardo oscuro"
        )
        if was_cancelled(color_suelo):
            return

        notas = ask_text("Agronómico - notas", "notas:", "Imagen de prueba")
        if was_cancelled(notas):
            return

        tasks = []

        for img_name in image_files:
            rel_path = f"{relative_dataset_path}/{img_name}".replace("\\", "/")

            task = {
                "data": {
                    "image": f"/data/local-files/?d={rel_path}",
                    "image_name": img_name,
                    "fecha_iso": fecha_iso,
                    "hora_captura": hora_captura,
                    "operador": operador,
                    "nombre_finca": nombre_finca,
                    "parcela_tramo_id": parcela_tramo_id,
                    "cultivo": cultivo,
                    "nombre_cientifico": nombre_cientifico,
                    "bbch": bbch,
                    "latitud": latitud,
                    "longitud": longitud,
                    "provincia": provincia,
                    "canton": canton,
                    "pais": pais,
                    "condiciones_atmosfericas": condiciones_atmosfericas,
                    "cobertura_superficial": cobertura_superficial,
                    "color_suelo": color_suelo,
                    "altitud_msnm": altitud_msnm,
                    "marca_camara": marca_camara,
                    "lente_camara": lente_camara,
                    "longitud_focal_mm": longitud_focal_mm,
                    "campo_vision_grados": campo_vision_grados,
                    "altura_captura_m": altura_captura_m,
                    "resolucion_ancho_px": resolucion_ancho_px,
                    "resolucion_alto_px": resolucion_alto_px,
                    "resolucion_sensor_mp": resolucion_sensor_mp,
                    "velocidad_captura_m_s": velocidad_captura_m_s,
                    "angulo_captura_grados": angulo_captura_grados,
                    "luz": luz,
                    "bandas": bandas,
                    "notas": notas
                }
            }

            tasks.append(task)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False, indent=2)

        messagebox.showinfo(
            "Listo",
            f"Se creó el archivo:\n{output_file}\n\nTotal de imágenes: {len(tasks)}"
        )

    except ValueError as e:
        messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    main()