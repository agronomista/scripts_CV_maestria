import json
import os
from urllib.parse import unquote
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from label_studio_converter.brush import decode_rle


# =========================
# CONFIGURACIÓN DE CLASES
# =========================
CATEGORY_MAP = {
    "hoja ancha": 1,
    "poaceae": 2,
    "cyperaceae": 3,
    "commelinaceae": 4,
}

CATEGORIES = [
    {"id": 1, "name": "hoja ancha", "supercategory": "weed"},
    {"id": 2, "name": "poaceae", "supercategory": "weed"},
    {"id": 3, "name": "cyperaceae", "supercategory": "weed"},
    {"id": 4, "name": "commelinaceae", "supercategory": "weed"},
]


# =========================
# FUNCIONES AUXILIARES
# =========================
def normalize_class_name(name: str) -> str:
    """
    Normaliza nombres de clase para hacer matching robusto.
    """
    if not isinstance(name, str):
        return ""

    name = name.strip().lower()

    aliases = {
        "hoja ancha": "hoja ancha",
        "hojas anchas": "hoja ancha",
        "poaceae": "poaceae",
        "cyperaceae": "cyperaceae",
        "commelinaceae": "commelinaceae",
        "comelinaceae": "commelinaceae",  # por si viene con typo
    }

    return aliases.get(name, name)


def get_image_filename(task: dict) -> str:
    """
    Obtiene el nombre de la imagen.
    Primero intenta con image_name.
    Si no existe, lo extrae desde data.image.
    """
    data = task.get("data", {})

    if data.get("image_name"):
        return data["image_name"]

    image_ref = data.get("image", "")
    if "?d=" in image_ref:
        rel_path = image_ref.split("?d=")[-1]
    else:
        rel_path = image_ref

    rel_path = unquote(rel_path)
    return os.path.basename(rel_path)


def get_valid_annotation(task: dict):
    """
    Toma la última anotación válida (no cancelada).
    """
    annotations = task.get("annotations", [])
    if not annotations:
        return None

    for candidate in reversed(annotations):
        if not candidate.get("was_cancelled", False):
            return candidate

    return None


def get_brush_results(results: list):
    """
    Extrae solo resultados tipo brushlabels con brushlabels presentes.
    Ignora taxonomy, textarea, keypoints, bbox, etc.
    """
    return [
        r for r in results
        if r.get("type") == "brushlabels"
        and isinstance(r.get("value"), dict)
        and "brushlabels" in r.get("value", {})
        and "rle" in r.get("value", {})
    ]


def get_dimensions_from_brush_results(brush_results: list):
    """
    Obtiene ancho y alto desde el primer brush result válido.
    """
    for r in brush_results:
        if "original_width" in r and "original_height" in r:
            return int(r["original_width"]), int(r["original_height"])
    return None, None


def decode_mask_from_result(result: dict) -> np.ndarray:
    """
    Decodifica el RLE de Label Studio a una máscara binaria 2D.
    Maneja estos casos:
    - vector plano h*w
    - vector plano h*w*4
    - arreglo h,w
    - arreglo h,w,4
    """
    value = result["value"]
    rle = value["rle"]
    h = int(result["original_height"])
    w = int(result["original_width"])

    mask = decode_rle(rle)
    mask = np.asarray(mask)

    expected_hw = h * w
    expected_hw4 = h * w * 4

    if mask.ndim == 1:
        if mask.size == expected_hw:
            mask = mask.reshape((h, w))
        elif mask.size == expected_hw4:
            mask = mask.reshape((h, w, 4))
        else:
            raise ValueError(
                f"Tamaño inesperado del arreglo RLE: {mask.size}. "
                f"Se esperaba {expected_hw} o {expected_hw4} para imagen {w}x{h}."
            )

    if mask.ndim == 3:
        if mask.shape[2] == 4:
            alpha = mask[:, :, 3]
            rgb_any = mask[:, :, :3].max(axis=2)
            mask = np.where(alpha > 0, alpha, rgb_any)
        elif mask.shape[2] == 3:
            mask = mask.max(axis=2)
        elif mask.shape[2] == 1:
            mask = mask[:, :, 0]
        else:
            raise ValueError(f"Número de canales no soportado: {mask.shape}")

    if mask.ndim != 2:
        raise ValueError(f"No se pudo convertir la máscara a 2D. Forma final: {mask.shape}")

    mask = (mask > 0).astype(np.uint8)
    return mask


def mask_to_polygons(mask: np.ndarray):
    """
    Convierte una máscara binaria a polígonos COCO.
    Devuelve:
      - lista de segmentaciones
      - área total
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    segmentations = []
    total_area = 0.0

    for contour in contours:
        if len(contour) < 3:
            continue

        contour = contour.squeeze(axis=1)

        if contour.ndim != 2 or contour.shape[0] < 3:
            continue

        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue

        poly = contour.flatten().astype(float).tolist()

        if len(poly) >= 6:
            segmentations.append(poly)
            total_area += area

    return segmentations, total_area


def mask_to_bbox(mask: np.ndarray):
    """
    Calcula bbox en formato COCO: [x, y, width, height]
    """
    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    return [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]


# =========================
# CONSTRUCCIÓN DEL COCO
# =========================
def build_coco(tasks: list) -> dict:
    coco = {
        "info": {
            "year": 2026,
            "version": "1.1",
            "description": "Convertido desde Label Studio JSON",
            "contributor": "Antonio + ChatGPT",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": CATEGORIES,
    }

    annotation_id = 1
    image_id = 1

    for task in tasks:
        ann = get_valid_annotation(task)
        if ann is None:
            continue

        results = ann.get("result", [])
        if not results:
            continue

        brush_results = get_brush_results(results)
        if not brush_results:
            # Si no hay máscaras, no construimos esta imagen
            continue

        width, height = get_dimensions_from_brush_results(brush_results)
        if width is None or height is None:
            print("No se encontraron dimensiones válidas en brushlabels. Se omite la tarea.")
            continue

        file_name = get_image_filename(task)

        coco["images"].append({
            "id": image_id,
            "file_name": file_name,
            "width": width,
            "height": height,
        })

        for r in brush_results:
            labels = r.get("value", {}).get("brushlabels", [])
            if not labels:
                continue

            class_name = normalize_class_name(labels[0])

            if class_name not in CATEGORY_MAP:
                print(f"Clase no reconocida, se omite: {class_name}")
                continue

            try:
                mask = decode_mask_from_result(r)
            except Exception as e:
                print(f"No se pudo decodificar la máscara en {file_name}: {e}")
                continue

            bbox = mask_to_bbox(mask)
            if bbox is None:
                continue

            segmentation, area = mask_to_polygons(mask)
            if not segmentation:
                continue

            coco["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": CATEGORY_MAP[class_name],
                "segmentation": segmentation,
                "area": float(area),
                "bbox": bbox,
                "iscrowd": 0,
            })

            annotation_id += 1

        image_id += 1

    return coco


# =========================
# VENTANAS
# =========================
def select_input_file():
    return filedialog.askopenfilename(
        title="Seleccione el JSON de Label Studio",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
    )


def select_output_file():
    return filedialog.asksaveasfilename(
        title="Guardar COCO como...",
        defaultextension=".json",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        initialfile="output_coco.json"
    )


# =========================
# MAIN
# =========================
def main():
    root = tk.Tk()
    root.withdraw()

    input_json = select_input_file()
    if not input_json:
        messagebox.showwarning("Cancelado", "No se seleccionó archivo de entrada.")
        return

    output_json = select_output_file()
    if not output_json:
        messagebox.showwarning("Cancelado", "No se seleccionó archivo de salida.")
        return

    try:
        with open(input_json, "r", encoding="utf-8") as f:
            tasks = json.load(f)

        if not isinstance(tasks, list):
            raise ValueError("El JSON debe contener una lista de tareas.")

        coco = build_coco(tasks)

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False, indent=2)

        messagebox.showinfo(
            "Proceso completado",
            f"COCO guardado en:\n{output_json}\n\n"
            f"Imágenes: {len(coco['images'])}\n"
            f"Anotaciones: {len(coco['annotations'])}"
        )

    except Exception as e:
        messagebox.showerror("Error", f"Ocurrió un error:\n{e}")


if __name__ == "__main__":
    main()