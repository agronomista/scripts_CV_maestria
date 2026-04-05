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
}

CATEGORIES = [
    {"id": 1, "name": "hoja ancha", "supercategory": "weed"},
    {"id": 2, "name": "poaceae", "supercategory": "weed"},
    {"id": 3, "name": "cyperaceae", "supercategory": "weed"},
]


# =========================
# FUNCIONES AUXILIARES
# =========================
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
            # máscara plana 2D
            mask = mask.reshape((h, w))

        elif mask.size == expected_hw4:
            # máscara plana RGBA
            mask = mask.reshape((h, w, 4))

        else:
            raise ValueError(
                f"Tamaño inesperado del arreglo RLE: {mask.size}. "
                f"Se esperaba {expected_hw} o {expected_hw4} para imagen {w}x{h}."
            )

    if mask.ndim == 3:
        # Si viene con canales, intentamos usar alpha.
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
            "version": "1.0",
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
        annotations = task.get("annotations", [])
        if not annotations:
            continue

        # Tomar la última anotación válida
        ann = None
        for candidate in reversed(annotations):
            if not candidate.get("was_cancelled", False):
                ann = candidate
                break

        if ann is None:
            continue

        results = ann.get("result", [])
        if not results:
            continue

        first_result = results[0]
        width = int(first_result["original_width"])
        height = int(first_result["original_height"])
        file_name = get_image_filename(task)

        coco["images"].append({
            "id": image_id,
            "file_name": file_name,
            "width": width,
            "height": height,
        })

        # Solo usamos brushlabels para evitar duplicados
        brush_results = [
            r for r in results
            if r.get("type") == "brushlabels"
            and "brushlabels" in r.get("value", {})
        ]

        for r in brush_results:
            labels = r["value"].get("brushlabels", [])
            if not labels:
                continue

            class_name = labels[0].strip().lower()

            if class_name not in CATEGORY_MAP:
                print(f"Clase no reconocida, se omite: {class_name}")
                continue

            mask = decode_mask_from_result(r)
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