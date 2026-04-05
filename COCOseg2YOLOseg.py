import json
import os
import random
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from collections import defaultdict


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def polygon_area(poly):
    """
    poly: lista plana [x1,y1,x2,y2,...]
    """
    if len(poly) < 6:
        return 0.0

    pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def choose_best_segmentation(segmentation):
    """
    COCO puede traer:
    - una lista plana
    - una lista de listas
    - RLE (dict), que aquí no manejamos
    Devuelve una lista plana [x1,y1,...] o None.
    """
    if isinstance(segmentation, dict):
        return None

    if not isinstance(segmentation, list) or len(segmentation) == 0:
        return None

    # Caso 1: ya viene como lista plana
    if all(isinstance(v, (int, float)) for v in segmentation):
        return segmentation if len(segmentation) >= 6 else None

    # Caso 2: lista de polígonos
    polys = []
    for seg in segmentation:
        if isinstance(seg, list) and len(seg) >= 6:
            polys.append(seg)

    if not polys:
        return None

    # Elegimos el polígono de mayor área
    best = max(polys, key=polygon_area)
    return best


def normalize_polygon(poly, width, height):
    """
    Convierte [x1,y1,x2,y2,...] a coordenadas normalizadas YOLO.
    """
    out = []
    for i in range(0, len(poly), 2):
        x = clamp01(poly[i] / width)
        y = clamp01(poly[i + 1] / height)
        out.extend([x, y])
    return out


def build_recursive_image_index(images_root):
    """
    Índice recursivo por nombre base y por ruta relativa.
    """
    by_basename = defaultdict(list)
    by_relpath = {}

    for root, _, files in os.walk(images_root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]:
                continue

            abs_path = os.path.join(root, f)
            rel_path = os.path.relpath(abs_path, images_root).replace("\\", "/")
            by_basename[f].append(abs_path)
            by_relpath[rel_path] = abs_path

    return by_basename, by_relpath


def resolve_image_path(file_name, images_root, by_basename, by_relpath):
    """
    Intenta encontrar la imagen usando:
    1) ruta relativa exacta file_name
    2) basename
    """
    file_name_norm = file_name.replace("\\", "/")

    if file_name_norm in by_relpath:
        return by_relpath[file_name_norm]

    base = os.path.basename(file_name_norm)
    candidates = by_basename.get(base, [])

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        for c in candidates:
            rel = os.path.relpath(c, images_root).replace("\\", "/")
            if rel.endswith(file_name_norm):
                return c
        return candidates[0]

    return None


def write_yaml(output_root, class_names):
    yaml_path = os.path.join(output_root, "data.yaml")

    lines = [
        f"path: {output_root.replace(os.sep, '/')}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]

    for idx, name in enumerate(class_names):
        safe_name = name.replace(" ", "_")
        lines.append(f"  {idx}: {safe_name}")

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return yaml_path


def convert_coco_to_yolo_seg(coco_path, images_root, output_root, train_pct=80, val_pct=10, test_pct=10, seed=42):
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    if not images:
        raise ValueError("El COCO no tiene imágenes en la clave 'images'.")
    if not categories:
        raise ValueError("El COCO no tiene categorías en la clave 'categories'.")

    # Ordenar categorías por id COCO y mapear a ids YOLO 0-based
    categories_sorted = sorted(categories, key=lambda c: c["id"])
    coco_catid_to_yolo = {cat["id"]: idx for idx, cat in enumerate(categories_sorted)}
    class_names = [cat["name"] for cat in categories_sorted]

    # Agrupar anotaciones por image_id
    anns_by_image = defaultdict(list)
    for ann in annotations:
        anns_by_image[ann["image_id"]].append(ann)

    # Índices de imágenes
    by_basename, by_relpath = build_recursive_image_index(images_root)

    items = []
    missing_images = []
    skipped_rle = 0
    skipped_empty_seg = 0

    for img in images:
        image_id = img["id"]
        file_name = img["file_name"]
        width = img["width"]
        height = img["height"]

        src_img = resolve_image_path(file_name, images_root, by_basename, by_relpath)
        if src_img is None:
            missing_images.append(file_name)
            continue

        yolo_lines = []

        for ann in anns_by_image.get(image_id, []):
            if ann.get("iscrowd", 0) == 1:
                continue

            category_id = ann.get("category_id")
            if category_id not in coco_catid_to_yolo:
                continue

            yolo_cls = coco_catid_to_yolo[category_id]
            segmentation = ann.get("segmentation")

            best_poly = choose_best_segmentation(segmentation)
            if best_poly is None:
                if isinstance(segmentation, dict):
                    skipped_rle += 1
                else:
                    skipped_empty_seg += 1
                continue

            norm_poly = normalize_polygon(best_poly, width, height)

            if len(norm_poly) < 6:
                continue

            line = [str(yolo_cls)] + [f"{v:.6f}" for v in norm_poly]
            yolo_lines.append(" ".join(line))

        items.append({
            "src_img": src_img,
            "file_name": os.path.basename(file_name),
            "label_lines": yolo_lines,
        })

    if not items:
        raise ValueError("No se pudieron preparar imágenes válidas. Revisa la carpeta de imágenes y el COCO.")

    # Mezclar y dividir
    random.seed(seed)
    random.shuffle(items)

    n = len(items)
    train_n = round(n * train_pct / 100)
    val_n = round(n * val_pct / 100)

    if train_n + val_n > n:
        val_n = max(0, n - train_n)
    test_n = n - train_n - val_n

    train_items = items[:train_n]
    val_items = items[train_n:train_n + val_n]
    test_items = items[train_n + val_n:]

    splits = {
        "train": train_items,
        "val": val_items,
        "test": test_items,
    }

    # Crear carpetas
    for split in splits:
        ensure_dir(os.path.join(output_root, "images", split))
        ensure_dir(os.path.join(output_root, "labels", split))

    # Copiar imágenes y escribir labels
    copied = 0
    label_files = 0

    for split, split_items in splits.items():
        for item in split_items:
            dst_img = os.path.join(output_root, "images", split, item["file_name"])
            shutil.copy2(item["src_img"], dst_img)
            copied += 1

            stem = os.path.splitext(item["file_name"])[0]
            dst_label = os.path.join(output_root, "labels", split, stem + ".txt")

            with open(dst_label, "w", encoding="utf-8") as f:
                if item["label_lines"]:
                    f.write("\n".join(item["label_lines"]))
            label_files += 1

    yaml_path = write_yaml(output_root, class_names)

    report = {
        "total_images_in_coco": len(images),
        "prepared_images": len(items),
        "missing_images": missing_images,
        "skipped_rle_annotations": skipped_rle,
        "skipped_empty_or_invalid_segmentations": skipped_empty_seg,
        "copied_images": copied,
        "label_files": label_files,
        "train_images": len(train_items),
        "val_images": len(val_items),
        "test_images": len(test_items),
        "yaml_path": yaml_path,
        "class_names": class_names,
    }

    return report


def ask_percentages():
    train_pct = simpledialog.askinteger(
        "Split", "Porcentaje para train:", initialvalue=80, minvalue=1, maxvalue=100
    )
    if train_pct is None:
        return None

    val_pct = simpledialog.askinteger(
        "Split", "Porcentaje para val:", initialvalue=10, minvalue=0, maxvalue=100
    )
    if val_pct is None:
        return None

    test_pct = simpledialog.askinteger(
        "Split", "Porcentaje para test:", initialvalue=10, minvalue=0, maxvalue=100
    )
    if test_pct is None:
        return None

    total = train_pct + val_pct + test_pct
    if total != 100:
        messagebox.showerror("Error", f"Los porcentajes deben sumar 100. Ahora suman {total}.")
        return None

    return train_pct, val_pct, test_pct


def main():
    root = tk.Tk()
    root.withdraw()

    messagebox.showinfo("Paso 1", "Seleccione el archivo COCO (.json)")
    coco_path = filedialog.askopenfilename(
        title="Seleccione el archivo COCO",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
    )
    if not coco_path:
        return

    messagebox.showinfo("Paso 2", "Seleccione la carpeta donde están las imágenes originales")
    images_root = filedialog.askdirectory(title="Seleccione la carpeta de imágenes")
    if not images_root:
        return

    messagebox.showinfo("Paso 3", "Seleccione la carpeta de salida del dataset YOLO")
    output_root = filedialog.askdirectory(title="Seleccione la carpeta de salida")
    if not output_root:
        return

    pcts = ask_percentages()
    if pcts is None:
        return

    train_pct, val_pct, test_pct = pcts

    try:
        report = convert_coco_to_yolo_seg(
            coco_path=coco_path,
            images_root=images_root,
            output_root=output_root,
            train_pct=train_pct,
            val_pct=val_pct,
            test_pct=test_pct,
            seed=42,
        )

        msg = (
            f"Conversión completada.\n\n"
            f"Imágenes en COCO: {report['total_images_in_coco']}\n"
            f"Imágenes preparadas: {report['prepared_images']}\n"
            f"Imágenes copiadas: {report['copied_images']}\n"
            f"Archivos label: {report['label_files']}\n\n"
            f"Train: {report['train_images']}\n"
            f"Val: {report['val_images']}\n"
            f"Test: {report['test_images']}\n\n"
            f"Clases:\n- " + "\n- ".join(report["class_names"]) + "\n\n"
            f"data.yaml:\n{report['yaml_path']}"
        )

        if report["missing_images"]:
            preview = "\n".join(report["missing_images"][:10])
            msg += f"\n\nImágenes faltantes: {len(report['missing_images'])}\n{preview}"

        if report["skipped_rle_annotations"] > 0:
            msg += f"\n\nAnotaciones RLE omitidas: {report['skipped_rle_annotations']}"

        if report["skipped_empty_or_invalid_segmentations"] > 0:
            msg += (
                f"\nSegmentaciones vacías/inválidas omitidas: "
                f"{report['skipped_empty_or_invalid_segmentations']}"
            )

        messagebox.showinfo("Listo", msg)

    except Exception as e:
        messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    main()