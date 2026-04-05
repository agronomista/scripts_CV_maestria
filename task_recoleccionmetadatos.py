import os
import json
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def ask_text(title, prompt, initial=""):
    return simpledialog.askstring(title, prompt, initialvalue=initial)


def ask_float(title, prompt, initial=""):
    value = simpledialog.askstring(title, prompt, initialvalue=str(initial))
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"Valor no válido para número: {value}")


def main():
    root = tk.Tk()
    root.withdraw()

    messagebox.showinfo("Paso 1", "Seleccione la carpeta donde están las imágenes")
    images_dir = filedialog.askdirectory(title="Seleccione la carpeta de imágenes")
    if not images_dir:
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
    if not relative_dataset_path:
        messagebox.showerror("Error", "Debe indicar la ruta relativa, por ejemplo: dataset2")
        return

    plot_id = ask_text("plot_id", "plot_id:", "P01")
    crop = ask_text("crop", "crop:", "cafe")
    scientific_name = ask_text("scientific_name", "scientific_name:", "Coffea arabica")
    bbch = ask_text("bbch", "bbch:", "19")
    location = ask_text("location", "location:", "Alajuela, Costa Rica")
    weather = ask_text("weather", "weather:", "nublado parcial")
    soil_colour = ask_text("soil_colour", "soil_colour:", "pardo oscuro")
    surface_coverage = ask_text("surface_coverage", "surface_coverage:", "hojarasca y suelo desnudo")
    camera_type = ask_text("camera_type", "camera_type:", "RGB")
    camera_angle = ask_text("camera_angle", "camera_angle:", "oblicua")
    collection_height_m = ask_float("collection_height_m", "collection_height_m:", 1.5)
    notes = ask_text("notes", "notes:", "Imagen de prueba")

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if os.path.isfile(os.path.join(images_dir, f)) and f.lower().endswith(VALID_EXTENSIONS)
    ])

    if not image_files:
        messagebox.showerror("Error", "No se encontraron imágenes en la carpeta seleccionada.")
        return

    tasks = []

    for img_name in image_files:
        rel_path = f"{relative_dataset_path}/{img_name}".replace("\\", "/")

        task = {
            "data": {
                "image": f"/data/local-files/?d={rel_path}",
                "image_name": img_name,
                "plot_id": plot_id,
                "crop": crop,
                "scientific_name": scientific_name,
                "bbch": bbch,
                "location": location,
                "weather": weather,
                "soil_colour": soil_colour,
                "surface_coverage": surface_coverage,
                "camera_type": camera_type,
                "camera_angle": camera_angle,
                "collection_height_m": collection_height_m,
                "notes": notes
            }
        }

        tasks.append(task)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    messagebox.showinfo(
        "Listo",
        f"Se creó el archivo:\n{output_file}\n\nTotal de imágenes: {len(tasks)}"
    )


if __name__ == "__main__":
    main()