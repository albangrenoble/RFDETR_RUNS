from rfdetr import RFDETRNano
import supervision as sv
from PIL import Image, ImageOps, UnidentifiedImageError
import json
import argparse
from pathlib import Path
from pillow_heif import register_heif_opener
register_heif_opener()

# python3 predict_folder.py real_img/frog annotated/frog


# --- Arguments : dossier d'entree et dossier de sortie ---
parser = argparse.ArgumentParser(description="Detection RF-DETR sur tout un dossier d'images.")
parser.add_argument("input_dir", help="Dossier contenant les images a traiter")
parser.add_argument("output_dir", help="Dossier ou sauvegarder les images annotees")
parser.add_argument("--threshold", type=float, default=0.7, help="Seuil de confiance (defaut : 0.5)")
parser.add_argument("--label-scale", type=float, default=1.0,
                    help="Multiplicateur de la taille des labels/boites (defaut : 1.0 ; ex : 1.5 = plus gros)")
parser.add_argument(
    "--weights",
    default="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_small_v1/checkpoint_best_ema.pth",
    help="Chemin du checkpoint entraine",
)
parser.add_argument(
    "--coco",
    default="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/socrob-Detection-ycb02.coco/train/_annotations.coco.json",
    help="Fichier COCO pour les noms de classes",
)
args = parser.parse_args()

input_dir = Path(args.input_dir)
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

# Charge le modele entraine
model = RFDETRNano(pretrain_weights=args.weights)

# Lis les noms de classes depuis le COCO (source de verite)
with open(args.coco) as f:
    coco = json.load(f)
id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

def make_annotators(image, label_scale):
    """Cree des annotateurs dimensionnes selon la resolution de l'image : le texte et
    les boites gardent une taille lisible aussi bien sur un 1024px que sur un HEIC 4000px."""
    scale = max(image.size) / 1000 * label_scale   # facteur relatif a la plus grande dimension
    box = sv.BoxAnnotator(thickness=max(2, round(4 * scale)))
    label = sv.LabelAnnotator(
        text_scale=max(0.5, scale),
        text_thickness=max(1, round(2 * scale)),
        text_padding=max(3, round(6 * scale)),
    )
    return box, label

# Extensions d'images acceptees
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif", ".tif", ".tiff"}

# Liste triee des images du dossier
image_paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
if not image_paths:
    print(f"Aucune image trouvee dans {input_dir}")
    raise SystemExit(0)

print(f"{len(image_paths)} image(s) a traiter depuis {input_dir}\n")

for i, image_path in enumerate(image_paths, 1):
    try:
        # exif_transpose applique la rotation EXIF (photos iPhone) puis on retire la balise
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        print(f"[{i}/{len(image_paths)}] IGNORE {image_path.name} : illisible ({e})")
        continue

    # Inference
    detections = model.predict(image, threshold=args.threshold)

    # Labels corrects (mapping par id reel)
    labels = [
        f"{id_to_name[class_id]} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]

    # Dessine et sauvegarde (nom d'origine, en .jpg dans le dossier de sortie)
    box_annotator, label_annotator = make_annotators(image, args.label_scale)
    annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    out_path = output_dir / f"{image_path.stem}_annotated.jpg"
    annotated.save(out_path)

    print(f"[{i}/{len(image_paths)}] {image_path.name} -> {out_path.name} | {len(labels)} detection(s) : {labels}")

print(f"\nFait. Resultats dans {output_dir}")
