from rfdetr import RFDETRNano
import supervision as sv
from PIL import Image
import json
from pillow_heif import register_heif_opener
register_heif_opener()


# Charge le modèle entraîné
model = RFDETRNano(pretrain_weights="/home/alban/rfdetr_runs/output_socrob-kiri-frog_scan/checkpoint_best_ema.pth")

# Lis les noms de classes depuis le COCO (source de vérité)
with open("/home/alban/rfdetr_runs/socrob-kiri-frog_scan.coco/train/_annotations.coco.json") as f:
    coco = json.load(f)
id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

# Image à tester
image_path = "/home/alban/rfdetr_runs/real_img/frog/IMG_6910.jpeg"
image = Image.open(image_path)

# Inference
detections = model.predict(image_path, threshold=0.5)

# Labels corrects (mapping par id réel)
labels = [
    f"{id_to_name[class_id]} {confidence:.2f}"
    for class_id, confidence in zip(detections.class_id, detections.confidence)
]

# Dessine et sauvegarde
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
annotated.save("/home/alban/rfdetr_runs/annotated/frog/result_annotated010.jpg")
print("Fait. Détections :", labels)
