from rfdetr import RFDETRNano

# Fine-tuning : on repart des poids de ton modele deja entraine (output_v1)
# au lieu des poids RF-DETR standards. Le dataset doit contenir ANCIENNES + NOUVELLES images.
model = RFDETRNano(
    pretrain_weights="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB01/output_v1/checkpoint_best_ema.pth"
)

model.train(
    # Dataset COMPLET re-exporte depuis Roboflow (ancien + nouveau), format COCO
    dataset_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB01/socrob-ycb-v2.coco",
    epochs=30,              # moins qu'un entrainement from-scratch : on part deja d'un bon modele
    batch_size=4,
    grad_accum_steps=4,
    lr=5e-5,                # LR plus bas qu'un from-scratch (1e-4) pour affiner sans tout casser
    output_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB01/output_v2",
)
