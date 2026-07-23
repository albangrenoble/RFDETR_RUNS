from rfdetr import RFDETRSmall

# ============================================================================
# Entrainement d'un modele RF-DETR SMALL (plus gros/precis que Nano).
#
# IMPORTANT : Small est un AUTRE variant que Nano -> on NE peut PAS repartir du
# checkpoint Nano (output_v1). On instancie donc RFDETRSmall() SANS pretrain_weights :
# la lib telecharge automatiquement les poids COCO officiels de Small (1re fois,
# dans ~/.roboflow/models/rf-detr-small.pth) puis les reutilise.
#
# Reglages memoire pensees pour une RTX 4050 Laptop (6 Go de VRAM) :
#   batch_size=2  x  grad_accum_steps=8  ->  batch effectif = 16
#   Si tu tombes en OOM (CUDA out of memory) : passe batch_size=1 et grad_accum_steps=16.
#
# Lancement conseille (empeche la mise en veille pendant l'entrainement) :
#   systemd-inhibit --what=sleep:idle --why="train small" python3 train_small.py
# ============================================================================

model = RFDETRSmall()

model.train(
    # >>> A RENSEIGNER : chemin de ton GROS dataset (format COCO, avec train/valid/test) <<<
    dataset_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/socrob-Detection-ycb02.coco",
    epochs=50,
    batch_size=2,          # 6 Go de VRAM => petit batch pour eviter l'OOM
    grad_accum_steps=8,    # batch effectif = 2 x 8 = 16 (stabilite d'un gros batch)
    lr=1e-4,
    output_dir="/home/alban/rfdetr_runs/output_small_v1",
    # REPRISE apres crash : redemarre l'entrainement depuis le dernier etat sauve
    # (last.ckpt = poids + optimiseur + epoch ~33). Il continuera jusqu'a epoch 50.
    # >>> Pour un entrainement NEUF plus tard : commente/supprime cette ligne. <<<
    resume="/home/alban/rfdetr_runs/output_small_v1/last.ckpt",
)
