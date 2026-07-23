from rfdetr import RFDETRSegSmall

# ============================================================================
# Entrainement d'un modele RF-DETR SEG SMALL : segmentation d'instance
# (contours des objets) et non plus seulement des boites.
#
# IMPORTANT :
#  - C'est un AUTRE modele que la detection -> on NE reutilise PAS output_small_v1.
#    On instancie RFDETRSegSmall() SANS pretrain_weights : la lib telecharge les poids
#    seg COCO officiels (1re fois, dans ~/.roboflow/models/) puis les reutilise.
#  - Le MEME dataset est utilise : il contient deja les masques (segmentation), qui
#    etaient ignores par le detecteur et qui servent enfin ici. Rien a re-annoter.
#
# VRAM : la segmentation est PLUS lourde que la detection. Reglages prudents pour une
# RTX 4050 Laptop (6 Go) :  batch_size=1  x  grad_accum_steps=16  ->  batch effectif = 16
#   Si OOM (CUDA out of memory) malgre tout : passe a RFDETRSegNano.
#
# Lancement conseille (empeche la mise en veille pendant l'entrainement) :
#   systemd-inhibit --what=sleep:idle --why="train seg" python3 train_seg.py
# ============================================================================

model = RFDETRSegSmall()

model.train(
    dataset_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/socrob-Detection-ycb02.coco",
    epochs=50,
    batch_size=1,          # segmentation + 6 Go de VRAM => batch minimal
    grad_accum_steps=16,   # batch effectif = 1 x 16 = 16 (stabilite d'un gros batch)
    lr=1e-4,
    output_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_small_v1",
    # Reprise apres un eventuel crash : de-commente en pointant sur le last.ckpt du run.
    # resume="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_small_v1/last.ckpt",
)
