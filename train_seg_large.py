from rfdetr import RFDETRSegLarge

# ============================================================================
# Entrainement RF-DETR SEG LARGE : segmentation d'instance haut de gamme, mais
# nettement plus leger que XLarge/2XLarge. Bon compromis puissance / faisabilite
# pour un premier essai sur le gros PC.
#
# Specs (vs SegSmall teste sur la 4050) :
#   resolution 504 px (vs 384) | 5 couches decodeur (vs 4) | 200 requetes (vs 100)
# Licence : modele LIBRE (Apache), pas besoin de accept_platform_model_license.
#
# Meme dataset que les autres runs seg : il contient deja les masques. Rien a re-annoter.
# Nouveau variant => on NE reutilise PAS un checkpoint Small/Nano. RFDETRSegLarge() sans
# pretrain_weights telecharge les poids seg-large COCO officiels (1re fois).
#
# >>> A ADAPTER sur le gros PC : dataset_dir et output_dir (chemins locaux differents). <<<
#
# Lancement (serveur, detache du terminal, survit a la deconnexion SSH) :
#   nohup python3 train_seg_large.py > train_seg_large.log 2>&1 &
#   tail -f train_seg_large.log
# source ~/envs/rfdetr/bin/activate     # 1. activer le venv
# python3 train_seg_large.py            # 2. lancer (PAS de "run")

# ============================================================================

model = RFDETRSegLarge()

model.train(
    dataset_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/socrob-Detection-ycb02.coco",
    epochs=50,
    # --- Reglage VRAM ---
    # batch effectif = batch_size x grad_accum_steps (garde-le ~16).
    # GPU 24 Go (ex. RTX 4090)      : batch_size=4,  grad_accum_steps=4
    # GPU 40-80 Go (ex. A100/H100)  : batch_size=8+, grad_accum_steps=2
    # Si OOM : baisse batch_size et remonte grad_accum_steps d'autant.
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_large_v1",
    # Reprise apres crash : de-commente en pointant sur le last.ckpt du run.
    # resume="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_large_v1/last.ckpt",
)
