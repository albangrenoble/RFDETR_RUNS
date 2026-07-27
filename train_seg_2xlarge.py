from rfdetr import RFDETRSeg2XLarge

# ============================================================================
# Entrainement RF-DETR SEG 2XLARGE : le variant de SEGMENTATION le plus puissant
# de la gamme (au-dessus de XLarge et Large). A reserver a un GROS GPU.
#
# Pourquoi ce variant :
#  - Capacite maximale (backbone + tetes les plus gros) => meilleure precision (mAP)
#    et masques les plus fins, surtout sur petits objets / scenes encombrees.
#  - N'a de sens que sur beaucoup de VRAM : lourd a entrainer et a l'inference.
#
# Meme dataset que les autres runs seg : il contient deja les masques. Rien a re-annoter.
# Nouveau modele => on NE reutilise PAS un checkpoint Small/Nano. RFDETRSeg2XLarge() sans
# pretrain_weights telecharge les poids seg-2xlarge COCO officiels (1re fois).
#
# >>> A ADAPTER sur le gros PC : dataset_dir et output_dir (chemins locaux differents). <<<
#
# Lancement (serveur, detache du terminal, survit a la deconnexion SSH) :
#   nohup python3 train_seg_2xlarge.py > train_seg_2xl.log 2>&1 &
#   tail -f train_seg_2xl.log
# ============================================================================

# NB : XLarge/2XLarge sont des "platform models" (licence Roboflow specifique, PAS
# Apache 2.0). Il faut accepter la licence explicitement, sinon le chargement echoue.
model = RFDETRSeg2XLarge(accept_platform_model_license=True)

model.train(
    dataset_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/socrob-Detection-ycb02.coco",
    epochs=50,
    # --- Reglage VRAM ---
    # batch effectif = batch_size x grad_accum_steps (garde-le ~16).
    # GPU 24 Go (ex. RTX 4090)      : batch_size=2,  grad_accum_steps=8
    # GPU 40-80 Go (ex. A100/H100)  : batch_size=4-8, grad_accum_steps=4-2
    # Si OOM : baisse batch_size et remonte grad_accum_steps d'autant.
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_2xlarge_v1",
    # Reprise apres crash : de-commente en pointant sur le last.ckpt du run.
    # resume="/home/alban/rfdetr_runs/project_version/socrobDetectionYCB02/output_seg_2xlarge_v1/last.ckpt",
)
