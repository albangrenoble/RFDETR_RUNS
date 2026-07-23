# RFDETR_RUNS

Scripts d'entraînement et d'inférence **RF-DETR** (détection de boîtes **et** segmentation d'instance), sur datasets au format **COCO**.

## Prérequis

- **Python 3.10**
- **GPU NVIDIA** recommandé (CUDA). Fonctionne sur CPU mais très lent.
- Les **datasets** et **checkpoints** ne sont pas dans le dépôt (trop volumineux) — à fournir séparément.

## Installation sur un nouveau PC

```bash
git clone https://github.com/albangrenoble/RFDETR_RUNS.git
cd RFDETR_RUNS

python3 -m venv ~/envs/rfdetr        # crée l'environnement virtuel (dossier central ~/envs)
source ~/envs/rfdetr/bin/activate    # l'active (à refaire à chaque session)
pip install -r requirements.txt      # installe rfdetr, supervision, pillow, pillow-heif
```

> `pip install` télécharge aussi PyTorch (dépendance de rfdetr), adapté à ta machine.
> À chaque nouvelle session terminal : `source ~/envs/rfdetr/bin/activate`.

## ⚠️ Adapter les chemins

Les scripts contiennent des **chemins absolus** (`/home/alban/rfdetr_runs/...`).
Sur un autre PC, ouvre chaque script et remplace :
- `dataset_dir` → chemin de ton dataset COCO (dossier avec `train/`, `valid/`, `test/`)
- `output_dir` / `--weights` → où sauver / lire les checkpoints

## Utilisation

### Entraînement

| Script | Modèle | Usage |
|---|---|---|
| `train_small.py` | RF-DETR **Small** (détection) | modèle plus précis que Nano |
| `train_seg.py` | RF-DETR **Seg Small** (segmentation) | sort les contours des objets |
| `train_finetune.py` | fine-tuning depuis un checkpoint existant | améliorer un modèle déjà entraîné |

```bash
# empêche la mise en veille pendant l'entraînement
systemd-inhibit --what=sleep:idle --why="train" python3 train_seg.py
```

Reprise après un crash : dé-commenter la ligne `resume=".../last.ckpt"` dans le script.

### Inférence (sur un dossier d'images)

```bash
# Détection (boîtes) — sortie dans annotated/
python3 predict_folder.py  <dossier_entree>  <dossier_sortie>

# Segmentation (contours)
python3 predict_seg_folder.py  <dossier_entree>  <dossier_sortie>
```

Options utiles :

| Option | Effet |
|---|---|
| `--threshold 0.5` | seuil de confiance (bas = plus de détections) |
| `--label-scale 1.5` | agrandit labels et contours |
| `--mask-opacity 0.3` | (seg) transparence du masque ; `0` = contour seul |
| `--max-size 1280` | (seg) réduit l'image avant inférence — **évite l'OOM** sur les grosses photos |

> Les formats **HEIC** (photos iPhone) et la **rotation EXIF** sont gérés automatiquement.

## Réglages VRAM (GPU 6 Go)

Si erreur `CUDA out of memory` :
- **Entraînement** : baisser `batch_size` (jusqu'à 1) et augmenter `grad_accum_steps` en compensation (batch effectif = `batch_size × grad_accum_steps`).
- **Inférence seg** : baisser `--max-size` (ex. `1024`).
