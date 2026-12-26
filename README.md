# Détection multi-classes d'objets routiers

Perception routière en deux étages : un détecteur (10 super-classes de BDD100K), puis deux classifieurs fins (43 panneaux GTSRB, état des feux), avec suivi et comptage ByteTrack.

**Équipe :** Mohamed Bouchehda et Mohamed Aziz Rouissi

## Livrables

| Quoi | Où |
|---|---|
| Rapport | `rapport/Rapport_Detection_Objets_Routiers.pdf` et `.docx` |
| Présentation (avec notes de l'orateur) | `presentation/Presentation_Detection_Objets_Routiers.pptx` |
| Présentation dynamique (animations, vidéos, notes) et copie PDF | `presentation/Presentation_Dynamique.pptx`, `presentation/Presentation_Dynamique.pdf` |
| Vidéos de démonstration | `demo/sorties/demo_jour.mp4`, `demo_nuit.mp4`, `demo_neige.mp4` |
| Notebooks exécutés | `notebooks/01_…`, `02_…`, `03_….ipynb` |
| Résultats bruts et figures | `results/*.json`, `results/figures/` |

## Résultats (2 000 images de BDD100K, RTX 4060 portable)

| Détecteur | mAP@0,5 | AP petits objets | Images/s (détecteur seul) |
|---|---|---|---|
| Faster R-CNN R50 | 39,0 % | 5,8 % | 37 |
| YOLO26-s, 640 px | 48,9 % | 9,8 % | 65 |
| RT-DETR-L, 640 px | 52,7 % | 12,5 % | 31 |
| **YOLO26-s, 1280 px** | **55,8 %** | **16,5 %** | 60 |

- H1 (deux étages, +10 points de F1 macro) : **validée**, +34,7 points.
- H2 (RT-DETR meilleur sur les petits objets à vitesse comparable) : **non validée**, meilleur en 640 px mais deux fois plus lent.
- H3 (météo simulée : −30 % de chute jour → nuit) : **non validée**, −15 %.
- Système complet (détection 1280 px + suivi + étage 2) : 34 à 36 images/s en moyenne.

## Installation

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Utilisation

```
python -m demo.video_tracking entree.mp4 sortie.mp4      # démo (0 à la place d'entree.mp4 : webcam)
python run_all.py --list                                 # étapes et état d'avancement
python run_all.py                                        # tout reproduire (environ 17 h), reprend après interruption
python -m evaluation.figures                             # figures
python notebooks/build_notebooks.py                      # régénère et exécute les notebooks
python rapport/build_report.py                           # rapport Word
pytest tests                                             # tests
```

Dans du code :

```python
from models.pipeline import TrafficPerception
tp = TrafficPerception("weights/yolo26s_bdd_1280.pt", "weights/sign_classifier.pt", "weights/light_classifier.pt", imgsz=1280)
objets = tp(image_bgr)      # tp.track(image) pour une vidéo
```

Pour reproduire depuis zéro, télécharger puis convertir d'abord les données : `python -m data.download_datasets` et `python -m data.convert_to_yolo` (options avec `--help`).

## Organisation

- `data/` : téléchargement, conversion au format YOLO, table commune des classes
- `models/` : interface des trois détecteurs, classifieurs, système en deux étages
- `training/` : entraînement (reprise automatique), augmentations météo
- `evaluation/` : mAP, TIDE, vitesse, robustesse, H1, Grad-CAM, Grounding DINO, figures
- `demo/`, `notebooks/`, `rapport/`, `presentation/`, `tests/`
- `progress.py` : page de suivi des entraînements (`voir_progression.bat`)

Les trois modèles de la démo sont fournis dans `weights/`. `datasets/`, `runs/`, `results/preds/` et les autres poids sont trop volumineux pour git : `run_all.py` les régénère.

## Limites

MTSD n'est pas utilisé (compte Mapillary requis) : passages piétons et marquages ne sont pas détectés. Le classifieur connaît les panneaux allemands ; un panneau américain reste en général « panneau ». Le feu orange est mal reconnu (F1 de 50 %). La vitesse des objets est en pixels par seconde, pas en km/h. Les données gardent leurs licences d'origine.
