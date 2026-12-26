"""Génère et exécute les trois notebooks : `python notebooks/build_notebooks.py`."""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / 'config.py').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, cv2
from config import *
from IPython.display import Image, display
def res(n): return json.loads((RESULTS / f'{n}.json').read_text(encoding='utf-8'))
def fig(n): display(Image(str(FIGURES / f'{n}.png'), width=850))"""

NB = {
 "01_data_exploration": ["# 1. Exploration des données\nBDD100K (sous-ensemble), GTSRB et vignettes de feux.", SETUP,
  "## BDD100K : attributs des images",
  """coco = json.loads((DATA / 'bdd/train.json').read_text())
im, an = pd.DataFrame(coco['images']), pd.DataFrame(coco['annotations'])
an['classe'] = an.category_id.map(dict(enumerate(CLASSES_FR)))
print(len(im), 'images,', len(an), 'objets')
pd.crosstab(im.weather, im.timeofday, margins=True)""",
  "## Déséquilibre des classes et taille des objets\nVerrous 1 et 3 du sujet.",
  """an['taille'] = pd.cut(an.area, [0, 32**2, 96**2, np.inf], labels=['petit', 'moyen', 'grand'])
t = pd.crosstab(an.classe, an.taille)
t['total'] = t.sum(axis=1); t['% petits'] = (100 * t.petit / t.total).round(1)
t.sort_values('total', ascending=False)""", "fig('desequilibre')",
  "## Densité et luminosité selon le moment",
  """im['densite'] = im.id.map(an.groupby('image_id').size()).fillna(0)
s = im.sample(600, random_state=0).copy()
s['luminosite'] = [cv2.imread(str(DATA / 'bdd/images/train' / f), cv2.IMREAD_REDUCED_GRAYSCALE_8).mean() for f in s.file_name]
s.groupby('timeofday')[['densite', 'luminosite']].agg(['mean', 'std', 'count']).round(1)""",
  "## Exemples annotés",
  """fig_, ax = plt.subplots(1, 3, figsize=(17, 4))
for a, tod in zip(ax, ['daytime', 'night', 'dawn/dusk']):
    r = im[(im.timeofday == tod) & im.densite.between(12, 20)].iloc[3]
    x = cv2.cvtColor(cv2.imread(str(DATA / 'bdd/images/train' / r.file_name)), cv2.COLOR_BGR2RGB)
    for b in an[an.image_id == r.id].bbox:
        cv2.rectangle(x, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), (60, 220, 80), 2)
    a.imshow(x); a.set_title(f'{tod}, {r.weather}'); a.axis('off')""",
  "## GTSRB : 43 types de panneaux",
  """g = np.load(DATA / 'gtsrb/train.npz'); X, y = g['X'], g['y']
f, ax = plt.subplots(4, 11, figsize=(17, 7))
for a in ax.flat: a.axis('off')
for c, a in zip(range(43), ax.flat):
    k = np.flatnonzero(y == c); k = k[np.argmax(X[k].std((1, 2, 3)))]
    a.imshow(X[k]); a.set_title(f'{SIGN_CLASSES[c][:19]}\\n{(y == c).sum()}', fontsize=7)
print('ratio classe la plus / la moins fréquente :', round(np.bincount(y).max() / np.bincount(y).min(), 1))"""],
 "02_detector_results": ["# 2. Résultats des détecteurs et des classifieurs\nToutes les valeurs viennent de `results/*.json`, produits par les scripts d'évaluation.", SETUP,
  "## Comparaison sur les 2 000 images de validation BDD100K",
  """D, S = res('detectors'), res('speed')
T = pd.DataFrame({k: {'mAP50': v['mAP50'], 'mAP50-95': v['mAP50_95'], 'AP petits': v['AP_small'], 'AP moyens': v['AP_medium'], 'AP grands': v['AP_large'],
     'rappel vulnérables': v['fonctionnement']['vulnerables']['rappel']} for k, v in D.items() if '@bdd@' in k}).T.mul(100).round(1)
T.sort_values('mAP50', ascending=False)""", "pd.DataFrame(S).T.round(1)", "fig('ap_par_taille'); fig('ap_par_classe'); fig('vitesse_precision')",
  "## Petits objets", "fig('petits_objets')", "## Hypothèse H1 : un étage contre deux étages",
  """h = res('h1_two_stage')
display(pd.DataFrame({k: {m: h[k][m] for m in ('f1_macro', 'mAP50', 'mAP50_95')} for k in ('unique', 'deux_etages')}).round(3))
print('gain F1 macro : %.1f points, IC 95 %% [%.1f ; %.1f]' % (h['gain_points'], *h['gain_ic95'])); print('fuite GTSRB/GTSDB :', h['fuite'])""", "fig('h1_par_classe')",
  "## Classifieurs de l'étage 2",
  """for n in ('sign_classifier', 'light_classifier'):
    r = res(n); print(n, r['modele'], f"{r['parametres']/1e6:.1f} M", {k: round(r['test'][k], 4) for k in ('n', 'accuracy', 'f1_macro')})
pd.Series(res('sign_classifier')['test']['f1_par_classe']).sort_values().head(8).round(3)""", "fig('confusion_feux')",
  "## Généralisation : KITTI et Grounding DINO (zero-shot)",
  """display(pd.DataFrame({k: v['AP50_par_classe'] for k, v in D.items() if 'kitti' in k}).mul(100).round(1))
z = res('zero_shot'); print('Grounding DINO mAP50 :', round(z['grounding_dino']['mAP50'], 3), '| affiné :', {k: round(v['mAP50'], 3) for k, v in z['reference'].items()})"""],
 "03_error_analysis": ["# 3. Analyse des erreurs et robustesse", SETUP, "## TIDE : quelles erreurs coûtent le plus ?",
  """D = res('detectors')
pd.DataFrame({k: v['tide']['dAP'] for k, v in D.items() if v['tide']}).T.mul(100).round(1)""", "fig('tide')",
  "## Rappel selon la taille et l'occlusion",
  """pd.DataFrame({k: {m: v['fonctionnement'][m]['rappel'] for m in ('petit', 'moyen', 'grand', 'occulte', 'non_occulte', 'vulnerables')}
              for k, v in D.items() if '@bdd@' in k}).T.mul(100).round(1)""",
  "## Jour, nuit et météo (hypothèse H3)",
  """R = res('robustness_real'); print('classes comparées :', R['classes_jour_nuit'])
pd.DataFrame({k: v['jour_nuit'] for k, v in R['modeles'].items()}).T.round(3)""",
  "fig('conditions_reelles'); fig('meteo_synthetique')", "## Interprétabilité", "fig('gradcam_signs'); fig('eigencam_detector')"],
}

if __name__ == "__main__":
    for name, cells in NB.items():
        if len(sys.argv) > 1 and sys.argv[1] not in name:
            continue
        nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        nb.cells = [nbf.v4.new_markdown_cell(c) if c.startswith("#") else nbf.v4.new_code_cell(c) for c in cells]
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(nb, HERE / f"{name}.ipynb")
        print("exécuté :", name)
