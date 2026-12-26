"""Chemins et constantes partagés par tout le projet."""
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets" / "raw"          # fichiers téléchargés tels quels
DATA = ROOT / "datasets" / "processed"   # format YOLO + annotations COCO
WEIGHTS = ROOT / "weights"               # modèles entraînés
RESULTS = ROOT / "results"               # métriques (JSON) et prédictions
FIGURES = RESULTS / "figures"
for _d in (RAW, DATA, WEIGHTS, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

MAPPING = yaml.safe_load((ROOT / "data" / "class_mapping.yaml").read_text(encoding="utf-8"))
CLASSES = MAPPING["classes"]             # 10 super-classes de l'étage 1
CLASSES_FR = MAPPING["classes_fr"]
SIGN_CLASSES = MAPPING["gtsrb_fr"]       # 43 types de panneaux
LIGHT_STATES = ["rouge", "orange", "vert"]
VULNERABLE = ["person", "rider"]
SEED = 42

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def full_speed():
    """Windows bride les programmes d'arrière-plan (EcoQoS) : on demande la pleine vitesse pour ce processus seul."""
    import ctypes
    import sys
    if sys.platform != "win32":
        return False
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    state = (ctypes.c_uint32 * 3)(1, 1, 0)         # version, contrôle de la vitesse d'exécution, bridage désactivé
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x80)        # priorité haute
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, state, ctypes.sizeof(state)))
