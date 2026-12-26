"""Rapport final (Word) : les chiffres viennent de results/*.json. `python rapport/build_report.py`"""
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from config import CLASSES, CLASSES_FR, FIGURES, RESULTS  # noqa: E402

L = lambda n: json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))
D, SP, SY, H1, RR, RS, ZS, F1 = (L(n) for n in ("detectors", "speed", "system_speed", "h1_two_stage", "robustness_real",
                                             "robustness_synth", "zero_shot", "best_f1"))
SG, LT = L("sign_classifier"), L("light_classifier")
Y, YW, RT, FR_, Y12 = ("yolo26s_bdd_640@bdd@640", "yolo26s_bdd_640_weather@bdd@640", "rtdetr-l_bdd_640@bdd@640",
                       "fasterrcnn_bdd_640@bdd@640", "yolo26s_bdd_1280@bdd@1280")
f = lambda v, n=1: f"{v:.{n}f}".replace(".", ",")
p = lambda v, n=1: f(100 * v, n)
jn = {k.split("@")[0]: v["jour_nuit"] for k, v in RR["modeles"].items()}
a, b = jn["yolo26s_bdd_day_640"], jn["yolo26s_bdd_day_640_weather"]
c, d = jn["yolo26s_bdd_640"], jn["yolo26s_bdd_640_weather"]
red = 1 - b["chute_points"] / a["chute_points"]
notrain = lambda k: sum(v for n, v in D[k]["AP50_par_classe"].items() if n != "train") / 9

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.3)
s.top_margin = s.bottom_margin = Cm(2.2)
NAVY = RGBColor(0x14, 0x2B, 0x4D)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(7), 1.12
for n, z, before in (("Heading 1", 17, 20), ("Heading 2", 13, 12)):
    h = doc.styles[n]
    h.font.name, h.font.size, h.font.color.rgb, h.font.bold = "Calibri", Pt(z), NAVY, True
    for t in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        h.element.rPr.rFonts.attrib.pop(qn(f"w:{t}"), None)
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(5)
cap = doc.styles["Caption"]
cap.font.size, cap.font.color.rgb, cap.font.italic, cap.font.bold = Pt(9.5), RGBColor(0x55, 0x55, 0x55), True, False


def field(par, code):
    for t, txt in (("begin", None), (None, code), ("separate", None), ("text", "1"), ("end", None)):
        r = par.add_run()
        if t == "text":
            r.text = txt
        elif t is None:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
        else:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)


nb = lambda t: re.sub(r"(?<=\d) (?=\d{3}|%|px|M\b|points?\b|images|ms)", "\u00a0", t)      # nombres et unités insécables


def para(text, style=None):
    text = nb(text)
    q = doc.add_paragraph(style=style)
    for i, t in enumerate(text.split("**")):
        q.add_run(t).bold = i % 2 == 1
    return q


def bullets(*xs):
    for x in xs:
        para(x, "List Bullet").paragraph_format.space_after = Pt(3)


H = lambda t, l=1: doc.add_heading(t, l)
num = {"Figure": 0, "Tableau": 0}


def caption(kind, text):
    num[kind] += 1
    q = doc.add_paragraph(f"{kind} {num[kind]} : {text}", style="Caption")
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return q


def figure(name, text, w=15.0, alt=None):
    doc.add_picture(str(FIGURES / name), width=Cm(w))
    q = doc.paragraphs[-1]
    q.alignment, q.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
    q._p.xpath(".//wp:docPr")[0].set("descr", alt or text)
    caption("Figure", text)


def table(head, rows, text, widths=None, best=()):
    caption("Tableau", text).paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(head), style="Table Grid")
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([head, *rows]):
        cells = t.rows[0].cells if i == 0 else t.add_row().cells
        for j, v in enumerate(row):
            q = cells[j].paragraphs[0]
            q.paragraph_format.space_after = q.paragraph_format.space_before = Pt(2)
            q.paragraph_format.keep_with_next = i < len(rows)
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or len(str(v)) > 18 else WD_ALIGN_PARAGRAPH.CENTER
            r = q.add_run(nb(str(v)))
            r.font.size, r.bold = Pt(9.5), i == 0 or (i - 1, j) in best
            if widths:
                cells[j].width = Cm(widths[j])
            if i == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E6EDF6")
                cells[j]._tc.get_or_add_tcPr().append(sh)
    e = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(e)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --- titre
q = doc.add_paragraph(); q.paragraph_format.space_before = Pt(6)
r = q.add_run("Détection multi-classes d'objets routiers par deep learning"); r.bold, r.font.size, r.font.color.rgb = True, Pt(24), NAVY
q = doc.add_paragraph(); r = q.add_run("Véhicules, usagers, signalisation et giratoires"); r.font.size = Pt(14)
q = doc.add_paragraph(); r = q.add_run("Mohamed Bouchehda et Mohamed Aziz Rouissi"); r.bold, r.font.size = True, Pt(13)
doc.core_properties.author = "Mohamed Bouchehda, Mohamed Aziz Rouissi"
q = doc.add_paragraph(); r = q.add_run("Rapport final du projet de module Deep Learning & Computer Vision, 26 décembre 2026"); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
q = s.footer.paragraphs[0]; q.alignment = WD_ALIGN_PARAGRAPH.CENTER; field(q, "PAGE")

H("Résumé")
para(f"Nous avons construit un système de perception routière en deux étages : un détecteur repère 10 familles d'objets, puis deux petits "
     f"classifieurs reconnaissent le type exact des panneaux (43 classes) et l'état des feux. Trois détecteurs ont été entraînés sur "
     f"20 000 images de BDD100K et comparés sur 2 000 images. Le système complet, avec suivi, traite de "
     f"{f(min(v['fps'] for v in SY['yolo26s_bdd_1280'].values()), 0)} à {f(max(v['fps'] for v in SY['yolo26s_bdd_1280'].values()), 0)} images par seconde "
     f"sur un ordinateur portable équipé d'une RTX 4060, au-dessus de l'objectif de 30.")
table(["Hypothèse", "Mesure", "Verdict"], [
    ["H1 : deux étages, au moins +10 points de F1 macro", f"+{f(H1['gain_points'])} points (IC à 95 % : {f(H1['gain_ic95'][0])} à {f(H1['gain_ic95'][1])})", "Validée"],
    ["H2 : RT-DETR meilleur sur les petits objets, à vitesse comparable",
     f"AP petits objets {p(D[RT]['AP_small'])} contre {p(D[Y]['AP_small'])}, mais {f(SP['rtdetr-l_bdd_640']['fps'], 0)} images/s contre {f(SP['yolo26s_bdd_640']['fps'], 0)}", "Non validée"],
    ["H3 : la météo simulée réduit d'au moins 30 % la chute jour → nuit", f"Chute réduite de {p(red, 0)} % ({f(a['chute_points'])} → {f(b['chute_points'])} points)", "Non validée"]],
    "les trois hypothèses du sujet", (6.2, 7.4, 2.6))
para(f"**Le meilleur détecteur est YOLO26-s entraîné en 1280 px** : mAP@0,5 de {p(D[Y12]['mAP50'])} %, meilleure AP sur les petits objets "
     f"({p(D[Y12]['AP_small'])} %) et {f(SP['yolo26s_bdd_1280']['fps'], 0)} images par seconde pour le détecteur seul. Monter en résolution a donc été "
     "plus utile que changer d'architecture.")

H("1. Problème et objectifs")
para("Une caméra embarquée doit repérer en temps réel les véhicules, les usagers vulnérables, les panneaux et les feux. Le sujet pose cinq verrous : "
     "les petits objets, la reconnaissance fine des panneaux, le déséquilibre des classes, les conditions adverses et le temps réel (30 images par seconde "
     "sur une carte graphique grand public).")
para("L'état de l'art oppose deux familles. Les détecteurs à convolutions vont de Faster R-CNN [5], en deux étapes, à YOLO26, en une étape et sans suppression "
     "des doublons (NMS). Les Transformers, depuis DETR [6], prédisent directement un ensemble de boîtes ; RT-DETR [7] en est la version temps réel.")

H("2. Données")
table(["Jeu", "Rôle", "Utilisé ici"], [
    ["BDD100K [1]", "Entraînement et test des détecteurs, état des feux", "20 000 images d'entraînement (369 440 objets), 2 000 de test (37 757 objets)"],
    ["GTSRB [3]", "Classifieur de panneaux", "39 209 vignettes d'entraînement, 12 630 de test"],
    ["GTSDB", "Test de H1 (scènes complètes, mêmes 43 classes)", "600 images d'entraînement (852 panneaux), 300 de test (361 panneaux)"],
    ["KITTI [4]", "Test de généralisation", "500 images, 2 551 objets"]], "données utilisées", (3.2, 5.8, 7.2))
para("**Écarts avec le sujet.** MTSD [2] exige un compte Mapillary et n'a pas été utilisé. Les passages piétons et marquages au sol ne sont donc pas détectés ; "
     "le giratoire est reconnu par son panneau, qui fait partie de GTSRB. GTSDB a été ajouté parce qu'aucun autre jeu du sujet ne permet de comparer un et deux étages "
     "sur les mêmes 43 classes dans des scènes complètes. Les 20 000 images correspondent à la version légère prévue par le sujet.")
figure("desequilibre.png", "objets par classe dans les images d'entraînement, et part de petits objets (moins de 32 × 32 px)", 13)
para("Le déséquilibre est extrême : 204 433 voitures pour 31 trains. Surtout, 88 % des feux et 75 % des panneaux sont de petits objets. "
     "Les images de test ne contiennent que 2 trains : l'AP de cette classe n'a pas de sens statistique, mais elle compte pour un dixième du mAP. "
     f"Sans elle, le mAP@0,5 de YOLO26-s passe de {p(D[Y]['mAP50'])} à {p(notrain(Y))} %.")

H("3. Méthode")
H("3.1 Architecture en deux étages", 2)
para("L'étage 1 détecte dix super-classes. Pour chaque panneau ou feu, l'étage 2 recadre l'objet dans l'image d'origine et le classe. La décision finale est "
     "ŷ = argmaxₖ p_det(panneau | b) · p_cls(k | recadrage(x, b)). ByteTrack [8] suit les objets d'une image à l'autre, ce qui permet de les compter "
     "et de stabiliser l'étiquette par vote majoritaire.")
figure("architecture.png", "les deux étages du système", 15)
bullets(f"**Panneaux** : EfficientNet-B0, {f(SG['parametres'] / 1e6)} M de paramètres, recadrage 64 × 64.",
        f"**Feux** : MobileNetV3-small, {f(LT['parametres'] / 1e6)} M de paramètres, recadrage 32 × 64.",
        "**Rejet** : sous une confiance de 0,9 pour les panneaux et 0,6 pour les feux, l'étiquette reste générique. Un classifieur appris sur des panneaux allemands "
        "ne doit pas inventer un type pour un panneau américain.",
        "**Vitesse** : dans une vidéo, l'étage 2 n'est exécuté qu'une image sur quatre ; le suivi conserve la réponse entre-temps.")
H("3.2 Entraînement", 2)
table(["Modèle", "Résolution", "Époques", "Paramètres"], [
    ["Faster R-CNN ResNet-50 FPN", "640", "5", f"{f(SP['fasterrcnn_bdd_640']['parametres_M'])} M"], ["YOLO26-s (sans / avec météo)", "640", "15", f"{f(SP['yolo26s_bdd_640']['parametres_M'])} M"],
    ["RT-DETR-L", "640", "8", f"{f(SP['rtdetr-l_bdd_640']['parametres_M'])} M"], ["YOLO26-s", "1280", "4, à partir du modèle 640", f"{f(SP['yolo26s_bdd_1280']['parametres_M'])} M"]],
    "détecteurs entraînés sur BDD100K, tous pré-entraînés sur COCO", (6, 3, 4.5, 2.7))
para("La durée a été répartie selon le coût par époque (environ 7 à 8 minutes pour YOLO26-s, 32 pour RT-DETR). Les détecteurs n'ont donc **pas le même nombre d'époques** : la comparaison "
     "porte sur un budget de calcul de quelques heures par modèle, et non sur leur potentiel maximal.")
para("Les images de validation de BDD100K servent de test. Pour ne pas y choisir le modèle, nous évaluons toujours la dernière époque et non la meilleure. "
     "L'augmentation météo ajoute nuit, brouillard, pluie et neige simulés. Aucune symétrie horizontale n'est appliquée aux panneaux, "
     "car « tourner à gauche » deviendrait « tourner à droite ».")
figure("augmentations.jpg", "exemples d'augmentations météo utilisées à l'entraînement", 15)
H("3.3 Mesures", 2)
para("Les mAP suivent le protocole COCO (pycocotools). L'intervalle de confiance de H1 vient d'un bootstrap sur les images de test. "
     "La vitesse est mesurée image par image, prétraitement et post-traitement compris, les modèles passant à tour de rôle trois fois.")

H("4. Résultats")
H("4.1 Comparaison des détecteurs", 2)
rows = []
for n, k in (("Faster R-CNN", FR_), ("YOLO26-s", Y), ("YOLO26-s + météo", YW), ("RT-DETR-L", RT), ("YOLO26-s en 1280 px", Y12)):
    m, v = k.split("@")[0], D[k]
    rows.append([n, *(p(v[t]) for t in ("mAP50", "mAP50_95", "AP_small", "AP_medium", "AP_large")), p(F1[k]["meilleur"]["f1"]),
                 p(F1[k]["meilleur"]["vulnerables"]), f(SP[m]["fps"], 0) if m in SP else "idem"])
table(["Détecteur", "mAP @0,5", "mAP @.5:.95", "AP petits", "AP moyens", "AP grands", "F1", "Rappel vulnér.", "Images /s"], rows,
      "résultats sur 2 000 images de BDD100K (en %). F1 et rappel des usagers vulnérables au seuil qui maximise le F1 de chaque modèle",
      (3.6, 1.6, 1.7, 1.5, 1.6, 1.5, 1.4, 1.8, 1.5), {(4, 1), (4, 2), (4, 3), (4, 4), (3, 5), (4, 6), (4, 7), (1, 8)})
bullets(f"**En 640 px, RT-DETR-L est le plus précis** ({p(D[RT]['mAP50'])} % contre {p(D[Y]['mAP50'])} % pour YOLO26-s), avec 3,3 fois plus de paramètres et deux fois moins d'images par seconde. "
        f"Au meilleur seuil, leur F1 est toutefois presque identique ({p(F1[RT]['meilleur']['f1'])} et {p(F1[Y]['meilleur']['f1'])} %).",
        "**En 1280 px, YOLO26-s dépasse RT-DETR-L** sur toutes les mesures, sauf les grands objets.",
        "**Faster R-CNN est nettement derrière**, mais il n'a été entraîné que 5 époques.",
        f"**Sécurité** : même le meilleur modèle manque {p(1 - F1[Y12]['meilleur']['vulnerables'], 0)} % des piétons et cyclistes annotés, dont beaucoup sont très petits ou masqués. "
        "Un usage réel exigerait un seuil plus bas pour ces classes.")
figure("ap_par_classe.png", "AP@0,5 par classe", 16)
figure("vitesse_precision.png", "précision et vitesse des détecteurs seuls", 12)
H("4.2 H1 : un ou deux étages", 2)
u, t2 = H1["unique"], H1["deux_etages"]
para(f"Sur les 300 images de test de GTSDB, le F1 macro passe de {p(u['f1_macro'])} % pour un détecteur unique à 43 classes à {p(t2['f1_macro'])} % avec deux étages : "
     f"**+{f(H1['gain_points'])} points**, bien au-delà des 10 attendus. L'écart reste supérieur à 33 points quel que soit le seuil de confiance testé.")
para(f"Le détecteur unique trouve presque aussi bien les panneaux (AP@0,5 sans tenir compte de la classe : {p(H1['AP50_agnostique']['unique'])} % contre {p(H1['AP50_agnostique']['deux_etages'])} %). "
     "Il échoue à les nommer, surtout quand le type n'a que quelques exemples. Le classifieur profite, lui, des 39 209 vignettes de GTSRB : l'avantage "
     "des deux étages vient donc aussi de cette source de données supplémentaire, que le détecteur unique ne peut pas exploiter directement.")
para(f"**Contrôle de fuite.** GTSRB et GTSDB viennent de la même campagne de prises de vue. {p(H1['fuite']['quasi_doublons'], 0)} % des panneaux de test ont un quasi-doublon dans GTSRB. "
     f"Sans eux, l'exactitude du classifieur ne bouge pas ({p(H1['fuite']['accuracy_hors_doublons'])} %).")
figure("h1_par_classe.png", "F1 par type de panneau, du plus rare (en bas) au plus fréquent", 11.5)
H("4.3 Classifieurs fins", 2)
o = LT["test"]["f1_par_classe"]
para(f"**Panneaux** : {p(SG['test']['accuracy'])} % d'exactitude et {p(SG['test']['f1_macro'])} % de F1 macro sur les 12 630 images de test. Agrandir deux fois la vignette avant le réseau a fait passer "
     "l'exactitude de 97,3 à 99,1 %. Ce choix a été fait après avoir vu un premier score de test, ce qui rend le résultat légèrement optimiste.")
para(f"**Feux** : {p(LT['test']['accuracy'])} % d'exactitude, mais {p(LT['test']['f1_macro'])} % de F1 macro. Le rouge ({p(o['rouge'], 0)} %) et le vert ({p(o['vert'], 0)} %) sont fiables ; "
     f"**l'orange ne l'est pas ({p(o['orange'], 0)} %)**. Il est rare, et 44 feux orange sur 104 sont pris pour des rouges.")
figure("confusion_feux.png", "matrice de confusion de l'état des feux", 7.5)
H("4.4 Petits objets et H2", 2)
S, T8 = "yolo26s_bdd_640@bdd@640@sahi", "yolo26s_bdd_640@bdd@1280"
sm = lambda k, q: D[k]["AP_small_par_classe"][q]
para(f"RT-DETR-L détecte mieux les petits objets que YOLO26-s en 640 px : {p(D[RT]['AP_small'])} contre {p(D[Y]['AP_small'])} %, soit {p(sm(RT, 'traffic sign'))} contre {p(sm(Y, 'traffic sign'))} % sur les petits panneaux "
     f"et {p(sm(RT, 'traffic light'))} contre {p(sm(Y, 'traffic light'))} % sur les petits feux. Mais il est deux fois plus lent : la condition « à vitesse comparable » n'est pas remplie. "
     f"À l'inverse, YOLO26-s en 1280 px fait mieux ({p(D[Y12]['AP_small'])} %) tout en étant plus rapide que RT-DETR-L. **H2 n'est pas validée.**")
para(f"Le découpage en tuiles (SAHI) améliore les petits objets sans réentraînement ({p(D[S]['AP_small'])} %), mais multiplie les inférences. Passer simplement l'image en 1280 px fait aussi bien ({p(D[T8]['AP_small'])} %) "
     f"au prix d'une baisse sur les grands objets ({p(D[T8]['AP_large'])} % contre {p(D[Y]['AP_large'])} %). Réentraîner en 1280 px combine les avantages.")
figure("petits_objets.png", "quatre façons de traiter les petits objets avec YOLO26-s", 11.5)
H("4.5 Nuit, météo et H3", 2)
para("Pour tester H3, nous avons entraîné deux modèles **uniquement sur des images de jour par temps sec** (6 889 images), l'un avec météo simulée et l'autre sans. "
     "C'est la situation où l'augmentation doit remplacer des données absentes. Les scores ne portent que sur les huit classes assez présentes de jour et de nuit.")
table(["Modèle", "Jour", "Nuit", "Chute (points)"], [
    ["Jour seulement", p(a["a"]), p(a["b"]), f(a["chute_points"])], ["Jour seulement + météo", p(b["a"]), p(b["b"]), f(b["chute_points"])],
    ["Toutes conditions", p(c["a"]), p(c["b"]), f(c["chute_points"])], ["Toutes conditions + météo", p(d["a"]), p(d["b"]), f(d["chute_points"])]],
    "mAP@0,5 de jour et de nuit (en %)", (6, 3, 3, 3.5))
para(f"L'augmentation réduit la chute de {f(a['chute_points'])} à {f(b['chute_points'])} points, soit {p(red, 0)} % : **H3 n'est pas validée**. Une bonne partie de cette réduction vient d'une baisse de jour, "
     f"le gain réel de nuit étant de {f(100 * (b['b'] - a['b']))} point. En revanche, entraîner sur toutes les conditions réelles porte le score nocturne de {p(a['b'])} à {p(c['b'])} %. "
     "**Des données réelles valent bien mieux que la simulation**, même si une partie de cet écart vient aussi du nombre d'images (20 000 contre 6 889). Avec toutes les conditions, la chute relative diminue encore avec la météo, mais le score de nuit n'augmente pas "
     f"({p(d['b'])} contre {p(c['b'])} %).")
w0, w1 = RS["yolo26s_bdd_640"], RS["yolo26s_bdd_640_weather"]
para(f"Sur des images dégradées par simulation, l'augmentation aide nettement : {p(w1['nuit'])} contre {p(w0['nuit'])} % de nuit et {p(w1['brouillard'])} contre {p(w0['brouillard'])} % dans le brouillard. "
     "Le modèle apprend donc à résister à nos dégradations, qui ne ressemblent pas assez à la vraie nuit. Le jeu de test ne contient que 3 images de vrai brouillard : aucune conclusion n'est possible sur ce point.")
figure("conditions_reelles.png", "mAP@0,5 selon les conditions réelles. Les classes rares varient d'un groupe à l'autre : comparer les modèles entre eux plutôt que les groupes", 16)
H("4.6 Généralisation et zero-shot", 2)
g = ZS["grounding_dino"]; ref = next(iter(ZS["reference"].values()))
ki = lambda m, q: p(D[f"{m}@kitti@640"]["AP50_par_classe"][q])
para(f"Sur KITTI, filmé en Allemagne et jamais vu à l'entraînement, les voitures restent bien détectées (AP@0,5 de {ki('yolo26s_bdd_640', 'car')} % pour YOLO26-s et {ki('rtdetr-l_bdd_640', 'car')} % pour RT-DETR-L). "
     f"Les piétons descendent à {ki('yolo26s_bdd_640', 'person')} et {ki('rtdetr-l_bdd_640', 'person')} %. Les cyclistes chutent sous 20 %, en partie parce que KITTI annote le cycliste avec son vélo, alors que BDD100K les sépare.")
para(f"Grounding DINO, sans aucun entraînement, atteint {p(g['mAP50'])} % de mAP@0,5 sur 200 images, contre {p(ref['mAP50'])} % pour YOLO26-s + météo sur les mêmes images. C'est utile pour pré-annoter une classe nouvelle, mais loin d'un modèle affiné.")

H("5. Analyse des erreurs et interprétabilité")
ty, tr, t12 = (D[k]["tide"]["dAP"] for k in (Y, RT, Y12))
para(f"L'analyse TIDE estime ce que chaque type d'erreur coûte. Pour YOLO26-s, la confusion de classe coûte le plus ({p(ty['Classe'])} points), devant la localisation ({p(ty['Localisation'])}) et les objets manqués ({p(ty['Manqué'])}). "
     f"RT-DETR-L confond moins les classes ({p(tr['Classe'])} points). Le passage en 1280 px réduit à la fois les confusions de classe ({p(t12['Classe'])} points) et les objets manqués ({p(t12['Manqué'])} points).")
figure("tide.png", "gain d'AP50 si chaque type d'erreur était corrigé", 13)
para("Les cartes Grad-CAM montrent que le classifieur regarde le pictogramme ou le premier chiffre, et non le décor. Les erreurs viennent surtout de vignettes très sombres, floues ou masquées.")
figure("gradcam_signs.png", "Grad-CAM du classifieur de panneaux : réussites en haut, erreurs en bas", 12.5)
para("Pour le détecteur, la première composante des caractéristiques (EigenCAM) s'active sur les véhicules et les piétons, mais aussi sur les textures de la route et les passages piétons. "
     "Cette carte montre ce que le réseau encode, pas ce qui décide une détection.")
figure("eigencam_detector.png", "détections (en haut) et EigenCAM (en bas) de jour, de nuit et sous la pluie", 16)

H("6. Démonstration vidéo")
sv = SY["yolo26s_bdd_1280"]
para("Trois séquences de BDD100K de 25 secondes sont fournies : jour, nuit et neige. "
     f"Le calcul complet (détection, suivi, étage 2) tourne à {f(sv['jour']['fps'], 0)}, {f(sv['nuit']['fps'], 0)} et {f(sv['neige']['fps'], 0)} images par seconde en moyenne. "
     f"Dans les scènes denses, 5 % des images dépassent cependant {f(max(v['p95_ms'] for v in sv.values()), 0)} ms. Le chiffre affiché dans les vidéos est plus bas, car l'écriture du fichier occupe aussi la machine.")
figure("demo_nuit.jpg", "extrait de la démonstration de nuit", 13)
figure("panneaux_gtsdb.jpg", "les deux étages sur des scènes allemandes de GTSDB, avec le type exact des panneaux", 15)
para("Erreurs visibles : des feux vus de côté ou de dos sont parfois classés rouges, et un objet masqué peut recevoir un nouvel identifiant, ce qui gonfle le comptage. "
     "La vitesse calculée est une vitesse apparente en pixels par seconde : sans calibration de la caméra, des km/h seraient inventés.")

H("7. Limites")
bullets("20 000 images sur 100 000 et peu d'époques : les scores sont inférieurs à ceux d'un entraînement complet.",
        "Un seul entraînement par configuration : les petits écarts, de l'ordre d'un point, ne sont pas interprétables.",
        "Les détecteurs n'ont pas reçu le même nombre d'époques.",
        "Le classifieur connaît les panneaux allemands ; sur les images américaines de BDD100K, la plupart des panneaux restent « panneau ».",
        "La qualité du suivi et du comptage n'est pas mesurée, faute de vidéos annotées.",
        "Passages piétons et marquages au sol ne sont pas couverts.")
H("8. Conclusion")
para("L'architecture en deux étages est la contribution la plus solide : elle rend reconnaissables des panneaux qui n'ont que quelques exemples. Pour les petits objets, la résolution compte plus que le choix entre convolution et Transformer. "
     "Pour la nuit, de vraies images valent mieux que la simulation. Les deux priorités suivantes seraient d'enrichir les feux orange et d'entraîner sur l'ensemble de BDD100K en 1280 px.")
H("Reproduire les résultats")
para("Le fichier README décrit l'installation. « python run_all.py » relance toutes les expériences et reprend après une interruption ; les trois notebooks relisent les résultats.")
H("Références")
for i, x in enumerate((
    "Yu et al. (2020). BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. CVPR.",
    "Ertler et al. (2020). The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale. ECCV.",
    "Stallkamp et al. (2012). Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition. Neural Networks.",
    "Geiger et al. (2012). Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite. CVPR.",
    "Ren et al. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS.",
    "Carion et al. (2020). End-to-End Object Detection with Transformers. ECCV.",
    "Zhao et al. (2024). DETRs Beat YOLOs on Real-time Object Detection. CVPR.",
    "Zhang et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV."), 1):
    para(f"[{i}] {x}").paragraph_format.space_after = Pt(2)
doc.core_properties.title, doc.core_properties.author, doc.core_properties.language = "Détection multi-classes d'objets routiers", "", "fr-FR"
for q in doc.paragraphs:
    if q.style.name == "Caption":
        q.runs[0].text = nb(q.runs[0].text)
doc.save(HERE / "Rapport_Detection_Objets_Routiers.docx")
print("ok")
