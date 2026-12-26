"""Téléchargement des datasets depuis leurs sources officielles.

Les archives BDD100K / KITTI / GTSDB acceptent les requêtes HTTP partielles : on lit
l'index du zip à distance puis on ne télécharge que les fichiers utiles.

    python -m data.download_datasets bdd --n-train 20000 --n-val 2000
    python -m data.download_datasets gtsrb gtsdb kitti video

MTSD exige un compte Mapillary : le télécharger à la main sur mapillary.com/dataset,
le décompresser dans datasets/raw/mtsd, puis `python -m data.convert_to_yolo mtsd`.
"""
import argparse
import io
import random
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

from config import RAW, SEED

BDD = "http://128.32.162.150/bdd100k/"   # serveur de téléchargement officiel (Berkeley)
KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
GTSDB = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
GTSRB = "https://huggingface.co/datasets/bazyl/GTSRB/resolve/main/data/"
_local = threading.local()


def _get(url, start, end, tries=6):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    for k in range(tries):
        try:
            r = _local.s.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(1.5 ** k)
    raise IOError(f"échec {url} [{start}-{end}]")


class _RangeFile(io.RawIOBase):
    """Fichier distant en lecture seule, pour lire l'index avec zipfile."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=60, allow_redirects=True).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        d = _get(self.url, self.pos, min(self.pos + len(b), self.size) - 1)
        b[: len(d)] = d
        self.pos += len(d)
        return len(d)


class RemoteZip:
    def __init__(self, url):
        self.url = url
        self.file = _RangeFile(url)
        with zipfile.ZipFile(io.BufferedReader(self.file, 1 << 20)) as z:
            self.infos = {i.filename: i for i in z.infolist() if not i.is_dir()}

    def read(self, name):
        i = self.infos[name]
        end = min(i.header_offset + 30 + len(name.encode()) + 256 + i.compress_size, self.file.size) - 1
        raw = _get(self.url, i.header_offset, end)
        n, m = struct.unpack("<HH", raw[26:30])
        body = raw[30 + n + m: 30 + n + m + i.compress_size]
        out = body if i.compress_type == 0 else zlib.decompress(body, -15)
        if zlib.crc32(out) != i.CRC:
            raise IOError(f"CRC invalide : {name}")
        return out

    def fetch(self, names, dest, workers=8):
        """names : {nom dans le zip: chemin relatif de sortie}. Reprend là où il s'est arrêté."""
        def one(item):
            src, rel = item
            out = dest / rel
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                data = self.read(src)
                tmp = out.with_name(out.name + ".part")
                tmp.write_bytes(data)
                tmp.replace(out)
        with ThreadPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(one, names.items()), 1):
                if k % 500 == 0 or k == len(names):
                    print(f"  {dest.name}: {k}/{len(names)}", flush=True)


def bdd(a):
    images, labels = RemoteZip(BDD + "bdd100k_images_100k.zip"), RemoteZip(BDD + "bdd100k_labels.zip")
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        ids = sorted(x.split("/")[-1][:-4] for x in images.infos
                     if x.startswith(f"100k/{split}/") and x.endswith(".jpg"))
        ids = [i for i in ids if f"100k/{split}/{i}.json" in labels.infos]
        random.Random(SEED).shuffle(ids)
        ids = ids[:n]                       # un n plus grand contient toujours le plus petit
        with ThreadPoolExecutor(2) as ex:   # images et étiquettes en parallèle
            jobs = [ex.submit(images.fetch, {f"100k/{split}/{i}.jpg": f"images/{split}/{i}.jpg" for i in ids}, RAW / "bdd"),
                    ex.submit(labels.fetch, {f"100k/{split}/{i}.json": f"labels/{split}/{i}.json" for i in ids}, RAW / "bdd")]
            [j.result() for j in jobs]


def gtsrb(a):
    out = RAW / "gtsrb"
    out.mkdir(exist_ok=True)
    for name, f in (("train", "train-00000-of-00001-dc762c064c221993.parquet"),
                    ("test", "test-00000-of-00001-747a54d4a6461a97.parquet")):
        p = out / f"{name}.parquet"
        if not p.exists():
            r = requests.get(GTSRB + f, timeout=600)
            r.raise_for_status()
            p.write_bytes(r.content)
        csv = out / f"{name}.csv"                  # contient le nom de fichier, donc le numéro de piste
        if not csv.exists():
            r = requests.get(GTSRB.replace("/data/", "/") + f"{name.capitalize()}.csv", timeout=120)
            r.raise_for_status()
            csv.write_bytes(r.content)
        print("  gtsrb:", p.name, p.stat().st_size // 10**6, "Mo", flush=True)


def gtsdb(a):
    """GTSDB : 900 scènes complètes annotées avec les 43 classes de GTSRB (mêmes auteurs)."""
    z = RemoteZip(GTSDB)
    keep = {n: n.split("/")[-1] for n in z.infos
            if n.count("/") == 1 and (n.endswith(".ppm") or n.endswith("gt.txt"))}
    z.fetch(keep, RAW / "gtsdb")


def kitti(a):
    img, lab = RemoteZip(KITTI + "data_object_image_2.zip"), RemoteZip(KITTI + "data_object_label_2.zip")
    ids = random.Random(SEED).sample(range(7481), a.n_kitti)
    lab.fetch({f"training/label_2/{i:06d}.txt": f"labels/{i:06d}.txt" for i in ids}, RAW / "kitti")
    img.fetch({f"training/image_2/{i:06d}.png": f"images/{i:06d}.png" for i in ids}, RAW / "kitti")


def video(a):
    z = RemoteZip(BDD + "bdd100k_videos.zip")
    names = sorted(n for n in z.infos if "/val/" in n and n.endswith(".mov"))
    ids = {p.stem for p in (RAW / "bdd/images/val").glob("*.jpg")}
    names = [n for n in names if n.split("/")[-1][:-4] in ids][: a.n_videos]
    z.fetch({n: n.split("/")[-1] for n in names}, RAW / "videos", workers=4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=["bdd", "gtsrb", "gtsdb", "kitti", "video"])
    p.add_argument("--n-train", type=int, default=20000, help="20000 = version légère du sujet")
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--n-kitti", type=int, default=500)
    p.add_argument("--n-videos", type=int, default=4)
    a = p.parse_args()
    for d in a.datasets:
        print("==", d, flush=True)
        globals()[d](a)
