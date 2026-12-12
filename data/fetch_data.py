"""Downloads the graphs and cascades used in the paper from their original sources into reachnet/data/ (graphs of
the IMGNN benchmark, LiveJournal, Twitter) and third_party/src (via fetch_baselines.py: DeepIM data files, HIM
graphs, MS-HGAT cascades). Nothing is redistributed in this repository.

usage: python data/fetch_data.py [--large]      (--large also downloads Pokec, LiveJournal and Twitter, about 6 GB)"""
import os, sys, shutil, urllib.request, argparse

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'reachnet', 'data'); TP = os.path.join(ROOT, 'third_party', 'src')
LARGE = {
    'pokec.txt.gz': 'https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz',
    'livejournal-groupmemberships.tar.bz2': 'http://konect.cc/files/download.tsv.livejournal-groupmemberships.tar.bz2',
    'twitter-2010.txt.gz': 'https://snap.stanford.edu/data/twitter-2010.txt.gz',
}


def download(url, dst):
    if os.path.exists(dst):
        print('present:', dst); return
    print('downloading', url)
    with urllib.request.urlopen(url) as r, open(dst + '.part', 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 22)
    os.replace(dst + '.part', dst)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--large', action='store_true'); a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if not os.path.isdir(os.path.join(TP, 'imgnn')):
        sys.exit('run third_party/fetch_baselines.py first (the small graphs come with the baseline repositories)')
    # IMGNN benchmark: CA-GrQc, Cora_ML (IMGNN's file) and YouTube from the IMGNN repository
    src = os.path.join(TP, 'imgnn', 'imgnnv2', 'data')
    for f, g in (('CA-GrQc.txt', 'CA-GrQc.txt'), ('cora_ml.txt', 'cora_imgnn.txt'), ('youtube.txt', 'youtube.txt')):
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(DATA, g))
    if not os.path.exists(os.path.join(DATA, 'youtube.txt')) and os.path.exists(os.path.join(src, 'youtube.zip')):
        shutil.unpack_archive(os.path.join(src, 'youtube.zip'), DATA)
    # NetScience and Cora_ML of the IMGNN benchmark: adjacency of the DeepIM data files (read by rn.graph)
    os.makedirs(os.path.join(DATA, 'deepim'), exist_ok=True)
    for f in os.listdir(os.path.join(TP, 'DeepIM', 'data')):
        if f.endswith('.SG'):
            shutil.copyfile(os.path.join(TP, 'DeepIM', 'data', f), os.path.join(DATA, 'deepim', f))
    # cascades of the real-cascade experiment (MS-HGAT data: Christianity, Android, Douban, Twitter)
    cas = os.path.join(DATA, 'cascades')
    if not os.path.isdir(cas):
        shutil.copytree(os.path.join(TP, 'MS-HGAT', 'data'), cas)
    if a.large:
        for f, url in LARGE.items():
            download(url, os.path.join(DATA, f))
    print('data in', DATA, '; HIM graphs are read from', os.path.join(TP, 'HIM'))
