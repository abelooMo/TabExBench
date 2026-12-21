"""Download and verify the extra checkpoints from their pinned revisions."""
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def fetch(manifest='extra_weights.json',directory='runs/extra'):
    root = Path(directory)
    root.mkdir(parents=True,exist_ok=True)
    for name,meta in json.loads(Path(manifest).read_text()).items():
        target = root/name
        if target.exists():
            if checksum(target)!=meta['sha256']:
                raise ValueError(f'Unexpected existing checkpoint: {name}')
            continue
        url = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{meta.get('file',name)}"
        temp = target.with_suffix('.part')
        with urlopen(url,timeout=180) as stream, temp.open('wb') as out:
            copyfileobj(stream,out)
        if checksum(temp)!=meta['sha256']:
            raise ValueError(f'Unexpected download: {name}')
        temp.replace(target)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--research',action='store_true',help='Include v0.19 after reviewing the model licenses')
    args = parser.parse_args()
    if args.research:
        fetch('research_weights.json','runs/newfm')
    fetch()
    fetch('fm_weights.json','runs/newfm')
