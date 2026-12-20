"""Download and verify the extra checkpoints from their pinned revisions."""
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


def fetch():
    root = Path('runs/extra')
    root.mkdir(parents=True,exist_ok=True)
    for name,meta in json.loads(Path('extra_weights.json').read_text()).items():
        target = root/name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest()!=meta['sha256']:
                raise ValueError(f'Unexpected existing checkpoint: {name}')
            continue
        url = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{name}"
        temp = target.with_suffix('.part')
        with urlopen(url,timeout=180) as stream, temp.open('wb') as out:
            copyfileobj(stream,out)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError(f'Unexpected download: {name}')
        temp.replace(target)


if __name__=='__main__':
    fetch()
