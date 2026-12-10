"""Verify official Parakeet HF artifacts in a workspace-local folder."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

from evaluation_io import read, save, sha


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True); args = p.parse_args()
    metadata_path = args.root/'hf_metadata.json'; metadata = read(metadata_path)
    if metadata['id'] != 'nvidia/parakeet-tdt-0.6b-v3': raise ValueError('Unexpected reference model')
    names = {'README.md','config.json','generation_config.json','processor_config.json','tokenizer.json','tokenizer_config.json','model.safetensors'}
    selected = [e for e in metadata['siblings'] if e['rfilename'] in names]
    if {e['rfilename'] for e in selected} != names: raise ValueError('Missing expected HF model files')
    model = args.root/'model'; model.mkdir(exist_ok=True); receipts = []
    needed = sum(e['size'] for e in selected if not (model/e['rfilename']).exists())
    if shutil.disk_usage(args.root).free < needed+2*1024**3: raise OSError('Insufficient disk headroom')
    for entry in selected:
        name = entry['rfilename']; path = model/name
        url = f'https://huggingface.co/{metadata["id"]}/resolve/{metadata["sha"]}/{name}'
        if not path.exists():
            partial = path.with_suffix(path.suffix+'.partial'); size = 0; progress = 0
            with urlopen(url, timeout=60) as source, partial.open('wb') as output:
                while chunk := source.read(8*1024*1024):
                    size += len(chunk)
                    if size > entry['size']: raise ValueError('Download exceeded pinned size')
                    output.write(chunk)
                    if size-progress >= 256*1024*1024:
                        print(name, size, '/',entry['size'],flush=True);progress=size
            if size != entry['size']: raise ValueError('Incomplete download')
            check = partial
        else: check = path
        digest = sha(check)
        if check.stat().st_size != entry['size']: raise ValueError('Wrong model size')
        if entry.get('lfs'):
            if digest != entry['lfs']['sha256']: raise ValueError('Official LFS SHA256 differs')
        else:
            content = check.read_bytes(); blob = hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
            if blob != entry['blobId']: raise ValueError('Official Git blob differs')
        if check != path: check.replace(path)
        receipts.append({'file': name, 'bytes': entry['size'], 'sha256': digest, 'url': url})
        print('Verified',name,entry['size'],flush=True)
    save(args.root/'download_manifest.json', {'model': metadata['id'], 'revision': metadata['sha'],
        'hf_metadata_sha256': sha(metadata_path), 'files': receipts, 'downloaded_bytes': sum(r['bytes'] for r in receipts),
        'purpose': 'Independent ASR reference on existing public audio; not a fixed integrated challenge baseline'})


if __name__ == '__main__': main()
