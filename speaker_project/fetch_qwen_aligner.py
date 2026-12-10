"""Fetch pinned official native Qwen aligner; no remote model code is run."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = 'Qwen/Qwen3-ForcedAligner-0.6B-hf'
REVISION = 'c07281df297b9905d24a508279258cccf987a064'
ROOT = Path('.scratch/chime6_second_aligner_20261110')


def main():
    source, output = ROOT/'sources', ROOT/'model'
    source.mkdir(parents=True, exist_ok=True); output.mkdir(exist_ok=True)
    metadata_path = source/'Qwen__Qwen3-ForcedAligner-0.6B-hf_info.json'
    if not metadata_path.exists():
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=30) as response:
            metadata_path.write_bytes(response.read(2000000))
    info = json.loads(metadata_path.read_text())
    if info['sha'] != REVISION:
        raise ValueError('Unexpected Qwen model revision')

    def fetch(entry):
        name = entry['rfilename']
        if Path(name).name != name:
            raise ValueError('Unexpected nested model artifact')
        path = output/name
        if not path.exists():
            url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
            temporary, count, reported = path.with_suffix(path.suffix+'.partial'), 0, 0
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as target:
                while data := response.read(1048576):
                    count += len(data)
                    if count > entry['size']:
                        raise ValueError('Model artifact exceeds pinned length')
                    target.write(data)
                    if count-reported >= 128*1048576:
                        reported = count; print(name, f'{count/1048576:.0f} MiB', flush=True)
            if count != entry['size']:
                raise ValueError('Truncated model artifact')
            temporary.replace(path)
        if path.stat().st_size != entry['size']:
            raise ValueError('Cached artifact has unexpected length')
        sha, blob = hashlib.sha256(), hashlib.sha1(b'blob '+str(path.stat().st_size).encode()+b'\0')
        with path.open('rb') as file:
            while data := file.read(1048576): sha.update(data); blob.update(data)
        if entry.get('lfs'):
            if sha.hexdigest() != entry['lfs']['sha256']:
                raise ValueError('Official LFS SHA256 mismatch')
        elif blob.hexdigest() != entry['blobId']:
            raise ValueError('Official Git blob mismatch')
        print('verified', name, flush=True)
        return {'path': name, 'bytes': path.stat().st_size, 'sha256': sha.hexdigest(),
                'source_url': f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'}

    entries = [e for e in info['siblings'] if e['rfilename'] != '.gitattributes']
    with ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(fetch, entries))
    (ROOT/'model_manifest.json').write_text(json.dumps({'repo': REPO, 'revision': REVISION,
        'files': files, 'remote_code_required': False, 'purpose': 'annotation_validation_not_leaderboard_baseline'}, indent=2))


if __name__ == '__main__':
    main()
