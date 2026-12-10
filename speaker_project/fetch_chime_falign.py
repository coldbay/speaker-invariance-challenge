"""Download published CHiME-6 alignment intervals, never audio or ASR weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from fetch_candidate_metadata import request, write_json


REPO = 'chimechallenge/CHiME6_falign'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.scratch/chime6_alignment_20261109/sources'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output/'falign_tree.json'
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding='utf-8'))
    else:
        revision = json.loads(request(f'https://api.github.com/repos/{REPO}/commits/main')[0])['sha']
        tree = json.loads(request(f'https://api.github.com/repos/{REPO}/git/trees/{revision}?recursive=1')[0])
        index = {'revision': revision, 'tree': tree['tree']}
        write_json(index_path, index)
    revision = index['revision']
    entries = [e for e in index['tree'] if e['type'] == 'blob'
               and (e['path'].endswith('.json') or e['path'] == 'README.md')]

    def download(entry):
        path = args.output/'falign'/entry['path']
        if not path.resolve().is_relative_to(args.output.resolve()):
            raise ValueError('Output path escapes private source directory')
        url = f'https://raw.githubusercontent.com/{REPO}/{revision}/{entry["path"]}'
        data = path.read_bytes() if path.exists() else request(url)[0]
        if len(data) != entry['size']:
            raise ValueError('Length mismatch: '+entry['path'])
        # Validate the Git blob object, as well as recording a SHA256 receipt.
        blob = b'blob '+str(len(data)).encode()+b'\0'+data
        if hashlib.sha1(blob).hexdigest() != entry['sha']:
            raise ValueError('Git object mismatch: '+entry['path'])
        if path.suffix == '.json':
            json.loads(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {'path': path.relative_to(args.output).as_posix(), 'source_url': url,
                'bytes': len(data), 'git_blob_sha': entry['sha'],
                'sha256': hashlib.sha256(data).hexdigest()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, entries))
    write_json(args.output/'falign_manifest.json', {'repository': REPO, 'revision': revision,
                                                  'scope': 'published_segmentation_only', 'files': files})
    print(json.dumps({'revision': revision, 'files': len(files),
                      'bytes': sum(f['bytes'] for f in files)}))


if __name__ == '__main__':
    main()
