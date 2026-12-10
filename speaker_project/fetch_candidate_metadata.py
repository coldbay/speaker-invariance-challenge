"""Fetch annotation-only sources for a private, version-pinned feasibility audit.

No audio, model weights, participant credentials, or challenge-only Dev-set-2.
Raw annotations and receipts default to the git-ignored .scratch directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


HF_REPO = 'microsoft/NOTSOFAR'
SUBSETS = {
    'train': 'benchmark-datasets/train_set/240825.1_train',
    'dev': 'benchmark-datasets/dev_set/240825.1_dev1',
    'eval': 'benchmark-datasets/eval_set/240825.1_eval_full_with_GT',
}
ANNOTATIONS = {'gt_transcription.json', 'gt_meeting_metadata.json', 'devices.json'}
CHIME_URL = 'https://www.openslr.org/resources/150/'
MAX_RESPONSE = 12_000_000


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def request(url):
    for attempt in range(4):
        try:
            req = Request(url, headers={'User-Agent': 'speaker-invariance-metadata-audit/1'})
            with urlopen(req, timeout=40) as response:
                data = response.read(MAX_RESPONSE+1)
                if len(data) > MAX_RESPONSE:
                    raise ValueError('Annotation response exceeds size limit')
                return data, dict(response.headers)
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(1+attempt*2)


def receipt(path, url, data, root):
    return {'path': path.relative_to(root).as_posix(), 'source_url': url,
            'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def tree(revision, folder):
    base = f'https://huggingface.co/api/datasets/{HF_REPO}/tree/{revision}/'
    url = base+quote(folder, safe='/')+'?'+urlencode({'recursive': 'true', 'limit': 1000})
    rows = []
    for _ in range(100):
        data, headers = request(url)
        rows.extend(json.loads(data))
        link = next((value for key, value in headers.items() if key.lower() == 'link'), '')
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        if not match:
            return rows
        url = match.group(1)
        if not url.startswith(base):
            raise ValueError('Unexpected pagination host or revision')
    raise ValueError('Unexpectedly many metadata index pages')


def fetch_notsofar(root, workers, requested_revision=None):
    info_path = root/'notsofar_repo_info.json'
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding='utf-8'))
        if requested_revision and requested_revision != info['sha']:
            raise ValueError('Requested revision differs from cached metadata; use another output folder')
    else:
        info = ({'id': HF_REPO, 'sha': requested_revision} if requested_revision else
                json.loads(request(f'https://huggingface.co/api/datasets/{HF_REPO}')[0]))
        write_json(info_path, info)
    revision = info['sha']
    records, pending = [], []
    for split, folder in SUBSETS.items():
        index_path = root/f'notsofar_{split}_index.json'
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding='utf-8'))
            if index['revision'] != revision or index['folder'] != folder:
                raise ValueError('Cached index does not match pinned source')
            rows = index['entries']
        else:
            rows = tree(revision, folder)
            write_json(index_path, {'revision': revision, 'folder': folder, 'entries': rows})
        selected = [row for row in rows if row['type'] == 'file'
                    and Path(row['path']).name in ANNOTATIONS]
        print(f'NOTSOFAR {split}: indexed {len(rows)} entries; {len(selected)} annotation files', flush=True)
        for row in selected:
            relative = Path(row['path']).relative_to(folder)
            path = root/'notsofar'/split/relative
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('Annotation path escapes the output folder')
            url = f'https://huggingface.co/datasets/{HF_REPO}/resolve/{revision}/'+quote(row['path'], safe='/')
            pending.append((path, url, row['size']))

    def fetch_one(item):
        path, url, size = item
        if path.exists() and path.stat().st_size == size:
            data = path.read_bytes()
        else:
            data = request(url)[0]
            if len(data) != size:
                raise ValueError('Annotation length mismatch: '+str(path))
            json.loads(data)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        json.loads(data)
        return receipt(path, url, data, root)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_one, item) for item in pending]
        for number, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if number % 30 == 0 or number == len(futures):
                print(f'NOTSOFAR: {number}/{len(futures)} annotations saved', flush=True)
    license_path = root/'notsofar_LICENSE.txt'
    license_url = f'https://huggingface.co/datasets/{HF_REPO}/resolve/{revision}/LICENSE.txt'
    data = request(license_url)[0]
    license_path.write_bytes(data)
    records.append(receipt(license_path, license_url, data, root))
    return {'dataset': HF_REPO, 'revision': revision, 'subsets': SUBSETS,
            'files': sorted(records, key=lambda item: item['path'])}


def fetch_chime(root):
    records = []
    for filename in ('CHiME6_transcriptions.tar.gz', 'LICENSE.txt'):
        path = root/('chime6_'+filename)
        url = CHIME_URL+filename
        data = path.read_bytes() if path.exists() else request(url)[0]
        path.write_bytes(data)
        records.append(receipt(path, url, data, root))
    print('CHiME-6: annotation archive and license saved', flush=True)
    return {'dataset': 'OpenSLR/150/CHiME-6', 'files': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('.scratch/dataset_audit_20261106/sources'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--notsofar-revision', help='Pinned Hugging Face commit; recorded in source manifest')
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error('--workers must be between 1 and 12')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'annotations_only_no_audio_no_models', 'sources': []}
    manifest['sources'].append(fetch_chime(args.output))
    write_json(args.output/'source_manifest.json', manifest)
    manifest['sources'].append(fetch_notsofar(args.output, args.workers, args.notsofar_revision))
    write_json(args.output/'source_manifest.json', manifest)
    print('Source manifest saved', flush=True)


if __name__ == '__main__':
    main()
