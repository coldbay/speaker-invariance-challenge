"""Fetch a five-minute CHiME mirror excerpt and a pinned CPU annotation helper.

No challenge/model baseline is selected here. Keep all output under .scratch.
The mirror is not a substitute for verifying original microphone provenance.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
import urllib.request
import wave

ROOT = Path('.scratch/chime6_alignment_20261109/sources')
MODEL_REPO = 'Xenova/wav2vec2-base-960h'
MODEL_REVISION = 'a19f851b3d42865797e410752b4c570c871e4825'
DATA_REVISION = '27dad5f3d4f99d17d5dffb6a012d1abd1c04e05f'


def bootstrap():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'aligner_model_info.json').write_text(json.dumps({'sha': MODEL_REVISION}), encoding='utf-8')
    # A viewer URL is signed/temporary. Refresh it before a missing audio fetch.
    if (ROOT/'audio/mirror_row0_first300s.wav').exists():
        return
    url = 'https://datasets-server.huggingface.co/rows?dataset=argmaxinc%2Fchime-6&config=default&split=test&offset=0&length=1'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as f:
                meta = json.load(f)
            asset = meta['rows'][0]['row']['audio'][0]['src']
            if '/'+DATA_REVISION+'/' not in asset:
                raise ValueError('Mirror revision changed: do not silently change audio sources')
            (ROOT/'argmax_rows.json').write_text(json.dumps(meta), encoding='utf-8')
            request = urllib.request.Request(asset, headers={'Range': 'bytes=0-65535'})
            with urllib.request.urlopen(request, timeout=45) as f:
                if f.status != 206:
                    raise ValueError('Server lacks range support')
                header = f.read(65536)
            (ROOT/'audio_header.bin').write_bytes(header)
            return
        except (OSError, KeyError):
            if attempt == 2:
                raise
            time.sleep(1+attempt)


def download(url, target, limit=400_000_000, headers=None):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=headers or {})
    temp = target.with_suffix(target.suffix+'.partial')
    count = 0
    with urllib.request.urlopen(request, timeout=90) as source, temp.open('wb') as dest:
        while chunk := source.read(1_048_576):
            count += len(chunk)
            if count > limit:
                raise ValueError('Download exceeds intended size')
            dest.write(chunk)
    temp.replace(target)


def fetch_audio():
    if (ROOT/'audio/mirror_row0_first300s.wav').exists():
        return
    meta = json.loads((ROOT/'argmax_rows.json').read_text())
    url = meta['rows'][0]['row']['audio'][0]['src']
    header = (ROOT/'audio_header.bin').read_bytes()
    # Validate observed WAV layout before deriving byte ranges.
    if header[:4] != b'RIFF' or header[8:16] != b'WAVEfmt ' or header[36:40] != b'data':
        raise ValueError('Unexpected WAV layout; do not guess a byte offset')
    codec, channels, rate, byte_rate, block, bits = struct.unpack('<HHIIHH', header[20:36])
    if (codec, channels, rate, byte_rate, block, bits) != (1, 1, 16000, 32000, 2, 16):
        raise ValueError('Unexpected WAV encoding')
    target = ROOT/'audio'/'mirror_row0_first300s.wav'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        size = 300*byte_rate
        req = urllib.request.Request(url, headers={'Range': f'bytes=44-{44+size-1}'})
        with urllib.request.urlopen(req, timeout=90) as r:
            if r.status != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes 44-{44+size-1}/'):
                raise ValueError('Audio server did not honor exact range')
            samples = r.read(size+1)
        if len(samples) != size:
            raise ValueError('Truncated or excessive ranged audio')
        with wave.open(str(target), 'wb') as out:
            out.setnchannels(channels); out.setsampwidth(2); out.setframerate(rate)
            out.writeframes(samples)
    print('audio excerpt ready', target.stat().st_size, flush=True)


def fetch_model():
    revision = json.loads((ROOT/'aligner_model_info.json').read_text())['sha']
    folder = ROOT/'alignment_helper'
    for name in ['config.json', 'preprocessor_config.json', 'vocab.json', 'README.md', 'onnx/model.onnx']:
        download(f'https://huggingface.co/{MODEL_REPO}/resolve/{revision}/{name}', folder/name)
        print('helper ready', name, (folder/name).stat().st_size, flush=True)


def main():
    bootstrap()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(fetch_audio), pool.submit(fetch_model)]:
            future.result()
    files = []
    for folder in [ROOT/'audio', ROOT/'alignment_helper']:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                h = hashlib.sha256()
                with path.open('rb') as f:
                    while chunk := f.read(1_048_576): h.update(chunk)
                files.append({'path': str(path.relative_to(ROOT)), 'size': path.stat().st_size, 'sha256': h.hexdigest()})
    manifest = {'audio_dataset': 'argmaxinc/chime-6', 'audio_revision': DATA_REVISION,
                'audio_row': 0, 'audio_seconds': [0, 300], 'audio_range': '44-9600043',
                'audio_mic_provenance': 'not_verified_against_official_waveforms',
                'session_match': 'S01 from first three reference transcripts/timestamps/speakers; not waveform identity proof',
                'model': MODEL_REPO,
                'model_revision': json.loads((ROOT/'aligner_model_info.json').read_text())['sha'],
                'purpose': 'provisional_annotation_helper_not_leaderboard_baseline', 'files': files}
    (ROOT/'pilot_source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
