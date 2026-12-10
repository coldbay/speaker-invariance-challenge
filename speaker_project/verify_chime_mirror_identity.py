"""Verify a downloaded pinned mirror Parquet against official source WAV MD5.

No speech recognition or inferred microphone assignment is used in this check.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import wave
import urllib.request

import pyarrow.parquet as pq

from fetch_chime_official_pilot import expected_checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    root = Path('.scratch/chime6_sync_20261110/sources')
    parquet = root/'argmax_S01.parquet'
    if not parquet.exists():
        if not args.download:
            raise ValueError('Pinned mirror Parquet is missing; use --download to fetch it')
        root.mkdir(parents=True, exist_ok=True)
        url = ('https://huggingface.co/datasets/argmaxinc/chime-6/resolve/'
               '27dad5f3d4f99d17d5dffb6a012d1abd1c04e05f/data/test-00000-of-00002.parquet')
        temporary, count = parquet.with_suffix('.partial'), 0
        with urllib.request.urlopen(url, timeout=45) as source, temporary.open('wb') as destination:
            while chunk := source.read(1048576):
                count += len(chunk)
                if count > 305003400:
                    raise ValueError('Unexpected pinned mirror size')
                destination.write(chunk)
        if count != 305003400:
            raise ValueError('Incomplete pinned mirror download')
        temporary.replace(parquet)
    if parquet.stat().st_size != 305003400:
        raise ValueError('Unexpected pinned Parquet length')
    # ParquetFile retains the struct, unlike read_table's leaf projection.
    row = pq.ParquetFile(parquet).read(columns=['audio']).to_pylist()[0]['audio']
    blob, name = row['bytes'], row['path']
    if name != 'S01_U02.CH1.wav':
        raise ValueError('Unexpected mirror source microphone')
    expected = expected_checksums(root/'synchronisation/audio_md5sums.txt')[name]
    actual = hashlib.md5(blob).hexdigest()
    with wave.open(io.BytesIO(blob)) as source:
        params = (source.getnchannels(), source.getsampwidth(), source.getframerate())
        frames = source.getnframes(); pcm = source.readframes(300*16000)
    with wave.open('.scratch/chime6_alignment_20261109/sources/audio/mirror_row0_first300s.wav') as excerpt:
        old_pcm = excerpt.readframes(excerpt.getnframes())
    sha256 = hashlib.sha256()
    with parquet.open('rb') as f:
        while chunk := f.read(1048576): sha256.update(chunk)
    result = {'dataset': 'argmaxinc/chime-6', 'revision': '27dad5f3d4f99d17d5dffb6a012d1abd1c04e05f',
              'audio_path': name, 'full_wav_bytes': len(blob), 'wav_params': params,
              'source_frames': frames, 'source_seconds': frames/16000,
              'actual_md5': actual, 'official_expected_md5': expected,
              'official_full_wav_md5_matches': actual == expected,
              'existing_300s_pcm_exactly_matches_original': pcm == old_pcm,
              'parquet_sha256': sha256.hexdigest(),
              'microphone_and_existing_excerpt_identity_verified': actual == expected and pcm == old_pcm,
              'scope': 'exact identity with official corrected WAV; not proof of residual sample synchronization'}
    (root/'S01_mirror_identity.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if not result['microphone_and_existing_excerpt_identity_verified']:
        raise ValueError('Mirror does not match the official corrected signal')


if __name__ == '__main__':
    main()
