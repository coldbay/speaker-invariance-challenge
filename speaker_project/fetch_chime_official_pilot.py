"""Stream official dev audio, verify full-member MD5, retain small WAV excerpts.

No full archive or full-length WAV is saved. Stop after the first personal
microphone encountered in dev and a fixed far-field channel for that session.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time
import urllib.request
import wave


SYNC_REVISION = 'f23a9005913bf143043b40c63182d0e47c40ae38'


def bootstrap_sources(source):
    """Pin verification metadata; do not execute downloaded repository code."""
    source.mkdir(parents=True, exist_ok=True)
    receipt_path = source/'sync_source_manifest.json'
    if not receipt_path.exists():
        names = ['README.md', 'audio_md5sums.txt', 'chime6_audio_edits.json',
                 'correct_transcript_for_clock_drift.py', 'correct_signals_for_clock_drift.py']
        def fetch(name):
            url = f'https://raw.githubusercontent.com/chimechallenge/chime6-synchronisation/{SYNC_REVISION}/{name}'
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(2000001)
            if len(data) > 2000000:
                raise ValueError('Unexpected verification metadata size')
            path = source/'synchronisation'/name
            path.parent.mkdir(exist_ok=True); path.write_bytes(data)
            return {'path': 'synchronisation/'+name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = list(pool.map(fetch, names))
        receipt_path.write_text(json.dumps({'repo': 'chimechallenge/chime6-synchronisation',
                                            'revision': SYNC_REVISION, 'files': files}, indent=2))
    receipt = json.loads(receipt_path.read_text())
    if receipt['revision'] != SYNC_REVISION:
        raise ValueError('Unexpected official verification metadata revision')
    for entry in receipt['files']:
        if hashlib.sha256((source/entry['path']).read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Verification metadata was modified')
    prefix_receipt = source/'dev_prefix_receipt.json'
    if not prefix_receipt.exists():
        url = 'https://openslr.trmal.net/resources/150/CHiME6_dev.tar.gz'
        with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}), timeout=30) as response:
            if response.status != 206 or len(response.read(2)) != 1:
                raise ValueError('Official archive does not support bounded ranges')
            metadata = {'url': url, 'etag': response.headers.get('ETag'),
                        'content_range': response.headers.get('Content-Range'), 'http_status': 206}
        prefix_receipt.write_text(json.dumps(metadata, indent=2))


class HTTPRangeReader:
    """Ordered gzip prefix backed by bounded parallel, version-checked ranges."""
    def __init__(self, metadata, limit, cache, workers=12, chunk_size=1048576):
        self.metadata, self.limit, self.cache = metadata, limit, cache
        self.workers, self.chunk_size = workers, chunk_size
        self.position, self.pending, self.buffer, self.buffer_index = 0, {}, b'', -1
        self.pool = ThreadPoolExecutor(max_workers=workers)
        cache.mkdir(parents=True, exist_ok=True)
        stamp = cache/'source.json'
        version = {'url': metadata['url'], 'etag': metadata['etag'], 'chunk_bytes': chunk_size}
        if stamp.exists() and json.loads(stamp.read_text()) != version:
            raise ValueError('Cached range source differs')
        stamp.write_text(json.dumps(version, indent=2))

    def fetch(self, index):
        first, last = index*self.chunk_size, min(self.limit, (index+1)*self.chunk_size)-1
        path = self.cache/f'{index:05d}.bin'
        if path.exists():
            data = path.read_bytes()
            if len(data) != last-first+1:
                raise ValueError('Invalid cached range length')
            return data
        for attempt in range(3):
            try:
                mirrors = [self.metadata['url'],
                           'https://openslr.magicdatatech.com/resources/150/CHiME6_dev.tar.gz',
                           'https://www.openslr.org/resources/150/CHiME6_dev.tar.gz']
                req = urllib.request.Request(mirrors[(index+attempt) % len(mirrors)], headers={
                    'Range': f'bytes={first}-{last}', 'User-Agent': 'speaker-invariance-official-pilot/1'})
                with urllib.request.urlopen(req, timeout=40) as response:
                    content_range = response.headers.get('Content-Range', '')
                    if (response.status != 206 or response.headers.get('ETag') != self.metadata['etag']
                            or not content_range.startswith(f'bytes {first}-{last}/')):
                        raise ValueError('Unexpected official HTTP range/version')
                    data = response.read(last-first+2)
                if len(data) != last-first+1:
                    raise ValueError('Incomplete official HTTP range')
                temporary = path.with_suffix('.partial')
                temporary.write_bytes(data); temporary.replace(path)
                return data
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt+1)

    def read(self, size=-1):
        size = min(size if size >= 0 else self.chunk_size, self.limit-self.position)
        chunks = []
        while size > 0:
            index, offset = divmod(self.position, self.chunk_size)
            for number in range(index, min((self.limit+self.chunk_size-1)//self.chunk_size,
                                           index+self.workers)):
                if number not in self.pending and number != self.buffer_index:
                    self.pending[number] = self.pool.submit(self.fetch, number)
            if index != self.buffer_index:
                self.buffer = self.pending.pop(index).result()
                self.buffer_index = index
            amount = min(size, len(self.buffer)-offset)
            if amount <= 0:
                raise ValueError('Empty range before intended end')
            chunks.append(self.buffer[offset:offset+amount])
            size -= amount; self.position += amount
        return b''.join(chunks)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


class BoundedReader:
    def __init__(self, response, limit, seconds):
        self.response, self.limit, self.seconds = response, limit, seconds
        self.count, self.started, self.last_report = 0, time.monotonic(), 0

    def read(self, size=-1):
        if time.monotonic()-self.started > self.seconds:
            raise TimeoutError('Pilot archive scan exceeded time budget')
        if self.count >= self.limit:
            raise ValueError('Pilot archive scan reached byte budget')
        size = min(size if size >= 0 else 1048576, self.limit-self.count)
        data = self.response.read(size)
        self.count += len(data)
        if self.count-self.last_report >= 32*1048576:
            self.last_report = self.count
            print(f'archive read {self.count/1048576:.1f} MiB', flush=True)
        return data


def expected_checksums(path):
    result = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            result[Path(parts[1]).name] = parts[0]
    return result


def extract_prefix(member_file, size, target, seconds, expected_md5):
    first = member_file.read(min(65536, size))
    with wave.open(io.BytesIO(first), 'rb') as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        source_frames = wav.getnframes()
    if rate != 16000 or width != 2 or channels not in (1, 2):
        raise ValueError('Unexpected official WAV encoding')
    # Keep enough header allowance as well as the required PCM samples.
    keep = seconds*rate*channels*width+65536
    prefix, md5, count = bytearray(first), hashlib.md5(first), len(first)
    while chunk := member_file.read(1048576):
        md5.update(chunk)
        if len(prefix) < keep:
            prefix.extend(chunk[:keep-len(prefix)])
        count += len(chunk)
    if count != size or md5.hexdigest() != expected_md5:
        raise ValueError('Official full WAV length/MD5 mismatch; discard excerpt')
    with wave.open(io.BytesIO(prefix), 'rb') as wav:
        pcm = wav.readframes(seconds*rate)
    if len(pcm) != seconds*rate*channels*width:
        raise ValueError('Official excerpt is shorter than requested')
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), 'wb') as wav:
        wav.setnchannels(channels); wav.setsampwidth(width); wav.setframerate(rate); wav.writeframes(pcm)
    return {'path': str(target), 'excerpt_start_seconds': 0, 'excerpt_seconds': seconds,
            'channels': channels, 'sample_rate': rate, 'sample_width': width,
            'source_frames': source_frames, 'source_seconds': source_frames/rate,
            'source_bytes': count, 'source_md5': md5.hexdigest(), 'official_md5_matches': True,
            'excerpt_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.scratch/chime6_sync_20261110'))
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--max-compressed-mb', type=int, default=4096)
    parser.add_argument('--max-elapsed-seconds', type=int, default=900)
    args = parser.parse_args()
    source, out = args.root/'sources', args.root/'audio'
    bootstrap_sources(source)
    metadata = json.loads((source/'dev_prefix_receipt.json').read_text())
    checksums = expected_checksums(source/'synchronisation/audio_md5sums.txt')
    limit = args.max_compressed_mb*1048576
    records, scanned, near_found, far_found, near_session = [], [], False, False, None
    response = HTTPRangeReader(metadata, limit, source/'dev_archive_ranges_1m')
    try:
        reader = BoundedReader(response, limit, args.max_elapsed_seconds)
        try:
            with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1048576) as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    scanned.append({'member': member.name, 'bytes': member.size})
                    print('member', name, member.size, flush=True)
                    # Choose by archive order, before seeing any model outputs.
                    is_far = name in {'S02_U02.CH1.wav', 'S09_U06.CH4.wav'}
                    is_near = bool(re.fullmatch(r'S(?:02|09)_P(?:0[5-8]|2[5-8])\.wav', name)) and not near_found
                    if is_far or is_near:
                        if name not in checksums:
                            raise ValueError('Source has no pinned official checksum')
                        receipt = extract_prefix(archive.extractfile(member), member.size,
                                                 out/(Path(name).stem+f'_first{args.seconds}s.wav'),
                                                 args.seconds, checksums[name])
                        receipt.update(archive_member=member.name, session=name.split('_')[0],
                                       role='close_talk' if is_near else 'far_field')
                        records.append(receipt)
                        print('verified', name, receipt['source_md5'], flush=True)
                        near_found |= is_near
                        if is_near:
                            near_session = name.split('_')[0]
                        far_found = any(r['role'] == 'far_field' and r['session'] == near_session for r in records)
                    if near_found and far_found:
                        break
        finally:
            args.root.mkdir(parents=True, exist_ok=True)
            (args.root/'official_audio_manifest.private.json').write_text(json.dumps({
                'version': 'official-chime-dev-stream-pilot-v1', 'url': metadata['url'],
                'archive_etag': metadata['etag'], 'compressed_bytes_read': reader.count,
                'complete_pilot_pair': near_found and far_found, 'files': records,
                'scanned_members': scanned, 'selected_session': near_session,
                'selection_rule': 'first dev personal microphone in archive order, fixed far channel per session',
                'scope': 'dev microphone/alignment validation only',
                'full_archive_downloaded': False, 'full_wavs_saved': False,
                'range_cache': str(source/'dev_archive_ranges_1m'),
                'gold_word_annotations': False}, indent=2), encoding='utf-8')
    finally:
        response.close()
    if not (near_found and far_found):
        raise ValueError('A matched official close/far pilot pair was not found')
    print('official pilot pair ready', flush=True)


if __name__ == '__main__':
    main()
