"""Recover a longer verified excerpt from existing local gzip range cache."""
import io
from pathlib import Path
import tarfile
import wave

from chime_expanded_validation import ROOT, SYNC
from fetch_chime_official_pilot import extract_prefix
from run_chime_soft_end_comparison import read, save, sha


class CachedReader:
    def __init__(self, cache, chunk_size=1048576):
        self.cache, self.chunk_size, self.position = cache, chunk_size, 0

    def read(self, size):
        parts = []
        while size > 0:
            index, offset = divmod(self.position, self.chunk_size)
            path = self.cache/f'{index:05d}.bin'
            if not path.exists(): raise ValueError('Required local archive chunk absent; no network fallback')
            with path.open('rb') as handle:
                handle.seek(offset); data = handle.read(min(size, self.chunk_size-offset))
            if not data: raise ValueError('Incomplete cached chunk')
            parts.append(data); self.position += len(data); size -= len(data)
        return b''.join(parts)


def main():
    manifest = read(SYNC/'official_audio_manifest.private.json')
    original = next(r for r in manifest['files'] if r['session'] == 'S02' and r['role'] == 'far_field')
    cache = SYNC/'sources/dev_archive_ranges_1m'
    source = read(cache/'source.json')
    if source['url'] != manifest['url'] or source['etag'] != manifest['archive_etag']: raise ValueError('Wrong archive cache')
    reader = CachedReader(cache, source['chunk_bytes'])
    with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1048576) as archive:
        for member in archive:
            if member.name != original['archive_member']: continue
            receipt = extract_prefix(archive.extractfile(member), member.size,
                ROOT/'audio/S02_U02.CH1_first310s.wav', 310, original['source_md5'])
            with wave.open(receipt['path'], 'rb') as extended, wave.open(original['path'], 'rb') as old:
                if extended.readframes(300*16000) != old.readframes(300*16000): raise ValueError('Existing prefix changed')
            receipt.update(session='S02', original_excerpt_sha256=original['excerpt_sha256'],
                original_manifest_sha256=sha(SYNC/'official_audio_manifest.private.json'),
                all_from_existing_cache=True, network_bytes_downloaded=0,
                first300s_pcm_identical=True, compressed_bytes_replayed=reader.position)
            save(ROOT/'context_audio_extension.json', receipt)
            print('Verified 310s context excerpt, no network download', flush=True)
            return
    raise ValueError('Required archive member not found')


if __name__ == '__main__': main()
