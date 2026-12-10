"""Import untrusted result ZIPs only after frozen-plan and projection checks.

No downloaded code or transcript text is executed. Linux/Windows JSONL line
endings may differ; only the explicitly verified LF-equivalent hash is allowed.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

from diarization_projection import map_enrollment, project_predictions, validate_segments
from evaluation_io import read, read_jsonl, save, sha, pcm
from make_pilot_condition_inputs import jobs

ROOT = Path('.scratch/notsofar_expanded_20261110')


def safe_members(archive, max_members=100):
    entries = archive.infolist(); names = [i.filename for i in entries]
    if len(names) != len(set(names)): raise ValueError('Duplicate ZIP members')
    if len(entries) > max_members or sum(i.file_size for i in entries) > 64*1024*1024: raise ValueError('Unexpected archive size')
    for item in entries:
        path = PurePosixPath(item.filename)
        if (path.is_absolute() or '..' in path.parts or '\\' in item.filename or ':' in item.filename
                or not path.parts or item.is_dir() or item.flag_bits & 1
                or stat.S_ISLNK(item.external_attr >> 16) or item.file_size > 5*1024*1024):
            raise ValueError('Unsafe or unexpected ZIP member')
    return set(names)


def condition_hash_status(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected: return 'exact_bytes'
    if hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest() == expected: return 'only_crlf_to_lf'
    raise ValueError('Condition index content differs')


def validate_archive(source, root=ROOT):
    data = root/'prepared/public_candidate'; conditions = root/'conditions/public_candidate'
    inputs = read_jsonl(data/'inputs.jsonl'); by_id = {r['clip_id']: r for r in inputs}
    expected_jobs = jobs(inputs)
    expected_files = {'plan.json', 'runtime.json', 'completion.json'} | {
        f"jobs/{j['condition']}/{j['clip_id']}.json" for j in expected_jobs}
    bundle = read(root/'execution_bundle/bundle_receipt.json')
    variants = {(r['condition'], r['clip_id']): r for r in read_jsonl(conditions/'condition_inputs.jsonl')}
    with zipfile.ZipFile(source) as archive:
        if safe_members(archive, max_members=max(100, len(expected_files))) != expected_files: raise ValueError('Missing or extra result files')
        if archive.testzip() is not None: raise ValueError('ZIP CRC check failed')
        payloads = {name: archive.read(name) for name in expected_files}
    parsed = {name: json.loads(content) for name, content in payloads.items()}
    plan, runtime, completion = [parsed[name] for name in ('plan.json', 'runtime.json', 'completion.json')]
    if plan['jobs'] != expected_jobs: raise ValueError('Job cohort or target order differs')
    if plan['input_sha256'] != sha(data/'inputs.jsonl') or plan['input_sha256'] != bundle['inputs_sha256']:
        raise ValueError('Input dataset differs from frozen bundle')
    for key, expected in {'model_revision': bundle['model_revision'], 'code_revision': bundle['code_revision'],
                          'runner_sha256': bundle['files']['code/run_notsofar_public_moss.py'],
                          'projection_sha256': bundle['files']['code/diarization_projection.py'],
                          'max_new_tokens': 4096, 'do_sample': False, 'seed': 0, 'labels_read': False,
                          'official_score': False, 'private_data_allowed': False, 'device': 'cuda', 'dtype': 'float16'}.items():
        if plan.get(key) != expected: raise ValueError('Unexpected run configuration: '+key)
    newline_status = condition_hash_status(conditions/'condition_inputs.jsonl', plan['conditions_sha256'])
    if completion != {'completed_jobs': len(expected_jobs), 'planned_jobs': len(expected_jobs), 'complete': True}:
        raise ValueError('Incomplete run receipt')
    if runtime['device'] != plan['device'] or runtime['dtype'] != plan['dtype']:
        raise ValueError('Runtime/plan differs')
    if runtime['packages']['transformers'] != '5.6.0' or runtime['packages']['moss-transcribe-diarize'] != '0.1.0':
        raise ValueError('Unexpected model implementation packages')
    signature = hashlib.sha256(payloads['plan.json']).hexdigest()
    count = token_limits = 0; elapsed = []; offsets = set()
    for job in expected_jobs:
        name = f"jobs/{job['condition']}/{job['clip_id']}.json"; raw = parsed[name]
        if raw['job'] != job or raw['runtime'] != runtime or raw['plan_sha256'] != signature or raw['completed'] is not True:
            raise ValueError('Mixed or incomplete job result')
        variant = variants[(job['condition'], job['clip_id'])]
        offset = variant['conversation_offset_seconds']
        if abs(offset-raw['conversation_offset_seconds']) > 1e-7: raise ValueError('Wrong conversation offset')
        total = len(pcm(conditions/variant['audio']))/32000
        segments = validate_segments(raw['segments_raw'], total)
        if segments != raw['segments']: raise ValueError('Segment sanitization differs')
        mapping, weights = map_enrollment(segments, variant['enrollment_intervals'])
        if mapping != raw['speaker_mapping'] or weights != raw['enrollment_overlap_weights']:
            raise ValueError('Enrollment mapping differs from emitted segments')
        predictions = project_predictions(segments, mapping, by_id[job['clip_id']]['segments'], offset)
        if predictions != raw['predictions']: raise ValueError('Emitted predictions differ from reproducible projection')
        if raw['reached_token_limit'] != (raw['generated_tokens'] >= plan['max_new_tokens']): raise ValueError('Token status differs')
        count += len(predictions); token_limits += raw['reached_token_limit']; elapsed.append(raw['inference_seconds']); offsets.add(offset)
    receipt = {'version': 'notsofar-result-import-v1', 'archive_sha256': sha(source), 'archive_bytes': source.stat().st_size,
        'members': len(payloads), 'verified_jobs': len(expected_jobs), 'verified_target_predictions': count,
        'condition_index_match': newline_status, 'input_sha256': plan['input_sha256'], 'run_plan_sha256': signature,
        'bundle_receipt_sha256': sha(root/'execution_bundle/bundle_receipt.json'),
        'runtime': runtime, 'token_limit_jobs': token_limits, 'total_inference_seconds': sum(elapsed),
        'projection_recomputed_from_outputs': True, 'private_data_imported': False}
    return payloads, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--root', type=Path, default=ROOT); args = parser.parse_args()
    payloads, receipt = validate_archive(args.archive, args.root)
    if args.output.exists(): raise FileExistsError('Preserve prior imports; use a new directory')
    args.output.mkdir(parents=True)
    for name, content in payloads.items():
        destination = args.output/name; destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(content)
    shutil.copyfile(args.archive, args.output/'original_results.zip')
    save(args.output/'import_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()
