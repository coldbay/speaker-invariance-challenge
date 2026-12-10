"""Public-only inference ZIP and Colab notebook, with no operator labels."""
import argparse
import json
from pathlib import Path
import zipfile

from evaluation_io import read, read_jsonl, save, sha
from notsofar_expand import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bundle-version', type=int, choices=[1, 2], default=1)
    args = parser.parse_args(); version = args.bundle_version
    data = args.root/'prepared/public_candidate'; rows = read_jsonl(data/'inputs.jsonl')
    if any(r['split'] != 'public_candidate' for r in rows): raise ValueError('Only public input may be bundled')
    output = args.root/'execution_bundle'
    if output.exists(): raise FileExistsError('Keep earlier execution bundles immutable')
    output.mkdir()
    source_files = ['run_notsofar_public_moss.py', 'make_pilot_condition_inputs.py', 'evaluation_io.py',
                    'diarization_projection.py', 'boundary_control.py', 'moss_diagnostic_protocol.py']
    selected = {f'code/{name}': Path('speaker_project')/name for name in source_files}
    selected['data/inputs.jsonl'] = data/'inputs.jsonl'
    selected['data/LICENSE_NOTSOFAR.txt'] = data/'LICENSE_NOTSOFAR.txt'
    selected['data/ATTRIBUTION.md'] = data/'ATTRIBUTION.md'
    for row in rows:
        selected['data/'+row['audio']] = data/row['audio']
        for references in row['registered_speakers'].values():
            for reference in references: selected['data/'+reference['path']] = data/reference['path']
    if any('private' in name or 'labels' in name for name in selected): raise ValueError('Truth/private leakage')
    manifest = {'version': f'notsofar-public-execution-bundle-v{version}', 'inputs_sha256': sha(data/'inputs.jsonl'),
        'files': {name: sha(path) for name, path in sorted(selected.items())},
        'clips': len(rows), 'model_calls': 10*len(rows), 'labels_included': False, 'private_data_included': False,
        'model': 'OpenMOSS-Team/MOSS-Transcribe-Diarize', 'model_revision': '704aa4a9c304e8520be88901e0d1960158ef5b15',
        'code_revision': '79c675f0670cc2f824bcbcdd98263704f40f1f7e', 'fixed_challenge_baseline_adopted': False}
    archive = output/f'notsofar_public_execution_v{version}.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as handle:
        for name, path in sorted(selected.items()): handle.write(path, name)
        handle.writestr('package_manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as check:
        if check.testzip(): raise ValueError('ZIP CRC failure')
        if set(check.namelist()) != set(selected) | {'package_manifest.json'}: raise ValueError('Unexpected archive content')
    archive_sha = sha(archive)
    cells = []
    def markdown(text): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)})
    def code(text): cells.append({'cell_type': 'code', 'metadata': {}, 'source': text.splitlines(keepends=True), 'execution_count': None, 'outputs': []})
    markdown(f'# NOTSOFAR Public 통합 모델 비교\n\nPublic 후보 {len(rows)}구간·{10*len(rows)}조건만 실행합니다. 정답·Private 음성은 패키지에 없습니다. 최신 챌린지 기본 모델 확정이 아닌 MOSS 비교 실험입니다. Colab에서 GPU 런타임을 선택한 뒤 셀을 차례대로 실행합니다. 실행 결과만 내려받습니다. 기존 T4 실행 속도 기준 예상 시간은 약 {round(20.4*len(rows)/4)}분이며 실제 실행 환경에 따라 달라집니다.')
    code("import torch\nassert torch.cuda.is_available(), 'Colab 런타임 유형을 GPU로 선택하세요.'\nprint(torch.cuda.get_device_name(0), torch.__version__)\noriginal_torch_version = torch.__version__\n")
    code(f"from google.colab import files\nfrom pathlib import Path\nimport hashlib, zipfile, json\nuploaded = files.upload()\nbundle = next(Path(name) for name in uploaded if name.endswith('.zip'))\nassert hashlib.sha256(bundle.read_bytes()).hexdigest() == '{archive_sha}', '패키지 해시가 다릅니다.'\nwork = Path('/content/notsofar_public').resolve()\nwork.mkdir(exist_ok=True)\nwith zipfile.ZipFile(bundle) as archive:\n    assert archive.testzip() is None\n    for name in archive.namelist():\n        assert (work/name).resolve().is_relative_to(work)\n    archive.extractall(work)\nmanifest = json.loads((work/'package_manifest.json').read_text())\nassert not manifest['private_data_included'] and not manifest['labels_included']\nfor name, digest in manifest['files'].items():\n    assert hashlib.sha256((work/name).read_bytes()).hexdigest() == digest, name\nprint('검증된 Public 패키지:', manifest['clips'], '구간,', manifest['model_calls'], '조건')\n")
    code("%pip -q install 'transformers==5.6.0' 'tokenizers==0.22.2' 'huggingface-hub>=1.5,<2' 'av==16.1.0' 'librosa>=0.11' 'accelerate>=1.2,<2'\n%pip -q install --no-deps 'git+https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git@79c675f0670cc2f824bcbcdd98263704f40f1f7e'\nimport importlib.metadata\nassert importlib.metadata.version('torch') == original_torch_version, '기존 CUDA PyTorch를 유지해야 합니다.'\n")
    code("import subprocess, sys\nsubprocess.run([sys.executable, 'code/make_pilot_condition_inputs.py', '--data', 'data', '--output', 'conditions'], cwd=work, check=True)\nsubprocess.run([sys.executable, 'code/run_notsofar_public_moss.py', '--data', 'data', '--conditions', 'conditions', '--output', 'run_cuda_fp16', '--device', 'cuda', '--dtype', 'float16'], cwd=work, check=True)\n")
    code(f"run = work/'run_cuda_fp16'\ncompletion = json.loads((run/'completion.json').read_text())\nassert completion['complete'] and completion['completed_jobs'] == {10*len(rows)}\nresult = work/'notsofar_public_results_v{version}.zip'\nwith zipfile.ZipFile(result, 'w', zipfile.ZIP_DEFLATED) as archive:\n    for name in ['plan.json', 'runtime.json', 'completion.json']:\n        archive.write(run/name, name)\n    for path in sorted((run/'jobs').rglob('*.json')):\n        archive.write(path, path.relative_to(run).as_posix())\nfiles.download(str(result))\n")
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'colab': {'name': 'NOTSOFAR_Public_MOSS.ipynb'},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'accelerator': 'GPU'}, 'cells': cells}
    if version != 1:
        notebook['metadata']['colab']['name'] = f'NOTSOFAR_Public_MOSS_v{version}.ipynb'
        for cell in cells:
            cell['source'] = [line.replace("Path('/content/notsofar_public')", f"Path('/content/notsofar_public_v{version}')")
                              for line in cell['source']]
    notebook_path = output/('NOTSOFAR_Public_MOSS.ipynb' if version == 1 else f'NOTSOFAR_Public_MOSS_v{version}.ipynb')
    save(notebook_path, notebook)
    save(output/'bundle_receipt.json', {'archive_sha256': archive_sha, 'archive_bytes': archive.stat().st_size,
        'notebook_sha256': sha(notebook_path), **manifest})
    print('Verified public-only bundle:', archive.stat().st_size, 'bytes;', len(selected), 'files; no labels/private data')


if __name__ == '__main__': main()
