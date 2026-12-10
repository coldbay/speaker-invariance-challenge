"""Build a code-only MOSS ZIP; no weights, audio, enrollment or gold included."""
import argparse
from pathlib import Path
import shutil
from model_package_protocol import VERSION,save,sha,pack_package

REVISION='704aa4a9c304e8520be88901e0d1960158ef5b15'


def build(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    folder=output/'moss_example';folder.mkdir()
    src=Path(__file__).resolve().parents[1]
    shutil.copyfile(src/'examples/notsofar_moss_package/predict.py',folder/'predict.py')
    shutil.copyfile(Path(__file__).with_name('diarization_projection.py'),folder/'diarization_projection.py')
    save(folder/'package.json',{'protocol':VERSION,'system_id':'moss_cpu_example','title':'MOSS isolated CPU FP32 smoke test',
        'entrypoint':'predict.py','runtime_profile':'moss-cpu-fp32-v1','model_revision':REVISION,
        'files':{p.name:sha(p) for p in folder.iterdir()}})
    checksum=pack_package(folder,output/'moss_example.zip')
    print('Created code-only example',checksum)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);build(p.parse_args().output)
