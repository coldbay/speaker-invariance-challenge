"""MOSS example: one prefixed waveform -> ASR and registered attribution.

The operator supplies an approved Linux CPU/FP32 runtime and pinned weights.
This example does not install packages, download weights or read test answers.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from diarization_projection import map_enrollment,project_predictions,validate_segments


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=json.loads(Path(a.request).read_text());started=time.monotonic()
    if r['protocol']!='notsofar-single-prefix-request-v1':raise ValueError('Request version differs')
    if hashlib.sha256(Path(r['audio']).read_bytes()).hexdigest()!=r['audio_sha256']:raise ValueError('Audio hash differs')
    readonly={}
    for name in ('/model/config.json','/runtime/pyvenv.cfg'):
        try:
            with open(name,'ab'):pass
        except OSError:readonly[name]=True
        else:raise RuntimeError('Expected read-only operator artifact: '+name)
    import torch
    from transformers import AutoProcessor,AutoModelForCausalLM
    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import build_transcription_messages,generate_transcription
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(0)
    model,loading=AutoModelForCausalLM.from_pretrained('/model',local_files_only=True,trust_remote_code=True,
        dtype=torch.float32,device_map={'':'cpu'},attn_implementation='sdpa',output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError('Incomplete model load')
    model.eval();model.requires_grad_(False)
    processor=AutoProcessor.from_pretrained('/model',local_files_only=True,trust_remote_code=True)
    last=time.monotonic()
    def progress(count,*unused):
        nonlocal last
        if time.monotonic()-last>20:print('Generated',count,'tokens',flush=True);last=time.monotonic()
    generated=generate_transcription(model,processor,build_transcription_messages(r['audio']),max_new_tokens=4096,
        do_sample=False,device=torch.device('cpu'),dtype=torch.float32,token_callback=progress)
    if generated['generated_tokens']>=4096:raise ValueError('Generation token cap reached; do not silently accept truncation')
    segments=validate_segments([{'start':float(s.start),'end':float(s.end),'speaker':str(s.speaker),'text':s.text}
                                for s in parse_transcript(generated['text'])],r['input_seconds'])
    mapping,weights=map_enrollment(segments,r['enrollment_intervals'])
    offset=r['conversation_offset_seconds']
    targets=[dict(t,start=t['start']-offset,end=t['end']-offset) for t in r['targets']]
    projected=project_predictions(segments,mapping,targets,offset)
    result={'clip_id':r['clip_id'],'predictions':[{k:p[k] for k in ('segment_id','speaker')} for p in projected],
            'segments':segments,'conversation_offset_seconds':offset}
    output=Path(a.output);temp=output.with_suffix('.partial');temp.write_text(json.dumps(result,allow_nan=False));temp.replace(output)
    diagnostics={'device':'cpu','dtype':'float32','runtime_packages':{n:importlib.metadata.version(n) for n in
                 ('torch','transformers','moss-transcribe-diarize','av')},'model_revision':'704aa4a9c304e8520be88901e0d1960158ef5b15',
                 'generated_tokens':generated['generated_tokens'],'elapsed_seconds':time.monotonic()-started,
                 'speaker_mapping':mapping,'enrollment_overlap_weights':weights,'complete_model_load':True,
                 'read_only_artifacts_verified':readonly}
    output.with_name('diagnostics.json').write_text(json.dumps(diagnostics,indent=2))


if __name__=='__main__':main()
