"""Prepare three low-volume public examples for semantic listening decisions.

Selection by measured volume within predefined source tiers, not correctness.
Playback copies receive uniform peak gain only; evaluation WAVs are unchanged.
"""
from pathlib import Path
import re
import wave

import numpy as np

from notsofar_expand import ROOT
from prepare_notsofar_pilot import pcm
from score_predictions import read_jsonl
from hard_tiers import tier
from run_chime_soft_end_comparison import save, sha


def main():
    data = ROOT/'prepared/public_candidate'; output = ROOT/'public_listening_review'; output.mkdir(parents=True, exist_ok=True)
    inputs = {r['clip_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    labels = read_jsonl(data/'labels.jsonl')
    rows = []
    for category in ('short_clean', 'short_overlap', 'overlap_heavy'):
        candidates = []
        for row in labels:
            raw = pcm(data/inputs[row['clip_id']]['audio'])
            values = np.frombuffer(raw, dtype='<i2').astype(np.float64)
            for u in row['utterances']:
                if tier(u) != category: continue
                a, b = round(u['start']*16000), round(u['end']*16000)
                rms = float(np.sqrt(np.mean(values[a:b]**2)))
                candidates.append((rms, row['clip_id'], u['segment_id'], row, u))
        rms, cid, sid, row, u = min(candidates, key=lambda r: r[:3])
        source = inputs[cid]; raw = pcm(data/source['audio'])
        start, end = max(0, u['start']-.4), min(len(raw)/32000, u['end']+.4)
        a, b = round(start*16000), round(end*16000)
        samples = np.frombuffer(raw[a*2:b*2], dtype='<i2').astype(np.float64)
        peak = float(np.max(np.abs(samples)))
        gain = min(1000., .85*32767/max(1, peak))
        path = output/f'case_{len(rows)+1:02d}_listening.wav'
        with wave.open(str(path), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(np.rint(np.clip(samples*gain, -32768, 32767)).astype('<i2').tobytes())
        reference = source['registered_speakers'][u['speaker']][0]
        refraw = np.frombuffer(pcm(data/reference['path']), dtype='<i2').astype(np.float64)
        refgain = min(1000., .85*32767/max(1, float(np.max(np.abs(refraw)))))
        refpath = output/f'case_{len(rows)+1:02d}_reference_listening.wav'
        with wave.open(str(refpath), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(np.rint(np.clip(refraw*refgain, -32768, 32767)).astype('<i2').tobytes())
        rows.append({'number': len(rows)+1, 'category': category, 'clip_id': cid, 'segment_id': sid,
            'source_audio_sha256': source['audio_sha256'], 'source_reference': u['text'],
            'display_reference': re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', u['text'])).strip(),
            'target_in_listening_seconds': [u['start']-start, u['end']-start], 'source_rms_pcm': rms,
            'listening_gain_db': float(20*np.log10(gain)), 'listening_audio': str(path.resolve()),
            'registered_reference_audio': str(refpath.resolve()), 'audio_sha256': sha(path),
            'decision': 'pending_user_listening', 'evaluation_audio_modified': False})
    save(output/'review.private.json', {'version': 'notsofar-public-audibility-review-v1', 'rows': rows,
        'selection': 'Lowest target RMS within each predefined tier; no model accuracy used',
        'purpose': 'Check whether target speech and source reference are distinguishable from background, not precise word-by-word boundaries',
        'private_data_included': False})
    md = ['# NOTSOFAR Public 청취 검토 3개', '',
        '낮은 음량의 대표 사례입니다. 평가 원본은 그대로이며 아래 사본에만 전체 음량을 일정 배수로 키웠습니다. 잡음 제거·발화 분리·단어 시각 수정은 하지 않았습니다.', '',
        '확인할 점: 대상 말소리를 생활 소음과 구분할 수 있는지, 표시한 전사가 실제 음성과 대략 대응하는지입니다. 정밀한 단어 경계 수정은 필요하지 않습니다. 각 번호를 **사용 가능 / 제외가 적절 / 판단 보류**로 알려 주세요. 애매하면 보류하면 됩니다. 필요하면 등록 음성을 참고할 수 있습니다.', '']
    for row in rows:
        md += [f"## {row['number']}번 · {row['category']}", '', f"전사 참고: **{row['display_reference']}**", '',
            f"문맥 포함 음성에서 대상 구간: {row['target_in_listening_seconds'][0]:.2f}–{row['target_in_listening_seconds'][1]:.2f}초. 재생 사본 음량 증가: {row['listening_gain_db']:.1f}dB.", '',
            f"![{row['number']}번 문맥 음성]({Path(row['listening_audio']).as_posix()})", '',
            f"![{row['number']}번 대상 화자의 등록 참고 음성]({Path(row['registered_reference_audio']).as_posix()})", '']
    md += ['이 3개는 모델이 틀린 발화를 골라 만든 목록이 아닙니다. 청취 판단 전에는 자동 제외·정답 승인·공식 점수 반영을 하지 않습니다. 기존 CHiME-6 표본 검토 완료 상태와도 별개입니다.', '']
    (output/'REVIEW.md').write_text('\n'.join(md), encoding='utf-8')
    print('Prepared 3 public-only listening cases; originals unchanged.')


if __name__ == '__main__': main()
