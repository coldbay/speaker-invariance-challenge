"""Build a local listening/editing pack; never write private cases to the page."""
import argparse
import base64
import copy
import hashlib
import html
import json
from pathlib import Path
import wave

import numpy as np

from audit_candidate_metadata import load_chime
from audit_chime_falign import load_falign

ROOT = Path('.scratch/chime6_alignment_20261109')
REASONS = {
    'proxy_hard_membership_change': '임시 Hard 포함 여부 변경',
    'short_utterance': '짧은 발화', 'low_own_coverage': '본인 정렬 구간의 낮은 포함률',
    'near_overlap_boundary': '겹침 경계 근처', 'other_proxy_tier_change': '겹침 유형 변경',
    'stable_control': '임시 분류 유지 대조군',
}


def import_review(path, initial):
    """Treat uploaded review text as data; retain IDs, tokens and provenance."""
    obj = json.loads(path.read_text(encoding='utf-8-sig'))
    if obj.get('schema') != 'chime-listening-review-v1' or obj.get('source_version') != 'chime-ctc-pilot-v1-unreviewed-20ms':
        raise ValueError('Unexpected review schema/source')
    incoming = obj.get('rows', [])
    by_id = {r['case_id']: r for r in incoming}
    if len(by_id) != len(incoming) or set(by_id) != {r['case_id'] for r in initial}:
        raise ValueError('Review case IDs differ')
    result = copy.deepcopy(initial)
    for old in result:
        new = by_id[old['case_id']]
        if new.get('speaker') != old['speaker'] or new.get('reference') != old['reference']:
            raise ValueError('Review identity/reference differs')
        if [w['word'] for w in new['words']] != [w['word'] for w in old['words']]:
            raise ValueError('Review word sequence differs')
        if new['status'] not in {'pending', 'reviewed_draft', 'needs_fix', 'unjudgeable'} or not isinstance(new.get('note'), str):
            raise ValueError('Unexpected review status/note')
        for w in new['words']:
            if not (isinstance(w['start'], (int, float)) and isinstance(w['end'], (int, float))
                    and 0 <= w['start'] < w['end'] <= 300):
                raise ValueError('Invalid review word bounds')
        old.update(status=new['status'], note=new['note'], words=copy.deepcopy(new['words']))
    return result


def timeline(case, rows, derived, proposals, samples, clip_start, clip_end):
    left, width = 68, 810
    def x(t): return left+(max(clip_start, min(clip_end, t))-clip_start)/(clip_end-clip_start)*width
    out = ['<svg viewBox="0 0 900 270" role="img" aria-label="화자별 원본·구간 정렬·단어 초안 시간표">']
    # Waveform is context only. Its amplitude cannot identify the target person.
    audio = samples[round(clip_start*16000):round(clip_end*16000)]
    chunks = np.array_split(audio, 405)
    for i, chunk in enumerate(chunks):
        peak = min(19, float(np.max(np.abs(chunk)))*35) if len(chunk) else 0
        out.append(f'<path d="M{left+i*2} {24-peak:.2f}v{peak*2:.2f}" stroke="#a4afbf"/>')
    for tick in range(7):
        time = clip_start+(clip_end-clip_start)*tick/6
        out.append(f'<path d="M{x(time):.2f} 47v200" stroke="#e6eaf0"/><text x="{x(time):.2f}" y="263" font-size="10" text-anchor="middle">{time:.2f}s</text>')
    people = sorted({u.speaker for u in rows})
    for i, speaker in enumerate(people):
        y = 62+i*47
        label = speaker+(' ★' if speaker == case['speaker'] else '')
        out.append(f'<text x="4" y="{y+13}" font-size="12">{label}</text>')
        for u in rows:
            if u.speaker != speaker or u.start >= clip_end or u.end <= clip_start: continue
            out.append(f'<rect x="{x(u.start):.2f}" y="{y}" width="{x(u.end)-x(u.start):.2f}" height="9" fill="#9ca8b9"><title>{html.escape(u.text)}</title></rect>')
        for u in derived:
            if u['speaker'] != speaker or u['start'] >= clip_end or u['end'] <= clip_start: continue
            out.append(f'<rect x="{x(u["start"]):.2f}" y="{y+12}" width="{x(u["end"])-x(u["start"]):.2f}" height="8" fill="#6b95d1"/>')
        for r in proposals:
            if r['speaker'] != speaker: continue
            for w in r['words']:
                if w['start'] >= clip_end or w['end'] <= clip_start: continue
                out.append(f'<rect x="{x(w["start"]):.2f}" y="{y+24}" width="{x(w["end"])-x(w["start"]):.2f}" height="9" fill="#318774"><title>{html.escape(w["word"])} {w["start"]:.3f}–{w["end"]:.3f}</title></rect>')
    out.append('<line class="playhead" x1="68" x2="68" y1="0" y2="247" stroke="#c23b46" stroke-width="1.5"/></svg>')
    return ''.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-json', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'review')
    args = parser.parse_args()
    out = args.output_dir; (out/'audio').mkdir(parents=True, exist_ok=True)
    queue = json.loads((ROOT/'analysis/pilot_queue.private.json').read_text())
    all_proposals = json.loads((ROOT/'pilot/alignment_proposals.private.json').read_text())
    proposals = all_proposals['rows']; by_id = {r['case_id']: r for r in proposals}
    initial = [{'case_id': c['case_id'], 'speaker': c['speaker'], 'reference': c['text'],
                'native_start': c['start'], 'native_end': c['end'],
                'status': 'pending', 'note': '', 'words': copy.deepcopy(by_id[c['case_id']]['words'])}
               for c in queue]
    if args.review_json:
        initial = import_review(args.review_json, initial)
    imported_by_id = {r['case_id']: r for r in initial}
    proposals = copy.deepcopy(proposals)
    for proposal in proposals:
        if proposal['case_id'] in imported_by_id:
            proposal['words'] = copy.deepcopy(imported_by_id[proposal['case_id']]['words'])
    by_id = {r['case_id']: r for r in proposals}
    meeting = next(m for m in load_chime(Path('.scratch/dataset_audit_20261106/sources')) if m.meeting_id == 'S01')
    derived = load_falign(ROOT/'sources/falign')['S01']['rows']
    with wave.open(str(ROOT/'sources/audio/mirror_row0_first300s.wav'), 'rb') as f:
        pcm = f.readframes(f.getnframes())
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32)/32768
    cards, clip_pcm = [], {}
    for index, case in enumerate(queue, 1):
        cid = case['case_id']; proposal = by_id[cid]
        start, end = max(0, case['start']-1), min(300, case['end']+1)
        target = out/'audio'/f'{cid}.wav'
        with wave.open(str(target), 'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
            f.writeframes(pcm[round(start*16000)*2:round(end*16000)*2])
        clip_pcm[cid] = base64.b64encode(pcm[round(start*16000)*2:round(end*16000)*2]).decode('ascii')
        words = []
        for wi, word in enumerate(proposal['words']):
            words.append(f'<tr data-word="{wi}"><td>{html.escape(word["word"])}</td>'
                         f'<td><input aria-label="{word["word"]} 시작" type="number" step="0.02" min="0" max="300" class="start" value="{word["start"]:.4f}"></td>'
                         f'<td><input aria-label="{word["word"]} 끝" type="number" step="0.02" min="0" max="300" class="end" value="{word["end"]:.4f}"></td>'
                         f'<td><button class="play-word" type="button">구간만 듣기</button> <button class="play-context" type="button">문맥 포함</button></td></tr>')
        nearby = [u for u in meeting.utterances if u.start < end and u.end > start]
        context = ''.join(f'<li><b>{u.speaker}</b> {u.start:.2f}–{u.end:.2f}s · {html.escape(u.text)}</li>' for u in nearby)
        cards.append(f'''<article data-id="{cid}" data-offset="{start}" data-end="{end}">
<div class="eyebrow">{index:02d} / 12 · {REASONS[case['selection_reason']]}</div>
<h2>{html.escape(case['text'])}</h2><p>대상 {case['speaker']} · {case['start']:.2f}–{case['end']:.2f}초 · {cid}</p>
<p class="muted">임시 겹침 비율: 원본 발화 구간 {case['original_segment_overlap']:.1%} → 정렬 구간 {case['falign_segment_overlap']:.1%}. 단어 기준 정답 비율이 아닙니다.</p>
<audio controls preload="metadata" src="audio/{cid}.wav"></audio>
<p class="muted">회색: 원본 발화 · 파랑: 운영진 정렬 구간 · 초록: 단어 시각(가져온 수정 반영) · ★: 대상 화자</p>
<div class="timeline">{timeline(case, meeting.utterances, derived, proposals, samples, start, end)}</div>
<details><summary>함께 들리는 화자의 원본 전사</summary><ul>{context}</ul></details>
<div class="table-scroll"><table><thead><tr><th>단어 초안</th><th>시작(초)</th><th>끝(초)</th><th>부분 재생</th></tr></thead><tbody>{''.join(words)}</tbody></table></div>
<p class="muted">시각은 원본 세션 기준입니다. 초록 그림은 화면 생성 시 가져온 단어 시각입니다. 이후 표를 수정해도 그림은 즉시 바뀌지 않습니다. 저장 전 단어가 실제 대상 화자의 소리인지 확인합니다.</p>
<label>검토 결과 <select class="status"><option value="pending">미검토</option><option value="reviewed_draft">청취 검토함</option><option value="needs_fix">수정 필요</option><option value="unjudgeable">판단 보류</option></select></label>
<label class="note-label">확인 내용·수정 이유<textarea class="note" rows="2" placeholder="전사 일치 / 대상 화자 여부 / 경계 수정 / 판단이 어려운 이유"></textarea></label>
</article>''')
    if args.review_json:
        # Store an exact copy in the private output; leave Downloads untouched.
        imported = args.review_json.read_bytes()
        (out/'imported_review.private.json').write_bytes(imported)
        (out/'import_receipt.private.json').write_text(json.dumps({
            'source_file': str(args.review_json.resolve()), 'sha256': hashlib.sha256(imported).hexdigest(),
            'reviewed_rows': len(initial), 'final_gold': False}, indent=2), encoding='utf-8')
    payload = json.dumps(initial, ensure_ascii=False).replace('<', '\\u003c')
    document = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CHiME-6 단어 정렬 청취 검토</title><style>
*{box-sizing:border-box}body{margin:0;background:#f0f3f7;color:#16233a;font:16px/1.65 system-ui,sans-serif}header,main{max-width:1040px;margin:auto;padding:24px}header{padding-top:40px}h1{font-size:30px;line-height:1.3}h2{font-size:20px;line-height:1.5;margin:8px 0}p{margin:10px 0}.notice{border-left:4px solid #cf903a;background:#fff5e5;padding:16px}article{background:white;border:1px solid #dbe2eb;border-radius:14px;padding:24px;margin:24px 0}.eyebrow,.muted{color:#52647b;font-size:14px}audio{width:100%;margin:10px 0}.timeline{overflow:auto}svg{width:100%;min-width:600px;display:block}details{margin:12px 0}summary{cursor:pointer}.table-scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin-top:16px}th,td{text-align:left;border-bottom:1px solid #e3e8ef;padding:7px}input{width:104px}input,select,textarea,button{font:inherit;border:1px solid #afbdcd;border-radius:6px;padding:7px}button{cursor:pointer;background:#e7effa;color:#16233a}textarea{width:100%;display:block}.note-label{display:block;margin-top:12px}.toolbar{position:sticky;top:0;background:#12213a;color:#fff;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:12px;z-index:3}.toolbar button{background:#d3e9e2}#save-state{font-size:13px}li{margin:7px 0}@media(max-width:600px){header,main{padding:16px}article{padding:16px}h1{font-size:25px}.toolbar{padding:10px 16px;flex-wrap:wrap}th,td{padding:5px}input{width:85px}}
</style><header><div class="eyebrow">로컬 검토 자료 · 2026-11-09 · 미확정 정답</div>
<h1>CHiME-6 단어 정렬<br>먼저 12개를 확인합니다</h1>
<p>전사에 적힌 말이 들리는지, 대상 화자가 맞는지, 단어 시작·끝이 맞는지 순서로 확인합니다. 경계가 분명하지 않으면 판단을 보류합니다.</p>
<p class="notice">이 음성은 공개 미러의 5분 발췌본입니다. 원본 마이크와의 일치는 아직 확인하지 않았습니다. 원본 전사 첫 부분은 S01과 대응하지만 파형 동등성을 증명하지는 않습니다. 초록 단어 시각은 자동 초안이며, 이 자료만으로 최종 Hard 수나 정답을 확정하지 않습니다.</p>
<p><b>구간만 듣기</b>는 표에 입력된 구간의 음성 샘플만 잘라 재생합니다. <b>문맥 포함</b>은 앞뒤 0.12초를 더하므로 이웃 단어가 들릴 수 있습니다. 숫자는 원본 세션의 시각입니다. 문장 전체의 겹친 화자 음성은 두 방식 모두에 남습니다.</p>
<p>전달받은 검토·수정 내용이 있으면 표와 메모에 반영합니다. 경계를 억지로 줄이지 않아도 됩니다. 운영진 전사라도 실제로 불분명한 부분은 판단 보류로 남깁니다. 청취 검토함은 최종 정답 승인이 아닙니다.</p></header>
<div class="toolbar"><span id="progress"></span><span id="save-state">결과를 수시로 내려받아 보관하세요.</span><button id="export">검토 결과 JSON 받기</button></div><main>'''+''.join(cards)+'''</main>
<script>
const initial=PAYLOAD;
const clipPCM=PCM_PAYLOAD;
const key='chime6-alignment-review-v2-'+LOCATION_KEY;let reviews=structuredClone(initial);let storageOK=true;
try{const saved=JSON.parse(localStorage.getItem(key)||'null');if(Array.isArray(saved)&&saved.length===initial.length&&saved.every((r,i)=>r.case_id===initial[i].case_id))reviews=saved;}catch(e){storageOK=false;}
function save(){try{localStorage.setItem(key,JSON.stringify(reviews));}catch(e){storageOK=false;}document.getElementById('save-state').textContent=storageOK?'이 브라우저에 임시 저장됨 · JSON도 보관하세요.':'브라우저 저장 불가 · JSON을 내려받으세요.';document.getElementById('progress').textContent=`검토 표시 ${reviews.filter(r=>r.status!=='pending').length} / ${reviews.length}`;}
let wordPlayer=null,wordURL=null,wordRequest=0;
function stopWord(){wordRequest++;if(wordPlayer){wordPlayer.pause();wordPlayer=null;}if(wordURL){URL.revokeObjectURL(wordURL);wordURL=null;}}
function pcmWav(bytes){const buffer=new ArrayBuffer(44+bytes.length),v=new DataView(buffer);const text=(p,s)=>{for(let i=0;i<s.length;i++)v.setUint8(p+i,s.charCodeAt(i));};text(0,'RIFF');v.setUint32(4,36+bytes.length,true);text(8,'WAVE');text(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);text(36,'data');v.setUint32(40,bytes.length,true);new Uint8Array(buffer,44).set(bytes);return new Blob([buffer],{type:'audio/wav'});}
document.querySelectorAll('article').forEach((card,index)=>{const record=reviews[index],audio=card.querySelector('audio'),offset=Number(card.dataset.offset),end=Number(card.dataset.end);card.querySelector('.status').value=record.status;card.querySelector('.note').value=record.note;
const raw=atob(clipPCM[record.case_id]),bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
card.querySelectorAll('tbody tr').forEach((tr,wi)=>{const w=record.words[wi];tr.querySelector('.start').value=w.start.toFixed(4);tr.querySelector('.end').value=w.end.toFixed(4);
const play=async(padding)=>{const first=Number(tr.querySelector('.start').value),last=Number(tr.querySelector('.end').value);if(!(Number.isFinite(first)&&Number.isFinite(last)&&last>first)){alert('시작과 끝을 확인하세요.');return;}if(first<offset||last>end){alert('이 클립 범위 밖입니다. 판단 보류와 메모를 사용하세요.');return;}stopWord();document.querySelectorAll('audio').forEach(a=>a.pause());const startSample=Math.max(0,Math.round((first-offset-padding)*16000)),endSample=Math.min(bytes.length/2,Math.round((last-offset+padding)*16000));const blob=pcmWav(bytes.slice(startSample*2,endSample*2));wordURL=URL.createObjectURL(blob);wordPlayer=new Audio(wordURL);const player=wordPlayer,request=wordRequest;
player.addEventListener('timeupdate',()=>{const x=68+810*Math.max(0,Math.min(1,(startSample/16000+player.currentTime)/(end-offset)));const line=card.querySelector('.playhead');line.setAttribute('x1',x);line.setAttribute('x2',x);});
player.addEventListener('ended',()=>{if(wordPlayer===player)stopWord();});try{await player.play();}catch(e){if(request===wordRequest){stopWord();alert('부분 음성을 재생하지 못했습니다. 전체 음성으로 확인해 주세요.');}}};
tr.querySelector('.play-word').addEventListener('click',()=>play(0));tr.querySelector('.play-context').addEventListener('click',()=>play(.12));});
card.addEventListener('input',()=>{record.status=card.querySelector('.status').value;record.note=card.querySelector('.note').value;card.querySelectorAll('tbody tr').forEach((tr,wi)=>{record.words[wi].start=Number(tr.querySelector('.start').value);record.words[wi].end=Number(tr.querySelector('.end').value);});save();});
audio.addEventListener('play',()=>{stopWord();document.querySelectorAll('audio').forEach(a=>{if(a!==audio)a.pause();});});
audio.addEventListener('timeupdate',()=>{const x=68+810*Math.min(1,audio.currentTime/(end-offset));const line=card.querySelector('.playhead');line.setAttribute('x1',x);line.setAttribute('x2',x);});
});
document.getElementById('export').addEventListener('click',()=>{if(reviews.some(r=>r.words.some(w=>!Number.isFinite(w.start)||!Number.isFinite(w.end)||w.end<=w.start||w.start<0||w.end>300))){alert('단어 시각 입력을 확인하세요.');return;}const obj={schema:'chime-listening-review-v1',created_utc:new Date().toISOString(),source_version:'chime-ctc-pilot-v1-unreviewed-20ms',microphone_identity_verified:false,final_gold:false,rows:reviews};const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='chime6-listening-review.private.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});save();
</script></html>'''.replace('PCM_PAYLOAD', json.dumps(clip_pcm)).replace('LOCATION_KEY', json.dumps(hashlib.sha256((str(out.resolve())+payload).encode()).hexdigest()[:16])).replace('PAYLOAD', payload)
    (out/'REVIEW.html').write_text(document, encoding='utf-8')
    (out/'initial_review.private.json').write_text(json.dumps(initial, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out.resolve()/'REVIEW.html')


if __name__ == '__main__':
    main()
