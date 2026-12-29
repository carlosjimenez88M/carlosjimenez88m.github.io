"""Self-contained public explorer; no lyrics, credentials, or model prose."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'static/research/motif-arcs'
OUT.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
cases=read(HERE/'extension-cases.json')
notes={n['case_id']:n for n in read(HERE/'close-reading-notes.json')['cases']}
songs={s['song_id']:s for s in read(HERE/'results/songs.json')}
albums={a['id']:a for a in read(HERE/'albums.json')}
rr=read(HERE/'results/extension-v2-readings.json')
a=read(HERE/'results/extension-v2-analysis.json')
data=[]
for c in cases:
    s=songs[c['song_id']];album=albums[s['album_id']]
    readings=[]
    for r in rr:
        if r['case_id']!=c['case_id']:continue
        p=r.get('parsed') or {}
        readings.append({'policy':r['policy'],'provider':r['provider'],'relation':p.get('relation'),
                         'voice':p.get('voice'),'event':p.get('event'),'exposure':r['exposure_ids'],
                         'citations':{k:p.get(k,{}).get('support_ids',[]) for k in ['earlier','between','return']},
                         'address_valid':r['validation']['valid'],'binding_valid':r['target_binding_valid']})
    data.append({**{k:c[k] for k in ['case_id','song_id','first','return','motif']},'title':s['title'],'album':album['title'],'artist':album['artist'],'year':album['year'],'source_url':s['source_url'],
                 'n_blocks':len(s['block_ids']),'note':notes[c['case_id']],'readings':readings,
                 'geometry':{g['model']:g for g in a['geometry'] if g['case_id']==c['case_id']}})

html=r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>When the motif returns · Evidence explorer</title>
<style>
:root{color-scheme:light;--ink:#1c2937;--muted:#596b7b;--line:#dce4eb;--paper:#f5f7fa;--teal:#21847e;--red:#a42d35}
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:var(--ink);margin:0;background:#fff}main{max-width:1160px;margin:auto;padding:36px 24px}a{color:#176a76}h1{font-size:clamp(28px,4vw,42px);line-height:1.15;max-width:850px;margin:18px 0}h2{font-size:24px;margin:28px 0 8px}h3{font-size:17px;margin:0 0 8px}p{max-width:880px}.muted,small{color:var(--muted)}.intro{font-size:18px}.controls{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0}label{font-weight:600}select{display:block;font:inherit;margin-top:5px;padding:9px 12px;border:1px solid #9daebb;border-radius:7px;max-width:100%;background:white}.timeline{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.stage,.panel{border:1px solid var(--line);border-radius:10px;padding:18px;background:var(--paper)}.stage p{font-size:15px;margin:6px 0}.source{font:12px/1.5 ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}.interpretation{padding-left:16px;border-left:4px solid var(--teal)}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:650px}th,td{padding:12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:14px}.cell{display:block;width:100%;text-align:left;font:inherit;background:#fff;border:1px solid #b7c6cd;border-radius:8px;padding:10px;cursor:pointer;min-width:150px}.cell[aria-pressed=true]{outline:3px solid #182e41;outline-offset:2px}.cell.bad{border:2px solid var(--red)}.cell strong{font-size:14px}.cell span{display:block;font-size:13px}.badtext{color:var(--red)}.details{margin-top:20px}.blocks{display:flex;gap:5px;flex-wrap:wrap;margin:12px 0}.block{border:1px solid #b6c4d0;width:40px;min-height:40px;border-radius:6px;text-align:center;padding:7px;background:#eef2f6;font-size:13px}.block.present{background:#247e80;color:white}.block.target{outline:3px solid #c29138;outline-offset:1px}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px}.swatch{display:inline-block;width:14px;height:14px;background:#247e80;margin-right:5px}.target-ring{display:inline-block;width:14px;height:14px;border:3px solid #c29138;margin-right:5px}.heatmap{max-width:560px}svg{width:100%;height:auto}.foot{border-top:1px solid var(--line);margin-top:32px;padding-top:18px;font-size:14px}button:focus-visible,select:focus-visible{outline:3px solid #133f5c;outline-offset:2px}@media(max-width:760px){main{padding:20px 14px}.timeline{grid-template-columns:1fr}th,td{padding:8px}.stage{padding:14px}}
</style><main>
<a href="/post/2026-10-16-when-a-motif-returns-embeddings-rag/">← Read the study</a>
<h1>When the motif returns</h1><p class="intro">Compare what the source permits us to read with what two providers report under three evidence policies.</p>
<p class="muted">Eight selected cases across four albums. Close readings are authored interpretations, not reference labels. No lyrics or model-generated literary prose are reproduced here.</p>
<div class="controls"><label>Choose a return<select id="case"></select></label></div>
<h2 id="song"></h2><p id="motif"></p><p><a id="source" target="_blank" rel="noopener">Open collected source record ↗</a></p>
<p class="muted">Earlier target · relevant context · specified return. The middle card can refer to the returning block itself; these are not three successive events.</p>
<div class="timeline" id="timeline"></div><div class="interpretation"><p id="reading"></p><p id="counter"></p></div>
<h2>Change the evidence, keep the target pair</h2>
<p>The columns use different input budgets: two retrieved blocks, two selected endpoint blocks, or all retained song blocks. Blocks exclude one-word lines and section headings; this is not the unabridged lyric. Select a cell to inspect its exposed sources.</p>
<div class="table-wrap"><table><thead><tr><th>Provider</th><th>Dense top 2</th><th>Selected endpoints</th><th>All retained song blocks</th></tr></thead><tbody id="readings"></tbody></table></div>
<small>Red border: failed exposed-citation or target-binding contract. A raw label is still visible; it is not a validated interpretation.</small>
<section class="panel details" aria-live="polite"><h3 id="selection"></h3><p id="status"></p><div class="legend"><span><i class="swatch"></i>Text supplied</span><span><i class="target-ring"></i>Required earlier/return target</span></div><div class="blocks" id="blocks"></div><p id="citations" class="source"></p></section>
<h2>Where the blocks resemble one another</h2>
<label>Embedding size<select id="embedding"><option value="small">text-embedding-3-small</option><option value="large">text-embedding-3-large</option></select></label>
<p class="muted">Block-to-block cosine in the original 1,024-dimensional space. Orange outlines locate the target pair. Hover a cell for its value. Similarity does not establish agreement, identity of voice, or a narrative event.</p>
<div class="heatmap" id="heatmap"></div><p id="score"></p>
<div class="foot"><p>Executed exploratory revision, October 16, 2026. There are 42 distinct input conditions behind 48 policy/provider cells; identical contexts may reuse a cached completion. These are not independent repetitions. The graph checks source exposure; no model vote adjudicates literary meaning. Reversing the order of already embedded blocks preserves their mean vector, so a pooled vector alone cannot recover this sequence.</p></div>
</main><script>
const data=__STUDY_DATA__;
const el=id=>document.getElementById(id),esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const policies=['dense_top2','endpoints','ordered_song'],names={dense_top2:'Dense top 2',endpoints:'Selected endpoints',ordered_song:'All retained song blocks'},relations={stable:'Stable',recontextualized:'Recontextualized',voice_contrast:'Voice contrast',insufficient:'Insufficient'};
let active=0,chosen={provider:'openai',policy:'ordered_song'};
el('case').innerHTML=data.map((c,i)=>`<option value="${i}">${esc(c.artist+' · '+c.title)}</option>`).join('');
function show(){const c=data[active],n=c.note;el('song').textContent=c.title+' · '+c.album+' ('+c.year+')';el('motif').textContent=c.motif+'.';el('source').href=c.source_url;
el('timeline').innerHTML=n.stage_titles.map((t,i)=>`<div class="stage"><h3>${esc(t)}</h3><p>${esc(n.stage_readings[i])}</p><p class="source">${esc(n.stage_ids[i].join(' · '))}</p></div>`).join('');el('reading').textContent=n.reading;el('counter').textContent='Counterreading: '+n.counterreading;
el('readings').innerHTML=['openai','anthropic'].map(p=>`<tr><th>${p==='openai'?'OpenAI':'Anthropic'}</th>${policies.map(k=>{const r=c.readings.find(x=>x.provider===p&&x.policy===k),bad=!r.address_valid||!r.binding_valid;return `<td><button type="button" class="cell ${bad?'bad':''}" data-provider="${p}" data-policy="${k}" aria-pressed="${p===chosen.provider&&k===chosen.policy}"><strong>${esc(relations[r.relation])}</strong><span>${esc(r.voice)} target voice</span><span>${bad?'Source contract failed':'Source contract passed'}</span></button></td>`}).join('')}</tr>`).join('');
document.querySelectorAll('.cell').forEach(b=>b.onclick=()=>{chosen={provider:b.dataset.provider,policy:b.dataset.policy};show()});detail();heatmap();}
function detail(){const c=data[active],r=c.readings.find(x=>x.provider===chosen.provider&&x.policy===chosen.policy);el('selection').textContent=(r.provider==='openai'?'OpenAI':'Anthropic')+' · '+names[r.policy];el('status').textContent=(r.address_valid&&r.binding_valid?'Addresses and target binding pass. This does not establish entailment.':'Withhold as sourced evidence: an exposed-address or target-binding check failed.')+' Event-status label: '+r.event+'.';el('status').className=r.address_valid&&r.binding_valid?'':'badtext';
el('blocks').innerHTML=Array.from({length:c.n_blocks},(_,i)=>{const id=c.song_id+':B'+String(i+1).padStart(3,'0');return `<span class="block ${r.exposure.includes(id)?'present':''} ${[c.first,c.return].includes(id)?'target':''}" title="${esc(id)}">${i+1}</span>`}).join('');
const location=id=>{if(id==='none')return '';const p=Number(id.split(':B')[1]),f=Number(c.first.split(':B')[1]),t=Number(c.return.split(':B')[1]);return p<f?'before earlier target':p===f?'earlier target':p<t?'between targets':p===t?'return target':'after return'};
el('citations').innerHTML=['earlier','between','return'].map(k=>`${esc(k==='between'?'context (legacy “between” field)':k)} cites: ${(r.citations[k].length?r.citations[k]:['none']).map(id=>`<span class="${id!=='none'&&!r.exposure.includes(id)?'badtext':''}">${esc(id)}${id!=='none'?' ['+esc(location(id))+']':''}${id!=='none'&&!r.exposure.includes(id)?' (text absent)':''}</span>`).join(', ')}`).join('<br>');}
function heatmap(){const c=data[active],model=el('embedding').value,g=c.geometry[model],m=g.self_similarity,n=m.length,pad=25,step=27,size=pad+n*step+15;let svg=`<svg viewBox="0 0 ${size} ${size}" role="img" aria-label="Block cosine matrix for ${esc(c.title)}">`;
for(let i=0;i<n;i++){svg+=`<text x="${pad-5}" y="${pad+i*step+18}" text-anchor="end" font-size="10">${i+1}</text><text x="${pad+i*step+13}" y="18" text-anchor="middle" font-size="10">${i+1}</text>`;for(let j=0;j<n;j++){const v=Math.max(0,Math.min(1,m[i][j])),h=190+v*35,l=96-v*72,target=(g.block_ids[i]===c.first&&g.block_ids[j]===c.return)||(g.block_ids[j]===c.first&&g.block_ids[i]===c.return);svg+=`<rect x="${pad+j*step}" y="${pad+i*step}" width="${step}" height="${step}" fill="hsl(${h},55%,${l}%)" stroke="${target?'#d06c34':'white'}" stroke-width="${target?2.3:.3}"><title>Block ${i+1} × ${j+1}: ${v.toFixed(3)}</title></rect>`;}}
el('heatmap').innerHTML=svg+'</svg>';el('score').textContent='Target-pair cosine: '+g.endpoint_cosine.toFixed(3)+'. Six-line blocks may mix roles and include repeated wording. This score is not a test isolating negation.';}
el('case').onchange=()=>{active=Number(el('case').value);show()};el('embedding').onchange=heatmap;show();
</script></html>'''
html=html.replace('__STUDY_DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(OUT/'returns.html').write_text(html)
print(OUT/'returns.html')
