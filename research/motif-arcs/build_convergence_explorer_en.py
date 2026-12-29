"""Build a self-contained English reader for semantic convergence diagnostics.

Public payload: derived cosines, categorical provider outputs, authored close
readings and original control sentences. No lyrics, credentials, receipts,
provider prose, network requests or external JavaScript are embedded.
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
OUT = ROOT / 'static/research/motif-arcs/convergence.html'


def read(path):
    return json.loads(path.read_text())


def public_data():
    derived = read(RESULTS / 'convergence-analysis.json')
    cases = read(HERE / 'extension-cases.json')
    songs = {r['song_id']: r for r in read(RESULTS / 'songs.json')}
    albums = {r['id']: r for r in read(HERE / 'albums.json')}
    notes = {r['case_id']: r for r in read(HERE / 'close-reading-notes.json')['cases']}
    readings = read(RESULTS / 'extension-v2-readings.json')
    geometry = {(r['case_id'], r['model']): r for r in derived['embedding_trajectories']['profiles']}
    payload = {'status': 'An exploration of eight cases selected after the pilot; not an independent evaluation.',
               'dimensions': 1024, 'cases': [], 'controls': None}
    for case in cases:
        song = songs[case['song_id']]
        album = albums[song['album_id']]
        item = {k: case[k] for k in ('case_id', 'song_id', 'first', 'return')}
        item.update(title=song['title'], artist=album['artist'], album=album['title'], year=album['year'],
                    note={k: notes[case['case_id']][k] for k in ('mechanism', 'reading', 'counterreading', 'stage_ids')},
                    geometry={model: {k: geometry[(case['case_id'], model)][k] for k in
                                      ('block_ids', 'block_positions', 'cosine_to_first_target', 'endpoint_cosine')}
                              for model in ('small', 'large')}, readings=[])
        for row in readings:
            if row['case_id'] != case['case_id'] or row['policy'] not in ('endpoints', 'ordered_song'):
                continue
            parsed = row.get('parsed') or {}
            item['readings'].append({k: row[k] for k in ('provider', 'policy')}
                                   | {k: parsed.get(k) for k in ('relation', 'voice', 'event')}
                                   | {'source_contract_valid': bool(row.get('validation', {}).get('valid')
                                                                    and row.get('target_binding_valid'))})
        payload['cases'].append(item)
    control_path = RESULTS / 'convergence-control-analysis.json'
    design_path = HERE / 'convergence-control-design.json'
    if control_path.exists() and design_path.exists():
        control = read(control_path)
        design = read(design_path)
        templates = []
        for template in design['templates']:
            rows = [r for r in control['rows'] if r['template_id'] == template['id']]
            templates.append({k: template[k] for k in ('id', 'family', 'language', 'texts')}
                             | {'label': {'stay': 'Staying', 'apology': 'Accepting an apology',
                                          'permission': 'Permission to leave', 'return': 'Returning to town'}[template['family']],
                                'cosines': {r['model']: r['cosines'] for r in rows},
                                'margins': {r['model']: r['paraphrase_minus_negation'] for r in rows}})
        payload['controls'] = {'templates': templates, 'relations': design['relations'],
                               'summary': control['summary'], 'limits': control['limits']}
    # This allowlisted projection deliberately excludes provider prose and API metadata.
    return payload


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>Close in space, close in meaning?</title>
<style>
:root{color-scheme:light;--ink:#25312f;--muted:#5d6964;--line:#dcded5;--paper:#faf9f5;--soft:#f0f3ee;--small:#227f83;--large:#79549e;--gold:#ad771f;--agree:#e5f0e8;--disagree:#fbefd9;--white:#fff}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:17px/1.65 Georgia,'Times New Roman',serif}main{max-width:1190px;margin:auto;padding:32px 30px 54px}a{color:#246b68;text-underline-offset:3px}nav{font:14px/1.5 system-ui,sans-serif;display:flex;gap:18px;flex-wrap:wrap}h1{font-size:clamp(33px,4.4vw,53px);line-height:1.13;font-weight:500;max-width:920px;margin:35px 0 19px}h2{font-size:29px;line-height:1.25;font-weight:500;margin:10px 0 16px}h3{font-size:20px;line-height:1.35;margin:0 0 10px;font-weight:500}p{max-width:900px;margin:12px 0}.lead{font-size:21px;line-height:1.6;max-width:950px}.muted,small{color:var(--muted)}.kicker{font:12px/1.4 system-ui,sans-serif;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin-bottom:9px}.section{border-top:1px solid var(--line);padding-top:30px;margin-top:34px}.principles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.principles article{border-top:3px solid #b9c7b8;padding:12px 15px 15px;background:var(--soft)}.principles h3{font-size:18px}.principles p{font-size:15px;line-height:1.6;margin:0}.controls{display:flex;gap:18px;flex-wrap:wrap;margin:24px 0}label,select,button,.ui{font-family:system-ui,sans-serif}label{font-size:14px;font-weight:600;display:block}select{font-size:16px;line-height:1.4;padding:11px 13px;background:white;color:var(--ink);border:1px solid #98a69b;border-radius:6px;display:block;margin-top:7px;max-width:100%;min-width:290px}button{font-size:14px;cursor:pointer;border:1px solid #abb7aa;border-radius:5px;padding:8px 10px;background:white;color:var(--ink)}button:hover{background:#e8efe7}button:focus-visible,select:focus-visible,a:focus-visible,.point:focus-visible,.control-point:focus-visible{outline:3px solid #174f68;outline-offset:4px}.panel{border:1px solid var(--line);border-radius:10px;padding:20px 23px;background:var(--white)}.note{border-left:3px solid #9fbaaa;padding:0 0 0 18px;margin:24px 0}.note p{font-size:17px}.source{font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere;color:var(--muted)}.songmeta{font:14px/1.5 system-ui,sans-serif;color:var(--muted);margin-top:-9px}.legend{display:flex;flex-wrap:wrap;gap:20px;font:13px/1.5 system-ui,sans-serif;margin:13px 0 8px}.legend span{display:inline-flex;gap:7px;align-items:center}.keyline{width:25px;height:0;display:inline-block;border-top:3px solid var(--small)}.keyline.large{border-color:var(--large);border-top-style:dashed}.keyring{display:inline-block;width:15px;height:15px;border-radius:50%;border:2px solid var(--gold)}.chart svg{display:block;width:100%;height:auto}.chart{margin:8px 0 2px}.chart text{font-family:system-ui,sans-serif}.chart .grid{stroke:#e4e8e2;stroke-width:1}.chart .axis-label{font-size:13px;fill:var(--muted)}.point{cursor:pointer}.point .hit{fill:transparent}.point[aria-pressed="true"] .small-dot,.point[aria-pressed="true"] .large-dot{stroke:#182d3d;stroke-width:2.5}.point:focus .hit{stroke:#174f68;stroke-dasharray:3 2;stroke-width:2}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}.detail{margin:8px 0 0;min-height:136px;background:#f1f4ef}.detail h3{font-size:19px}.scores{display:flex;flex-wrap:wrap;gap:25px;font:15px/1.5 system-ui,sans-serif;margin:7px 0}.small-score{color:var(--small)}.large-score{color:var(--large)}.block-buttons{display:flex;flex-wrap:wrap;gap:6px;margin:18px 0 8px}.block-buttons button{min-width:38px;padding:6px 8px}.block-buttons button[aria-pressed=true]{background:#263d36;color:white}.block-buttons button.target{border:2px solid var(--gold)}.hint{font:13px/1.6 system-ui,sans-serif;color:var(--muted)}.readings-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:19px 0}.readings-grid .panel{padding:20px 16px}.readings-grid h3{font-size:21px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font:14px/1.5 system-ui,sans-serif}th,td{text-align:left;padding:11px 8px;vertical-align:top;border-bottom:1px solid var(--line)}thead th{font-size:12px;color:var(--muted)}tbody th{font-size:13px;font-weight:500;width:26%}.agree{background:var(--agree)}.disagree{background:var(--disagree)}.status-label{font:11px/1.3 system-ui,sans-serif;color:#405746;margin-top:5px;display:block}.disagree .status-label{color:#805d1b}.raw{display:block;font:10px/1.3 ui-monospace,monospace;color:#6d756e;margin-top:4px}.foot{font:14px/1.7 system-ui,sans-serif;color:var(--muted)}.base-text{font-size:22px;line-height:1.5;max-width:none;margin:3px 0}.quote-label{font:12px/1.5 system-ui,sans-serif;color:var(--muted);margin-bottom:4px}.control-point{cursor:pointer}.control-point[aria-pressed=true] .row-bg{fill:#eef3eb}.control-point .row-bg{fill:transparent}.control-point:focus .row-bg{stroke:#174f68;stroke-width:2;stroke-dasharray:3 2}.control-detail{background:#f1f4ef;min-height:175px}.control-detail p{margin:6px 0}.variant-table{font-size:13px;margin-top:16px}.variant-table td:nth-child(2){font-family:Georgia,serif;font-size:16px;min-width:260px}.variant-table button{padding:6px 8px;text-align:left;font-size:13px}.variant-table button[aria-pressed=true]{background:#e1ebdf}.variant-table .number{font-variant-numeric:tabular-nums;white-space:nowrap}.margins{font:14px/1.65 system-ui,sans-serif;padding-top:10px}.margins strong{font-weight:600}.method{background:#f0f2eb;border-left:4px solid #adba9d;padding:16px 21px}.method p{font-size:16px;margin:5px 0}.notice{font:14px/1.7 system-ui,sans-serif}.download{display:inline-block;margin-top:6px}.navlink{display:inline-block;margin-bottom:12px}.sr-only{position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}details{margin-top:18px}summary{cursor:pointer;font:15px/1.6 system-ui,sans-serif}pre{max-height:350px;overflow:auto;white-space:pre-wrap;word-break:break-word;font-size:11px;background:white;border:1px solid var(--line);padding:15px}
@media(max-width:850px){main{padding:24px 19px}.principles,.readings-grid,.two{grid-template-columns:1fr}.principles{gap:9px}.principles article{padding:10px 13px}.lead{font-size:19px}.panel{padding:17px}.chart{margin-left:0;margin-right:0;overflow-x:auto}.chart svg{width:780px;max-width:none}.readings-grid .panel{padding:17px 12px}h2{font-size:26px}.detail{min-height:0}.variant-table td:nth-child(2){min-width:210px}select{min-width:0;width:100%}.controls label{width:100%}}
@media(prefers-reduced-motion:no-preference){button{transition:background .12s}}
</style></head><body><main>
<nav aria-label="Study navigation"><a href="/post/2026-10-16-when-a-motif-returns-embeddings-rag/">← Back to the essay</a><a href="/research/motif-arcs/returns.html">Explore the returns</a><a href="#control-section">Original-sentence control</a><a href="#datos">Data and limitations</a></nav>
<header><div class="kicker" style="margin-top:32px">One motif, several questions</div><h1>Close in space, close in meaning?</h1><p class="lead">Two passages can share vocabulary, characters and a situation while making incompatible claims. They can also use different words to maintain the same position. Reading these curves requires returning to the proposition: <em>what is claimed, who claims it, and when it applies</em>.</p></header>
<div class="principles"><article><h3>1. Semantic proximity</h3><p>Cosine similarity compares the vectors of two complete text blocks. Here it helps locate echoes; it does not decide whether their claims are compatible.</p></article><article><h3>2. Relations between ideas</h3><p>To identify opposition, we need to fix the referents, scope, time and modality. A different participant or date does not, by itself, create a contradiction.</p></article><article><h3>3. Agreement between readers</h3><p>When two providers assign the same label, that shows consistency between their readings. It neither replaces a justification nor makes the label a literary truth.</p></article></div>
<section class="section" aria-labelledby="songs-title"><div class="kicker">The songs</div><h2 id="songs-title">Follow the echoes without mistaking them for a position</h2><p>The reference stays fixed: the first selected passage in each pair. Each point compares one song block with that reference in 1,024 dimensions. Both curves share an axis, but the models retain their own similarity scales.</p>
<div class="controls"><label for="song-select">Choose a song<select id="song-select"></select></label></div>
<h3 id="song-title"></h3><p id="song-meta" class="songmeta"></p>
<div class="legend" aria-label="Legend"><span><i class="keyline"></i>text-embedding-3-small · 1,024 dimensions</span><span><i class="keyline large"></i>text-embedding-3-large · 1,024 dimensions</span><span><i class="keyring"></i>Selected pair</span></div>
<p id="song-chart-description" class="sr-only">Cosine similarity curves relative to the first passage. Each block is a button that can be reached with Tab and selected with Enter or Space. The same values are available through the numbered buttons below.</p>
<div id="song-chart" class="chart"></div><p class="hint">Hover over a point, tap it, or select a block with the keyboard. The gray background marks blocks outside the selected pair; the lines follow block order only. On mobile, scroll horizontally to see the full chart.</p>
<div id="block-buttons" class="block-buttons" aria-label="Select a block"></div>
<div class="panel detail" aria-live="polite" aria-atomic="true"><h3 id="block-title"></h3><p id="block-location" class="ui" style="font-size:14px"></p><div id="block-scores" class="scores"></div><p class="source" id="block-source"></p></div>
<div class="note"><h3 id="mechanism"></h3><p id="editorial-reading"></p><p id="counterreading" class="muted"></p><p class="source" id="editorial-sources"></p></div>
<div class="method"><p>A dip means lower similarity to the anchor; it does not establish opposing ideas, an emotional change or an event. The anchor has a cosine similarity of 1 with itself by construction.</p><p>Blocks contain up to six retained lines; single-word lines and headings are omitted. Blocks do not necessarily align with verses, individual speaking turns or complete propositions.</p></div>
</section>
<section class="section" aria-labelledby="readings-title"><div class="kicker">Changing the context</div><h2 id="readings-title">Where do the readers agree, and where do they differ?</h2><p>The pair stays the same; the supplied evidence changes. Each card compares OpenAI and Anthropic labels for <strong>relation</strong>, <strong>voice</strong> and <strong>event</strong>. Agreement is highlighted separately for each field: a single agreement label would hide meaningful differences.</p><div class="legend"><span style="background:var(--agree);padding:3px 8px">Same label</span><span style="background:var(--disagree);padding:3px 8px">Different labels</span></div>
<div id="reader-panels" class="readings-grid"></div>
<div class="method"><h3>The event field has a design problem</h3><p>The original schema required a choice among <em>actual, hypothetical, quoted, recalled</em> and <em>none</em>. It mixes two questions: whether something happened and how it is presented. An event that happened can also be quoted or remembered. A difference in this field may therefore reflect a different interpretation, overlapping categories, or both.</p><p>With all retained blocks, the readers agree on 8/8 relation labels, 7/8 voice labels and 2/8 event labels. That contrast calls for revisiting the questions as well as the answers.</p></div>
<p class="notice muted">These are eight cases selected after the pilot, with two different context budgets. The displayed labels pass the source-address and target-pair binding checks; those checks do not verify that the text supports the interpretation. These are neither accuracy measurements nor independent tests of generalization.</p></section>
<section class="section" id="control-section" aria-labelledby="control-title"><div class="kicker">A smaller, more explicit control</div><h2 id="control-title">Separate the topic from what the sentence claims</h2><p>All the texts can be read here: 56 original sentences in four families, each with Spanish and English versions. Every template compares a base sentence with six variations. The negation is intended to be incompatible with the base when referents, time and scope remain fixed; changes in participant, time and modality require different questions.</p>
<div id="control-content"><div class="controls"><label for="control-select">Choose a template<select id="control-select"></select></label></div>
<div class="panel"><p class="quote-label">Base sentence · reference for all twelve points</p><p id="base-text" class="base-text"></p></div>
<div class="legend"><span><i class="keyline"></i>text-embedding-3-small</span><span><i class="keyline large"></i>text-embedding-3-large</span></div>
<p id="control-chart-description" class="sr-only">Six variations of the base sentence, in a fixed order. Each row compares cosine similarities from two models. Use Tab to reach each transformation and Enter or Space to show its text and intended relation.</p><div id="control-chart" class="chart"></div><p class="hint">On mobile, scroll horizontally to see the points. The complete texts and values are also in the table below.</p>
<div class="panel control-detail" aria-live="polite" aria-atomic="true"><h3 id="variant-title"></h3><p id="variant-text" class="base-text"></p><p id="variant-meaning" class="ui" style="font-size:14px"></p><div id="variant-scores" class="scores"></div></div>
<div class="table-wrap"><table class="variant-table"><caption class="sr-only">Complete texts and cosine similarities for every variation</caption><thead><tr><th>Transformation</th><th>Original control sentence</th><th>small</th><th>large</th></tr></thead><tbody id="variant-table"></tbody></table></div>
<div id="control-margins" class="margins"></div></div>
<div class="method" style="margin-top:20px"><h3>What this control supports</h3><p>In three of the eight templates, small ranks the negation above the paraphrase; large does not do so in these templates. This reveals a specific sensitivity to phrasing. It does not establish an overall winner: the eight templates share four families, and negation changes fewer words than paraphrasing.</p><p>Lexical overlap has not been controlled for, and no threshold has been fitted. A high score for a temporal or modal variation is not necessarily an error: it preserves the topic while changing the time or strength of the claim. The control helps formulate a question that distance alone cannot answer.</p></div>
</section>
<footer class="section foot" id="datos"><h2>Data behind this view</h2><p>This view uses previously computed vectors and saved readings. Changing a selection makes no provider calls. The data file contains cosine similarities, block identifiers, labels, authored interpretive paraphrases and original control sentences. It contains no song lyrics, credentials or extended provider responses.</p><a id="download-data" class="download" download="convergence-public-data.json">Download the public data for this view (JSON)</a><details><summary>Inspect the data embedded in this page</summary><pre id="data-preview"></pre></details><p>Exploratory analysis · October 16, 2026. <a href="/post/2026-10-16-when-a-motif-returns-embeddings-rag/">Continue to the essay’s conclusions</a>.</p></footer>
</main>
<script id="public-data" type="application/json">__PUBLIC_DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('public-data').textContent),$=id=>document.getElementById(id);
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const MODELS=['small','large'],COLORS={small:'#227f83',large:'#79549e'};
const LABELS={relation:{stable:'Preserved',recontextualized:'Recontextualized',voice_contrast:'Voice contrast',insufficient:'Insufficient evidence'},voice:{same:'Same role',distinct:'Distinct roles',unclear:'Unresolved'},event:{actual:'Presented as having happened',hypothetical:'Hypothetical',quoted:'Quoted',recalled:'Recalled',none:'No event identified'}};
const KINDS=['paraphrase','negation','voice','time','modality','unrelated'];
const KIND_LABELS={paraphrase:'Paraphrase',negation:'Negation',voice:'Different participant',time:'Different time',modality:'Different modality',unrelated:'Different topic'};
const KIND_EXPLANATION={paraphrase:'Intended to preserve the proposition through different wording.',negation:'Intended to negate the claim with the same referents, time and scope.',voice:'Changes who participates. These are distinct claims that can coexist; they do not establish agreement or contradiction between people.',time:'Changes the time to which the claim refers. Different times allow different situations.',modality:'Replaces an assertion with a possibility. The topic remains, but the degree of commitment changes.',unrelated:'Changes the topic. A person’s name may remain without preserving the proposition.'};
let caseIndex=0,blockIndex=0,controlIndex=1,variant='negation';
const fixed=x=>Number(x).toFixed(3);
function blockLocation(c,i){const ids=c.geometry.small.block_ids,f=ids.indexOf(c.first),r=ids.indexOf(c.return);return i<f?'Before the first selected appearance':i===f?'First selected appearance · reference':i<r?'Between the two selected appearances':i===r?'Selected return':'After the selected return';}
function readSong(){return data.cases[caseIndex];}
function showSong(){
 const c=readSong(),g=c.geometry.small;blockIndex=g.block_ids.indexOf(c.return);
 $('song-title').textContent=c.title;$('song-meta').textContent=`${c.artist} · ${c.album} (${c.year}) · pair ${c.first} → ${c.return}`;
 $('mechanism').textContent=c.note.mechanism;$('editorial-reading').textContent=c.note.reading;
 $('counterreading').textContent='An alternative reading worth keeping: '+c.note.counterreading;
 $('editorial-sources').textContent='Source addresses for the authored reading: '+[...new Set(c.note.stage_ids.flat())].join(' · ')+'. This is the author’s interpretation, not an independent reference label.';
 drawSong(c);renderReaders(c);selectBlock(blockIndex);
}
function drawSong(c){
 const g=c.geometry.small,n=g.block_ids.length,f=g.block_ids.indexOf(c.first),r=g.block_ids.indexOf(c.return),W=1080,H=420,L=69,R=27,T=28,B=57;
 const x=i=>L+(W-L-R)*(n===1?.5:i/(n-1)),y=v=>H-B-(H-B-T)*v;
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Similarity of blocks in ${esc(c.title)} to ${esc(c.first)}" aria-describedby="song-chart-description">`;
 if(f>0)svg+=`<rect x="${L}" y="${T}" width="${x(f)-L-(x(1)-x(0))/2}" height="${H-B-T}" fill="#f0f1ec"/>`;
 if(r<n-1)svg+=`<rect x="${x(r)+(x(1)-x(0))/2}" y="${T}" width="${W-R-x(r)-(x(1)-x(0))/2}" height="${H-B-T}" fill="#f0f1ec"/>`;
 for(const tick of [0,.25,.5,.75,1])svg+=`<line class="grid" x1="${L}" x2="${W-R}" y1="${y(tick)}" y2="${y(tick)}"/><text class="axis-label" x="${L-12}" y="${y(tick)+5}" text-anchor="end">${tick.toFixed(2)}</text>`;
 svg+=`<line id="selected-line" x1="${x(r)}" x2="${x(r)}" y1="${T}" y2="${H-B}" stroke="#748b7c" stroke-width="1" stroke-dasharray="4 4"/>`;
 for(const j of [f,r])svg+=`<line x1="${x(j)}" x2="${x(j)}" y1="${T}" y2="${H-B}" stroke="#ad771f" stroke-width="1" stroke-dasharray="2 3"/>`;
 for(const model of MODELS){const vals=c.geometry[model].cosine_to_first_target;svg+=`<path d="${vals.map((v,i)=>(i?'L':'M')+x(i)+','+y(v)).join(' ')}" fill="none" stroke="${COLORS[model]}" stroke-width="2.4" ${model==='large'?'stroke-dasharray="7 4"':''}/>`;}
 for(let i=0;i<n;i++){
  svg+=`<g class="point" data-block="${i}" tabindex="0" role="button" aria-pressed="false" aria-label="Block ${i+1}, ${esc(g.block_ids[i])}. ${esc(blockLocation(c,i))}. small ${fixed(c.geometry.small.cosine_to_first_target[i])}, large ${fixed(c.geometry.large.cosine_to_first_target[i])}">`;
  svg+=`<rect class="hit" x="${x(i)-14}" y="${T-5}" width="28" height="${H-B-T+10}"/>`;
  for(const model of MODELS){const yy=y(c.geometry[model].cosine_to_first_target[i]);if([f,r].includes(i))svg+=`<circle cx="${x(i)}" cy="${yy}" r="9" fill="none" stroke="#ad771f" stroke-width="1.6"/>`;svg+=model==='small'?`<circle class="small-dot" cx="${x(i)}" cy="${yy}" r="4.8" fill="${COLORS[model]}" stroke="white" stroke-width="1"/>`:`<rect class="large-dot" x="${x(i)-4.5}" y="${yy-4.5}" width="9" height="9" fill="${COLORS[model]}" stroke="white" stroke-width="1"/>`;}
  svg+=`<title>${esc(g.block_ids[i])}: small ${fixed(c.geometry.small.cosine_to_first_target[i])}; large ${fixed(c.geometry.large.cosine_to_first_target[i])}</title></g><text class="axis-label" x="${x(i)}" y="${H-B+24}" text-anchor="middle">${i+1}</text>`;
 }
 svg+=`<text class="axis-label" x="${(L+W-R)/2}" y="${H-7}" text-anchor="middle">Block position in the song</text><text class="axis-label" transform="translate(16,${(T+H-B)/2}) rotate(-90)" text-anchor="middle">Cosine similarity to the first passage</text></svg>`;
 $('song-chart').innerHTML=svg;
 $('block-buttons').innerHTML=g.block_ids.map((id,i)=>`<button type="button" data-block-button="${i}" class="${[c.first,c.return].includes(id)?'target':''}" aria-label="Select ${esc(id)}. ${esc(blockLocation(c,i))}" aria-pressed="false">${i+1}</button>`).join('');
 document.querySelectorAll('[data-block]').forEach(node=>{const select=()=>selectBlock(Number(node.dataset.block));node.addEventListener('mouseenter',select);node.addEventListener('focus',select);node.addEventListener('click',select);node.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select();}});});
 document.querySelectorAll('[data-block-button]').forEach(button=>button.addEventListener('click',()=>selectBlock(Number(button.dataset.blockButton))));
}
function selectBlock(i){
 const c=readSong(),g=c.geometry.small;blockIndex=i;$('block-title').textContent=`Block ${i+1} · ${g.block_ids[i]}`;$('block-location').textContent=blockLocation(c,i);
 $('block-scores').innerHTML=`<span class="small-score">small: <strong>${fixed(c.geometry.small.cosine_to_first_target[i])}</strong></span><span class="large-score">large: <strong>${fixed(c.geometry.large.cosine_to_first_target[i])}</strong></span>`;
 $('block-source').textContent=`Comparison: ${c.first} ↔ ${g.block_ids[i]}. Both vectors have 1,024 dimensions; this curve does not use a PCA or UMAP projection.`;
 document.querySelectorAll('[data-block]').forEach(el=>el.setAttribute('aria-pressed',String(Number(el.dataset.block)===i)));
 document.querySelectorAll('[data-block-button]').forEach(el=>el.setAttribute('aria-pressed',String(Number(el.dataset.blockButton)===i)));
 const line=$('selected-line'),x=69+(1080-69-27)*i/(g.block_ids.length-1);line.setAttribute('x1',x);line.setAttribute('x2',x);
}
function renderReaders(c){
 $('reader-panels').innerHTML=['endpoints','ordered_song'].map(policy=>{
  const rows=Object.fromEntries(c.readings.filter(r=>r.policy===policy).map(r=>[r.provider,r]));
  return `<article class="panel"><h3>${policy==='endpoints'?'Only the two selected passages':'All retained blocks'}</h3><p class="hint">${policy==='endpoints'?'The pair is included by construction.':'Order is preserved and the remaining filtered blocks are added.'}</p><div class="table-wrap"><table><thead><tr><th>Question</th><th>OpenAI</th><th>Anthropic</th></tr></thead><tbody>${[['relation','Relation'],['voice','Voice'],['event','Event']].map(([field,label])=>{const same=rows.openai[field]===rows.anthropic[field];return `<tr class="${same?'agree':'disagree'}"><th scope="row">${label}<span class="status-label">${same?'Agree':'Differ'}</span></th>${['openai','anthropic'].map(provider=>`<td>${esc(LABELS[field][rows[provider][field]]??rows[provider][field])}<span class="raw">${esc(rows[provider][field])}</span></td>`).join('')}</tr>`;}).join('')}</tbody></table></div><p class="hint">${Object.values(rows).every(r=>r.source_contract_valid)?'Both outputs pass the source-address and target-pair binding checks.':'At least one output fails the source checks; do not treat it as validated evidence.'}</p></article>`;
 }).join('');
}
function currentControl(){return data.controls.templates[controlIndex];}
function showControl(){
 const c=currentControl();$('base-text').textContent=c.texts.base;$('base-text').lang=c.language;drawControl(c);
 $('variant-table').innerHTML=KINDS.map(kind=>`<tr><th scope="row"><button type="button" data-variant-button="${kind}" aria-pressed="false">${KIND_LABELS[kind]}</button></th><td lang="${esc(c.language)}">${esc(c.texts[kind])}</td><td class="number">${fixed(c.cosines.small[kind])}</td><td class="number">${fixed(c.cosines.large[kind])}</td></tr>`).join('');
 document.querySelectorAll('[data-variant-button]').forEach(button=>button.addEventListener('click',()=>selectVariant(button.dataset.variantButton)));
 $('control-margins').innerHTML='<strong>Margin for this template: cosine(base, paraphrase) − cosine(base, negation).</strong><br>'+MODELS.map(model=>`${model}: ${c.margins[model]>=0?'+':''}${fixed(c.margins[model])}`).join(' · ')+'. A negative margin means the negation ranks above the paraphrase in this comparison; it is not an overall error rate.';
 selectVariant(variant);
}
function drawControl(c){
 const W=1080,H=438,L=204,R=38,T=24,B=53,x=v=>L+(W-L-R)*v,y=i=>T+33+i*55;
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Cosine similarities for six variations of the ${esc(c.label)} template" aria-describedby="control-chart-description">`;
 for(const tick of [0,.25,.5,.75,1])svg+=`<line class="grid" x1="${x(tick)}" x2="${x(tick)}" y1="${T}" y2="${H-B}"/><text class="axis-label" x="${x(tick)}" y="${H-B+24}" text-anchor="middle">${tick.toFixed(2)}</text>`;
 KINDS.forEach((kind,i)=>{svg+=`<g class="control-point" data-variant="${kind}" role="button" tabindex="0" aria-pressed="false" aria-label="${esc(KIND_LABELS[kind])}. small ${fixed(c.cosines.small[kind])}, large ${fixed(c.cosines.large[kind])}. ${esc(c.texts[kind])}"><rect class="row-bg" x="0" y="${y(i)-23}" width="${W}" height="49" rx="5"/><text x="${L-16}" y="${y(i)+5}" text-anchor="end" font-size="15" fill="#25312f">${esc(KIND_LABELS[kind])}</text>`;
 for(const model of MODELS){const xx=x(c.cosines[model][kind]),yy=y(i)+(model==='small'?-7:8);svg+=model==='small'?`<circle cx="${xx}" cy="${yy}" r="5" fill="${COLORS[model]}"/>`:`<rect x="${xx-4.5}" y="${yy-4.5}" width="9" height="9" fill="${COLORS[model]}"/>`;svg+=`<text x="${xx-10}" y="${yy+4}" text-anchor="end" font-size="11" fill="${COLORS[model]}">${fixed(c.cosines[model][kind])}</text>`;}
 svg+='</g>';});
 svg+=`<text class="axis-label" x="${(L+W-R)/2}" y="${H-5}" text-anchor="middle">Cosine similarity to the base sentence · fixed order of transformations</text></svg>`;$('control-chart').innerHTML=svg;
 document.querySelectorAll('[data-variant]').forEach(node=>{const select=()=>selectVariant(node.dataset.variant);node.addEventListener('mouseenter',select);node.addEventListener('focus',select);node.addEventListener('click',select);node.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select();}});});
}
function selectVariant(kind){
 variant=kind;const c=currentControl();$('variant-title').textContent=KIND_LABELS[kind];$('variant-text').textContent=c.texts[kind];$('variant-text').lang=c.language;$('variant-meaning').textContent=KIND_EXPLANATION[kind];
 $('variant-scores').innerHTML=MODELS.map(model=>`<span class="${model}-score">${model}: <strong>${fixed(c.cosines[model][kind])}</strong></span>`).join('');
 document.querySelectorAll('[data-variant]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.variant===kind)));
 document.querySelectorAll('[data-variant-button]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.variantButton===kind)));
}
$('song-select').innerHTML=data.cases.map((c,i)=>`<option value="${i}">${esc(c.artist+' · '+c.title)}</option>`).join('');
$('song-select').addEventListener('change',()=>{caseIndex=Number($('song-select').value);showSong();});
if(data.controls){$('control-select').innerHTML=data.controls.templates.map((c,i)=>`<option value="${i}">${esc(c.label+' · '+(c.language==='es'?'Spanish':'English'))}</option>`).join('');$('control-select').value=String(controlIndex);$('control-select').addEventListener('change',()=>{controlIndex=Number($('control-select').value);showControl();});showControl();}else{$('control-content').innerHTML='<p>Control results are not included in this build yet.</p>';}
const publicJSON=JSON.stringify(data,null,2);$('data-preview').textContent=publicJSON;
$('download-data').href=URL.createObjectURL(new Blob([publicJSON],{type:'application/json;charset=utf-8'}));
showSong();
</script></body></html>'''


def main():
    payload = public_data()
    safe = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.replace('__PUBLIC_DATA__', safe))
    print(OUT)
    print(f"{len(payload['cases'])} songs; {len(payload['controls']['templates']) if payload['controls'] else 0} control templates; {OUT.stat().st_size:,} bytes")


if __name__ == '__main__':
    main()
