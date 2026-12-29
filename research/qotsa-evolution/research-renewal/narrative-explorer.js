(() => {
  'use strict';
  const root = document.querySelector('#qotsa-narrative-lab')?.shadowRoot || document;
  const dataURL = new URL('narrative-explorer.json', document.currentScript?.src || location.href);
  const $ = id => root.querySelector('#'+id);
  const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const number = (v, signed = false) => (signed && v > 0 ? '+' : '') + v.toFixed(3).replace('.', ',');
  const colors = {early:'#46778d', late:'#a87443'};
  const positionName = {early:'Primer pasaje', late:'Retorno'};
  const labels = {supported:'Apoya el perfil', unsupported:'No lo apoya', unclear:'Lo considera ambiguo'};
  const encoderMenu = {large:'OpenAI large',small:'OpenAI small',e5:'E5 instruct',tfidf:'TF–IDF 1+2',tfidf_unigram:'TF–IDF 1'};
  let data;
  let state = {caseId:'CP02', encoder:'large', wording:'A', window:6, metric:'impact_margin'};
  const rowFor = (cid, model, wording, w) => data.rows.find(r => r.case_id===cid && r.encoder===model && r.prototype_set===wording && r.window===w);
  const selectedCase = () => data.cases.find(c => c.case_id === state.caseId);
  const point = (x,y,r,color,extra='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" ${extra}/>`;

  function affinityPlot(rows) {
    const width=430,height=330,left=66,right=405,top=32,bottom=266;
    const values=rows.flatMap(r=>['early','late'].flatMap(p=>[r[p].cos_A,r[p].cos_B]));
    let lo=Math.floor((Math.min(...values)-0.04)*20)/20,hi=Math.ceil((Math.max(...values)+0.04)*20)/20;
    lo=Math.max(-1,lo);hi=Math.min(1,hi);if(hi-lo<.15){hi+=.075;lo-=.075;}
    const x=v=>left+(v-lo)/(hi-lo)*(right-left), y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
    let s=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Afinidad de los pasajes con A y B. El eje horizontal es coseno con A y el vertical coseno con B."><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill="#a7afa9"/></marker></defs>`;
    s+=`<path d="M${left},${top} L${left},${bottom} L${right},${bottom}" fill="none" stroke="#b8c6c6"/><path d="M${left},${bottom} L${right},${top}" fill="none" stroke="#cbd3d0" stroke-dasharray="4 4"/>`;
    for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;s+=`<line x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${bottom}" stroke="#edf0ed"/><line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#edf0ed"/><text x="${x(v)}" y="${bottom+20}" text-anchor="middle">${number(v)}</text><text x="${left-10}" y="${y(v)+4}" text-anchor="end">${number(v)}</text>`;}
    s+=`<text x="${left+12}" y="${top+17}">Mayor afinidad con B</text><text x="${right-8}" y="${bottom-10}" text-anchor="end">Mayor afinidad con A</text>`;
    for(const row of rows){if(row.window===state.window)continue;for(const p of ['late','early'])s+=point(x(row[p].cos_A),y(row[p].cos_B),3,colors[p],'opacity=".2"');}
    const row=rows.find(r=>r.window===state.window),e=row.early,l=row.late;
    if(Math.abs(e.cos_A-l.cos_A)+Math.abs(e.cos_B-l.cos_B)>1e-8)s+=`<line x1="${x(e.cos_A)}" y1="${y(e.cos_B)}" x2="${x(l.cos_A)}" y2="${y(l.cos_B)}" stroke="#a7afa9" stroke-width="1.5" marker-end="url(#arrow)"/>`;
    for(const p of ['late','early'])s+=`<g>${point(x(row[p].cos_A),y(row[p].cos_B),p==='late'?9:6,colors[p],'stroke="white" stroke-width="1.5"')}<title>${esc(positionName[p])}: cosA ${number(row[p].cos_A)}; cosB ${number(row[p].cos_B)}</title></g>`;
    s+=`<text x="${(left+right)/2}" y="310" text-anchor="middle" class="axis-title">Afinidad con A →</text><text transform="translate(16,150) rotate(-90)" text-anchor="middle" class="axis-title">Afinidad con B →</text><text x="${left}" y="14">Rango ampliado de las afinidades observadas</text></svg>`;
    return s;
  }

  function contextPlot(rows){
    const width=430,height=330,left=60,right=401,top=32,bottom=266;
    const max=Math.max(.05,...rows.flatMap(r=>[Math.abs(r.early.margin_B_minus_A),Math.abs(r.late.margin_B_minus_A)]));
    const lim=Math.ceil(max*1.15*20)/20,x=i=>left+i*(right-left)/3,y=v=>(top+bottom)/2-v/lim*(bottom-top)/2;
    let s=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Margen B menos A al cambiar el contexto. Azul primer pasaje, ocre retorno. Cada ventana se codifica por separado.">`;
    for(const v of [-lim,-lim/2,0,lim/2,lim])s+=`<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="${v===0?'#9daaa9':'#e6eae6'}"/><text x="${left-8}" y="${y(v)+4}" text-anchor="end">${number(v,true)}</text>`;
    s+=`<text x="${left}" y="16">B−A · arriba favorece B; abajo, A</text>`;
    const selectedIndex=[0,1,3,6].indexOf(state.window);
    s+=`<rect x="${x(selectedIndex)-17}" y="${top}" width="34" height="${bottom-top}" fill="#dce6e0" opacity=".4"/>`;
    for(const p of ['early','late']){
      const val=rows.map(r=>r[p].margin_B_minus_A);
      s+=`<path d="M${x(0)},${y(val[0])} L${x(1)},${y(val[1])}" fill="none" stroke="${colors[p]}" stroke-dasharray="3 5"/><path d="M${x(1)},${y(val[1])} L${x(2)},${y(val[2])} L${x(3)},${y(val[3])}" fill="none" stroke="${colors[p]}" stroke-width="2"/>`;
      rows.forEach((r,i)=>{s+=`<g><circle cx="${x(i)}" cy="${y(val[i])}" r="${i===selectedIndex?6:4}" fill="${colors[p]}" stroke="white" stroke-width="1.4"/><title>${esc(positionName[p])}, ${r.window===0?'palabra aislada':r.window+' líneas'}: ${number(val[i],true)}</title></g>`;});
    }
    ['palabra','1','3','6'].forEach((name,i)=>{s+=`<g class="window-target" role="button" tabindex="0" data-window="${[0,1,3,6][i]}" aria-label="Elegir ${i===0?'palabra aislada':name+' líneas'}"><rect x="${x(i)-30}" y="${bottom+3}" width="60" height="31" fill="transparent"/><text x="${x(i)}" y="${bottom+22}" text-anchor="middle">${name}</text></g>`;});
    s+=`<text x="${(left+right)/2}" y="310" text-anchor="middle" class="axis-title">Cantidad de líneas suministradas</text></svg>`;
    return s;
  }

  function ablations(){
    const rows=data.ablations.filter(r=>r.case_id===state.caseId&&r.encoder===state.encoder&&r.prototype_set===state.wording);
    if(!rows.length){$('ablation-plot').innerHTML='<p class="empty-state">Este control de persistencia no recibió eliminaciones de líneas. Se conservaron sus ventanas y juicios, sin fabricar una prueba adicional.</p>';$('line-guide').textContent='';return;}
    const guide=data.source_guide.find(g=>g.case_id===state.caseId);
    const lim=Math.max(.001,...rows.map(r=>Math.abs(r[state.metric])))*1.08;
    const metricLabel=state.metric==='impact_margin'?'contraste B−A':'afinidad con B';
    $('ablation-plot').innerHTML='<div class="legend-inline"><span>Retirar aumenta el '+metricLabel+'</span><span>Retirar reduce el '+metricLabel+'</span></div>'+rows.map(r=>{
      const line=guide.lines.find(l=>l.line_id===r.removed_line_id),v=r[state.metric],percent=Math.abs(v)/lim*50;
      return `<div class="ablation-row"><div class="line-label"><strong>${esc(r.removed_line_id)}${r.removed_is_anchor?'<span class="anchor-badge">ANCLA</span>':''}</strong>${esc(line.paraphrase_es)}<span class="small-note"> ${r.removed_words} palabras · ${line.exact_text_occurrences_in_window} aparición${line.exact_text_occurrences_in_window>1?'es':''} de ese texto</span></div><div class="bar-track" aria-hidden="true"><span class="bar ${v<0?'negative':''}" style="left:${v<0?50-percent:50}%;width:${percent}%"></span></div><div class="ablation-value">${number(v,true)}</div></div>`;
    }).join('');
    const anchor=rows.find(r=>r.removed_is_anchor),rank=state.metric==='impact_margin'?anchor.rank_impact_margin_among_six:anchor.rank_impact_cos_B_among_six;
    $('line-guide').innerHTML=`<p class="small-note">Impacto = medición con seis líneas − medición con cinco. El ancla ocupa el puesto ${rank} de seis por impacto en ${metricLabel}. Las paráfrasis describen las líneas; el encoder recibió los textos originales, no estas explicaciones.</p>`;
  }

  function readerResults(){
    if(state.window===0){$('reader-results').innerHTML='<p class="empty-state">Los lectores no evaluaron la palabra aislada. La igualdad del vector entre posiciones se construyó usando una entrada idéntica.</p>';return;}
    const rows=data.readers.filter(r=>r.case_id===state.caseId&&r.window===state.window);
    let table='<div class="table-wrap"><table><thead><tr><th>Lector</th><th>Primer pasaje · A</th><th>Primer pasaje · B</th><th>Retorno · A</th><th>Retorno · B</th></tr></thead><tbody>';
    for(const row of rows){
      const audit=data.source_audit.find(a=>a.case_id===state.caseId&&a.window===state.window&&a.provider===row.provider);
      table+=`<tr><th>${row.provider==='openai'?'GPT-5.4 mini':'Claude Haiku 4.5'}</th>`;
      for(const position of ['early','late'])for(const fun of ['A','B']){
        const a=row.assessments.find(a=>a.position===position&&a.prototype_set===state.wording&&a.function===fun),valid=a.field_errors.length===0;
        const review=audit?.assessments.find(r=>r.position===position&&r.prototype_set===state.wording&&r.function===fun);
        table+=`<td><span class="status ${valid?a.status:'invalid'}">${valid?labels[a.status]:'Cita fuera del extracto'}</span><div class="ids">${a.evidence.length?esc(a.evidence.join(' · ')):'Sin citas positivas'}</div>`;
        table+=review?`<details><summary>Cotejo con la fuente</summary><p>${esc(review.reason_es)}</p><p>Alcance: ${esc(review.audit_source_support)}. Este cotejo es posterior a la respuesta.</p></details>`:'<p class="small-note">Sin cotejo semántico completo de esta ventana. Dirección válida ≠ apoyo demostrado.</p>';
        table+='</td>';
      }
      table+='</tr>';
    }
    table+='</tbody></table></div><p class="small-note">Flujo ejecutado: recuperar ventanas fijadas → interpretar perfiles → validar direcciones. La validación final comprueba formato y pertenencia de citas, no comprensión ni verdad. La etiqueta global de “cambio” no se usa por su ambigüedad.</p>';
    $('reader-results').innerHTML=table;
  }

  function render(){
    const c=selectedCase(),rows=[0,1,3,6].map(k=>rowFor(state.caseId,state.encoder,state.wording,k));
    const selected=rows.find(r=>r.window===state.window);
    $('case-question').textContent=c.question_es;
    $('early-reading').textContent=c.reading_es.early;$('late-reading').textContent=c.reading_es.late;
    $('early-anchor').textContent=c.early_anchor;$('late-anchor').textContent=c.late_anchor;
    $('reading-limit').textContent=c.reading_limit_es;
    for(const f of ['A','B']){$('label-'+f).textContent=c.labels_es[f];$('prototype-'+f).textContent=c.prototypes[state.wording][f];}
    $('affinity-plot').innerHTML=affinityPlot(rows);$('context-plot').innerHTML=contextPlot(rows);
    $('numeric-reading').innerHTML=state.window===0?'La misma palabra aislada se usó en ambos lugares. La identidad de sus vectores y la diferencia cero entre posiciones son consecuencias de esa construcción.':`<span class="early"><strong>Primer pasaje:</strong></span> A ${number(selected.early.cos_A)} · B ${number(selected.early.cos_B)} · B−A ${number(selected.early.margin_B_minus_A,true)}. <span class="late"><strong>Retorno:</strong></span> A ${number(selected.late.cos_A)} · B ${number(selected.late.cos_B)} · B−A ${number(selected.late.margin_B_minus_A,true)}. La diferencia de márgenes es ${number(selected.delta_margin,true)}; las entradas tienen ${selected.early_words} y ${selected.late_words} palabras.`;
    $('model-id').textContent='Representación seleccionada: '+data.encoders[state.encoder]+'. Cada espacio se calculó por separado.';
    const wins=data.windows.filter(w=>w.case_id===state.caseId&&w.window===state.window);
    $('window-ids').textContent=state.window===0?'Entrada de control: palabra idéntica en ambas posiciones.':wins.map(w=>`${positionName[w.position]}: ${w.line_ids.join(', ')}${w.boundary_shifted?' (ventana desplazada por límite de fuente)':''}`).join('. ');
    ablations();readerResults();
    root.querySelectorAll('.window-target').forEach(el=>{const activate=()=>{$('window').value=el.dataset.window;state.window=Number(el.dataset.window);render();};el.addEventListener('click',activate);el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate();}});});
  }

  fetch(dataURL).then(response=>{if(!response.ok)throw new Error('saved_data_unavailable');return response.json();}).then(saved=>{
    data=saved;
    $('case').innerHTML=data.cases.map(c=>`<option value="${esc(c.case_id)}">${esc(c.title)} · ${c.year}</option>`).join('');
    $('encoder').innerHTML=Object.entries(data.encoders).map(([id,name])=>`<option value="${esc(id)}">${esc(encoderMenu[id]||name)}</option>`).join('');
    $('case').value=state.caseId;$('encoder').value=state.encoder;
    for(const [id,key,convert] of [['case','caseId',String],['encoder','encoder',String],['wording','wording',String],['window','window',Number],['ablation-metric','metric',String]])$(id).addEventListener('change',()=>{state[key]=convert($(id).value);render();});
    $('load-status').textContent='';$('experiment').hidden=false;render();
  }).catch(()=>{$('load-status').textContent='No se pudieron cargar los resultados guardados. Abre esta vista desde el servidor local del estudio.';});
})();
