// Craftax adapter for build_forward_eval_viz's existing static viewer shell.
let groupIndex=0, selectedIndex=null, visible=[];
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=x=>x==null?'—':Number(x).toFixed(3);
const pred=x=>Array.isArray(x)?'{'+x.join(', ')+'}':String(x??'—');
const score=x=>'<span class="score '+(x>=1-1e-9?'s1':x<=0.003?'s0':'spart')+'">'+fmt(x)+'</span>';
const current=()=>DATA.groups[groupIndex];
const task=()=>$('taskFilter').value;
function conditions(){return current().conditions.filter(c=>c.task===task())}
function selectedConditions(){return conditions().filter(c=>$('modeFilter').value==='all'||c.name===$('modeFilter').value)}
function section(title,text,note=''){
  return '<div class="section"><h3>'+esc(title)+'</h3>'+(note?'<p class="meta">'+esc(note)+'</p>':'')+'<pre>'+esc(text||'(empty)')+'</pre></div>';
}
function detail(title,text,note=''){
  return '<details class="section"><summary>'+esc(title)+'</summary>'+(note?'<p class="meta">'+esc(note)+'</p>':'')+'<pre>'+esc(text||'(empty)')+'</pre></details>';
}
function renderOverview(){
  const columns=[['id','raw','ID raw'],['id','identity','ID identity'],['id','reference','ID reference'],
    ['id','learned','ID learned P'],['id','learned_with_beliefs','ID P + beliefs'],
    ['cfd','reference_raw','cFD ref → raw'],['cfd','reference_perceived','cFD reference'],
    ['cfd','learned_perceived','cFD learned P'],['cfd','learned_learned_with_beliefs_perceived','cFD P + beliefs']];
  $('overview').innerHTML='<div style="padding:12px"><b>All saved evaluations</b><p class="meta">Click a score to inspect its transitions. ID is the normalized set score; cFD is candidate-selection accuracy. Blind ID is recorded per evaluation pass. Missing cells have no saved result. Phase 2 is incomplete.</p></div><table><thead><tr><th>phase / decoder</th><th>drive</th><th>observation</th><th>blind ID</th>'+columns.map(x=>'<th>'+x[2]+'</th>').join('')+'</tr></thead><tbody>'+DATA.groups.map((g,i)=>'<tr><td>'+esc(g.phase)+(g.partial?' · partial':'')+'<br><small>'+esc(g.model)+'</small></td><td>'+esc(g.drive)+'</td><td>'+esc(g.arm)+'</td><td>'+fmt(g.blind)+'</td>'+columns.map(([t,n])=>{
    const c=g.conditions.find(c=>c.task===t&&c.name===n);return c?'<td><button class="btn" onclick="chooseCell('+i+',\''+t+'\',\''+n+'\')">'+fmt(c.score)+'</button></td>':'<td>—</td>';
  }).join('')+'</tr>').join('')+'</tbody></table>';
}
function renderGroups(){
  $('games').innerHTML=DATA.groups.map((g,i)=>'<button class="game '+(i===groupIndex?'active':'')+'" onclick="chooseGroup('+i+')"><b>'+esc(g.arm)+' · '+esc(g.drive)+'</b><small>'+esc(g.phase)+(g.partial?' · partial':'')+'<br>'+esc(g.model)+'</small></button>').join('');
}
function rebuildFilters(preferred='all'){
  let cs=conditions();
  if(!cs.length){$('taskFilter').value='id';cs=conditions()}
  $('modeFilter').innerHTML='<option value="all">all conditions</option>'+cs.map(c=>'<option value="'+esc(c.name)+'">'+esc(c.label)+'</option>').join('');
  if(cs.some(c=>c.name===preferred))$('modeFilter').value=preferred;
  const actions=[...new Set(cs.flatMap(c=>c.rows.map(r=>r.action)))].sort();
  $('actionFilter').innerHTML='<option value="all">all actions</option>'+actions.map(a=>'<option>'+esc(a)+'</option>').join('');
}
function renderSummary(){
  const g=current();
  $('summary').style.gridTemplateColumns='repeat(auto-fit,minmax(150px,1fr))';
  $('summary').innerHTML=conditions().map(c=>'<button class="stat '+(c.name==='raw'?'raw':'learned')+'" style="text-align:left;cursor:pointer" onclick="selectCondition(\''+c.name+'\')"><div class="k">'+esc(c.label)+' · n='+c.n+'</div><div class="v">'+fmt(c.score)+'</div><small>'+(c.task==='id'?'hit '+fmt(c.hit_rate)+' · singleton '+fmt(c.strict_accuracy):'chance '+fmt(c.chance))+'</small></button>').join('');
  const note=g.arm==='pixels'?'PNG frames below are for inspection. Raw and identity ID baselines supplied the hash-named paths as text; learned and reference perception read the PNGs.':'Integer layers show the exact stored categorical IDs. Display colours are arbitrary; inspect VEC for the scalar channels.';
  $('beliefs').innerHTML='<p class="meta">'+esc(g.key)+' · '+esc(g.source)+' · context K='+g.context_k+' · blind ID '+fmt(g.blind)+'</p><p class="meta">'+note+'</p>'+selectedConditions().map(c=>'<details class="beliefs"><summary>'+esc(c.label)+' · perception and beliefs</summary><div class="inside"><div class="path">'+esc(c.source)+'</div>'+section('Perception code',c.perception)+section('World knowledge',c.beliefs)+'</div></details>').join('');
}
function matches(i){
  const rows=selectedConditions().map(c=>c.rows[i]),f=$('exactFilter').value,a=$('actionFilter').value,q=$('search').value.toLowerCase();
  if(!rows.length)return false;
  if(f==='correct'&&!rows.some(r=>r.score>=1-1e-9))return false;
  if(f==='wrong'&&!rows.some(r=>r.score<1-1e-9))return false;
  if(a!=='all'&&rows[0].action!==a)return false;
  return !q||rows.some(r=>(r.action+' '+pred(r.pred??r.pred_index)+' '+r.prompt+' '+r.response).toLowerCase().includes(q));
}
function renderRows(){
  const cs=selectedConditions(),n=conditions()[0]?.n||0;
  visible=Array.from({length:n},(_,i)=>i).filter(matches);
  $('headrow').innerHTML='<th>#</th><th>true action</th>'+cs.map(c=>'<th>'+esc(c.label)+'<br>score / prediction</th>').join('');
  $('rows').innerHTML=visible.map(i=>'<tr onclick="openItem('+i+')" class="'+(selectedIndex===i?'selected':'')+'"><td>'+i+'</td><td><b>'+esc(cs[0].rows[i].action)+'</b></td>'+cs.map(c=>{
    const r=c.rows[i];return '<td>'+score(r.score)+' '+esc(task()==='id'?pred(r.pred):'option '+pred(r.pred_index))+'</td>';
  }).join('')+'</tr>').join('');
  $('count').textContent=visible.length+' / '+n+' transitions';
}
function renderAll(){
  renderGroups();renderSummary();renderRows();
  $('headerMeta').textContent=DATA.groups.length+' groups · '+DATA.summary_checks+' summary scores verified';
}
function closeDrawer(){$('drawer').style.display='none';selectedIndex=null}
function chooseGroup(i){groupIndex=i;closeDrawer();rebuildFilters();renderAll();setHash()}
function chooseCell(i,t,n){groupIndex=i;$('taskFilter').value=t;closeDrawer();rebuildFilters(n);renderAll();setHash();$('summary').scrollIntoView({block:'start'})}
function selectCondition(n){$('modeFilter').value=n;closeDrawer();renderAll();setHash()}
function setHash(){location.hash=encodeURIComponent(current().key)+':'+task()+':'+$('modeFilter').value+(selectedIndex==null?'':':'+selectedIndex)}
function drawWindow(host,win){
  if(!win)return;
  host.className='grids';
  const states=task()==='cfd'?win.states.slice(0,win.target_idx+1):win.states;
  states.forEach((s,i)=>{
    const box=document.createElement('div');box.className='gridbox';const label=document.createElement('div');label.className='gridlabel';label.textContent='STATE['+s.label+']';box.appendChild(label);
    const frame=drawGrid(s.grid,10);if(frame)box.appendChild(frame);host.appendChild(box);
    const a=win.actions[i];if(a){const arrow=document.createElement('div');arrow.style.cssText='min-width:90px;padding-top:40px;text-align:center';arrow.textContent=a.target&&task()==='id'?'??? (truth: '+a.action+') →':a.action+' →';host.appendChild(arrow)}
  });
}
function modeCard(c,i){
  const r=c.rows[i];let body='<div class="card"><div class="cardhead">'+esc(c.label)+'</div><div class="section"><div class="metrics"><span class="metric">score '+fmt(r.score)+'</span>';
  if(c.task==='id'){
    body+='<span class="metric">set hit '+(r.hit?'yes':'no')+'</span><span class="metric">set size '+r.set_size+'</span><span class="metric">correct singleton '+(r.correct?'yes':'no')+'</span></div></div>';
    body+=section('Predicted action set',pred(r.pred))+section('Action choices',r.choices.join(', '));
    body+=section('P(X_t) / raw state 1',r.z_t)+section('P(X_t+1) / raw state 2',r.z_t1);
  }else{
    body+='<span class="metric">predicted option '+pred(r.pred_index)+'</span><span class="metric">true option '+r.true_options.join(', ')+'</span><span class="metric">ambiguous '+(r.ambiguous?'yes':'no')+'</span></div></div>';
  }
  body+=detail('Model prompt',r.prompt,r.prompt_note)+section('Model response',r.response,r.response_note)+'</div>';
  return body;
}
function openItem(i){
  if(!Number.isInteger(i)||i<0||i>=conditions()[0].n)return;
  selectedIndex=i;const g=current(),cs=selectedConditions();
  $('drawerTitle').textContent=g.key+' · '+task().toUpperCase()+' #'+i;
  $('drawerTruth').textContent='true action: '+cs[0].rows[i].action;
  $('drawerBody').innerHTML='<div class="section"><h3>Observation window</h3><div id="windowMount"></div></div>'+
    (task()==='cfd'?'<details class="section"><summary>Raw candidate next states (reconstructed, in prompt order)</summary><div id="optionsMount" class="grids"></div></details>':'')+
    '<div class="columns" style="grid-template-columns:repeat('+cs.length+',minmax(300px,1fr));overflow:auto">'+cs.map(c=>modeCard(c,i)).join('')+'</div>';
  drawWindow($('windowMount'),g.windows[i]);
  if(task()==='cfd')g.options[i].forEach((o,j)=>{
    const box=document.createElement('div');box.className='gridbox';const label=document.createElement('div');label.className='gridlabel';label.textContent='Option '+(j+1)+(cs[0].rows[i].true_options.includes(j+1)?' · TRUE NEXT':'');box.appendChild(label);
    const frame=drawGrid(o,10);if(frame)box.appendChild(frame);$('optionsMount').appendChild(box);
  });
  $('drawer').style.display='block';renderRows();setHash();
}
function move(delta){if(selectedIndex==null||!visible.length)return;const p=visible.indexOf(selectedIndex);openItem(visible[Math.max(0,Math.min(visible.length-1,p+delta))])}
$('taskFilter').onchange=()=>{closeDrawer();rebuildFilters();renderAll();setHash()};
$('modeFilter').onchange=()=>{closeDrawer();renderAll();setHash()};
for(const id of ['exactFilter','actionFilter'])$(id).onchange=renderRows;
$('search').oninput=renderRows;$('close').onclick=()=>{closeDrawer();renderRows();setHash()};$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
document.addEventListener('keydown',e=>{if(e.key==='Escape')$('close').click();if($('drawer').style.display==='block'&&!['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)){if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)}});
const [hg,ht,hm,hi]=location.hash.slice(1).split(':');const found=DATA.groups.findIndex(g=>g.key===decodeURIComponent(hg||''));if(found>=0)groupIndex=found;
if(ht==='id'||ht==='cfd')$('taskFilter').value=ht;
$('align').innerHTML='<span class="badge ok">scores and transitions verified</span>';
renderOverview();rebuildFilters(hm);renderAll();if(hi!==undefined)openItem(Number(hi));
