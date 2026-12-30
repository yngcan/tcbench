'use strict';
const $=s=>document.getElementById(s), val=s=>$(s).value, put=(s,v)=>$(s).innerHTML=v, txt=(s,v)=>$(s).textContent=v;
const {scripts,nodes,history:past,test:future,pairs,labels,panels,detail,ties,configs}=demo, models=Object.keys(demo.models);
const pct=(x,d=2)=>x==null?"—":(100*x).toFixed(d)+"%",fmt=x=>Number(x.toPrecision(6)).toString(),get=(m,s)=>detail[m].metrics[s];
const scopes={random_1:'随机 1∶1',random_3:'随机 1∶3',random_7:'随机 1∶7',mixed_1:'混合 1∶1',mixed_3:'混合 1∶3',mixed_7:'混合 1∶7',full:'Full 全候选'};
const families={similarity:'相似性指标',machine_learning:'机器学习',embedding:'网络表示学习',gnn:'图神经网络',subgraph:'子图学习',autoencoder:'图自编码器',transformer:'图 Transformer'};
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function options(id,list,selected){$(id).replaceChildren(...(Array.isArray(list)?list.map(k=>new Option(k,k)):Object.entries(list).map(([k,t])=>new Option(t,k))));if(selected!==undefined)$(id).value=selected}
function save(name,text,type='text/plain;charset=utf-8'){
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([text],{type}));link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
function csv(name,rows){const raw=rows.map(r=>r.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n');save(name+'.csv','\uFEFF'+raw,'text/csv;charset=utf-8')}
function exportRows(name,rows){csv(name,[Object.keys(rows[0]),...rows.map(r=>Object.values(r))])}
async function copy(text,btn){
 const old=btn.textContent;
 try{await navigator.clipboard.writeText(text)}catch(e){const el=document.createElement('textarea');el.value=text;el.style='position:fixed;top:0;left:0';document.body.append(el);el.select();const ok=document.execCommand('copy');el.remove();if(!ok){btn.textContent='请选中复制';return}}
 btn.textContent='已复制';setTimeout(()=>btn.textContent=old,1400);
}
function code(el,name,source,download=true){
 if(typeof el==='string')el=$(el);
 el.innerHTML='<div class="code"><div class="row"><span>'+esc(name)+'</span><div class="pill"><button>复制</button>'+(download?'<button>下载 .py</button>':'')+'</div></div><pre tabindex="0">'+source.trim().split('\n').map(l=>l.trim().startsWith('#')?'<span class="cm">'+esc(l)+'</span>':esc(l)).join('\n')+'</pre></div>';
 const [a,b]=el.querySelectorAll('button');a.onclick=()=>copy(source,a);if(b)b.onclick=()=>save(name,source);
}
function table(head,body,mark=()=>false){
 return '<div class="wrap"><table><thead><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+body.map((r,i)=>'<tr class="'+(mark(i)?'active':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
const stats=items=>items.map(([key,v])=>'<div><small>'+key+'</small><b>'+v+'</b></div>').join('');
const chapters=[...document.querySelectorAll('section')], headings=['','SETUP','FIRST PREDICTION','DATA EXPLORER','SAMPLING','ERROR ANALYSIS','TOP K','BENCHMARK','ABLATION','EXPERIMENT','ESTIMATOR API','REPRODUCTION'];
chapters.forEach((el,i)=>{
 const n=String(i).padStart(2,'0');
 if(i){const a=document.createElement('div');a.className='kicker';a.textContent=n+'　/　'+headings[i];el.prepend(a)}
 if([0,3,7,9].includes(i))$('links').insertAdjacentHTML('beforeend','<p>'+({0:'起步',3:'探索数据与结果',7:'对照实验',9:'动手复现'})[i]+'</p>');
 $('links').insertAdjacentHTML('beforeend','<a href="#'+el.id+'"><span>'+n+'</span>'+el.dataset.title+'</a>');
 $('mobile').add(new Option(n+' '+el.dataset.title,el.id));
});
let last='';
function track(){
 const h=document.documentElement.scrollHeight-innerHeight;
 $('progress').style.width=100*scrollY/Math.max(1,h)+'%';
 const id=scrollY>=h-2?'audit':chapters.filter(s=>s.getBoundingClientRect().top<=131).at(-1)?.id||'intro';
 if(id!==last){$('mobile').value=id;last=id;
 for(const a of $('links').querySelectorAll('a'))a.classList.toggle('sel',a.hash==='#'+id)}
}
window.addEventListener('scroll',track,{passive:true});$('mobile').onchange=()=>location.hash=val('mobile');$('print').onclick=()=>window.print();
for(const el of document.querySelectorAll('[data-code]'))code(el,el.dataset.code+'.py',scripts[el.dataset.code]);
function plot(kind,points,active,r){
 const pr=kind==='pr',x=v=>40+v*321,y=v=>220-190*v;
 const axisX=pr?'recall':'fpr',axisY=pr?'precision':'recall';
 const label=(xx,yy,t,align='middle')=>'<text x="'+xx+'" y="'+yy+'" fill="#49656a" font-size="11.5" text-anchor="'+align+'">'+t+'</text>';
 let svg='<svg viewBox="0 0 388 267" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="'+(pr?'Precision Recall':'ROC')+'"><rect width="388" height="267" fill="white"/><g font-family="Arial,sans-serif">';
 svg+=label(5,15,pr?'Precision':'Recall','start')+label(201,260,pr?'Recall':'False positive rate');
 for(let j=0;j<=4;j++){
   const t=j/4;
   svg+='<path stroke="#dae6e5" d="M40 '+y(t)+'H361 M'+x(t)+' 30V220"/>'+label(x(t),238,100*t+'%')+label(33,y(t)+4,100*t+'%','end');
 }
 svg+='<path stroke="#829ca3" stroke-dasharray="4 3" fill="none" d="'+(pr?'M40 '+y(r.pos/r.n)+'H361':'M40 220L361 30')+'"/>';
 let path=pr?'M40 30':'M40 220';
 for(const p of points)path+=pr?'V'+y(p.precision)+'H'+x(p.recall):'L'+x(p.fpr)+' '+y(p.recall);
 svg+='<path d="'+path+'" stroke="#047567" stroke-width="2.1" fill="none"/>';
 svg+='<circle cx="'+x(active[axisX])+'" cy="'+y(active[axisY])+'" r="5" fill="#cd572c" stroke="white" stroke-width="1.5"/>';
 svg+=label(361,15,r.model+'  '+(pr?'AP '+pct(r.ap):'AUC '+pct(r.roc_auc)),'end');
 put(kind,svg+'</g></svg>');
}
function setup(win){
 const clone='git clone --branch v0.84 --depth 1 https://github.com/yngcan/tcbench.git\ncd tcbench\n';
 const py=win?'.\\.venv\\Scripts\\python.exe':'.venv/bin/python';
 const venv=(win?'py -3.10':'python3.10')+' -m venv .venv\n';
 const run=py+' -m pip install .\n'+py+' examples/synthetic.py';
 code('setup',win?'PowerShell':'Terminal',clone+venv+run,false);
 code('extra',win?'PowerShell':'Terminal',py+' -m pip install ".[all]" "matplotlib>=3.6,<3.10"',false);
 for(const b of $('platform').children)b.classList.toggle('on',win===(b.dataset.os==='win'));
}
for(const b of $('platform').children)b.onclick=()=>setup(b.dataset.os==='win');
setup(false);
const panelKeys=Object.keys(scopes), metricNames={ap:'AP',roc_auc:'ROC-AUC',f1:'F1',precision:'Precision',recall:'Recall'};
const metricsFor=(model,scope)=>({model,scope,...get(model,scope)});
const svgText=(x,y,t,color,size=13)=>'<text x="'+x+'" y="'+y+'" fill="'+color+'" text-anchor="middle" font-size="'+size+'" font-family="ui-monospace,monospace">'+t+'</text>';
const line=(a,b,color,w=2,dash=false)=>'<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+color+'" stroke-width="'+w+'" '+(dash?'stroke-dasharray="5 5"':'')+'/>';
const circle=(p,r,color,name='')=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+color+'"><title>'+name+'</title></circle>';
function network(positive){
  const links=nodes.map(()=>new Set());
  past.forEach(([a,b])=>{links[a].add(b);links[b].add(a)});
  const shared=(a,b)=>[...links[a]].filter(k=>links[b].has(k));
  const [a,b]=pairs.find(([a,b],i)=>labels[i]===Number(positive)&&shared(a,b).length===1);
  const c=shared(a,b)[0],left=[70,133],right=[350,133],middle=[210,46];
  let draw='<svg viewBox="0 0 420 200" width="100%" role="img" aria-label="两个候选节点通过一个共同邻居连接">';
  const sides=[[left,a,b,-1],[right,b,a,1]];
  for(const [pivot,u,v,sign] of sides){
    const others=[...links[u]].filter(i=>i!==c);
    others.forEach((i,j)=>{
       const point=[pivot[0]+sign*(17+21*(j%2)),30+j*26];
       draw+=line(pivot,point,'#42807a',1.4)+circle(point,5,'#70b8ae',nodes[i]);
    });
  }
  draw+=line(left,middle,'#9ddbcf')+line(middle,right,'#9ddbcf')+line(left,right,'#ffc26c',2.5,true);
  for(const [p,u] of [[left,a],[right,b],[middle,c]])draw+=circle(p,11,u===c?'#a3ead8':'#ffbd70',nodes[u])+svgText(p[0],p[1]+(u===c?-22:35),nodes[u],'#effffe',15);
  draw+=svgText(210,120,'2023   ?','#ffe4b7',16)+svgText(210,183,'CN = 1','#a3ead8');
  put('net',draw+'</svg>');
  for(const n of ['positive','negative']){
   const on=(n==='positive')===positive;$(n).classList.toggle('on',on);$(n).setAttribute('aria-pressed',on);
  }
  txt('netText','虚线表示待预测的组合。两端在 2022 年底只有一个共同邻居，2023 年'+(positive?'首次连边。':'没有连边。')+'切换示例，看相同的 CN 值如何对应不同结果。');
}
$('positive').onclick=()=>network(true);$('negative').onclick=()=>network(false);network(true);
const years=[2020,2021,2022,2023],observations=past.concat(future);
const timeline=years.map((y,i)=>[y,['历史起点','训练目标','验证目标','测试目标'][i],observations.filter(r=>r[2]===y).length,observations.filter(r=>r[2]<=y).length]);
options('year',years,'2022');
function drawMap(){
 const year=+val('year'),edges=observations.filter(r=>r[2]<=year),cur=timeline[year-2020];
 const pos=nodes.map((n,i)=>[53+(i%8)*87,40+Math.floor(i/8)*76]);
 let s='<svg viewBox="0 0 715 306" width="100%" role="img" aria-label="合成网络，橙色表示所选年份的新增边">';
 for(const [a,b,y] of edges){
   const now=y===year,col=now?'#d28836':'#94bdb5';
   const [[x1,y1],[x2,y2]]=[pos[a],pos[b]];
   if(y1===y2&&b-a>1){
    s+='<path fill="none" stroke="'+col+'" stroke-width="'+(now?2.6:1.5)+'" d="M'+x1+' '+y1+' Q'+(x1+x2)/2+' '+(y1-(b-a>2?64:36))+' '+x2+' '+y2+'"/>';
   }else s+=line(pos[a],pos[b],col,now?2.6:1.5);
 }
 pos.forEach((p,i)=>{s+=circle(p,13,'#075a54',nodes[i])+svgText(p[0],p[1]+4,i,'#fff',12)});
 put('map',s+'</svg><p class="mini">圆点标记节点编号，悬停可查看虚构代号。橙色为 '+year+' 年新增边，其余为之前的连接。</p>');
 put('mapStats',stats([['已见节点',32],['当年新增',cur[2]],['累计连接',cur[3]],['仍未连接',496-cur[3]]]));
 put('years',table(['年份','用途','当年新增','累计边数'],timeline,(i)=>i===year-2020));
}
$('year').onchange=drawMap;drawMap();
$('nodeCSV').onclick=()=>csv('nodes',[['node_id','cpc'],...nodes.map((n,i)=>[i,n])]);
for(const [id,filename,rows] of [['historyCSV','train',past],['testCSV','test',future]])$(id).onclick=()=>csv(filename,[['source','target','year','weight'],...rows]);
options('sm',models,'LR'); options('cm',models,'LR'); options('cs',scopes,'full');
function sampling(){
 const m=val('sm'),rows=panelKeys.map(k=>metricsFor(m,k));
 put('samples',table(['评测口径','正例','负例','TP','FP','FN','Precision','Recall','F1','AP'],rows.map(r=>['<button data-view="'+r.scope+'">'+scopes[r.scope]+'</button>',r.positives,r.n-r.positives,r.tp,r.fp,r.fn,...['precision','recall','f1','ap'].map(k=>pct(r[k]))])));
 const a=rows[0],b=rows[2],full=rows.at(-1);
 txt('sampleNote',m+' 从随机 1∶1 切换到 1∶7，TP 均为 '+a.tp+'，两次 FP 分别为 '+a.fp+' 和 '+b.fp+'。Full 口径下 AP 为 '+pct(full.ap)+'。');
 $('sampleCSV').onclick=()=>exportRows('synthetic_'+m+'_7scopes',rows);
 $('samples').querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{$('cm').value=m;$('cs').value=b.dataset.view;diagnose();location.hash='evaluation'});
}
$('sm').onchange=sampling;sampling();
let selected;
function calculate(m,s){
 const r=get(m,s), z=detail[m].score;
 const order=[...panels[s]].sort((a,b)=>z[b]-z[a]||ties[a]-ties[b]);
 const cuts=[...new Set([Infinity,r.threshold,...order.map(i=>z[i])])].sort((a,b)=>b-a);
 let tp=0,fp=0,j=0;
 const points=cuts.map(t=>{
  while(j<order.length&&z[order[j]]>=t){if(labels[order[j++]])tp++;else fp++}
  const fn=r.positives-tp,tn=r.n-r.positives-fp;
  return {threshold:t,tp,fp,tn,fn,precision:tp+fp?tp/(tp+fp):1,recall:tp/r.positives,f1:2*tp/(r.positives+tp+fp),fpr:fp/(r.n-r.positives)};
 });
 return {r:{...r,model:m,pos:r.positives},m,s,order,points,chosen:cuts.indexOf(r.threshold)};
}
function updatePoint(){
 const {r,points,chosen}=selected,i=+val('slider'),a=points[i];
 txt('cutText',(Number.isFinite(a.threshold)?'分数 ≥ '+fmt(a.threshold):'高于最高分')+'　·　'+(i===chosen?'验证集选出的阈值':'手动回放，仅供观察'));
 $('slider').setAttribute('aria-valuetext',$('cutText').textContent);
 const cell=(label,k)=>'<div class="'+(['tp','tn'].includes(k)?'mc':'mw')+'">'+label+'<b>'+a[k]+'</b></div>';
 put('matrix','<div></div><div>预测正</div><div>预测负</div><div>实际正</div>'+cell('TP 命中','tp')+cell('FN 漏报','fn')+'<div>实际负</div>'+cell('FP 误报','fp')+cell('TN 排除','tn'));
 put('metrics',stats([['Precision',a.tp+a.fp?pct(a.precision):'—'],['Recall',pct(a.recall)],['F1',pct(a.f1)],['误报率',pct(a.fpr)]]));
 txt('warning',r.model+' 在 '+r.n+' 对候选中预测了 '+(a.tp+a.fp)+' 对新连接，命中 '+a.tp+' 对，误报 '+a.fp+' 对，漏掉 '+a.fn+' 对。');
 for(const kind of ['pr','roc'])plot(kind,points,a,r);
}
function topList(){
 const {m,s,order}=selected,k=+val('k'),z=detail[m].score,ix=order.slice(0,k),hit=ix.filter(i=>labels[i]).length;
 const count=order.filter(i=>z[i]===z[ix.at(-1)]).length;
 txt('topTitle',m+' · '+scopes[s]);
 put('topStats',stats([['命中数',hit+' / '+k],['Precision@'+k,pct(hit/k)],['Recall@'+k,pct(hit/16)],['第 K 名同分组',count+' 对']]));
 const h=['排名','合成节点 A','合成节点 B','预测分数','首次连接'], rows=ix.map((a,i)=>[i+1,...pairs[a].map(n=>nodes[n]),z[a],labels[a]]);
 put('topTable',table(h,rows.map(a=>[...a.slice(0,3),fmt(a[3]),a[4]?'<b class="good">是</b>':'否'])));
 $('topCSV').onclick=()=>csv('synthetic_'+m+'_'+s+'_top'+k,[h,...rows]);
}
function diagnose(){
 const m=val('cm'),s=val('cs');
 selected=calculate(m,s);
 const {r,points,chosen}=selected;
 $('slider').max=points.length-1;$('slider').value=chosen;
 txt('apTitle','AP '+pct(r.ap));txt('aucTitle','AUC '+pct(r.roc_auc));
 updatePoint();
 const k=+val('k');options('k',[5,10,20,50,100].filter(n=>n<=r.n),k&&k<=r.n?k:10);topList();
 $('curveCSV').onclick=()=>exportRows('synthetic_'+m+'_'+s+'_thresholds',points.map((p,i)=>({...p,precision:p.tp+p.fp?p.precision:'',validation_cutoff:Number(i===chosen)})));
 for(const kind of ['pr','roc'])$('save'+kind.toUpperCase()).onclick=()=>save('synthetic_'+m+'_'+s+'_'+kind+'.svg',$(kind).querySelector('svg').outerHTML,'image/svg+xml');
}
$('k').onchange=topList;$('cm').onchange=$('cs').onchange=diagnose;
$('restore').onclick=()=>{$('slider').value=selected.chosen;updatePoint()};$('slider').oninput=updatePoint;diagnose();
options('rs',scopes,'full');options('rk',metricNames,'ap');
function ranking(){
 const s=val('rs'),k=val('rk'),rows=models.map(m=>metricsFor(m,s)).sort((a,b)=>b[k]-a[k]),peak=rows[0][k];
 let rank=0;
 put('rank',table(['名次','模型','相对最高值 · '+metricNames[k],...Object.values(metricNames)],rows.map((r,i)=>{
 if(i===0||r[k]!==rows[i-1][k])rank=i+1;
 return [rank,'<button data-model="'+r.model+'">'+r.model+'</button>','<div class="linebar"><i style="width:'+100*r[k]/(peak||1)+'%"></i></div>',...Object.keys(metricNames).map(n=>n===k?'<b>'+pct(r[n])+'</b>':pct(r[n]))];
 })));
 $('rank').querySelectorAll('[data-model]').forEach(b=>b.onclick=()=>{selectModel(b.dataset.model);location.hash='builder'});
 $('rankCSV').onclick=()=>exportRows('synthetic_'+s+'_models',rows);
}
$('rs').onchange=$('rk').onchange=ranking;ranking();
const profiles={standard14:'综合 · 14 列',structural5:'结构 · 5 列',numeric6:'节点 · 6 列',taxonomy3:'层级 · 3 列',attributes9:'节点与层级 · 9 列'};
put('ab',table(['LR 特征组合',...Object.values(metricNames)],Object.entries(profiles).map(([k,n])=>['<button data-prof="'+k+'">'+n+'</button>',...Object.keys(metricNames).map(a=>pct(demo.ablation[k][a]))])));
$('ab').querySelectorAll('[data-prof]').forEach(b=>b.onclick=()=>{selectModel('LR');$('profile').value=b.dataset.prof;build();location.hash='builder'});
options('family',families,'machine_learning');options('seed',[42,43,44,45,46],42);options('profile',profiles,'standard14');
function build(){
 const name=val('model'),seed=+val('seed'),profile=val('profile'),lr=name==='LR',opt=lr&&profile!=='standard14'?{pair_features:profile}:{};
 $('profileLabel').hidden=!lr;
 const source=scripts.seven.replace('MODEL = "LR"','MODEL = "'+name+'"').replace('SEEDS = [42]','SEEDS = ['+seed+']').replace('OPTIONS = {}','OPTIONS = '+JSON.stringify(opt));
 const family=demo.models[name],basic=family==='similarity'||['LR','RF','SVM','NetMF'].includes(name);
 txt('modelInfo',name+' · '+families[family]+'　'+(basic?'使用基础依赖。':'建议安装完整依赖 [all]。')+(['GCN','GraphSAGE'].includes(name)?'本例的混合验证样本不足 50 个负例，选模回退到 AP。':'')+(lr?'当前输入为'+profiles[profile]+'。':''));
 const overrides={...opt};if(['GCN','GraphSAGE'].includes(name))overrides.sampling_seed=seed;
 txt('config',JSON.stringify({defaults:configs[name],sampling_seed:seed,overrides},null,2));
 code('program','synthetic_'+name+'_'+seed+'.py',source);
}
function selectModel(name){
 $('family').value=demo.models[name];options('model',models.filter(m=>demo.models[m]===val('family')),name);
 $('profile').value='standard14';build();
}
$('family').onchange=()=>selectModel(models.find(m=>demo.models[m]===val('family')));
$('model').onchange=$('profile').onchange=$('seed').onchange=build;
$('reset').onclick=()=>{$('seed').value=42;selectModel('LR')};
selectModel('LR');
$('allCSV').onclick=()=>exportRows('synthetic_v084_seed42',models.flatMap(m=>panelKeys.map(k=>({data:'synthetic',seed:42,...metricsFor(m,k)}))));
track();
if(location.hash&&$(location.hash.slice(1)))requestAnimationFrame(()=>$(location.hash.slice(1)).scrollIntoView());
