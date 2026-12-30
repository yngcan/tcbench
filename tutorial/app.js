'use strict';
const $=s=>document.getElementById(s), val=s=>$(s).value, put=(s,v)=>$(s).innerHTML=v, txt=(s,v)=>$(s).textContent=v;
const {fields,configs,curves,scripts}=payload, ids=Object.keys(fields),models=Object.keys(configs);
const titles=Object.fromEntries(ids.map((id,i)=>[id,['生物信息学','智能电网','金属增材制造','数字健康','癌症登月计划'][i]]));
const scopes={random_1:'随机 1∶1',random_3:'随机 1∶3',random_7:'随机 1∶7',mixed_1:'混合 1∶1',mixed_3:'混合 1∶3',mixed_7:'混合 1∶7',full:'Full 全候选'};
const metrics={f1:'F1',ap:'AP',roc_auc:'ROC-AUC',precision_at_10:'Precision@10',recall_at_10:'Recall@10',precision:'Precision',recall:'Recall',hits50:'Hits@50'};
const keys=Object.keys(metrics),primary=keys.slice(0,5),detail=['CN','LR','SEAL','GraphGPS'];
const families={similarity:'相似性指标',machine_learning:'机器学习',embedding:'网络表示学习',gnn:'图神经网络',subgraph:'子图学习',autoencoder:'图自编码器',transformer:'图 Transformer'};
const num=v=>v==null?'—':v.toLocaleString('en-US'),pct=(v,d=2)=>v==null?'—':(100*v).toFixed(d)+'%',pp=v=>(v>0?'+':'')+(v*100).toFixed(3),fmt=v=>Number(v.toPrecision(6)).toString();
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length,span=w=>w[0]===w[1]?w[0]:w.join('–'),f=()=>val('field'),here=()=>titles[f()], years=w=>w.map(span).join('、');
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function options(id,list,selected){$(id).replaceChildren(...(Array.isArray(list)?list.map(k=>new Option(k,k)):Object.entries(list).map(([k,t])=>new Option(t,k))));if(selected!==undefined)$(id).value=selected}
function parse(csv){
 const [line,...body]=csv.trim().split(/\r?\n/),cols=line.split(',');
 return body.map(r=>Object.fromEntries(r.split(',').map((v,i)=>[cols[i],Number.isFinite(Number(v))?Number(v):v])));
}
const records=parse(payload.csv),ablation=parse(payload.ab),byRun=new Map(records.map(r=>[[r.dataset,r.model,r.scope,r.seed].join('|'),r]));
const get=(m,s='full',id=f(),seed=42)=>byRun.get([id,m,s,seed].join('|')),runs=(m,s,id)=>[42,43,44,45,46].map(t=>get(m,s,id,t));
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
function bars(a){return a.map(([k,v,c])=>'<div><span>'+k+'</span><div class="linebar"><i style="width:'+v*100+'%;background:'+(c||'#087d71')+'"></i></div><b>'+pct(v)+'</b></div>').join('')}
const chapters=[...document.querySelectorAll('section')], headings=['','SETUP','FIRST PREDICTION','DATA EXPLORER','SAMPLING','ERROR ANALYSIS','TOP K','BENCHMARK','ABLATION','EXPERIMENT','ESTIMATOR API','REPRODUCTION'];
chapters.forEach((el,i)=>{
 const n=String(i).padStart(2,'0');
 if(i){const a=document.createElement('div');a.className='kicker';a.textContent=n+'　/　'+headings[i];const source=document.createElement('span');
  const historic=['data','sampling','evaluation','top','ranking','features'].includes(el.id);
  source.className=historic?'tag archive':'tag';
  source.textContent=historic?'v0.84 归档':(el.id==='audit'?'v0.85 核验':'v0.85 实操');
  a.append(source);el.prepend(a)}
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
function setup(win){
 const py=win?'.\\.venv\\Scripts\\python.exe':'.venv/bin/python';
 const src='https://github.com/yngcan/tcbench/archive/refs/tags/v0.85.zip';
 const venv=(win?'py -3.10':'python3.10')+' -m venv .venv\n';
 code('setup',win?'PowerShell':'Terminal',venv+py+' -m pip install "'+src+'"\n'+py+' first.py\n'+py+' seven.py\n'+py+' check.py',false);
 code('extra',win?'PowerShell':'Terminal',py+' -m pip install "tcbench[all] @ '+src+'" "matplotlib>=3.6,<3.10"\n'+py+' -m pip freeze > environment.txt',false);
 for(const b of $('platform').children)b.classList.toggle('on',win===(b.dataset.os==='win'));
}
for(const b of $('platform').children)b.onclick=()=>setup(b.dataset.os==='win');setup(false);
options('field',titles);options('sm',models,'LR');options('sk',metrics,'ap');options('cm',detail,'LR');options('cs',scopes,'full');
options('rs',scopes,'full');options('rk',metrics,'ap');options('ma',models,'LR');options('mb',models,'MLP');options('ak',Object.fromEntries(primary.map(k=>[k,metrics[k]])),'ap');
options('family',families,'machine_learning');options('model',models.filter(m=>configs[m][0]===val('family')),'LR');
function demoResults(){
 const row=payload.demo.find(r=>r.scope===val('demoScope'));
 put('demoFacts',stats([['候选技术对',num(row.n)],['正例占比',pct(row.pos/row.n,2)],['AP',pct(row.ap)],['F1',pct(row.f1)]]));
 put('demoSummary',table(['Precision','Recall','ROC-AUC','Precision@10','Recall@10','TP','FP','TN','FN'],[
  [pct(row.precision),pct(row.recall),pct(row.roc_auc),pct(row.precision_at_10),pct(row.recall_at_10),...['tp','fp','tn','fn'].map(k=>num(row[k]))]
 ]));
}
options('demoScope',scopes,'random_1');
$('demoScope').onchange=demoResults;
$('demoSave').onclick=()=>exportRows('TC_Bioinformatics_LR_085_seed42',payload.demo);
demoResults();

let isPositive=true;
function network(){
 const d=fields[ids[0]],r=d.cases[isPositive?0:1];
 txt('netTitle',titles[ids[0]]+' · CN = '+r.common.length);
 $('positive').setAttribute('aria-pressed',String(isPositive));$('negative').setAttribute('aria-pressed',String(!isPositive));
 $('positive').classList.toggle('on',isPositive);$('negative').classList.toggle('on',!isPositive);
 let s='<svg viewBox="0 0 420 208" role="img" aria-label="两端节点在历史图中有三个共同邻居">';
 for(const y of [25,90,155])s+='<path d="M55 91L210 '+y+'L365 91" stroke="#72b2b0" stroke-width="1.8" fill="none"/>';
 s+='<path d="M55 91Q210 303 365 91" stroke="#fac181" stroke-dasharray="4 5" stroke-width="2" fill="none"/>';
 const node=(x,y,r,color,label,off)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+color+'"/><text x="'+x+'" y="'+(y+off)+'" text-anchor="middle" font-size="13" font-weight="550" fill="#fff" stroke="#071f34" stroke-width="5" paint-order="stroke" font-family="monospace">'+label+'</text>';
 s+=node(55,91,11,'#26dec9',r.a,-20)+node(365,91,11,'#ff9949',r.b,-20);
 r.common.forEach((name,i)=>s+=node(210,25+i*65,7,'#82dac1',name,21));
 put('net',s+'</svg>');
 txt('netText','虚线是待预测的技术对。两端在 '+(d.test_window[0]-1)+' 年底有 3 个共同邻居，'+span(d.test_window)+' 年'+(isPositive?'首次共现。':'没有共现。')+'');
 code('pairCode','inspect_pair.py','from pathlib import Path\nimport tcbench as tc\n\nds = tc.Dataset(Path(__file__).resolve().parent / "TC_Bioinformatics", windows=[(2016,2017),(2018,2019),(2020,2021)])\ng = ds.test_graph\nj = '+r.index+'\nu, v = ds.test_pairs[j]\nshared = sorted(set(g.g[u]) & set(g.g[v]))\nprint(g.codes[u], g.codes[v], [g.codes[i] for i in shared])\nprint("CN:", len(shared), "Observed:", int(ds.test_labels[j]))\n');
}
$('positive').onclick=()=>{isPositive=true;network()};$('negative').onclick=()=>{isPositive=false;network()};
function stages(d){return [span([d.history_from,d.train_windows[0][0]-1]),years(d.train_windows.slice(0,-1)),span(d.train_windows.at(-1)),span(d.test_window)]}
put('calendars',table(['领域','建图','训练','验证','测试','测试正例'],ids.map(id=>[titles[id],...stages(fields[id]),num(fields[id].test_positives)])));
const colors=['#8da1ae','#b5cad9','#e8a353','#007c6c'];
put('legend',['初始建图','往年已有','首次共现，含新节点','有效正样本'].map((s,i)=>'<i class="swatch" style="background:'+colors[i]+'"></i>'+s).join('　'));
function annual(){
 const d=fields[f()],mx=Math.max(...d.annual.map(r=>r.pairs)),p=d.test_positives,start=d.test_window[0];
 const role=y=>y>=start?'测试':y>=d.train_windows.at(-1)[0]?'验证':y>=d.train_windows[0][0]?'训练':'建图';
 put('timeline',stages(d).map((s,i)=>'<small>'+['建图','训练','验证','测试'][i]+'　<b>'+s+'</b></small>').join(''));
 put('facts',stats([['期初节点',num(d.historical_nodes)],['历史已连边',num(d.historical_edges)],['全候选',num(d.full_pairs)],['正例占比',pct(p/d.full_pairs,3)]]));
 const header=['年份','用途','当年节点','累计节点','共现对','往年已有','首次共现','新节点','有效正例'];
 const raw=d.annual.map(r=>[r.year,role(r.year),r.active,r.nodes,r.pairs,r.previous,r.first,r.unseen,r.positive]);
 let hist=header.slice();hist.splice(5,0,'年度构成');
 put('years',table(hist,d.annual.map((r,i)=>{
  const seg=r.positive==null?[r.pairs]:[0,r.previous,r.unseen,r.positive];
  const a=raw[i].map((v,j)=>j<2?v:num(v));
  a.splice(5,0,'<div class="bar">'+seg.map((v,k)=>'<i style="background:'+colors[k]+';width:'+v/mx*100+'%"></i>').join('')+'</div>');return a;
 }),i=>d.annual[i].year>=start));
 const test=d.annual.filter(r=>r.year>=start).map(r=>r.year+' 年 '+num(r.positive)+' 对').join('，');
 put('arithmetic','<strong>测试期共 '+num(p)+' 个正样本</strong>　'+test+'。<br>'+num(d.test_rows)+' 条年度记录，跨年去重后得到 '+num(d.distinct_test_pairs)+' 对。扣除 '+num(d.repeated_edges)+' 对旧关系和 '+num(d.new_node_edges)+' 对涉及新节点的关系，剩下 <b>'+num(p)+' 对</b>。<br>全候选 = '+num(d.historical_nodes)+' × '+num(d.historical_nodes-1)+' ÷ 2 − '+num(d.historical_edges)+' = '+num(d.full_pairs)+' 对。');
 $('annualSave').onclick=()=>csv(f()+'_annual',[header,...raw]);
}
function sampling(){
 const m=val('sm'),k=val('sk'),rows=Object.keys(scopes).map(s=>get(m,s));
 put('samples',table(['口径','正例','负例','正例占比','阈值','TP','FP',metrics[k]],rows.map(r=>[
  detail.includes(m)?'<button data-view="'+r.scope+'">'+scopes[r.scope]+'</button>':scopes[r.scope],num(r.pos),num(r.n-r.pos),pct(r.pos/r.n),fmt(r.threshold),num(r.tp),num(r.fp),'<div class="rankbar"><div class="bar"><i style="width:'+100*r[k]+'%"></i></div>'+pct(r[k])+'</div>']),i=>i===6));
 const [a,,b]=rows,c=rows.at(-1);
 put('sampleNote','<b>'+m+' · '+here()+'</b>　随机 1∶1 → 1∶7，TP 均为 '+num(a.tp)+'，FP 从 '+num(a.fp)+' 变为 '+num(b.fp)+'。Full 的 '+metrics[k]+' 为 '+pct(c[k])+'。'+(detail.includes(m)?'':'阈值回放仅支持 CN、LR、SEAL 和 GraphGPS。'));
 $('sampleSave').onclick=()=>exportRows(f()+'_'+m+'_seed42',rows);
 for(const btn of $('samples').querySelectorAll('button'))btn.onclick=()=>{$('cm').value=m;$('cs').value=btn.dataset.view;diagnose();location.hash='evaluation'};
}
$('sm').onchange=$('sk').onchange=sampling;

function curve(m=val('cm')){return curves[[f(),m,val('cs')].join('|')]}
function ratios(point,r){
 const [threshold,tp,fp]=point,fn=r.pos-tp,tn=r.n-r.pos-fp;
 return {threshold,tp,fp,tn,fn,precision:tp/(tp+fp),recall:tp/r.pos,f1:2*tp/(r.pos+tp+fp),fpr:fp/(r.n-r.pos)};
}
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
function updatePoint(){
 const s=val('cs'),m=val('cm'),r=get(m,s),d=curve(),j=+val('slider'),data=d.points.map(p=>ratios(p,r)),v=data[j];
 txt('cut','分数 ≥ '+fmt(v.threshold));$('cut').title=String(v.threshold);
 txt('source',(s==='full'?'Full 验证':'混合验证')+'阈值 '+fmt(r.threshold)+(j===d.chosen?' · 当前使用':' · 已手动调整'));
 put('matrix',['','预测正','预测负','真实正','TP　命中<b>'+num(v.tp)+'</b>','FN　漏报<b>'+num(v.fn)+'</b>','真实负','FP　误报<b>'+num(v.fp)+'</b>','TN　排除<b>'+num(v.tn)+'</b>'].map((t,i)=>'<div class="'+([4,8].includes(i)?'mc':[5,7].includes(i)?'mw':'')+'">'+t+'</div>').join(''));
 put('rates',bars([['Precision',v.precision],['Recall',v.recall],['F1',v.f1],['FPR',v.fpr,'#c25930']]));
 put('pointNote','<b>'+m+' 预警 '+num(v.tp+v.fp)+' 对，命中 '+num(v.tp)+' 对。</b> 在 '+num(r.n-r.pos)+' 个真实负例中，'+pct(v.fpr)+' 被误报，共 '+num(v.fp)+' 对。'+(j===d.chosen?'':'相对验证阈值，命中数变化 '+(v.tp-r.tp)+'，误报数变化 '+(v.fp-r.fp)+'。'));
 plot('pr',data,v,r);plot('roc',data,v,r);
}
function derive(){
 const s=val('cs'),r=get('CN',s),d=curve('CN'),p=r.pos,n=r.n-r.pos;
 let tp=0,fp=0,ap=0,auc=0;
 const rows=d.points.map(([score,t,b])=>{
  const a=t-tp,h=b-fp,inc=a/p*t/(t+b),win=a*(n-b+h/2)/(p*n);
  ap+=inc;auc+=win;tp=t;fp=b;
  return [score,num(a),num(h),pct(t/(t+b)),pct(a/p),inc.toFixed(6),win.toFixed(6)];
 });
 rows.push(['合计',num(p),num(n),'—','100%',ap.toFixed(6),auc.toFixed(6)]);
 put('derive','<p><b>'+here()+' · CN · '+scopes[s]+' · 种子 42</b>　共 '+num(p)+' 个正例和 '+num(n)+' 个负例。每行代表一个 CN 取值，依分数从高到低累加。</p>'+table(['CN','组内正例','组内负例','累计精确率','新增召回','AP 贡献','AUC 贡献'],rows,i=>i===rows.length-1)+'<p>AP 贡献 = 组内正例数 ÷ 全部正例数 × 累计精确率。AUC 贡献 = 组内正例数 ×（更低分负例数 + 同分负例数 ÷ 2）÷ 正负例组合总数。各行显示值经过舍入。</p><p class="call">合计 AP = '+ap.toFixed(6)+'，ROC-AUC = '+auc.toFixed(6)+'。</p>');
 if(Math.abs(ap-r.ap)>1e-9||Math.abs(auc-r.roc_auc)>1e-9)throw Error('CN grouping failed');
}
function diagnose(){
 const s=val('cs'),m=val('cm'),d=curve(),r=get(m,s);
 $('slider').max=d.points.length-1;$('slider').value=d.chosen;
 txt('apTitle','AP '+pct(r.ap));txt('aucTitle','AUC '+pct(r.roc_auc));
 updatePoint();derive();
 txt('topTitle',here()+' · '+m+' · '+scopes[s]);
 put('topFacts',stats([['命中数',r.top10_count+' / 10'],['Precision@10',pct(r.precision_at_10)],['Recall@10',pct(r.recall_at_10,3)],['第 10 名同分组',num(r.tied10)+' 对']]));
 const head=['排名','CPC 大组 A','CPC 大组 B','分数','窗口内首次共现'];
 put('pairs',table(head,d.top.map(([a,b,z,y],i)=>[i+1,a,b,fmt(z),y?'<b class="good">是</b>':'<span class="bad">否</span>'])));
 $('topSave').hidden=!d.top.length;
 if(!d.top.length)put('pairs','<p class="hint">本领域仅展示 Top 10 汇总。要逐对查看，请将右上角的领域切换为生物信息学。</p>');
 txt('tieNote','第 10 名所在的分数组共有 '+r.tied10+' 对。如果仅在该组内等概率打破并列，前十名期望命中 '+r.expected_top10_count.toFixed(2)+' 对。上方命中数按预先固定的并列顺序计算。');
 const tag=f()+'_'+m+'_'+s+'_42';
 $('topSave').onclick=()=>csv(tag+'_top10',[head,...d.top.map((a,i)=>[i+1,...a])]);
 $('curveSave').onclick=()=>exportRows(tag+'_thresholds',d.points.map((p,i)=>({...ratios(p,r),validation_cutoff:Number(i===d.chosen)})));
 for(const kind of ['pr','roc'])$('save'+kind.toUpperCase()).onclick=()=>save(tag+'_'+kind+'.svg',$(kind).querySelector('svg').outerHTML,'image/svg+xml');
}
$('cm').onchange=$('cs').onchange=diagnose;$('restore').onclick=()=>{$('slider').value=curve().chosen;updatePoint()};$('slider').oninput=updatePoint;
function compare(){
 const a=val('ma'),b=val('mb'),s=val('rs'),k=val('rk');
 txt('pairMetric',scopes[s]+' · '+metrics[k]);
 const data=ids.map(id=>{
  const values=[42,43,44,45,46].map(seed=>get(a,s,id,seed)[k]-get(b,s,id,seed)[k]);
  return {id,values,diff:avg(values)};
 });
 const max=Math.max(...data.map(o=>Math.abs(o.diff)),1e-10);
 const rows=data.map(({id,values,diff})=>[titles[id],...values.map(v=>'<span class="'+(v<0?'bad':'good')+'">'+pp(v)+'</span>'),'<div style="position:relative;width:110px;background:linear-gradient(90deg,#f7f8f7 49.5%,#8eaaa9 49.5% 50.5%,#f7f8f7 50.5%);height:15px"><div style="position:absolute;'+(diff>=0?'left':'right')+':50%;width:'+50*Math.abs(diff)/max+'%;height:100%;background:'+(diff>=0?'#0a8574':'#cc6a3d')+'"></div></div>','<b>'+pp(diff)+'</b>']);
 put('delta',table(['领域','42','43','44','45','46','← B　　A →','平均差'],rows,i=>ids[i]===f()));
 txt('deltaNote','每格为 A − B，单位为百分点。五领域平均差 '+pp(avg(data.map(v=>v.diff)))+' 个百分点，A 在 '+data.filter(o=>o.diff>0).length+' 个领域领先，'+data.filter(o=>o.diff===0).length+' 个领域持平。差值只描述这组配对结果。');
}
function ranking(){
 const s=val('rs'),k=val('rk'),domains=val('region')==='all'?ids:[f()];
 const overview=ids.map(id=>{
  const values=models.map(model=>[model,avg(runs(model,s,id).map(r=>r[k]))]);
  const high=Math.max(...values.map(a=>a[1])),r=get('LR',s,id);
  return [titles[id],span(fields[id].test_window),num(r.n),pct(r.pos/r.n,2),pct(high,3),values.filter(a=>a[1]===high).map(a=>a[0]).join('、')];
 });
 put('leaders',table(['领域','测试期','候选数','正例占比','最高 '+metrics[k],'领先模型'],overview,i=>ids[i]===f()));
 const cols=[k,...keys.filter(t=>t!==k)];
 const ranked=models.map(model=>{
  const result={model};
  for(const key of cols)result[key]=avg(domains.map(id=>avg(runs(model,s,id).map(r=>r[key]))));
  return result;
 }).sort((a,b)=>b[k]-a[k]);
 ranked.forEach((r,i)=>r.rank=i&&r[k]===ranked[i-1][k]?ranked[i-1].rank:i+1);
 const first=ranked[0],region=domains.length===1?here():'五领域等权';
 const best=key=>ranked.filter(r=>r[key]===Math.max(...ranked.map(v=>v[key]))).map(r=>r.model).join('、');
 put('rankNote','<b>'+region+' · '+scopes[s]+'</b>　'+metrics[k]+' 最高为 '+best(k)+'（'+pct(first[k],3)+'）。按 AP 排名首位的是 '+best('ap')+'，按 F1 排名首位的是 '+best('f1')+'。');
 put('rank',table(['名次','模型',...cols.map(t=>metrics[t])],ranked.map(r=>[r.rank,'<button data-model="'+r.model+'">'+r.model+'</button>',...cols.map((c,i)=>i?pct(r[c],c==='recall_at_10'?3:2):'<div class="rankbar"><div class="bar"><i style="width:'+100*r[c]/(first[k]||1)+'%"></i></div><b>'+pct(r[c],3)+'</b></div>')])));
 for(const b of $('rank').querySelectorAll('button'))b.onclick=()=>{selectModel(b.dataset.model);location.hash='builder'};
 $('rankSave').onclick=()=>exportRows('ranking_'+region+'_'+s+'_'+k,ranked.map(r=>({region,scope:s,sort_by:k,rank:r.rank,...r})));
 txt('report','在 tcbench v0.84 的'+region+'评测中，我们采用'+scopes[s]+'候选集，使用采样种子 42–46，'+(domains.length===1?'对五次结果取平均。':'先在各领域内对五次结果取平均，再对五个领域等权平均。')+'各模型沿用默认配置，分类阈值由'+(s==='full'?'全候选':'混合 1∶1')+'验证集的 F1 确定。'+first.model+' 的平均 '+metrics[k]+' 为 '+pct(first[k],3)+'，在 29 个模型中'+(ranked[1].rank===1?'并列':'')+'排名第一。这一结果用于描述当前时间窗口内的表现。');
 compare();heatmap();
}
$('rs').onchange=$('rk').onchange=$('region').onchange=ranking;$('ma').onchange=$('mb').onchange=compare;
function ablate(){
 const k=val('ak'),profiles=['structural5','standard14','semantic15'];
 const rows=ids.map(id=>profiles.map(p=>avg(ablation.filter(r=>r.dataset===id&&r.profile===p).map(r=>r[k]))));
 const means=profiles.map((p,j)=>avg(rows.map(r=>r[j]))),data=[...rows,means],max=Math.max(...data.flat());
 const cells=data.map((r,i)=>[i===ids.length?'五领域等权':titles[ids[i]],...r.map(v=>'<div style="padding:3px 8px;border-radius:4px;background:rgba(15,151,128,'+(.035+.23*v/(max||1))+')">'+pct(v,3)+'</div>'),'<b class="'+(r[2]>=r[1]?'good':'bad')+'">'+pp(r[2]-r[1])+'</b>']);
 put('ab',table(['领域','结构 5 列','标准 14 列','语义 15 列','15 − 14（百分点）'],cells,i=>ids[i]===f()));
 const wins=rows.filter(r=>r[2]>r[1]).length,r=rows[ids.indexOf(f())];
 txt('abNote',here()+'的 '+metrics[k]+' 从 '+pct(r[1],3)+' 变为 '+pct(r[2],3)+'。增加摘要余弦后，五领域平均变化 '+pp(means[2]-means[1])+' 个百分点，'+wins+' 个领域的均值上升。');
}
$('ak').onchange=ablate;$('abSave').onclick=()=>save('ablation_084.csv','\uFEFF'+payload.ab,'text/csv');
$('metricsSave').onclick=()=>save('metrics_084.csv','\uFEFF'+payload.csv,'text/csv');$('checkSave').onclick=()=>save('check.py',scripts.check);$('copyReport').onclick=()=>copy($('report').textContent,$('copyReport'));
const descriptions={
 CN:'直接统计共同邻居数。相同分数较多，要检查第十名是否落在大同分组中。',AA:'共同邻居按度的对数倒数加权，降低热门枢纽的影响。',RA:'按共同邻居度的倒数累加，稀有邻居的贡献更大。',PA:'以两端度的乘积估计连接倾向，可用来检查热门技术偏好。',Jaccard:'用共同邻居数除以邻居并集大小，校正节点规模。',LP:'在共同邻居之外计入更长的局部路径。',Katz:'给较长路径较小的权重，汇总不同长度的连接证据。',RWR:'从端点出发反复游走并重启，以访问倾向衡量关联。',LR:'标准化技术对特征，再拟合逻辑回归。默认 native 对应 standard14。',SVM:'用支持向量机学习技术对的判别边界。',MLP:'用多层感知机拟合技术对特征之间的非线性关系。',RF:'用多棵随机决策树聚合预测。',XGBoost:'通过逐轮提升的树学习技术对特征的交互。',node2vec:'用有偏游走学习节点表示，再训练边分类器。',LINE:'学习网络邻近关系的嵌入，再交给分类器判断技术对。',DeepWalk:'从随机游走序列学习节点表示，再拟合边分类器。',NetMF:'从网络矩阵分解获得节点表示。',GCN:'用图卷积汇总邻居信息，默认按验证 Hits@50 选轮次。',GAT:'节点对不同邻居的贡献学习注意力权重。',GraphSAGE:'以邻居聚合更新节点表示，默认按验证 Hits@50 选轮次。',SEAL:'提取两跳封闭子图，使用 DRNL 距离标记与排序池化。',BUDDY:'预计算结构概要，结合节点信息为候选打分。',ELPH:'通过传播结构概要学习多跳邻域交集。',NCN:'结合节点表示和共同邻居特征预测关系。',NCNC:'在共同邻居建模中纳入潜在缺失关系的补全。',GAE:'利用图编码和边解码学习确定性节点表示。',VGAE:'对节点潜变量分布进行建模，加入变分约束。',GT:'在图上学习全局注意力和结构位置表示。',GraphGPS:'并行利用局部消息传递和全局注意力。当前默认归一化为 BatchNorm。'};
function build(){
 const m=val('model'),fusion=val('fusion'),node=fusion.endsWith('_node'),opt=fusion==='native'?{}:{fusion};
 $('dims').hidden=$('mechs').hidden=!node;
 if(node)Object.assign(opt,{node_dim:+val('dim'),node_fusion:val('mech')});
 const family=configs[m][0],dep=family==='similarity'||(family==='machine_learning'&&m!=='XGBoost')?'基础依赖':'建议安装完整依赖 [all]';
 txt('modelInfo',m+'　'+descriptions[m]+'　'+dep+'。');
 txt('config',JSON.stringify({defaults:configs[m][1],overrides:opt},null,2));
 const source=scripts.seven.replace('MODEL = "LR"','MODEL = "'+m+'"').replace('SEEDS = [42]',val('seeds')==='one'?'SEEDS = [42]':'SEEDS = range(42, 47)').replace('OPTIONS = {}','OPTIONS = '+JSON.stringify(opt));
 code('program','run_'+ids[0]+'_'+m+'.py',source);
}
function loadFusion(){options('fusion',configs[val('model')][2]);build()}
function selectModel(m){
 $('family').value=configs[m][0];options('model',models.filter(t=>configs[t][0]===configs[m][0]),m);loadFusion();
}
$('family').onchange=()=>selectModel(models.find(t=>configs[t][0]===val('family')));$('model').onchange=loadFusion;
for(const k of ['dim','mech','seeds','fusion'])$(k).onchange=build;
$('reset').onclick=()=>{$('seeds').value='one';$('dim').value='64';$('mech').value='gated';selectModel('LR')};
function refresh(){
 document.querySelectorAll('.ft').forEach(el=>el.textContent=here()+'　·　'+span(fields[f()].test_window));
 network();annual();sampling();diagnose();ranking();ablate();build();
}
$('field').onchange=refresh;loadFusion();options('hm',models,'LR');refresh();track();
if(location.hash&&$(location.hash.slice(1)))requestAnimationFrame(()=>$(location.hash.slice(1)).scrollIntoView());

function heatmap(){
 const m=val('hm'),k=val('rk'),ss=Object.keys(scopes);
 const data=ids.map(id=>ss.map(s=>avg(runs(m,s,id).map(r=>r[k]))));
 const mx=Math.max(...data.flat(),1e-10);
 const labels=['领域','随机 1∶1','随机 1∶3','随机 1∶7','混合 1∶1','混合 1∶3','混合 1∶7','Full'];
 const lines=data.map((values,i)=>[titles[ids[i]],...values.map((v,j)=>{
   const t=v/mx;
   return '<button data-i="'+i+'" data-j="'+j+'" title="'+titles[ids[i]]+' · '+scopes[ss[j]]+' · '+pct(v,4)+'" style="width:100%;padding:10px 5px;border-radius:3px;text-decoration:none;background:rgb('+[235-230*t,247-145*t,245-155*t].map(Math.round).join(',')+');color:'+(t>.61?'#fff':'#11373b')+'">'+(v*100).toFixed(k==='recall_at_10'?3:2)+'</button>';
 })]);
 put('heat',table(labels,lines,i=>ids[i]===f()));txt('heatMetric',metrics[k]+'（%）');
 const range=ss.map((s,j)=>Math.max(...data.map(r=>r[j]))-Math.min(...data.map(r=>r[j])));
 const j=range.indexOf(Math.max(...range));
 txt('heatNote',m+' 的 '+metrics[k]+' 在各领域间相差最大的是'+scopes[ss[j]]+'，最高与最低相差 '+(range[j]*100).toFixed(3)+' 个百分点。颜色按本图最高值缩放。点击单元格可查看该领域该口径的全部模型排名。');
 $('heatSave').onclick=()=>csv(m+'_'+k+'_percent',[labels,...data.map((r,i)=>[titles[ids[i]],...r.map(v=>100*v)])]);
 for(const b of $('heat').querySelectorAll('button'))b.onclick=()=>{
   $('field').value=ids[+b.dataset.i];$('region').value='one';$('rs').value=ss[+b.dataset.j];refresh();
   $('ranking').scrollIntoView();
 };
 const src=scripts.heatmap.replace('"LR", "ap"',JSON.stringify(m)+', '+JSON.stringify(k));
 code('heatCode','heatmap.py',src);
}
$('hm').onchange=heatmap;
