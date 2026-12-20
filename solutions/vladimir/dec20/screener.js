'use strict'
const $=id=>document.getElementById(id)
const source=$('source'), mode=$('mode'), filter=$('filter')
let preferredMode=mode.value
let data=null, token=0, next=0, busy=false, anchor=0, failed=false
const urlSource=new URLSearchParams(location.search).get('src')
if(['record','live','demo'].includes(urlSource))source.value=urlSource
if(location.hash==='#history')$('history').open=true
const captions=[...$('rows').closest('table').querySelectorAll('th')].map(e=>e.textContent)
const time=(t,full=false)=>new Intl.DateTimeFormat('ru-RU',{timeZone:'Europe/Moscow',day:full?'2-digit':undefined,month:full?'2-digit':undefined,hour:'2-digit',minute:'2-digit',second:'2-digit'}).format(t)
const cls=x=>x>0?'up':x<0?'down':'muted'
const eventText=x=>x==null?'—':['↓ Вниз','Нет','↑ Вверх'][x+1]
function eventOf(x){return !x.liquid?0:x[mode.value]}
function diff(x){return x.liquid&&x.v2!=null&&x.v2!==x.turn}
function age(x){return Math.max(0,Math.floor((data.at+performance.now()-anchor-x.closed)/1000))}
function fresh(x){return data.source!=='live'||(!failed&&x.fresh&&age(x)<=120)}
function line(values){
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg'),poly=document.createElementNS(ns,'polyline')
 const lo=Math.min(...values),hi=Math.max(...values),range=hi-lo
 svg.setAttribute('viewBox','0 0 100 30');svg.setAttribute('width',100);svg.setAttribute('height',30)
 svg.setAttribute('aria-hidden','true')
 poly.setAttribute('points',values.map((v,i)=>[2+i*96/Math.max(values.length-1,1),range?27-24*(v-lo)/range:15].join(',')).join(' '))
 poly.setAttribute('fill','none');poly.setAttribute('stroke','currentColor');poly.setAttribute('stroke-width',1.8)
 svg.append(poly);return svg
}
function drawHistory(needle){
 const list=(data.recent||[]).filter(x=>x[mode.value]&&x.symbol.toUpperCase().includes(needle)&&
   (data.source!=='live'||age(x)<1800))
 const labels=[...document.querySelectorAll('#history th')].map(e=>e.textContent)
 const body=document.createDocumentFragment()
 let complete=0,passed=0
 for(const x of list){
   const side=x[mode.value]
   const tr=document.createElement('tr')
   function field(text,style=''){
     const td=document.createElement('td')
     td.dataset.caption=labels[tr.children.length]
     td.textContent=text;td.className=style
     tr.append(td)
   }
   field(x.symbol)
   field(time(x.closed,data.source!=='live'),'muted')
   field(eventText(side),cls(side))
   for(let j=0;j<3;j++){
     const v=x.changes[j]
     field(v==null?'—':v.toLocaleString('ru-RU',{maximumSignificantDigits:4,signDisplay:'exceptZero'})+'%',cls(v))
   }
   if(x.status==='complete'&&x.changes.length===3){
     complete++
     const ok=x.changes.every(v=>v*side>0)
     if(ok)passed++
     field(ok?'Выполнено':'Не выполнено',ok?'up':'down')
   }else if(x.status==='gap')field('Нет данных','muted')
   else field('Ожидание','late')
   body.append(tr)
 }
 $('historyRows').replaceChildren(body)
 $('historyCount').textContent='· '+list.length
 $('historyStatus').textContent=list.length?
   'Условие выполнено для '+passed+' из '+complete+' проверенных. Без полных данных — '+(list.length-complete)+'.':
   'Для этой модели и строки поиска нет разворотов за последние 30 минут источника.'
 $('history').querySelector('article').hidden=!list.length
}
function draw(){
 if(!data)return
 const live=data.source==='live'
 const active=data.items.filter(fresh)
 $('symbols').textContent=data.items.length
 $('currentLabel').textContent=live?'Свежих окон':'Окон в просмотре'
 $('current').textContent=active.length
 $('events').textContent=active.filter(r=>eventOf(r)).length
 $('conflicts').textContent=active.filter(diff).length
 const needle=$('search').value.trim().toUpperCase()
 drawHistory(needle)
 const items=data.items.filter(x=>x.symbol.toUpperCase().includes(needle)&&
   (!live||!$('fresh').checked||fresh(x))&&
   (filter.value==='all'||(fresh(x)&&(filter.value==='event'?eventOf(x):filter.value==='different'?diff(x):x.action))))
 items.sort((x,y)=>Number(fresh(y))-Number(fresh(x))||Number(!!eventOf(y))-Number(!!eventOf(x))||x.symbol.localeCompare(y.symbol))
 const body=document.createDocumentFragment()
 for(const x of items){
   const tr=document.createElement('tr')
   function cell(text='',style='',badge=false){
     const td=document.createElement('td')
     td.dataset.caption=captions[tr.children.length]
     const child=badge?document.createElement('span'):td
     child.className=badge?'badge '+style:style
     child.textContent=text
     if(badge)td.append(child)
     tr.append(td);return td
   }
   const link=document.createElement('a')
   link.href=data.source==='demo'?'/?src=demo&tf=1m':'/?'+new URLSearchParams({src:data.source,s:x.symbol,tf:'1m'})
   link.textContent=x.symbol
   cell().append(link)
   cell(x.price.toLocaleString('ru-RU',{maximumSignificantDigits:9}))
   cell('','chart '+cls(x.change)).append(line(x.prices))
   cell(x.change==null?'—':x.change.toLocaleString('ru-RU',{minimumFractionDigits:2,maximumFractionDigits:2,signDisplay:'exceptZero'})+'%',cls(x.change))
   const ev=eventOf(x)
   cell(eventText(ev),cls(ev),true).title=(!x.liquid?'Нет объёма · ':'')+'V1 '+eventText(x.turn)+' · V2 '+eventText(x.v2)
   cell(['Снижение','Нейтрально','Рост'][x.state+1],cls(x.state))
   cell(fresh(x)?['Продажа','Пропуск','Покупка'][x.action+1]:'Устарело',fresh(x)?cls(x.action):'late',true)
   cell(time(x.closed,!live),'muted')
   cell(live?age(x)+' с':'История',fresh(x)?'muted':'late')
   body.append(tr)
 }
 $('rows').replaceChildren(body)
 $('total').textContent=items.length+' из '+data.items.length
 $('empty').hidden=!!items.length
 $('empty').textContent=data.items.length?'По этому фильтру ничего не найдено.':live?'Ждём первое подходящее окно. Обновление автоматическое.':'В этом источнике нет сохранённых окон.'
}
async function load(){
 const id=++token,src=source.value
 busy=true;$('refresh').disabled=true;$('fresh').disabled=src!=='live'
 if(data?.source!==src){
   $('historyRows').replaceChildren();$('historyCount').textContent='';$('historyStatus').textContent=''
   $('history').querySelector('article').hidden=true
   data=null;$('rows').replaceChildren();$('empty').hidden=true
   for(const name of ['symbols','current','events','conflicts','total'])$(name).textContent='—'
 }
 $('state').textContent='Получаем данные…'
 try{
   const r=await fetch('/data?'+new URLSearchParams({src,view:'screener'}),{cache:'no-store',signal:AbortSignal.timeout(35000)})
   if(!r.ok)throw Error('Сервис вернул ошибку HTTP '+r.status)
   const d=await r.json()
   if(id!==token)return
   if(d.error)throw Error(d.error)
   data=d;anchor=performance.now();failed=false
   const missing=d.items.length>0&&d.items.every(x=>x.v2==null)&&!(d.recent||[]).some(x=>x.v2!=null)
   for(const option of mode.options)option.disabled=missing&&option.value!=='turn'
   mode.value=missing?'turn':preferredMode
   const f=d.feed
   $('state').className=''
   $('state').textContent=src==='live'?'Опрос в '+time(f.receivedAt)+' МСК · окон '+f.total+' · новых прогнозов '+(f.counts.OK||0)+' · низкий объём '+(f.counts.LOW_LIQUIDITY||0)+' · повторов '+(f.counts.DUPLICATE||0):
     src==='demo'?'Демо на синтетических свечах.':'Запись API. Для каждого инструмента показано последнее сохранённое окно.'
   if(src==='live'&&!f.counts.OK){
     $('state').className='alert'
     const previous=d.items.reduce((t,x)=>Math.max(t,x.received),0)
     $('state').textContent+=(f.total?' · Нет новых прогнозов.':' · API вернул пустой список.')+
       (previous?' Последние сохранённые прогнозы получены в '+time(previous,true)+' МСК.':' Ожидаем первое подходящее окно.')
   }
   if(missing)$('state').textContent+=' · V2 недоступна, показана V1'
   draw()
 }catch(e){
   if(id!==token)return
   failed=true
   $('state').className='alert'
   $('state').textContent=e.message+(data?' Показаны предыдущие ответы.':'')
   draw()
 }finally{
   if(id===token){
     busy=false;$('refresh').disabled=false
     const now=Date.now(),target=now+31000
     next=target+(36000-target%60000+60000)%60000
     if(next-now>68000)next=target
   }
 }
}
mode.addEventListener('input',()=>{preferredMode=mode.value})
for(const id of ['mode','search','filter','fresh'])$(id).addEventListener('input',draw)
source.onchange=()=>{filter.value='all';$('search').value='';load()}
$('refresh').onclick=load
function poll(){
 if(document.hidden||source.value!=='live')return
 if(!busy&&Date.now()>=next)load()
 else if(data&&!$('rows').contains(document.activeElement))draw()
}
setInterval(poll,5000)
document.addEventListener('visibilitychange',poll)
load()
