import React, {useCallback, useEffect, useRef, useState} from 'react';
import {cropUrl} from './cropUrl';

type ClassItem={id:number;name:string};
type FocusTask={task_id:string;ordinal:number;cycle_id:number;bouquet_id:string;bbox:number[];proposal_bbox:number[];reference_id:string;reference_target:number;reference_label?:string;reference_scope:string;confidence:number;objectness_probability:number;score:number;decision:string|null;corrected_bbox:number[]|null;image_width?:number;image_height?:number;bouquet_composition?:{raw:string;catalog_labels:string[]};urls?:{bouquet:string;crop:string;reference:string|null}};
type FocusStatus={cycle:{id:number;target:number;state:string;scanned:number;dataset_version:number|null;report_path:string|null;auto_next:number}|null;done:number;accepted:number;accepted_total:number;total:number;job:{status:string;kind:string;message:string;error:string|null}|null;classes:Record<number,number>};
async function api<T>(url:string,options?:RequestInit):Promise<T>{const r=await fetch(url,options);if(!r.ok){let detail='Ошибка запроса';try{detail=(await r.json()).detail||detail}catch{}throw Error(detail)}return r.json()}
const post=<T,>(url:string,data:unknown)=>api<T>(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});

export default function FocusPage({classes,reviewer,setReviewer}:{classes:ClassItem[];reviewer:string;setReviewer:(value:string)=>void}){
 const [status,setStatus]=useState<FocusStatus|null>(null),[queue,setQueue]=useState<FocusTask[]>([]),[current,setCurrent]=useState<FocusTask|null>(null);
 const [target,setTarget]=useState(''),[index,setIndex]=useState(0),[bbox,setBbox]=useState<number[]>([]);
 const [busy,setBusy]=useState(false),[message,setMessage]=useState('');
 const [draft,setDraft]=useState<number[]|null>(null);
 const svg=useRef<SVGSVGElement|null>(null),start=useRef<[number,number]|null>(null);
 const lastCycle=useRef<number|null>(null);
 const refresh=useCallback(async()=>{try{const [s,q]=await Promise.all([
  api<FocusStatus>('/api/focus/status'),api<FocusTask[]>('/api/focus/queue')]);
  setStatus(s);setQueue(q);
  if(s.cycle?.id!==lastCycle.current){lastCycle.current=s.cycle?.id||null;setIndex(0)}
  else setIndex(old=>{if(!q.length)return 0;const same=q[old];if(same?.decision&&s.cycle?.state==='review'){
   const next=q.findIndex(x=>!x.decision);return next>=0?next:old}return Math.min(old,q.length-1)});
 }catch(e){setMessage(String(e))}},[]);
 useEffect(()=>{refresh();const timer=setInterval(refresh,3000);return()=>clearInterval(timer)},[refresh]);
 const selected=queue[index];
 useEffect(()=>{if(!selected){setCurrent(null);return}api<FocusTask>(`/api/focus/task/${selected.task_id}`).then(t=>{setCurrent(t);setBbox(t.corrected_bbox||t.bbox)}).catch(e=>setMessage(String(e)))},[selected?.task_id]);
 const save=useCallback(async(action:'same'|'different')=>{if(!current||busy)return;
  if(!reviewer.trim()){setMessage('Введите имя проверяющего');return}
  setBusy(true);try{await post(`/api/focus/task/${current.task_id}/decision`,{
   action,reviewer,bbox:JSON.stringify(bbox)===JSON.stringify(current.bbox)?null:bbox});
   await refresh();setIndex(old=>{const next=queue.findIndex((t,i)=>i>old&&!t.decision);return next>=0?next:old});
   setMessage('Решение сохранено')
  }catch(e){setMessage(String(e))}finally{setBusy(false)}},[current,busy,reviewer,bbox,queue,refresh]);
 const undo=useCallback(async()=>{try{await post('/api/focus/undo',{});await refresh();setMessage('Последнее решение отменено')}catch(e){setMessage(String(e))}},[refresh]);
 useEffect(()=>{const onKey=(e:KeyboardEvent)=>{if(e.target instanceof HTMLInputElement||e.target instanceof HTMLSelectElement||e.target instanceof HTMLTextAreaElement)return;
  if(e.ctrlKey&&e.key.toLowerCase()==='z'){e.preventDefault();undo()}else if(e.key==='1')save('same');else if(e.key==='2')save('different');
  else if(e.key==='ArrowRight')setIndex(i=>Math.min(queue.length-1,i+1));else if(e.key==='ArrowLeft')setIndex(i=>Math.max(0,i-1))};
  window.addEventListener('keydown',onKey);return()=>window.removeEventListener('keydown',onKey)},[queue.length,save,undo]);
 function point(e:React.PointerEvent<SVGSVGElement>):[number,number]{const rect=svg.current!.getBoundingClientRect();return [
  Math.max(0,Math.min(current!.image_width!,(e.clientX-rect.left)/rect.width*current!.image_width!)),
  Math.max(0,Math.min(current!.image_height!,(e.clientY-rect.top)/rect.height*current!.image_height!))]}
 function pointerDown(e:React.PointerEvent<SVGSVGElement>){if(!current)return;start.current=point(e);svg.current?.setPointerCapture(e.pointerId)}
 function pointerMove(e:React.PointerEvent<SVGSVGElement>){if(!start.current)return;const p=point(e),s=start.current;
  setDraft([Math.round(Math.min(s[0],p[0])),Math.round(Math.min(s[1],p[1])),Math.round(Math.max(s[0],p[0])),Math.round(Math.max(s[1],p[1]))])}
 function pointerUp(e:React.PointerEvent<SVGSVGElement>){if(start.current){const p=point(e),s=start.current;
  const finished=[Math.round(Math.min(s[0],p[0])),Math.round(Math.min(s[1],p[1])),Math.round(Math.max(s[0],p[0])),Math.round(Math.max(s[1],p[1]))];
  if(finished[2]-finished[0]>=8&&finished[3]-finished[1]>=8)setBbox(finished)}setDraft(null);start.current=null}
 const cycle=status?.cycle;
 const canStart=!cycle||['complete','exhausted'].includes(cycle.state);
 return <div className="focus-page">
  <div className="focus-intro"><div><span className="kind-pill">Отдельный цикл</span><h1>Разметка по одному виду</h1><p>До 100 разных кропов за цикл, в том числе несколько с одного букета. Сравните с эталоном и при необходимости исправьте рамку.</p></div>
   <div className="focus-start"><label>Выбранный вид<select value={target} onChange={e=>setTarget(e.target.value)} disabled={!canStart}>
    <option value="">Выберите цветок</option>{classes.map(c=><option key={c.id} value={c.id}>{c.name} · {status?.classes[c.id]??0} букетов в описании</option>)}</select></label>
    <button disabled={!canStart||!target||busy} onClick={async()=>{setBusy(true);try{await post('/api/focus/start',{target:Number(target)});await refresh();setMessage('Поиск кандидатов запущен')}catch(e){setMessage(String(e))}finally{setBusy(false)}}}>Начать цикл</button></div></div>
  {cycle&&<div className="focus-status"><strong>Цикл {cycle.id} · {classes.find(c=>c.id===cycle.target)?.name} · всего подтверждено {status?.accepted_total||0}</strong><span>{cycle.state==='generating'?`Просмотрено ${cycle.scanned} букетов · подбираем 100 кропов`:
   cycle.state==='review'?`${status?.done||0} из ${status?.total||0} проверено · ${status?.accepted||0} подтверждено в цикле`:
   cycle.state==='training'?'Обновляются датасет и модели':cycle.state==='complete'?'Цикл завершён':cycle.state==='exhausted'?'Новых кандидатов больше нет':'Ошибка цикла'}</span>
   {['generating','review'].includes(cycle.state)&&<label className="focus-auto-next"><input type="checkbox" checked={!!cycle.auto_next} onChange={async e=>{try{await post('/api/focus/auto-next',{enabled:e.target.checked});await refresh()}catch(error){setMessage(String(error))}}}/> Следующий пакет того же вида</label>}
   {status?.job?.error&&<small className="error">{status.job.error}</small>}{cycle.state==='failed'&&<button className="focus-retry" onClick={async()=>{try{await post('/api/focus/retry',{});await refresh()}catch(e){setMessage(String(e))}}}>Повторить</button>}</div>}
  {cycle?.state==='review'&&current?<div className="focus-workspace"><aside className="focus-rail"><strong>Кандидаты · {status?.done}/{status?.total} · подтверждено {status?.accepted||0}</strong><div className="task-list">{queue.map((t,i)=><button key={t.task_id} className={`${index===i?'selected':''} ${t.decision?'done':''}`} onClick={()=>setIndex(i)}><span className="task-number">{String(i+1).padStart(2,'0')}</span><span className="task-info"><strong>{t.decision==='same'?'Он':t.decision==='different'?'Не он':'Проверить'}</strong><small>{t.bouquet_id.slice(4,12)}</small></span><span className="task-check">{t.decision?'✓':''}</span></button>)}</div></aside>
   <main className="focus-main"><div className="task-heading"><div><span className="kind-pill">{current.reference_label}</span><h2>Этот цветок того же вида?</h2><p>Эталон: {current.reference_scope==='same_bouquet'?'из этого букета':'из обучающего набора'}. Оценка модели служит только для порядка просмотра.</p></div><strong>{index+1} / {queue.length}</strong></div>
    <div className="image-workspace"><div className="bouquet-panel"><div className="panel-heading"><strong>Букет целиком</strong><span>Перерисуйте рамку, если нужно</span></div><div className="photo-wrap"><img src={current.urls?.bouquet} alt="Фотография букета" draggable={false}/><svg ref={svg} viewBox={`0 0 ${current.image_width} ${current.image_height}`} preserveAspectRatio="none" onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}><rect x={bbox[0]} y={bbox[1]} width={bbox[2]-bbox[0]} height={bbox[3]-bbox[1]} className="candidate-box"/>{draft&&<rect x={draft[0]} y={draft[1]} width={draft[2]-draft[0]} height={draft[3]-draft[1]} className="draft-box"/>}</svg></div><div className="composition-panel"><strong>Состав букета из CSV</strong><p>{current.bouquet_composition?.catalog_labels.join(', ')||'Не указан'}</p></div></div>
     <div className="crop-column"><div className="crop-panel"><div className="panel-heading"><strong>Проверяемый кроп</strong></div><img src={cropUrl(current.urls?.crop,bbox,current.bbox,current.image_width,current.image_height)} alt="Кроп в текущей рамке"/></div><div className="crop-panel reference"><div className="panel-heading"><strong>Эталон</strong><span>{current.reference_label}</span></div><img src={current.urls?.reference||''} alt="Эталон выбранного вида"/></div></div></div>
    <div className="focus-bbox"><span>{JSON.stringify(bbox)!==JSON.stringify(current.bbox)?'Исправленная рамка готова':'Рамка модели'}</span><button onClick={()=>setBbox(current.bbox)}>Вернуть рамку модели</button></div></main>
   <aside className="decision-panel"><div className="decision-inner"><h2>Одно решение</h2><label className="reviewer">Имя проверяющего<input value={reviewer} onChange={e=>setReviewer(e.target.value)} placeholder="Например, Сергей"/></label><p className="decision-help">Если рамка неточная, нарисуйте новую на букете и затем выберите ответ. Исправление сохранится вместе с решением.</p><div className="action-list"><button className="primary" disabled={busy} onClick={()=>save('same')}><kbd>1</kbd>Он, тот же вид</button><button disabled={busy} onClick={()=>save('different')}><kbd>2</kbd>Не он</button></div><div className="nav-row"><button onClick={()=>setIndex(i=>Math.max(0,i-1))}>← Назад</button><button onClick={()=>setIndex(i=>Math.min(queue.length-1,i+1))}>Далее →</button></div><button className="undo" onClick={undo}>Отменить последнее · Ctrl+Z</button><p className="keys">«Не он» обучает сравнению, но не становится меткой фона или другого класса.</p></div></aside></div>:cycle?.state==='generating'||cycle?.state==='training'?<div className="focus-wait"><p>{status?.job?.message||'Фоновый процесс работает. Можно закрыть вкладку.'}</p></div>:<div className="focus-empty"><h2>{cycle?.state==='exhausted'?'Кандидаты этого класса закончились':'Начните с выбора вида'}</h2><p>Проверенные кропы и исправления сохраняются в версии датасета. Следующий пакет готовится после обучения.</p></div>}
  {message&&<div className="toast" role="status" onClick={()=>setMessage('')}>{message} <span>×</span></div>}
 </div>
}
