import {useState,useSyncExternalStore} from 'react';
import {Avatar} from './Avatar';
import {money} from './api';
import type {Player} from './api';

export type Entry={id:string;name:string;club:string;position:string;snapshot:string;published:number;v2:number;note:string;added:string};
const KEY='transferiq.shortlist.v1';
const MAX=1000,MAX_NOTE=500;
let storageOk=true;
const text=(v:unknown,max=200)=>typeof v==='string'?v.slice(0,max):'';
const num=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)?v:0;
function clean(raw:unknown):Entry|null{
 if(!raw||typeof raw!=='object')return null;
 const r=raw as Record<string,unknown>;const id=text(r.id,40),name=text(r.name);
 if(!id||!name)return null;
 return {id,name,club:text(r.club),position:text(r.position,50),snapshot:text(r.snapshot,10),published:num(r.published),v2:num(r.v2),note:text(r.note,MAX_NOTE),added:text(r.added,40)};
}
function load():Entry[]{
 try{
  const raw=localStorage.getItem(KEY);if(!raw)return [];
  const data=JSON.parse(raw);if(!Array.isArray(data))return [];
  const seen=new Set<string>();
  return data.map(clean).filter((e):e is Entry=>{if(!e||seen.has(e.id))return false;seen.add(e.id);return true}).slice(0,MAX);
 }catch{storageOk=false;return []}
}
let entries:Entry[]=load();
const listeners=new Set<()=>void>();
const notify=()=>listeners.forEach(l=>l());
function commit(next:Entry[]){
 entries=next;
 try{localStorage.setItem(KEY,JSON.stringify(next));storageOk=true}catch{storageOk=false}
 notify();
}
const subscribe=(l:()=>void)=>{listeners.add(l);return()=>{listeners.delete(l)}};
if(typeof window!=='undefined')window.addEventListener('storage',e=>{if(e.key===KEY){entries=load();notify()}});

export function useShortlist(){
 const list=useSyncExternalStore(subscribe,()=>entries);
 const ok=useSyncExternalStore(subscribe,()=>storageOk);
 return {list,ok};
}
function toggle(p:Player){
 if(entries.some(e=>e.id===p.player_id))return commit(entries.filter(e=>e.id!==p.player_id));
 if(entries.length>=MAX)return;
 commit([{id:p.player_id,name:p.name,club:p.club,position:p.position,snapshot:p.valuation_date,published:p.published_value_eur,v2:p.v2_hybrid_eur,note:'',added:new Date().toISOString()},...entries]);
}
const remove=(id:string)=>commit(entries.filter(e=>e.id!==id));
const setNote=(id:string,note:string)=>commit(entries.map(e=>e.id===id?{...e,note:note.slice(0,MAX_NOTE)}:e));

export function StarButton({player,large=false}:{player:Player;large?:boolean}){
 const {list}=useShortlist();const on=list.some(e=>e.id===player.player_id);
 return <button type="button" className={'star-btn'+(on?' on':'')+(large?' large':'')} aria-pressed={on} aria-label={on?`Remove ${player.name} from shortlist`:`Add ${player.name} to shortlist`} title={on?'Remove from shortlist':'Add to shortlist'} onClick={()=>toggle(player)}><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" aria-hidden="true"><path d="m12 3 2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg></button>;
}

const cols=['player_id','name','club','position','snapshot_date','published_value_eur','v2_hybrid_eur','note','added'];
const textCols=new Set([1,2,3,7]);
const guard=(s:string)=>/^[=+\-@\t\r]/.test(s)?"'"+s:s;
const unguard=(s:string)=>/^'[=+\-@\t\r]/.test(s)?s.slice(1):s;
const quote=(s:string)=>`"${s.replace(/"/g,'""')}"`;
function toCsv(list:Entry[]){
 const rows=list.map(e=>[e.id,e.name,e.club,e.position,e.snapshot,String(e.published),String(e.v2),e.note,e.added]);
 return [cols.join(','),...rows.map(r=>r.map((c,i)=>quote(textCols.has(i)?guard(c):c)).join(','))].join('\r\n')+'\r\n';
}
function parseCsv(s:string,d=','):string[][]{
 const rows:string[][]=[];let row:string[]=[],cell='',inQ=false;
 for(let i=0;i<s.length;i++){const c=s[i];
  if(inQ){if(c==='"'){if(s[i+1]==='"'){cell+='"';i++}else inQ=false}else cell+=c}
  else if(c==='"')inQ=true;
  else if(c===d){row.push(cell);cell=''}
  else if(c==='\n'||c==='\r'){if(c==='\r'&&s[i+1]==='\n')i++;row.push(cell);rows.push(row);row=[];cell=''}
  else cell+=c;
 }
 if(cell!==''||row.length){row.push(cell);rows.push(row)}
 return rows.filter(r=>r.some(x=>x!==''));
}
function importCsv(content:string):{added:number;skipped:number}{
 const text=content.replace(/^\ufeff/,'').replace(/^sep=.\r?\n/i,'');
 const first=text.split(/\r?\n/)[0]??'';
 const count=(ch:string)=>first.split(ch).length-1;
 const delimiter=([[',',count(',')],[';',count(';')],['\t',count('\t')]] as [string,number][]).sort((a,b)=>b[1]-a[1])[0][0];
 const rows=parseCsv(text,delimiter);
 const head=rows[0]?.map(h=>h.replace(/^\ufeff/,'').trim().toLowerCase());
 if(!head||!head.includes('player_id')||!head.includes('name'))throw new Error(`This does not look like a TransferIQ shortlist CSV. Expected columns player_id and name; found: ${(head??[]).slice(0,5).join(' | ')||'nothing'}`);
 const at=(r:string[],k:string)=>r[head.indexOf(k)]??'';
 const known=new Set(entries.map(e=>e.id));const fresh:Entry[]=[];let skipped=0;
 for(const r of rows.slice(1,MAX+1)){
  const e=clean({id:at(r,'player_id').trim(),name:unguard(at(r,'name')),club:unguard(at(r,'club')),position:unguard(at(r,'position')),snapshot:at(r,'snapshot_date'),published:Number(at(r,'published_value_eur')),v2:Number(at(r,'v2_hybrid_eur')),note:unguard(at(r,'note')),added:at(r,'added')||new Date().toISOString()});
  if(!e||known.has(e.id)||entries.length+fresh.length>=MAX){skipped++;continue}
  known.add(e.id);fresh.push(e);
 }
 if(fresh.length)commit([...entries,...fresh]);
 return {added:fresh.length,skipped};
}
function download(name:string,content:string){
 const url=URL.createObjectURL(new Blob(['\ufeff'+content],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
}

export function Shortlist({openPlayer,compare}:{openPlayer:(id:string)=>void;compare:(ids:string[])=>void}){
 const {list,ok}=useShortlist();const [sel,setSel]=useState<string[]>([]);const [msg,setMsg]=useState('');
 const chosen=sel.filter(id=>list.some(e=>e.id===id));
 const flip=(id:string)=>setSel(old=>old.includes(id)?old.filter(x=>x!==id):[...old,id]);
 const onImport=async(file?:File)=>{
  if(!file)return;
  if(file.size>1_000_000){setMsg('That file is too large for a shortlist.');return}
  try{const r=importCsv(await file.text());setMsg(`Imported ${r.added} player${r.added===1?'':'s'}${r.skipped?` · ${r.skipped} skipped (duplicates or invalid rows)`:''}.`)}
  catch(e){setMsg(String((e as Error).message??e))}
 };
 return <>
  <header className="page-title"><div className="eyebrow">PLAYER INTELLIGENCE / SHORTLIST</div><h1>Your shortlist.</h1><p>Players you have starred, with your own notes. Saved in this browser only; values are the archived snapshot at the time you saved them.</p></header>
  {!ok&&<div className="notice error">This browser is blocking local storage, so your shortlist will not be remembered after you close the page. Use Export CSV to keep a copy.</div>}
  <section className="panel">
   <div className="toolbar">
    <button disabled={chosen.length<2||chosen.length>4} onClick={()=>compare(chosen)}>Compare selected ({chosen.length}/4)</button>
    <button disabled={!list.length} onClick={()=>download('transferiq-shortlist.csv',toCsv(list))}>Export CSV</button>
    <label className="file-button">Import CSV<input type="file" accept=".csv,text/csv" onChange={e=>{onImport(e.target.files?.[0]);e.target.value=''}}/></label>
    <button disabled={!list.length} onClick={()=>{if(window.confirm('Remove every player from your shortlist? Export a CSV first if you want a backup.')){commit([]);setSel([])}}}>Clear all</button>
   </div>
   {msg&&<p className="muted" role="status">{msg}</p>}
   {!list.length?<div className="notice">Your shortlist is empty. Click the ☆ star on a scouting card, player profile or comparison card to add players.</div>
   :<div className="shortlist-list">{list.map(e=><article className="shortlist-item" key={e.id}>
    <input type="checkbox" aria-label={`Select ${e.name} for comparison`} checked={sel.includes(e.id)} onChange={()=>flip(e.id)}/>
    <div className="player-cell"><Avatar name={e.name} id={e.id}/><div><button className="text-button" onClick={()=>openPlayer(e.id)}>{e.name} ↗</button><small>{e.club} · {e.position}</small></div></div>
    <div><small className="muted">Published</small><b>{money(e.published)}</b></div>
    <div><small className="muted">V2 hybrid · {e.snapshot}</small><b className="accent">{money(e.v2)}</b></div>
    <input className="note-input" value={e.note} maxLength={MAX_NOTE} placeholder="Add a note…" aria-label={`Note for ${e.name}`} onChange={ev=>setNote(e.id,ev.target.value)}/>
    <button onClick={()=>remove(e.id)} aria-label={`Remove ${e.name}`}>Remove</button>
   </article>)}</div>}
   <p className="muted">{list.length} / {MAX} players · stored locally in your browser (a few KB), never uploaded.</p>
  </section>
 </>;
}
