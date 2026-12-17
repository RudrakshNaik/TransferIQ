import {useEffect,useMemo,useState} from 'react';
import {get,money,fmt} from './api';
import type {Player,SearchResult,Fee} from './api';
import {Avatar} from './Avatar';
import {StarButton} from './Shortlist';

type ContractRow={player_id:string;name:string;archived_club:string|null;historical_target_player:boolean;listed_epl_profile:boolean;audit_as_of:string;profile_snapshot_date:string|null;listed_expiry_date:string|null;listed_days_to_expiry:number|null;snapshot_contract_flag:string;audited_contract_status:string;verified_club_name:string|null;verified_expiry_date:string|null;verification_source_url:string|null;manual_free_agent_at_audit_date:boolean;conventional_fee_override_eur_at_audit_date:number|null};
type ContractList={total:number;limit:number;offset:number;items:ContractRow[];note:string};
type FeeMetric={evaluation:string;model:string;rows:number;mae_eur_m:number|null;rmse_eur_m:number|null;median_ae_eur_m:number|null;r2:number|null;mean_signed_error_eur_m:number|null};
type FeeEval={metrics:FeeMetric[];evaluation_type:string;note:string};

const PAGE=25;
const label=(s:string)=>s.replace(/_/g,' ').replace(/^./,c=>c.toUpperCase());
const safeUrl=(u:string|null)=>u&&/^https?:\/\//i.test(u)?u:null;
const num=(n:number|null|undefined,d=2)=>n==null?'—':n.toFixed(d);
function Waiting({error,retry}:{error?:string;retry?:()=>void}){return <div className={'notice'+(error?' error':'')} role="status">{error?`${error}. Check that the local FastAPI server is running.`:'Loading…'} {error&&retry&&<button onClick={retry}>Retry</button>}</div>}
function Head({eyebrow,title,text}:{eyebrow:string;title:string;text:string}){return <header className="page-title"><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p></header>}
function Tile({label,value,detail}:{label:string;value:string;detail?:string}){return <div className="stat"><span>{label}</span><strong>{value}</strong>{detail&&<small>{detail}</small>}</div>}

export function ContractCentre({openPlayer}:{openPlayer:(id:string)=>void}){
 const [data,setData]=useState<{rows?:ContractRow[];note?:string;error?:string}>({});
 const [attempt,setAttempt]=useState(0);
 const [q,setQ]=useState('');const [epl,setEpl]=useState(true);const [freeOnly,setFreeOnly]=useState(false);
 const [msg,setMsg]=useState('');const [win,setWin]=useState('all');const [sort,setSort]=useState('expiry');const [page,setPage]=useState(0);
 useEffect(()=>{
  const c=new AbortController();setData({});
  (async()=>{
   const rows:ContractRow[]=[];let total=Infinity,note='';
   for(let offset=0;offset<total&&offset<5000;){
    const r=await get<ContractList>('/contracts?'+new URLSearchParams({epl_only:'false',limit:'100',offset:String(offset)}),c.signal);
    total=r.total;note=r.note;if(!r.items.length)break;rows.push(...r.items);offset+=r.items.length;
   }
   if(!c.signal.aborted)setData({rows,note});
  })().catch(e=>{if(!c.signal.aborted)setData({error:String(e)})});
  return()=>c.abort();
 },[attempt]);
 const base=useMemo(()=>(data.rows??[]).filter(r=>!epl||r.listed_epl_profile),[data.rows,epl]);
 const shown=useMemo(()=>{
  const needle=q.trim().toLowerCase();
  const f=base.filter(r=>{
   if(needle&&!r.name.toLowerCase().includes(needle)&&!(r.archived_club??'').toLowerCase().includes(needle))return false;
   if(freeOnly&&!r.manual_free_agent_at_audit_date)return false;
   const d=r.listed_days_to_expiry;
   if(win==='180')return d!=null&&d>=0&&d<=180;
   if(win==='365')return d!=null&&d>=0&&d<=365;
   if(win==='expired')return d!=null&&d<0;
   if(win==='none')return d==null;
   return true;
  });
  const rank=(r:ContractRow):[number,number]=>{const d=r.listed_days_to_expiry;return d==null?[2,0]:d>=0?[0,d]:[1,-d]};
  return [...f].sort((a,b)=>{if(sort==='name')return a.name.localeCompare(b.name);const x=rank(a),y=rank(b);return x[0]-y[0]||x[1]-y[1]||a.name.localeCompare(b.name)});
 },[base,q,freeOnly,win,sort]);
 const pages=Math.max(1,Math.ceil(shown.length/PAGE));const cur=Math.min(page,pages-1);
 const reset=()=>setPage(0);
 const open=async(r:ContractRow)=>{setMsg('');try{await get<Player>('/players/'+r.player_id);openPlayer(r.player_id)}catch(e){setMsg(String(e).includes('(404)')?`${r.name} has no valuation record in the retrospective archive, so there is no player profile to open. The contract audit is a separate dataset.`:`Could not open ${r.name}: ${String(e)}`)}};
 const soon=base.filter(r=>r.listed_days_to_expiry!=null&&r.listed_days_to_expiry>=0&&r.listed_days_to_expiry<=365).length;
 return <>
  <Head eyebrow="CLUB OPERATIONS / CONTRACTS" title="Contract centre." text="Browse the dated archived contract audit: listed expiry dates, audited status and manually sourced free-agent records."/>
  {!data.rows?<Waiting error={data.error} retry={()=>setAttempt(x=>x+1)}/>:<>
   <div className="centre-stats">
    <Tile label="Players in view" value={fmt(base.length)} detail={epl?'Premier League profiles':'All audited players'}/>
    <Tile label="Listed expiry within 365 days" value={fmt(soon)} detail={`Counted from the audit date ${data.rows[0]?.audit_as_of??''}`}/>
    <Tile label="Manual free-agent records" value={fmt(base.filter(r=>r.manual_free_agent_at_audit_date).length)} detail="Source-linked, not independently verified"/>
   </div>
   <section className="panel"><h2>Filters</h2>
    <div className="filters scouting-filters">
     <label>Player or club<input value={q} onChange={e=>{setQ(e.target.value);reset()}} placeholder="Search…"/></label>
     <label>Listed expiry<select value={win} onChange={e=>{setWin(e.target.value);reset()}}><option value="all">Any</option><option value="180">Within 180 days of audit</option><option value="365">Within 365 days of audit</option><option value="expired">Already past at audit date</option><option value="none">No expiry listed</option></select></label>
     <label>Sort by<select value={sort} onChange={e=>{setSort(e.target.value);reset()}}><option value="expiry">Expiry · upcoming first</option><option value="name">Name · A to Z</option></select></label>
    </div>
    <label className="check-line"><input type="checkbox" checked={epl} onChange={e=>{setEpl(e.target.checked);reset()}}/>Premier League profiles only</label>
    <label className="check-line"><input type="checkbox" checked={freeOnly} onChange={e=>{setFreeOnly(e.target.checked);reset()}}/>Manual free-agent records only</label>
    <p className="muted">{data.note}</p>
   </section>
   <section className="panel"><h2>{fmt(shown.length)} player{shown.length===1?'':'s'}</h2>
    {msg&&<div className="notice" role="status">{msg}</div>}
    {!shown.length?<div className="notice">{freeOnly&&!base.some(r=>r.manual_free_agent_at_audit_date)?'This audit contains no manual free-agent records, so this filter shows nothing.':'No players match these filters.'}</div>:<div className="table-wrap"><table>
     <thead><tr><th>Player</th><th>Archived club</th><th>Listed expiry</th><th>At audit date</th><th>Profile snapshot</th><th>Audited status</th><th>Source</th></tr></thead>
     <tbody>{shown.slice(cur*PAGE,cur*PAGE+PAGE).map(r=>{const d=r.listed_days_to_expiry;const url=safeUrl(r.verification_source_url);return <tr key={r.player_id}>
      <td><button className="text-button" onClick={()=>open(r)}>{r.name} ↗</button></td>
      <td>{r.archived_club??'—'}</td>
      <td>{r.listed_expiry_date??'Not listed'}</td>
      <td>{d==null?'—':d<0?`Passed ${fmt(-d)} days before`:`${fmt(d)} days left`}</td>
      <td>{r.profile_snapshot_date??'—'}</td>
      <td><span className={'badge'+(r.manual_free_agent_at_audit_date?' good':'')}>{r.manual_free_agent_at_audit_date?'Manual free agent':label(r.audited_contract_status)}</span></td>
      <td>{url?<a href={url} target="_blank" rel="noopener noreferrer">Source</a>:'—'}</td>
     </tr>})}</tbody></table></div>}
    <div className="pager"><button disabled={cur===0} onClick={()=>setPage(cur-1)}>Previous</button><span>{cur+1} / {pages}</span><button disabled={cur>=pages-1} onClick={()=>setPage(cur+1)}>Next</button></div>
   </section>
  </>}
 </>;
}

export function TransferCentre({openPlayer}:{openPlayer:(id:string)=>void}){
 const [q,setQ]=useState('');const [found,setFound]=useState<Player[]>([]);const [searchError,setSearchError]=useState<string>();
 const [picked,setPicked]=useState<Player|null>(null);const [fee,setFee]=useState<{data?:Fee;error?:string}>({});
 const [ev,setEv]=useState<{data?:FeeEval;error?:string}>({});const [attempt,setAttempt]=useState(0);
 useEffect(()=>{
  const c=new AbortController();setEv({});
  get<FeeEval>('/fees/evaluation',c.signal).then(data=>{if(!c.signal.aborted)setEv({data})}).catch(e=>{if(!c.signal.aborted)setEv({error:String(e)})});
  return()=>c.abort();
 },[attempt]);
 useEffect(()=>{
  const term=q.trim();if(term.length<2){setFound([]);setSearchError(undefined);return}
  const c=new AbortController();
  const t=setTimeout(()=>{
   get<SearchResult>('/players?'+new URLSearchParams({q:term,limit:'8',max_age_days:'3650'}),c.signal).then(r=>{if(!c.signal.aborted){setFound(r.items);setSearchError(undefined)}}).catch(e=>{if(!c.signal.aborted)setSearchError(String(e))});
  },300);
  return()=>{clearTimeout(t);c.abort()};
 },[q]);
 useEffect(()=>{
  if(!picked)return;const c=new AbortController();setFee({});
  get<Fee>(`/players/${picked.player_id}/fee?as_of=${picked.valuation_date}`,c.signal).then(data=>{if(!c.signal.aborted)setFee({data})}).catch(e=>{if(!c.signal.aborted)setFee({error:String(e)})});
  return()=>c.abort();
 },[picked]);
 return <>
  <Head eyebrow="CLUB OPERATIONS / TRANSFERS" title="Transfer centre." text="Estimate a conditional fee scenario from a published valuation and see how the frozen fee model performed on historical transfers."/>
  <section className="panel"><h2>Fee scenario</h2>
   <div className="filters scouting-filters"><label>Find a player<input value={q} onChange={e=>setQ(e.target.value)} placeholder="Type at least 2 letters…"/></label></div>
   {searchError&&<div className="notice error" role="status">{searchError}</div>}
   {found.length>0&&<div className="pick-grid">{found.map(p=><button key={p.player_id} className="pick" onClick={()=>setPicked(p)}><Avatar name={p.name} id={p.player_id}/><span><b>{p.name}</b><small>{p.club} · {p.position}</small></span><strong>{money(p.published_value_eur)}</strong></button>)}</div>}
   {picked&&<div className="fee-result">
    <div className="fee-head"><Avatar name={picked.name} id={picked.player_id}/><div><button className="text-button" onClick={()=>openPlayer(picked.player_id)}>{picked.name} ↗</button><small className="muted">{picked.club} · {picked.position} · snapshot {picked.valuation_date}</small></div><StarButton player={picked}/></div>
    {!fee.data?<Waiting error={fee.error}/>:<>
     <div className="centre-stats">
      <Tile label="Published valuation" value={money(fee.data.published_value_eur)}/>
      <Tile label="Median fee-to-value ratio" value={`× ${fee.data.ratio.toFixed(4)}`}/>
      <Tile label="Conditional fee scenario" value={money(fee.data.conditional_positive_fee_eur)} detail="If a reported fee were paid"/>
     </div>
     <p className="muted">{fee.data.note}</p></>}
   </div>}
  </section>
  <section className="panel"><h2>Fee model evaluation</h2>
   {!ev.data?<Waiting error={ev.error} retry={()=>setAttempt(x=>x+1)}/>:<>
    <div className="table-wrap"><table><thead><tr><th>Evaluation</th><th>Model</th><th>Transfers</th><th>MAE (€M)</th><th>RMSE (€M)</th><th>Median AE (€M)</th><th>R²</th><th>Mean error (€M)</th></tr></thead>
     <tbody>{ev.data.metrics.map((m,i)=><tr key={i}><td>{label(m.evaluation)}</td><td>{label(m.model)}</td><td>{fmt(m.rows)}</td><td>{num(m.mae_eur_m)}</td><td>{num(m.rmse_eur_m)}</td><td>{num(m.median_ae_eur_m)}</td><td>{num(m.r2,3)}</td><td>{num(m.mean_signed_error_eur_m)}</td></tr>)}</tbody></table></div>
    <p className="muted">{ev.data.note}</p></>}
  </section>
 </>;
}
