import {useEffect,useState} from 'react'
import {api} from './api'
import StudioIcon from './StudioIcon'
import { interviewerProfile } from './interviewerProfiles'

const number=v=>v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v):null
const valid=m=>number(m?.value)!==null && number(m?.valid_windows)>0 && number(m?.total_windows)>0 && m.valid_windows/m.total_windows>=.5
const fields=[
  {mode:'audio',key:'speech_rate_wpm',label:'Speaking pace',icon:'general',unit:'WPM'},
  {mode:'facial',key:'eye_contact_ratio',label:'Camera-facing gaze',icon:'eye',unit:'ratio'},
  {mode:'facial',key:'yaw_std_deg',label:'Head movement variation',icon:'head',unit:'deg'},
]
const moreFields=[...fields,{mode:'audio',key:'fillers_per_min',label:'Detected filler rate',icon:'general',unit:'/min'}]
const measure=(r,f)=>r?.behavioral_metrics?.modalities?.[f.mode]?.[f.key]
const format=(value,unit)=>{
  const n=number(value)
  if(n===null)return 'Unavailable'
  if(unit==='ratio')return (n*100).toFixed(0)+'%'
  if(unit==='WPM')return Math.round(n)+' WPM'
  if(unit==='deg')return n.toFixed(1).replace(/\.0$/,'')+'°'
  return n.toFixed(1).replace(/\.0$/,'')+' '+unit
}
function formatChange(v,unit){
  const x=number(v); if(x===null)return null
  const n=unit==='ratio'?x*100:x
  const formatted=(n>0?'+':'')+n.toFixed(unit==='ratio'||unit==='WPM'?0:1).replace(/\.0$/,'')
  return formatted+(unit==='ratio'?' pp':unit==='deg'?'°':' '+unit)
}
function shortDate(value) {
  const d=new Date(value)
  return Number.isNaN(d.getTime())?'Undated':d.toLocaleDateString(undefined,{month:'short',day:'numeric'})
}
const completed=s=>s.status==='completed'&&s.session_type!=='baseline'

export function MeasurementStrip({result}){
  return <div className="review-metrics" aria-label="Key behavioral measurements">
    {fields.map(f=>{
      const m=measure(result,f), available=valid(m), comp=result?.coaching?.comparisons?.[f.mode+'.'+f.key]
      const change=available&&comp?formatChange(comp.difference,f.unit):null
      return <article key={f.key} className="metric review-metric">
        <div className="review-metric-label"><span className="ui-icon"><StudioIcon name={f.icon}/></span><span>{f.label}</span></div>
        <b>{available?format(m.value,f.unit):'Unavailable'}</b>
        <div className="review-metric-detail">{available?(change===null?<span>{m.valid_windows}/{m.total_windows} valid windows</span>:<><span className="metric-delta">{change}</span><span> vs. baseline</span></>):'Not enough usable data'}</div>
      </article>
    })}
  </div>
}

function TrendPreview({sessions,latest,open,go,modeName}){
  const same=sessions.filter(s=>completed(s)&&s.session_type===latest?.session_type).slice().sort((a,b)=>new Date(a.created_at)-new Date(b.created_at)).slice(-12)
  const candidate=moreFields.map(f=>({f,points:same.filter(s=>valid(measure(s.result,f))).map(s=>({s,m:measure(s.result,f)}))}))
  const chosen=candidate.find(x=>x.points.length>=2)||candidate.find(x=>x.points.length)
  const points=chosen?.points.slice(-6)||[], f=chosen?.f
  const max=points.length?Math.max(0.01,...points.map(p=>Math.abs(p.m.value))):1
  return <section className="panel dash-trend">
    <div className="dash-card-head"><div><h2>Recent progress</h2><p className="fine">{latest?modeName(latest.session_type):'Your practice history'}</p></div><button className="text-action" onClick={()=>go('history')}>View history <StudioIcon name="arrow" size={14}/></button></div>
    {points.length?<><div className="trend-heading"><span>{f.label}</span><strong>{format(points.at(-1).m.value,f.unit)}</strong></div>
      <div className="dash-bars" aria-label={f.label+' measurements over recent completed answers'}>
        {points.map(({s,m},i)=><button onClick={()=>open(s.id)} className={'dash-bar '+(i===points.length-1?'latest':'')} key={s.id} aria-label={shortDate(s.created_at)+': '+format(m.value,f.unit)+' — review answer'}>
          <span className="bar-figure">{f.unit==='WPM'?Math.round(m.value):f.unit==='ratio'?Math.round(m.value*100)+'%':Number(m.value).toFixed(1).replace(/\.0$/,'')}</span>
          <span className="dash-bar-track"><i style={{height:Math.max(2,Math.abs(m.value)/max*100)+'%'}}/></span><small>{shortDate(s.created_at)}</small>
        </button>)}
      </div><p className="fine">{points.length===1?'Record another comparable answer to begin tracking your trend.':'Measured values, not a confidence score. Select a bar to review the answer.'}</p></>:<div className="dashboard-empty"><span className="ui-icon"><StudioIcon name="history" size={23}/></span><p>Complete a practice answer with usable measurements to see your progress here.</p></div>}
  </section>
}

export default function Dashboard({user,interviewerGender,goal,baseline,sessions,go,open,selectMode,modes,modeName,sessionList}){
  const profile=interviewerProfile(interviewerGender)
  const useful=sessions.filter(completed).slice().sort((a,b)=>new Date(b.created_at)-new Date(a.created_at))
  const latest=useful[0]
  const [detail,setDetail]=useState(null),[loadState,setLoadState]=useState('')
  useEffect(()=>{
    let alive=true
    setDetail(null)
    if(!latest?.id){setLoadState('');return}
    setLoadState('loading')
    api('sessions/'+latest.id).then(value=>{if(alive){setDetail(value);setLoadState('ready')}}).catch(()=>{if(alive)setLoadState('unavailable')})
    return()=>{alive=false}
  },[latest?.id])
  const coaching=detail?.result?.coaching
  const tips=coaching?.practice_tips||coaching?.observations||[]
  const priority=tips[0]
  const name=user.full_name?.trim().split(/\s+/)[0]||'there'
  return <div className="dashboard-content">
    <section className="welcome-card dashboard-hero">
      <div className="hero-copy"><p className="welcome-greeting">Welcome back, {name}</p><h2>Build confidence, one answer at a time.</h2>
        <p className="hero-description">Practice an interview, rehearse your viva or get clear, personalized feedback on your delivery.</p>
        <div className="hero-actions"><button className="primary" onClick={()=>go('session')}>Start practice →</button>{latest&&<button className="secondary" onClick={()=>open(latest.id)}>Review latest answer</button>}</div>
      </div>
      <div className="hero-portrait"><img src={profile.portrait} alt={profile.alt}/><span className="hero-portrait-label"><span/>Your AI practice interviewer</span></div>
    </section>
    <div className="dashboard-stats">
      <article className="metric dash-stat"><span className="ui-icon"><StudioIcon name="check"/></span><div><span>Completed answers</span><b>{useful.length}</b><small>In your saved session history</small></div></article>
      <article className="metric dash-stat"><span className="ui-icon"><StudioIcon name="baseline"/></span><div><span>Personal baseline</span><b>{baseline?'Ready':'Not set'}</b><button className="text-action" onClick={()=>go('baseline')}>{baseline?'Review baseline':'Set up baseline'}</button></div></article>
      <article className="metric dash-stat"><span className="ui-icon"><StudioIcon name="interview"/></span><div><span>Practice focus</span><b>{goal==='public'?'Public speaking':modeName(goal)||'Interview'}</b><small>{latest?'Last answer '+shortDate(latest.created_at):'Choose a practice mode'}</small></div></article>
    </div>
    <div className="dashboard-insights">
      <section className="panel dash-priority">
        <div className="dash-card-head"><div><h2>Your next practice goal</h2><p className="fine">{latest?'From your latest completed answer':'Start with a first recording'}</p></div><span className="ui-icon"><StudioIcon name="baseline"/></span></div>
        {priority?<div className="dash-goal"><h3>{priority.title||priority.label||'Review your delivery'}</h3><p>{priority.recommendation||priority.simple_observation}</p>
          {priority.exercise&&<div className="dash-exercise"><StudioIcon name="clock" size={17}/><span>{priority.exercise}{priority.duration_s?' · '+priority.duration_s+' sec':''}</span></div>}
          <p className="fine">{priority.basis==='reviewed_threshold'?'Reviewed session-level coaching cutoff.':priority.basis==='personal_baseline'?'Compared to your personal baseline; an illustrative practice suggestion.':'Illustrative practice suggestion, not a validated cutoff.'}</p>
          <button className="secondary" onClick={()=>open(latest.id)}>Review goal & exercise <StudioIcon name="arrow" size={17}/></button>
        </div>:<div className="dashboard-empty"><p>{!latest?'Your first review will help you choose a practical improvement goal.':loadState==='loading'?'Loading your latest review…':loadState==='unavailable'?'The detailed review is unavailable right now.': 'No specific behavior was flagged in the usable measurements. Review your answer or keep practicing naturally.'}</p>
          <button className="secondary" onClick={()=>latest?open(latest.id):go('session')}>{latest?'Review latest report':'Begin practice'} <StudioIcon name="arrow" size={17}/></button></div>}
      </section>
      <TrendPreview sessions={sessions} latest={latest} open={open} go={go} modeName={modeName}/>
    </div>
    <section className="dash-section"><div className="dash-section-head"><h2>Choose a practice mode</h2></div><div className="mode-grid dashboard-modes">{Object.entries(modes).map(([k,v])=><button className="mode-card" key={k} onClick={()=>selectMode(k)}><span className="mode-icon"><StudioIcon name={k} size={24}/></span><div><b>{v.name}</b><p>{v.detail}</p></div><span className="mode-arrow"><StudioIcon name="arrow" size={17}/></span></button>)}</div></section>
    <section className="dash-section"><div className="dash-section-head"><h2>Recent sessions</h2><button className="text-action" onClick={()=>go('history')}>View all <StudioIcon name="arrow" size={15}/></button></div>{sessionList(sessions.slice(0,5))}</section>
  </div>
}
