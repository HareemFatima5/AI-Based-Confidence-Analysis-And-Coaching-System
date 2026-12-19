import { useEffect, useRef, useState } from 'react'
import { api, upload } from './api'
import Brand from './Brand.jsx'
import Dashboard, { MeasurementStrip } from './Dashboard.jsx'
import ConfidenceOutlook from './ConfidenceOutlook.jsx'
import StudioIcon from './StudioIcon.jsx'
import { ThemeToggle } from './Theme.jsx'
import InterviewCall from './InterviewCall.jsx'
import { CoachingOverview, TechnicalContributions } from './CoachingFeedback.jsx'
import useInterviewerSpeech from './useInterviewerSpeech'
import { INTERVIEWERS, interviewerProfile } from './interviewerProfiles'
import './workspace.css'
import './polish.css'

const MODES = {
  interview: { name: 'Mock interview', detail: 'Practice common or data science interview questions.' },
  viva: { name: 'Viva practice', detail: 'Explain your project, methodology and limitations.' },
  presentation: { name: 'Presentation practice', detail: 'Rehearse your opening, evidence and conclusion.' },
  general: { name: 'Free practice', detail: 'Record or upload your own speaking task.' },
}
const NAV = [['dashboard','Overview'],['session','Practice studio'],['baseline','Personal baseline'],['history','History & progress'],['settings','Settings']]
const modeName = m => MODES[m]?.name || (m === 'baseline' ? 'Baseline recording' : m)
const clock = n => { const s = Math.max(0, Math.floor(n || 0)); return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}` }
const number = v => v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null
const fmt = (v, unit) => {
  const n = number(v)
  if (n === null) return 'Unavailable'
  return unit === 'ratio' ? `${(n*100).toFixed(0)}%` : `${n.toFixed(unit === 'WPM' ? 0 : 2)} ${unit || ''}`.trim()
}
const delta = (v, unit) => {
  const n = number(v)
  if (n === null) return '—'
  const x = unit === 'ratio' ? n*100 : n
  return `${x>0?'+':''}${x.toFixed(unit === 'WPM' || unit === 'ratio' ? 0 : 2)} ${unit === 'ratio' ? 'pp' : unit}`
}
const percent = v => number(v) === null ? '—' : `${Math.round(Number(v)*100)}%`

function Recorder({ onReady, minSeconds=10, onActive, blocked=false, autoStartToken=null, onConsumeAutoStart }) {
  const preview = useRef(null), stream = useRef(null), recorder = useRef(null), chunks = useRef([])
  const started = useRef(0), accumulated = useRef(0), discard = useRef(false), mounted = useRef(true), starting=useRef(false), consumedAuto=useRef(null)
  const [status,setStatus] = useState('idle'), [time,setTime] = useState(0), [error,setError] = useState('')
  const [url,setUrl] = useState('')
  const active = status === 'recording' || status === 'paused'
  const release = () => { stream.current?.getTracks().forEach(t=>t.stop()); stream.current=null; if(preview.current) preview.current.srcObject=null }
  useEffect(() => { mounted.current=true; return () => { mounted.current=false; discard.current=true; if(recorder.current && recorder.current.state !== 'inactive') recorder.current.stop(); release() } },[])
  useEffect(() => { if (!active) return; const tick=()=>setTime(accumulated.current+(status==='recording'?Date.now()-started.current:0)); tick(); const id=setInterval(tick,200);return()=>clearInterval(id) },[status,active])
  useEffect(() => { onActive?.(active || status==='starting'); return ()=>onActive?.(false) },[active,status,onActive])
  useEffect(() => () => { if(url) URL.revokeObjectURL(url) },[url])
  const start = async () => {
    if(blocked||starting.current||active||status==='finishing')return
    starting.current=true
    setError('');setUrl('');onReady(null);setStatus('starting')
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw Error('Recording is unavailable in this browser. Use localhost/HTTPS or upload a video.')
      if (window.speechSynthesis) window.speechSynthesis.cancel()
      const media=await navigator.mediaDevices.getUserMedia({video:true,audio:true})
      if(!mounted.current){media.getTracks().forEach(t=>t.stop());return}
      stream.current=media;preview.current.srcObject=media
      const mime=['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm','video/mp4'].find(x=>MediaRecorder.isTypeSupported(x))
      const r=new MediaRecorder(media,mime?{mimeType:mime}:{})
      recorder.current=r;chunks.current=[];discard.current=false
      r.ondataavailable=e=>{if(e.data.size)chunks.current.push(e.data)}
      r.onstop=()=>{
        release();if(!mounted.current)return
        if(discard.current){setStatus('idle');return}
        const blob=new Blob(chunks.current,{type:r.mimeType||'video/webm'})
        if(!blob.size){setError('No video was recorded. Please try again.');setStatus('idle');return}
        const ext=blob.type.includes('mp4')?'mp4':'webm'
        const file=new File([blob],`answer-${Date.now()}.${ext}`,{type:blob.type})
        setUrl(URL.createObjectURL(blob));onReady(file);setStatus('ready')
      }
      accumulated.current=0;started.current=Date.now();setTime(0);r.start(1000);setStatus('recording')
    } catch(e){release();if(mounted.current){setError(e.message||'Camera or microphone unavailable. Upload a recording instead.');setStatus('idle')}}
    finally{starting.current=false}
  }
  useEffect(()=>{
    if(autoStartToken&&!blocked&&status==='idle'&&consumedAuto.current!==autoStartToken){
      consumedAuto.current=autoStartToken
      onConsumeAutoStart?.()
      start()
    }
    // Only a successful voice completion can issue an auto-start token.
  },[autoStartToken,blocked,status])
  const stop=()=>{
    const elapsed=accumulated.current+(status==='recording'?Date.now()-started.current:0)
    if(elapsed<minSeconds*1000){setError(`Record at least ${minSeconds} seconds for the analysis window.`);return}
    if(recorder.current?.state!=='inactive'){setError('');discard.current=false;recorder.current.stop();setStatus('finishing')}
  }
  const pause=()=>{if(status==='recording'){accumulated.current+=Date.now()-started.current;recorder.current.pause();setStatus('paused')}else{started.current=Date.now();recorder.current.resume();setStatus('recording')}}
  const reset=()=>{discard.current=true;if(recorder.current&&recorder.current.state!=='inactive')recorder.current.stop();release();setUrl('');onReady(null);setStatus('idle');setError('')}
  return <div className="studio-recorder">
    <div className="camera-stage">
      {url ? <video controls src={url} playsInline/> : <video ref={preview} autoPlay muted playsInline/>}
      {status==='idle'&&<div className="camera-empty"><span className="camera-symbol">●</span><b>Your camera</b><small>{blocked?'Listen to the interviewer first.':'Start your camera when ready.'}</small></div>}
      {active&&<span className="recording-chip"><i/>{status==='paused'?'Paused':'REC'} {clock(time/1000)}</span>}
    </div>
    <div className="actions">
      {active ? <><button className="primary" onClick={stop}>Finish answer</button><button className="secondary" onClick={pause}>{status==='paused'?'Resume':'Pause'}</button><button className="secondary danger" onClick={reset}>Discard</button></> :
        <button className="primary" disabled={blocked||status==='starting'||status==='finishing'} onClick={start}>{status==='ready'?'Record again':status==='starting'?'Opening camera…':status==='finishing'?'Preparing recording…':blocked?'Listen first':'Start recording'}</button>}
      {status==='ready'&&<button className="secondary" onClick={reset}>Remove recording</button>}
    </div>
    {error&&<p className="error-text" role="alert">{error}</p>}
    <p className="fine">Record at least {minSeconds} seconds. Video stays in this browser until you submit.</p>
  </div>
}

function SessionList({items,open}){
  if(!items.length)return <div className="empty">No recordings here yet.</div>
  return <div className="session-list">{items.map(s=><button className="session-item" key={s.id} onClick={()=>open(s.id)}>
    <span className="session-icon"><StudioIcon name={s.session_type==='baseline'?'baseline':s.session_type==='general'?'general':s.session_type} size={19}/></span>
    <span className="session-meta"><b>{s.question_text || modeName(s.session_type)}</b><small>{new Date(s.created_at).toLocaleString()}{s.practice_run_id?' · Guided answer':''}</small></span>
    <span className={`status ${s.status}`}>{s.status==='completed'?'Reviewed':s.status}</span><span>›</span>
  </button>)}</div>
}
function Metrics({metrics}){
  const mods=metrics?.modalities||{}
  return <div className="metric-groups">{Object.entries(mods).map(([mode,values])=><section key={mode} className="panel">
    <div className="section-heading"><h3>{mode==='audio'?'Speech':mode==='facial'?'Facial behavior':'Posture'}</h3><span className="tag">Measured</span></div>
    <div className="metric-grid">{Object.entries(values).map(([k,m])=><div className="measure" key={k}><small>{m.label}</small><strong>{fmt(m.value,m.unit)}</strong><small>{m.valid_windows}/{m.total_windows} valid windows</small></div>)}</div>
  </section>)}</div>
}
function BaselineComparison({coaching}){
  const values=Object.values(coaching?.comparisons||{})
  return <section className="panel"><div className="section-heading"><h2>Personal baseline</h2><span className="tag">{values.length?'Compared':'No comparison'}</span></div>
    {values.length?<><p className="muted">Differences from your saved speaking behavior, not scores of confidence.</p><div className="compare-table"><div className="compare-head"><span>Metric</span><span>Baseline</span><span>This answer</span><span>Change</span></div>{values.map(v=><div key={`${v.mode}.${v.key}`}><span>{v.label}</span><span>{fmt(v.baseline,v.unit)}</span><span>{fmt(v.current,v.unit)}</span><strong>{delta(v.difference,v.unit)}</strong></div>)}</div></>:<p className="muted">Record a usable personal baseline to unlock comparisons. Measurements with insufficient coverage are excluded.</p>}</section>
}

function Report({item,go,next,run,onFollowUp}){
  const media=useRef(null), audioMedia=useRef(null), coachingRef=useRef(null), reviewRef=useRef(null), technicalRef=useRef(null)
  const [event,setEvent]=useState(null)
  if(!item) return <section className="panel"><h2>Loading report…</h2></section>
  if(item.status!=='completed')return <section className="panel processing">
    <h2>{item.status==='failed'?'Analysis could not finish':'Analyzing your answer'}</h2>
    <p>{item.error||'Extracting speech, gaze and posture measurements. This report refreshes automatically.'}</p>
    {item.status!=='failed'&&<div className="processing-bar"><i/></div>}
    {item.status==='failed'&&<button className="secondary" onClick={()=>go('session')}>Return to practice</button>}
  </section>
  const r=item.result||{}, c=r.coaching||{}, events=c.events||[], scores=r.prediction_scores||{}, audio=r.audio||{}
  const content=r.content_feedback, transcript=r.transcript, followUp=content?.follow_up_question
  function seek(e){setEvent(e);const el=e.timeline==='separate_audio'||item.media_kind==='audio'||r.media_kind==='audio'?audioMedia.current:media.current;if(el){el.scrollIntoView({behavior:'smooth',block:'center'});try{el.currentTime=e.start_s;el.play().catch(()=>{})}catch{/* Recording may still be loading. */}}}
  const scrollTo=(ref,expand=false)=>{const el=ref.current;if(el){if(expand)el.open=true;el.scrollIntoView({behavior:'smooth',block:'start'})}}
  return <div className="session-report">
    <div className="report-top report-heading"><div><span className="report-kind">{modeName(item.session_type)} · {item.media_kind==='audio'||r.media_kind==='audio'?'Audio answer':'Video answer'}</span><h2>{item.question_text||modeName(item.session_type)}</h2><p className="muted">Review observed communication behavior and select a goal for your next answer.</p></div>
      {next&&<div className="actions">
        {followUp&&onFollowUp&&!run.followUp&&<button className="primary" onClick={()=>onFollowUp(followUp)}>Ask follow-up →</button>}
        <button className={followUp&&onFollowUp&&!run.followUp?'secondary':'primary'} onClick={next}>{run.index+1<run.questions.length?(run.adaptive?'Next planned question →':'Next question →'):'Finish practice →'}</button>
      </div>}
      {!next&&<button className="secondary" onClick={()=>go('history')}>Back to history</button>}
    </div>
    {item.session_type!=='baseline'&&<ConfidenceOutlook result={r}/>}
    <MeasurementStrip result={r}/>
    <nav className="report-jumps" aria-label="Review sections">
      <button className="text-action" onClick={()=>scrollTo(coachingRef)}><StudioIcon name="baseline" size={17}/> Coaching goals</button>
      <button className="text-action" onClick={()=>scrollTo(reviewRef)}><StudioIcon name="session" size={17}/> Recording & timeline</button>
      <button className="text-action" onClick={()=>scrollTo(technicalRef,true)}><StudioIcon name="review" size={17}/> Model details</button>
    </nav>
    {r.analysis_warning&&<div className="status-note" role="status">{r.analysis_warning}</div>}
    <div className="report-coaching" ref={coachingRef}><CoachingOverview coaching={c} metrics={r.behavioral_metrics} onReview={seek} onPractice={()=>go('session')}/></div>
    {r.interview&&<section className="panel answer-coaching">
      <div className="section-heading"><h2>Answer content & follow-up</h2><span className="tag">{r.interview.model}</span></div>
      <p className="muted">{r.interview.topic} · {r.interview.difficulty} · Local LLM suggestions, separate from behavioral measurements.</p>
      {content?.status==='ok'?<><div className="content-grid"><div><b>What worked</b><p>{content.strength}</p></div><div><b>What to improve</b><p>{content.improvement}</p></div></div>
      {followUp&&<div className="follow-up-card"><b>Suggested follow-up</b><h3>{followUp.text}</h3><p className="muted">Based on your transcript: “{followUp.evidence}”</p>
      {onFollowUp&&!run.followUp&&<button className="primary" onClick={()=>onFollowUp(followUp)}>Practice this follow-up</button>}</div>}
      {content.follow_up_note&&<p className="fine">{content.follow_up_note}</p>}
      <p className="fine">{content.scope}</p></>:<p className="muted">{content?.reason||'Content coaching is not available for this answer.'}</p>}
      <details><summary>View automatic answer transcript</summary>
        <p className="fine">Speech recognition can make mistakes. {transcript?.truncated?'Only the first part of this recording is available for content coaching.':''}</p>
        <p className="transcript-copy">{transcript?.text||transcript?.reason||'Transcript unavailable.'}</p>
      </details>
    </section>}
    <div className="coaching-review review-evidence-grid" ref={reviewRef}>
      <section className="panel media-panel"><h2>Review your recording</h2>{item.media_kind==='audio'||r.media_kind==='audio'?<audio ref={audioMedia} controls preload="metadata" src={`/api/sessions/${item.id}/media`}/>:<video ref={media} controls preload="metadata" src={`/api/sessions/${item.id}/media`}/>}
        {r.audio_aligned===false&&<div><p className="muted">Separate audio uses its own timeline.</p><audio ref={audioMedia} controls preload="metadata" src={`/api/sessions/${item.id}/media?kind=audio`}/></div>}
        {event&&<div className="event-detail"><b>{clock(event.start_s)}–{clock(event.end_s)} · {event.title||event.label}</b><p>{event.simple_observation||event.observation}</p><p>{event.recommendation}</p></div>}
      </section>
    <section className="panel timeline-panel"><div className="section-heading"><h2>Feedback timeline</h2><span className="tag">{events.length} review moments</span></div>
      {events.length?<div className="event-list">{events.map((e,i)=><button key={i} className={"event"+(event?.start_s===e.start_s&&event?.key===e.key?" active-event":"")} aria-pressed={event?.start_s===e.start_s&&event?.key===e.key} onClick={()=>seek(e)}><span className="event-time">{clock(e.start_s)}–{clock(e.end_s)}</span><span><b>{e.title||e.label}</b><small>{e.simple_observation||e.observation}</small></span><span className="tag">{e.timeline==='separate_audio'?'Audio only':e.mode}</span></button>)}</div>:<p className="muted">There are no qualifying review moments in the usable measurements.</p>}
    </section>
    </div>
    <details className="panel technical-report" ref={technicalRef}><summary><b>Technical measurements & feature contributions</b><span className="fine">Expand for model and measurement data</span></summary>
    <Metrics metrics={r.behavioral_metrics}/>
    <BaselineComparison coaching={c}/>
    <TechnicalContributions result={r}/>
    <section className="panel"><h3>Experimental confidence model output</h3>
      <p className="muted">The current fusion is unvalidated. Its winning-class score is not the person's confidence level or a calibrated probability.</p>
      <div className="metric-grid">{['Low','Medium','High'].map(k=><div className="measure" key={k}><small>{k} class score</small><strong>{percent(scores[k])}</strong></div>)}</div>
      <p className="fine">Predicted class: {r.final_level||'Withheld / unavailable'}. Audio assessment: {audio.status||'Unavailable'}. {audio.reason||''}</p>
      {audio.warnings?.length>0&&<details><summary>Extraction notes</summary><ul>{audio.warnings.slice(0,7).map((w,i)=><li key={i}>{w}</li>)}</ul></details>}
    </section></details>
    <p className="fine">{c.method} {c.limitations} Session summaries are medians of valid overlapping windows, not total word or filler counts.</p>
  </div>
}

function Progress({sessions,open}){
  const [mode,setMode]=useState('interview'), [metric,setMetric]=useState('audio.speech_rate_wpm')
  const items=sessions.filter(s=>s.session_type===mode&&s.status==='completed')
  const [mod,key]=metric.split('.')
  const points=items.slice().reverse().map(s=>({session:s,m:s.result?.behavioral_metrics?.modalities?.[mod]?.[key]})).filter(p=>number(p.m?.value)!==null).slice(-12)
  const max=Math.max(1,...points.map(p=>Math.abs(p.m.value))), unit=points[0]?.m?.unit
  return <>
    <section className="panel"><div className="section-heading"><h2>Behavioral trends</h2><span className="tag">Same practice type</span></div>
      <div className="filters"><label>Practice type<select value={mode} onChange={e=>setMode(e.target.value)}>{Object.entries(MODES).map(([k,v])=><option value={k} key={k}>{v.name}</option>)}</select></label>
        <label>Measurement<select value={metric} onChange={e=>setMetric(e.target.value)}>
          <option value="audio.speech_rate_wpm">Speaking pace</option><option value="audio.fillers_per_min">Detected filler rate</option><option value="audio.pause_mean_s">Average pause</option><option value="facial.eye_contact_ratio">Camera-facing gaze proxy</option><option value="posture.shoulder_tilt_deg">Shoulder tilt</option>
        </select></label></div>
      {points.length?<><div className="progress-plot">{points.map(({session,m},i)=><button key={session.id} onClick={()=>open(session.id)}><b>{fmt(m.value,unit)}</b><span className="bar-track"><i style={{height:`${Math.max(3, Math.abs(m.value)/max*100)}%`}}/></span><small>{i+1}</small></button>)}</div><p className="fine">Click a result to review that session. Bars represent observed values, not confidence or guaranteed improvement.</p></>:<p className="muted">Complete a session with this measurement to see your trend.</p>}
    </section>
    <h2 className="history-title">All sessions</h2><SessionList items={sessions} open={open}/>
  </>
}

export default function Workspace({user,onOut}){
  const [page,setPage]=useState('dashboard'), [sessions,setSessions]=useState([]),[baseline,setBaseline]=useState(null)
  const [current,setCurrent]=useState(null),[report,setReport]=useState(null),[file,setFile]=useState(null),[audioFile,setAudioFile]=useState(null)
  const [mode,setMode]=useState(MODES[user.practice_goal]?user.practice_goal:user.practice_goal==='public'?'general':'interview'),[track,setTrack]=useState('general'),[count,setCount]=useState(3)
  const [adaptive,setAdaptive]=useState(false),[topic,setTopic]=useState(''),[difficulty,setDifficulty]=useState('intermediate'),[adaptiveConsent,setAdaptiveConsent]=useState(false),[llm,setLlm]=useState(null)
  const [autoSpeak,setAutoSpeak]=useState(true),[answerMode,setAnswerMode]=useState('live'),[autoSilence,setAutoSilence]=useState(false),[callConsent,setCallConsent]=useState(false)
  const [interviewerGender,setInterviewerGender]=useState('female')
  const profile=interviewerProfile(interviewerGender)
  const voice=useInterviewerSpeech(interviewerGender)
  const chooseInterviewer=gender=>{if(gender===interviewerGender)return;voice.stop();voice.setSelected('');setInterviewerGender(gender)}
  const [callPending,setCallPending]=useState(null),[callError,setCallError]=useState('')
  const callGeneration=useRef(0),callSubmitting=useRef(false)
  const [run,setRun]=useState(null),[consent,setConsent]=useState(false),[recording,setRecording]=useState(false),[busy,setBusy]=useState(false),[msg,setMsg]=useState('')
  const [goal,setGoal]=useState(user.practice_goal||'interview'),[pw,setPw]=useState(''),[recKey,setRecKey]=useState(0)
  const refresh=async()=>{try{setSessions((await api('sessions')).items||[]);setBaseline(await api('baseline'))}catch(e){setMsg(e.message)}}
  useEffect(()=>{refresh();api('practice/interviewer').then(setLlm).catch(()=>setLlm({enabled:false}))},[])
  useEffect(()=>{window.scrollTo(0,0)},[page,run?.index])
  useEffect(()=>{
    if(!current||!(page==='report'||page==='guided'&&callPending===current))return
    let alive=true, timer
    async function poll(){try{const x=await api(`sessions/${current}`);if(!alive)return;setMsg(prev=>prev.startsWith('Connection interrupted')?'':prev);setReport(x);if(['queued','processing'].includes(x.status))timer=setTimeout(poll,2200);else refresh()}catch(e){if(alive){setMsg('Connection interrupted while checking analysis. Retrying…');timer=setTimeout(poll,3000)}}}
    poll();return()=>{alive=false;clearTimeout(timer)}
  },[current,page,callPending])
  const resetMedia=()=>{voice.stop();setFile(null);setAudioFile(null);setConsent(false);setRecording(false);setRecKey(x=>x+1);setMsg('')}
  const go=p=>{if(recording&&!window.confirm('Discard this unsaved recording?'))return;callGeneration.current++;callSubmitting.current=false;setCallPending(null);setCallError('');setBusy(false);setCallConsent(false);resetMedia();setRun(null);setPage(p)}
  const selectMode=m=>{setMode(m);setTrack('general');setAdaptiveConsent(false);setCallConsent(false);setRun(null);resetMedia();setPage('session')}
  const openReport=id=>{setRun(null);setReport(null);setCurrent(id);setPage('report')}
  const beginRun=async()=>{
    if(!callConsent)return
    const generation=callGeneration.current
    setBusy(true);setMsg('')
    try{
      if(adaptive){
        if(!llm?.enabled)throw Error('The local interviewer is not enabled. Configure Ollama and restart the backend.')
        if(topic.trim().length<3||!adaptiveConsent)throw Error('Enter a topic and confirm local transcription consent.')
        const plan=await api('practice/runs',{mode,topic:topic.trim(),difficulty,count,consent:adaptiveConsent})
        if(generation!==callGeneration.current)return
        if(!plan.items?.length)throw Error('No topic questions were generated.')
        setRun({id:plan.id,questions:plan.items,index:0,answers:[],adaptive:true,topic:plan.topic,model:plan.model,followUp:null,autoSpeak,answerMode,autoSilence,interviewerGender,voiceURI:voice.selected})
      }else{
        const bank=(await api(`practice/questions?mode=${encodeURIComponent(mode)}&track=${encodeURIComponent(track)}`)).items
        if(generation!==callGeneration.current)return
        const qs=bank.slice(0,count);if(!qs.length)throw Error('No questions available.')
        setRun({id:crypto.randomUUID(),questions:qs,index:0,answers:[],adaptive:false,followUp:null,autoSpeak,answerMode,autoSilence,interviewerGender,voiceURI:voice.selected})
      }
      setBusy(false);callGeneration.current++;setCallPending(null);setCallError('');setReport(null);resetMedia();setPage('guided')
    }catch(e){if(generation===callGeneration.current)setMsg(e.message)}finally{if(generation===callGeneration.current)setBusy(false)}
  }
  const question=run?.followUp||run?.questions[run.index]
  const submitCall=async answer=>{
    if(!run||!question||!answer||callSubmitting.current||callPending)return
    const generation=callGeneration.current
    callSubmitting.current=true;setBusy(true);setCallError('')
    try{
      const x=await upload('sessions/analyze',answer,{session_type:mode,consent:'true',practice_run_id:run.id,question_id:question.id})
      if(generation!==callGeneration.current)return
      setCurrent(x.id);setReport(x);setCallPending(x.id)
    }catch(e){if(generation===callGeneration.current)setCallError(e.message||'Upload failed. Retry the same answer.')}
    finally{if(generation===callGeneration.current){callSubmitting.current=false;setBusy(false)}}
  }
  useEffect(()=>{
    if(page!=='guided'||!callPending||report?.id!==callPending||!run)return
    if(report.status==='failed'){setCallPending(null);setCallError(report.error||'Analysis failed. Retry the answer.');return}
    if(report.status!=='completed')return
    const followUp=report.result?.content_feedback?.follow_up_question
    setRun(prev=>{
      if(!prev)return prev
      const answers=[...prev.answers,report.id]
      if(prev.adaptive&&!prev.followUp&&followUp?.id)return {...prev,answers,followUp}
      if(prev.index+1<prev.questions.length)return {...prev,answers,index:prev.index+1,followUp:null}
      return {...prev,answers,finished:true}
    })
    setCallPending(null);setCallError('');setReport(null);refresh()
  },[page,callPending,report?.id,report?.status])
  useEffect(()=>{if(page==='guided'&&run?.finished)setPage('done')},[page,run?.finished])
  const endCall=()=>{
    if(recording&&!window.confirm('End the interview and discard the unfinished answer?'))return
    if((busy||callPending)&&!window.confirm('End the call? An answer already submitted may still appear in your history.'))return
    callGeneration.current++;callSubmitting.current=false;setCallPending(null);setCallError('');setBusy(false);setPage('done')
  }
  const submit=async kind=>{
    if(!file||!consent){setMsg('Choose a recording and confirm consent first.');return}
    if(recording||busy)return
    setBusy(true);setMsg('');voice.stop()
    const guided=page==='guided'&&run
    try{
      const fields={session_type:kind,consent:'true',...(audioFile?{audio_file:audioFile}:{}),...(guided?{practice_run_id:run.id,question_id:question.id}:{})}
      const x=await upload('sessions/analyze',file,fields);setCurrent(x.id);setReport(x);setPage('report');resetMedia()
      if(guided)setRun(prev=>({...prev,answers:[...prev.answers,x.id]}))
    }catch(e){setMsg(e.message)}finally{setBusy(false)}
  }
  const saveGoal=async()=>{try{await api('account/goal',{practice_goal:goal});setMsg('Practice goal saved.')}catch(e){setMsg(e.message)}}
  const changePassword=async e=>{e.preventDefault();try{await api('password',{password:pw});setPw('');setMsg('Password updated.')}catch(e){setMsg(e.message)}}
  const deleteAccount=async()=>{if(!window.confirm('Delete your account and stored recordings?'))return;try{await api('account/delete',{});await onOut()}catch(e){setMsg(e.message)}}
  const mediaForm=(kind,guided=false)=><section className="panel"><div className="section-heading"><h2>{guided?'Record your answer':'Record or upload'}</h2><span className="tag">Private practice</span></div>
      <Recorder key={recKey} onReady={setFile} minSeconds={kind==='baseline'?30:10} onActive={setRecording}
        />
      {!recording&&<><label className="upload-label">Or upload video or audio<input type="file" accept=".mp4,.mov,.webm,.avi,.m4v,.wav,.mp3,.m4a,.aac,.flac,.ogg,.wma" onChange={e=>{voice.stop();setRecKey(x=>x+1);setFile(e.target.files?.[0]||null);if(/\.(wav|mp3|m4a|aac|flac|ogg|wma)$/i.test(e.target.files?.[0]?.name||''))setAudioFile(null)}}/></label>
      {file&&<p className="file-picked">{file.name} · {(file.size/1024/1024).toFixed(1)} MB <button className="text-action" onClick={()=>{setFile(null);setRecKey(x=>x+1)}}>Remove</button></p>}
      {!guided&&!/\.(wav|mp3|m4a|aac|flac|ogg|wma)$/i.test(file?.name||'')&&<label className="upload-label">Optional separate audio<input type="file" accept="audio/*,.wav,.mp3,.m4a,.aac,.flac,.ogg,.wma" onChange={e=>setAudioFile(e.target.files?.[0]||null)}/></label>}
      {audioFile&&<p className="file-picked">{audioFile.name} · separate timeline <button className="text-action" onClick={()=>setAudioFile(null)}>Remove</button></p>}
      <label className="consent"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>I consent to upload, store and analyze this recording for my practice report.{guided&&run?.adaptive?' The transcript and local LLM content feedback will also be saved.':''}</label>
      <button className="primary" disabled={busy||recording||!file||!consent} onClick={()=>submit(kind)}>{busy?'Uploading…':kind==='baseline'?'Save and analyze baseline':'Analyze answer →'}</button></>}
    </section>
  return <div className="app-shell">
    <aside className="sidebar"><div className="side-brand"><Brand/></div><nav aria-label="Workspace navigation">{NAV.map(([k,v])=><button key={k} className={`side-link ${page===k||(k==='session'&&['guided','report','done'].includes(page))?'active':''}`} aria-current={page===k||(k==='session'&&['guided','report','done'].includes(page))?'page':undefined} onClick={()=>go(k)}><StudioIcon name={k} size={18}/><span>{v}</span></button>)}</nav><div className="side-bottom"><div className="user-mini"><span className="av">{user.full_name?.[0]?.toUpperCase()}</span><div><b>{user.full_name}</b><small>{user.email}</small></div></div><button className="side-link" onClick={onOut}><StudioIcon name="logout" size={18}/>Log out</button></div></aside>
    <main className="app-main"><header className="app-header"><div><h1>{({dashboard:'Overview',session:'Practice studio',guided:modeName(mode),report:'Session review',baseline:'Personal baseline',history:'History & progress',settings:'Settings',done:'Practice complete'})[page]}</h1></div><ThemeToggle/></header>
      {msg&&<div className="status-note" role="status">{msg}<button className="text-action" onClick={()=>setMsg('')}>Dismiss</button></div>}
      {page==='dashboard'&&<Dashboard user={user} interviewerGender={interviewerGender} goal={goal} baseline={baseline} sessions={sessions} go={go} open={openReport} selectMode={selectMode} modes={MODES} modeName={modeName} sessionList={items=><SessionList items={items} open={openReport}/>}/>}
      {page==='session'&&<><div className="mode-tabs">{Object.entries(MODES).map(([k,v])=><button className={mode===k?'selected':''} key={k} onClick={()=>{if(!recording)selectMode(k)}}>{v.name}</button>)}</div>
        {mode==='general'?mediaForm('general'):<section className="panel setup"><h2>Set up your {mode==='interview'?'interview':mode==='viva'?'viva':'presentation'} session</h2><p className="muted">Choose your questions and how you want to answer. The interviewer will guide you through the session automatically.</p>
          <div className="setup-columns"><div className="setup-question-fields"><h3>Questions & topic</h3><label className="field-label">Interviewer type<select value={adaptive?'adaptive':'curated'} onChange={e=>{setAdaptive(e.target.value==='adaptive');setAdaptiveConsent(false)}}><option value="curated">Curated practice questions</option><option value="adaptive">Adaptive AI interviewer · custom topic</option></select></label>
          {adaptive?<div className="adaptive-setup">
            <label className="field-label">Topic to prepare<input value={topic} onChange={e=>setTopic(e.target.value)} maxLength={180} placeholder="e.g. Machine learning, SQL joins, FYP defense"/></label>
            <label className="field-label">Difficulty<select value={difficulty} onChange={e=>setDifficulty(e.target.value)}><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></select></label>
            <p className="fine">Model: {llm?.model||'Ollama configured model'}. Questions are high-yield practice suggestions, not verified exam predictions.</p>
            {!llm?.enabled&&<p role="status" className="status-note">Local interviewer is disabled. Enable INTERVIEW_LLM_ENABLED in the backend .env after installing Ollama.</p>}
            <label className="consent"><input type="checkbox" checked={adaptiveConsent} onChange={e=>setAdaptiveConsent(e.target.checked)}/>I consent to local speech transcription and storage of my transcript and AI content feedback.</label>
          </div>:mode==='interview'&&<label className="field-label">Question set<select value={track} onChange={e=>setTrack(e.target.value)}><option value="general">General & behavioral</option><option value="data-science">Data science & technical</option></select></label>}
          <label className="field-label">Number of questions<select value={count} onChange={e=>setCount(Number(e.target.value))}><option value={3}>3 questions</option><option value={5}>Up to 5 questions</option></select></label></div>
          <div className="voice-options">
            <h3>Interviewer & answer mode</h3>
            <fieldset className="interviewer-choice"><legend>Choose your interviewer</legend><div className="interviewer-options">{Object.entries(INTERVIEWERS).map(([gender,person])=><label className={'interviewer-option '+(interviewerGender===gender?'chosen':'')} key={gender}><img src={person.portrait} alt="" /><span><input type="radio" name="interviewer-gender" value={gender} checked={interviewerGender===gender} onChange={()=>chooseInterviewer(gender)}/>{person.label} interviewer</span></label>)}</div></fieldset>
            <label className="field-label">Answer mode<select value={answerMode} onChange={e=>{setAnswerMode(e.target.value);setCallConsent(false)}}><option value="live">Live camera and microphone</option><option value="upload">Upload an audio or video answer</option></select></label>
            <label className="consent"><input type="checkbox" checked={autoSpeak} onChange={e=>setAutoSpeak(e.target.checked)}/>{profile.label} interviewer speaks each question automatically</label>
            {autoSpeak&&<><label className="field-label">{profile.label} interviewer voice<select value={voice.selected} onChange={e=>voice.setSelected(e.target.value)}><option value="">Auto-select recognized English {interviewerGender} voice</option>{voice.voices.map(v=><option key={v.voiceURI} value={v.voiceURI}>{v.name}{v.localService?' (local)':''}</option>)}</select></label><button type="button" className="secondary" disabled={voice.active} onClick={()=>voice.speak('Hello, welcome to your ConfiCoach interview.')}>Preview {interviewerGender} voice</button>{voice.message&&<p className="fine" role="status">{voice.message}</p>}{!voice.voices.length&&<p className="fine">No recognized English {interviewerGender} voice detected. Install an English {interviewerGender} voice such as {profile.exampleVoice}, or use on-screen questions.</p>}</>}
            {answerMode==='live'&&<label className="consent"><input type="checkbox" checked={autoSilence} onChange={e=>setAutoSilence(e.target.checked)}/>Automatically finish after a long silence (optional). I can always finish manually.</label>}
            <label className="consent"><input type="checkbox" checked={callConsent} onChange={e=>setCallConsent(e.target.checked)}/>I consent to automatically upload, store and analyze each answer when I finish recording or select a file. In live mode, camera and microphone access is required. The next question will follow automatically.</label>
          </div></div>
          <div className="setup-info"><b>{baseline?'Personal baseline ready':'Baseline optional'}</b><p>{baseline?'Your answers will be compared with your latest usable saved baseline.':'You can practice now, or record a baseline first for personalized comparisons.'}</p>{!baseline&&<button className="text-action" onClick={()=>go('baseline')}>Set up baseline</button>}</div>
          <button className="primary" disabled={busy||!callConsent||(adaptive&&(!llm?.enabled||topic.trim().length<3||!adaptiveConsent))} onClick={beginRun}>{busy?'Preparing questions…':adaptive?'Generate topic questions →':'Begin guided practice →'}</button></section>}</>}
      {page==='guided'&&question&&run&&!run.finished&&<><div className="run-progress"><span>Question {run.index+1} of {run.questions.length}{run.followUp?' · Follow-up':''}</span><div>{run.questions.map((q,i)=><i className={i<=run.index?'filled':''} key={q.id}/>)}</div></div>
        <InterviewCall question={question} run={run} voiceURI={run.voiceURI} waiting={busy||Boolean(callPending)} failed={callError} onAnswer={submitCall} onRetry={submitCall} onActive={setRecording} onEnd={endCall}/>
      </>}
      {page==='baseline'&&<><section className="panel"><h2>Record your natural speaking style</h2><p className="muted">Speak about a familiar topic, without trying to perform. Keep your face and upper body visible. Use the same camera and microphone for later practice.</p><p className="fine">Aim for at least 30–60 seconds; the baseline needs at least three valid windows for individual comparisons.</p>{baseline&&<button className="secondary" onClick={()=>openReport(baseline.id)}>View saved baseline</button>}</section>{mediaForm('baseline')}</>}
      {page==='report'&&<Report key={current} item={report} go={go} next={null} run={null}/>}
      {page==='done'&&run&&<section className="panel"><h2>{run.finished?'Session complete':'Interview ended'}</h2><p>You recorded {run.answers.length} answers. Review your feedback for each completed answer.</p><div className="session-list">{run.answers.map((id,i)=><button className="session-item" key={id} onClick={()=>openReport(id)}><span className="session-icon">▶</span><span className="session-meta"><b>Answer {i+1}</b><small>Review recording and coaching</small></span><span>›</span></button>)}</div><button className="primary" onClick={()=>go('history')}>Review history & progress →</button></section>}
      {page==='history'&&<Progress sessions={sessions} open={openReport}/>}
      {page==='settings'&&<><section className="panel"><h2>Practice preferences</h2><label className="field-label">Goal<select value={goal} onChange={e=>setGoal(e.target.value)}><option value="interview">Interview</option><option value="viva">Viva</option><option value="presentation">Presentation</option><option value="public">Public speaking</option></select></label><button className="secondary" onClick={saveGoal}>Save goal</button></section><form className="panel" onSubmit={changePassword}><h2>Change password</h2><label className="field-label">New password<input type="password" value={pw} minLength={10} required onChange={e=>setPw(e.target.value)}/></label><button className="secondary">Update password</button></form><section className="panel"><h2>Privacy</h2><p>Recordings are associated with your account. Delivery coaching uses measured features. Optional adaptive interviews use local Whisper transcription and a locally configured Ollama model for content feedback.</p><button className="secondary danger" onClick={deleteAccount}>Delete account and recordings</button></section><button className="secondary" onClick={onOut}>Log out</button></>}
    </main>
  </div>
}
