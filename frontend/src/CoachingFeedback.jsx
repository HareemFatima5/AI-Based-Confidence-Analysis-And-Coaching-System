import {useEffect,useState} from 'react'
import StudioIcon from './StudioIcon'

const MODALITIES={audio:'Speech & voice',facial:'Gaze & head movement',posture:'Body posture'}
const number=v=>v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v):null
const pct=v=>number(v)===null?'Not available':(Number(v)*100).toFixed(1).replace(/\.0$/,'')+'%'
const seconds=v=>Math.floor(Math.max(0,v)/60)+':'+String(Math.floor(Math.max(0,v)%60)).padStart(2,'0')
const label=v=>String(v||'').replaceAll('_',' ')

function Exercise({tip}){
  const duration=Number(tip.duration_s)||30
  const [left,setLeft]=useState(duration),[running,setRunning]=useState(false)
  useEffect(()=>{
    if(!running)return
    const start=Date.now(),remaining=left
    const timer=setInterval(()=>{
      const next=Math.max(0,remaining-Math.floor((Date.now()-start)/1000))
      setLeft(next)
      if(!next)setRunning(false)
    },200)
    return ()=>clearInterval(timer)
  },[running])
  const reset=()=>{setRunning(false);setLeft(duration)}
  return <div className="exercise-box">
    <div className="exercise-head"><div><small className="exercise-kicker"><StudioIcon name="clock" size={16}/>Try this exercise</small><h4>{tip.exercise_steps?.length?(tip.exercise||'Practice one improvement'):'Practice one improvement'}</h4></div>{tip.exercise_steps?.length>0&&<span className="exercise-duration">{duration} sec</span>}</div>
    {tip.exercise_steps?.length>0?<ol>{tip.exercise_steps.map((step,i)=><li key={i}>{step}</li>)}</ol>:tip.exercise&&<p>{tip.exercise}</p>}
    {tip.target&&<div className="exercise-target"><b>Your next target</b><p>{tip.target}</p></div>}
    {tip.exercise_steps?.length>0&&<div className="exercise-timer"><div className="timer-track"><i style={{width:`${(duration-left)/duration*100}%`}}/></div><b aria-label="Exercise time remaining">{seconds(left)}</b><button className="secondary" onClick={()=>{if(left===0){setLeft(duration);setRunning(true)}else setRunning(!running)}}>{running?'Pause exercise':left===0?'Repeat exercise':left===duration?'Start exercise':'Resume exercise'}</button>{(left!==duration||running)&&<button className="text-action" onClick={reset}>Reset</button>}</div>}
    {left===0&&<p className="exercise-complete" role="status">Practice time complete. Record a new answer when you are ready to compare.</p>}
  </div>
}

function TipCard({tip,first,onReview}){
  return <article className="coaching-tip">
    <div className="coaching-tip-top"><span className="coaching-mode">{MODALITIES[tip.mode]||'Communication'}</span>{first&&<span className="focus-tag"><StudioIcon name="baseline" size={15}/> Priority goal</span>}</div>
    <h3>{tip.title||tip.label||'Review this behavior'}</h3>
    <p className="plain-finding">{tip.simple_observation||tip.observation}</p>
    <p className="plain-action"><b>What to do:</b> {tip.recommendation}</p>
    {tip.why&&<p className="plain-why">{tip.why}</p>}
    {tip.moments?.length>0&&<div className="review-chips"><span>Review:</span>{tip.moments.map((moment,i)=><button key={i} className="secondary" onClick={()=>onReview({...tip,...moment})} aria-label={`Review ${tip.title} at ${seconds(moment.start_s)}`}>{seconds(moment.start_s)}–{seconds(moment.end_s)} <span aria-hidden="true">Play</span></button>)}</div>}
    {first?<Exercise tip={tip}/>:<details className="exercise-collapsible"><summary>Try the exercise{tip.duration_s?` · ${tip.duration_s} sec`:''}</summary><Exercise tip={tip}/></details>}
    <details className="evidence-details"><summary>Why this was suggested</summary>
      <p>{tip.observation||'This is a suggestion based on the saved report.'}</p>
      {tip.basis&&<p className="fine">{tip.basis==='reviewed_threshold'?'Based on a manually approved session-level cutoff evaluated against independent behavioral annotations.':tip.basis==='personal_baseline'?'Compared with your saved practice baseline; this is not a validated improvement threshold.':'Based on an illustrative review trigger, not a validated population standard.'}{tip.valid_windows!=null?` Based on ${tip.valid_windows} of ${tip.total_windows} valid windows.`:''} This is not a confidence score.</p>}
      {tip.validation&&<p className="fine">Evaluated on {tip.validation.test_groups} held-out participants. Precision {Math.round(tip.validation.precision*100)}%; balanced accuracy {Math.round(tip.validation.balanced_accuracy*100)}%. Limited to a comparable practice context.</p>}
    </details>
  </article>
}

export function CoachingOverview({coaching,metrics,onReview,onPractice}){
  const tips=coaching.practice_tips||coaching.observations||[]
  const quality=coaching.quality||Object.fromEntries(Object.entries(metrics?.modalities||{}).map(([mode,values])=>[mode,{available:Object.values(values).some(m=>m.value!==null&&m.value!==undefined)}]))
  const [showAll,setShowAll]=useState(false)
  const unavailable=Object.entries(quality).filter(([,q])=>!q.available).map(([m])=>MODALITIES[m]||m)
  const available=Object.values(quality).some(q=>q.available)
  return <section className="panel coaching-overview">
    <div className="section-heading"><h2>Next practice goal</h2><span className="tag">{coaching.baseline_available?'Personalized review':'Practice review'}</span></div>
    {coaching.threshold_mode==='reviewed'&&coaching.reviewed_rule_count===0?<p className="coaching-quality">No approved behavior-specific thresholds are available for this context. Measurements remain available below.</p>:coaching.threshold_mode!=='reviewed'&&<p className="coaching-evidence-note"><StudioIcon name="review" size={16}/> Coaching suggestions use measured behavior and illustrative review rules; they are not scientifically validated confidence cutoffs.</p>}
    <p className="coaching-intro">{tips.length?'Start with one improvement at a time. Review a moment, try the exercise, then record another answer.':available?'No clear coaching trigger was found in the usable measurements. Keep practicing naturally and review your recording.':'There is not enough reliable recording data to suggest a specific behavior change.'}</p>
    {tips.length>0&&<div className="coaching-tip-list">{tips.slice(0,showAll?tips.length:3).map((t,i)=><TipCard key={`${t.mode}.${t.key}.${t.direction||''}`} tip={t} first={i===0} onReview={onReview}/>)}</div>}
    {tips.length>3&&<button className="secondary coaching-more" onClick={()=>setShowAll(!showAll)}>{showAll?'Show first 3 goals':`Show ${tips.length-3} more practice goals`}</button>}
    {unavailable.length>0&&<p className="coaching-quality">Not enough usable information for: {unavailable.join(', ')}. No improvement claims are made for those measurements.</p>}
    {!coaching.baseline_available&&coaching.threshold_mode!=='reviewed'&&<p className="fine">A personal baseline makes comparisons more meaningful. Starter suggestions are illustrative review prompts, not fixed rules for everyone.</p>}
    {coaching.context_tip&&<div className="answer-tip"><b>Answer structure</b><p>{coaching.context_tip}</p></div>}
    <button className="primary coaching-practice" onClick={onPractice}>Practice another answer →</button>
  </section>
}

export function TechnicalContributions({result}){
  const importance=result.feature_importance||{},contrib=result.model_contributions||{},factors=result.factor_groups||{},audio=result.audio||{}
  const modes=['facial','posture','audio']
  return <section className="panel technical-contributions"><h3>Feature contributions and model details</h3>
    <p className="muted">Model weights show how streams are combined. Feature rankings show which measurements the trained models rely on globally, not which behavior caused your individual prediction. They do not determine your coaching exercises.</p>
    <div className="contribution-grid">{modes.map(mode=>{
      const c=contrib[mode],ranking=importance[mode]||(mode==='audio'?audio.feature_importance:[])||[],scores=c?.scores||(mode==='audio'&&audio.level_scores?{Low:audio.level_scores.Low,Medium:audio.level_scores.Neutral,High:audio.level_scores.Confident}:null)
      return <article key={mode} className="contribution-card"><h4>{mode==='facial'?'Facial model':mode==='posture'?'Posture model':'Audio model'}</h4>
        <p className="fine">{c?'Included in experimental fusion':mode==='audio'&&audio.status?label(audio.status):'Not included in fusion'}</p>
        <div className="contribution-weight"><span>Fusion weight</span><b>{c?pct(c.weight):'Not included'}</b></div>
        {scores&&<div className="model-score-row">{['Low','Medium','High'].map(k=><div key={k}><small>{k}</small><b>{pct(scores[k])}</b></div>)}</div>}
        {ranking.length>0?<><h5>Global feature importance</h5>{ranking.map((f,i)=><div className="feature-rank" key={`${f.feature}-${i}`}><div><span>{label(f.feature)}</span><b>{pct(f.importance)}</b></div><div className="feature-bar"><i style={{width:`${Math.min(100,Math.max(0,(number(f.importance)||0)*100))}%`}}/></div></div>)}</>:factors[mode]?.length>0?<><h5>Feature groups</h5><ul>{factors[mode].map((f,i)=><li key={i}>{label(f)}</li>)}</ul></>:<p className="fine">No feature ranking is available for this recording.</p>}
        {mode==='audio'&&number(audio.prediction)!==null&&<p className="fine">Experimental audio rating: {Number(audio.prediction).toFixed(2)} / 3</p>}
      </article>
    })}</div>
    <p className="fine">{result.feature_importance_scope||'Global feature importance is not a per-recording causal explanation.'} {result.fusion_method||''} {result.note||''}</p>
  </section>
}
