import {useState,useEffect,useRef,useCallback} from 'react'
import useInterviewerSpeech from './useInterviewerSpeech'
import { interviewerProfile } from './interviewerProfiles'
import StudioIcon from './StudioIcon'

const SUPPORTED='.mp4,.mov,.webm,.avi,.m4v,.wav,.mp3,.m4a,.aac,.flac,.ogg,.wma'
const clock=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')

/** One interview room. Preview remains local; only an explicitly consented
 * answer clip is sent after recording ends, never the interviewer audio. */
export default function InterviewCall({question,run,waiting,failed,onAnswer,onActive,onEnd,onRetry,voiceURI}){
  const gender=run.interviewerGender==='male'?'male':'female'
  const profile=interviewerProfile(gender)
  const voice=useInterviewerSpeech(gender)
  const [source,setSource]=useState(run.answerMode),[device,setDevice]=useState('idle')
  const [capture,setCapture]=useState('idle'),[elapsed,setElapsed]=useState(0),[error,setError]=useState('')
  const [saved,setSaved]=useState(null)
  const preview=useRef(null),stream=useRef(null),recorder=useRef(null),started=useRef(0)
  const active=useRef(false),mounted=useRef(false),discard=useRef(false),questionStarted=useRef(null)
  const attempt=useRef(0),raf=useRef(null),audioContext=useRef(null),callback=useRef(onAnswer)
  callback.current=onAnswer
  const progressTimer=useRef(null)
  const release=useCallback(()=>{
    stream.current?.getTracks().forEach(t=>t.stop());stream.current=null
    if(preview.current)preview.current.srcObject=null
  },[])
  const stopMonitor=useCallback(()=>{
    cancelAnimationFrame(raf.current);raf.current=null
    clearInterval(progressTimer.current);progressTimer.current=null
    audioContext.current?.close().catch(()=>{});audioContext.current=null
  },[])
  useEffect(()=>{
    mounted.current=true
    return ()=>{mounted.current=false;discard.current=true;attempt.current++;stopMonitor();if(recorder.current?.state==='recording')recorder.current.stop();release()}
  },[release,stopMonitor])
  useEffect(()=>{
    if(source!=='live'){release();setDevice('idle');return}
    const id=++attempt.current
    setDevice('joining');setError('')
    if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){setDevice('unavailable');setError('Camera recording is unavailable. Choose an audio or video file.');return}
    navigator.mediaDevices.getUserMedia({video:true,audio:{echoCancellation:true,noiseSuppression:true}}).then(media=>{
      if(!mounted.current||id!==attempt.current){media.getTracks().forEach(t=>t.stop());return}
      stream.current=media;media.getAudioTracks().forEach(t=>t.enabled=false)
      if(preview.current)preview.current.srcObject=media
      setDevice('ready')
    }).catch(()=>{if(mounted.current&&id===attempt.current){setDevice('unavailable');setError('Camera or microphone permission was denied. Choose a recording instead.')}})
    return ()=>{attempt.current++;release()}
  },[source,release])
  const finish=(force=false)=>{
    const r=recorder.current
    if(!active.current||r?.state!=='recording')return
    if(!force&&Date.now()-started.current<10000){setError('Record at least 10 seconds, then finish your answer.');return}
    active.current=false;setCapture('finishing');stopMonitor();r.stop()
  }
  const start=()=>{
    if(!stream.current||active.current||waiting||capture==='finishing')return
    voice.stop();setError('');setSaved(null);discard.current=false
    const media=stream.current
    media.getAudioTracks().forEach(t=>t.enabled=true)
    try{
      const mime=['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm','video/mp4'].find(x=>MediaRecorder.isTypeSupported(x))
      const r=new MediaRecorder(media,mime?{mimeType:mime}:{})
      const chunks=[];recorder.current=r
      r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
      r.onstop=()=>{
        media.getAudioTracks().forEach(t=>t.enabled=false);stopMonitor();active.current=false
        if(!mounted.current)return
        if(discard.current){setCapture('idle');return}
        const blob=new Blob(chunks,{type:r.mimeType||'video/webm'})
        if(!blob.size){setError('No answer was captured. Try again.');setCapture('idle');return}
        const file=new File([blob],'answer-'+Date.now()+(blob.type.includes('mp4')?'.mp4':'.webm'),{type:blob.type})
        setSaved(file);setCapture('idle');callback.current(file)
      }
      r.onerror=()=>{discard.current=true;active.current=false;stopMonitor();media.getAudioTracks().forEach(t=>t.enabled=false);setCapture('idle');setError('Recording failed. Try again or upload a file.')}
      active.current=true;started.current=Date.now();setElapsed(0);r.start(1000);setCapture('recording')
      progressTimer.current=setInterval(()=>{const duration=(Date.now()-started.current)/1000;setElapsed(duration);if(duration>=180)finish(true)},250)
      // Optional silence detection requires prior audible speech, 10 seconds
      // recording time and four seconds of quiet. Manual finish always exists.
      if(run.autoSilence&&(window.AudioContext||window.webkitAudioContext)){
        try{
          const ctx=new (window.AudioContext||window.webkitAudioContext)();audioContext.current=ctx
          const analyser=ctx.createAnalyser();analyser.fftSize=1024;ctx.createMediaStreamSource(media).connect(analyser)
          const samples=new Float32Array(analyser.fftSize);let heard=false,lastSound=Date.now()
          const check=()=>{if(!active.current)return;analyser.getFloatTimeDomainData(samples)
            const rms=Math.sqrt(samples.reduce((a,x)=>a+x*x,0)/samples.length)
            if(rms>0.018){heard=true;lastSound=Date.now()}
            if(heard&&Date.now()-started.current>=10000&&Date.now()-lastSound>=4000){finish(true);return}
            raf.current=requestAnimationFrame(check)}
          ctx.resume().then(()=>{if(active.current)check()}).catch(()=>{})
        }catch{/* Browser cannot monitor silence; manual finish remains available. */}
      }
    }catch(e){active.current=false;stopMonitor();media.getAudioTracks().forEach(t=>t.enabled=false);setCapture('idle');setError('Unable to record. Try again or choose a file.')}
  }
  const startRef=useRef(start);startRef.current=start
  useEffect(()=>{
    if(!question||waiting||questionStarted.current===question.id||source==='live'&&['idle','joining'].includes(device))return
    questionStarted.current=question.id
    setSaved(null);setError(device==='unavailable'?'Camera or microphone unavailable. Choose a recording instead.':'');setElapsed(0)
    if(run.autoSpeak)voice.speak(question.text,()=>{if(source==='live'&&device==='ready')startRef.current()},voiceURI)
    // Fallback when automatic speech is disabled/unavailable: button starts capture.
  },[question?.id,waiting,source,device,run.autoSpeak])
  useEffect(()=>{onActive(capture==='recording'||capture==='finishing');return ()=>onActive(false)},[capture,onActive])
  const chooseSource=next=>{if(next===source)return;voice.stop();setError('');setSource(next)}
  const replay=()=>{if(!waiting&&!active.current)voice.speak(question.text,()=>{if(source==='live'&&device==='ready')startRef.current()},voiceURI)}
  const selectFile=e=>{const file=e.target.files?.[0];e.target.value='';if(!file||waiting||active.current)return;voice.stop();setSaved(file);callback.current(file)}
  const cancelRecording=()=>{discard.current=true;active.current=false;stopMonitor();if(recorder.current?.state==='recording')recorder.current.stop();setCapture('finishing')}
  const listening=capture==='recording', pending=waiting||capture==='finishing'
  const status=waiting?'Analyzing your answer…':listening?'Listening to your answer':voice.active?'Asking question…':device==='joining'?'Joining interview…':'Ready for your answer'
  const phase=waiting||capture==='finishing'?'review':voice.active||device==='joining'?'question':'answer'
  return <section className="call-room">
    <div className="call-room-head"><div><span className="call-indicator"/><div className="call-room-title"><b>ConfiCoach interview</b><span className="call-topic">{run.topic||'Guided practice'}</span></div></div><button className="secondary danger end-call" onClick={onEnd}>End call</button></div>
    <div className="call-phases" aria-label="Interview stage">{[['question','Question','review'],['answer','Your answer','general'],['review','Analysis','history']].map(([key,label,icon])=><span key={key} className={phase===key?'current-phase':''} aria-current={phase===key?'step':undefined}><StudioIcon name={icon} size={16}/>{label}</span>)}</div>
    <div className={`call-video ${source==='live'?'live-layout':''} ${voice.active?'speaking':''}`}>
      <div className="call-interviewer"><img src={profile.portrait} alt={profile.alt}/>{source==='live'&&<div className="call-interviewer-label">AI interviewer</div>}</div>
      <div className="call-name"><div className={`voice-wave ${voice.active?'active':''}`} aria-hidden="true"><i/><i/><i/><i/><i/></div>{source!=='live'&&<b>AI interviewer</b>}<span role="status">{status}</span></div>
      <div className="call-self"><video ref={preview} autoPlay muted playsInline aria-label="Your live camera preview"/><div className="call-self-label">{source==='live'&&device==='ready'?'You · '+(listening?'REC '+clock(elapsed):'Mic muted'):source==='upload'?'Recorded answer':'Your camera'}</div>{(source!=='live'||device!=='ready')&&<div className="call-self-empty">{source==='upload'?'Upload mode':'Camera off'}</div>}</div>
      {waiting&&<div className="call-processing"><i/>Processing your answer</div>}
      <div className="call-caption"><small>{run.followUp?'Follow-up question':'Current question'}</small><h2>{question.text}</h2></div>
    </div>
    <div className="call-controls">
      {listening?<><button className="primary" onClick={()=>finish()}><StudioIcon name="check" size={17}/> Finish answer</button><button className="secondary" onClick={cancelRecording}>Discard answer</button><span className="call-time">{clock(elapsed)} / 3:00</span></>:<><button className="secondary" disabled={pending||voice.active} onClick={replay}>Replay question</button>
        {voice.active&&<button className="secondary" onClick={()=>voice.stop()}>Skip voice</button>}
        {source==='live'&&<button className="primary" disabled={pending||voice.active||device!=='ready'} onClick={start}><StudioIcon name="general" size={17}/> Start answer</button>}
        <button className="secondary" disabled={pending} onClick={()=>chooseSource(source==='live'?'upload':'live')}>{source==='live'?'Use recorded answer':'Use live camera'}</button>
        {source==='upload'&&<label className={`call-upload ${pending?'disabled':''}`}>Choose video or audio<input aria-label="Choose video or audio" type="file" accept={SUPPORTED} disabled={pending} onChange={selectFile}/></label>}
      </>}
    </div>
    {voice.message&&<p className="fine" role="status">{voice.message}</p>}
    {error&&<p className="error-text" role="alert">{error}</p>}
    {failed&&<div className="status-note" role="alert">{failed}<button className="secondary" disabled={!saved||pending} onClick={()=>saved&&onRetry(saved)}>Retry answer</button></div>}
    <p className="fine">{source==='live'?'Camera preview stays local. Microphone records only during your answer. Finish sends the answer for analysis.':'Choose a single video or audio answer; it will upload and analyze automatically.'}{run.autoSilence&&source==='live'?' Optional silence detection can finish your answer after a long pause.':''}</p>
  </section>
}
