import { useCallback, useEffect, useRef, useState } from 'react'

// Browsers do not expose a reliable gender property. Use only recognizable
// gender-specific English voice names; never fall back to an unknown voice.
const FEMALE_NAME=/(?:\bfemale\b|\b(?:zira|aria|jenny|sonia|samantha|victoria|karen|moira|tessa|serena|allison|ava|susan|hazel|salli|joanna|kendra|kimberly|ivy|emma|amy|ruth|libby|natasha|michelle)\b)/i
const MALE_NAME=/(?:\bmale\b|\b(?:david|mark|guy|ryan|christopher|eric|roger|steffan|andrew|brian|daniel|george|james|oliver|fred|tom|matthew|justin|joey|russell|geraint|arthur|liam|arjun|ravi|prabhat|thomas|edward|william|richard|adam)\b)/i
const english=voice=>voice?.lang?.toLowerCase().startsWith('en')
export function knownFemale(voice){return Boolean(english(voice)&&FEMALE_NAME.test(voice.name||'')&&!MALE_NAME.test(voice.name||''))}
export function knownMale(voice){return Boolean(english(voice)&&MALE_NAME.test(voice.name||'')&&!FEMALE_NAME.test(voice.name||''))}
const matching=(voices,gender)=>voices.filter(gender==='male'?knownMale:knownFemale).sort((a,b)=>Number(b.localService)-Number(a.localService))
export default function useInterviewerSpeech(gender='female'){
  const [status,setStatus]=useState('idle'),[message,setMessage]=useState('')
  const [allVoices,setVoices]=useState([]), [selected,setSelected]=useState('')
  const voices=matching(allVoices,gender)
  const token=useRef(0), utterance=useRef(null), timer=useRef(null)
  useEffect(()=>{
    const synth=window.speechSynthesis
    const refresh=()=>setVoices(synth?.getVoices?.()||[])
    refresh();synth?.addEventListener?.('voiceschanged',refresh)
    return ()=>synth?.removeEventListener?.('voiceschanged',refresh)
  },[])
  const clear=useCallback(()=>{
    token.current+=1;clearTimeout(timer.current);timer.current=null
    if(utterance.current){const u=utterance.current;utterance.current=null;u.onstart=null;u.onend=null;u.onerror=null;window.speechSynthesis?.cancel()}
  },[])
  const stop=useCallback(()=>{clear();setStatus('ready');setMessage('')},[clear])
  const speak=useCallback((text,onFinished,voiceURI=selected)=>{
    clear();setMessage('')
    const synth=window.speechSynthesis
    const matches=matching(synth?.getVoices?.()||[],gender)
    const chosen=matches.find(v=>v.voiceURI===voiceURI)||matches[0]
    if(!synth||!window.SpeechSynthesisUtterance||!chosen){
      setStatus('unavailable');setMessage(`No recognized English ${gender==='male'?'male':'female'} voice is installed. Add ${gender==='male'?'Microsoft David/Mark':'Microsoft Zira/Aria'} (Windows) or another matching voice, then replay. You can read the question instead.`);return
    }
    const id=token.current, u=new window.SpeechSynthesisUtterance(text)
    utterance.current=u;u.voice=chosen;u.lang=chosen.lang;u.rate=0.95;u.pitch=1
    const fail=()=>{if(token.current!==id)return;clear();setStatus('unavailable');setMessage('Voice could not play. Replay the question or read it on screen.')}
    u.onstart=()=>{if(token.current!==id)return;clearTimeout(timer.current);setStatus('speaking');timer.current=setTimeout(fail,90000)}
    u.onend=()=>{if(token.current!==id)return;clearTimeout(timer.current);timer.current=null;utterance.current=null;setStatus('ready');setMessage('');onFinished?.()}
    u.onerror=fail;setStatus('starting');timer.current=setTimeout(fail,6000)
    try{synth.speak(u)}catch{fail()}
  },[clear,selected,gender])
  useEffect(()=>clear,[clear])
  return {status,message,speak,stop,active:status==='starting'||status==='speaking',voices,selected,setSelected}
}
