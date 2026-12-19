import {createContext,useContext,useLayoutEffect,useState} from 'react'

const KEY='conficoach.theme'
const ThemeContext=createContext(null)
function initialTheme(){
  try{return localStorage.getItem(KEY)==='dark'?'dark':'light'}catch{return 'light'}
}

export function ThemeProvider({children}){
  const [theme,setTheme]=useState(initialTheme)
  useLayoutEffect(()=>{
    document.documentElement.dataset.theme=theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content',theme==='dark'?'#0b1524':'#5cbff8')
    try{localStorage.setItem(KEY,theme)}catch{/* Storage may be disabled; current selection still works. */}
  },[theme])
  return <ThemeContext.Provider value={{theme,setTheme}}>{children}</ThemeContext.Provider>
}

export function ThemeToggle({className=''}){
  const {theme,setTheme}=useContext(ThemeContext)
  const dark=theme==='dark'
  return <button type="button" className={`theme-toggle ${className}`} aria-label={dark?'Switch to light mode':'Switch to dark mode'} title={dark?'Switch to light mode':'Switch to dark mode'} onClick={()=>setTheme(dark?'light':'dark')}>
    <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {dark?<><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></>:<path d="M20.9 13.35A9 9 0 0 1 10.65 3.1 9 9 0 1 0 20.9 13.35Z"/>}
    </svg>
    <span>{dark?'Light mode':'Dark mode'}</span>
  </button>
}
