/** Small monochrome navigation/control icons; no change to the Brand component. */
const paths={
  dashboard:<><rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/></>,
  session:<><rect x="3" y="5" width="13" height="14" rx="3"/><path d="m16 10 5-3v10l-5-3"/></>,
  baseline:<><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.4"/></>,
  history:<><path d="M3 3v18h18M7 15l4-5 4 3 5-7"/><path d="M16 6h4v4"/></>,
  settings:<><circle cx="12" cy="12" r="3"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M4.9 4.9 7 7m10 10 2.1 2.1M4.9 19.1 7 17M17 7l2.1-2.1"/><circle cx="12" cy="12" r="8"/></>,
  interview:<><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M8 7V5a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2M3 13h18m-10-1h2v3h-2z"/></>,
  viva:<><path d="m2 8 10-5 10 5-10 5L2 8Zm4 2v6c3 3 9 3 12 0v-6m4-2v8"/></>,
  presentation:<><rect x="3" y="3" width="18" height="12" rx="2"/><path d="M12 15v6m-5 0 5-6 5 6M7 11l3-3 3 2 4-4"/></>,
  general:<><rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v2a7 7 0 0 0 14 0v-2m-7 9v3m-4 0h8"/></>,
  check:<path d="m5 12 4 4L19 6"/>,
  clock:<><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
  arrow:<path d="M4 12h15m-6-6 6 6-6 6"/>,
  eye:<><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z"/><circle cx="12" cy="12" r="2.5"/></>,
  head:<><circle cx="12" cy="9" r="5"/><path d="M8 14v5m8-5v5M5 4 2 7l3 3m14-6 3 3-3 3"/></>,
  review:<><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8m-8 4h8m-8 4h5"/></>,
  logout:<><path d="M10 4H4v16h6m4-12 4 4-4 4m-6-4h13"/></>,
}
export default function StudioIcon({name,size=20,className=''}) {
  return <svg className={className} viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]||paths.review}</svg>
}
