import StudioIcon from './StudioIcon'

// These are learner-facing aliases of the existing model classes, not
// new thresholds, predictions or an assessment of someone's inner confidence.
const OUTLOOK = {
  low:{title:'Building confidence', advice:'Small steps count. Pick one coaching goal and try it in your next answer.'},
  medium:{title:'Developing confidence', advice:'Keep practicing and use your next coaching goal to make your delivery clearer.'},
  high:{title:'Steady delivery', advice:'Build on what is working and continue practicing naturally.'},
}
export default function ConfidenceOutlook({result}){
  const label=typeof result?.final_level==='string'?result.final_level.trim().toLowerCase():''
  const outlook=result?.fusion_status==='unavailable'||result?.analysis_warning||!Object.hasOwn(OUTLOOK,label)?null:OUTLOOK[label]
  return <section className="confidence-outlook" aria-label="Confidence outlook">
    <span className="ui-icon"><StudioIcon name="baseline" size={25}/></span>
    <div className="confidence-outlook-copy">
      <h3>Confidence outlook</h3>
      <h2>{outlook?.title||'Estimate not available yet'}</h2>
      <p>{outlook?.advice||'No supported confidence class was returned. You can still review the available measurements and practice suggestions.'}</p>
      <p className="fine">{outlook?(result.fusion_validated===true?'Model estimate of observed delivery, not a measure of how you feel.':'Experimental model estimate of observed delivery, not a validated measure of how you feel.'):'Missing results are not interpreted as low confidence.'} {outlook&&'The original class and scores are in Model details.'}</p>
    </div>
  </section>
}
