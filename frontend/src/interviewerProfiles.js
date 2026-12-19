import femalePortrait from './assets/interviewer.png'
import malePortrait from './assets/interviewer-male.png'

export const INTERVIEWERS = {
  female: {label:'Female', portrait:femalePortrait, alt:'Female virtual ConfiCoach interviewer', exampleVoice:'Microsoft Zira'},
  male: {label:'Male', portrait:malePortrait, alt:'Male virtual ConfiCoach interviewer', exampleVoice:'Microsoft David'},
}
export const interviewerProfile = gender => INTERVIEWERS[gender] || INTERVIEWERS.female
