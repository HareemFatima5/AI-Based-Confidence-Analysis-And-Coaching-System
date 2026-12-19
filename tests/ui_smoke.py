from playwright.sync_api import sync_playwright
import sys, os, threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(ROOT/'frontend/dist')))
threading.Thread(target=server.serve_forever,daemon=True).start()
from modules.coaching.questions import questions
from modules.coaching.metrics import summarize
from modules.coaching.report import build_report

def row(i,rate):
 return {'w_start':i,'w_end':i+10,'audio_status':'no_prediction','audio_feature_speech_span_s':8,'audio_feature_word_count':20,'audio_feature_speech_rate_wpm':rate,'audio_feature_fillers_per_min':4,'audio_feature_pause_mean_s':.6,'facial_detection_rate':.95,'facial_feature_eye_contact_ratio':.80 if rate==140 else .30,'facial_feature_yaw_std_deg':3 if rate==140 else 18,'facial_feature_pitch_std_deg':2 if rate==140 else 12,'posture_detection_rate':.95,'posture_feature_shoulder_tilt_deg':4.0}
baseline=summarize([row(i,140) for i in (0,5,10)])
rows=[row(i,185) for i in (0,5,10)]
summary=summarize(rows)
coaching=build_report(summary,rows,baseline,context='interview')
answer_ids=[]
question_text=''
user={'id':1,'full_name':'Misbah Test','email':'test@example.invalid','practice_goal':'interview'}
submitted=[]
def handler(route):
 global question_text
 req=route.request;url=req.url.split('/api/')[1]
 if url=='me': data=user
 elif url=='baseline': data={'id':'baseline-test','status':'completed'}
 elif url=='sessions': data={'items':answer_ids}
 elif url.startswith('practice/questions'):
  data={'items':questions('interview','data-science')}
 elif url=='sessions/analyze':
  body=req.post_data_buffer.decode('utf8','replace')
  assert 'name="question_id"' in body
  assert any(q['id'] in body for q in questions('interview','data-science'))
  assert 'name="practice_run_id"' in body and 'name="consent"' in body
  q=next(q for q in questions('interview','data-science') if q['id'] in body)
  id=f'answer-{len(submitted)+1}'; submitted.append(q)
  answer_ids.append({'id':id,'status':'completed','session_type':'interview','question_text':q['text'],'created_at':'2026-12-19T12:00:00Z','practice_run_id':'test-run','result':{'behavioral_metrics':summary}})
  data={'id':id,'status':'queued'}
 elif url.startswith('sessions/') and '/media' not in url:
  a=next(a for a in answer_ids if a['id']==url.split('/')[1]);data={**a,'result':{'behavioral_metrics':summary,'coaching':coaching,'audio':{'status':'features_only','feature_importance':[{'feature':'f0_std_semitones','importance':.3}]},'model_contributions':{'facial':{'weight':.5,'scores':{'Low':.2,'Medium':.3,'High':.5}},'posture':{'weight':.5,'scores':{'Low':.2,'Medium':.4,'High':.4}}},'feature_importance':{'facial':[{'feature':'yaw_std_deg','importance':.42}], 'posture':[{'feature':'shoulder_slope','importance':.4}]},'audio_aligned':True,'prediction_scores':{'Low':.2,'Medium':.4,'High':.4},'final_level':'Medium'}}
  level=['Low','Medium','High'][int(a['id'].split('-')[-1])-1]
  data['result'].update(final_level=level, fusion_status='experimental', fusion_validated=False,
                        prediction_scores={k:(.6 if k==level else .2) for k in ('Low','Medium','High')})
 elif '/media' in url: return route.fulfill(status=404,body='')
 else: data={}
 route.fulfill(json=data)
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),headless=True,args=['--no-sandbox'])
 page=browser.new_page(viewport={'width':1440,'height':900});errors=[]
 page.on('pageerror',lambda e: errors.append(str(e)))
 page.route('**/api/**',handler)
 page.goto(f'http://127.0.0.1:{server.server_port}')
 assert page.locator('html').get_attribute('data-theme')=='light'
 page.get_by_role('button',name='Switch to dark mode').click()
 assert page.locator('html').get_attribute('data-theme')=='dark'
 assert page.locator('.app-shell').evaluate('(e)=>getComputedStyle(e).backgroundColor')=='rgb(11, 21, 36)'
 assert page.evaluate("localStorage.getItem('conficoach.theme')")=='dark'
 page.reload()
 page.get_by_role('button',name='Switch to light mode').wait_for()
 page.get_by_role('button',name='Start practice →').click()
 page.get_by_label('Question set').select_option('data-science')
 page.get_by_label('Answer mode').select_option('upload')
 page.get_by_label('Female interviewer speaks each question automatically').uncheck()
 page.get_by_text('I consent to automatically upload, store and analyze each answer',exact=False).click()
 page.get_by_role('button',name='Begin guided practice →').click()
 page.get_by_text('Question 1 of 3').wait_for()
 page.screenshot(path=str(Path(os.getenv('SMOKE_SCREENSHOT_DIR', '.'))/'confi-guided.png'),full_page=True) if os.getenv('SMOKE_SCREENSHOT_DIR') else None
 for i in range(3):
  page.get_by_label('Choose video or audio').set_input_files({'name':'answer.webm','mimeType':'video/webm','buffer':b'test mock'})
  if i<2:page.get_by_text(f'Question {i+2} of 3').wait_for()
 page.get_by_role('heading',name='Session complete').wait_for()
 page.get_by_role('button',name='Answer 1 Review recording and coaching').click()
 page.get_by_role('heading',name='Next practice goal').wait_for()
 page.get_by_role('heading',name='Building confidence').wait_for()
 assert not page.get_by_text('Predicted class: Low.',exact=False).is_visible()
 assert 'Experimental model estimate' in page.get_by_label('Confidence outlook').inner_text()
 page.get_by_role('heading',name='Reduce unnecessary side-to-side head movement').wait_for()
 page.get_by_role('heading',name='Return your gaze toward the camera').wait_for()
 page.get_by_text('Your next target').first.wait_for()
 page.get_by_role('button',name='Start exercise').first.click()
 page.get_by_role('button',name='Pause exercise').first.wait_for()
 page.get_by_role('button',name='Switch to light mode').click()
 assert page.locator('html').get_attribute('data-theme')=='light'
 page.get_by_role('button',name='Pause exercise').first.wait_for()
 page.wait_for_timeout(1100)
 assert page.get_by_label('Exercise time remaining').first.inner_text()!='0:30'
 page.get_by_role('button',name='Pause exercise').first.click()
 page.get_by_role('button',name='Reset').first.click()
 page.get_by_role('button',name='Review Reduce unnecessary side-to-side head movement at 0:00').click()
 page.locator('.event-detail').get_by_text('Reduce unnecessary side-to-side head movement',exact=False).wait_for()
 page.get_by_text('Technical measurements & feature contributions',exact=True).click()
 page.get_by_text('yaw std deg',exact=True).wait_for()
 page.get_by_text('42%',exact=True).wait_for()
 page.get_by_text('Predicted class: Low.',exact=False).wait_for()
 page.get_by_text('Fusion weight',exact=True).first.wait_for()
 page.get_by_role('button',name='Switch to dark mode').click()
 assert page.locator('html').get_attribute('data-theme')=='dark'
 page.get_by_text('yaw std deg',exact=True).wait_for()
 assert page.locator('.contribution-card').first.evaluate('(e)=>getComputedStyle(e).backgroundColor')=='rgb(28, 46, 68)'
 if os.getenv('SMOKE_SCREENSHOT_DIR'):page.screenshot(path=str(Path(os.getenv('SMOKE_SCREENSHOT_DIR'))/'coaching-dark-technical.png'),full_page=True)
 page.get_by_text('Technical measurements & feature contributions',exact=True).click()
 page.evaluate('window.scrollTo(0,0)')
 if os.getenv('SMOKE_SCREENSHOT_DIR'):page.screenshot(path=str(Path(os.getenv('SMOKE_SCREENSHOT_DIR'))/'coaching-report.png'),full_page=True)
 page.set_viewport_size({'width':390,'height':844})
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'coaching page horizontal overflow'
 page.set_viewport_size({'width':1440,'height':900})
 page.get_by_role('button',name='History & progress').click()
 page.get_by_role('heading',name='Behavioral trends').wait_for()
 assert len(submitted)==3 and not errors, errors
 page.set_viewport_size({'width':390,'height':844})
 page.screenshot(path=str(Path(os.getenv('SMOKE_SCREENSHOT_DIR', '.'))/'confi-mobile.png'),full_page=True) if os.getenv('SMOKE_SCREENSHOT_DIR') else None
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'horizontal overflow'
 page.get_by_role('button',name='Overview').click()
 page.get_by_role('heading',name='Your next practice goal').wait_for()
 page.get_by_role('button',name='Review goal & exercise').wait_for()
 page.get_by_text('Completed answers',exact=True).wait_for()
 assert page.locator('.dash-stat').first.locator('b').inner_text()=='3'
 assert page.locator('.dash-bar').count()==3
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'mobile dashboard horizontal overflow'
 page.get_by_role('button',name='Review latest answer').click()
 page.get_by_label('Key behavioral measurements').wait_for()
 assert page.locator('.review-metric').count()==3
 assert '185 WPM' in page.locator('.review-metric').first.inner_text()
 page.get_by_role('button',name='Model details').click()
 page.get_by_text('yaw std deg',exact=True).wait_for()
 page.set_viewport_size({'width':1440,'height':900})
 for i,alias,raw in [(1,'Developing confidence','Medium'),(2,'Steady delivery','High')]:
  page.get_by_role('button',name='History & progress').click()
  page.locator('.session-item').filter(has_text=answer_ids[i]['question_text']).click()
  page.get_by_role('heading',name=alias).wait_for()
  assert not page.get_by_text('Predicted class: '+raw+'.',exact=False).is_visible()
  page.get_by_role('button',name='Model details').click()
  page.get_by_text('Predicted class: '+raw+'.',exact=False).wait_for()
 assert not errors, errors
 print('PASS: dashboard, guided flow, head/gaze coaching, exercise timer, timestamp review, technical contributions, both themes and mobile layouts (mock API)')
 browser.close()
server.shutdown()
