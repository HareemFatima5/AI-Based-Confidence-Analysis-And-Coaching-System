"""Verify both themes, browser preference, and auth layouts with a mocked API."""
import os
import threading
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
server = ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root/'frontend/dist')))
threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),headless=True,args=['--no-sandbox'])
    page = browser.new_page(viewport={'width':1440,'height':900})
    errors=[]
    page.on('pageerror',lambda err: errors.append(str(err)))
    page.route('**/api/me',lambda route: route.fulfill(status=401,json={'detail':'Unauthorized'}))
    page.goto(f'http://127.0.0.1:{server.server_port}')
    page.get_by_role('button',name='Switch to dark mode').click()
    assert page.locator('html').get_attribute('data-theme')=='dark'
    assert page.locator('.phone').evaluate('(e)=>getComputedStyle(e).backgroundColor')=='rgb(21, 36, 56)'
    if os.getenv('SMOKE_SCREENSHOT_DIR'):
        page.wait_for_timeout(1300)
        page.screenshot(path=str(Path(os.environ['SMOKE_SCREENSHOT_DIR'])/'auth-dark.png'))
    page.reload()
    page.get_by_role('button',name='Switch to light mode').wait_for()
    page.set_viewport_size({'width':390,'height':844})
    page.get_by_role('button',name='Forgot Password?').click()
    page.get_by_text('Forgot your',exact=False).first.wait_for()
    assert page.locator('html').get_attribute('data-theme')=='dark'
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.get_by_role('button',name='Switch to light mode').click()
    assert page.locator('html').get_attribute('data-theme')=='light'
    page.reload()
    page.get_by_role('button',name='New here? Create an account').click()
    page.get_by_role('button',name='Switch to dark mode').click()
    assert page.locator('html').get_attribute('data-theme')=='dark'
    for width in (320,390,768):
        page.set_viewport_size({'width':width,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.get_by_role('button',name='Switch to light mode').is_visible()
    assert not errors,errors
    browser.close()
server.shutdown()
print('PASS: theme selection, refresh persistence, login/signup/forgot password and mobile sizing (mock API)')
