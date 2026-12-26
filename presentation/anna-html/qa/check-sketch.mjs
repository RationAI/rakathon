import { chromium } from '/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs';
const root='/Users/matejpekar/Documents/RationAI/rakathon/presentation/anna-html/';
const browser=await chromium.launch();
const page=await browser.newPage({viewport:{width:1600,height:900}});
const errors=[];page.on('pageerror',e=>errors.push(e.message));
await page.goto('file://'+root+'index.html');
for(const [s,t] of [[1,1],[2,0],[2,2],[3,0],[4,0],[4,1],[5,0],[5,1],[5,2],[6,1],[7,1]]){
 await page.evaluate(h=>location.hash=h,`#${s}.${t}`);await page.waitForTimeout(2900);
 await page.locator('#controls').evaluate(e=>e.style.visibility='hidden');
 await page.screenshot({path:root+`qa/sketch-${s}-${t}.png`});
}
await page.evaluate(()=>location.hash='#2.1');await page.waitForTimeout(8800);
if(await page.locator('#elapsed-days').textContent()!=='365')throw Error('Calendar did not reach one year');
await page.screenshot({path:root+'qa/sketch-calendar.png'});
await page.keyboard.press('ArrowRight');await page.waitForTimeout(800);
if(await page.evaluate(()=>getComputedStyle(document.querySelector('.diagnosis')).opacity)!=='1')throw Error('Diagnosis did not reveal');
await page.keyboard.press('Home');await page.keyboard.press('ArrowRight');
if(await page.evaluate(()=>location.hash)!=='#1.1')throw Error('Navigation failed');
await page.keyboard.press('n');if(!await page.locator('#notes').isVisible())throw Error('Notes failed');await page.keyboard.press('Escape');
await page.emulateMedia({reducedMotion:'reduce'});await page.evaluate(()=>location.hash='#2.1');await page.waitForTimeout(100);
if(await page.locator('#elapsed-days').textContent()!=='365')throw Error('Reduced motion failed');
await page.keyboard.press('End');await page.setViewportSize({width:1280,height:720});await page.waitForTimeout(150);
await page.screenshot({path:root+'qa/sketch-720p.png'});
await page.pdf({path:root+'anna-pitch-backup.pdf',printBackground:true,preferCSSPageSize:true});
console.log(JSON.stringify({errors,slides:await page.locator('.slide').count(),images:await page.locator('img').count(),words:await page.locator('#deck').innerText().then(t=>t.split(/\s+/).length)},null,2));
await browser.close();
