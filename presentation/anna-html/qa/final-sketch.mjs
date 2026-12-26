import {chromium} from '/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs';
const root='/Users/matejpekar/Documents/RationAI/rakathon/presentation/anna-html/';
const b=await chromium.launch();const p=await b.newPage({viewport:{width:1600,height:900},reducedMotion:'reduce'});const errors=[];p.on('pageerror',e=>errors.push(e.message));
await p.goto('file://'+root+'index.html#7.1');await p.waitForTimeout(200);
await p.locator('#controls').evaluate(e=>e.style.display='none');await p.screenshot({path:root+'qa/sketch-final.png'});
await p.pdf({path:root+'anna-pitch-backup.pdf',printBackground:true,preferCSSPageSize:true});
const fit=await p.evaluate(()=>[...document.querySelectorAll('.slide')].map(s=>({id:s.id,overflow:s.scrollWidth>1600||s.scrollHeight>900})));
console.log(JSON.stringify({errors,fit},null,2));await b.close();
