import {chromium} from '/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs';
const b=await chromium.launch();const p=await b.newPage({viewport:{width:1600,height:900}});
await p.goto('file:///Users/matejpekar/Documents/RationAI/rakathon/presentation/anna-html/index.html#1.1');await p.waitForTimeout(1500);
console.log(await p.locator('#anna .sub').evaluate(e=>({class:e.className,opacity:getComputedStyle(e).opacity,rect:e.getBoundingClientRect().toJSON(),parent:getComputedStyle(e.parentElement).opacity,html:e.outerHTML})));
await p.screenshot({path:'/Users/matejpekar/Documents/RationAI/rakathon/presentation/anna-html/qa/anna-debug.png'});await b.close();
