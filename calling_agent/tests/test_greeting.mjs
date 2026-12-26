import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {LiveGreeting} from '../static/greeting.js';

test('default timers retain the browser Window receiver when scheduling and cancelling', () => {
  const source=readFileSync(new URL('../static/greeting.js',import.meta.url),'utf8').replace('export class LiveGreeting','class LiveGreeting');
  const result=runInNewContext(`
    'use strict';
    let callback, cleared=false, sent=0;
    globalThis.setTimeout=function(fn) {
      if(this!==globalThis) throw new TypeError('Illegal invocation');
      callback=fn; return 1;
    };
    globalThis.clearTimeout=function() {
      if(this!==globalThis) throw new TypeError('Illegal invocation');
      cleared=true;
    };
    ${source}
    const greeting=new LiveGreeting({send:()=>sent++});
    greeting.arm('Dobrý den.'); greeting.channelOpened(); greeting.sessionStarted();
    greeting.observe({type:'session.input_transcript.delta',delta:'Haló'});
    greeting.arm('Dobrý den.'); greeting.channelOpened(); greeting.sessionStarted();
    callback();
    ({cleared,sent});
  `);
  assert.equal(result.cleared,true);
  assert.equal(result.sent,1);
});

function fixture() {
  const sent = [], timers = new Map();
  let id = 0;
  const greeting = new LiveGreeting({
    send: event => sent.push(event),
    schedule: callback => {timers.set(++id, callback); return id;},
    unschedule: key => timers.delete(key)
  });
  return {greeting, sent, timers, tick: () => {const pending=[...timers.values()]; timers.clear(); for (const callback of pending) callback();}};
}

test('startup requests spoken content in the existing Live session without caller input', () => {
  const f=fixture();
  f.greeting.arm('Dobrý den, tady Klára.');
  f.greeting.channelOpened(); f.tick();
  assert.equal(f.sent.length,0);
  f.greeting.observe({type:'session.started'}); f.tick();
  assert.equal(f.sent.length,1);
  assert.equal(f.greeting.delayMs,0);
  assert.equal(f.sent[0].type,'session.commentary.append');
  assert.equal(f.sent[0].delegation_id,null);
  assert.equal(f.sent[0].content,'Dobrý den, tady Klára.');
});

test('native assistant speech or caller speech cancels the greeting nudge', () => {
  for (const type of ['session.input_transcript.delta','session.output_transcript.delta']) {
    const f=fixture();
    f.greeting.arm('Dobrý den.'); f.greeting.sessionStarted(); f.greeting.channelOpened();
    f.greeting.observe({type,delta:'Ahoj'}); f.tick();
    assert.equal(f.sent.length,0);
  }
});

test('duplicate startup events and polling cannot repeat a greeting nudge', () => {
  const f=fixture();
  f.greeting.arm('Dobrý den.'); f.greeting.sessionStarted(); f.greeting.channelOpened();
  f.greeting.sessionStarted(); f.greeting.channelOpened();
  assert.equal(f.timers.size,1);
  f.tick(); f.greeting.sessionStarted(); f.tick();
  assert.equal(f.sent.length,1);
});

test('speech before channel readiness suppresses the initial greeting', () => {
  const f=fixture();
  f.greeting.arm('Dobrý den.');
  f.greeting.observe({type:'session.input_transcript.delta',delta:'Haló'});
  f.greeting.channelOpened(); f.greeting.sessionStarted(); f.tick();
  assert.equal(f.sent.length,0);
});

test('closed sessions are quiet; a fresh session can greet', () => {
  const f=fixture();
  f.greeting.arm('Dobrý den.'); f.greeting.sessionStarted(); f.greeting.channelOpened();
  f.greeting.observe({type:'session.closed'}); f.tick();
  assert.equal(f.sent.length,0);
  f.greeting.arm('Dobrý den znovu.'); f.greeting.channelOpened(); f.greeting.sessionStarted(); f.tick();
  assert.equal(f.sent.length,1);
});
