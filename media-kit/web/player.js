'use strict';

const $ = id => document.getElementById(id);
const paths = {
  voices: 'M2 11v2m4-6v10m4-14v18m4-13v8m4-11v14m4-9v4',
  door: 'M3 21h18M6 21V3h12v18M14 12h1',
  mic: 'M9 6a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 11a7 7 0 0 0 14 0M12 18v4m-3 0h6',
  child: 'M20 13a8 8 0 1 1-16 0 8 8 0 1 1 16 0ZM12 5q4-3 0-4m-3 11h.1m5.9 0h.1M10 16q2 2 4 0',
  dog: 'M6 10 3 13V5l6 1h6l6-1v8l-3-3M6 9v6a6 6 0 0 0 12 0V9M9 12h.1m5.9 0h.1M11 16h2l-1 1Z',
  phone: 'M5 3h4l1 5-2 2q2 4 6 6l2-2 5 1v4q0 2-3 2A18 18 0 0 1 3 6q0-3 2-3ZM15 3q5 1 6 6m-6-2q2 0 2 2',
  siren: 'M3 18h18v3H3zM6 18v-5a6 6 0 0 1 12 0v5M12 2v2M3 5l2 2m16-2-2 2M9 14v-1q0-3 3-3',
};
const scenes = [
  ['01_door_room','Door Noise','DNS 2020','door','Easy','Listen for room reflections after each phrase.'],
  ['02_mic_breathing','Mic Breathing','DNS 2020','mic','Medium','Compare the pause after the speech with isolation on and off.'],
  ['03_baby_crying','Baby Crying','DNS 2020','child','Medium','Notice which high-pitched sounds remain between phrases.'],
  ['04_dog_barking','Dog Barking','DNS 2020','dog','Medium','Compare the short bursts of noise and the speech around them.'],
  ['05_headset_48k','Headset 48k','DNS5','headphones','Medium','Compare the background level in the pauses.'],
  ['06_speakerphone_48k','Speakerphone 48k','DNS5','phone','Hard','Listen for softer syllables among the background voices.'],
  ['07_babble_3talker','3-Talker Babble','LibriSpeech','voices','Hard','Try looping this short clip and switching on each pass.'],
  ['08_extreme_siren_babble','Extreme Siren','DNS5','siren','Extreme','Listen for speech distortion as the siren rises.'],
].map(([id,title,source,icon,level,tip]) => ({id,title,source,icon,level,tip}));
const trackNames = {raw:'Original', pro:'HarmoChrono Pro', base:'HarmoChrono Base'};
function url(scene,key) {
  if (key === 'base') return '../audio/' + scene.id + '-base.flac';
  return '../../samples/' + scene.id + '/' + (key === 'raw' ? 'raw' : 'harmochrono_pro_int8') + '.wav';
}

let current = 0, model = 'pro', enabled = false, loop = true;
let context, duration = 0, pausedAt = 0, startedAt = 0, playing = false;
let generation = 0, loading, frame, retry;
const cache = new Map(), voices = new Map();
const decoder = new OfflineAudioContext(1,1,48000);
const wave = document.querySelector('canvas');
const pen = wave.getContext('2d');
const player = document.querySelector('.console');
const active = () => enabled ? model : 'raw';
const fmt = t => '0:' + String(Math.floor(t)).padStart(2,'0');
const icon = name => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';

function load(key) {
  if (cache.has(key)) return cache.get(key);
  const signal = loading.signal;
  const task = fetch(url(scenes[current],key),{signal}).then(response => {
    if (!response.ok) throw Error('Audio unavailable');
    return response.arrayBuffer();
  }).then(bytes => decoder.decodeAudioData(bytes)).then(buffer => {
    if (signal.aborted) throw Error('Scene changed');
    if (duration && Math.abs(buffer.duration-duration) > .01) throw Error('Audio length mismatch');
    return buffer;
  }).catch(error => {
    if (cache.get(key) === task) cache.delete(key);
    throw error;
  });
  cache.set(key,task);
  return task;
}

// Start each track on the same audio clock. During A/B playback only the gains change.
function attach(key,buffer) {
  if (voices.has(key)) return;
  const voice = {buffer,peaks:null};
  voices.set(key,voice);
  if (playing) startVoice(key,voice,context.currentTime+.02);
}
function startVoice(key,voice,at) {
  const node = context.createBufferSource(), gain = context.createGain();
  node.buffer = voice.buffer;
  node.loop = loop;
  node.loopEnd = duration;
  gain.gain.value = key === active() ? 1 : 0;
  node.connect(gain).connect(context.destination);
  voice.node = node;
  voice.gain = gain;
  if (key === 'raw') node.onended = () => {
    if (!loop && playing && voice.node === node) stop(0);
  };
  node.start(at,Math.max(0,at-startedAt) % duration);
}
function position() {
  if (!playing) return pausedAt;
  const t = Math.max(0,context.currentTime-startedAt);
  return loop ? t % duration : Math.min(t,duration);
}
function stop(offset = position()) {
  playing = false;
  pausedAt = offset;
  for (const voice of voices.values()) {
    if (!voice.node) continue;
    voice.node.onended = null;
    voice.node.stop();
    voice.node.disconnect();
    voice.gain.disconnect();
    voice.node = null;
  }
  cancelAnimationFrame(frame);
  refresh();
}
function start() {
  if (!duration || playing) return;
  $('movie').pause();
  context ??= new AudioContext({sampleRate:48000});
  context.resume().catch(() => {
    stop();
    $('status').textContent = 'Press play to resume audio';
  });
  const at = context.currentTime+.015;
  startedAt = at - (pausedAt >= duration ? 0 : pausedAt);
  playing = true;
  for (const [key,voice] of voices) startVoice(key,voice,at);
  refresh();
  frame = requestAnimationFrame(draw);
}
function togglePlay() { if (playing) stop(); else start(); }
function seek(offset) {
  const resume = playing;
  stop(offset);
  if (resume) start();
}

function draw() {
  const t = position();
  $('elapsed').textContent = fmt(t);
  $('seek').value = t;
  const voice = voices.get(active());
  const w = wave.clientWidth, h = wave.clientHeight;
  if (voice && w && h) {
    const density = Math.min(2,devicePixelRatio);
    if (wave.width !== Math.round(w*density) || wave.height !== Math.round(h*density)) {
      wave.width = Math.round(w*density);
      wave.height = Math.round(h*density);
      pen.setTransform(density,0,0,density,0,0);
    }
    const count = Math.floor(w/4);
    if (voice.peaks?.length !== count) {
      const data = voice.buffer.getChannelData(0);
      const peaks = new Float32Array(count);
      for (let i=0;i<data.length;i++) {
        const j = Math.floor(i*count/data.length);
        peaks[j] = Math.max(peaks[j],Math.abs(data[i]));
      }
      voice.peaks = peaks;
    }
    const progress = t/duration*w;
    pen.clearRect(0,0,w,h);
    pen.fillStyle = enabled ? '#80efd0' : '#c9b9ff';
    for (let i=0;i<count;i++) {
      const x = i*w/count, half = Math.max(1,Math.pow(voice.peaks[i],.56)*(h*.47));
      pen.globalAlpha = x <= progress ? 1 : .72;
      pen.fillRect(x,h/2-half,2.6,half*2);
    }
    pen.globalAlpha = 1;
    pen.fillStyle = '#fff';
    pen.fillRect(progress,0,2,h);
    pen.fillRect(progress-2,0,6,6);
  } else pen.clearRect(0,0,w,h);
  if (playing) frame = requestAnimationFrame(draw);
}

function refresh() {
  player.classList.toggle('on',enabled);
  $('switch').setAttribute('aria-checked',enabled);
  $('model').value = model;
  $('play-btn').setAttribute('aria-label',playing ? 'Pause' : 'Play');
  $('play-btn').innerHTML = icon(playing ? 'pause' : 'play');
  $('download-btn').href = url(scenes[current],active());
  $('status').textContent = duration ? trackNames[active()] : 'Loading audio…';
  if (!playing) draw();
}
function failure(action) {
  $('status').textContent = 'Could not load audio';
  $('retry').hidden = false;
  retry = action;
}
let selection = 0;
async function choose(key) {
  const token = ++selection;
  $('retry').hidden = true;
  if (!voices.has(key)) {
    $('status').textContent = 'Loading ' + trackNames[key] + '…';
    try {
      const buffer = await load(key);
      if (selection !== token) return;
      attach(key,buffer);
    } catch {
      if (selection === token) {
        $('model').value = model;
        failure(()=>choose(key));
      }
      return;
    }
  }
  enabled = key !== 'raw';
  if (enabled) model = key;
  if (playing) {
    const at = context.currentTime+.022;
    for (const [id,voice] of voices) {
      const param = voice.gain.gain;
      param.cancelScheduledValues(context.currentTime);
      param.setTargetAtTime(id === key ? 1 : 0,at,.004);
    }
  }
  refresh();
}
function switchIsolation() { choose(enabled ? 'raw' : model); }

async function selectScene(index) {
  const token = ++generation;
  selection++;
  const resume = playing;
  stop(0);
  loading?.abort();
  loading = new AbortController();
  voices.clear();
  cache.clear();
  duration = 0;
  current = (index + scenes.length) % scenes.length;
  const scene = scenes[current];
  const link = new URL(location.href);
  link.searchParams.set('scene',scene.id);
  history.replaceState(null,'',link);
  $('title').textContent = scene.title;
  $('source').textContent = scene.source + ' · ' + scene.level;
  $('tip').textContent = scene.tip;
  $('count').textContent = String(current+1).padStart(2,'0')+' / '+scenes.length;
  $('total').textContent = '–:––';
  for (const b of $('scenes').children) b.setAttribute('aria-pressed',Number(b.dataset.i) === current);
  const list = $('scenes'), item = list.children[current];
  const delta = item.getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (delta<0 || delta+item.offsetHeight>list.clientHeight) list.scrollTop += delta;
  $('retry').hidden = true;
  for (const id of ['play-btn','switch','model','seek']) $(id).disabled = true;
  refresh();
  try {
    const [a,b] = await Promise.all([load('raw'),load(model)]);
    if (token !== generation) return;
    if (Math.abs(a.duration-b.duration)>.01) throw Error('Unaligned audio');
    duration = a.duration;
    attach('raw',a);
    attach(model,b);
    $('seek').max = duration;
    $('total').textContent = fmt(duration);
    for (const id of ['play-btn','switch','model','seek']) $(id).disabled = false;
    refresh();
    if (resume) start();
  } catch {
    if (token === generation) failure(()=>selectScene(current));
  }
}

scenes.forEach((s,i) => {
  const b = document.createElement('button');
  b.className = 'scene';
  b.dataset.i = i;
  const glyph = s.icon === 'headphones' ? icon('headphones') :
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[s.icon]+'"/></svg>';
  b.innerHTML = '<i>'+glyph+'</i><span><b>'+s.title+'</b><small>'+s.source+
    ' · '+s.level+'</small></span><time>'+String(i+1).padStart(2,'0')+'</time>';
  b.onclick = () => selectScene(i);
  $('scenes').append(b);
});
$('play-btn').onclick = togglePlay;
$('switch').onclick = switchIsolation;
$('model').onchange = e => choose(e.target.value);
$('seek').oninput = e => seek(e.target.valueAsNumber);
$('previous').onclick = () => selectScene(current-1);
$('forward').onclick = () => selectScene(current+1);
$('retry').onclick = () => retry();
$('repeat-btn').onclick = () => {
  loop = !loop;
  $('repeat-btn').setAttribute('aria-pressed',loop);
  if (playing) seek(position());
};
$('movie').onplay = () => { if (playing) stop(); };
for (const b of $('chapters').children) b.onclick = () => {
  const file = b.dataset.video === 'demo' ? '../demo.mp4' : '../videos/'+b.dataset.video+'.mp4';
  for (const el of $('chapters').children) el.setAttribute('aria-pressed',el === b);
  $('movie-link').href = file;
  $('movie').removeAttribute('poster');
  $('movie').src = file;
  $('movie').play().catch(()=>{});
};
function highlight() {
  for (const a of document.querySelectorAll('nav a')) a.classList.toggle('active',a.hash === (location.hash || '#listen'));
}
window.addEventListener('hashchange',highlight);
window.addEventListener('resize',()=>{if (!playing) draw();});
highlight();
const requested = new URLSearchParams(location.search).get('scene');
selectScene(Math.max(0,scenes.findIndex(s=>s.id === requested)));
