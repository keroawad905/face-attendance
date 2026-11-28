'use strict';
const $ = s => document.querySelector(s);
const fa = faceapi;
const VER = 'v2';

/* ---------- storage (IndexedDB) ---------- */
const DBN = 'faceatt';
function openDB() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DBN, 1);
    r.onupgradeneeded = () => {
      const d = r.result;
      d.createObjectStore('people', { keyPath: 'id' });
      d.createObjectStore('sessions', { keyPath: 'id' });
    };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
let dbp = null;
const db = () => dbp || (dbp = openDB());
async function dbAll(store) {
  const d = await db();
  return new Promise((res, rej) => { const q = d.transaction(store).objectStore(store).getAll(); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
}
async function dbPut(store, v) {
  const d = await db();
  return new Promise((res, rej) => { const t = d.transaction(store, 'readwrite'); t.objectStore(store).put(v); t.oncomplete = () => res(); t.onerror = () => rej(t.error); });
}
async function dbDel(store, id) {
  const d = await db();
  return new Promise((res, rej) => { const t = d.transaction(store, 'readwrite'); t.objectStore(store).delete(id); t.oncomplete = () => res(); t.onerror = () => rej(t.error); });
}
async function dbClear() {
  const d = await db();
  return new Promise((res, rej) => { const t = d.transaction(['people', 'sessions'], 'readwrite'); t.objectStore('people').clear(); t.objectStore('sessions').clear(); t.oncomplete = () => res(); t.onerror = () => rej(t.error); });
}

/* ---------- state ---------- */
let people = [];      // {id,name,descs:[[128]],crop,created}
let peopleF = [];     // same with Float32Array descs
let threshold = parseFloat(localStorage.getItem('thr2') || '0.58');
let modelsReady = false;
let present = new Map(); // id -> {t:ms, dist}
let hits = new Map();    // id -> consecutive hits

function toast(msg, ms = 2600) {
  const t = $('#toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove('show'), ms);
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
const pad = n => String(n).padStart(2, '0');
const fmtTime = ts => { const d = new Date(ts); return pad(d.getHours()) + ':' + pad(d.getMinutes()); };
const fmtDate = ts => { const d = new Date(ts); return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + fmtTime(ts); };

/* ---------- models ---------- */
async function loadModels() {
  try {
    try { await fa.tf.setBackend('webgl'); } catch (e) { await fa.tf.setBackend('cpu'); }
    try { fa.tf.env().set('WEBGL_FORCE_F16_TEXTURES', false); } catch (e) {}
    await fa.tf.ready();
    await Promise.all([
      fa.nets.tinyFaceDetector.loadFromUri('models'),
      fa.nets.ssdMobilenetv1.loadFromUri('models'),
      fa.nets.faceLandmark68Net.loadFromUri('models'),
      fa.nets.faceRecognitionNet.loadFromUri('models'),
    ]);
    // warm up
    const c = document.createElement('canvas'); c.width = c.height = 160;
    await fa.detectAllFaces(c, new fa.TinyFaceDetectorOptions({ inputSize: 160 })).withFaceLandmarks().withFaceDescriptors();
    modelsReady = true;
    $('#status').textContent = 'جاهز (' + fa.tf.getBackend() + ')';
  } catch (e) {
    console.error(e);
    $('#status').textContent = 'فشل تحميل النموذج';
  }
}

const ssdOpts = () => new fa.SsdMobilenetv1Options({ minConfidence: 0.5 });
const tinyOpts = () => new fa.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.45 });

/* ---------- matching ---------- */
function dist(a, b) { let s = 0; for (let i = 0; i < 128; i++) { const d = a[i] - b[i]; s += d * d; } return Math.sqrt(s); }
function match(desc) {
  let best = { id: null, name: null, d: 9 }, second = 9;
  for (const p of peopleF) {
    let m = 9;
    for (const x of p.descs) { const d = dist(desc, x); if (d < m) m = d; }
    if (m < best.d) { second = best.d; best = { id: p.id, name: p.name, d: m }; }
    else if (m < second) second = m;
  }
  return { best, second, ok: best.id !== null && best.d < threshold };
}

/* ---------- camera ---------- */
const cams = { attend: { facing: 'user', stream: null }, enroll: { facing: 'user', stream: null } };
async function startCam(kind, video, wrap, flipOnly) {
  const c = cams[kind];
  stopCam(kind, video, wrap);
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { toast('المتصفح ده مش بيدعم الكاميرا. افتح اللينك في Safari أو Chrome.'); throw new Error('nocam'); }
  try {
    c.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: c.facing, width: { ideal: 1280 }, height: { ideal: 720 } } });
  } catch (e) {
    toast('مفيش إذن للكاميرا. اسمح بالكاميرا من إعدادات المتصفح.'); throw e;
  }
  video.srcObject = c.stream;
  video.classList.toggle('mirror', c.facing === 'user');
  await video.play();
  wrap.classList.add('on');
}
function stopCam(kind, video, wrap) {
  const c = cams[kind];
  if (c.stream) { c.stream.getTracks().forEach(t => t.stop()); c.stream = null; }
  video.srcObject = null; wrap.classList.remove('on');
}

/* draw boxes on overlay with object-fit: cover mapping */
function prepOverlay(canvas, video) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  const vw = video.videoWidth, vh = video.videoHeight;
  const sc = Math.max(W / vw, H / vh);
  const ox = (W - vw * sc) / 2, oy = (H - vh * sc) / 2;
  return { ctx, W, H, map: (x, y, w, h, mirror) => { let X = x * sc + ox, Y = y * sc + oy, WW = w * sc, HH = h * sc; if (mirror) X = W - X - WW; return [X, Y, WW, HH]; } };
}
function drawBox(o, box, mirror, color, label) {
  const [x, y, w, h] = o.map(box.x, box.y, box.width, box.height, mirror);
  const ctx = o.ctx; ctx.lineWidth = 3; ctx.strokeStyle = color; ctx.strokeRect(x, y, w, h);
  if (label) {
    ctx.font = 'bold 15px system-ui,Arial'; ctx.direction = 'rtl'; ctx.textAlign = 'center';
    const tw = Math.max(ctx.measureText(label).width + 12, w * 0.6);
    const lx = x + w / 2 - tw / 2, ly = Math.max(0, y - 24);
    ctx.fillStyle = color; ctx.fillRect(lx, ly, tw, 22);
    ctx.fillStyle = '#fff'; ctx.fillText(label, x + w / 2, ly + 16);
  }
}

/* ---------- tabs ---------- */
function showTab(name) {
  document.querySelectorAll('.tab').forEach(s => s.classList.toggle('active', s.id === 'tab-' + name));
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  if (name !== 'attend') stopAttend();
  if (name !== 'enroll') { enrolling = false; stopCam('enroll', $('#enVideo'), $('#enCam')); }
  if (name === 'people') renderPeople();
  if (name === 'attend') renderAttend();
}
document.querySelectorAll('nav button').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));

/* ---------- enrollment ---------- */
const STEPS = ['بص للكاميرا مباشرة', 'لف وشك شوية لليمين', 'لف وشك شوية للشمال', 'ارفع راسك شوية', 'نزّل راسك شوية', 'ابتسم وبص للكاميرا'];
const PER_STEP = 2;
let enrolling = false, pending = null;

function dotsInit() { $('#enDots').innerHTML = STEPS.map(() => '<i></i>').join(''); }
dotsInit();

function cropFace(video, box) {
  const pad = 0.3;
  const sz = Math.max(box.width, box.height) * (1 + pad);
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  const c = document.createElement('canvas'); c.width = c.height = 96;
  const ctx = c.getContext('2d');
  ctx.drawImage(video, cx - sz / 2, cy - sz / 2, sz, sz, 0, 0, 96, 96);
  return c.toDataURL('image/jpeg', 0.7);
}

async function grab(video, opts) {
  const all = await fa.detectAllFaces(video, opts).withFaceLandmarks().withFaceDescriptors();
  if (!all.length) return { err: 'مفيش وش ظاهر' };
  all.sort((a, b) => b.detection.box.area - a.detection.box.area);
  const f = all[0];
  if (all.length > 1 && all[1].detection.box.area > f.detection.box.area * 0.35) return { err: 'في أكتر من وش في الكاميرا' };
  if (f.detection.box.width < video.videoWidth * 0.15) return { err: 'قرّب من الكاميرا' };
  if (f.detection.score < 0.7) return { err: 'الوش مش واضح' };
  return { f };
}

async function runEnroll() {
  if (enrolling) return;
  const name = $('#enName').value.trim();
  if (!name) { toast('اكتب الاسم الأول'); $('#enName').focus(); return; }
  if (!modelsReady) { toast('استنى النموذج يخلص تحميل'); return; }
  const video = $('#enVideo');
  try { await startCam('enroll', video, $('#enCam')); } catch (e) { return; }
  enrolling = true; pending = null; $('#enResult').classList.add('hidden');
  $('#enStart').disabled = true;
  dotsInit();
  const dots = $('#enDots').children, prompt = $('#enPrompt');
  const descs = []; let crop = null;
  for (let s = 0; s < STEPS.length && enrolling; s++) {
    prompt.textContent = STEPS[s];
    await sleep(s === 0 ? 1200 : 1800);
    let got = 0, tries = 0;
    while (got < PER_STEP && tries < 10 && enrolling) {
      tries++;
      const r = await grab(video, ssdOpts());
      if (r.err) { prompt.textContent = STEPS[s] + ' (' + r.err + ')'; await sleep(250); continue; }
      prompt.textContent = STEPS[s];
      descs.push(Array.from(r.f.descriptor, v => Math.round(v * 10000) / 10000));
      if (!crop) crop = cropFace(video, r.f.detection.box);
      got++; await sleep(300);
    }
    dots[s].className = got === PER_STEP ? 'done' : (got ? 'done' : 'bad');
  }
  prompt.textContent = '';
  stopCam('enroll', video, $('#enCam'));
  $('#enStart').disabled = false;
  if (!enrolling) return;
  enrolling = false;
  if (descs.length < 4) { toast('اللقطات مش كفاية (' + descs.length + '). جرب في إضاءة أحسن وقرب أكتر.', 4000); return; }
  // similarity warning
  let warn = '';
  const tmp = descs.map(d => Float32Array.from(d));
  for (const p of peopleF) {
    let m = 9; for (const a of tmp) for (const b of p.descs) m = Math.min(m, dist(a, b));
    if (m < threshold) warn = 'تنبيه: الوش ده شبه "' + p.name + '" جدا (' + m.toFixed(2) + ').';
  }
  pending = { id: 'p' + Date.now(), name, descs, crop, created: Date.now() };
  $('#enCrop').src = crop;
  $('#enSummary').textContent = name + ' · ' + descs.length + ' بصمة' + (warn ? ' · ' + warn : '');
  $('#enResult').classList.remove('hidden');
}
$('#enStart').addEventListener('click', runEnroll);
$('#enFlip').addEventListener('click', async () => {
  cams.enroll.facing = cams.enroll.facing === 'user' ? 'environment' : 'user';
  toast(cams.enroll.facing === 'user' ? 'الكاميرا الأمامية' : 'الكاميرا الخلفية');
  if (cams.enroll.stream) { try { await startCam('enroll', $('#enVideo'), $('#enCam')); } catch (e) {} }
});
$('#enRetry').addEventListener('click', () => { pending = null; $('#enResult').classList.add('hidden'); runEnroll(); });
$('#enSave').addEventListener('click', async () => {
  if (!pending) return;
  await dbPut('people', pending);
  toast('اتسجل: ' + pending.name);
  pending = null; $('#enResult').classList.add('hidden'); $('#enName').value = '';
  await reloadPeople(); dotsInit();
});

/* ---------- attendance ---------- */
let attOn = false, attBusy = false;
let lastDrawn = [];
const dbg = { det: '-', faces: 0, best: null, ms: 0, err: '' };
function renderDbg(video) {
  const b = dbg.best;
  $('#attInfo').innerHTML = 'وش ظاهر: <b>' + (dbg.faces ? 'أيوه (' + dbg.faces + ')' : 'لأ') + '</b> · أقرب مسافة: <b>' + (b ? b.d.toFixed(2) + ' (' + esc(b.name || '') + ')' : '-') + '</b> · الحد: ' + threshold.toFixed(2) +
    '<br><small>كاشف: ' + dbg.det + ' · ' + dbg.ms + 'ms · فيديو ' + video.videoWidth + 'x' + video.videoHeight + ' · ' + fa.tf.getBackend() + ' · مسجلين: ' + peopleF.length + ' (' + peopleF.reduce((n, p) => n + p.descs.length, 0) + ' بصمة)' + (dbg.err ? '<br>خطأ: ' + esc(dbg.err) : '') + '</small>';
}
async function attLoop() {
  if (!attOn) return;
  const video = $('#attVideo');
  if (!attBusy && video.videoWidth) {
    attBusy = true;
    try {
      const t0 = performance.now();
      let res = await fa.detectAllFaces(video, ssdOpts()).withFaceLandmarks().withFaceDescriptors();
      let det = 'ssd';
      if (!res.length) { res = await fa.detectAllFaces(video, new fa.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.3 })).withFaceLandmarks().withFaceDescriptors(); det = 'tiny'; }
      const o = prepOverlay($('#attOverlay'), video);
      const mirror = cams.attend.facing === 'user';
      const seen = new Set();
      dbg.det = det; dbg.faces = res.length; dbg.best = null;
      for (const r of res) {
        const m = match(r.descriptor);
        if (!dbg.best || m.best.d < dbg.best.d) dbg.best = { name: m.best.name, d: m.best.d };
        if (m.ok) {
          seen.add(m.best.id);
          const h = (hits.get(m.best.id) || 0) + 1; hits.set(m.best.id, h);
          if ((h >= 2 || m.best.d < threshold - 0.1) && !present.has(m.best.id)) { present.set(m.best.id, { t: Date.now(), d: m.best.d }); renderAttend(); if (navigator.vibrate) navigator.vibrate(60); }
          drawBox(o, r.detection.box, mirror, '#1e9e57', m.best.name + '  ' + m.best.d.toFixed(2));
        } else {
          const near = m.best.id ? ('؟ ' + m.best.name + ' ' + m.best.d.toFixed(2)) : 'غير معروف';
          drawBox(o, r.detection.box, mirror, '#d9534f', near);
        }
      }
      dbg.ms = Math.round(performance.now() - t0); dbg.err = '';
      for (const k of [...hits.keys()]) if (!seen.has(k)) hits.set(k, 0);
      renderDbg(video);
    } catch (e) { console.error(e); dbg.err = String(e && e.message || e); renderDbg(video); }
    attBusy = false;
  }
  requestAnimationFrame(attLoop);
}
async function startAttend() {
  if (!modelsReady) { toast('استنى النموذج يخلص تحميل'); return; }
  if (!peopleF.length) { toast('سجل وش واحد على الأقل الأول'); return; }
  try { await startCam('attend', $('#attVideo'), $('#attCam')); } catch (e) { return; }
  attOn = true; $('#attStart').textContent = 'وقّف الحضور';
  try { if (navigator.wakeLock) navigator.wakeLock.request('screen').then(l => { attStart.wl = l; }).catch(() => {}); } catch (e) {}
  attLoop();
}
const attStart = { wl: null };
function stopAttend() {
  attOn = false; $('#attStart').textContent = 'شغّل الحضور';
  stopCam('attend', $('#attVideo'), $('#attCam'));
  const o = $('#attOverlay'); o.getContext('2d').clearRect(0, 0, o.width, o.height);
  try { if (attStart.wl) { attStart.wl.release(); attStart.wl = null; } } catch (e) {}
}
$('#attStart').addEventListener('click', () => attOn ? stopAttend() : startAttend());
$('#attFlip').addEventListener('click', async () => {
  cams.attend.facing = cams.attend.facing === 'user' ? 'environment' : 'user';
  toast(cams.attend.facing === 'user' ? 'الكاميرا الأمامية' : 'الكاميرا الخلفية');
  if (attOn) { try { await startCam('attend', $('#attVideo'), $('#attCam')); } catch (e) {} }
});
function renderAttend() {
  const pl = $('#presentList'), al = $('#absentList');
  const pres = people.filter(p => present.has(p.id)).sort((a, b) => present.get(a.id).t - present.get(b.id).t);
  const abs = people.filter(p => !present.has(p.id));
  const row = (p, isP) => `<li class="${isP ? 'ok' : ''}"><img src="${p.crop || ''}" alt=""><div class="nm">${esc(p.name)}<div class="sub">${isP ? fmtTime(present.get(p.id).t) + (present.get(p.id).d != null ? ' · مسافة ' + present.get(p.id).d.toFixed(2) : ' · يدوي') : ''}</div></div><button class="ghost" data-tog="${p.id}">${isP ? 'شيل' : 'حاضر يدوي'}</button></li>`;
  pl.innerHTML = pres.map(p => row(p, true)).join('');
  al.innerHTML = abs.map(p => row(p, false)).join('');
  $('#presentCount').textContent = pres.length; $('#absentCount').textContent = abs.length;
}
document.addEventListener('click', e => {
  const b = e.target.closest('[data-tog]'); if (!b) return;
  const id = b.dataset.tog;
  if (present.has(id)) present.delete(id); else present.set(id, { t: Date.now(), d: null });
  renderAttend();
});
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
$('#attReset').addEventListener('click', () => { present.clear(); hits.clear(); renderAttend(); toast('جلسة جديدة'); });
$('#attSave').addEventListener('click', async () => {
  if (!present.size) { toast('مفيش حاضرين للحفظ'); return; }
  const s = { id: 's' + Date.now(), ts: Date.now(), present: people.filter(p => present.has(p.id)).map(p => ({ id: p.id, name: p.name, t: present.get(p.id).t })), absent: people.filter(p => !present.has(p.id)).map(p => ({ id: p.id, name: p.name })) };
  await dbPut('sessions', s); toast('اتحفظت الجلسة'); present.clear(); hits.clear(); renderAttend();
});
$('#attCopy').addEventListener('click', async () => {
  const lines = ['حضور ' + fmtDate(Date.now()), '', 'الحاضرين:'].concat(people.filter(p => present.has(p.id)).map(p => '✅ ' + p.name), ['', 'الغايبين:'], people.filter(p => !present.has(p.id)).map(p => '❌ ' + p.name));
  const txt = lines.join('\n');
  try { await navigator.clipboard.writeText(txt); toast('اتنسخت. الصقها في واتساب'); } catch (e) { prompt('انسخ القائمة', txt); }
});

/* ---------- photo test ---------- */
$('#photoTest').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  if (!modelsReady) { toast('استنى النموذج'); return; }
  const img = await fa.bufferToImage(f);
  const res = await fa.detectAllFaces(img, ssdOpts()).withFaceLandmarks().withFaceDescriptors();
  const c = $('#photoCanvas'); c.width = img.width; c.height = img.height;
  const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0);
  const out = [];
  ctx.lineWidth = Math.max(3, img.width / 200); ctx.font = 'bold ' + Math.max(16, img.width / 30) + 'px system-ui'; ctx.textAlign = 'center';
  for (const r of res) {
    const m = match(r.descriptor), b = r.detection.box;
    ctx.strokeStyle = m.ok ? '#1e9e57' : '#d9534f'; ctx.strokeRect(b.x, b.y, b.width, b.height);
    ctx.fillStyle = ctx.strokeStyle; ctx.fillText((m.best.name || '؟') + ' ' + m.best.d.toFixed(2), b.x + b.width / 2, Math.max(16, b.y - 6));
    out.push((m.ok ? '✅ ' : '❌ ') + (m.best.name || 'مفيش مسجلين') + ' (مسافة ' + m.best.d.toFixed(2) + ')');
  }
  $('#photoResult').textContent = res.length ? out.join(' | ') : 'مفيش وش اتلقى في الصورة';
});

/* ---------- people tab ---------- */
async function reloadPeople() {
  people = (await dbAll('people')).sort((a, b) => a.created - b.created);
  peopleF = people.map(p => ({ id: p.id, name: p.name, descs: p.descs.map(d => Float32Array.from(d)) }));
  renderPeople(); renderAttend();
}
async function renderPeople() {
  $('#pCount').textContent = people.length;
  $('#peopleList').innerHTML = people.length ? people.map(p => `<li><img src="${p.crop || ''}" alt=""><div class="nm">${esc(p.name)}<div class="sub">${p.descs.length} بصمة · ${fmtDate(p.created)}</div></div><button class="ghost" data-del="${p.id}">مسح</button></li>`).join('') : '<li>لسه ما اتسجلش حد</li>';
  const ss = (await dbAll('sessions')).sort((a, b) => b.ts - a.ts);
  $('#sessionList').innerHTML = ss.length ? ss.map(s => `<li><div class="nm">${fmtDate(s.ts)}<div class="sub">حضر ${s.present.length} · غاب ${s.absent.length}<br>${esc(s.present.map(x => x.name).join('، '))}</div></div></li>`).join('') : '<li>مفيش جلسات محفوظة</li>';
  try { if (navigator.storage && navigator.storage.estimate) { const e = await navigator.storage.estimate(); $('#storageInfo').textContent = 'كل الداتا على التليفون ده بس. المساحة المستخدمة: ' + (e.usage / 1048576).toFixed(1) + ' ميجا.'; } } catch (e) {}
}
document.addEventListener('click', async e => {
  const b = e.target.closest('[data-del]'); if (!b) return;
  const p = people.find(x => x.id === b.dataset.del);
  if (p && confirm('تمسح ' + p.name + '؟')) { await dbDel('people', p.id); present.delete(p.id); await reloadPeople(); }
});
$('#thr').value = threshold; $('#thrVal').textContent = threshold.toFixed(2);
$('#thr').addEventListener('input', e => { threshold = parseFloat(e.target.value); $('#thrVal').textContent = threshold.toFixed(2); localStorage.setItem('thr2', threshold); });
$('#clearAll').addEventListener('click', async () => {
  if (confirm('تمسح كل الأشخاص والجلسات من التليفون؟') && confirm('متأكد؟ مفيش رجوع.')) { await dbClear(); present.clear(); await reloadPeople(); toast('اتمسح كل حاجة'); }
});

/* ---------- boot ---------- */
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
window.addEventListener('beforeunload', () => { stopAttend(); });
document.addEventListener('visibilitychange', () => { if (document.hidden && attOn) stopAttend(); });
window.FA = { match, grab, ssdOpts, tinyOpts, dist, reloadPeople, dbPut, dbClear, getPeople: () => peopleF, setThreshold: t => { threshold = t; }, ready: () => modelsReady };
(async () => { await reloadPeople(); await loadModels(); })();
