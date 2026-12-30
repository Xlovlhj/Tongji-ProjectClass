'use strict';

const $ = id => document.getElementById(id);
const ids = ['A', 'B'];
const medicine = {red: '片剂瓶', green: '糖浆瓶', blue: '滴眼液瓶'};
const beds = {BED_01: '1 号床', BED_02: '2 号床'};
const proofTitles = {pickup: '药台选药', basket: '装筐核验', tray: '床边定位', cabinet: '上柜复核'};
const phases = {idle: '待命', queued: '排队', docking: '进站', loading: '装药',
                outbound: '配送', unloading: '卸药', returning: '返回', error: '异常'};
const steps = ['docking', 'loading', 'outbound', 'unloading', 'returning'];
const viewer = $('viewer');
const cards = {};
let state = {}, online = false, resetting = false, requestError = '';
let speedEditing = false, sendingSpeed = false, nextSpeed;
let lastEvents = '', requestGeneration = 0;

function timestamp(seconds) {
  const s = Math.max(0, Math.floor((seconds || 0) * 10 + 1e-6));
  const pad = n => String(n).padStart(2, '0');
  return pad(Math.floor(s / 600)) + ':' + pad(Math.floor(s / 10) % 60) + '.' + s % 10;
}

function message(node, text) {
  node.hidden = !text;
  node.textContent = text || '';
}

function makeCard(id) {
  const node = $('unit').content.firstElementChild.cloneNode(true);
  node.classList.add('dog-' + id);
  node.id = 'dog' + id;
  const find = selector => node.querySelector(selector);
  find('h2').textContent = '机器狗 ' + id;
  find('.badge').textContent = id;
  const form = find('form');
  form.setAttribute('aria-label', '向机器狗 ' + id + ' 下单');
  const target = form.elements.namedItem('target');
  const bed = form.elements.namedItem('bed');
  target.value = id === 'A' ? 'blue' : 'green';
  bed.value = id === 'A' ? 'BED_01' : 'BED_02';
  const camera = find('.camera');
  camera.dataset.view = id;
  camera.setAttribute('aria-label', '放大机器狗 ' + id + ' 的画面');
  const proofs = find('.proofs');
  proofs.setAttribute('aria-label', '机器狗 ' + id + ' 核验记录');
  for (const [key, title] of Object.entries(proofTitles)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.hidden = true;
    button.dataset.view = id;
    button.dataset.proof = key;
    button.setAttribute('aria-label', '放大 ' + id + ' 号' + title);
    const image = document.createElement('img');
    image.alt = '';
    button.append(image, title);
    proofs.append(button);
  }
  const card = {
    node, target, bed, camera, proofs, frame: find('.camera img'), submit: find('button[type="submit"]'),
    state: find('.state'), steps: node.querySelectorAll('.steps li'), reason: find('.reason'),
    warning: find('.warning'), pending: false
  };
  form.addEventListener('change', () => {
    message(card.warning, '');
    updateControls();
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (!card.submit.disabled) sendOrder(id);
  });
  document.querySelector('.board').append(node);
  return card;
}

function updateProofs(card, dog) {
  const proof = dog?.proof || {};
  const title = dog?.phase === 'idle' ? '上一单核验' : '本单核验';
  const target = medicine[dog?.proof_target || dog?.target];
  const bed = beds[dog?.proof_bed || dog?.bed];
  card.proofs.querySelector('h3').textContent = [title, target, bed].filter(Boolean).join(' · ');
  let count = 0;
  for (const button of card.proofs.querySelectorAll('button')) {
    const image = button.querySelector('img');
    const src = proof[button.dataset.proof];
    button.hidden = !src;
    if (src) {
      if (image.getAttribute('src') !== src) image.src = src;
      count++;
    } else if (image.hasAttribute('src')) image.removeAttribute('src');
  }
  card.proofs.hidden = count === 0;
}

for (const id of ids) cards[id] = makeCard(id);

function updateControls() {
  const connected = online && !resetting;
  const running = connected && state.status === 'running';
  const available = state.available || [];
  for (const id of ids) {
    const c = cards[id], d = state.dogs?.[id];
    const active = d && !d.ready && d.phase !== 'idle';
    if (active && d.target && d.bed) {
      c.target.value = d.target;
      c.bed.value = d.bed;
    }
    const editable = running && d?.ready && !c.pending;
    c.target.disabled = c.bed.disabled = !editable;
    for (const opt of c.target.options) {
      const missing = !available.includes(opt.value);
      opt.disabled = missing;
      const suffix = missing && !active && running ? ' · 已用' : '';
      const title = medicine[opt.value] + suffix;
      if (opt.text !== title) opt.text = title;
    }
    const valid = available.includes(c.target.value);
    c.submit.disabled = !editable || !valid;
    c.submit.querySelector('span').textContent =
      c.pending ? '正在提交' : active ? (d.phase === 'error' ? '任务中止' : '任务进行中') :
      running && !available.length ? '库存用完，请重置场景' :
      running && !valid ? '请选择可用药品' : '给 ' + id + ' 下单';
  }
  const busy = ids.some(id => cards[id].pending ||
    !['idle', 'error'].includes(state.dogs?.[id]?.phase));
  $('restart').disabled = !connected || !(state.status === 'error' || (running && !busy));
  for (const id of ['one', 'scale', 'rate']) $(id).disabled = !running;
  message($('error'), state.error || requestError);
}

function updateCard(id) {
  const c = cards[id], d = state.dogs?.[id];
  c.node.dataset.phase = d?.phase || '';
  c.state.textContent = d?.label || phases[d?.phase] || '等待场景';
  const current = steps.indexOf(d?.phase);
  c.steps.forEach((step, i) => {
    step.classList.toggle('done', i < current);
    if (i === current) step.setAttribute('aria-current', 'step');
    else step.removeAttribute('aria-current');
  });
  const count = d?.completed || 0;
  const detail = d?.ready ? (count ? '已完成 ' + count + ' 单，可再次下单' : '请选择药品和床位') : '';
  c.reason.textContent = d?.reason || detail || '等待仿真状态';
  const src = state.frames?.[id];
  if (src && c.frame.getAttribute('src') !== src) {
    c.frame.src = src;
    c.frame.hidden = c.camera.disabled = false;
  }
  updateProofs(c, d);
}

function clearScene() {
  for (const card of Object.values(cards)) {
    card.frame.hidden = card.camera.disabled = true;
    card.frame.removeAttribute('src');
    updateProofs(card);
    message(card.warning, '');
  }
  if (viewer.open) viewer.close();
}

// World coordinates use metres and +Y upwards, matching hospital.layout.
const map = $('map'), ctx = map.getContext('2d');
const X = x => 172 + 63 * x;
const Y = y => 350 - 63 * y;
const mapColors = {A: '#63e7ad', B: '#8abaff'};
function rect(bounds, fill) {
  const [x0, y0, x1, y1] = bounds;
  ctx.fillStyle = fill;
  ctx.fillRect(X(x0), Y(y1), (x1-x0)*63, (y1-y0)*63);
}

function label(x, y, title, color = '#d6e2f0', size = 24) {
  ctx.fillStyle = color;
  ctx.font = '600 ' + size + 'px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillText(title, X(x), Y(y));
}

function path(points, color, width, future) {
  if (points.length < 2) return;
  ctx.beginPath();
  for (const [x, y] of points) ctx.lineTo(X(x), Y(y));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  ctx.setLineDash(future ? [11, 9] : []);
  ctx.stroke();
  ctx.setLineDash([]);
}

function marker(id, d) {
  ctx.save();
  ctx.translate(X(d.x), Y(d.y));
  ctx.rotate(-(d.yaw || 0));
  ctx.beginPath();
  ctx.arc(0, 0, 22, .5, Math.PI*2-.5);
  ctx.lineTo(35, 0);
  ctx.closePath();
  ctx.lineWidth = 5;
  ctx.strokeStyle = '#101b2a';
  ctx.fillStyle = mapColors[id];
  ctx.stroke();
  ctx.fill();
  ctx.restore();
  label(d.x, d.y, id, '#081325', 27);
}

function renderMap() {
  ctx.clearRect(0, 0, map.width, map.height);
  if (!state.layout) {
    label(6, 0, '等待病房地图');
    return;
  }
  rect([-2,-2.2,2,2.2], '#223748');
  rect([1.95,-3.45,8,3.45], '#1c2d40');
  rect([8,-5,10.05,5], '#1c2d40');
  rect([10.05,-5,14,5], '#223748');
  for (const [name, box] of Object.entries(state.layout)) {
    let fill = '#43566c';
    if (name.startsWith('wall_')) fill = '#768ea8';
    if (name === 'stand' || name === 'cart') fill = '#dc9965';
    if (name === 'ur_pedestal' || name.endsWith('_arm')) fill = '#c2fa76';
    if (name.endsWith('_drop')) fill = '#a1b6c9';
    rect(box, fill);
  }
  label(-.1, 2.78, '药房');
  label(12.65, 4.42, '1 号床');
  label(12.65, -4.42, '2 号床');
  rect([-1.9,-3.45,-.9,-3.40], '#a2afc3');
  label(-1.4, -3.98, '1 米', '#a2afc3', 21);
  // Use the server's recorded odometry so refreshes and second tabs agree.
  for (const id of ids) {
    const trail = state.dogs?.[id]?.trail;
    if (trail) path(trail, mapColors[id] + 'b0', id === 'A' ? 9 : 5, false);
  }
  for (const id of ids) {
    const dog = state.dogs?.[id];
    if (dog?.route?.length) {
      const route = [[dog.x, dog.y], ...dog.route];
      path(route, '#142235', 10, true);
      path(route, mapColors[id], 5, true);
    }
  }
  // The H waiting point is at fleet_routes.HOLD. Draw markers over its outline.
  const amber = '#ffd18d';
  path([[2.58, 2.18], [2.58, 1.78], [2.88, 1.44]], amber, 2, false);
  ctx.beginPath();
  ctx.arc(X(3), Y(1.3), 11, 0, 2*Math.PI);
  ctx.strokeStyle = amber;
  ctx.lineWidth = 3;
  ctx.stroke();
  label(2.58, 2.47, 'H', amber, 27);
  for (const id of ids) {
    const dog = state.dogs?.[id];
    if (dog && Number.isFinite(dog.x) && Number.isFinite(dog.y)) marker(id, dog);
  }
}

function renderEvents() {
  const history = (state.events || []).slice(-80);
  const key = JSON.stringify([state.status, history]);
  if (lastEvents === key) return;
  lastEvents = key;
  const list = $('events');
  list.replaceChildren();
  for (const event of history.reverse()) {
    const li = document.createElement('li');
    const time = document.createElement('time');
    time.textContent = timestamp(event.t);
    const who = document.createElement('b');
    if (ids.includes(event.dog)) {
      who.className = 'dog-' + event.dog;
      who.textContent = event.dog + ' 号';
    } else who.textContent = '系统';
    li.append(time, who, String(event.message || ''));
    list.append(li);
  }
  if (!history.length) {
    const empty = document.createElement('li');
    empty.textContent = state.status === 'running' ? '等待第一条配送指令' : '正在获取场景状态';
    list.append(empty);
  }
}

function updateViewer() {
  const id = viewer.dataset.view, isMap = id === 'map';
  const image = viewer.querySelector('img'), big = viewer.querySelector('canvas');
  big.hidden = !isMap;
  image.hidden = isMap;
  if (isMap) {
    const context = big.getContext('2d');
    context.clearRect(0, 0, big.width, big.height);
    context.drawImage(map, 0, 0);
  } else {
    const key = viewer.dataset.proof;
    const src = key ? state.dogs?.[id]?.proof?.[key] : cards[id].frame.getAttribute('src');
    if (!src) return viewer.close();
    if (image.getAttribute('src') !== src) image.src = src;
  }
}

for (const button of document.querySelectorAll('[data-view]')) {
  button.addEventListener('click', () => {
    const view = viewer.dataset.view = button.dataset.view;
    const key = viewer.dataset.proof = button.dataset.proof || '';
    $('caption').textContent = view === 'map' ? '实时位置与路线' :
      '机器狗 ' + view + ' · ' + (proofTitles[key] || '实时画面');
    updateViewer();
    viewer.showModal();
  });
}
viewer.querySelector('button').onclick = () => viewer.close();

function display(next) {
  if ((state.run && next.run !== state.run) || next.sim_s < state.sim_s ||
      (next.status === 'starting' && state.status !== 'starting')) clearScene();
  state = next;
  $('connection').dataset.mode = state.status;
  $('connection').textContent = ({running: '仿真已连接', starting: '启动中', error: '仿真异常'})[state.status];
  $('time').textContent = timestamp(state.sim_s);
  if (!speedEditing && !sendingSpeed && state.rate) showRate(state.rate);
  $('lane').textContent = state.lane ? state.lane + ' 号' : state.status === 'running' ? '空闲' : '—';
  $('lane').className = state.lane ? 'dog-' + state.lane : '';
  $('available').textContent = state.available ?
    state.available.map(key => medicine[key]).join('　') || '暂无可用药瓶' : '正在获取库存';
  $('summary').textContent = ids.map(id => id + ' 号完成 ' + (state.dogs?.[id]?.completed || 0) + ' 单').join('　');
  ids.forEach(updateCard);
  updateControls();
  renderMap();
  renderEvents();
  if (viewer.open) updateViewer();
}

async function post(endpoint, payload) {
  const response = await fetch('/fleet/' + endpoint, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
    signal: AbortSignal.timeout(10000)
  });
  const result = await response.json();
  if (!response.ok || result.error) throw new Error(result.error || '服务拒绝了本次请求');
  return result;
}

async function sendOrder(id) {
  const c = cards[id];
  c.pending = true;
  message(c.warning, '');
  requestError = '';
  updateControls();
  try {
    await post('order', {dog: id, target: c.target.value, bed: c.bed.value});
  } catch (err) {
    message(c.warning, err.name === 'Error' ? err.message : '未收到确认，请先查看调度记录。');
  } finally {
    // Keep controls disabled until a snapshot requested after this reply arrives.
    requestGeneration++;
    c.pending = 'refresh';
  }
}

$('restart').onclick = async () => {
  if (!confirm('重置两只机器狗、床头柜和药台库存，开启新一轮仿真？')) return;
  resetting = true;
  requestError = '';
  updateControls();
  try {
    await post('reset', {});
    clearScene();
  } catch (err) {
    requestError = '重置未确认。' + err.message;
  } finally {
    requestGeneration++;
    resetting = false;
  }
};

function showRate(rate) {
  $('scale').value = rate;
  $('rate').value = Number(rate).toFixed(2);
}

async function changeRate(rate) {
  speedEditing = false;
  if (!Number.isFinite(rate) || rate < .10 || rate > 4) {
    showRate(state.rate || 1);
    requestError = '倍速范围为 0.10 到 4.00。';
    updateControls();
    return;
  }
  nextSpeed = Math.round(rate * 100) / 100;
  showRate(nextSpeed);
  if (sendingSpeed) return;
  sendingSpeed = true;
  try {
    while (nextSpeed !== undefined) {
      const requested = nextSpeed;
      nextSpeed = undefined;
      requestError = '';
      await post('speed', {rate: requested});
      requestGeneration++;
    }
  } catch (err) {
    requestError = '调速未确认。' + err.message;
  } finally {
    sendingSpeed = false;
    updateControls();
  }
}

$('scale').oninput = event => {speedEditing = true; showRate(event.target.valueAsNumber)};
$('scale').onchange = event => changeRate(event.target.valueAsNumber);
$('scale').onblur = () => {speedEditing = false};
$('rate').onfocus = () => {speedEditing = true};
$('rate').onblur = () => {speedEditing = false};
$('rate').onchange = event => changeRate(event.target.valueAsNumber);
$('rate').onkeydown = event => {if (event.key === 'Enter') event.target.blur()};
$('one').onclick = () => changeRate(1);

async function poll() {
  const generation = requestGeneration;
  try {
    const response = await fetch('/fleet/state', {cache: 'no-store', signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error('仿真服务连接失败');
    const next = await response.json();
    if (generation !== requestGeneration || resetting) return;
    for (const card of Object.values(cards)) {
      if (card.pending === 'refresh') card.pending = false;
    }
    online = true;
    display(next);
  } catch (err) {
    online = false;
    $('connection').dataset.mode = 'error';
    $('connection').textContent = '连接中断，重试中';
    updateControls();
    console.warn(err);
  } finally {
    const delay = document.hidden ? 1000 : !online ? 1100 : state.status === 'running' ? 160 : 450;
    setTimeout(poll, delay);
  }
}
poll();
