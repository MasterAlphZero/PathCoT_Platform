'use strict';
const $ = (id) => document.getElementById(id);
const state = {
  image: null,
  imageData: null,
  name: '',
  zoom: 1,
  selecting: false,
  region: null,
  start: null,
  result: null,
  history: [],
  examples: [],
  busy: false,
  conversation: [],
  health: null,
  thinking: true
};
let toastTimer;
function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($('toast').hidden = true), 7000);
}
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
async function api(path, payload) {
  const response = await fetch(
    path,
    payload === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        }
  );
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('服务没有返回有效数据，请检查后端。');
  }
  if (!response.ok || !data.success) throw new Error(data.error || '请求失败');
  return data;
}
function switchView(view) {
  document.querySelectorAll('.view').forEach((e) => (e.hidden = e.id !== `view-${view}`));
  document
    .querySelectorAll('[data-view]')
    .forEach((e) => e.classList.toggle('active', e.dataset.view === view));
  $('viewName').textContent = {
    workspace: '主页',
    examples: '示例图像库',
    history: '分析记录',
    method: '方法与实验',
    settings: '模型与运行状态'
  }[view];
  if (view === 'history') renderHistory();
  if (view === 'settings') refreshHealth();
  if (view === 'workspace') requestAnimationFrame(draw);
}
document
  .querySelectorAll('[data-view]')
  .forEach((e) => (e.onclick = () => switchView(e.dataset.view)));
document.querySelector('.brand').onclick = (e) => {
  e.preventDefault();
  switchView('workspace');
};
async function refreshHealth() {
  try {
    state.health = await api('/api/health');
    $('healthBadge').textContent = state.health.model_ready ? 'LLaVA 已就绪' : 'LLaVA 未连接';
    $('healthBadge').classList.toggle('ready', state.health.model_ready);
    const dl = $('modelDetails');
    dl.replaceChildren();
    [
      ['模型状态', state.health.model_ready ? '已就绪' : '尚未连接'],
      ['权重名称', state.health.model],
      ['模型接口', state.health.model_url],
      ['当前模式', $('mode').value === 'demo' ? '演示模式' : 'LLaVA 真实推理']
    ].forEach(([k, v]) => dl.append(el('dt', k), el('dd', v)));
  } catch (e) {
    $('healthBadge').textContent = 'Web 服务连接失败';
    toast(e.message);
  }
}
$('healthBadge').onclick = () => switchView('settings');
$('refreshHealth').onclick = refreshHealth;
$('mode').onchange = () => {
  const demo = $('mode').value === 'demo';
  $('modeTitle').textContent = demo ? '演示模式' : 'LLaVA 真实推理';
  $('modeDescription').textContent = demo
    ? '体验对话与思考流程。此模式未运行模型，不产生诊断。'
    : '使用本地 LLaVA 模型，分阶段生成分析摘要与回答。';
  state.conversation = [];
  if (!demo && !state.health?.model_ready)
    toast('请从“模型与运行状态”复制启动命令，模型就绪后再分析。');
};
function setThinking(value) {
  state.thinking = value;
  $('thinkingToggle').classList.toggle('active', value);
  $('thinkingToggle').setAttribute('aria-pressed', String(value));
  $('thinkingHint').textContent = value ? '先展示分析过程，再给出回答' : '直接根据图像回答';
  $('variant').value = value ? 'full' : 'direct';
  $('variant').hidden = !value;
  state.conversation = [];
}
$('thinkingToggle').onclick = () => {
  if (!state.busy) setThinking(!state.thinking);
};
$('variant').onchange = () => {
  state.thinking = $('variant').value !== 'direct';
  $('thinkingToggle').classList.toggle('active', state.thinking);
  $('thinkingToggle').setAttribute('aria-pressed', String(state.thinking));
  $('thinkingHint').textContent = state.thinking
    ? ($('variant').value === 'order_mean' ? '只评估当前选择题，不使用历史对话' : '先展示分析过程，再给出回答')
    : '直接根据图像回答';
  state.conversation = [];
};
const welcomeTemplate = $('chatWelcome').cloneNode(true);
function resetOutput() {
  state.result = null;
  state.conversation = [];
  $('chatMessages').replaceChildren(welcomeTemplate.cloneNode(true));
}
async function loadImage(data, name) {
  if (state.busy) return;
  const result = await api('/api/preview', { image: data });
  const image = new Image();
  await new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error('浏览器预览失败'));
    image.src = result.image;
  });
  Object.assign(state, {
    image,
    imageData: result.image,
    name,
    region: null,
    start: null,
    zoom: 1,
    selecting: false
  });
  $('selectRegion').classList.remove('active');
  $('selectRegion').setAttribute('aria-pressed', 'false');
  $('imageCanvas').style.cursor = 'default';
  $('dropZone').hidden = true;
  $('viewer').hidden = false;
  $('imageName').textContent = name;
  $('imageSize').textContent = `${image.naturalWidth} × ${image.naturalHeight} px`;
  $('caseTitle').textContent = name;
  $('caseCode').textContent = new Date().toLocaleDateString('zh-CN');
  resetOutput();
  draw();
}
function fileData(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error('读取文件失败'));
    r.readAsDataURL(file);
  });
}
async function openFile(file) {
  if (!file || state.busy) return;
  if (file.size > 16 * 1024 * 1024) {
    toast('图像不能超过 16 MB');
    return;
  }
  try {
    await loadImage(await fileData(file), file.name);
  } catch (e) {
    toast(e.message);
  }
  $('fileInput').value = '';
}
$('fileInput').onchange = (e) => openFile(e.target.files[0]);
$('dropZone').onclick = (e) => {
  if (e.target.id !== 'loadExample') $('fileInput').click();
};
$('dropZone').onkeydown = (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target === $('dropZone')) {
    e.preventDefault();
    $('fileInput').click();
  }
};
['dragenter', 'dragover'].forEach((type) =>
  $('dropZone').addEventListener(type, (e) => {
    e.preventDefault();
    $('dropZone').classList.add('drag');
  })
);
['dragleave', 'drop'].forEach((type) =>
  $('dropZone').addEventListener(type, (e) => {
    e.preventDefault();
    $('dropZone').classList.remove('drag');
    if (type === 'drop') openFile(e.dataTransfer.files[0]);
  })
);
function geometry() {
  const b = $('canvasWrap').getBoundingClientRect(),
    i = state.image,
    scale = Math.min(b.width / i.naturalWidth, b.height / i.naturalHeight) * 0.9 * state.zoom;
  return {
    width: b.width,
    height: b.height,
    scale,
    x: (b.width - i.naturalWidth * scale) / 2,
    y: (b.height - i.naturalHeight * scale) / 2
  };
}
function draw() {
  if (!state.image || $('view-workspace').hidden || $('viewer').hidden) return;
  const canvas = $('imageCanvas'),
    g = geometry(),
    dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(g.width * dpr);
  canvas.height = Math.round(g.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.drawImage(
    state.image,
    g.x,
    g.y,
    state.image.naturalWidth * g.scale,
    state.image.naturalHeight * g.scale
  );
  if (state.region) {
    const r = state.region;
    ctx.strokeStyle = '#1890ff';
    ctx.lineWidth = 2;
    ctx.fillStyle = '#1890ff22';
    ctx.fillRect(
      g.x + r.x1 * g.scale,
      g.y + r.y1 * g.scale,
      (r.x2 - r.x1) * g.scale,
      (r.y2 - r.y1) * g.scale
    );
    ctx.strokeRect(
      g.x + r.x1 * g.scale,
      g.y + r.y1 * g.scale,
      (r.x2 - r.x1) * g.scale,
      (r.y2 - r.y1) * g.scale
    );
  }
  $('zoomLabel').textContent = `${Math.round(state.zoom * 100)}%`;
  $('regionInfo').textContent = state.region
    ? `选区 (${state.region.x1}, ${state.region.y1}) - (${state.region.x2}, ${state.region.y2}) · 原图像素`
    : '状态：图像已就绪，可开始对话或选择局部区域';
}
new ResizeObserver(draw).observe($('canvasWrap'));
$('zoomIn').onclick = () => {
  state.zoom = Math.min(5, state.zoom * 1.25);
  draw();
};
$('zoomOut').onclick = () => {
  state.zoom = Math.max(0.5, state.zoom / 1.25);
  draw();
};
$('fitImage').onclick = () => {
  state.zoom = 1;
  draw();
};
$('clearRegion').onclick = () => {
  if (state.busy) return;
  state.region = null;
  state.conversation = [];
  draw();
};
$('selectRegion').onclick = () => {
  if (state.busy) return;
  if (!state.image) {
    toast('请先上传图像。');
    return;
  }
  state.selecting = !state.selecting;
  $('selectRegion').classList.toggle('active', state.selecting);
  $('selectRegion').setAttribute('aria-pressed', String(state.selecting));
  $('imageCanvas').style.cursor = state.selecting ? 'crosshair' : 'default';
};
function imagePoint(e) {
  const g = geometry(),
    b = $('imageCanvas').getBoundingClientRect();
  return {
    x: Math.round(
      Math.max(0, Math.min(state.image.naturalWidth, (e.clientX - b.left - g.x) / g.scale))
    ),
    y: Math.round(
      Math.max(0, Math.min(state.image.naturalHeight, (e.clientY - b.top - g.y) / g.scale))
    )
  };
}
$('imageCanvas').onpointerdown = (e) => {
  if (!state.selecting || state.busy) return;
  state.start = imagePoint(e);
  $('imageCanvas').setPointerCapture(e.pointerId);
};
$('imageCanvas').onpointermove = (e) => {
  if (!state.start) return;
  const p = imagePoint(e),
    s = state.start;
  state.region = {
    x1: Math.min(p.x, s.x),
    y1: Math.min(p.y, s.y),
    x2: Math.max(p.x, s.x),
    y2: Math.max(p.y, s.y)
  };
  draw();
};
function finishRegion() {
  if (!state.start) return;
  state.start = null;
  state.conversation = [];
  if (
    state.region &&
    (state.region.x1 === state.region.x2 || state.region.y1 === state.region.y2)
  ) {
    state.region = null;
    toast('请拖动鼠标框选一个有面积的区域。');
  }
  draw();
}
$('imageCanvas').onpointerup = finishRegion;
$('imageCanvas').onpointercancel = finishRegion;
document.querySelectorAll('[data-question]').forEach(
  (e) =>
    (e.onclick = () => {
      $('question').value = e.dataset.question;
      $('question').focus();
    })
);
function setBusy(value) {
  state.busy = value;
  [
    'analyze',
    'fileInput',
    'mode',
    'variant',
    'question',
    'newSession',
    'thinkingToggle',
    'clearChat',
    'describeImage'
  ].forEach((id) => ($(id).disabled = value));
  $('analyze').textContent = value ? '生成中…' : '发送';
}
function chatScroll() {
  const box = $('chatMessages');
  box.scrollTop = box.scrollHeight;
}
function createTurn(question, thinking, mode) {
  $('chatWelcome')?.remove();
  const user = el('div', undefined, 'chat-turn user-turn');
  user.append(el('div', '你', 'message-author'), el('div', question, 'user-bubble'));
  const assistant = el('article', undefined, 'chat-turn assistant-turn');
  assistant.append(
    el('div', `✧ PathCoT · ${mode === 'demo' ? '演示模式' : 'LLaVA'}`, 'message-author')
  );
  const detail = el('details', undefined, 'thinking-box'),
    summary = el('summary', mode === 'demo' ? '演示分析流程（未调用模型）' : '正在思考…'),
    steps = el('div', undefined, 'thinking-steps');
  detail.open = true;
  detail.append(summary, steps);
  if (thinking) assistant.append(detail);
  const status = el('div', thinking ? '正在准备图像分析…' : '正在生成回答…', 'message-status');
  assistant.append(status);
  const answer = el('div', undefined, 'assistant-answer');
  answer.hidden = true;
  assistant.append(answer);
  $('chatMessages').append(user, assistant);
  chatScroll();
  return { assistant, detail, summary, steps, status, answer, thinking, mode };
}
function addStage(turn, stage) {
  if (!turn.thinking) return;
  const block = el('div', undefined, 'thinking-step');
  block.append(el('strong', stage.title), el('p', stage.text));
  turn.steps.append(block);
  turn.status.textContent = `已完成：${stage.title}`;
  chatScroll();
}
function finishTurn(turn, r) {
  turn.status.remove();
  turn.answer.hidden = false;
  turn.answer.textContent = r.answer;
  turn.summary.textContent =
    r.mode === 'demo'
      ? '演示流程已完成 · 未调用模型'
      : `已完成思考 · ${Number(r.elapsed_seconds).toFixed(1)} 秒`;
  turn.detail.open = false;
  const meta = el(
    'div',
    `${r.mode === 'demo' ? '演示输出' : r.model} · ${r.model_calls} 次模型调用 · ${r.region ? '局部区域' : '全图'} · ${Number(r.elapsed_seconds).toFixed(2)} s`,
    'message-meta'
  );
  const actions = el('div', undefined, 'message-actions');
  const json = el('button', '导出 JSON'),
    print = el('button', '导出分析记录');
  json.onclick = () =>
    download(`pathcot-${r.id}.json`, JSON.stringify(r, null, 2), 'application/json');
  print.onclick = () => exportRecord(r);
  actions.append(json, print);
  turn.assistant.append(meta, actions);
  chatScroll();
}
async function readStream(payload, onEvent) {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || '分析请求失败');
  }
  if (!response.body) throw new Error('浏览器不支持流式响应。');
  const reader = response.body.getReader(),
    decoder = new TextDecoder();
  let buffer = '',
    hasResult = false,
    errorMessage = '';
  function consume() {
    let end;
    while ((end = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = block
        .split('\n')
        .find((l) => l.startsWith('event:'))
        ?.slice(6)
        .trim();
      const data = block
        .split('\n')
        .filter((l) => l.startsWith('data:'))
        .map((l) => l.slice(5).trim())
        .join('\n');
      if (!event || !data) continue;
      const value = JSON.parse(data);
      if (event === 'result') hasResult = true;
      if (event === 'error') errorMessage = value.error;
      onEvent(event, value);
    }
  }
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      consume();
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    consume();
  }
  if (errorMessage) throw new Error(errorMessage);
  if (!hasResult) throw new Error('连接已中断，未收到完整回答。');
}
async function analyze() {
  if (state.busy) return;
  if (!state.imageData) {
    toast('请先上传一张病理图像。');
    return;
  }
  const question = $('question').value.trim();
  if (!question) {
    toast('请输入你的问题。');
    $('question').focus();
    return;
  }
  const mode = $('mode').value,
    variant = state.thinking ? $('variant').value : 'direct',
    thinking = variant !== 'direct';
  const turn = createTurn(question, thinking, mode);
  setBusy(true);
  let result;
  try {
    await readStream(
      {
        image: state.imageData,
        question,
        mode,
        variant,
        region: state.region,
        history: variant === 'order_mean' ? [] : state.conversation.slice(-6)
      },
      (event, data) => {
        if (event === 'progress') {
          turn.status.textContent = thinking
            ? `正在思考 · 第 ${data.call} 次模型调用`
            : '正在根据图像生成回答…';
        }
        if (event === 'stage') addStage(turn, data);
        if (event === 'result') {
          result = { ...data, file_name: state.name };
          finishTurn(turn, result);
        }
      }
    );
    state.result = result;
    state.conversation.push(
      { role: 'user', content: question },
      { role: 'assistant', content: result.answer }
    );
    state.conversation = state.conversation.slice(-6);
    saveRecord(result);
    $('question').value = '';
  } catch (e) {
    turn.status.textContent = e.message;
    turn.status.classList.add('error');
    turn.summary.textContent = '分析未完成';
    toast(e.message);
  } finally {
    setBusy(false);
    chatScroll();
  }
}
$('analyze').onclick = analyze;
$('question').onkeydown = (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    analyze();
  }
};
$('describeImage').onclick = () => {
  $('question').value = '请描述这张病理图像中可观察的细胞与组织特征，并说明证据不足的内容。';
  analyze();
};
$('clearChat').onclick = () => {
  if (!state.busy) resetOutput();
};
function saveRecord(r) {
  state.history.unshift(r);
  state.history = state.history.slice(0, 30);
  try {
    localStorage.setItem('pathcot-history-v2', JSON.stringify(state.history));
  } catch {
    toast('浏览器存储空间不足，本次输出仍可导出。');
  }
}
function renderHistory() {
  $('historyList').replaceChildren();
  if (!state.history.length) {
    $('historyList').append(el('div', '暂无分析记录，完成对话后可在这里查看。', 'history-empty'));
    return;
  }
  state.history.forEach((r) => {
    const row = el('article', undefined, 'history-row'),
      info = el('div');
    const flow = { direct: '直接回答', full: '完整 PathCoT', no_checker: '不使用复核', order_mean: '换序复核' };
    info.append(
      el('h3', r.question.length > 65 ? r.question.slice(0, 65) + '…' : r.question),
      el(
        'p',
        `${new Date(r.created_at).toLocaleString('zh-CN')} · ${r.mode === 'demo' ? '演示模式' : (flow[r.variant] || 'LLaVA 推理')} · ${r.file_name || '图像'}`
      )
    );
    const button = el('button', '查看对话', 'button secondary');
    button.onclick = () => {
      if (state.busy) {
        toast('请等待当前分析完成。');
        return;
      }
      resetOutput();
      state.result = r;
      state.image = null;
      state.imageData = null;
      state.region = null;
      $('viewer').hidden = true;
      $('dropZone').hidden = false;
      $('caseTitle').textContent = r.file_name || '历史图像';
      $('regionInfo').textContent = '历史对话不保存原始图像，请重新上传后提问。';
      const turn = createTurn(r.question, r.variant !== 'direct', r.mode);
      r.stages.forEach((s) => addStage(turn, s));
      finishTurn(turn, r);
      switchView('workspace');
    };
    row.append(info, button);
    $('historyList').append(row);
  });
}
$('clearHistory').onclick = () => {
  state.history = [];
  localStorage.removeItem('pathcot-history-v2');
  renderHistory();
  toast('本浏览器的分析记录已清空。');
};
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type })),
    a = el('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function escapeHtml(text) {
  return String(text).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]
  );
}
function exportRecord(r) {
  const body = [
    '<!doctype html>',
    '<html lang="zh-CN">',
    '<meta charset="utf-8">',
    '<title>PathCoT 分析记录</title>',
    '<style>',
    "body{font-family:'Microsoft YaHei',sans-serif;max-width:800px;margin:40px auto;",
    'color:#253c45;font-size:14px;line-height:1.9}',
    'pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}',
    'h1{font-size:25px}h2{font-size:17px}small{color:#71838c}',
    '@media print{button{display:none}body{margin:0}}',
    '</style>',
    '<h1>PathCoT 图像分析记录</h1>',
    `<small>${escapeHtml(r.mode === 'demo' ? '演示输出，未运行模型' : 'LLaVA 模型输出')}`,
    ` · ${escapeHtml(r.created_at)}`,
    `<br>图像：${escapeHtml(r.file_name || '未记录')}`,
    ` · 选区：${escapeHtml(JSON.stringify(r.region))}</small>`,
    `<h2>问题</h2><pre>${escapeHtml(r.question)}</pre>`,
    ...r.stages.map(
      (stage) => `<h2>${escapeHtml(stage.title)}</h2><pre>${escapeHtml(stage.text)}</pre>`
    ),
    `<h2>回答</h2><pre>${escapeHtml(r.answer)}</pre>`,
    '<p><small>研究演示用途，需要专业复核。本记录不是课程报告。</small></p>',
    '<button onclick="window.print()">打印 / 另存为 PDF</button>',
    '</html>'
  ].join('');
  download(`pathcot-${r.id}.html`, body, 'text/html');
  toast('已导出分析记录，打开 HTML 后可打印为 PDF。');
}
$('newSession').onclick = () => {
  if (state.busy) return;
  Object.assign(state, { image: null, imageData: null, region: null, start: null, name: '' });
  $('viewer').hidden = true;
  $('dropZone').hidden = false;
  $('question').value = '';
  $('caseTitle').textContent = '未选择病理图像';
  $('caseCode').textContent = '新建分析';
  $('regionInfo').textContent = '状态：等待上传图像';
  resetOutput();
};
async function useExample(s) {
  if (state.busy) {
    toast('请等待当前分析完成。');
    return;
  }
  try {
    const response = await fetch(s.url);
    if (!response.ok) throw new Error('示例图像读取失败');
    await loadImage(await fileData(await response.blob()), s.file);
    $('question').value = s.question;
    switchView('workspace');
  } catch (e) {
    toast(e.message);
  }
}
async function loadExamples() {
  try {
    state.examples = (await api('/api/examples')).examples;
    $('exampleCount').textContent = state.examples.length;
    $('exampleCount').hidden = state.examples.length === 0;
    const grid = $('examplesGrid');
    grid.replaceChildren();
    state.examples.forEach((s) => {
      const a = el('article', undefined, 'panel example-card'),
        img = el('img');
      img.src = s.url;
      img.alt = s.title;
      const b = el('div', undefined, 'example-body');
      b.append(el('h2', s.title), el('p', s.question), el('small', s.reference_source));
      if (s.reference) {
        const d = el('details');
        d.append(el('summary', '查看已有参考文本'), el('p', s.reference));
        b.append(d);
      } else b.append(el('p', '此示例没有参考答案。当前提供区域裁剪问答，不提供分割掩膜。'));
      const button = el('button', '在工作台打开', 'button secondary');
      button.onclick = () => useExample(s);
      b.append(button);
      a.append(img, b);
      grid.append(a);
    });
  } catch (e) {
    toast(e.message);
  }
}
$('loadExample').onclick = (e) => {
  e.stopPropagation();
  if (state.examples.length) useExample(state.examples[0]);
  else toast('示例尚未加载，请检查后端连接。');
};
try {
  const stored = JSON.parse(localStorage.getItem('pathcot-history-v2') || '[]');
  state.history = Array.isArray(stored)
    ? stored
        .filter(
          (r) =>
            r &&
            typeof r.answer === 'string' &&
            typeof r.question === 'string' &&
            Array.isArray(r.stages)
        )
        .slice(0, 30)
    : [];
} catch {
  state.history = [];
}
refreshHealth();
loadExamples();
