const state = {
  sessionId: `uq-study-${crypto.randomUUID()}`,
  busy: false,
  files: [],
  course: '',
  mode: 'rag',
  showAllFiles: false,
};

// 网页由 RAG 提供；Agent 请求直接发送到独立的 8001 服务，避免 RAG 反向代理 Agent。
const AGENT_API_BASE_URL = `${window.location.protocol}//${window.location.hostname}:8001`;

const welcomeMarkup = document.querySelector('#chat-messages').innerHTML;
const searchInput = document.querySelector('#file-search');
const courseFilters = document.querySelector('.course-filters');
function courseOf(filename) {
  return filename.toUpperCase().match(/(?:^|[^A-Z0-9])([A-Z]{4}\d{4})(?=[^A-Z0-9]|$)/)?.[1] || '';
}
function renderCourses() {
  const courses = [...new Set(state.files.map(file => courseOf(file.filename)).filter(Boolean))].sort();
  if (!courses.includes(state.course)) state.course = '';
  courseFilters.innerHTML = ['', ...courses].map(course => {
    const count = course ? state.files.filter(file => courseOf(file.filename) === course).length : state.files.length;
    return `<button class="${state.course === course ? 'active' : ''}" data-course="${course}" aria-pressed="${state.course === course}">${course || '全部'} <span>${count}</span></button>`;
  }).join('');
  const cards = document.querySelector('#course-cards');
  const subjects = {DECO6500:'系统思维与设计', INFS7203:'数据挖掘', INFS7410:'信息检索', REIT6811:'研究方法'};
  if (cards) cards.innerHTML = courses.map((course, index) => `<button class="course-pill tone-${index % 4}" data-open-course="${course}"><i></i><strong>${course}</strong><span>${subjects[course] || '课程资料'}</span><b>${state.files.filter(file => courseOf(file.filename) === course).length} 份</b></button>`).join('');
}
function fileTitle(filename) {
  return filename.replace(/\.(md|txt|pdf)$/i, '').replace(/^[A-Za-z]{4}\d{4}[_ -]*/, '').replace(/(Week|Lecture)(\d+)/g, '$1 $2 ·').replaceAll('_', ' ');
}
// 已完成的文件不显示状态；处理中、失败等状态在文件信息后面标出。
function fileStatusLabel(status) {
  const labels = { processing: '处理中', failed: '处理失败', deleting: '删除中', delete_failed: '删除失败' };
  return labels[status] ? ` · ${labels[status]}` : '';
}

function renderFiles() {
  const term = searchInput.value.trim().toLowerCase();
  const matched = state.files.filter(file => file.filename.toLowerCase().includes(term) && (!state.course || courseOf(file.filename) === state.course));
  const collapsed = !state.showAllFiles && !state.course && !term;
  const files = collapsed ? matched.slice(0, 6) : matched;
  const rows = files.map(file => `<div class="file-row"><span class="file-icon type-${escapeHtml((file.filename.split('.').pop() || 'txt').toLowerCase())}">${(file.filename.split('.').pop() || 'txt').toUpperCase()}</span><div class="file-info"><div class="file-name" title="${escapeHtml(file.filename)}">${escapeHtml(fileTitle(file.filename))}</div><div class="file-meta">${courseOf(file.filename)} · ${formatSize(file.file_size)}${fileStatusLabel(file.status)}</div></div><button class="delete-file" type="button" data-file-id="${escapeHtml(file.file_id)}" data-filename="${escapeHtml(file.filename)}" aria-label="删除 ${escapeHtml(file.filename)}">×</button></div>`).join('');
  const more = collapsed && matched.length > files.length ? `<button class="show-all-files" type="button" data-toggle-files>查看全部 ${matched.length} 份资料 ↓</button>` : '';
  elements.fileList.innerHTML = rows ? rows + more : '<p class="muted">没有匹配的资料。试试其他课程或文件名。</p>';
}

function renderSuggestions() {
  const deadline = new Date(Date.now() + 42 * 86400000).toISOString().slice(0, 10);
  const items = state.mode === 'agent' ? [
    ['☷', '列出已有计划', '列出我已经保存的学习计划'],
    ['✦', '制定复习计划', `为 INFS7410 制定复习计划，截止日期 ${deadline}，每天学习 2 小时。`],
    ['↗', '读取课程计划', '读取 INFS7410 已保存的学习计划'],
  ] : [
    ['▦', '理清课程要求', 'INFS7410 的 Weekly quizzes 如何计分？'],
    ['✧', '把概念讲明白', '根据我上传的资料，解释 RAG 的检索阶段，并注明来源。'],
    ['☰', '整理复习重点', '根据 INFS7410 资料整理本周复习重点，并注明来源。'],
  ];
  const box = document.querySelector('#suggestions');
  // 对话开始后欢迎页已被移除，此时切换模式不需要刷新推荐问题。
  if (!box) return;
  box.innerHTML = items.map(([icon, title, question], index) => `<button class="suggestion" data-suggestion-mode="${state.mode}" data-question="${escapeHtml(question)}"><span class="suggestion-icon ${['violet', 'peach', 'green'][index]}">${icon}</span><strong>${title}<span>↗</span></strong><p>${escapeHtml(question)}</p></button>`).join('');
  document.querySelector('#suggestion-title').textContent = state.mode === 'agent' ? '交给 Agent 完成' : '从一个好问题开始';
  document.querySelector('#suggestion-hint').textContent = state.mode === 'agent' ? '选择一个任务示例' : '选择灵感，开始提问';
}

const elements = {
  fileInput: document.querySelector('#file-input'),
  dropZone: document.querySelector('#drop-zone'),
  fileList: document.querySelector('#file-list'),
  fileCount: document.querySelector('#file-count'),
  status: document.querySelector('#service-status'),
  messages: document.querySelector('#chat-messages'),
  form: document.querySelector('#chat-form'),
  question: document.querySelector('#question-input'),
  send: document.querySelector('#send-button'),
  toast: document.querySelector('#toast'),
  newChat: document.querySelector('#new-chat'),
};

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add('show');
  window.setTimeout(() => elements.toast.classList.remove('show'), 3000);
}

function escapeHtml(value) {
  return value.replace(/[&<>'"]/g, (character) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#039;', '"': '&quot;',
  }[character]));
}

// 轻量 Markdown 渲染：先整体转义 HTML（防止注入），再把常见语法转换成带样式的标签。
// 支持：标题、加粗、行内代码、无序/有序列表、引用、分隔线、管道表格、代码块、$$ 公式块。
function renderInline(text) {
  return text
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\$([^$\n]+)\$/g, '<code class="math">$1</code>');
}

function renderMarkdown(raw) {
  const lines = escapeHtml(raw || '').replace(/\r\n/g, '\n').split('\n');
  const html = [];
  let paragraph = [];
  let list = null;
  const flushParagraph = () => {
    if (paragraph.length) html.push(`<p>${paragraph.map(renderInline).join('<br>')}</p>`);
    paragraph = [];
  };
  const flushList = () => {
    if (list) html.push(`<${list.tag}>${list.items.map(item => `<li>${renderInline(item)}</li>`).join('')}</${list.tag}>`);
    list = null;
  };
  const flushAll = () => { flushParagraph(); flushList(); };
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const trimmed = line.trim();
    if (trimmed.startsWith('```')) {
      flushAll();
      const code = [];
      for (index += 1; index < lines.length && !lines[index].trim().startsWith('```'); index += 1) code.push(lines[index]);
      html.push(`<pre><code>${code.join('\n')}</code></pre>`);
      continue;
    }
    if (trimmed.startsWith('$$')) {
      flushAll();
      const formula = [trimmed.replace(/^\$\$/, '')];
      while (!formula[formula.length - 1].trim().endsWith('$$') && index + 1 < lines.length) formula.push(lines[++index]);
      html.push(`<div class="math-block">${formula.join('\n').replace(/\$\$\s*$/, '').trim()}</div>`);
      continue;
    }
    if (/^\|.*\|$/.test(trimmed) && index + 1 < lines.length && /^\|?[\s:-]+\|[\s|:-]*$/.test(lines[index + 1].trim())) {
      flushAll();
      const cells = row => row.trim().replace(/^\||\|$/g, '').split('|').map(cell => renderInline(cell.trim()));
      const head = cells(trimmed);
      const body = [];
      for (index += 2; index < lines.length && /^\|.*\|$/.test(lines[index].trim()); index += 1) body.push(cells(lines[index]));
      index -= 1;
      html.push(`<div class="table-wrap"><table><thead><tr>${head.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${body.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`);
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) { flushAll(); html.push('<hr>'); continue; }
    const heading = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (heading) { flushAll(); html.push(`<h4>${renderInline(heading[2])}</h4>`); continue; }
    const bullet = trimmed.match(/^(?:[-*•]|[➢▪])\s+(.*)$/);
    const ordered = trimmed.match(/^\d+[.)、]\s+(.*)$/);
    if (bullet || ordered) {
      flushParagraph();
      const tag = bullet ? 'ul' : 'ol';
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push((bullet || ordered)[1]);
      continue;
    }
    if (trimmed.startsWith('&gt;')) { flushAll(); html.push(`<blockquote>${renderInline(trimmed.replace(/^&gt;\s?/, ''))}</blockquote>`); continue; }
    if (!trimmed) { flushAll(); continue; }
    if (list && /^\s{2,}/.test(line)) { list.items[list.items.length - 1] += `<br>${trimmed}`; continue; }
    flushList();
    paragraph.push(trimmed);
  }
  flushAll();
  return html.join('');
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

async function checkHealth() {
  try {
    const [ragResponse, agentResponse] = await Promise.all([fetch('/health'), fetch(`${AGENT_API_BASE_URL}/health`)]);
    if (!ragResponse.ok) throw new Error();
    const agentOnline = agentResponse.ok;
    elements.status.textContent = agentOnline ? 'RAG 与 Agent 均已连接' : 'RAG 正常 · Agent 离线';
    document.querySelector('#connection-chip').textContent = agentOnline ? '双服务已连接' : 'RAG 已连接';
    document.querySelector('#connection-chip').classList.add('connected');
    document.querySelector('.sidebar-footer').classList.add('connected');
  } catch {
    elements.status.textContent = '服务暂时无法连接';
    document.querySelector('#connection-chip').textContent = '连接异常';
  }
}

async function loadFiles() {
  try {
    const files = [];
    let page = 1;
    let total = 0;
    do {
      const response = await fetch(`/api/knowledge/files?page=${page}&page_size=100`);
      if (!response.ok) throw new Error('无法读取文件列表');
      const data = await response.json();
      total = data.total;
      files.push(...data.items);
      if (!data.items.length) break;
      page += 1;
    } while (files.length < total);
    elements.fileCount.textContent = files.length;
    state.files = files;
    renderCourses();
    renderFiles();
  } catch (error) {
    elements.fileList.innerHTML = '<p class="muted">文件列表加载失败，请检查后端服务。</p>';
  }
}

async function uploadFile(file) {
  if (!file) return;
  const extension = file.name.split('.').pop().toLowerCase();
  if (!['md', 'txt', 'pdf'].includes(extension)) {
    showToast('当前仅支持 .md、.txt 和 .pdf 文件');
    return;
  }
  const data = new FormData();
  data.append('file', file);
  elements.dropZone.classList.add('drag-over');
  try {
    const response = await fetch('/api/knowledge/upload', { method: 'POST', body: data });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || '上传失败');
    showToast(result.message);
    await loadFiles();
    // 202 表示已接收、正在后台解析和入库：按 file_id 轮询，直到完成或失败。
    if (result.status === 'processing') {
      const record = await waitForProcessing(result.file_id);
      showToast(record.status === 'completed'
        ? `「${fileTitle(record.filename)}」已写入知识库（${record.chunk_count} 个片段）`
        : `「${fileTitle(record.filename)}」处理失败：${record.error_message || '请稍后重试'}`);
      await loadFiles();
    }
  } catch (error) {
    showToast(error.message);
  } finally {
    elements.dropZone.classList.remove('drag-over');
    elements.fileInput.value = '';
  }
}

// 每 1.5 秒查询一次处理状态，最多等 5 分钟（大 PDF 的解析和向量化可能较慢）。
async function waitForProcessing(fileId) {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    await new Promise(resolve => setTimeout(resolve, 1500));
    const response = await fetch(`/api/knowledge/files/${encodeURIComponent(fileId)}`);
    if (!response.ok) throw new Error('无法查询处理进度');
    const record = await response.json();
    if (record.status !== 'processing') return record;
  }
  throw new Error('处理时间较长，请稍后刷新资料列表查看结果');
}

// 来源卡片（参考 Perplexity 的编号来源）：序号、文件标题、课程与页码、正文摘录；
// 悬停显示 rerank 相关度和完整文件名，便于用户核对出处。
function sourceCard(source, index) {
  const pages = Number.isInteger(source.page_start)
    ? `第 ${source.page_start}${source.page_end > source.page_start ? `–${source.page_end}` : ''} 页`
    : '';
  const meta = [courseOf(source.filename), pages].filter(Boolean).join(' · ');
  const tooltip = [
    source.filename,
    typeof source.relevance_score === 'number' ? `相关度 ${source.relevance_score.toFixed(2)}` : '',
  ].filter(Boolean).join('\n');
  return `<div class="source-card" title="${escapeHtml(tooltip)}"><span class="source-index">${index + 1}</span><div class="source-body"><span class="source-name">${escapeHtml(fileTitle(source.filename) || source.filename)}</span>${meta ? `<span class="source-meta">${escapeHtml(meta)}</span>` : ''}${source.excerpt ? `<p class="source-excerpt">${escapeHtml(source.excerpt.replace(/^#+\s*/, ''))}</p>` : ''}</div></div>`;
}

function sourceSection(sources) {
  return `<div class="source-list"><strong>参考资料 · ${sources.length} 个来源</strong><div class="source-grid">${sources.map(sourceCard).join('')}</div></div>`;
}

function addMessage(role, text, sources = [], lowRelevance = false) {
  const article = document.createElement('article');
  article.className = `message ${role}`;
  const sourceMarkup = role === 'assistant' && sources.length ? sourceSection(sources) : '';
  const relevanceNote = role === 'assistant' && lowRelevance
    ? '<p class="low-relevance-note">检索到的资料与问题的相关度较低，回答可能不完整，请核对原始资料。</p>'
    : '';
  const body = role === 'assistant' ? `<div class="message-text markdown">${renderMarkdown(text)}</div>` : `<div class="message-text">${escapeHtml(text)}</div>`;
  article.innerHTML = `<span class="avatar">${role === 'user' ? '你' : 'UQ'}</span><div class="bubble">${body}${relevanceNote}${sourceMarkup}</div>`;
  elements.messages.append(article);
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return article;
}

function setMode(mode) {
  if (state.busy || !['rag', 'agent'].includes(mode)) return;
  state.mode = mode;
  document.body.classList.toggle('agent-mode', mode === 'agent');
  document.querySelectorAll('[data-mode]').forEach(button => {
    const active = button.dataset.mode === mode;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
  document.querySelectorAll('[data-set-mode]').forEach(button => button.classList.toggle('active', button.dataset.setMode === mode));
  document.querySelector('#active-mode-label').textContent = mode === 'agent' ? 'Agent 任务执行' : 'RAG 知识问答';
  document.querySelector('#composer-mode-title').textContent = mode === 'agent' ? 'Agent 任务执行' : '知识库问答';
  document.querySelector('#composer-mode-hint').textContent = mode === 'agent' ? '规划任务并自主选择工具' : '从已上传资料中寻找答案';
  document.querySelector('#send-label').textContent = mode === 'agent' ? '执行' : '发送';
  elements.question.placeholder = mode === 'agent'
    ? '描述一个任务，例如：为 INFS7410 制定复习计划…'
    : '今天想弄懂什么？问问你的课程资料…';
  renderSuggestions();
  elements.question.focus();
}

function addAgentRun() {
  const article = document.createElement('article');
  article.className = 'message assistant agent-message';
  article.innerHTML = '<span class="avatar agent-avatar">A</span><div class="bubble"><div class="agent-run-title"><span>AGENT RUN</span><b>执行中</b></div><div class="agent-progress" aria-live="polite"></div><div class="message-text"></div><div class="agent-meta"></div></div>';
  elements.messages.append(article);
  return article;
}

function friendlyAgentStatus(content) {
  if (content.includes('主模型暂时不可用')) return '正在切换备用模型';
  if (content.includes('正在使用备用模型')) return '正在生成回答';
  return content;
}

function cleanAgentAnswer(content) {
  return content
    .split(/\n+/)
    .filter(line => !line.includes('检测到重复或过多的工具调用'))
    .join('\n')
    .trim();
}

// 逐块读取 SSE 响应，每解析出一个事件就交给 onEvent 处理。首次请求和审批后的恢复共用。
async function readAgentStream(response, onEvent) {
  if (!response.ok || !response.body) throw new Error('Agent 服务连接失败');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const {value, done} = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || '';
    for (const block of blocks) {
      const raw = block.split(/\r?\n/).filter(line => line.startsWith('data:')).map(line => line.slice(5).trim()).join('');
      if (raw) onEvent(JSON.parse(raw));
    }
    if (done) break;
  }
}

const APPROVAL_FIELD_LABELS = {course_id: '课程', task: '任务', deadline: '截止日期', daily_study_hours: '每日学习时长（小时）'};

// 写操作执行前由用户确认：显示待执行的工具和参数，返回用户选择（true 确认 / false 取消）。
function askForApproval(article, approval, toolLabels) {
  const card = document.createElement('div');
  card.className = 'approval-card';
  const calls = (approval.tool_calls || []).map(call => {
    const fields = Object.entries(call.args || {})
      .map(([key, value]) => `<li><span>${escapeHtml(APPROVAL_FIELD_LABELS[key] || key)}</span>${escapeHtml(String(value))}</li>`)
      .join('');
    return `<div><strong>${escapeHtml(toolLabels[call.name] || call.name)}</strong><ul>${fields}</ul></div>`;
  }).join('');
  card.innerHTML = `<p>Agent 准备执行以下操作，确认后才会保存：</p>${calls}<div class="approval-actions"><button type="button" class="approve">确认执行</button><button type="button" class="reject">取消</button></div>`;
  article.querySelector('.bubble').insertBefore(card, article.querySelector('.message-text'));
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return new Promise(resolve => {
    const decide = approved => {
      card.querySelectorAll('button').forEach(button => { button.disabled = true; });
      card.querySelector('.approval-actions').innerHTML = `<small>${approved ? '已确认，正在执行…' : '已取消，不会保存。'}</small>`;
      resolve(approved);
    };
    card.querySelector('.approve').addEventListener('click', () => decide(true));
    card.querySelector('.reject').addEventListener('click', () => decide(false));
  });
}

async function runAgentTask(question) {
  const article = addAgentRun();
  const progress = article.querySelector('.agent-progress');
  const answer = article.querySelector('.message-text');
  const meta = article.querySelector('.agent-meta');
  const runState = article.querySelector('.agent-run-title b');
  const statuses = new Set();
  const startedAt = performance.now();
  const executionNotes = [];
  let responseText = '';
  const toolLabels = {search_course_knowledge: '课程资料检索', create_or_update_study_plan: '创建学习计划', get_study_plan: '读取学习计划', list_study_plans: '列出学习计划', save_learning_preferences: '保存学习偏好'};
  const addStatus = content => {
    if (content.includes('主模型暂时不可用')) executionNotes.push('主模型暂时不可用，已自动切换备用模型。');
    const visibleContent = friendlyAgentStatus(content);
    if (!visibleContent || statuses.has(visibleContent)) return;
    statuses.add(visibleContent);
    progress.insertAdjacentHTML('beforeend', `<span><i></i>${escapeHtml(visibleContent)}</span>`);
    elements.messages.scrollTop = elements.messages.scrollHeight;
  };
  let finalEvent = null;
  let pendingApproval = null;
  const toolsCalled = [];
  const sources = new Map();
  const handleEvent = event => {
    if (event.type === 'status') addStatus(event.content);
    if (event.type === 'content') {
      responseText += event.content || '';
      if ((event.content || '').includes('检测到重复或过多的工具调用')) {
        executionNotes.push('系统已阻止重复工具调用，避免同一任务被重复执行。');
      }
    }
    if (event.type === 'approval_required') pendingApproval = event;
    if (event.type === 'error') throw new Error(event.content || 'Agent 执行失败');
    if (event.type === 'done') {
      finalEvent = event;
      // 暂停前和恢复后是两次执行，把两段的工具调用和来源合并后展示。
      toolsCalled.push(...(event.tools_called || []));
      // 同一文件的不同页码分别保留（与 RAG 模式的引用规则一致）。
      (event.sources || []).forEach(source => sources.set(`${source.filename}|${source.page_start ?? ''}|${source.page_end ?? ''}`, source));
    }
  };
  addStatus('Agent 正在分析任务');
  await readAgentStream(await fetch(`${AGENT_API_BASE_URL}/api/agent/chat/stream`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question, session_id: state.sessionId}),
  }), handleEvent);
  while (pendingApproval) {
    runState.textContent = '等待确认';
    const approval = pendingApproval;
    pendingApproval = null;
    const approved = await askForApproval(article, approval.content, toolLabels);
    runState.textContent = '执行中';
    await readAgentStream(await fetch(`${AGENT_API_BASE_URL}/api/agent/chat/resume`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id: state.sessionId, approval_id: approval.approval_id, approved}),
    }), handleEvent);
    // 恢复执行结束后，把卡片上的“已确认，正在执行…”改成最终状态。
    const cards = article.querySelectorAll('.approval-card .approval-actions small');
    const decision = cards[cards.length - 1];
    if (decision && approved) decision.textContent = '已确认并执行。';
  }
  if (finalEvent) {
    finalEvent = {...finalEvent, tools_called: [...new Set(toolsCalled)], sources: [...sources.values()]};
  }
  runState.textContent = '已完成';
  runState.classList.add('done');
  // 任务结束后，时间线折叠成一行摘要（步骤数与用时），点击可展开查看每一步。
  progress.classList.add('finished');
  const seconds = ((performance.now() - startedAt) / 1000).toFixed(1);
  const steps = progress.innerHTML;
  progress.outerHTML = `<details class="agent-steps"><summary><span>执行过程</span><small>${statuses.size} 步 · 用时 ${seconds} 秒</small></summary><div class="agent-progress finished">${steps}</div></details>`;
  answer.classList.add('markdown');
  answer.innerHTML = renderMarkdown(cleanAgentAnswer(responseText) || '任务已执行完成。');
  if (finalEvent) {
    const tools = (finalEvent.tools_called || []).map(tool => toolLabels[tool] || tool);
    const sources = finalEvent.sources || [];
    meta.innerHTML = `${sources.length ? sourceSection(sources) : ''}${tools.length ? `<div class="tool-row"><strong>调用工具</strong>${tools.map(tool => `<span class="tool-chip">${escapeHtml(tool)}</span>`).join('')}</div>` : ''}${executionNotes.length ? `<details class="run-details"><summary>查看执行详情</summary><p>${executionNotes.map(escapeHtml).join('<br>')}</p></details>` : ''}${finalEvent.trace_id ? `<small>TRACE · ${escapeHtml(finalEvent.trace_id.slice(0, 12))}</small>` : ''}`;
  }
}

function newConversationMarkup() {
  return `
    <article class="welcome-card new-conversation-card">
      <div class="hero-orb" aria-hidden="true"><span>✦</span></div>
      <p class="eyebrow">NEW CONVERSATION</p>
      <h3>新的学习对话，<em>从这里开始。</em></h3>
      <p>新的会话会使用新的历史记录。你可以继续围绕同一门课程提问，或切换到另一份资料。</p>
      <div class="capabilities">
        <span>⌕ 课程资料检索</span>
        <span>◌ 独立会话历史</span>
      </div>
    </article>`;
}

async function sendQuestion(question) {
  if (!question || state.busy) return;
  state.busy = true;
  elements.messages.querySelector('.welcome-card')?.remove();
  elements.newChat.disabled = true;
  elements.send.disabled = true;
  addMessage('user', question);
  elements.question.value = '';
  let typing = null;
  try {
    if (state.mode === 'agent') {
      await runAgentTask(question);
    } else {
      typing = document.createElement('p');
      typing.className = 'typing';
      typing.textContent = '正在检索你的知识库…';
      elements.messages.append(typing);
      const response = await fetch('/api/rag/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, session_id: state.sessionId }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || '问答请求失败');
      addMessage('assistant', result.answer, result.sources || [], result.low_relevance === true);
    }
  } catch (error) {
    addMessage('assistant', `暂时无法完成：${error.message}`);
  } finally {
    typing?.remove();
    state.busy = false;
    elements.send.disabled = false;
    elements.newChat.disabled = false;
    elements.question.focus();
  }
}

elements.fileInput.addEventListener('change', (event) => uploadFile(event.target.files[0]));
['dragenter', 'dragover'].forEach((eventName) => elements.dropZone.addEventListener(eventName, (event) => { event.preventDefault(); elements.dropZone.classList.add('drag-over'); }));
['dragleave', 'drop'].forEach((eventName) => elements.dropZone.addEventListener(eventName, (event) => { event.preventDefault(); elements.dropZone.classList.remove('drag-over'); }));
elements.dropZone.addEventListener('drop', (event) => uploadFile(event.dataTransfer.files[0]));
elements.fileList.addEventListener('click', async (event) => {
  if (event.target.closest('[data-toggle-files]')) {
    state.showAllFiles = true;
    renderFiles();
    return;
  }
  const button = event.target.closest('.delete-file');
  if (!button || !window.confirm(`确定删除「${button.dataset.filename}」吗？`)) return;
  try {
    const response = await fetch(`/api/knowledge/files/${button.dataset.fileId}`, { method: 'DELETE' });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || '删除失败');
    showToast(`${result.filename} 已删除`);
    await loadFiles();
  } catch (error) { showToast(error.message); }
});
elements.form.addEventListener('submit', (event) => { event.preventDefault(); sendQuestion(elements.question.value.trim()); });
elements.question.addEventListener('keydown', (event) => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); elements.form.requestSubmit(); } });
elements.messages.addEventListener('click', event => { const button = event.target.closest('.suggestion'); if (button) { setMode(button.dataset.suggestionMode || 'rag'); elements.question.value = button.dataset.question; elements.question.focus(); } });
elements.newChat.addEventListener('click', () => {
  // 执行中不切换会话：否则等待审批的任务恢复时会因会话不一致被拒绝。
  if (state.busy) return;
  state.sessionId = `uq-study-${crypto.randomUUID()}`;
  elements.messages.innerHTML = welcomeMarkup;
  renderCourses();
  setMode(state.mode);
  elements.messages.scrollTop = 0;
  elements.question.focus();
  showToast('已开启新的学习会话');
});

checkHealth();
loadFiles();
searchInput.addEventListener('input', renderFiles);
document.querySelector('.mode-switch').addEventListener('click', event => { const button = event.target.closest('[data-mode]'); if (button) setMode(button.dataset.mode); });
elements.messages.addEventListener('click', event => { const button = event.target.closest('[data-set-mode]'); if (button) setMode(button.dataset.setMode); });
elements.messages.addEventListener('click', event => {
  const card = event.target.closest('[data-open-course]');
  if (!card) return;
  state.course = card.dataset.openCourse;
  state.showAllFiles = !state.course;
  searchInput.value = '';
  renderCourses();
  renderFiles();
  if (window.innerWidth <= 760) toggleLibrary(true);
});
courseFilters.addEventListener('click', event => {
  const button = event.target.closest('[data-course]');
  if (!button) return;
  state.course = button.dataset.course;
  state.showAllFiles = !state.course;
  document.querySelectorAll('[data-course]').forEach(item => { item.classList.toggle('active', item === button); item.setAttribute('aria-pressed', String(item === button)); });
  renderFiles();
});
function toggleLibrary(open) {
  document.body.classList.toggle('library-open', open);
  document.querySelector('#library-backdrop').hidden = !open;
  document.querySelector('#open-library').setAttribute('aria-expanded', String(open));
  document.querySelector('.sidebar').inert = !open && window.innerWidth <= 760;
  if (open) searchInput.focus();
  else document.querySelector('#open-library').focus();
}
document.querySelector('#open-library').addEventListener('click', () => toggleLibrary(true));
document.querySelector('#close-library').addEventListener('click', () => toggleLibrary(false));
document.querySelector('#library-backdrop').addEventListener('click', () => toggleLibrary(false));
document.addEventListener('keydown', event => { if (event.key === 'Escape' && document.body.classList.contains('library-open')) toggleLibrary(false); });
window.addEventListener('resize', () => { document.querySelector('.sidebar').inert = window.innerWidth <= 760 && !document.body.classList.contains('library-open'); });
document.querySelector('.sidebar').inert = window.innerWidth <= 760;
renderSuggestions();
