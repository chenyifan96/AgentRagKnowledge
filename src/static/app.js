// 迪士尼 RAG 助手 — 前端聊天逻辑（零依赖）
// 多轮对话：历史存服务端 SQLite，会话由 httpOnly cookie 自动标识——前端不
// 持有历史（无法伪造），刷新后从 GET /api/history 恢复，「刷新会话」换新会话。

const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('query-input');
const sendBtn = document.getElementById('send-btn');
const newChatBtn = document.getElementById('new-chat-btn');

let busy = false;

// 欢迎页（含提示问题条）以 index.html 初始内容为唯一来源，「刷新会话」直接复用
const WELCOME_HTML = chatEl.innerHTML;

// ---------- 内联图标（lucide 风格线性图标，统一 14px / 1.5 描边，取文本色） ----------

const SVG_ATTRS = 'class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
const ICONS = {
  chev:  `<svg ${SVG_ATTRS}><path d="m9 18 6-6-6-6"/></svg>`,
  info:  `<svg ${SVG_ATTRS}><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>`,
  image: `<svg ${SVG_ATTRS}><rect width="18" height="18" x="3" y="3" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>`,
  play:  `<svg ${SVG_ATTRS}><rect width="18" height="18" x="3" y="3" rx="2"/><path d="m10 8 6 4-6 4Z"/></svg>`,
  pen:   `<svg ${SVG_ATTRS}><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`,
  scan:  `<svg ${SVG_ATTRS}><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 8h10"/><path d="M7 12h7"/><path d="M7 16h4"/></svg>`,
  alert: `<svg ${SVG_ATTRS}><path d="m21.73 18-8-14a2 2 0 0 0-3.46 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`,
};

// ---------- 工具 ----------

function addMsg(role, html) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.innerHTML = html;
  wrap.appendChild(bubble);
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
  return bubble;
}

// 答案按纯文本渲染，路径/URL 自动转链接
function renderAnswer(text) {
  const escaped = text
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return escaped
    .replace(/\[(相关图片|相关视频)\]: (\S+)/g,
      '<span class="media-tag">$1</span>: <a href="$2" target="_blank" rel="noopener">$2</a>')
    .replace(/\n/g, '<br>');
}

function sourceBadge(type) {
  const map = {
    'FAISS+BM25': ['双路', 'badge-both'],
    'FAISS-only': ['FAISS', ''],
    'BM25-only': ['BM25', ''],
  };
  const [label, cls] = map[type] || [type, ''];
  return `<span class="badge ${cls}">${label}</span>`;
}

function buildRetrievalPanel(data) {
  const rows = data.retrieval.slice(0, 10).map(r => `
    <tr>
      <td>${r.rank}</td>
      <td>${sourceBadge(r.source_type)}</td>
      <td>${r.doc_type}</td>
      <td>${r.similarity.toFixed(4)}</td>
      <td>${r.faiss_distance != null ? r.faiss_distance.toFixed(4) : '—'}</td>
      <td>${r.faiss_rank ?? '—'}</td>
      <td>${r.bm25_rank ?? '—'}</td>
      <td class="src-file" title="${r.source}">${r.source}</td>
    </tr>`).join('');

  const s = data.summary;
  const total = s ? s.faiss_only + s.bm25_only + s.both : 0;
  const media = data.media || {};

  let mediaNote = '';
  if (data.gated) {
    mediaNote += `<div class="note">${ICONS.info}<span>未命中相关资料（精排最高分低于阈值），已跳过 LLM 返回标准话术</span></div>`;
  }
  if (media.matched_image) {
    mediaNote += `<div class="note">${ICONS.image}<span>命中图片：<code>${media.matched_image.path}</code></span></div>`;
  }
  if (media.matched_video) {
    mediaNote += `<div class="note">${ICONS.play}<span>命中视频：<a href="${media.matched_video.url}" target="_blank" rel="noopener">${media.matched_video.url}</a></span></div>`;
  }

  const rewriteNote = data.rewritten_query
    ? `<div class="note">${ICONS.pen}<span>多轮改写后检索：<code>${data.rewritten_query.replace(/</g, '&lt;')}</code></span></div>`
    : '';

  // 两段式 COT 的内部核对（pass 1）结果：纯文本转义后折叠展示，不进答案气泡
  const analysisNote = data.analysis
    ? `<details class="analysis"><summary class="details-summary">${ICONS.scan}内部核对（COT）${ICONS.chev}</summary><div>${data.analysis
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</div></details>`
    : '';

  return `
    <details class="retrieval">
      <summary class="details-summary">检索详情<span class="counts">Top${total} · 双路 ${s ? s.both : 0} · FAISS ${s ? s.faiss_only : 0} · BM25 ${s ? s.bm25_only : 0}</span>${ICONS.chev}</summary>
      ${analysisNote}
      ${rewriteNote}
      <table>
        <thead><tr>
          <th>#</th><th>来源</th><th>类型</th><th>RRF分数</th><th>FAISS距离</th><th>FAISS排名</th><th>BM25排名</th><th>来源文件</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${mediaNote}
    </details>`;
}

// ---------- 发送（流式） ----------

async function send() {
  const query = inputEl.value.trim();
  if (!query || busy) return;

  busy = true;
  sendBtn.disabled = true;
  newChatBtn.disabled = true;   // 流式期间禁用，避免「刷新会话」点击被静默吞掉
  inputEl.value = '';

  addMsg('user', query.replace(/&/g, '&amp;').replace(/</g, '&lt;'));
  const thinking = addMsg('assistant thinking', '<span class="dots"><i></i><i></i><i></i></span>检索知识库中…');

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // 只发当前问题：历史在服务端，会话凭 cookie（httpOnly，JS 不可见）自动续接
      body: JSON.stringify({ query }),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch { /* 非 JSON 错误体 */ }
      throw new Error(detail);
    }

    // 逐行消费 NDJSON 事件流，delta 到达即上屏
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let streamed = '';
    let payload = null;

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);

        if (ev.type === 'delta') {
          // 流式期间按纯文本增量上屏（结束时再整体富渲染），避免半截标签渲染出鬼画符
          streamed += ev.text;
          thinking.className = 'bubble';
          thinking.textContent = streamed;
          chatEl.scrollTop = chatEl.scrollHeight;
        } else if (ev.type === 'done') {
          payload = ev.payload;
        } else if (ev.type === 'error') {
          throw new Error(ev.detail);
        }
      }
    }

    if (!payload) throw new Error('连接中断，未收到完整响应');
    thinking.className = 'bubble';
    thinking.innerHTML = renderAnswer(payload.answer) + buildRetrievalPanel(payload);
  } catch (err) {
    thinking.className = 'bubble error';
    thinking.innerHTML = `${ICONS.alert}<span>出错了：${String(err.message || err).replace(/</g, '&lt;')}</span>`;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    newChatBtn.disabled = false;
    inputEl.focus();
    chatEl.scrollTop = chatEl.scrollHeight;
  }
}

// ---------- 历史恢复与「刷新会话」 ----------

// 页面加载：从服务端拉回本会话历史（cookie 自动带上），恢复聊天记录
(async function restoreHistory() {
  try {
    const res = await fetch('/api/history');
    const data = await res.json();
    if (!data.messages || data.messages.length === 0) return;
    for (const m of data.messages) {
      if (m.role === 'user') {
        addMsg('user', m.content.replace(/&/g, '&amp;').replace(/</g, '&lt;'));
      } else {
        addMsg('assistant', renderAnswer(m.content)); // 恢复历史不恢复检索面板（未存储）
      }
    }
    chatEl.scrollTop = chatEl.scrollHeight;
  } catch { /* 恢复失败不阻塞新会话 */ }
})();

// 「刷新会话」：换新会话号（旧记录服务端清除），界面回到欢迎页 + 一行可见的确认
newChatBtn.addEventListener('click', async () => {
  if (busy) return;
  try { await fetch('/api/session/reset', { method: 'POST' }); } catch { /* 失败也先清界面 */ }
  chatEl.innerHTML = WELCOME_HTML;
  // 可见的重置确认：新会话下意图规范化仍会把省略问法补全成完整问题，
  // 回答质量与旧会话无差别，需要一行标记让「确实刷新了会话」看得见
  chatEl.insertAdjacentHTML(
    'afterbegin',
    '<div class="reset-note">会话已刷新，此前的对话记忆已清除</div>'
  );
  inputEl.focus();
});

// 提示问题：点击即发送（chips 在左栏、常驻不随对话重建，委托挂在 document 上）
document.addEventListener('click', e => {
  const chip = e.target.closest('.chip');
  if (!chip || busy) return;
  inputEl.value = chip.dataset.q;
  send();
});

sendBtn.addEventListener('click', send);
inputEl.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
inputEl.focus();
