// 迪士尼 RAG 助手 — 前端聊天逻辑（零依赖）
// 说明：当前 LLM 无多轮对话记忆，每个问题独立检索回答；历史仅作界面展示。

const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('query-input');
const sendBtn = document.getElementById('send-btn');

let busy = false;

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
    'FAISS+BM25': ['双路命中', 'badge-both'],
    'FAISS-only': ['FAISS', 'badge-faiss'],
    'BM25-only': ['BM25', 'badge-bm25'],
  };
  const [label, cls] = map[type] || [type, 'badge-bm25'];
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
  const media = data.media || {};
  let mediaNote = '';
  if (data.gated) {
    mediaNote += `<div class="media-note">🛟 未命中相关资料（精排最高分低于阈值），已跳过 LLM 返回标准话术</div>`;
  }
  if (media.matched_image) {
    mediaNote += `<div class="media-note">🖼️ 命中图片：<code>${media.matched_image.path}</code></div>`;
  }
  if (media.matched_video) {
    mediaNote += `<div class="media-note">🎬 命中视频：<a href="${media.matched_video.url}" target="_blank" rel="noopener">${media.matched_video.url}</a></div>`;
  }

  return `
    <details class="retrieval">
      <summary>🔍 检索详情 — Top${s ? s.faiss_only + s.bm25_only + s.both : 0} 文本：双路命中 ${s ? s.both : 0} · FAISS ${s ? s.faiss_only : 0} · BM25 ${s ? s.bm25_only : 0}</summary>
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
  inputEl.value = '';

  addMsg('user', query.replace(/&/g, '&amp;').replace(/</g, '&lt;'));
  const thinking = addMsg('assistant thinking', '<span class="dots"><i></i><i></i><i></i></span> 检索知识库中…');

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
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
    thinking.innerHTML = `⚠️ 出错了：${String(err.message || err).replace(/</g, '&lt;')}`;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    inputEl.focus();
    chatEl.scrollTop = chatEl.scrollHeight;
  }
}

sendBtn.addEventListener('click', send);
inputEl.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
inputEl.focus();
