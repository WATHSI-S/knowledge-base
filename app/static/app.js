// ── Document Upload ──

const fileInput = document.getElementById('fileInput');
const uploadHint = document.getElementById('uploadHint');

fileInput.addEventListener('change', async () => {
  const file = fileInput.files[0];
  if (!file) return;
  uploadHint.textContent = '上传中...';
  const form = new FormData();
  form.append('file', file);
  try {
    const res = await fetch('/api/documents/upload', { method: 'POST', body: form });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
    uploadHint.textContent = '上传成功';
    fileInput.value = '';
    refreshDocs();
  } catch (err) {
    uploadHint.textContent = '错误: ' + err.message;
  }
});

async function importURL() {
  const input = document.getElementById('urlInput');
  const url = input.value.trim();
  if (!url) return;
  try {
    const res = await fetch(`/api/documents/import-url?url=${encodeURIComponent(url)}`, { method: 'POST' });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
    input.value = '';
    refreshDocs();
  } catch (err) {
    alert('导入失败: ' + err.message);
  }
}

async function deleteDoc(id) {
  try {
    await fetch(`/api/documents/${id}`, { method: 'DELETE' });
    refreshDocs();
  } catch (err) {
    alert('删除失败: ' + err.message);
  }
}

async function refreshDocs() {
  try {
    const [docsRes, statsRes] = await Promise.all([
      fetch('/api/documents'),
      fetch('/api/documents/stats'),
    ]);
    const docs = await docsRes.json();
    const stats = await statsRes.json();
    renderDocs(docs);
    renderStats(stats);
  } catch (err) {
    console.error(err);
  }
}

function renderDocs(data) {
  const container = document.getElementById('docList');
  document.getElementById('docCount').textContent = data.total;
  if (!data.documents.length) {
    container.innerHTML = '<div class="empty">暂无文档</div>';
    return;
  }
  container.innerHTML = data.documents.map(d => `
    <div class="doc-item">
      <div>
        <span class="doc-type ${d.source_type}">${d.source_type}</span>
        <span>${d.title}</span>
        <div class="doc-meta">${d.chunk_count} chunks · ${new Date(d.created_at).toLocaleDateString()}</div>
      </div>
      <button class="btn btn-danger btn-sm" onclick="deleteDoc('${d.id}')">删除</button>
    </div>
  `).join('');
}

function renderStats(stats) {
  document.getElementById('statsContent').innerHTML = `
    <div class="stat-row"><span class="stat-label">文档总数</span><span>${stats.total_documents}</span></div>
    <div class="stat-row"><span class="stat-label">Chunk 总数</span><span>${stats.total_chunks}</span></div>
    ${Object.entries(stats.by_source_type).map(([k,v]) => `
      <div class="stat-row"><span class="stat-label">${k}</span><span>${v}</span></div>
    `).join('')}
  `;
}

// ── Chat ──

let currentAssistantDiv = null;

function onChatKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

async function sendMessage() {
  const input = document.getElementById('chatInput');
  const query = input.value.trim();
  if (!query) return;

  const messages = document.getElementById('chatMessages');
  // Remove welcome
  const welcome = messages.querySelector('.welcome');
  if (welcome) welcome.remove();

  // Render user message
  const userDiv = document.createElement('div');
  userDiv.className = 'message user';
  userDiv.textContent = query;
  messages.appendChild(userDiv);

  // Create assistant message placeholder
  const assistantDiv = document.createElement('div');
  assistantDiv.className = 'message assistant';
  assistantDiv.innerHTML = '<div class="typing-indicator">思考中...</div>';
  messages.appendChild(assistantDiv);
  currentAssistantDiv = assistantDiv;
  messages.scrollTop = messages.scrollHeight;

  input.value = '';
  document.getElementById('sendBtn').disabled = true;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: query }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let answerText = '';
    let sources = [];

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.type === 'token') {
            if (assistantDiv.querySelector('.typing-indicator')) {
              assistantDiv.innerHTML = '';
            }
            answerText += data.data;
            assistantDiv.textContent = answerText;
          } else if (data.type === 'sources') {
            sources = JSON.parse(data.sources);
          } else if (data.type === 'error') {
            assistantDiv.innerHTML = `<span style="color:red">错误: ${data.data}</span>`;
          }
          // done: do nothing special
        } catch (e) { /* ignore parse errors */ }
      }
      messages.scrollTop = messages.scrollHeight;
    }

    // Append sources if any
    if (sources.length > 0) {
      assistantDiv.innerHTML = assistantDiv.innerHTML.replace(/\[(\d+)\]/g, '<sup>[$1]</sup>');
      const sourcesHTML = `
        <details class="sources">
          <summary>引用来源 (${sources.length})</summary>
          ${sources.map((s, i) => `
            <div class="source-item">
              <div class="source-title">[${i+1}] ${s.document_title} (相似度: ${s.score.toFixed(2)})</div>
              <div>${s.content.substring(0, 200)}...</div>
            </div>
          `).join('')}
        </details>
      `;
      assistantDiv.innerHTML += sourcesHTML;
    }
  } catch (err) {
    assistantDiv.textContent = '请求失败: ' + err.message;
  }

  document.getElementById('sendBtn').disabled = false;
  messages.scrollTop = messages.scrollHeight;
}

function clearChat() {
  const messages = document.getElementById('chatMessages');
  messages.innerHTML = `
    <div class="welcome">
      <p>上传文档后即可开始提问</p>
      <p class="hint">支持追问、澄清、来源追溯</p>
    </div>
  `;
}

// ── Compare ──

function openCompare() {
  document.getElementById('compareModal').hidden = false;
}

function closeCompare() {
  document.getElementById('compareModal').hidden = true;
}

async function runCompare() {
  const text = document.getElementById('compareText').value.trim();
  if (!text) return;
  const resultDiv = document.getElementById('compareResult');
  resultDiv.innerHTML = '分析中...';

  try {
    const res = await fetch('/api/compare/chunking', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    resultDiv.innerHTML = data.results.map(r => `
      <div class="strategy-card">
        <h3>${strategyLabel(r.strategy)}</h3>
        <div class="strategy-stats">
          <span>Chunks: <b>${r.chunk_count}</b></span>
          <span>平均大小: <b>${Math.round(r.avg_chunk_size)}</b> 字符</span>
          <span>最小: <b>${r.min_chunk_size}</b></span>
          <span>最大: <b>${r.max_chunk_size}</b></span>
        </div>
        ${r.samples.map(s => `
          <div class="chunk-sample">
            <strong>Chunk #${s.index}</strong> (${s.char_count} chars)<br>
            ${s.content}
          </div>
        `).join('')}
      </div>
    `).join('');
  } catch (err) {
    resultDiv.textContent = '对比失败: ' + err.message;
  }
}

function strategyLabel(s) {
  return { fixed: '固定长度分块', semantic: '语义分块', recursive: '递归分块' }[s] || s;
}

// Init
refreshDocs();
