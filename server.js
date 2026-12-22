const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
const OMNI_URL = process.env.OMNI_URL || 'http://127.0.0.1:20128/v1/chat/completions';
const OLLAMA_URL = 'http://127.0.0.1:11434/v1/chat/completions';

const KNOWLEDGE_FILE = path.join(__dirname, 'knowledge.txt');
const DOCS_DIR = path.join(__dirname, 'nova_docs');
const HTML_FILE = path.join(__dirname, 'index.html');

// Simple per-IP rate limiter (12 requests per minute for public visitors)
const rateMap = new Map();
function checkRateLimit(ip, isLocal) {
  if (isLocal) return true;
  const now = Date.now();
  const hits = (rateMap.get(ip) || []).filter(t => now - t < 60000);
  if (hits.length >= 12) return false;
  hits.push(now);
  rateMap.set(ip, hits);
  return true;
}

function isLocalRequest(req) {
  if (req.headers['cf-connecting-ip'] || req.headers['x-forwarded-for']) return false;
  const addr = req.socket?.remoteAddress || '';
  return addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1';
}

function ensureFiles() {
  if (!fs.existsSync(KNOWLEDGE_FILE)) {
    fs.writeFileSync(
      KNOWLEDGE_FILE,
      'You are Nova AI, an elite AI assistant built for app engineering, game development, and deep problem solving. Be direct, accurate, and practical.',
      'utf8'
    );
  }
  if (!fs.existsSync(DOCS_DIR)) fs.mkdirSync(DOCS_DIR, { recursive: true });
}

function listDocs() {
  try {
    return fs.readdirSync(DOCS_DIR).filter(f => /\.(txt|md|js|html|css|json|py|gd|lua|ts|csv)$/i.test(f));
  } catch { return []; }
}

function getDocsContext(query) {
  const files = listDocs();
  if (!files.length) return '';
  const words = query.toLowerCase().split(/\W+/).filter(w => w.length > 2);
  const scored = files.map(name => {
    try {
      const text = fs.readFileSync(path.join(DOCS_DIR, name), 'utf8').slice(0, 4000);
      const hay = (name + ' ' + text).toLowerCase();
      let score = 0;
      for (const w of words) if (hay.includes(w)) score++;
      return { name, text, score };
    } catch { return { name, text: '', score: -1 }; }
  }).sort((a, b) => b.score - a.score);

  const picked = scored.filter(d => d.score > 0).slice(0, 3);
  const finalDocs = picked.length ? picked : scored.slice(0, 2);
  let out = '';
  for (const d of finalDocs) {
    if (!d.text) continue;
    out += `\n--- LOCAL FILE: ${d.name} ---\n${d.text}\n`;
    if (out.length > 7000) break;
  }
  return out;
}

const DEV_SYSTEM_ADDON = `
=== SENIOR APP & GAME DEV RULES ===
- Write COMPLETE, copy-paste-ready, production-quality code. NEVER use placeholders like "// TODO", "// rest of code", or "...".
- For web apps or 3D browser games (HTML5 / Canvas / Three.js): output ONE complete self-contained \`\`\`html code block with all CSS and JS inside so the user can immediately run it in Live Preview. Include smooth controls, delta-time physics, clean UI/HUD, and proper resize handling.
- For Godot (GDScript 4.x), Roblox (Luau), React, or Node.js: use modern syntax, clean architecture, and briefly state where each script goes.
- Double-check all variable names, imports, CDN URLs, and closing brackets before finishing.
`;

function splitThinking(raw, reasoningField) {
  let content = (raw || '').trim();
  let thinking = (reasoningField || '').trim();
  const match = content.match(/<think>([\s\S]*?)<\/think>/i);
  if (match) {
    thinking = (thinking ? thinking + '\n' : '') + match[1].trim();
    content = content.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  }
  return { content, thinking };
}

async function callModel(model, messages, opts = {}) {
  const { isOllama = false, temperature = 0.6, max_tokens = 4096 } = opts;
  let url = isOllama ? OLLAMA_URL : OMNI_URL;
  let apiModel = model;
  let authHeader = 'Bearer omniroute';

  // Direct cloud support (for 24/7 hosting on Render/Railway without local OmniRoute)
  if (!isOllama && process.env.GROQ_API_KEY && model.startsWith('groq/')) {
    url = 'https://api.groq.com/openai/v1/chat/completions';
    apiModel = model.replace(/^groq\//, '');
    authHeader = `Bearer ${process.env.GROQ_API_KEY}`;
  } else if (!isOllama && process.env.GEMINI_API_KEY && model.startsWith('gemini/')) {
    url = 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions';
    apiModel = model.replace(/^gemini\//, '');
    authHeader = `Bearer ${process.env.GEMINI_API_KEY}`;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': authHeader },
      body: JSON.stringify({ model: apiModel, messages, temperature, max_tokens }),
      signal: controller.signal
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      const errMsg = data?.error?.message || JSON.stringify(data.error || data);
      throw new Error(`${model}: ${errMsg}`);
    }
    const msg = data.choices?.[0]?.message || {};
    const parsed = splitThinking(msg.content || '', msg.reasoning_content || '');
    if (!parsed.content) throw new Error(`${model}: Empty response`);
    return { ...parsed, model };
  } finally {
    clearTimeout(timer);
  }
}

async function callWithFallback(models, messages, opts = {}) {
  const errors = [];
  for (const m of models) {
    try {
      return await callModel(m, messages, opts);
    } catch (e) {
      errors.push(e.message);
    }
  }
  throw new Error(errors.join(' | '));
}

function parseBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 2e6) reject(new Error('Payload too large (max 2MB)'));
    });
    req.on('end', () => {
      try { resolve(body ? JSON.parse(body) : {}); }
      catch (e) { reject(e); }
    });
    req.on('error', reject);
  });
}

function sendJSON(res, code, obj) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(obj));
}

ensureFiles();

const server = http.createServer(async (req, res) => {
  try {
    const isLocal = isLocalRequest(req);
    const clientIP = req.headers['cf-connecting-ip'] || (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || req.socket.remoteAddress || 'unknown';

    if (req.method === 'GET' && req.url === '/') {
      const html = fs.readFileSync(HTML_FILE, 'utf8');
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      return res.end(html);
    }

    if (req.method === 'GET' && req.url === '/api/info') {
      return sendJSON(res, 200, {
        isLocal,
        docs: isLocal ? listDocs() : []
      });
    }

    if (req.method === 'POST' && req.url === '/api/chat') {
      if (!checkRateLimit(clientIP, isLocal)) {
        return sendJSON(res, 429, { error: 'Slow down! Public rate limit reached (max 12 messages/min). Try again in a few seconds.' });
      }

      const t0 = Date.now();
      const { message, history = [], memories = [], file = null, mode = 'gamedev' } = await parseBody(req);
      if (!message || !message.trim()) return sendJSON(res, 400, { error: 'Empty message' });

      const baseKnowledge = fs.readFileSync(KNOWLEDGE_FILE, 'utf8');
      let sysPrompt = baseKnowledge;

      if (mode === 'gamedev' || mode === 'devcouncil') {
        sysPrompt += '\n' + DEV_SYSTEM_ADDON;
      }
      if (Array.isArray(memories) && memories.length) {
        sysPrompt += '\n\nUser Memories:\n' + memories.slice(0, 20).map(m => `- ${m.text || m}`).join('\n');
      }
      if (isLocal) {
        const docsText = getDocsContext(message);
        if (docsText) sysPrompt += '\n\nLocal Project Files (nova_docs):\n' + docsText;
      }

      let userPrompt = message;
      if (file && file.name && file.content) {
        userPrompt += `\n\n--- ATTACHED FILE: ${file.name} ---\n\`\`\`\n${String(file.content).slice(0, 35000)}\n\`\`\``;
      }

      const cleanHistory = history.slice(-10).map(m => ({ role: m.role, content: String(m.content || '').slice(0, 12000) }));
      const messages = [{ role: 'system', content: sysPrompt }, ...cleanHistory, { role: 'user', content: userPrompt }];

      if (mode === 'offline') {
        if (!isLocal) return sendJSON(res, 403, { error: 'Offline Ollama mode is only available on the host laptop.' });
        const r = await callWithFallback(['llama3.2:1b', 'qwen3:1.7b'], messages, { isOllama: true, temperature: 0.4 });
        return sendJSON(res, 200, { reply: r.content, thinking: r.thinking, model: `Ollama (${r.model})`, ms: Date.now() - t0 });
      }

      if (mode === 'devcouncil') {
        const [a, b] = await Promise.allSettled([
          callWithFallback(['groq/openai/gpt-oss-120b', 'groq/qwen/qwen3.8-27b'], messages, { temperature: 0.25, max_tokens: 8192 }),
          callWithFallback(['groq/qwen/qwen3.8-27b', 'gemini/gemini-3.5-flash-lite'], messages, { temperature: 0.25, max_tokens: 8192 })
        ]);

        const drafts = [];
        if (a.status === 'fulfilled') drafts.push({ name: a.value.model, text: a.value.content });
        if (b.status === 'fulfilled') drafts.push({ name: b.value.model, text: b.value.content });

        if (!drafts.length) {
          return sendJSON(res, 500, { error: 'Dev Council failed: ' + [a.reason?.message, b.reason?.message].filter(Boolean).join(' | ') });
        }
        if (drafts.length === 1) {
          return sendJSON(res, 200, { reply: drafts[0].text, model: `Dev Council (${drafts[0].name})`, drafts, ms: Date.now() - t0 });
        }

        const reviewerPrompt = [
          {
            role: 'system',
            content: 'You are the Nova AI Principal Engineer & Game Architect. Review both candidate solutions, fix any bugs, broken APIs, physics glitches, or missing code, combine the best mechanics and cleanest architecture, and output ONE complete, working, copy-paste-ready final answer. Never mention Draft 1 or Draft 2.' + DEV_SYSTEM_ADDON
          },
          {
            role: 'user',
            content: `Task:\n${userPrompt}\n\nSolution A (${drafts[0].name}):\n${drafts[0].text}\n\nSolution B (${drafts[1].name}):\n${drafts[1].text}`
          }
        ];

        const merged = await callWithFallback(
          ['groq/openai/gpt-oss-120b', 'gemini/gemini-3.5-flash-lite', 'groq/qwen/qwen3.8-27b'],
          reviewerPrompt,
          { temperature: 0.2, max_tokens: 8192 }
        );

        return sendJSON(res, 200, {
          reply: merged.content,
          thinking: merged.thinking,
          model: `Pro Dev Council (${drafts[0].name.split('/').pop()} + ${drafts[1].name.split('/').pop()})`,
          drafts,
          ms: Date.now() - t0
        });
      }

      const routes = {
        gamedev: { models: ['groq/openai/gpt-oss-120b', 'groq/qwen/qwen3.8-27b', 'gemini/gemini-3.5-flash-lite'], temp: 0.2, max: 8192 },
        fast: { models: ['groq/qwen/qwen3.8-27b', 'groq/openai/gpt-oss-20b', 'gemini/gemini-3.5-flash-lite'], temp: 0.6, max: 4096 },
        gemini: { models: ['gemini/gemini-3.5-flash-lite', 'groq/qwen/qwen3.8-27b'], temp: 0.6, max: 8192 }
      };

      const cfg = routes[mode] || routes.gamedev;
      const r = await callWithFallback(cfg.models, messages, { temperature: cfg.temp, max_tokens: cfg.max });
      return sendJSON(res, 200, { reply: r.content, thinking: r.thinking, model: r.model, ms: Date.now() - t0 });
    }

    sendJSON(res, 404, { error: 'Not found' });
  } catch (err) {
    sendJSON(res, 500, { error: err.message });
  }
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Nova AI v3 (Dev Studio) is live at http://localhost:${PORT}`);
});
