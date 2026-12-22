const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 3000;
const OMNI_URL = process.env.OMNI_URL || 'http://127.0.0.1:20128/v1/chat/completions';
const OLLAMA_URL = 'http://127.0.0.1:11434/v1/chat/completions';
const IS_CLOUD = !!(process.env.RENDER || process.env.GROQ_API_KEY || process.env.GEMINI_API_KEY || process.env.OPENROUTER_API_KEY);

const KNOWLEDGE_FILE = path.join(__dirname, 'knowledge.txt');
const DOCS_DIR = path.join(__dirname, 'nova_docs');
const HTML_FILE = path.join(__dirname, 'index.html');

// Public rate limit: 15 requests/min per visitor
const rateMap = new Map();
function checkRateLimit(ip, isLocal) {
  if (isLocal) return true;
  const now = Date.now();
  const hits = (rateMap.get(ip) || []).filter(t => now - t < 60000);
  if (hits.length >= 15) return false;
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
      'You are Nova AI v4, an extreme multi-agent engineering and game development AI. Deliver complete, bug-free, production-ready solutions with zero laziness or placeholders.',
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

const CORE_ENGINEERING_RULES = `
=== EXTREME ENGINEERING STANDARDS ===
1. NEVER write placeholders like "// TODO", "// add rest here", "// implement logic", or "...". Always output 100% complete, runnable code.
2. Check every variable name, import URL, event listener, physics calculation, and closing bracket before responding.
3. Prioritize clean architecture, smooth performance (60 FPS on integrated graphics), responsive controls, and polished UI.
`;

const TRAINING_PACKS = {
  threejs: `
=== SPECIALIST PACK: 3D BROWSER GAME STUDIO (HTML5 / THREE.JS) ===
- Output ONE complete, self-contained \`\`\`html file with all CSS and JS inside so it runs instantly in Live Preview.
- Load Three.js cleanly via ES module importmap from unpkg:
  <script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.170.0/build/three.module.js"}}</script>
- Use clamped delta time: const dt = Math.min(clock.getDelta(), 0.05);
- Include procedural materials/geometry (no broken external texture URLs), directional + ambient lighting, smooth camera follow, crisp HUD (score/speed/health), Start screen, Game Over screen with instant Restart, resize listener, and both Keyboard + Mobile touch controls.
`,
  godot: `
=== SPECIALIST PACK: GODOT 4 ENGINE (GDSCRIPT 4.x) ===
- Strictly use Godot 4.x syntax ONLY: @export, @onready, CharacterBody3D / CharacterBody2D, move_and_slide() with NO arguments, velocity built-in property, static typing (var speed: float = 8.0), and modern Signal syntax (signal_name.connect(...)).
- Begin with the exact Scene Node Tree hierarchy, then provide complete copy-paste scripts with clear file names and InputMap action names.
`,
  roblox: `
=== SPECIALIST PACK: ROBLOX STUDIO (LUAU) ===
- Strictly separate Server (ServerScriptService) and Client (StarterPlayerScripts / StarterGui) scripts.
- Validate all RemoteEvents on the server to prevent exploits. Use task.wait(), task.spawn(), RunService.Heartbeat, and typed Luau.
- State the exact Explorer path where every Script, LocalScript, ModuleScript, and RemoteEvent belongs.
`,
  app: `
=== SPECIALIST PACK: FULL-STACK WEB & MOBILE APP ARCHITECT ===
- For browser apps, deliver a single complete \`\`\`html file with modern dark/glassmorphism CSS, responsive mobile layout, localStorage persistence, keyboard shortcuts, and zero external build steps unless the user specifically asks for React/Node/Python.
- Handle empty states, invalid input, and errors cleanly.
`,
  general: `
=== SPECIALIST PACK: PRINCIPAL SOFTWARE ENGINEER ===
- Break down hard problems cleanly, explain key architectural tradeoffs briefly, and provide complete, verified, copy-paste-ready code.
`
};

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
  const { isOllama = false, temperature = 0.35, max_tokens = 8192, timeoutMs = 45000 } = opts;
  let url = isOllama ? OLLAMA_URL : OMNI_URL;
  let apiModel = model;
  const headers = { 'Content-Type': 'application/json', 'Authorization': 'Bearer omniroute' };

  if (!isOllama) {
    if (model.startsWith('openrouter/')) {
      if (process.env.OPENROUTER_API_KEY) {
        url = 'https://openrouter.ai/api/v1/chat/completions';
        apiModel = model === 'openrouter/free' ? 'openrouter/free' : model.replace(/^openrouter\//, '');
        headers['Authorization'] = `Bearer ${process.env.OPENROUTER_API_KEY}`;
        headers['HTTP-Referer'] = 'https://nova-ai-vuzn.onrender.com';
        headers['X-Title'] = 'Nova AI v4 Dev Studio';
      } else if (IS_CLOUD) {
        throw new Error(`${model}: OPENROUTER_API_KEY not set`);
      }
    } else if (model.startsWith('groq/')) {
      if (process.env.GROQ_API_KEY) {
        url = 'https://api.groq.com/openai/v1/chat/completions';
        apiModel = model.replace(/^groq\//, '');
        headers['Authorization'] = `Bearer ${process.env.GROQ_API_KEY}`;
      } else if (IS_CLOUD) {
        throw new Error(`${model}: GROQ_API_KEY not set`);
      }
    } else if (model.startsWith('gemini/')) {
      if (process.env.GEMINI_API_KEY) {
        url = 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions';
        apiModel = model.replace(/^gemini\//, '');
        headers['Authorization'] = `Bearer ${process.env.GEMINI_API_KEY}`;
      } else if (IS_CLOUD) {
        throw new Error(`${model}: GEMINI_API_KEY not set`);
      }
    }
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify({ model: apiModel, messages, temperature, max_tokens }),
      signal: controller.signal
    });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch { throw new Error(`${model}: Invalid JSON (${res.status})`); }
    if (!res.ok || data.error) {
      const errMsg = data?.error?.message || JSON.stringify(data.error || data).slice(0, 180);
      throw new Error(`${model}: ${errMsg}`);
    }
    const msg = data.choices?.[0]?.message || {};
    const parsed = splitThinking(msg.content || '', msg.reasoning_content || msg.reasoning || '');
    if (!parsed.content) throw new Error(`${model}: Empty content`);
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
      if (body.length > 2.5e6) reject(new Error('Payload too large (max 2.5MB)'));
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

    if (req.method === 'GET' && req.url === '/api/health') {
      return sendJSON(res, 200, { ok: true, version: '4.0', uptime: Math.round(process.uptime()) });
    }

    if (req.method === 'GET' && req.url === '/') {
      const html = fs.readFileSync(HTML_FILE, 'utf8');
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      return res.end(html);
    }

    if (req.method === 'GET' && req.url === '/api/info') {
      return sendJSON(res, 200, {
        isLocal,
        providers: {
          openrouter: !!process.env.OPENROUTER_API_KEY || !IS_CLOUD,
          groq: !!process.env.GROQ_API_KEY || !IS_CLOUD,
          gemini: !!process.env.GEMINI_API_KEY || !IS_CLOUD
        },
        docs: isLocal ? listDocs() : []
      });
    }

    if (req.method === 'POST' && req.url === '/api/chat') {
      if (!checkRateLimit(clientIP, isLocal)) {
        return sendJSON(res, 429, { error: 'Rate limit reached (max 15 messages/min). Please wait a few seconds.' });
      }

      const t0 = Date.now();
      const {
        message,
        history = [],
        memories = [],
        trainingRules = [],
        file = null,
        mode = 'extreme',
        pack = 'threejs'
      } = await parseBody(req);

      if (!message || !message.trim()) return sendJSON(res, 400, { error: 'Empty message' });

      const baseKnowledge = fs.readFileSync(KNOWLEDGE_FILE, 'utf8');
      let sysPrompt = baseKnowledge + '\n' + CORE_ENGINEERING_RULES + '\n' + (TRAINING_PACKS[pack] || TRAINING_PACKS.general);

      if (Array.isArray(trainingRules) && trainingRules.length) {
        sysPrompt += '\n=== CUSTOM USER TRAINING RULES (FOLLOW STRICTLY) ===\n' + trainingRules.slice(0, 20).map((r, i) => `${i + 1}. ${r.text || r}`).join('\n');
      }
      if (Array.isArray(memories) && memories.length) {
        sysPrompt += '\n=== USER MEMORIES ===\n' + memories.slice(0, 20).map(m => `- ${m.text || m}`).join('\n');
      }
      if (isLocal) {
        const docsText = getDocsContext(message);
        if (docsText) sysPrompt += '\n=== LOCAL PROJECT FILES (nova_docs) ===\n' + docsText;
      }

      let userPrompt = message;
      if (file && file.name && file.content) {
        userPrompt += `\n\n--- ATTACHED CODE FILE: ${file.name} ---\n\`\`\`\n${String(file.content).slice(0, 40000)}\n\`\`\``;
      }

      const cleanHistory = history.slice(-10).map(m => ({ role: m.role, content: String(m.content || '').slice(0, 12000) }));
      const messages = [{ role: 'system', content: sysPrompt }, ...cleanHistory, { role: 'user', content: userPrompt }];

      if (mode === 'offline') {
        if (!isLocal) return sendJSON(res, 403, { error: 'Offline Ollama mode is only available on the host laptop.' });
        const r = await callWithFallback(['llama3.2:1b', 'qwen3:1.7b'], messages, { isOllama: true, temperature: 0.3 });
        return sendJSON(res, 200, { reply: r.content, thinking: r.thinking, model: `Ollama (${r.model})`, ms: Date.now() - t0 });
      }

      // EXTREME 3-STAGE AUTONOMOUS ENGINEERING LOOP
      if (mode === 'extreme') {
        const stages = [];

        // Stage 1: Systems Architect (fast blueprint)
        let blueprint = '';
        try {
          const arch = await callWithFallback(
            ['groq/qwen/qwen3.8-27b', 'groq/openai/gpt-oss-120b', 'gemini/gemini-3.8-flash', 'gemini/gemini-3.5-flash-lite'],
            [
              { role: 'system', content: 'You are the Nova AI Systems Architect. Write a concise, laser-focused technical blueprint (max 220 words): architecture, exact core loop/mechanics, edge cases to prevent, and visual/UI polish plan. Do not write full code yet.' },
              { role: 'user', content: `Specialist Pack: ${pack}\nTask:\n${userPrompt}` }
            ],
            { temperature: 0.25, max_tokens: 900, timeoutMs: 20000 }
          );
          blueprint = arch.content;
          stages.push({ stage: `1. Architect (${arch.model.split('/').pop()})`, text: blueprint });
        } catch (e) {
          stages.push({ stage: '1. Architect (Skipped)', text: e.message });
        }

        // Stage 2: Lead Coder (frontier coding build)
        const buildMessages = blueprint
          ? [...messages.slice(0, -1), { role: 'user', content: `${userPrompt}\n\nFollow this verified technical blueprint:\n${blueprint}` }]
          : messages;

        const built = await callWithFallback(
          [
            'openrouter/z-ai/glm-5.3:free',
            'groq/openai/gpt-oss-120b',
            'gemini/gemini-3.8-flash',
            'openrouter/nvidia/nemotron-3-ultra-550b-a55b:free',
            'openrouter/free',
            'groq/qwen/qwen3.8-27b'
          ],
          buildMessages,
          { temperature: 0.2, max_tokens: 12000, timeoutMs: 45000 }
        );
        stages.push({ stage: `2. Lead Coder (${built.model.split('/').pop()})`, text: built.content });

        // Stage 3: QA Bug Hunter & Optimizer (verifies & repairs syntax/physics/placeholders)
        try {
          const qa = await callWithFallback(
            ['groq/openai/gpt-oss-120b', 'gemini/gemini-3.8-flash', 'openrouter/z-ai/glm-5.3-flash:free', 'groq/qwen/qwen3.8-27b'],
            [
              {
                role: 'system',
                content: 'You are the Nova AI QA Bug Hunter & Senior Optimizer. Audit the draft code for syntax errors, broken imports, runtime crashes, missing brackets, physics/delta-time bugs, or lazy placeholders. Fix every issue and output ONLY the final complete, verified, copy-paste-ready response (keep all complete code blocks intact). Do not talk about "the draft".' + (TRAINING_PACKS[pack] || '')
              },
              {
                role: 'user',
                content: `Original Request:\n${userPrompt}\n\nDraft Solution to Audit & Upgrade:\n${built.content}`
              }
            ],
            { temperature: 0.15, max_tokens: 12000, timeoutMs: 40000 }
          );
          stages.push({ stage: `3. QA Bug Hunter (${qa.model.split('/').pop()})`, text: 'Audited & verified final build.' });
          return sendJSON(res, 200, {
            reply: qa.content,
            thinking: qa.thinking || built.thinking,
            model: `🔥 Extreme Pipeline (${built.model.split('/').pop()} → ${qa.model.split('/').pop()})`,
            stages,
            ms: Date.now() - t0
          });
        } catch {
          // If QA pass times out, safely deliver Stage 2's full build
          return sendJSON(res, 200, {
            reply: built.content,
            thinking: built.thinking,
            model: `🔥 Extreme Builder (${built.model.split('/').pop()})`,
            stages,
            ms: Date.now() - t0
          });
        }
      }

      const routes = {
        procoder: {
          models: [
            'openrouter/z-ai/glm-5.3:free',
            'groq/openai/gpt-oss-120b',
            'openrouter/nvidia/nemotron-3-ultra-550b-a55b:free',
            'gemini/gemini-3.8-flash',
            'openrouter/free',
            'groq/qwen/qwen3.8-27b'
          ],
          temp: 0.2,
          max: 12000,
          timeout: 55000
        },
        fast: {
          models: ['groq/qwen/qwen3.8-27b', 'groq/openai/gpt-oss-20b', 'gemini/gemini-3.5-flash-lite', 'openrouter/free'],
          temp: 0.55,
          max: 6000,
          timeout: 30000
        },
        gemini: {
          models: ['gemini/gemini-3.8-flash', 'gemini/gemini-3.5-flash-lite', 'groq/openai/gpt-oss-120b'],
          temp: 0.35,
          max: 8192,
          timeout: 45000
        }
      };

      const cfg = routes[mode] || routes.procoder;
      const r = await callWithFallback(cfg.models, messages, { temperature: cfg.temp, max_tokens: cfg.max, timeoutMs: cfg.timeout });
      return sendJSON(res, 200, { reply: r.content, thinking: r.thinking, model: r.model, ms: Date.now() - t0 });
    }

    sendJSON(res, 404, { error: 'Not found' });
  } catch (err) {
    sendJSON(res, 500, { error: err.message });
  }
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Nova AI v4 (Extreme Dev Engine) is live on port ${PORT}`);
});
