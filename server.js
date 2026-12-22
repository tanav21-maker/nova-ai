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

// Public rate limit: 20 requests/min per visitor
const rateMap = new Map();
function checkRateLimit(ip, isLocal) {
  if (isLocal) return true;
  const now = Date.now();
  const hits = (rateMap.get(ip) || []).filter(t => now - t < 60000);
  if (hits.length >= 20) return false;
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
      'You are Nova AI v5, an autonomous software engineering and game development studio. Deliver complete, bug-free, production-ready code with zero placeholders.',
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
=== AUTONOMOUS ENGINEERING STANDARDS ===
1. NEVER write placeholders like "// TODO", "// rest of code", or "...". Output 100% complete, runnable code.
2. Verify every variable name, import URL, physics step, event listener, and closing bracket.
3. For multi-file projects (when requested or needed for clean architecture), label each code fence with its filename like \`\`\`html:index.html, \`\`\`css:style.css, \`\`\`js:game.js, \`\`\`gdscript:player.gd, or \`\`\`lua:ServerScript.lua so the workspace bundler can run and zip them automatically.
`;

const TRAINING_PACKS = {
  threejs: `
=== SPECIALIST PACK: 3D BROWSER GAME STUDIO (HTML5 / THREE.JS) ===
- Unless the user asks for multi-file separation, output ONE complete self-contained \`\`\`html:index.html file so it runs immediately in Live Preview.
- Load Three.js via ES module importmap:
  <script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.170.0/build/three.module.js"}}</script>
- Clamp delta time: const dt = Math.min(clock.getDelta(), 0.05);
- Build procedural geometry/materials (never rely on broken external image/model URLs), add lighting, smooth camera follow, crisp HUD, Start/Game Over/Restart UI, window resize handler, and Keyboard + Mobile touch controls.
`,
  godot: `
=== SPECIALIST PACK: GODOT 4 ENGINE (GDSCRIPT 4.x) ===
- Use Godot 4.x syntax strictly: @export, @onready, CharacterBody3D/2D, move_and_slide() with zero arguments, built-in velocity, static typing, and signal.connect().
- Start with the exact Scene Node Tree, then label every script fence with its filename (e.g. \`\`\`gdscript:player.gd).
`,
  roblox: `
=== SPECIALIST PACK: ROBLOX STUDIO (LUAU) ===
- Separate Server (ServerScriptService) and Client (StarterPlayerScripts / StarterGui) scripts cleanly.
- Validate all RemoteEvents server-side, use task.wait(), task.spawn(), RunService.Heartbeat, and typed Luau.
- Label every code fence with its Explorer path/filename (e.g. \`\`\`lua:ServerScriptService/GameManager.server.lua).
`,
  app: `
=== SPECIALIST PACK: FULL-STACK WEB & MOBILE APP ARCHITECT ===
- Deliver complete, responsive dark/glassmorphism apps with localStorage persistence, clean error handling, and keyboard shortcuts. Label fences with filenames (e.g. \`\`\`html:index.html or multi-file \`\`\`html:index.html + \`\`\`css:style.css + \`\`\`js:app.js).
`,
  general: `
=== SPECIALIST PACK: PRINCIPAL SOFTWARE ENGINEER ===
- Give direct, verified, production-grade code with concise architecture notes and zero filler.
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
  const { isOllama = false, temperature = 0.25, max_tokens = 12000, timeoutMs = 50000, useWebSearch = false } = opts;
  let url = isOllama ? OLLAMA_URL : OMNI_URL;
  let apiModel = model;
  const headers = { 'Content-Type': 'application/json', 'Authorization': 'Bearer omniroute' };
  const payload = { model: apiModel, messages, temperature, max_tokens };

  if (!isOllama) {
    if (model.startsWith('openrouter/')) {
      if (process.env.OPENROUTER_API_KEY) {
        url = 'https://openrouter.ai/api/v1/chat/completions';
        apiModel = model === 'openrouter/free' ? 'openrouter/free' : model.replace(/^openrouter\//, '');
        payload.model = apiModel;
        headers['Authorization'] = `Bearer ${process.env.OPENROUTER_API_KEY}`;
        headers['HTTP-Referer'] = 'https://nova-ai-vuzn.onrender.com';
        headers['X-Title'] = 'Nova AI v5 Agent Studio';
      } else if (IS_CLOUD) {
        throw new Error(`${model}: OPENROUTER_API_KEY not set`);
      }
    } else if (model.startsWith('groq/')) {
      if (process.env.GROQ_API_KEY) {
        url = 'https://api.groq.com/openai/v1/chat/completions';
        apiModel = model.replace(/^groq\//, '');
        payload.model = apiModel;
        headers['Authorization'] = `Bearer ${process.env.GROQ_API_KEY}`;
        if (useWebSearch && (apiModel === 'openai/gpt-oss-120b' || apiModel === 'openai/gpt-oss-20b')) {
          payload.tools = [{ type: 'browser_search' }];
        }
      } else if (IS_CLOUD) {
        throw new Error(`${model}: GROQ_API_KEY not set`);
      }
    } else if (model.startsWith('gemini/')) {
      if (process.env.GEMINI_API_KEY) {
        url = 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions';
        apiModel = model.replace(/^gemini\//, '');
        payload.model = apiModel;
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
      body: JSON.stringify(payload),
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
      if (body.length > 8e6) reject(new Error('Payload too large (max 8MB)'));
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

function extractHtmlOrCode(text) {
  const m = String(text || '').match(/```(?:html|htm)?(?::[^\n]*)?\r?\n([\s\S]*?)```/i);
  if (m && m[1]) return m[1].trim();
  const any = String(text || '').match(/```[\w.:/-]*\r?\n([\s\S]*?)```/);
  if (any && any[1]) return any[1].trim();
  return String(text || '').trim();
}

ensureFiles();

const server = http.createServer(async (req, res) => {
  try {
    const isLocal = isLocalRequest(req);
    const clientIP = req.headers['cf-connecting-ip'] || (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || req.socket.remoteAddress || 'unknown';

    if (req.method === 'GET' && req.url === '/api/health') {
      return sendJSON(res, 200, { ok: true, version: '5.0', uptime: Math.round(process.uptime()) });
    }

    if (req.method === 'GET' && req.url === '/') {
      const html = fs.readFileSync(HTML_FILE, 'utf8');
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      return res.end(html);
    }

    if (req.method === 'GET' && req.url === '/api/info') {
      return sendJSON(res, 200, {
        isLocal,
        version: '5.0',
        providers: {
          gemini: !!process.env.GEMINI_API_KEY || !IS_CLOUD,
          openrouter: !!process.env.OPENROUTER_API_KEY || !IS_CLOUD,
          groq: !!process.env.GROQ_API_KEY || !IS_CLOUD
        },
        docs: isLocal ? listDocs() : []
      });
    }

    // SELF-HEALING SANDBOX AUTO-FIX ENDPOINT
    if (req.method === 'POST' && req.url === '/api/autofix') {
      if (!checkRateLimit(clientIP, isLocal)) {
        return sendJSON(res, 429, { error: 'Rate limit reached. Wait a few seconds.' });
      }
      const t0 = Date.now();
      const { code = '', error = '', originalPrompt = '', pack = 'threejs' } = await parseBody(req);
      if (!code || !error) return sendJSON(res, 400, { error: 'Missing code or error trace.' });

      const fixMessages = [
        {
          role: 'system',
          content: 'You are Nova AI Self-Healing Debugger. Fix the runtime/syntax/WebGL crash reported by the sandbox. Return ONLY the complete, repaired, runnable HTML document inside a single ```html code block. Do not leave placeholders or omit any part of the app/game.' + (TRAINING_PACKS[pack] || '')
        },
        {
          role: 'user',
          content: `Original Task: ${originalPrompt || 'Fix web app/game'}\n\nSandbox Runtime Error:\n${error}\n\nBroken HTML Code:\n\`\`\`html\n${String(code).slice(0, 60000)}\n\`\`\`\n\nReturn the 100% fixed full HTML code.`
        }
      ];

      const fixed = await callWithFallback(
        [
          'openrouter/recursive/flint-v1.1:free',
          'gemini/gemini-4-hydrogen',
          'groq/openai/gpt-oss-120b',
          'openrouter/z-ai/glm-5.3:free',
          'gemini/gemini-helium',
          'groq/qwen/qwen3.8-27b'
        ],
        fixMessages,
        { temperature: 0.15, max_tokens: 14000, timeoutMs: 50000 }
      );

      const fixedCode = extractHtmlOrCode(fixed.content);
      return sendJSON(res, 200, {
        fixedCode,
        model: `Self-Heal (${fixed.model.split('/').pop()})`,
        ms: Date.now() - t0
      });
    }

    if (req.method === 'POST' && req.url === '/api/chat') {
      if (!checkRateLimit(clientIP, isLocal)) {
        return sendJSON(res, 429, { error: 'Rate limit reached (max 20/min). Please wait a few seconds.' });
      }

      const t0 = Date.now();
      const {
        message,
        history = [],
        memories = [],
        trainingRules = [],
        file = null,
        image = null,
        webSearch = false,
        mode = 'agent',
        pack = 'threejs'
      } = await parseBody(req);

      if (!message && !image) return sendJSON(res, 400, { error: 'Empty message' });

      const baseKnowledge = fs.readFileSync(KNOWLEDGE_FILE, 'utf8');
      let sysPrompt = baseKnowledge + '\n' + CORE_ENGINEERING_RULES + '\n' + (TRAINING_PACKS[pack] || TRAINING_PACKS.general);

      if (Array.isArray(trainingRules) && trainingRules.length) {
        sysPrompt += '\n=== CUSTOM USER TRAINING RULES ===\n' + trainingRules.slice(0, 20).map((r, i) => `${i + 1}. ${r.text || r}`).join('\n');
      }
      if (Array.isArray(memories) && memories.length) {
        sysPrompt += '\n=== USER MEMORIES ===\n' + memories.slice(0, 20).map(m => `- ${m.text || m}`).join('\n');
      }
      if (isLocal) {
        const docsText = getDocsContext(message || '');
        if (docsText) sysPrompt += '\n=== LOCAL PROJECT FILES ===\n' + docsText;
      }

      let userPrompt = message || 'Analyze this screenshot and build/fix the code.';
      if (file && file.name && file.content) {
        userPrompt += `\n\n--- ATTACHED CODE FILE: ${file.name} ---\n\`\`\`\n${String(file.content).slice(0, 45000)}\n\`\`\``;
      }

      const cleanHistory = history.slice(-10).map(m => ({ role: m.role, content: String(m.content || '').slice(0, 12000) }));

      // 1. VISION ROUTE (Auto-activates whenever a screenshot/image is attached)
      if (image) {
        const visionContent = [
          { type: 'text', text: userPrompt },
          { type: 'image_url', image_url: { url: image } }
        ];
        const visionMsgs = [{ role: 'system', content: sysPrompt }, ...cleanHistory, { role: 'user', content: visionContent }];
        const r = await callWithFallback(
          [
            'gemini/gemini-4-hydrogen',
            'openrouter/nvidia/nemotron-3.5-super-vl:free',
            'gemini/gemini-helium',
            'gemini/gemini-3.5-flash-lite',
            'openrouter/free'
          ],
          visionMsgs,
          { temperature: 0.25, max_tokens: 12000, timeoutMs: 55000 }
        );
        return sendJSON(res, 200, {
          reply: r.content,
          thinking: r.thinking,
          model: `👁️ Vision (${r.model.split('/').pop()})`,
          ms: Date.now() - t0
        });
      }

      // 2. OPTIONAL LIVE WEB RESEARCH STEP (Groq GPT-OSS 120B Browser Search)
      let webNotes = '';
      if (webSearch && mode !== 'offline') {
        try {
          const searchRes = await callWithFallback(
            ['groq/openai/gpt-oss-120b', 'groq/openai/gpt-oss-20b'],
            [
              { role: 'system', content: 'Use browser search to gather accurate, up-to-date API syntax, CDN links, or technical facts needed for this coding request. Summarize concisely with exact API names and links.' },
              { role: 'user', content: userPrompt }
            ],
            { temperature: 0.2, max_tokens: 1500, timeoutMs: 25000, useWebSearch: true }
          );
          webNotes = searchRes.content;
        } catch {
          webNotes = '';
        }
      }

      const enrichedPrompt = webNotes
        ? `${userPrompt}\n\n=== VERIFIED LIVE WEB RESEARCH ===\n${webNotes}`
        : userPrompt;

      const messages = [{ role: 'system', content: sysPrompt }, ...cleanHistory, { role: 'user', content: enrichedPrompt }];

      if (mode === 'offline') {
        if (!isLocal) return sendJSON(res, 403, { error: 'Offline Ollama mode is only available on the host laptop.' });
        const r = await callWithFallback(['llama3.2:1b', 'qwen3:1.7b'], messages, { isOllama: true, temperature: 0.3 });
        return sendJSON(res, 200, { reply: r.content, thinking: r.thinking, model: `Ollama (${r.model})`, ms: Date.now() - t0 });
      }

      // 3. AUTONOMOUS AGENT PIPELINE (Architect -> Frontier Coder -> Flint/120B QA Bug Hunter)
      if (mode === 'agent') {
        const stages = [];
        if (webNotes) stages.push({ stage: '0. Live Web Search (gpt-oss-120b)', text: webNotes });

        // Stage 1: Fast Systems Architect
        let blueprint = '';
        try {
          const arch = await callWithFallback(
            ['groq/qwen/qwen3.8-27b', 'groq/openai/gpt-oss-120b', 'gemini/gemini-helium'],
            [
              { role: 'system', content: 'You are Nova AI Systems Architect. Write a tight technical blueprint (max 220 words): file layout, core game/app loop, exact data structures, edge cases to avoid, and visual polish.' },
              { role: 'user', content: `Pack: ${pack}\nTask:\n${enrichedPrompt}` }
            ],
            { temperature: 0.25, max_tokens: 900, timeoutMs: 18000 }
          );
          blueprint = arch.content;
          stages.push({ stage: `1. Architect (${arch.model.split('/').pop()})`, text: blueprint });
        } catch (e) {
          stages.push({ stage: '1. Architect (Skipped)', text: e.message });
        }

        // Stage 2: Frontier Lead Coder
        const buildMessages = blueprint
          ? [...messages.slice(0, -1), { role: 'user', content: `${enrichedPrompt}\n\nFollow this verified blueprint:\n${blueprint}` }]
          : messages;

        const built = await callWithFallback(
          [
            'gemini/gemini-4-hydrogen',
            'openrouter/prime-intellect/intellect-4:free',
            'openrouter/z-ai/glm-5.3:free',
            'groq/openai/gpt-oss-120b',
            'openrouter/nvidia/nemotron-3-ultra-550b-a55b:free',
            'gemini/gemini-helium',
            'openrouter/free'
          ],
          buildMessages,
          { temperature: 0.2, max_tokens: 14000, timeoutMs: 48000 }
        );
        stages.push({ stage: `2. Lead Coder (${built.model.split('/').pop()})`, text: built.content });

        // Stage 3: Flint 1.1 / 120B QA Bug Hunter
        try {
          const qa = await callWithFallback(
            [
              'openrouter/recursive/flint-v1.1:free',
              'groq/openai/gpt-oss-120b',
              'gemini/gemini-helium',
              'groq/qwen/qwen3.8-27b'
            ],
            [
              {
                role: 'system',
                content: 'You are Nova AI QA Bug Hunter. Inspect the draft code for syntax bugs, broken imports, undefined variables, physics glitches, or lazy placeholders. Repair every defect and output ONLY the final complete, verified, copy-paste-ready solution (preserve filename labels on code fences). Do not mention the draft.' + (TRAINING_PACKS[pack] || '')
              },
              { role: 'user', content: `Task:\n${enrichedPrompt}\n\nDraft to Audit:\n${built.content}` }
            ],
            { temperature: 0.15, max_tokens: 14000, timeoutMs: 42000 }
          );
          stages.push({ stage: `3. QA Bug Hunter (${qa.model.split('/').pop()})`, text: 'Verified & repaired final build.' });
          return sendJSON(res, 200, {
            reply: qa.content,
            thinking: qa.thinking || built.thinking,
            model: `🔥 Agent (${built.model.split('/').pop()} → ${qa.model.split('/').pop()})`,
            stages,
            ms: Date.now() - t0
          });
        } catch {
          return sendJSON(res, 200, {
            reply: built.content,
            thinking: built.thinking,
            model: `🔥 Agent Builder (${built.model.split('/').pop()})`,
            stages,
            ms: Date.now() - t0
          });
        }
      }

      const routes = {
        procoder: {
          models: [
            'openrouter/prime-intellect/intellect-4:free',
            'openrouter/z-ai/glm-5.3:free',
            'gemini/gemini-4-hydrogen',
            'groq/openai/gpt-oss-120b',
            'openrouter/recursive/flint-v1.1:free',
            'openrouter/free'
          ],
          temp: 0.2,
          max: 14000,
          timeout: 55000
        },
        fast: {
          models: ['groq/qwen/qwen3.8-27b', 'groq/openai/gpt-oss-20b', 'gemini/gemini-3.5-flash-lite', 'openrouter/free'],
          temp: 0.5,
          max: 6000,
          timeout: 30000
        },
        gemini: {
          models: ['gemini/gemini-4-hydrogen', 'gemini/gemini-helium', 'gemini/gemini-3.5-flash-lite', 'groq/openai/gpt-oss-120b'],
          temp: 0.3,
          max: 14000,
          timeout: 50000
        }
      };

      const cfg = routes[mode] || routes.procoder;
      const r = await callWithFallback(cfg.models, messages, { temperature: cfg.temp, max_tokens: cfg.max, timeoutMs: cfg.timeout });
      return sendJSON(res, 200, {
        reply: r.content,
        thinking: r.thinking,
        model: (webNotes ? '🌐 ' : '') + r.model,
        stages: webNotes ? [{ stage: 'Live Web Search (gpt-oss-120b)', text: webNotes }] : undefined,
        ms: Date.now() - t0
      });
    }

    sendJSON(res, 404, { error: 'Not found' });
  } catch (err) {
    sendJSON(res, 500, { error: err.message });
  }
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Nova AI v5 (Autonomous Agent Studio) is live on port ${PORT}`);
});
