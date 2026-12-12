// شفوي (Shafawy) — AI oral-exam agent, Nabras Tech 4th app.
// Run: npm install && npm start      (PORT is respected)
// Env:
//   GEMINI_API_KEY    OPTIONAL: Google Gemini API key (free tier). When set, the
//                     مانو examiner uses Gemini. When unset, the server still works
//                     end-to-end with a clearly labeled local fallback evaluator
//                     (keyword-overlap scoring + scripted follow-ups) — the demo
//                     never crashes without a key.
//   GEMINI_MODEL      Model name, default "gemini-3.5-flash-lite". Swap models via
//                     this env var only — no code change needed.
//   GROQ_API_KEY      OPTIONAL: Groq API key (free tier, no card). Second free
//                     provider (DeepSeek R1 Distill / Llama 3.3 70B). When set,
//                     Groq is the automatic fallback if Gemini fails, or the
//                     primary when LLM_PROVIDER=groq.
//   GROQ_MODEL        Groq model name, default "deepseek-r1-distill-llama-70b".
//   MISTRAL_API_KEY   OPTIONAL: Mistral API key (La Plateforme, free Experiment
//                     tier). Third free provider (Mistral Large). When set, it
//                     is an automatic fallback if Gemini/Groq fail, or the
//                     primary when LLM_PROVIDER=mistral.
//   MISTRAL_MODEL     Mistral model name, default "mistral-large-latest".
//   OPENROUTER_API_KEY OPTIONAL: OpenRouter API key (free :free models, no
//                     card). Fourth free provider. When set, it is an
//                     automatic fallback if Gemini fails, or the primary
//                     when LLM_PROVIDER=openrouter. Free tier: 50 requests
//                     per day (20/min) on :free models.
//   OPENROUTER_MODEL  OpenRouter model name, default
//                     "google/gemma-4-31b-it:free" (Gemma 4 31B — strong
//                     Arabic, supports JSON response format). The :free
//                     roster rotates, so verify the id is still :free on
//                     https://openrouter.ai/api/v1/models before changing it.
//   CLOUDFLARE_API_TOKEN OPTIONAL: Cloudflare API token (Workers AI, free
//                     tier 10,000 Neurons/day, no card). Fifth free
//                     provider. When set together with CLOUDFLARE_ACCOUNT_ID,
//                     it is an automatic fallback, or the primary when
//                     LLM_PROVIDER=cloudflare.
//   CLOUDFLARE_ACCOUNT_ID Cloudflare account id (needed with the token).
//   CLOUDFLARE_MODEL  Cloudflare model name, default
//                     "@cf/meta/llama-3.3-70b-instruct-fp8-fast".
//   LLM_PROVIDER      Primary provider: "gemini" (default), "groq", "mistral",
//                     "openrouter" or "cloudflare".
//   Teacher accounts: teachers register with a username + password
//                     (POST /api/auth/register) and log in (POST
//                     /api/auth/login). Passwords are stored only as scrypt
//                     hashes ("saltHex:hashHex", N=16384 r=8 p=1, 64-byte
//                     key) in db.json — the password itself is NEVER stored
//                     or sent anywhere. Each teacher sees only their own
//                     exams and reports. Students do NOT log in: the student
//                     exam flow is public. NOTE: accounts live in db.json,
//                     which Render's free tier wipes on restart/redeploy,
//                     so a redeploy logs everyone out and deletes the
//                     teacher accounts unless a persistent store is added
//                     later (same free MongoDB Atlas M0 option as Chatly).
//   DELAY_FLAG_SEC    Seconds of silence before an answer counts as a cheating
//                     suspicion flag (default 25). Flag only — never auto-fail.
//   SHAFAWY_DATA_DIR  Data directory (default ./data). Store: db.json.
// Data: exams, sessions and reports are stored in $SHAFAWY_DATA_DIR/db.json
//       (same simple pattern as Chatly's db.json). On free Render the disk is
//       ephemeral, so data resets on restart/redeploy unless a persistent store
//       is added later (same free MongoDB Atlas M0 option as Chatly).
const express = require('express');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const E = process.env;
const PORT = Number(E.PORT || 3000);
const GEMINI_API_KEY = E.GEMINI_API_KEY || '';
const GEMINI_MODEL = E.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const GROQ_API_KEY = E.GROQ_API_KEY || '';
const GROQ_MODEL = E.GROQ_MODEL || 'deepseek-r1-distill-llama-70b';
const MISTRAL_API_KEY = E.MISTRAL_API_KEY || '';
const MISTRAL_MODEL = E.MISTRAL_MODEL || 'mistral-large-latest';
const OPENROUTER_API_KEY = E.OPENROUTER_API_KEY || '';
const OPENROUTER_MODEL = E.OPENROUTER_MODEL || 'google/gemma-4-31b-it:free';
const CLOUDFLARE_API_TOKEN = E.CLOUDFLARE_API_TOKEN || '';
const CLOUDFLARE_ACCOUNT_ID = E.CLOUDFLARE_ACCOUNT_ID || '';
const CLOUDFLARE_MODEL = E.CLOUDFLARE_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
const DELAY_FLAG_SEC = Number(E.DELAY_FLAG_SEC || 25);
const DATA_DIR = E.SHAFAWY_DATA_DIR || path.join(__dirname, 'data');
const DB_PATH = path.join(DATA_DIR, 'db.json');
// Primary provider: gemini (default), groq, mistral, openrouter or
// cloudflare. If the requested primary has no key, the next keyed provider
// becomes primary; with no keys at all the clearly labeled local fallback is
// used. The non-primary keyed providers are tried in turn if the primary
// call fails.
const HAS_GEMINI = !!GEMINI_API_KEY;
const HAS_GROQ = !!GROQ_API_KEY;
const HAS_MISTRAL = !!MISTRAL_API_KEY;
const HAS_OPENROUTER = !!OPENROUTER_API_KEY;
const HAS_CLOUDFLARE = !!(CLOUDFLARE_API_TOKEN && CLOUDFLARE_ACCOUNT_ID);
const WANT = String(E.LLM_PROVIDER || 'gemini').toLowerCase();
const LLM_MODE = WANT === 'openrouter'
  ? (HAS_OPENROUTER ? 'openrouter' : (HAS_GEMINI ? 'gemini' : (HAS_CLOUDFLARE ? 'cloudflare' : (HAS_GROQ ? 'groq' : (HAS_MISTRAL ? 'mistral' : 'fallback')))))
  : WANT === 'cloudflare'
    ? (HAS_CLOUDFLARE ? 'cloudflare' : (HAS_GEMINI ? 'gemini' : (HAS_OPENROUTER ? 'openrouter' : (HAS_GROQ ? 'groq' : (HAS_MISTRAL ? 'mistral' : 'fallback')))))
    : WANT === 'mistral'
      ? (HAS_MISTRAL ? 'mistral' : (HAS_GEMINI ? 'gemini' : (HAS_OPENROUTER ? 'openrouter' : (HAS_CLOUDFLARE ? 'cloudflare' : (HAS_GROQ ? 'groq' : 'fallback')))))
      : WANT === 'groq'
        ? (HAS_GROQ ? 'groq' : (HAS_GEMINI ? 'gemini' : (HAS_OPENROUTER ? 'openrouter' : (HAS_CLOUDFLARE ? 'cloudflare' : (HAS_MISTRAL ? 'mistral' : 'fallback')))))
        : (HAS_GEMINI ? 'gemini' : (HAS_OPENROUTER ? 'openrouter' : (HAS_CLOUDFLARE ? 'cloudflare' : (HAS_GROQ ? 'groq' : (HAS_MISTRAL ? 'mistral' : 'fallback')))));
const ACTIVE_MODEL = LLM_MODE === 'mistral' ? MISTRAL_MODEL : LLM_MODE === 'groq' ? GROQ_MODEL : LLM_MODE === 'openrouter' ? OPENROUTER_MODEL : LLM_MODE === 'cloudflare' ? CLOUDFLARE_MODEL : GEMINI_MODEL;

const app = express();
app.use(express.json({ limit: '1mb' }));

/* ---------------- teacher accounts (username + password) ----------------
   Replaces the old single shared-password site lock. Teachers register
   and log in; each teacher sees only their own exams and reports.
   Students do NOT log in — the student exam flow stays public.
   Passwords are stored only as scrypt hashes ("saltHex:hashHex",
   N=16384 r=8 p=1, 64-byte key) in db.json. Sessions are random
   32-byte tokens in an HttpOnly SameSite=Lax cookie, 12h expiry.
   NOTE: accounts live in db.json, which Render's free tier wipes on
   restart/redeploy — a redeploy logs everyone out and deletes the
   teacher accounts unless a persistent store is added later. */
const SESSIONS = new Map(); // token -> { userId, expiry }
const LOGIN_ATTEMPTS = new Map(); // ip -> { count, resetAt }
const REGISTER_ATTEMPTS = new Map(); // ip -> { count, resetAt }
const SESSION_TTL_MS = 12 * 60 * 60 * 1000;
const MAX_LOGIN_ATTEMPTS = 10;
const LOGIN_WINDOW_MS = 15 * 60 * 1000;
const MAX_REGISTER_ATTEMPTS = 5;
const REGISTER_WINDOW_MS = 60 * 60 * 1000;


function parseCookies(header) {
  const out = {};
  String(header || '').split(';').forEach(part => {
    const i = part.indexOf('=');
    if (i > 0) out[part.slice(0, i).trim()] = decodeURIComponent(part.slice(i + 1).trim());
  });
  return out;
}
function hashPassword(pw) {
  const salt = crypto.randomBytes(16);
  const hash = crypto.scryptSync(String(pw), salt, 64, { N: 16384, r: 8, p: 1 });
  return salt.toString('hex') + ':' + hash.toString('hex');
}
function verifyPassword(pw, stored) {
  try {
    const parts = String(stored || '').split(':');
    const salt = Buffer.from(parts[0], 'hex');
    const hash = Buffer.from(parts[1], 'hex');
    if (salt.length !== 16 || hash.length !== 64) return false;
    const derived = crypto.scryptSync(String(pw || ''), salt, 64, { N: 16384, r: 8, p: 1 });
    return derived.length === hash.length && crypto.timingSafeEqual(derived, hash);
  } catch (e) { return false; }
}
function clientIp(req) {
  const fwd = String(req.headers['x-forwarded-for'] || '').split(',')[0].trim();
  return fwd || req.socket.remoteAddress || 'unknown';
}
function getSessionUser(req) {
  const token = parseCookies(req.headers.cookie || '').shafawy_session;
  if (!token || !SESSIONS.has(token)) return null;
  const s = SESSIONS.get(token);
  if (!s || s.expiry <= Date.now()) { SESSIONS.delete(token); return null; }
  const user = (DB.users || {})[s.userId];
  if (!user) { SESSIONS.delete(token); return null; }
  return user;
}
function issueSession(res, req, userId) {
  const token = crypto.randomBytes(32).toString('hex');
  SESSIONS.set(token, { userId, expiry: Date.now() + SESSION_TTL_MS });
  const isHttps = req.secure || req.headers['x-forwarded-proto'] === 'https';
  res.cookie('shafawy_session', token, {
    httpOnly: true, sameSite: 'lax', path: '/', maxAge: SESSION_TTL_MS,
    secure: !!isHttps
  });
}
function clearSession(req, res) {
  const token = parseCookies(req.headers.cookie || '').shafawy_session;
  if (token) SESSIONS.delete(token);
  res.clearCookie('shafawy_session', { path: '/' });
}
// Teacher-only routes: 401 unless the request carries a valid teacher session.
function requireTeacher(req, res, next) {
  const user = getSessionUser(req);
  if (!user) return res.status(401).json({ error: 'login_required' });
  req.teacher = user;
  next();
}
function rateLimitCheck(map, ip, max, windowMs) {
  const nowMs = Date.now();
  let rec = map.get(ip);
  if (!rec || rec.resetAt <= nowMs) rec = { count: 0, resetAt: nowMs + windowMs };
  if (rec.count >= max) return { limited: true, rec };
  return { limited: false, rec };
}
// Security headers for every response.
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'no-referrer');
  next();
});

/* ---------------- auth API ---------------- */
function validUsername(u) {
  const s = String(u || '').trim();
  if (s.length < 2 || s.length > 30) return null;
  // Letters (Arabic or Latin), digits, underscore, dot, dash. No spaces.
  if (!/^[\p{L}\p{N}_.\-]+$/u.test(s)) return null;
  return s;
}

app.post('/api/auth/register', async (req, res) => {
  const ip = clientIp(req);
  const chk = rateLimitCheck(REGISTER_ATTEMPTS, ip, MAX_REGISTER_ATTEMPTS, REGISTER_WINDOW_MS);
  if (chk.limited) return res.status(429).json({ error: 'محاولات تسجيل كثيرة — حاول بعد ساعة.' });
  const username = validUsername(req.body && req.body.username);
  const password = String((req.body && req.body.password) || '');
  if (!username) return res.status(400).json({ error: 'اسم المستخدم يجب أن يكون من حرفين إلى 30 حرفاً (حروف وأرقام و _ . - بدون مسافات).' });
  if (password.length < 6) return res.status(400).json({ error: 'كلمة السر يجب أن تكون 6 أحرف على الأقل.' });
  const lower = username.toLowerCase();
  const users = DB.users || {};
  for (const u of Object.values(users)) {
    if (u.usernameLower === lower) return res.status(409).json({ error: 'اسم المستخدم مستخدم بالفعل — اختر اسماً آخر.' });
  }
  chk.rec.count++;
  REGISTER_ATTEMPTS.set(ip, chk.rec);
  const user = { id: rid(), username, usernameLower: lower, passwordHash: hashPassword(password), created: now() };
  DB.users = users;
  DB.users[user.id] = user;
  saveDB();
  issueSession(res, req, user.id);
  return res.json({ ok: true, username: user.username });
});

app.post('/api/auth/login', async (req, res) => {
  const ip = clientIp(req);
  const chk = rateLimitCheck(LOGIN_ATTEMPTS, ip, MAX_LOGIN_ATTEMPTS, LOGIN_WINDOW_MS);
  if (chk.limited) return res.status(429).json({ error: 'محاولات دخول كثيرة — استنى 15 دقيقة وحاول تاني.' });
  const username = String((req.body && req.body.username) || '').trim();
  const password = String((req.body && req.body.password) || '');
  const users = DB.users || {};
  let user = null;
  for (const u of Object.values(users)) {
    if (u.usernameLower === username.toLowerCase()) { user = u; break; }
  }
  const ok = user && verifyPassword(password, user.passwordHash);
  if (!ok) {
    chk.rec.count++;
    LOGIN_ATTEMPTS.set(ip, chk.rec);
    await new Promise(r => setTimeout(r, 400));
    return res.status(401).json({ error: 'اسم المستخدم أو كلمة السر غير صحيحة.' });
  }
  LOGIN_ATTEMPTS.delete(ip);
  issueSession(res, req, user.id);
  return res.json({ ok: true, username: user.username });
});

app.post('/api/auth/logout', (req, res) => {
  clearSession(req, res);
  return res.json({ ok: true });
});

app.get('/api/me', (req, res) => {
  const user = getSessionUser(req);
  if (!user) return res.json({ loggedIn: false });
  return res.json({ loggedIn: true, username: user.username });
});

/* ---------------- store (db.json, Chatly-style) ---------------- */
const DEFAULT_DB = { users: {}, exams: {}, sessions: {}, reports: {} };
let DB = JSON.parse(JSON.stringify(DEFAULT_DB));
function loadDB() {
  try {
    const raw = fs.readFileSync(DB_PATH, 'utf8');
    const p = JSON.parse(raw);
    if (p && typeof p === 'object') DB = Object.assign(JSON.parse(JSON.stringify(DEFAULT_DB)), p);
  } catch (e) { /* first run */ }
}
function saveDB() {
  try {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    const tmp = DB_PATH + '.tmp';
    fs.writeFileSync(tmp, JSON.stringify(DB));
    fs.renameSync(tmp, DB_PATH);
  } catch (e) { console.error('db save failed', e.message); }
}
loadDB();
const rid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
const now = () => Date.now();

/* ---------------- examiner system prompt ---------------- */
let EXAMINER_PROMPT = '';
try { EXAMINER_PROMPT = fs.readFileSync(path.join(__dirname, 'prompts', 'mano-examiner.md'), 'utf8'); }
catch (e) { EXAMINER_PROMPT = 'You are مانو, a friendly oral examiner who speaks formal Modern Standard Arabic (فصحى). Ask one question at a time, evaluate answers by meaning, understand student requests (another question, repeat, hint, skip, finish), and reply in JSON only.'; }

/* ---------------- Gemini (free tier) via REST fetch ---------------- */
async function geminiJSON(prompt, { timeoutMs = 60000 } = {}) {
  const url = 'https://generativelanguage.googleapis.com/v1beta/models/' +
    encodeURIComponent(GEMINI_MODEL) + ':generateContent?key=' + encodeURIComponent(GEMINI_API_KEY);
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.4, responseMimeType: 'application/json' }
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('Gemini HTTP ' + res.status);
    const data = await res.json();
    const text = (data.candidates && data.candidates[0] && data.candidates[0].content &&
      data.candidates[0].content.parts || []).map(p => p.text || '').join('');
    return parseJSONLoose(text);
  } finally { clearTimeout(t); }
}
function parseJSONLoose(text) {
  if (!text) throw new Error('empty LLM response');
  let t = String(text).trim().replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/, '');
  try { return JSON.parse(t); } catch (e) {
    const m = t.match(/\{[\s\S]*\}/);
    if (m) return JSON.parse(m[0]);
    throw e;
  }
}

/* ---------------- Groq (free tier, no card) via OpenAI-compatible API ---------------- */
async function groqJSON(prompt, { timeoutMs = 60000 } = {}) {
  const url = 'https://api.groq.com/openai/v1/chat/completions';
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'authorization': 'Bearer ' + GROQ_API_KEY },
      body: JSON.stringify({
        model: GROQ_MODEL,
        messages: [
          { role: 'system', content: 'You are مانو, a friendly oral examiner who speaks formal Modern Standard Arabic (فصحى). Reply in JSON only.' },
          { role: 'user', content: prompt }
        ],
        temperature: 0.4
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('Groq HTTP ' + res.status);
    const data = await res.json();
    const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
    // Reasoning models keep their thinking in a separate field; strip any
    // inline <think> block so only the JSON answer reaches the parser.
    const text = String(msg.content || '').replace(/<think>[\s\S]*?<\/think>/g, '');
    return parseJSONLoose(text);
  } finally { clearTimeout(t); }
}
/* ---------------- Mistral (free Experiment tier) via La Plateforme API ---------------- */
async function mistralJSON(prompt, { timeoutMs = 60000 } = {}) {
  const url = 'https://api.mistral.ai/v1/chat/completions';
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'authorization': 'Bearer ' + MISTRAL_API_KEY },
      body: JSON.stringify({
        model: MISTRAL_MODEL,
        messages: [
          { role: 'system', content: 'You are مانو, a friendly oral examiner who speaks formal Modern Standard Arabic (فصحى). Reply in JSON only.' },
          { role: 'user', content: prompt }
        ],
        temperature: 0.4,
        response_format: { type: 'json_object' }
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('Mistral HTTP ' + res.status);
    const data = await res.json();
    const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
    // Strip any inline <think> block, same as groqJSON, so only the JSON
    // answer reaches the parser.
    const text = String(msg.content || '').replace(/<think>[\s\S]*?<\/think>/g, '');
    return parseJSONLoose(text);
  } finally { clearTimeout(t); }
}
/* ---------------- OpenRouter (free :free models, no card) ----------------
   OpenAI-compatible API. Free tier: 50 requests/day (20/min) on models
   whose id ends in :free. The roster rotates — the default model below was
   verified :free on 2026-12-09 via https://openrouter.ai/api/v1/models. */
async function openrouterJSON(prompt, { timeoutMs = 60000 } = {}) {
  const url = 'https://openrouter.ai/api/v1/chat/completions';
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'authorization': 'Bearer ' + OPENROUTER_API_KEY,
        'HTTP-Referer': 'https://shafawy.onrender.com',
        'X-Title': 'Shafawy'
      },
      body: JSON.stringify({
        model: OPENROUTER_MODEL,
        messages: [
          { role: 'system', content: 'You are مانو, a friendly oral examiner who speaks formal Modern Standard Arabic (فصحى). Reply in JSON only.' },
          { role: 'user', content: prompt }
        ],
        temperature: 0.4,
        response_format: { type: 'json_object' }
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('OpenRouter HTTP ' + res.status);
    const data = await res.json();
    const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
    const text = String(msg.content || '').replace(/<think>[\s\S]*?<\/think>/g, '');
    return parseJSONLoose(text);
  } finally { clearTimeout(t); }
}
/* ---------------- Cloudflare Workers AI (free tier, no card) ---------------
   OpenAI-compatible endpoint (see Cloudflare docs, "OpenAI compatible API
   endpoints"). Free tier: 10,000 Neurons/day, 300 requests/min. The model
   below is listed on https://developers.cloudflare.com/workers-ai/models/ */
async function cloudflareJSON(prompt, { timeoutMs = 60000 } = {}) {
  const url = 'https://api.cloudflare.com/client/v4/accounts/' +
    encodeURIComponent(CLOUDFLARE_ACCOUNT_ID) + '/ai/v1/chat/completions';
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'authorization': 'Bearer ' + CLOUDFLARE_API_TOKEN },
      body: JSON.stringify({
        model: CLOUDFLARE_MODEL,
        messages: [
          { role: 'system', content: 'You are مانو, a friendly oral examiner who speaks formal Modern Standard Arabic (فصحى). Reply in JSON only.' },
          { role: 'user', content: prompt }
        ],
        temperature: 0.4,
        response_format: { type: 'json_object' }
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('Cloudflare HTTP ' + res.status);
    const data = await res.json();
    const msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
    const text = String(msg.content || '').replace(/<think>[\s\S]*?<\/think>/g, '');
    return parseJSONLoose(text);
  } finally { clearTimeout(t); }
}
/* Route one LLM call through the primary provider, falling back to the other
   keyed provider on failure. Returns { data, llm } so callers label the turn
   with the provider that actually answered. A fast failure (HTTP 503/429 or a
   bad response, under ~15s) is retried once — the free tier blips often, and a
   retry is cheap; a slow timeout is not retried, so a dead provider still
   falls through to the local evaluator quickly. */
async function callWithFastRetry(fn) {
  const t0 = Date.now();
  try { return await fn(); }
  catch (e) {
    if (Date.now() - t0 < 15000) {
      console.warn('LLM fast failure, retrying once (' + e.message + ')');
      return await fn();
    }
    throw e;
  }
}
/* Try order per primary provider: primary first, then the other keyed
   providers in preference order gemini → cloudflare → openrouter → groq →
   mistral. Cloudflare sits ahead of OpenRouter because OpenRouter's free
   model (google/gemma-4-31b-it:free) failed 3 times with HTTP 429 on
   2026-12-10, while Cloudflare Llama 3.3 answered in ~1-3s. With gemini
   primary: gemini → cloudflare → openrouter → groq → mistral. With
   openrouter primary: openrouter → gemini → cloudflare → groq → mistral.
   With cloudflare primary: cloudflare → gemini → openrouter → groq →
   mistral. Mistral/groq primaries follow the same rule (primary first,
   then gemini → cloudflare → openrouter, then the remaining provider). */
const PROVIDER_ORDER = {
  mistral: ['mistral', 'gemini', 'cloudflare', 'openrouter', 'groq'],
  gemini: ['gemini', 'cloudflare', 'openrouter', 'groq', 'mistral'],
  groq: ['groq', 'gemini', 'cloudflare', 'openrouter', 'mistral'],
  openrouter: ['openrouter', 'gemini', 'cloudflare', 'groq', 'mistral'],
  cloudflare: ['cloudflare', 'gemini', 'openrouter', 'groq', 'mistral']
};
async function llmJSON(prompt) {
  const order = PROVIDER_ORDER[LLM_MODE] || ['gemini', 'cloudflare', 'openrouter', 'groq', 'mistral'];
  let lastErr = null;
  for (const p of order) {
    if (p === 'gemini' && HAS_GEMINI) {
      try { return { data: await callWithFastRetry(() => geminiJSON(prompt)), llm: 'gemini' }; }
      catch (e) { lastErr = e; console.warn('Gemini call failed (' + e.message + ') — trying fallback provider'); }
    }
    if (p === 'openrouter' && HAS_OPENROUTER) {
      try { return { data: await callWithFastRetry(() => openrouterJSON(prompt)), llm: 'openrouter' }; }
      catch (e) { lastErr = e; console.warn('OpenRouter call failed (' + e.message + ') — trying fallback provider'); }
    }
    if (p === 'cloudflare' && HAS_CLOUDFLARE) {
      try { return { data: await callWithFastRetry(() => cloudflareJSON(prompt)), llm: 'cloudflare' }; }
      catch (e) { lastErr = e; console.warn('Cloudflare call failed (' + e.message + ') — trying fallback provider'); }
    }
    if (p === 'groq' && HAS_GROQ) {
      try { return { data: await callWithFastRetry(() => groqJSON(prompt)), llm: 'groq' }; }
      catch (e) { lastErr = e; console.warn('Groq call failed (' + e.message + ') — trying fallback provider'); }
    }
    if (p === 'mistral' && HAS_MISTRAL) {
      try { return { data: await callWithFastRetry(() => mistralJSON(prompt)), llm: 'mistral' }; }
      catch (e) { lastErr = e; console.warn('Mistral call failed (' + e.message + ') — trying fallback provider'); }
    }
  }
  throw lastErr || new Error('no LLM provider available');
}

/* ---------------- local fallback (no key — demo never breaks) ----------------
   Keyword-overlap scoring against the model answer + scripted formal-Arabic
   follow-ups. Clearly labeled as "fallback" in every response/report. */
const AR_STOP = new Set(('من في إلى على عن أن إن ما لا لم لن هو هي هم نحن أنا أنت هذا هذه ذلك التي الذي الذين كان كانت يكون تكون كما ثم أو و ف ب ل ك قد كل بعض غير بعد قبل عند بين مع دون حتى إذا لو'.split(' ')));
/* Light Arabic normalization so dialect and formal-Arabic answers match the model
   answer by meaning: "بيهضم"→"هضم"، "واللعاب"→"لعاب"، "بتقطع"→"تقطع".
   Applied identically to both sides, so it can only help matching — which
   fits the rule "grade by meaning, never require the book's exact wording". */
function normWord(w) {
  w = String(w).replace(/^[وفبلك]+/, '');   // واو/فاء العطف وحروف الجر
  w = w.replace(/^ال/, '');                  // أداة التعريف
  w = w.replace(/^(ي|ت|ن|ا)/, '');           // بادئة الفعل (يهضم←هضم)
  w = w.replace(/(ة|ه|ات|ون|ين|ان|ها|هم|كم|نا)$/, ''); // لواحق شائعة
  return w;
}
function tokens(s) {
  return String(s || '').replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/)
    .map(w => normWord(w.trim())).filter(w => w.length > 1 && !AR_STOP.has(w));
}
function overlapScore(studentAnswer, modelAnswer) {
  const a = new Set(tokens(modelAnswer));
  const b = tokens(studentAnswer);
  if (!a.size || !b.length) return 0;
  const hit = b.filter(w => a.has(w)).length;
  return Math.min(1, hit / Math.max(1, a.size * 0.6));
}
function fallbackEvaluate(q, studentAnswer) {
  const r = overlapScore(studentAnswer, q.modelAnswer || '');
  if (r >= 0.55) return { verdict: 'correct', score: 8 + Math.round(r * 2), feedback: 'إجابة صحيحة بالمعنى، أحسنت.', strengths: ['وصل المعنى الصحيح'], weaknesses: [] };
  if (r >= 0.25) return { verdict: 'partial', score: 4 + Math.round(r * 4), feedback: 'إجابة ناقصة، اقتربتَ من الإجابة الصحيحة.', strengths: ['ذكر جزءاً من الإجابة'], weaknesses: ['تنقصها نقاط جوهرية من الإجابة'] };
  return { verdict: 'wrong', score: Math.round(r * 6), feedback: 'الإجابة غير صحيحة، دعني أسألك بطريقة أخرى.', strengths: [], weaknesses: ['الإجابة بعيدة عن المطلوب'] };
}
const FOLLOWUP_LINES = [
  'هل يمكنك التوضيح أكثر؟ ما النقطة الأساسية التي تريد أن أسمعها؟',
  'اقتربتَ من الإجابة، واصل — ماذا يمكنك أن تضيف عن هذا الموضوع؟',
  'حسناً، لكن الإجابة ينقصها جزء مهم — فكّر مجدداً وأخبرني.'
];
function fallbackQuestionsFromLesson(lesson, count) {
  const sentences = String(lesson || '').split(/[.\n؛]+/).map(s => s.trim()).filter(s => s.length > 20).slice(0, count * 2);
  const clip = s => { const t = String(s || '').slice(0, 110); const i = t.lastIndexOf(' '); return (i > 60 ? t.slice(0, i) : t).trim(); };
  const qs = [];
  const templates = [
    s => ({ text: 'اشرح باختصار: ' + clip(s) + '؟', topic: 'شرح من الدرس' }),
    s => ({ text: 'ما المقصود بـ: ' + clip(s) + '؟', topic: 'تعريف من الدرس' }),
    s => ({ text: 'لماذا يحدث ذلك؟ ' + clip(s.replace(/^ثم\s+/, '')), topic: 'تفسير من الدرس' })
  ];
  for (let i = 0; i < count; i++) {
    const s = sentences[i % Math.max(1, sentences.length)] || 'موضوع الدرس';
    const t = templates[i % templates.length](s);
    qs.push({ n: i + 1, text: t.text, modelAnswer: s, rubric: 'يذكر النقاط الجوهرية في: ' + s.slice(0, 80), topic: t.topic });
  }
  return qs;
}

/* ---------------- student requests during the exam ----------------
   The student may send a REQUEST instead of an answer ("I want another
   question", "repeat the question"...). Detect it deterministically
   (both فصحى and Egyptian phrasings — students speak either) BEFORE
   calling the LLM, so requests are always understood. Only short
   messages (<= 10 words) count as requests, so a real answer that
   merely mentions the word "question" is never misclassified. */
function detectRequest(text) {
  const t = String(text || '').trim()
    .replace(/[؟?!.،,]+$/g, '').trim()
    .replace(/[ً-ٓٓ]/g, '').replace(/[\u064B-\u0652\u0670]/g, ''); // strip Arabic diacritics
  const words = t.split(/\s+/).filter(Boolean);
  if (!t || words.length > 10) return null;
  const has = (...res) => res.some(re => re.test(t));
  // Repeat first: "قول السؤال تاني" repeats the question, not a new one.
  if (has(/أعد\s*السؤال/, /كرر\s*السؤال/, /عيد\s*السؤال/, /تعيد\s*السؤال/, /قول\s*السؤال\s*تاني/, /ما\s*سمعت(ش)?\s*السؤال/, /إعادة\s*السؤال/, /ممكن\s*تعيد\s*السؤال/)) return 'repeat';
  if (has(/سؤال\s*(تاني|ثاني|آخر|اخر|جديد|غير|تانى)/, /غير\s*السؤال/, /بدل\s*السؤال/, /هات\s*سؤال/, /سؤال\s*غير\s*(ده|هذا|ذا)/, /أريد\s*سؤالا?\s*(آخر|جديد)?/, /عايز\s*سؤال/)) return 'newQuestion';
  if (has(/تخط(ى|ي)?\s*(هذا\s*)?السؤال/, /عدي\s*السؤال/, /السؤال\s*(التالي|اللي\s*بعده|الذي\s*يليه)/, /سيب\s*السؤال/, /اترك\s*السؤال/)) return 'skip';
  if (has(/تلميح/, /ساعدني/, /ساعدنى/, /محتاج\s*مساعدة/, /عايز\s*مساعدة/)) return 'hint';
  if (has(/اشرح\s*السؤال/, /وضح\s*السؤال/, /توضيح\s*السؤال/, /لم\s*أفهم\s*السؤال/, /مش\s*فاهم/, /ما\s*فهمت\s*السؤال/, /لم\s*أفهم/)) return 'explain';
  if (has(/أنه(ِ|ي)?\s*الامتحان/, /انهي\s*الامتحان/, /خلص\s*الامتحان/, /كفاية/, /كفى/, /إنهاء\s*الامتحان/, /أوقف\s*الامتحان/)) return 'finish';
  if (has(/كم\s*سؤالا?\s*(بقي|بقى|باقي|متبقي)/, /باقي\s*كم\s*سؤال/, /فاضل\s*كم\s*سؤال/)) return 'status';
  return null;
}

/* Small LLM helpers for student requests. Both fall back to a safe
   template when the LLM is unavailable, so a request never fails. */
async function hintFor(q) {
  const fallback = 'تلميح: ركّز على ' + (q.topic || 'الفكرة الأساسية في السؤال') + '، وفكّر في النقاط الجوهرية المرتبطة بها.';
  if (LLM_MODE === 'fallback') return fallback;
  const prompt = 'أنت مانو، ممتحن شفوي يتحدث اللغة العربية الفصحى.\n\n' +
    'السؤال: ' + q.text + '\nالإجابة النموذجية (لا تكشفها للطالب): ' + (q.modelAnswer || '') +
    '\nمعيار التصحيح: ' + (q.rubric || '') +
    '\n\nاكتب تلميحاً واحداً قصيراً باللغة العربية الفصحى يقرّب الطالب من الإجابة دون أن يعطيها.\nأجب بكائن JSON فقط: {"hint": "نص التلميح"}';
  try {
    const { data } = await llmJSON(prompt);
    const t = String((data && data.hint) || '').trim();
    if (t) return t.slice(0, 300);
  } catch (e) { console.warn('hint failed (' + e.message + ')'); }
  return fallback;
}
async function explainQuestion(q) {
  if (LLM_MODE === 'fallback') return q.text;
  const prompt = 'أنت مانو، ممتحن شفوي يتحدث اللغة العربية الفصحى.\n\n' +
    'السؤال: ' + q.text + '\nالإجابة النموذجية (لا تكشفها للطالب): ' + (q.modelAnswer || '') +
    '\n\nأعد صياغة السؤال بكلمات أبسط وأوضح باللغة العربية الفصحى، دون أن تكشف الإجابة أو أي جزء منها.\nأجب بكائن JSON فقط: {"rephrasedQuestion": "صياغة السؤال المبسطة"}';
  try {
    const { data } = await llmJSON(prompt);
    const t = String((data && data.rephrasedQuestion) || '').trim();
    if (t) return t.slice(0, 500);
  } catch (e) { console.warn('explain failed (' + e.message + ')'); }
  return q.text;
}

/* Handle one student request (not an answer). Returns the JSON response
   object for the client, or null if the request could not be handled
   (the caller then falls through to normal evaluation). Requests are
   never scored. ctx: { answer, modality, delaySec, flags, q, modelData } */
async function handleStudentRequest(sess, ex, action, ctx) {
  const q = ctx.q;
  const total = ex.questions.length;
  const qNum = sess.currentIndex + 1;
  const base = { ok: true, verdict: 'request', score: null, flags: ctx.flags || [], llm: LLM_MODE, questionNumber: qNum, totalQuestions: total };
  const currentQ = { n: q.n, text: q.text, topic: q.topic };
  if (action === 'repeat') {
    sess.lastQuestionAt = now(); saveDB();
    return Object.assign({}, base, {
      feedback: 'سأعيد السؤال.', reply: 'سأعيد السؤال: ' + q.text,
      nextAction: 'repeat', question: currentQ
    });
  }
  if (action === 'status') {
    const remaining = total - sess.currentIndex;
    const leftText = remaining === 1 ? 'بقي سؤال واحد' : remaining === 2 ? 'بقي سؤالان' : 'بقي ' + remaining + ' أسئلة';
    sess.lastQuestionAt = now(); saveDB();
    return Object.assign({}, base, {
      feedback: leftText + ' في هذا الامتحان.',
      reply: leftText + ' في هذا الامتحان. والسؤال الحالي هو: ' + q.text,
      nextAction: 'repeat', question: currentQ
    });
  }
  if (action === 'hint') {
    const hint = (ctx.modelData && ctx.modelData.hint) || await hintFor(q);
    sess.lastQuestionAt = now(); saveDB();
    return Object.assign({}, base, {
      feedback: hint, reply: 'إليك تلميحاً: ' + hint,
      nextAction: 'hint', hint, question: currentQ
    });
  }
  if (action === 'explain') {
    const rephrased = (ctx.modelData && ctx.modelData.rephrasedQuestion) || await explainQuestion(q);
    sess.lastQuestionAt = now(); saveDB();
    return Object.assign({}, base, {
      feedback: 'سأوضح السؤال.', reply: 'السؤال بصياغة أوضح: ' + rephrased,
      nextAction: 'explain', rephrasedQuestion: rephrased,
      question: { n: q.n, text: rephrased, topic: q.topic }
    });
  }
  if (action === 'skip') {
    sess.results.push({ n: q.n, question: q.text, topic: q.topic, answer: ctx.answer, modality: ctx.modality, verdict: 'skipped', score: 0, feedback: 'تم تخطي السؤال بطلب من الطالب.', delaySec: ctx.delaySec, llm: LLM_MODE, flags: ctx.flags || [] });
    sess.awaitingFollowup = false;
    sess.currentIndex += 1; sess.followupsUsed = 0;
    if (sess.currentIndex >= total) {
      sess.state = 'finished'; sess.finished = now();
      const report = buildReport(sess);
      report.originCheck = await originCheckForSession(sess);
      DB.reports[sess.id] = report; saveDB();
      return Object.assign({}, base, {
        feedback: 'تم تخطي السؤال.', reply: 'تم تخطي السؤال. انتهى الامتحان، تقريرك جاهز.',
        nextAction: 'finish', report, questionNumber: total
      });
    }
    const nq = (sess.questionOverrides && sess.questionOverrides[sess.currentIndex]) || ex.questions[sess.currentIndex];
    sess.lastQuestionAt = now(); saveDB();
    return Object.assign({}, base, {
      feedback: 'تم تخطي السؤال.', reply: 'تم تخطي السؤال، ننتقل إلى السؤال التالي.',
      nextAction: 'next', question: { n: nq.n, text: nq.text, topic: nq.topic },
      questionNumber: sess.currentIndex + 1
    });
  }
  if (action === 'newQuestion') {
    sess.newQuestionsUsed = (sess.newQuestionsUsed || 0) + 1;
    if (sess.newQuestionsUsed > 3) {
      sess.lastQuestionAt = now(); saveDB();
      return Object.assign({}, base, {
        feedback: 'لقد طلبتَ سؤالاً جديداً ثلاث مرات في هذا الامتحان.',
        reply: 'لقد طلبتَ سؤالاً جديداً ثلاث مرات في هذا الامتحان، لنكمل السؤال الحالي: ' + q.text,
        nextAction: 'repeat', question: currentQ
      });
    }
    const asked = ex.questions.map(x => x.text);
    let fresh = null;
    try {
      const source = (ex.lesson && ex.lesson.trim().length >= 20)
        ? ex.lesson
        : ('الموضوع: ' + (q.topic || '') + '\n' + (q.modelAnswer || '') + '\n' + (q.rubric || ''));
      const gen = await generateQuestions(source, 1, ex.difficulty);
      fresh = (gen.questions || []).find(x => x.text && !asked.includes(x.text)) || null;
    } catch (e) { console.warn('new question generation failed (' + e.message + ')'); }
    if (!fresh) {
      sess.lastQuestionAt = now(); saveDB();
      return Object.assign({}, base, {
        feedback: 'تعذّر توليد سؤال جديد الآن.',
        reply: 'تعذّر توليد سؤال جديد الآن، لنكمل السؤال الحالي: ' + q.text,
        nextAction: 'repeat', question: currentQ
      });
    }
    sess.results.push({ n: q.n, question: q.text, topic: q.topic, answer: ctx.answer, modality: ctx.modality, verdict: 'skipped', score: 0, feedback: 'تم تخطي السؤال بطلب من الطالب.', delaySec: ctx.delaySec, llm: LLM_MODE, flags: ctx.flags || [] });
    fresh.n = q.n;
    sess.questionOverrides = sess.questionOverrides || {};
    sess.questionOverrides[sess.currentIndex] = fresh;
    sess.awaitingFollowup = false; sess.followupsUsed = 0; sess.lastQuestionAt = now();
    saveDB();
    return Object.assign({}, base, {
      feedback: 'سؤال جديد من الدرس.', reply: 'حسناً، إليك سؤالاً جديداً من الدرس: ' + fresh.text,
      nextAction: 'newQuestion', question: { n: fresh.n, text: fresh.text, topic: fresh.topic }
    });
  }
  if (action === 'finish') {
    if (sess.state !== 'finished') { sess.state = 'finished'; sess.finished = now(); }
    const report = buildReport(sess);
    report.originCheck = await originCheckForSession(sess);
    DB.reports[sess.id] = report; saveDB();
    return Object.assign({}, base, {
      feedback: 'تم إنهاء الامتحان بناءً على طلبك.', reply: 'تم إنهاء الامتحان بناءً على طلبك. تقريرك جاهز.',
      nextAction: 'finish', report
    });
  }
  return null;
}

/* ---------------- LLM: generate questions from lesson ---------------- */
async function generateQuestions(lesson, count, difficulty) {
  if (LLM_MODE === 'fallback') {
    return { questions: fallbackQuestionsFromLesson(lesson, count), llm: 'fallback' };
  }
  const prompt = EXAMINER_PROMPT + '\n\n---\nمهمتك الآن: توليد أسئلة امتحان شفوي من الدرس التالي.\n' +
    'الدرس:\n' + lesson + '\n\nعدد الأسئلة المطلوب: ' + count +
    '\nمستوى الصعوبة: ' + difficulty +
    '\nأجب بكائن JSON فقط بالتنسيق المحدد في البرومبت (حقل questions).';
  try {
    const { data: out, llm } = await llmJSON(prompt);
    const list = Array.isArray(out.questions) ? out.questions : [];
    if (!list.length) throw new Error('no questions returned');
    return {
      questions: list.slice(0, count).map((q, i) => ({
        n: i + 1,
        text: String(q.text || '').trim(),
        modelAnswer: String(q.modelAnswer || '').trim(),
        rubric: String(q.rubric || '').trim(),
        topic: String(q.topic || '').trim()
      })).filter(q => q.text),
      llm
    };
  } catch (e) {
    console.warn('LLM question generation failed (' + e.message + ') — using fallback generator');
    return { questions: fallbackQuestionsFromLesson(lesson, count), llm: 'fallback' };
  }
}

/* ---------------- LLM: evaluate one exam turn ---------------- */
async function evaluateTurn({ q, studentAnswer, history, difficulty, mode, followupsUsed }) {
  if (LLM_MODE === 'fallback') {
    const ev = fallbackEvaluate(q, studentAnswer);
    const needFollowup = ev.verdict === 'partial' && followupsUsed < 2;
    return Object.assign(ev, {
      llm: 'fallback',
      reply: needFollowup
        ? 'اقتربتَ من الإجابة! ' + FOLLOWUP_LINES[followupsUsed % FOLLOWUP_LINES.length]
        : (ev.verdict === 'correct' ? 'أحسنت، إجابة ممتازة. ننتقل إلى السؤال التالي؟' : 'حسناً، دعني أسألك السؤال التالي.'),
      nextAction: needFollowup ? 'followup' : 'next',
      followupQuestion: needFollowup ? ('هل يمكنك التوضيح أكثر عن: ' + (q.topic || q.text)) : null,
      explanation: mode === 'training' ? ('الإجابة الصحيحة باختصار: ' + (q.modelAnswer || '')) : undefined
    });
  }
  const hist = (history || []).slice(-6).map(h => 'س: ' + h.q + '\nج: ' + h.a + ' (' + h.verdict + ')').join('\n');
  const prompt = EXAMINER_PROMPT + '\n\n---\nسياق الامتحان:\nالدرس/المادة: ' + (q.topic || '') +
    '\nمستوى الصعوبة: ' + difficulty + '\nوضع الامتحان: ' + (mode === 'training' ? 'تدريب (أضف حقل explanation)' : 'امتحان رسمي') +
    '\nعدد أسئلة المتابعة المستخدمة لهذا السؤال حتى الآن: ' + followupsUsed + ' (الحد الأقصى 2)' +
    '\n\nالسؤال الحالي: ' + q.text +
    '\nالإجابة النموذجية: ' + (q.modelAnswer || '') +
    '\nمعيار التصحيح: ' + (q.rubric || '') +
    '\n\nإجابة الطالب: ' + studentAnswer +
    '\n\nالأسئلة السابقة في هذا الامتحان:\n' + (hist || '(لا يوجد)') +
    '\n\nقيّم الإجابة بالمعنى (لا يشترط نص الكتاب)، وردّ بكائن JSON فقط بالتنسيق المحدد.';
  try {
    const { data: out, llm } = await llmJSON(prompt);
    if (!out || !out.verdict) throw new Error('bad evaluation response');
    // Backup layer: the model itself may detect a student request
    // (the deterministic detector runs first in the route, so this
    // only catches phrasings it missed). Requests are never scored.
    const REQUEST_ACTIONS = ['newQuestion', 'repeat', 'skip', 'hint', 'explain', 'finish'];
    if (out.verdict === 'request' || REQUEST_ACTIONS.includes(out.nextAction)) {
      const action = REQUEST_ACTIONS.includes(out.nextAction) ? out.nextAction : 'repeat';
      return {
        verdict: 'request', score: 0,
        feedback: String(out.feedback || ''), reply: String(out.reply || ''),
        nextAction: action, followupQuestion: null,
        newQuestion: action === 'newQuestion' ? String(out.newQuestion || '') : undefined,
        hint: action === 'hint' ? String(out.hint || '') : undefined,
        rephrasedQuestion: action === 'explain' ? String(out.rephrasedQuestion || '') : undefined,
        strengths: [], weaknesses: [], explanation: undefined, llm
      };
    }
    const verdict = ['correct', 'partial', 'wrong'].includes(out.verdict) ? out.verdict : 'partial';
    let nextAction = out.nextAction === 'followup' && verdict === 'partial' && followupsUsed < 2 ? 'followup' : 'next';
    return {
      verdict, score: Math.max(0, Math.min(10, Number(out.score) || 0)),
      feedback: String(out.feedback || ''), reply: String(out.reply || ''),
      nextAction, followupQuestion: nextAction === 'followup' ? String(out.followupQuestion || '') : null,
      strengths: Array.isArray(out.strengths) ? out.strengths : [],
      weaknesses: Array.isArray(out.weaknesses) ? out.weaknesses : [],
      explanation: mode === 'training' ? String(out.explanation || '') : undefined,
      llm
    };
  } catch (e) {
    console.warn('LLM evaluation failed (' + e.message + ') — using fallback evaluator for this turn');
    const ev = fallbackEvaluate(q, studentAnswer);
    const needFollowup = ev.verdict === 'partial' && followupsUsed < 2;
    return Object.assign(ev, {
      llm: 'fallback', nextAction: needFollowup ? 'followup' : 'next',
      reply: needFollowup ? 'اقتربتَ من الإجابة! ' + FOLLOWUP_LINES[followupsUsed % FOLLOWUP_LINES.length]
        : (ev.verdict === 'correct' ? 'أحسنت، إجابة ممتازة. ننتقل إلى السؤال التالي؟' : 'حسناً، دعني أسألك السؤال التالي.'),
      followupQuestion: needFollowup ? ('هل يمكنك التوضيح أكثر عن: ' + (q.topic || q.text)) : null,
      explanation: mode === 'training' ? ('الإجابة الصحيحة باختصار: ' + (q.modelAnswer || '')) : undefined
    });
  }
}

/* ---------------- grading helpers ---------------- */
function gradeOf(percent) {
  if (percent >= 85) return 'ممتاز';
  if (percent >= 70) return 'جيد جداً';
  if (percent >= 55) return 'جيد';
  if (percent >= 40) return 'مقبول';
  return 'ضعيف';
}
function publicExam(ex, forStudent) {
  const q = ex.questions.map(x => forStudent
    ? { n: x.n, text: x.text, topic: x.topic }
    : { n: x.n, text: x.text, topic: x.topic, modelAnswer: x.modelAnswer, rubric: x.rubric });
  return { id: ex.id, title: ex.title, subject: ex.subject, difficulty: ex.difficulty, questionCount: ex.questions.length, questions: q, created: ex.created, llm: ex.llm };
}
/* Report mode = the provider that evaluated the MAJORITY of turns, so one
   flaky turn does not mislabel a whole exam that the model mostly ran. Ties
   prefer a real provider over the local fallback. */
function majorityLLM(sess) {
  const c = sess.llmCounts || {};
  const order = ['mistral', 'gemini', 'openrouter', 'cloudflare', 'groq', 'fallback'];
  let best = sess.llm || LLM_MODE, bestN = -1;
  for (const p of order) { const n = c[p] || 0; if (n > bestN) { best = p; bestN = n; } }
  return best;
}
/* ---------------- gaze + writing behavior (anti-cheat signals) ----------------
   The camera and the writing tracker run entirely on the student's device.
   Only small summaries leave the device: gaze totals and writing flags.
   Everything here is a suspicion signal — never proof, never auto-fail. */
function sanitizeGaze(g) {
  const n = (v, cap) => { const x = Math.floor(Number(v) || 0); return Number.isFinite(x) ? Math.max(0, Math.min(cap, x)) : 0; };
  return { lookAwayCount: n(g.lookAwayCount, 999), lookAwaySeconds: n(g.lookAwaySeconds, 36000), faceMissingCount: n(g.faceMissingCount, 999), camInterruptions: n(g.camInterruptions, 999) };
}
function gazeFlags(gaze) {
  const out = [];
  if (!gaze) return out;
  const away = gaze.lookAwayCount || 0;
  const secs = gaze.lookAwaySeconds || 0;
  const missing = gaze.faceMissingCount || 0;
  const interrupted = gaze.camInterruptions || 0;
  if (away > 0) out.push({ type: 'gaze-away', count: away, seconds: secs, note: '👁️ نظر بعيداً عن الشاشة: ' + away + (away === 1 ? ' مرة' : ' مرات') + (secs ? ' (' + secs + ' ثانية)' : '') });
  if (missing > 0) out.push({ type: 'gaze-noface', count: missing, note: '📷 اختفى وجه الطالب من الكاميرا: ' + missing + (missing === 1 ? ' مرة' : ' مرات') });
  if (interrupted > 0) out.push({ type: 'cam-interrupted', count: interrupted, note: '📷⛔ توقفت الكاميرا أثناء الامتحان: ' + interrupted + (interrupted === 1 ? ' مرة' : ' مرات') + ' (الإجابة توقفت حتى إعادة تشغيلها)' });
  return out;
}
function withTimeout(promise, ms, fallback) {
  let timer = null;
  const timeout = new Promise(res => { timer = setTimeout(() => res(fallback), ms); });
  return Promise.race([promise, timeout]).finally(() => { if (timer) clearTimeout(timer); });
}
/* AI-origin check: does the model think the WRITTEN answers look
   student-written or AI-generated? Grounded in hard evidence (paste events,
   typing speed, per-answer delay, gaze) — never style alone. Never blocks
   or fails the report: any failure returns verdict "unknown". */
async function checkAnswerOrigin(answers, writingFlags, extra) {
  const written = (answers || []).filter(a => a.modality === 'written');
  if (!written.length) {
    return { verdict: 'student', reason: 'كل الإجابات صوتية — يصعب توليدها لحظياً بالذكاء الاصطناعي.', evidence: [] };
  }
  if (LLM_MODE === 'fallback') {
    return { verdict: 'unknown', reason: 'تعذر فحص مصدر الإجابات' };
  }
  const lines = (answers || []).map(a => {
    let s = 'السؤال رقم ' + a.n + ' (' + (a.modality === 'written' ? 'إجابة مكتوبة' : 'إجابة صوتية') + ')';
    if (a.delaySec != null) s += ': تأخر ' + a.delaySec + ' ثانية قبل الإجابة';
    s += '\nالإجابة: ' + String(a.answer || '').slice(0, 800);
    return s;
  }).join('\n\n');
  const behavior = [];
  (writingFlags || []).forEach(f => behavior.push('سلوك كتابة: ' + (f.note || f.type)));
  if (extra && extra.gaze) {
    const g = extra.gaze;
    if (g.lookAwayCount) behavior.push('كاميرا: نظر بعيداً عن الشاشة ' + g.lookAwayCount + ' مرات (' + (g.lookAwaySeconds || 0) + ' ثانية)');
    if (g.faceMissingCount) behavior.push('كاميرا: الوجه اختفى من الكاميرا ' + g.faceMissingCount + ' مرات');
    if (g.camInterruptions) behavior.push('كاميرا: توقفت الكاميرا أثناء الامتحان ' + g.camInterruptions + ' مرات');
  }
  const prompt = 'أنت خبير في كشف الغش في الامتحانات الشفوية.\n\n' +
    'مهمتك: احكم هل الإجابات المكتوبة التالية تبدو من كتابة الطالب نفسه، أم مشكوك فيها، أم يُرجَّح أنها مولَّدة بالذكاء الاصطناعي (منسوخة من مصدر خارجي)؟\n\n' +
    'قواعد الوزن (مهمة جداً):\n' +
    '- الإجابات الصوتية يصعب تزويرها لحظياً، فاعتبرها منخفضة الاشتباه افتراضياً.\n' +
    '- تأخر طويل (أكثر من 25 ثانية) قبل إجابة مكتوبة يزيد الاشتباه — ربما استشار الطالب مصدراً خارجياً أثناء التأخير — خصوصاً إذا اجتمع مع لصق أو كتابة سريعة أو نظر بعيداً عن الشاشة.\n' +
    '- التأخر وحده مع كتابة عادية متدرجة دليل ضعيف — واذكر ذلك صراحة في السبب إن كان هو الحال.\n' +
    '- اللصق والكتابة السريعة والنظر بعيداً أدلة سلوكية وليست إثباتاً؛ اجمع كل الأدلة قبل الحكم، ولا تحكم "ai-likely" إلا عند اجتماع أكثر من دليل قوي.\n\n' +
    'إجابات الطالب:\n' + lines + '\n\n' +
    'الأدلة السلوكية المسجلة:\n' + (behavior.length ? behavior.join('\n') : '(لا يوجد سلوك مريب مسجل)') + '\n\n' +
    'أجب بكائن JSON فقط (بدون أي نص خارجه): {"verdict": "student" | "suspicious" | "ai-likely", "reason": "جملة أو جملتان بالعربية ببساطة تشرح الحكم", "evidence": ["نقطة دليل قصيرة", "..."]}';
  try {
    const { data: out } = await llmJSON(prompt);
    if (!out || typeof out !== 'object') throw new Error('bad origin response');
    const verdict = ['student', 'suspicious', 'ai-likely'].includes(out.verdict) ? out.verdict : 'unknown';
    const reason = String(out.reason || '').trim().slice(0, 300) || 'تعذر فحص مصدر الإجابات';
    const evidence = Array.isArray(out.evidence) ? out.evidence.map(e => String(e).slice(0, 200)).filter(Boolean).slice(0, 5) : [];
    return { verdict, reason, evidence };
  } catch (e) {
    console.warn('origin check failed (' + e.message + ')');
    return { verdict: 'unknown', reason: 'تعذر فحص مصدر الإجابات' };
  }
}
async function originCheckForSession(sess) {
  const answers = (sess.results || []).filter(r => r.verdict !== 'skipped').map(r => ({
    n: r.n, question: r.question, answer: r.answer,
    modality: r.modality || 'voice', delaySec: r.delaySec
  }));
  const writingFlags = [];
  for (const r of sess.results || []) {
    for (const f of r.flags || []) {
      if (f.type === 'paste' || f.type === 'typing-speed') writingFlags.push(f);
    }
  }
  const extra = { gaze: sess.gaze || null };
  return await withTimeout(checkAnswerOrigin(answers, writingFlags, extra), 30000, { verdict: 'unknown', reason: 'تعذر فحص مصدر الإجابات' });
}
function buildReport(sess) {
  const ex = DB.exams[sess.examId] || {};
  const results = sess.results || [];
  const total = results.reduce((s, r) => s + (r.score || 0), 0);
  const max = results.length * 10;
  const percent = max ? Math.round((total / max) * 100) : 0;
  const byTopic = {};
  for (const r of results) {
    const t = r.topic || 'عام';
    byTopic[t] = byTopic[t] || { topic: t, got: 0, max: 0 };
    byTopic[t].got += r.score || 0; byTopic[t].max += 10;
  }
  const topics = Object.values(byTopic).map(t => Object.assign(t, { percent: t.max ? Math.round((t.got / t.max) * 100) : 0 }));
  const strengths = topics.filter(t => t.percent >= 70).map(t => t.topic);
  const weaknesses = topics.filter(t => t.percent < 55).map(t => t.topic);
  return {
    sessionId: sess.id, examId: sess.examId, examTitle: ex.title || '', subject: ex.subject || '',
    studentName: sess.studentName, mode: sess.mode, examiner: 'مانو', llm: majorityLLM(sess),
    score: total, max, percent, grade: gradeOf(percent),
    questionsAnswered: results.length, questionsTotal: (ex.questions || []).length,
    results: results.map(r => ({ n: r.n, question: r.question, topic: r.topic, answer: r.answer, modality: r.modality || 'voice', verdict: r.verdict, score: r.score, feedback: r.feedback, delaySec: r.delaySec, llm: r.llm, flags: r.flags || [] })),
    strengths, weaknesses, topics,
    flags: (sess.flags || []).concat(gazeFlags(sess.gaze)),
    durationSec: sess.finished ? Math.round((sess.finished - sess.started) / 1000) : null,
    started: sess.started, finished: sess.finished || now()
  };
}

/* ---------------- API ---------------- */
app.get('/api/health', (req, res) => res.json({ ok: true, app: 'shafawy', llm: LLM_MODE, model: ACTIVE_MODEL, delayFlagSec: DELAY_FLAG_SEC }));
app.get('/api/config', (req, res) => res.json({ llm: LLM_MODE, model: ACTIVE_MODEL, delayFlagSec: DELAY_FLAG_SEC, examiner: 'مانو' }));

// Create an exam: from lesson text (LLM generates questions) OR manual questions.
// Teacher-only: the exam belongs to the logged-in teacher.
app.post('/api/exams', requireTeacher, async (req, res) => {
  try {
    const b = req.body || {};
    const title = String(b.title || '').trim().slice(0, 120) || 'امتحان شفوي';
    const subject = String(b.subject || '').trim().slice(0, 120);
    const difficulty = ['سهل', 'متوسط', 'صعب'].includes(b.difficulty) ? b.difficulty : 'متوسط';
    const count = Math.max(1, Math.min(20, Number(b.questionCount) || 5));
    let questions = [], llm = LLM_MODE;
    if (Array.isArray(b.questions) && b.questions.length) {
      questions = b.questions.slice(0, count).map((q, i) => ({
        n: i + 1, text: String(q.text || '').trim(),
        modelAnswer: String(q.modelAnswer || '').trim(),
        rubric: String(q.rubric || '').trim(), topic: String(q.topic || '').trim()
      })).filter(q => q.text);
      if (!questions.length) return res.status(400).json({ error: 'اكتب سؤالاً واحداً على الأقل.' });
    } else if (String(b.lessonText || '').trim().length >= 20) {
      const gen = await generateQuestions(String(b.lessonText), count, difficulty);
      questions = gen.questions; llm = gen.llm;
      if (!questions.length) return res.status(400).json({ error: 'لم نستطع توليد أسئلة من الدرس. جرّب نصاً أطول.' });
    } else {
      return res.status(400).json({ error: 'ارفع نص الدرس أو اكتب الأسئلة يدوياً.' });
    }
    const ex = { id: rid(), title, subject, lesson: String(b.lessonText || '').slice(0, 20000), difficulty, questions, created: now(), llm, ownerId: req.teacher.id };
    DB.exams[ex.id] = ex; saveDB();
    return res.json({ ok: true, exam: publicExam(ex, false) });
  } catch (e) { return res.status(500).json({ error: 'Server error: ' + e.message }); }
});

app.get('/api/exams', (req, res) => {
  // Student view (?view=student) is public and lists all exams (no model
  // answers). Teacher view requires login and lists only that teacher's exams.
  if (req.query.view === 'student') {
    const list = Object.values(DB.exams).sort((a, b) => b.created - a.created).map(ex => publicExam(ex, true));
    return res.json({ exams: list });
  }
  const user = getSessionUser(req);
  if (!user) return res.status(401).json({ error: 'login_required' });
  const list = Object.values(DB.exams).filter(ex => ex.ownerId === user.id).sort((a, b) => b.created - a.created).map(ex => publicExam(ex, false));
  res.json({ exams: list });
});
app.get('/api/exams/:id', (req, res) => {
  const ex = DB.exams[req.params.id];
  if (!ex) return res.status(404).json({ error: 'الامتحان غير موجود.' });
  const forStudent = req.query.view === 'student';
  if (!forStudent) {
    const user = getSessionUser(req);
    if (!user || ex.ownerId !== user.id) return res.status(404).json({ error: 'الامتحان غير موجود.' });
  }
  res.json({ exam: publicExam(ex, forStudent) });
});

// Start an exam session (exam mode or training mode).
app.post('/api/sessions', (req, res) => {
  const b = req.body || {};
  const ex = DB.exams[String(b.examId || '')];
  if (!ex) return res.status(404).json({ error: 'الامتحان غير موجود.' });
  if (!ex.questions.length) return res.status(400).json({ error: 'الامتحان بلا أسئلة.' });
  const mode = b.mode === 'training' ? 'training' : 'exam';
  const sess = {
    id: rid(), examId: ex.id, studentName: String(b.studentName || 'طالب').slice(0, 60),
    mode, state: 'active', currentIndex: 0, followupsUsed: 0, awaitingFollowup: false,
    questionOverrides: {}, newQuestionsUsed: 0,
    results: [], flags: [], llm: LLM_MODE, llmCounts: {}, started: now(), lastQuestionAt: now(), finished: null
  };
  DB.sessions[sess.id] = sess; saveDB();
  const q = ex.questions[0];
  return res.json({
    ok: true, sessionId: sess.id, mode,
    greeting: 'أنا مانو، سأمتحنك شفوياً في درس ' + (ex.title || ex.subject || '') + '، هل أنت جاهز؟',
    question: { n: q.n, text: q.text, topic: q.topic },
    questionNumber: 1, totalQuestions: ex.questions.length, llm: LLM_MODE
  });
});

// Answer one turn: evaluate, reply, advance (or follow-up), or finish.
app.post('/api/sessions/:id/answer', async (req, res) => {
  try {
    const sess = DB.sessions[req.params.id];
    if (!sess) return res.status(404).json({ error: 'الجلسة غير موجودة.' });
    if (sess.state !== 'active') return res.status(400).json({ error: 'الجلسة منتهية. اطلب التقرير.' });
    const ex = DB.exams[sess.examId];
    if (!ex) return res.status(404).json({ error: 'الامتحان غير موجود.' });
    const b = req.body || {};
    const answer = String(b.answer || '').trim();
    if (!answer) return res.status(400).json({ error: 'اكتب أو انطق إجابتك أولاً.' });
    const modality = b.modality === 'written' ? 'written' : 'voice';
    const q = (sess.questionOverrides && sess.questionOverrides[sess.currentIndex]) || ex.questions[sess.currentIndex];
    if (!q) return res.status(400).json({ error: 'لا يوجد سؤال حالي.' });

    // Anti-cheat: delay before an answer counts as a cheating suspicion flag.
    // Prefer the delay the student's browser measured from when the question
    // was actually shown (it excludes network/render time); fall back to the
    // server-measured time between sending the question and receiving the answer.
    const serverDelaySec = Math.round((now() - (sess.lastQuestionAt || sess.started)) / 1000);
    const clientDelaySec = (b.delaySec != null && isFinite(Number(b.delaySec)) && Number(b.delaySec) >= 0) ? Math.round(Number(b.delaySec)) : null;
    const delaySec = clientDelaySec != null ? clientDelaySec : serverDelaySec;
    // Student requests are understood, not graded: detect them first,
    // before any delay/cheating flag is recorded for this turn.
    const request = detectRequest(answer);
    if (request) {
      if (b.gaze && typeof b.gaze === 'object') sess.gaze = sanitizeGaze(b.gaze);
      const resp = await handleStudentRequest(sess, ex, request, { answer, modality, delaySec, flags: [], q });
      if (resp) return res.json(resp);
    }
    const flags = [];
    if (delaySec > DELAY_FLAG_SEC) flags.push({ type: 'delay', seconds: delaySec, question: q.n, note: 'تأخر الطالب ' + delaySec + ' ثانية قبل الإجابة على السؤال ' + q.n });
    if (b.backgroundVoice) flags.push({ type: 'background-voice', question: q.n, note: 'تم رصد صوت آخر في الخلفية أثناء الإجابة' });
    // Writing-behavior flags (client-detected paste / typing speed). These are
    // suspicion signals only — never proof, never auto-fail.
    if (Array.isArray(b.writingFlags)) {
      for (const wf of b.writingFlags.slice(0, 5)) {
        if (!wf || typeof wf.note !== 'string') continue;
        const type = wf.type === 'paste' ? 'paste' : wf.type === 'typing-speed' ? 'typing-speed' : 'writing';
        flags.push({ type, question: q.n, note: String(wf.note).slice(0, 200) });
      }
    }
    if (flags.length) sess.flags.push(...flags);
    // Camera gaze summary (running totals from the student's device).
    if (b.gaze && typeof b.gaze === 'object') sess.gaze = sanitizeGaze(b.gaze);

    const history = sess.results.map(r => ({ q: r.question, a: r.answer, verdict: r.verdict }));
    const ev = await evaluateTurn({ q, studentAnswer: answer, history, difficulty: ex.difficulty, mode: sess.mode, followupsUsed: sess.followupsUsed });
    if (ev.verdict === 'request') {
      // Backup layer: the model itself detected a student request.
      const resp = await handleStudentRequest(sess, ex, ev.nextAction, { answer, modality, delaySec, flags, q, modelData: ev });
      if (resp) return res.json(resp);
      // If the request could not be handled, fall through and treat the
      // message as a normal answer.
    }
    const result = { n: q.n, question: q.text, topic: q.topic, answer, modality, verdict: ev.verdict, score: ev.score, feedback: ev.feedback, delaySec, llm: ev.llm, flags, explanation: ev.explanation || undefined };
    // A follow-up answer completes the SAME question: update its result
    // (keep the better score) instead of adding a second row for it.
    if (sess.awaitingFollowup && sess.results.length && sess.results[sess.results.length - 1].n === q.n) {
      const prev = sess.results[sess.results.length - 1];
      sess.results[sess.results.length - 1] = Object.assign({}, prev, {
        answer: prev.answer + ' | متابعة: ' + answer,
        verdict: ev.verdict, score: Math.max(prev.score || 0, ev.score || 0),
        feedback: ev.feedback, delaySec: prev.delaySec, llm: ev.llm,
        flags: (prev.flags || []).concat(flags),
        explanation: ev.explanation || prev.explanation
      });
    } else {
      sess.results.push(result);
    }
    sess.awaitingFollowup = false;
    if (ev.llm) {
      sess.llmCounts = sess.llmCounts || {};
      sess.llmCounts[ev.llm] = (sess.llmCounts[ev.llm] || 0) + 1;
      sess.llm = majorityLLM(sess);
    }

    if (ev.nextAction === 'followup' && ev.followupQuestion) {
      sess.followupsUsed += 1;
      sess.awaitingFollowup = true;
      sess.lastQuestionAt = now();
      saveDB();
      return res.json({
        ok: true, verdict: ev.verdict, score: ev.score, feedback: ev.feedback,
        reply: ev.reply, explanation: ev.explanation || undefined,
        nextAction: 'followup', followupQuestion: ev.followupQuestion,
        questionNumber: sess.currentIndex + 1, totalQuestions: ex.questions.length,
        flags, llm: ev.llm
      });
    }
    // Move to next question (or finish).
    sess.currentIndex += 1; sess.followupsUsed = 0;
    if (sess.currentIndex >= ex.questions.length) {
      sess.state = 'finished'; sess.finished = now();
      const report = buildReport(sess);
      report.originCheck = await originCheckForSession(sess);
      DB.reports[sess.id] = report; saveDB();
      return res.json({
        ok: true, verdict: ev.verdict, score: ev.score, feedback: ev.feedback,
        reply: (ev.reply || '') + ' انتهى الامتحان، تقريرك جاهز.',
        explanation: ev.explanation || undefined,
        nextAction: 'finish', flags, report, llm: ev.llm
      });
    }
    const nq = (sess.questionOverrides && sess.questionOverrides[sess.currentIndex]) || ex.questions[sess.currentIndex];
    sess.lastQuestionAt = now();
    saveDB();
    return res.json({
      ok: true, verdict: ev.verdict, score: ev.score, feedback: ev.feedback,
      reply: ev.reply, explanation: ev.explanation || undefined,
      nextAction: 'next', question: { n: nq.n, text: nq.text, topic: nq.topic },
      questionNumber: sess.currentIndex + 1, totalQuestions: ex.questions.length,
      flags, llm: ev.llm
    });
  } catch (e) { return res.status(500).json({ error: 'Server error: ' + e.message }); }
});

app.post('/api/sessions/:id/finish', async (req, res) => {
  const sess = DB.sessions[req.params.id];
  if (!sess) return res.status(404).json({ error: 'الجلسة غير موجودة.' });
  const b = req.body || {};
  if (b.gaze && typeof b.gaze === 'object') sess.gaze = sanitizeGaze(b.gaze);
  if (sess.state !== 'finished') { sess.state = 'finished'; sess.finished = now(); }
  const report = buildReport(sess);
  report.originCheck = await originCheckForSession(sess);
  DB.reports[sess.id] = report; saveDB();
  res.json({ ok: true, report });
});
app.get('/api/sessions/:id/report', (req, res) => {
  const rep = DB.reports[req.params.id] || (DB.sessions[req.params.id] ? buildReport(DB.sessions[req.params.id]) : null);
  if (!rep) return res.status(404).json({ error: 'التقرير غير موجود.' });
  res.json({ report: rep });
});
app.get('/api/reports', requireTeacher, (req, res) => {
  const myExamIds = new Set(Object.values(DB.exams).filter(ex => ex.ownerId === req.teacher.id).map(ex => ex.id));
  const list = Object.values(DB.reports).filter(r => myExamIds.has(r.examId)).sort((a, b) => (b.finished || 0) - (a.finished || 0));
  res.json({ reports: list });
});
app.delete('/api/exams/:id', requireTeacher, (req, res) => {
  const ex = DB.exams[req.params.id];
  if (!ex) return res.status(404).json({ error: 'الامتحان غير موجود.' });
  if (ex.ownerId !== req.teacher.id) return res.status(403).json({ error: 'هذا الامتحان ليس لك.' });
  delete DB.exams[req.params.id]; saveDB();
  res.json({ ok: true });
});
app.delete('/api/reports/:id', requireTeacher, (req, res) => {
  const rep = DB.reports[req.params.id];
  if (!rep) return res.status(404).json({ error: 'التقرير غير موجود.' });
  const ex = DB.exams[rep.examId];
  if (!ex || ex.ownerId !== req.teacher.id) return res.status(403).json({ error: 'هذا التقرير ليس لك.' });
  delete DB.reports[req.params.id]; saveDB();
  res.json({ ok: true });
});

/* ---------------- frontend ---------------- */
app.get('/', (req, res) => res.sendFile(path.join(__dirname, 'index.html')));
app.get('/index.html', (req, res) => res.sendFile(path.join(__dirname, 'index.html')));

app.listen(PORT, () => {
  console.log('شفوي (Shafawy) listening on port ' + PORT);
  console.log('Shafawy LLM: ' + LLM_MODE + (LLM_MODE === 'fallback' ? ' — local fallback evaluator (set GEMINI_API_KEY, GROQ_API_KEY, MISTRAL_API_KEY, OPENROUTER_API_KEY or CLOUDFLARE_API_TOKEN for the strongest free model)' : ' (model ' + ACTIVE_MODEL + ')'));
  console.log('Shafawy store: db.json (' + DB_PATH + ')');
  console.log('Shafawy anti-cheat: delay flag after ' + DELAY_FLAG_SEC + 's (flag only, never auto-fail)');
});
