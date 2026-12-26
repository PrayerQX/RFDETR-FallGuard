// All report data is untrusted. Paths in a JSON report are labels, never URL sources.
export const MAX_JSON = 5 * 1024 * 1024;
const object = value => !!value && typeof value === 'object' && !Array.isArray(value);
const text = (value, limit = 400) => typeof value === 'string' ? value.slice(0, limit) : '';
const index = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
const number = value => Number.isFinite(value) && value >= 0 ? value : null;
const token = value => Number.isSafeInteger(value) ? String(value) : text(value, 200);
const hash = value => typeof value === 'string' && /^[a-f0-9]{64}$/i.test(value) ? value.toLowerCase() : '';
export function basename(s) {
  return typeof s === 'string' ? s.split(/[\\/]/).pop().replace(/[\u0000-\u001f\u202a-\u202e\u2066-\u2069]/g, '').slice(0, 200) : '';
}
export function validate(d) {
  if (!object(d) || !['REAL','MOCK'].includes(d.mode) || 'error' in d ||
      !Array.isArray(d.events) || !Array.isArray(d.alerts) ||
      d.events.some(e => !object(e)) || d.alerts.some(a => !object(a)) ||
      ('frames' in d && index(d.frames) === null)) throw new Error('schema');
  const ids = new Set();
  for (const e of d.events) {
    const id = token(e.event_id);
    if (!id || ids.has(id) || (e.keyframes != null && (!Array.isArray(e.keyframes) || e.keyframes.some(k => !object(k))))) throw new Error('schema');
    if (index(e.start_frame) !== null && index(e.end_frame) !== null && e.start_frame > e.end_frame) throw new Error('schema');
    ids.add(id);
  }
  const decisions = new Set();
  for (const a of d.alerts) {
    const id = token(a.event_id);
    if (!ids.has(id) || decisions.has(id) || typeof a.should_alert !== 'boolean') throw new Error('schema');
    decisions.add(id);
  }
  return d;
}

export async function readJSON(file) {
  if (!file || !/\.json$/i.test(file.name)) throw new Error('jsonType');
  if (file.size > MAX_JSON) throw new Error('jsonSize');
  let d;
  try {
    const raw = new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    d = JSON.parse(raw);
  } catch { throw new Error('jsonParse'); }
  return validate(d);
}

const ROLES = ['scene_before','before','during','after','scene_after'];
function roleEvidence(e, metadata, links) {
  return ROLES.map(role => {
    const k = (e.keyframes || []).find(x => x.role === role);
    const images = links.filter(x => x.role === role);
    const scene = role.startsWith('scene_');
    const p = 'five_view_' + role.slice(6);
    const matches = scene && text(metadata[p+'_path'], 1500).match(/(?:before|after)-(\d+)\.(?:jpe?g|png)$/i);
    const contextHash = scene ? hash(metadata[p+'_sha256']) : '';
    const coreHash = hash(k?.person_crop?.sha256) || hash(k?.full_frame?.sha256);
    const frame = index(k?.frame_id) ?? index(images[0]?.frame_id) ?? (matches ? index(Number(matches[1])) : null);
    if (scene && !images.length && frame === null && !contextHash) return null;
    return {role, scene, frame, time: number(k?.timestamp_seconds), images, sha: coreHash || contextHash};
  }).filter(Boolean);
}

export function parseReport(d, links = []) {
  validate(d);
  const byId = new Map(d.alerts.map(a => [token(a.event_id), a]));
  const indexes = new Map(d.events.map((e, i) => [token(e.event_id), i]));
  const images = new Map();
  for (const entry of links) {
    if (!object(entry) || !ROLES.includes(entry.role)) continue;
    const id = token(entry.event_id);
    if (!images.has(id)) images.set(id, []);
    images.get(id).push(entry);
  }
  const events = d.events.map((e,i) => {
    const id = token(e.event_id);
    const a = byId.get(id);
    const assessment = a?.semantic_assessment;
    const md = object(e.metadata) ? e.metadata : {};
    const bad = assessment?.provider_success === false || assessment?.schema_valid === false;
    const decision = bad ? 'error' :
      ['fall','not_fall','uncertain'].includes(assessment?.decision) ? assessment.decision : 'missing';
    const conf = number(assessment?.confidence);
    const duplicateId = token(a?.suppressed_duplicate_of_event_id);
    return {
      i, id, track: token(e.track_id) || '—', start: index(e.start_frame), end: index(e.end_frame),
      startTime: number(e.start_time), endTime: number(e.end_time),
      duplicateOf: indexes.get(duplicateId), duplicate: !!duplicateId,
      recheck: md.candidate_kind === 'motion_recheck', parent: indexes.get(token(md.parent_event_id)),
      truncated: md.right_censored === true || e.status === 'truncated',
      estimate: index(md.fall_end_frame_exclusive_estimate), confirmation: index(md.fall_end_confirmed_at_frame),
      alert: a?.should_alert === true, decided: !!a, delivered: a?.delivered === true,
      decision, reason: text(assessment?.reason, 5000), confidence: conf !== null && conf <= 1 && !bad ? conf : null,
      model: text(assessment?.model, 80), decisionTime: text(a?.decision_time_utc, 50),
      provider: text(assessment?.provider, 60), latency: number(assessment?.latency_ms),
      reasons: Array.isArray(a?.reasons) ? a.reasons.slice(0, 24).map(s => text(s, 500)).filter(Boolean) : [],
      frames: roleEvidence(e, md, images.get(id) || [])
    };
  });
  const total = index(d.frames);
  return {mode: d.mode, name: basename(d.input_video?.path), hash: hash(d.input_video?.sha256),
    session: text(d.session_id, 200), events, total, alerts: events.filter(e=>e.alert).length,
    incomplete: events.filter(e=>!e.decided || ['error','missing'].includes(e.decision)).length,
    delivered: events.filter(e=>e.delivered).length, provider: text(d.semantic_provider, 80)};
}

// The job endpoint is trusted separately from imported JSON. Enforce matching origin and job.
export function jobImages(entries, id) {
  if (!Array.isArray(entries) || !/^[A-Za-z0-9_-]{1,128}$/.test(id)) return [];
  return entries.filter(e => {
    if (!object(e) || typeof e.url !== 'string' || !e.url.startsWith('/api/jobs/'+id+'/')) return false;
    try {
      const url = new URL(e.url, location.origin);
      return url.origin === location.origin && url.pathname.startsWith('/api/jobs/'+id+'/') &&
        !url.username && !url.password && !/[%\\]/.test(url.pathname);
    } catch {return false;}
  });
}

export async function sha256(buffer) {
  if (!globalThis.crypto?.subtle) throw new Error('insecure');
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2,'0')).join('');
}

export const library = {
  async request(mode, action) {
    return new Promise((resolve,reject)=>{
      const opening = indexedDB.open('fallguard:reports',1);
      opening.onupgradeneeded = () => opening.result.createObjectStore('reports',{keyPath:'key'});
      opening.onerror = opening.onblocked = () => reject(new Error('db'));
      opening.onsuccess = () => {
        const db = opening.result;
        const tx = db.transaction('reports',mode);
        const request = action(tx.objectStore('reports'));
        tx.oncomplete = () => { db.close(); resolve(request.result); };
        tx.onabort = tx.onerror = () => { db.close(); reject(new Error('db')); };
      };
    });
  },
  async all() {
    const rows = await this.request('readonly', db=>db.getAll());
    return rows.filter(r => {
      try { validate(r.data); return typeof r.key === 'string' && /^[a-z0-9-]{8,80}$/i.test(r.key); }
      catch { return false; }
    }).sort((a,b) => b.at - a.at);
  },
  async save(row) { await this.request('readwrite', db=>db.put(row)); },
  async remove(key) { await this.request('readwrite', db=>db.delete(key)); },
  async clear() { await this.request('readwrite', db=>db.clear()); }
};
