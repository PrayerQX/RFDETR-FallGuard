import {createMonitorUI} from './monitor.js';
import {library, readJSON, parseReport, jobImages, sha256, basename} from './report.js';

// Inline stroke icons share an optical grid. The logo and film-strip mark are original vectors.
const paths = {
  video:'M5 5h10q2 0 2 2v10q0 2-2 2H5q-2 0-2-2V7q0-2 2-2Zm12 5 5-3v10l-5-3',
  film:'M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1Zm3 0v16M17 4v16M3 9h4m-4 6h4M17 9h4m-4 6h4M7 12h10',
  archive:'M3 4h18v5H3zm2 5v11h14V9M10 13h4',
  settings:'M3 6h8m4 0h6M3 12h2m4 0h12M3 18h11m4 0h3M11 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M5 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0m9 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  cpu:'M6 5h12a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1ZM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  import:'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6m-8 3v7m-3-4 3-3 3 3',
  download:'M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4M12 3v12m-5-5 5 5 5-5',
  folder:'M3 9h18l-2 10H4L2 5a1 1 0 0 1 1-1h6l2 2h7a1 1 0 0 1 1 1v2',
  question:'M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM9.5 9a2.5 2.5 0 1 1 3.8 2.2c-1.1.6-1.3 1.1-1.3 2.1M12 17h.01',
  arrow:'M4 12h16m-6-6 6 6-6 6',
  back:'M20 12H4m6-6-6 6 6 6',
  play:'M6 4v16l13-8z',
  close:'M5 5l14 14M5 19 19 5',
  right:'m9 5 7 7-7 7',
  down:'m5 8 7 7 7-7',
  check:'m4 12 5 5L20 6',
  ok:'M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM7.7 12l3 3 5.8-6',
  alert:'M12 3a1 1 0 0 0-.87.5L1.8 19.7a1 1 0 0 0 .87 1.5h18.66a1 1 0 0 0 .87-1.5L12.87 3.5A1 1 0 0 0 12 3ZM12 9v5m0 3v.2',
  refresh:'M3 10a9 9 0 0 1 15-5l2 2m0-5v5h-5m6 7a9 9 0 0 1-15 5l-2-2m0 5v-5h5',
  eye:'M2 12q10-16 20 0-10 16-20 0Zm7 0a3 3 0 1 1 6 0 3 3 0 1 1-6 0',
  trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 4v7m4-7v7',
  globe:'M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM2.5 12h19M12 2.5c-5.2 4.3-5.2 14.7 0 19m0-19c5.2 4.3 5.2 14.7 0 19',
  plus:'M5 12h14M12 5v14',
  expand:'M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6',
  bookmark:'M6 3h12v18l-6-4-6 4z',
  clock:'M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM12 6v6l4 2',
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Zm-2 5.5 5 5',
  shield:'M12 2 4 5v6c0 5 3 8 8 11 5-3 8-6 8-11V5zM8.5 11.5l2.5 2.5 4.5-5',
  stop:'M5 5h14v14H5z',
  link:'m9 15 6-6M10 6l2-2a5.7 5.7 0 0 1 8 8l-3 3m-3 3-2 2a5.7 5.7 0 0 1-8-8l3-3',
  doc:'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 12h8m-8 4h6',
  zoom:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Zm-2 5.5 5 5M7 10.5h7m-3.5-3.5v7',
};
function icon(name, size=18) {
  return `<svg class="ic" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
const $ = selector => document.querySelector(selector);
const el = { header:$('#header'), body:$('#main'), foot:$('#footer'), alert:$('#notice'), dlg:$('#dialog'), video:$('#video-input'), json:$('#json-input') };
const escapes = {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'};
const esc = val => String(val ?? '').replace(/[&<>"']/g, x=>escapes[x]);
function storageRead(key) { try { return localStorage.getItem('fg:'+key); } catch { return null; } }
function storageWrite(key,v) { try { localStorage.setItem('fg:'+key,v); } catch { /* optional */ } }
const state = {
  lang: storageRead('lang') === 'en' ? 'en' : 'zh', page:'monitor', mode:'real', model:'small',
  server:null, offline:false, checking:false, busy:false, job:null, error:'', progress:null,
  file:null, fileUrl:null, duration:0, playhead:0, playbackError:false, results:null,
  selected:0, record:null, library:[], saving:false, dbError:false, filtering:'all', query:'',
  imageKind:'full_frame', selectedRole:null, matching:false
};
const t = (zh,en) => state.lang==='zh' ? zh : en;
const badge = (label,tone='')=>`<span class="badge ${tone}">${label}</span>`;
const attrs = (id,label) => `data-action="${id}" title="${esc(label)}" aria-label="${esc(label)}"`;
const iconBtn = (id, label, ic, extra='') => `<button class="icon-btn" ${attrs(id,label)} ${extra}>${icon(ic)}</button>`;
const spin = '<i class="spin" aria-hidden="true"></i>';
const fmtTime = s => {
  if (!Number.isFinite(s) || s<0) return '—';
  const n=Math.round(s*1000);
  return `${String(Math.floor(n/60000)).padStart(2,'0')}:${String(Math.floor(n/1000)%60).padStart(2,'0')}.${String(n%1000).padStart(3,'0')}`;
};
const fmtDate = s => {
  if (!Number.isFinite(s)) return '—';
  const d = new Date(s);
  if (!Number.isFinite(d.getTime())) return '—';
  return new Intl.DateTimeFormat(t('zh-CN','en-GB'), {month:'2-digit',day:'2-digit', year:'numeric', hour:'2-digit',minute:'2-digit',hour12:false}).format(d);
};
const fmtSize = n => n>1024*1024 ? (n/1024/1024).toFixed(1)+' MB' : (n/1024).toFixed(0)+' KB';
const fmtFrame = n=>Number.isInteger(n)?t('第 '+n+' 帧','Frame '+n):'—';
const fmtCount = n=>Number.isInteger(n)?t(n+' 帧',n+' frames'):'—';
const fmtRole = role => ({
  before:t('前帧','Before'),during:t('中帧','During'),after:t('后帧','After'),
  scene_before:t('前场景','Context before'),scene_after:t('后场景','Context after')
})[role] || '—';
const nameOf = r=>basename(r?.name) || (r?.data?.mode==='MOCK'?t('流程演示','Mock demo'):t('分析报告','Analysis report'));
let toastTimer, statusToken=0, dialogCancel, progressTimer, requestSeq=0;
function toast(message, bad=false) {
  clearTimeout(toastTimer);
  el.alert.innerHTML=icon(bad?'alert':'ok')+`<span>${esc(message)}</span>`;
  el.alert.className=bad?'visible bad':'visible';
  toastTimer=setTimeout(()=>{el.alert.className='';},bad?6500:3800);
}
function announce(message){ $('#announcer').textContent = message; }
function labels() {
  return {
    monitor:t('实时监测','Live'),ledger:t('告警记录','Alerts'),desk:t('录像复核','Review'),library:t('报告库','Reports'),system:t('运行环境','System'),
    import:t('导入报告','Import report'),save:t('保存到报告库','Save report'),
    new:t('新建分析','New analysis'),help:t('使用帮助','Help'),download:t('导出 JSON','Export JSON')
  };
}
function message(err) {
  const code=err instanceof Error?err.message:err;
  const messages={
    schema:t('报告结构不正确，请使用包含 mode、events 和 alerts 的 FallGuard 报告。','Invalid report. Use a FallGuard file with mode, events and alerts.'),
    jsonType:t('请选择扩展名为 .json 的报告。','Choose a .json report file.'),
    jsonSize:t('报告文件不能超过 5 MB。','The report must be 5 MB or smaller.'),
    jsonParse:t('无法读取文件，请检查 UTF-8 编码和 JSON 格式。','Check that the file contains valid UTF-8 JSON.'),
    db:t('浏览器无法访问本地报告库。请先导出 JSON 保存。','The report library is unavailable. Export the JSON to keep a copy.'),
    insecure:t('浏览器需要 HTTPS 或 localhost 才能核对源视频。','Use HTTPS or localhost to verify the source video.'),
    unmatched:t('视频与报告的 SHA-256 不一致，请选择原视频。','SHA-256 does not match. Select the original video.'),
    invalidVideo:t('请选择 MP4、WebM、MOV、AVI、M4V 或 MKV 视频。','Select an MP4, WebM, MOV, AVI, M4V or MKV file.'),
    noServer:t('无法连接分析服务。请检查运行环境，或导入已有报告。','Analysis service unavailable. Check System or import a saved report.'),
    empty:t('所选文件为空，请选择完整视频。','Select a non-empty video file.'),
    max:t('视频大小超过当前上限 '+maxSize()+' MB。','Video exceeds the '+maxSize()+' MB limit.'),
    serverError:t('任务执行失败，请检查模型和视频后重试。','Analysis failed. Check the models and video before retrying.'),
    camera:t('无法启用摄像头。请确认浏览器权限，并使用 HTTPS 或 localhost。','Cannot start camera. Check access and use HTTPS or localhost.'),
  };
  return Object.hasOwn(messages,code)?messages[code]:String(code || messages.serverError).slice(0,350);
}
const maxSize=()=>Number.isFinite(state.server?.max_upload_mb)?state.server.max_upload_mb:512;
const ready=(model=state.model)=>state.server?.checkpoints?.[model]===true && state.server?.qwen===true && state.server?.ready===true;
function available() {
  return !state.busy && !state.matching && !state.server?.busy && !mon.liveCount() && !!state.server &&
    (state.mode==='mock' || (ready() && !!state.file && state.file.size<=maxSize()*1024*1024));
}
function header() {
  const a=labels(), current=state.page==='monitor'&&!mon.realTime()?'desk':state.page;
  const top=state.offline?t('服务未连接','Disconnected'):!state.server?t('检查中','Checking'):
    mon.cameraCount()?t('监测服务已连接','Connected'):state.busy||state.server?.busy?t('分析中','Working'):state.server.ready?t('服务就绪','Service ready'):t('配置待检查','Check setup');
  const color=state.offline||(!state.server?.ready&&state.server)?'warn':!state.server?'muted':'good';
  document.documentElement.lang=t('zh-CN','en');
  document.title=(state.page==='monitor'&&!mon.realTime()?t('录像复核','Review'):current==='desk'&&state.record?nameOf(state.record):a[current])+' · FallGuard';
  el.header.innerHTML=`<div class="top wrap">
    <button class="brand" data-action="monitor" aria-label="FallGuard"><img src="./icon.svg" width="34" height="34" alt="">FallGuard</button>
    <nav aria-label="${t('主导航','Main')}">
    ${['monitor','ledger','desk','library','system'].map(id=>`<button data-action="${id}" ${id===current?'aria-current="page"':''}>${a[id]}${id==='desk'&&state.busy?spin:''}${id==='ledger'?'<span id="nav-alerts" hidden></span>':id==='monitor'?'<i id="nav-live" hidden></i>':''}</button>`).join('')}
    </nav>
    <div class="tools">
      <button class="connection ${color}" data-action="system" title="${a.system}"><i class="dot"></i>${top}</button>
      <button class="lang" ${attrs('lang',t('Switch to English','切换为中文'))}>${icon('globe',17)}${t('EN','中文')}</button>
      ${iconBtn('help',a.help,'question')}
    </div>
  </div>`;
  mon.headerTags();
  el.foot.innerHTML=`<div class="wrap bottom"><span>${icon('shield',15)}${['monitor','ledger'].includes(state.page)?t('告警由系统判定，请及时核实。处置记录仅保存在此浏览器。','Verify each alert. Dispositions are kept in this browser only.'):t('完整片段离线处理，告警结果供人工复核。','Offline clip processing. Review alert decisions manually.')}</span>
    <button data-action="help">${t('数据与隐私','Data & privacy')}</button></div>`;
}
function importButton(primary=false) {
  return `<button class="btn ${primary?'primary':''}" data-action="import" ${state.busy||state.matching?'disabled':''}>${icon('import',17)}${labels().import}</button>`;
}
function filmMark() {
  return `<svg class="film-mark" viewBox="0 0 100 80" fill="none" aria-hidden="true">
   <g stroke-linejoin="round" stroke-width="2.3">
    <rect x="14" y="18" width="61" height="46" rx="5" transform="rotate(-11 14 18)" fill="#dce9e6" stroke="#6c9990"/>
    <rect x="23" y="21" width="63" height="48" rx="5" fill="white" stroke="#277569"/>
    <path d="M33 21v48m43-48v48m-53-36h10m-10 12h10m-10 12h10M76 33h10M76 45h10M76 57h10" stroke="#277569"/>
    <path d="M50 37v16l13-8z" fill="#277569" stroke="#277569"/>
   </g></svg>`;
}
function media() {
  if (!state.fileUrl || state.playbackError) return '';
  return `<video id="preview" controls playsinline preload="metadata" src="${esc(state.fileUrl)}"></video>`;
}
function videoInput() {
  if (state.mode==='mock') return `<div class="stage mock"><div>${icon('film',35)}
    <h2>${t('使用内置模拟序列','Built-in test sequence')}</h2>
    <p>${t('演示候选、告警和报告流程，无需视频。','Explore candidates, alert decisions and reports without a video.')}</p>
    <button class="text-btn" data-action="real">${t('返回离线分析','Back to offline analysis')}${icon('arrow',16)}</button></div></div>`;
  if (state.file) return `<div class="stage loaded" data-drop>
    <div class="player">${media()||`<div class="no-preview">${icon('film',31)}<p>${t('浏览器无法预览此编码。仍可提交给当前服务端解码。','This codec has no browser preview. The connected server may still decode it.')}</p></div>`}</div>
    <div class="file-line">${icon('video')}<b title="${esc(state.file.name)}">${esc(state.file.name)}</b><span>${fmtSize(state.file.size)}</span>
    ${state.busy?'':`<button class="text-btn" data-action="video">${t('更换','Replace')}</button>${iconBtn('removeVideo',t('移除视频','Remove video'),'close')}`}</div>
  </div>`;
  return `<section id="drop" class="stage blank" data-drop aria-label="${t('视频输入','Video input')}">
    <div class="viewport"><i></i><i></i><i></i><i></i></div>
    <div class="drop-inner">
      ${filmMark()}
      <h2>${t('拖放视频到此处','Drop a video here')}</h2>
      <p>${t('支持 MP4、MOV、WebM 等格式，最大 '+maxSize()+' MB','MP4, MOV, WebM and more · Up to '+maxSize()+' MB')}</p>
      <div class="buttons">
        <button class="btn primary" data-action="video">${icon('folder')}${t('选择视频','Select video')}</button>
        <button class="btn" data-action="record">${icon('video')}${t('录制片段','Record clip')}</button>
      </div>
    </div>
  </section>`;
}
function stageNote() {
  const s=state.server;
  if (state.error) return `<div class="note error" role="alert">${icon('alert',17)}<span>${esc(state.error)}</span></div>`;
  if (!s) return `<div class="note ${state.offline?'error':''}">${state.offline?icon('alert',17):spin}<span>${state.offline?message('noServer'):t('正在检查服务','Checking service')}</span><button class="text-btn" data-action="refresh">${t('刷新','Retry')}</button></div>`;
  if(s.streams>0||mon.liveCount())return `<div class="note warning">${icon('alert',17)}<span>${t('请先停止监测，再提交录像分析。','Stop monitoring before starting video analysis.')}</span><button class="text-btn" data-action="monitor">${t('查看监测','Monitor')}</button></div>`;
  if (s.busy) return `<div class="note">${icon('clock')}<span>${t('服务正处理其他任务，请稍后刷新。','Another job is running. Refresh in a moment.')}</span><button class="text-btn" data-action="refresh">${t('刷新','Refresh')}</button></div>`;
  if (state.mode==='mock') return `<div class="note warning">${icon('alert',16)}<span>${t('模拟数据仅用于检查流程。','Simulated data for workflow testing only.')}</span></div>`;
  if (!ready()) return `<div class="note error">${icon('alert')}<span>${t('当前配置不可用。','Current configuration unavailable.')}</span><button class="text-btn" data-action="system">${t('检查环境','Check setup')}</button></div>`;
  return `<div class="note">${icon('shield',17)}<span>${t('视频交给当前服务器离线处理。','Processed offline on this server.')}</span></div>`;
}
function setup() {
  const demo=state.mode==='mock';
  return `<aside class="setup surface">
    <div class="module-title"><h2>${t('分析设置','Analysis settings')}</h2>${iconBtn('system',labels().system,'settings')}</div>
    <div class="field">
      <div class="mode-group" role="group" aria-label="${t('分析模式','Analysis mode')}">
        <button data-action="real" aria-pressed="${!demo}">${t('离线分析','Offline analysis')}</button>
        <button data-action="mock" aria-pressed="${demo}">${t('模拟演示','Demo')}</button>
      </div>
    </div>
    ${demo?`<section class="demo-note">
      <h3>${t('模拟流程','Simulation')}</h3>
      <p>${t('使用程序生成的轨迹测试界面和报告。不会上传当前视频，也不会调用检测器和语义模型。','Use generated tracks to test the interface and reports. This mode sends no video and skips real inference.')}</p>
    </section>`:`<fieldset>
      <legend>${t('姿态检测模型','Posture detector')}</legend>
      <div class="model-choice">
       ${['small','nano'].map(m=>`<label><input type="radio" name="model" value="${m}" ${state.model===m?'checked':''}>
        <span>RF-DETR ${m==='small'?'Small':'Nano'}</span>
        <span class="sub">${state.server?.checkpoints?.[m]===false?t('权重缺失','Missing'):m==='small'?t('标准','Standard'):t('轻量','Compact')}</span></label>`).join('')}
      </div>
    </fieldset>
    <div class="model-info">
      <span>${t('语义复核','Semantic review')}</span>
      <strong>Qwen3.5-4B</strong>
    </div>`}
    <div class="setup-end">${stageNote()}
    <button class="btn run ${demo?'demo':'primary'}" id="run" data-action="run" ${available()?'':'disabled'}>${icon('play',17)}
      ${demo?t('运行演示','Run demo'):t('开始分析','Run analysis')}</button>
    </div>
  </aside>`;
}
function progressCard() {
  const p=state.progress||{};
  const step={
    upload:t('上传视频','Uploading'),queued:t('等待分析','Queued'),loading:t('加载模型','Loading models'),
    analyzing:t('逐帧分析','Analyzing frames'),finalizing:t('生成报告','Preparing report'),
    cancelling:t('正在取消','Cancelling'), reconnect:t('正在恢复连接','Reconnecting')
  };
  const known=p.stage==='analyzing'&&Number.isFinite(p.total_frames)&&p.total_frames>0&&Number.isFinite(p.frames);
  const portion=known?Math.min(100,Math.max(0,100*p.frames/p.total_frames)):null;
  return `<aside class="setup surface progress">
    <div class="module-title"><h2>${t('分析进度','Job progress')}</h2>${spin}</div>
    <div class="progress-body">
    <h3>${step[p.stage]||step.queued}</h3>
    <progress ${known?'value="'+portion+'" max="100"':''}></progress>
    <p>${known?fmtCount(p.frames)+' / '+fmtCount(p.total_frames):Number.isInteger(p.frames)&&p.frames>0?fmtCount(p.frames):t('请保持页面打开','Keep this window open')}</p>
    </div>
    <div class="setup-end"><p>${state.mode==='mock'?t('模拟演示','Mock demo'):esc(state.file?.name)}</p>
    <button class="btn run" data-action="cancel" ${p.stage==='cancelling'?'disabled':''}>${icon('stop',16)}${t('取消任务','Cancel job')}</button></div></aside>`;
}
function pageBar(title,buttons='',secondary='') {
  return `<section class="page-heading"><div><h1>${title}</h1>${secondary}</div><div class="buttons">${buttons}</div></section>`;
}
function workspace() {
  if (state.record) return reportView();
  return `${pageBar(t('录像复核','Recorded video review'),importButton())}
    <div class="workspace">${videoInput()}<div id="config">${state.busy?progressCard():setup()}</div></div>
    <div class="review-tools surface">
      <div><strong>${t('回放与测试','Playback and testing')}</strong><p>${t('仅用于复查录像，记录与摄像头告警分开保存。','These records are kept separate from camera alerts.')}</p></div>
      <div class="buttons"><button class="btn" data-mon="files">${t('录像送检测试','Test recorded stream')}</button>
      <button class="btn" data-mon="samples">${t('样例回放','Play samples')}</button></div>
    </div>
    <section class="recent"><div class="module-title"><h2>${t('最近报告','Recent reports')}</h2>
      <button data-action="library" class="text-btn">${t('查看全部','View all')}${icon('right',14)}</button></div>
    <div id="recent-list">${historyRows(state.library.slice(0,3),true)}</div></section>`;
}
function historyRows(entries,recent=false) {
  if(state.dbError) return `<p class="empty-row">${esc(message('db'))}</p>`;
  if (!entries.length) {
    const isEmpty=!state.library.length;
    const text=isEmpty?t('尚未保存报告。分析完成后可将报告保存在此浏览器。','No reports saved. Save a completed analysis in this browser.'):
      t('没有符合条件的报告。','No matching reports.');
    return `<div class="empty-row">${icon('archive',21)}<span>${text}</span>
      ${!isEmpty?`<button class="text-btn" data-action="all">${t('重置条件','Reset filters')}</button>`:''}
      </div>`;
  }
  return `<div class="surface history">
    ${recent?'':`<div class="report-row report-heading"><span>${t('文件名','File')}</span><span>${t('候选片段','Candidates')}</span><span>${t('告警决策','Alert decisions')}</span><span>${t('复核状态','Review status')}</span><span>${t('保存时间','Saved')}</span><span></span></div>`}
    ${entries.map(row=>{
      const d=row.data,total=d.events.length, alerts=d.alerts.filter(a=>a.should_alert===true).length;
      const demo=d.mode==='MOCK', warning=d.alerts.length!==total||d.alerts.some(a=>a.semantic_assessment?.provider_success===false||a.semantic_assessment?.schema_valid===false);
      const title=esc(nameOf(row)), key=esc(row.key);
      const suffix=/^[0-9a-f]{64}$/i.test(d.input_video?.sha256)?d.input_video.sha256.slice(0,10):'';
      return `<div class="report-row">
       <button data-action="open" data-key="${key}" class="report-name" title="${title}">${icon('doc',19)}
       <span>${title}${suffix?`<small>SHA-256 · ${esc(suffix)}</small>`:''} </span>${demo?badge(t('模拟','Demo'),'amber'):''}</button>
       <span>${t(total+' 条候选',total+' candidates')}</span>
       <span>${demo?'—':alerts?badge(t(alerts+' 次告警',alerts+' alerts'),'red'):warning?badge(t('检查结果','Inspect'),'amber'):t('无告警','No alerts')}</span>
       <span>${row.reviewed?badge(t('已复核','Reviewed'),'teal'):t('未复核','Not reviewed')}</span>
       <time>${fmtDate(row.at)}</time>
       <div>${recent?iconBtn('open',t('打开报告','Open report'),'right','data-key="'+key+'"'):
         iconBtn('delete',t('移除报告','Remove report'),'trash','data-key="'+key+'"')}</div>
      </div>`;
    }).join('')}
  </div>`;
}
function filteredRows() {
  const query=state.query.toLocaleLowerCase().trim();
  const filtered=state.library.filter(r=>{
    const matches=!query || [nameOf(r),r.data.session_id,r.data.input_video?.sha256].some(s=>typeof s==='string'&&s.toLocaleLowerCase().includes(query));
    const flag=state.filtering;
    return matches && (flag==='all'||(flag==='alerts'&&r.data.mode==='REAL'&&r.data.alerts.some(a=>a.should_alert===true))||
      (flag==='mock'&&r.data.mode==='MOCK')||(flag==='review'&&!r.reviewed)||(flag==='reviewed'&&r.reviewed));
  });
  return historyRows(filtered);
}
function libraryPage() {
  const items={all:t('全部报告','All reports'),alerts:t('有告警','With alerts'),review:t('未复核','Not reviewed'),reviewed:t('已复核','Reviewed'),mock:t('模拟演示','Mock demos')};
  return `${pageBar(labels().library,importButton(true),`<p>${t('仅保存在当前浏览器，清除站点数据会移除报告。','Saved only in this browser. Clearing site data also removes reports.')}</p>`)}
   <div class="search-bar">
     <label class="search">${icon('search',17)}<input type="search" id="search" maxlength="200" placeholder="${t('搜索文件名、会话或 SHA-256','Search file, session or SHA-256')}" aria-label="${t('搜索报告','Search reports')}" value="${esc(state.query)}"></label>
     <select id="filter" aria-label="${t('筛选报告','Filter reports')}">${Object.entries(items).map(([k,v])=>`<option value="${k}" ${state.filtering===k?'selected':''}>${v}</option>`).join('')}</select>
     <button class="text-btn" data-action="clear" ${!state.library.length?'disabled':''}>${icon('trash',16)}${t('清空','Clear all')}</button>
   </div><div id="library-list">${filteredRows()}</div>`;
}
function systemPage() {
  const s=state.server;
  const mark=v=>s==null?'—':v?badge(t('可用','Available'),'teal'):badge(t('不可用','Unavailable'),'amber');
  const rows=[
    [t('推理设备','Inference device'),esc(s?.device)||'—'],
    ['CUDA',mark(s?.cuda)],
    ['RF-DETR Small',mark(s?.checkpoints?.small)],
    ['RF-DETR Nano',mark(s?.checkpoints?.nano)],
    ['Qwen3.5-4B',mark(s?.qwen)],
    [t('单个文件上限','Upload limit'),s?maxSize()+' MB':'—'],
    [t('服务版本','Service version'),esc(s?.version)||'—'],
  ];
  const health=s?s.busy?t('当前有任务在运行','A job is running'):s.ready?t('离线分析服务就绪','Service ready'):t('部分组件尚未就绪','Setup incomplete'):
    state.offline?t('无法连接服务','Cannot reach the service'):t('正在检查服务','Checking service');
  return `${pageBar(labels().system,`<button class="btn" data-action="refresh" ${state.checking?'disabled':''}>${state.checking?spin:icon('refresh',16)}${t('重新检查','Refresh')}</button>`)}
   <div class="workspace system">
    <section class="surface">
     <div class="module-title"><h2>${health}</h2>${icon('cpu',20)}</div>
     <dl>${rows.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
    </section>
    <aside class="system-notes"><h2>${t('运行说明','About this service')}</h2>
     <p>${t('视频由当前连接的服务端处理，关键帧交给本地 Qwen 复核。真实分析需选择可用的检测模型。','The connected server processes your clip using local Qwen. Select an available detector to run a real analysis.')}</p>
     <p>${t('这里显示的是服务与模型文件的检查结果。模型能否成功加载以实际分析为准。','These checks show server and model file availability. Loading is verified during analysis.')}</p>
     <p>${t('服务不可用时，仍可在浏览器内导入、查看和导出报告。','You can still import, review and export reports in this browser if analysis is offline.')}</p>
     <button class="text-btn" data-action="desk">${t('返回工作台','Workspace')}${icon('arrow',16)}</button></aside>
   </div>`;
}

const decisionText = key => ({
  fall:t('跌倒','Fall'),not_fall:t('未跌倒','No fall'),uncertain:t('不确定','Uncertain'),
  error:t('复核失败','Review failed'),missing:t('无语义结果','Not assessed')
})[key];
function verdict(e, mock=false) {
  if (mock) return badge(t('模拟','Demo'),'amber');
  if (!e.decided) return badge(t('缺少决策','Missing decision'),'amber');
  if (e.alert) return badge(t('告警','Alert'),'red');
  if (e.duplicate) return badge(t('重复抑制','Duplicate'));
  if (e.decision==='error'||e.decision==='missing'||e.decision==='uncertain') return badge(t('待复查','Check'),'amber');
  return badge(t('未告警','No alert'),'neutral');
}
function summaryLine(r) {
  if(r.mode==='MOCK') return `<div class="summary">${badge(t('模拟结果','Mock result'),'amber')}<span>${t('仅用于演示，不能评价模型精度。','For demonstration only. Do not use for accuracy estimates.')}</span></div>`;
  const label= r.alerts?t(r.alerts+' 次告警决策',r.alerts+(r.alerts===1?' alert decision':' alert decisions')):
    r.incomplete?t('结果不完整','Incomplete results'):t('未产生告警','No alerts');
  return `<div class="summary">${badge(label,r.alerts?'red':r.incomplete?'amber':'teal')}
    <span>${fmtCount(r.total)}</span><span>${t(r.events.length+' 条候选',r.events.length+' candidates')}</span>
    ${r.alerts?`<span>${r.delivered?t(r.delivered+' 次已送达',r.delivered+' delivered'):t('无送达记录','No delivery recorded')}</span>`:''}
  </div>`;
}
const perPage=6;
function currentEvents() {
  const from=Math.floor(state.selected/perPage)*perPage;
  return state.results.events.slice(from,from+perPage);
}
function eventTable(r) {
  const rows=currentEvents();
  const current=Math.floor(state.selected/perPage),pages=Math.ceil(r.events.length/perPage);
  return `<aside class="surface candidate-list">
    <div class="module-title"><h2>${t('候选片段','Candidates')} <small>${r.events.length}</small></h2>
      ${pages<=1?'':`<div class="page-control">${iconBtn('prev',t('上一页','Previous'),'back',current===0?'disabled':'')}
        ${current+1}/${pages}${iconBtn('next',t('下一页','Next'),'arrow',current===pages-1?'disabled':'')}</div>`}</div>
    ${rows.length?`<div class="candidates">${rows.map(e=>`<button data-action="select" data-index="${e.i}" class="candidate ${r.mode==='REAL'&&e.alert?'positive':''}" aria-pressed="${state.selected===e.i}">
       <span class="item-number">${String(e.i+1).padStart(2,'0')}</span>
       <span class="candidate-main"><b>${e.start!==null&&e.end!==null?t(e.start+'–'+e.end+' 帧','Frames '+e.start+'–'+e.end):fmtFrame(e.start)}</b>
       <span>${t('轨迹 ','Track ')}${esc(e.track)} · ${decisionText(e.decision)}${e.recheck?t(' · 重检',' · Recheck'):''}</span></span>
       ${verdict(e,r.mode==='MOCK')}
    </button>`).join('')}</div>`:`<p class="no-events">${t('本次分析未形成候选片段。','No candidate windows were generated.')}</p>`}
    <div class="list-tip">${t('同一动作可能产生多条候选。窗口结束帧仅表示记录边界。','One action can generate several candidates. The last frame is the record boundary.')}</div>
  </aside>`;
}
function timeline(r) {
  const all=currentEvents();
  const largest=r.events.reduce((max,e)=>Math.max(max,e.start??0,e.end??0),0);
  const end=Math.max(1,largest,(r.total??0)-1);
  const ratio=n => Math.max(0,Math.min(100,(n/end)*100));
  const ticks=[...new Set([0,.25,.5,.75,1].map(v=>Math.round(v*end)))];
  return `<div class="plot-area">
    <div class="module-title"><h2>${t('候选时间轴','Candidate timeline')}</h2><span>${t('帧号','Frame index')}</span></div>
    <div class="chart" role="group" aria-label="${t('按帧号查看候选窗口','Review candidate frame ranges')}">
      ${all.map(e=>{
        const start=ratio(e.start??0),stop=ratio(e.end??e.start??0);
        const label=t('候选 '+(e.i+1)+'，第 '+(e.start??'—')+' 到 '+(e.end??'—')+' 帧','Candidate '+(e.i+1)+', frames '+(e.start??'—')+' to '+(e.end??'—'));
        const tone=e.alert&&r.mode==='REAL'?'mark-alert':e.decision==='uncertain'||e.decision==='error'?'mark-check':'';
        return `<button class="chart-track ${tone}" data-action="select" data-index="${e.i}" aria-label="${esc(label)}" title="${esc(label)}" aria-pressed="${state.selected===e.i}">
          <span>${t('候选 ','Window ')}${e.i+1}</span>
          <svg aria-hidden="true" viewBox="0 0 1000 30" preserveAspectRatio="none">
            ${ticks.map(n=>`<line x1="${10*ratio(n)}" x2="${10*ratio(n)}" y1="0" y2="30" stroke="#dde5e5" vector-effect="non-scaling-stroke"/>`).join('')}
            ${e.start!==null?`<rect x="${start*10}" width="${Math.max(3,10*(stop-start))}" y="8" height="14" rx="2" fill="currentColor"/>`:''}
            ${e.frames.filter(f=>!f.scene&&f.frame!==null).map(f=>`<line x1="${10*ratio(f.frame)}" x2="${10*ratio(f.frame)}" y1="4" y2="26" stroke="#183c40" stroke-width="1.65" vector-effect="non-scaling-stroke"/>`).join('')}
          </svg>
        </button>`;
      }).join('')}
      <div class="chart-axis"><div></div><div>${ticks.map(v=>`<span>${v}</span>`).join('')}</div></div>
    </div>
    <div class="plot-legend"><span>${t('候选窗口','Window')}</span><span>${t('核心帧','Core frame')}</span>${all.some(e=>['uncertain','error'].includes(e.decision))?`<span class="check">${t('待复查','Check')}</span>`:''}${r.alerts&&r.mode==='REAL'?`<span class="alert">${t('产生告警','Alert')}</span>`:''}</div>
  </div>`;
}
function sourceBlock(r) {
  const event=r.events[state.selected];
  if(state.fileUrl&&!state.playbackError) return `<section class="surface source-player">
    <div class="player">${media()}</div>
    <div class="file-line">${icon('film',16)}<b>${esc(state.file?.name)}</b>${event?.startTime!=null?`<button class="text-btn" data-action="start">${icon('play',14)}${t('跳到起点','Go to start')} ${fmtTime(event.startTime)}</button>`:''}</div>
  </section>`;
  const help = state.playbackError?t('当前浏览器不支持预览此视频编码。','This video codec has no browser preview.'):
    r.mode==='MOCK'?t('内置模拟序列','Built-in demo sequence'):
    r.hash?t('已载入报告，关联原视频后可定位画面。','Link the source video to see the corresponding frames.'):
    t('报告不包含原视频的校验值，无法核对画面。','Missing source hash. Video matching is unavailable.');
  return `<section class="surface timeline">
    ${r.events.length?timeline(r):`<div class="empty-source">${icon('film',30)}<h2>${t('没有候选窗口','No candidates')}</h2></div>`}
    <div class="link-bar"><span>${help}</span>${r.hash&&r.mode!=='MOCK'&&!state.playbackError?`<button class="btn compact" data-action="associate" ${state.matching?'disabled':''}>
       ${state.matching?spin:icon('link',15)}${state.matching?t('核对中','Verifying'):t('关联视频','Link video')}</button>`:''}
    </div>
  </section>`;
}
function detailNotes(e,r) {
  const link=(id)=>`<button class="text-btn inline" data-action="select" data-index="${id}">${t('候选 '+(id+1),'candidate '+(id+1))}</button>`;
  const lines=[];
  if(e.recheck) lines.push(e.parent!=null?t('这是'+link(e.parent)+'触发的运动重检。','Motion recheck of '+link(e.parent)+'.'):t('这条候选来自动作重检。','This window is a motion recheck.'));
  if (e.duplicate) lines.push(e.duplicateOf!=null?t('与'+link(e.duplicateOf)+'重复，系统已抑制此告警。','Alert suppressed as a duplicate of '+link(e.duplicateOf)+'.'):t('重复告警已被抑制。','Duplicate alert suppressed.'));
  if (r.mode==='REAL') {
    if (e.alert) lines.push(e.delivered?t('报告记录了告警送达。','The report records delivery.'):t('系统产生了告警决策，报告未记录送达。','An alert was issued, with no delivery recorded.'));
    if (!e.decided||['error','missing'].includes(e.decision)) lines.push(t('复核记录不完整，请人工检查片段。','Review data is incomplete. Inspect the clip manually.'));
    if(e.decision==='uncertain')lines.push(t('模型无法确认是否发生跌倒，请人工复核。','The model was uncertain. Inspect the clip manually.'));
    if(e.frames.some(f=>!f.scene&&f.frame===null))lines.push(t('核心帧不完整。','One or more core frames are missing.'));
  }
  if(e.truncated) lines.push(t('视频结束时窗口仍未关闭。','This window was still active when the video ended.'));
  if(e.estimate!==null) lines.push(t('动作终点估计为第 '+e.estimate+' 帧，未经人工确认。','Motion end estimated at frame '+e.estimate+'; not confirmed by a person.'));
  return lines.length?`<p class="detail-notes">${lines.join(state.lang==='zh'?'':' ')}</p>`:'';
}
function bestImage(f) {
  return f.images.find(img=>img.kind===state.imageKind) || f.images[0];
}
function evidenceRow(e) {
  const all=e.frames;
  const hasImages=all.some(f=>f.images.length);
  const hasBoth=all.some(f=>f.images.some(x=>x.kind==='person_crop')&&f.images.some(x=>x.kind==='full_frame'));
  const canSeek=!!state.fileUrl&&!state.playbackError;
  const missingText=canSeek?t('点击核心帧定位视频','Select a core frame to seek'):
    state.results.hash&&!state.playbackError?t('关联视频后可查看画面','Link video to see frames'):t('仅有帧记录','Frame data only');
  const coreImages=all.filter(f=>!f.scene).flatMap(f=>f.images);
  const capturedType=coreImages.some(img=>img.kind==='person_crop')?
    t('核心帧为人体裁剪','Cropped core frames'):t('原始画面','Full frames');
  return `<div class="evidence-block">
    <div class="evidence-title"><h3>${t('关键帧','Keyframes')}</h3>
      ${hasBoth?`<div class="view-switch"><button data-action="full" aria-pressed="${state.imageKind==='full_frame'}">${t('全景','Full frame')}</button>
      <button data-action="crop" aria-pressed="${state.imageKind==='person_crop'}">${t('人体裁剪','Person crop')}</button></div>`:
       `<span>${hasImages?capturedType:missingText}</span>`}</div>
    <div class="frames ${all.length>3?'five':''} ${hasImages?'with-images':''}">
      ${all.map((f,i)=>{
        const img=bestImage(f), seek=canSeek&&f.time!==null;
        const frame=f.frame===null?t('缺失','Missing'):fmtFrame(f.frame);
        const label=fmtRole(f.role)+' · '+frame;
        const data=`<span class="frame-role">${fmtRole(f.role)}</span><b>${frame}</b>
          ${f.time!==null?`<span class="frame-time">${fmtTime(f.time)}</span>`:''}`;
        return `<div class="frame ${f.scene?'context':''} ${state.selectedRole===f.role?'active':''}">
          ${hasImages?img?`<button class="frame-image" data-action="zoom" data-index="${i}" aria-label="${esc(label)}">
             <img src="${esc(img.url)}" alt="${esc(label)}">${icon('zoom',15)}</button>`:`<div class="frame-missing">${t('无图像','No image')}</div>`:''}
          ${seek?`<button class="frame-data" data-action="seek" data-index="${i}" title="${t('在原视频中定位','Seek in video')}">${data}${icon('play',12)}</button>`:`<div class="frame-data">${data}</div>`}
        </div>`;
      }).join('')}
    </div>
    ${hasImages?`<p class="micro">${t('图像仅供当前任务临时查看，保存报告不会保存图片。','Images are temporary for this job and excluded from saved reports.')}</p>`:''}
  </div>`;
}
function detailBlock(e,r) {
  if(!e)return '';
  const meta=[
    [t('语义判断','Assessment'),decisionText(e.decision)],
    [t('模型置信度','Confidence'),e.confidence===null?'—':Number((100*e.confidence).toFixed(1))+'%'],
    [t('起始时间','Start'),fmtTime(e.startTime)],
    [t('结束时间','End'),fmtTime(e.endTime)]
  ];
  return `<section class="surface details">
    <div class="module-title"><h2>${t('候选 '+(e.i+1)+' 详情','Candidate '+(e.i+1))}</h2>${verdict(e,r.mode==='MOCK')}</div>
    <dl class="numbers">${meta.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
    ${detailNotes(e,r)}
    ${evidenceRow(e)}
    <details class="technical">
      <summary>${t('模型说明与决策依据','Model response and policy')}${icon('down',15)}</summary>
      <div>
       <p>${esc(e.model||e.provider)} ${e.latency!==null?' · '+(e.latency/1000).toFixed(2)+' s':''}</p>
       ${e.reason?`<blockquote dir="auto">${esc(e.reason)}</blockquote>`:''}
       ${e.reasons.length?`<ul>${e.reasons.map(k=>`<li>${esc(k)}</li>`).join('')}</ul>`:''}
       <p class="micro">${t('置信度由模型给出，不能代替实测准确率。','Model confidence is not measured accuracy.')}</p>
       <p class="mono">${esc(e.id)}${e.decisionTime?' · '+esc(e.decisionTime):''}</p>
      </div>
    </details>
   </section>`;
}
function reportView() {
  const r=state.results, row=state.record, a=labels();
  const saved=!!row.key;
  const title=`<span class="file-title" title="${esc(nameOf(row))}">${esc(nameOf(row))}</span>`;
  const buttons=`<button class="btn" data-action="export">${icon('download',16)}${a.download}</button>
     ${saved?`<button class="btn ${row.reviewed?'':'primary'}" data-action="review" aria-pressed="${!!row.reviewed}">${icon(row.reviewed?'ok':'check',16)}${row.reviewed?t('取消已复核','Mark unreviewed'):t('标记已复核','Mark reviewed')}</button>`:
     `<button class="btn primary" data-action="save" ${state.saving?'disabled':''}>${state.saving?spin:icon('bookmark',16)}${a.save}</button>`}`;
  const aside=`<div class="right-side">${eventTable(r)}
    <details class="surface source"><summary>${t('报告信息','Report information')}${icon('down',16)}</summary>
      <dl>${[[t('来源','Source'),row.key?t('本机保存','Saved locally'):row.imported?t('导入文件','Imported JSON'):t('本次分析','Current run')],
       [t('分析模式','Mode'),r.mode],
       [t('语义服务','Provider'),r.provider||'—'],[t('会话编号','Session'),r.session||'—'],['SHA-256',r.hash||'—']].map(([k,v])=>`<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
      <button data-action="raw" class="text-btn">${t('查看原始 JSON','View raw JSON')}${icon('right',14)}</button>
    </details>
    </div>`;
  return `<div class="crumbs"><button data-action="new" class="text-btn">${icon('back',16)}${a.new}</button><span>/</span>
      ${row.key?`<button data-action="library" class="text-btn">${a.library}</button>`:t('分析报告','Analysis report')}
      ${saved?badge(row.reviewed?t('已复核','Reviewed'):t('已保存','Saved'),row.reviewed?'teal':''):''}</div>
    ${pageBar(title,buttons,summaryLine(r))}
    <div class="workspace report">
      <div class="source-block">${sourceBlock(r)}</div>
      ${aside}
      <div id="details">${detailBlock(r.events[state.selected],r)}</div>
    </div>`;
}

function preserveVideo() {
  const player=$('#preview');
  if(player&&Number.isFinite(player.currentTime)&&player.readyState>0)state.playhead=player.currentTime;
}
function bindPreview() {
  const video=$('#preview');
  if(!video)return;
  const onReady=()=>{
    state.duration=video.duration;
    if(state.playhead>0&&state.playhead<video.duration)video.currentTime=state.playhead;
  };
  if(video.readyState>0)onReady();
  else video.addEventListener('loadedmetadata',onReady,{once:true});
  const onFailure=()=>{
    if(video!==$('#preview')||state.playbackError)return;
    state.playbackError=true;
    paint(false,false);
  };
  video.addEventListener('error',onFailure,{once:true});
  if(video.error)onFailure();
}
function paint(scroll=false, preserve=true) {
  if(preserve)preserveVideo();
  header();
  const monitoring=['monitor','ledger'].includes(state.page);
  el.body.hidden=monitoring;
  mon.render(state.page);
  if(!monitoring) {
    el.body.innerHTML = state.page==='library'?libraryPage():state.page==='system'?systemPage():workspace();
    bindPreview();
  } else {
    $('#preview')?.pause();
    el.body.replaceChildren();
  }
  document.body.dataset.page=state.record&&state.page==='desk'?'result':state.page;
  if(scroll) {
    window.scrollTo(0,0);
    (monitoring?$('#monitor'):el.body).focus({preventScroll:true});
  }
}
function refreshInfo() {
  header();
  mon.refresh();
  if(state.page==='desk'&&!state.record&&$('#config')){
    $('#config').innerHTML=state.busy?progressCard():setup();
    const drop=$('#drop');
    if(drop && !state.busy)drop.querySelector('p').textContent=t('支持 MP4、MOV、WebM 等格式，最大 '+maxSize()+' MB','MP4, MOV, WebM and more · Up to '+maxSize()+' MB');
  } else if(state.page==='system') el.body.innerHTML=systemPage();
}
function confirmModal(title,content,accept,danger=false) {
  return new Promise(resolve=>{
    const close=()=>resolve(false);
    openModal(title,`<p>${esc(content)}</p>
      <div class="buttons end"><button class="btn" data-action="close">${t('取消','Cancel')}</button>
      <button class="btn ${danger?'danger':'primary'}" id="confirm">${esc(accept)}</button></div>`,'small',close);
    $('#confirm').addEventListener('click',()=>{resolve(true);closeModal();},{once:true});
  });
}
function closeModal() {
  if(el.dlg.open)el.dlg.close();
  const callback=dialogCancel;
  dialogCancel=null;
  if(callback)callback();
  el.dlg.replaceChildren();
}
function openModal(title,html,style='',onClose) {
  closeModal();
  dialogCancel=onClose;
  el.dlg.className=style;
  el.dlg.innerHTML=`<div class="modal-heading"><h2 id="dialog-title">${esc(title)}</h2>
    ${iconBtn('close',t('关闭','Close'),'close')}</div><div class="modal-body">${html}</div>`;
  el.dlg.showModal();
}
function help() {
  const tips=[
    [t('实时监测','Live monitoring'),t('选择区域和监测点，接入本机或已配置的网络摄像头。启动后，服务器持续分析采样画面。切换区域不会停止其他房间的监测。停止后再离开页面，刷新会中断监测。','Choose an area and connect a local or configured network camera. Monitoring continues across areas. Stop before leaving. Reloading interrupts monitoring.')],
    [t('如何读懂响应时间','Reading timing'),t('本机摄像头的往返时间从浏览器采样算到跟踪结果返回。网络摄像头的跟踪时间从服务器解码取帧算到跟踪结果就绪。疑似跌倒还需收集动作前后画面并完成语义研判。负载高时可能跳帧。','Local round trip measures sampling to tracking response. Network tracking starts after decoding on the server. A fall alert also requires context frames and semantic review. Frames may be skipped under load.')],
    [t('画面与隐私','Video privacy'),t('模糊画面只改变监测墙显示。服务器仍处理清晰画面，事件详情可显示近期关键帧。请在授权范围内使用。','Blur only affects the wall. Clear frames are processed and recent evidence may appear in event details. Use only authorized cameras.')],
    [t('样例回放','Sample playback'),t('回放使用脱敏片段和已归档的分析结果。它不调用推理模型。样例与实际监测的告警记录分开保存。','Playback displays de-identified video with previously computed results. It runs no inference. Sample alerts are separate from monitoring alerts.')],
    [t('告警处置','Handling alerts'),t('从告警队列核查轨迹、时间与研判依据。确认后可记录后续处理，也可将误报单独标记。复核和处置仅写入此浏览器，不触发外部通知。导出备份可保存区域配置与告警历史，不包含视频。','Review the track, timing and reasons. Acknowledge and close the incident or mark it a false alarm. Actions are local to this browser and send no notifications. Export a backup to keep areas and alert history without video.')],
    [t('录像复核','Offline analysis'),t('选择完整视频，或用摄像头录制一段无声视频。检查检测模型后开始分析。视频在连接的服务端逐帧处理，摄像头录制不提供持续实时监控。','Select a complete video or record a silent clip. Choose a detector, then run analysis. Clips are processed on the connected server, without live monitoring.')],
    [t('复核告警','Review decisions'),t('候选是待复核的片段。同一动作可能产生多个候选，系统会抑制重复告警。选中候选检查关键帧和模型原文。模型置信度不能代替实测准确率，告警决策也不保证通知送达。','A single motion may create several candidates. Select one to inspect its keyframes, duplicate handling and original explanation. Model confidence is not measured accuracy. An alert decision does not guarantee delivery.')],
    [t('导入与导出','Import and export'),t('导入不超过 5 MB 的 FallGuard JSON。报告在浏览器中解析，文件中的图像路径不会自动读取。原报告含 SHA-256 时，可重新关联原视频。下载的 JSON 保留原始决策，不包含浏览器的人工复核标记。','Open a FallGuard JSON file up to 5 MB. Imports are read in the browser, without loading embedded file paths. Relink the original video if the report includes its SHA-256. Export keeps the original decisions without local review marks.')],
    [t('数据与隐私','Data & privacy'),t('仅在选择“保存到报告库”后，浏览器才存储报告数据和复核标记，不保存视频和证据图。数据库由当前浏览器与站点共用。清空报告库不会删除导出文件或服务端数据。请仅处理有权使用的素材。','Only explicit saves add reports and review marks to this browser’s storage for this site. Videos and images are excluded. Clearing this library does not erase exports or files stored on the server. Process authorized media only.')],
    [t('演示模式','Mock mode'),t('演示使用生成的轨迹测试流程，不运行真实模型，不计入准确率。','Demo mode uses simulated tracks and does not run real models or measure accuracy.')]
  ];
  openModal(labels().help,tips.map(([h,p])=>`<h3>${h}</h3><p>${p}</p>`).join(''),'help');
}
async function fetchData(url, options={}, timeout=15000) {
  const controller=new AbortController();
  if(options.signal){
    if(options.signal.aborted)controller.abort();
    else options.signal.addEventListener('abort',()=>controller.abort(),{once:true});
  }
  const timer=setTimeout(()=>controller.abort(),timeout);
  try {
    const resp=await fetch(url,{cache:'no-store',credentials:'same-origin',redirect:'error',...options,signal:controller.signal});
    let data={};
    if(resp.status!==204) {
      try { data=await resp.json(); }
      catch { throw new Error('noServer'); }
    }
    if (!resp.ok) {
      const error=new Error(typeof data?.detail==='string'?data.detail:'serverError');
      error.status=resp.status;
      throw error;
    }
    return data;
  } catch(err) {
    if(err instanceof TypeError||err.name==='AbortError')throw new Error('noServer');
    throw err;
  } finally {clearTimeout(timer);}
}
async function checkStatus(first=false) {
  const seq=++statusToken;
  state.checking=true;
  if(state.page==='system')refreshInfo();
  try {
    const s=await fetchData('/api/status',{},8500);
    if(seq!==statusToken)return;
    if(typeof s?.ready!=='boolean'||typeof s?.busy!=='boolean')throw new Error('noServer');
    state.server=s;
    state.offline=false;
    if(first&&['small','nano'].includes(s.default_model))state.model=s.default_model;
    if(first&&!s.checkpoints?.[state.model]&&s.checkpoints?.nano)state.model='nano';
  } catch{
    if(seq!==statusToken)return;
    state.server=null;state.offline=true;
  } finally {
    if(seq===statusToken){state.checking=false;refreshInfo();}
  }
}
async function reloadLibrary() {
  try {
    state.library=await library.all();
    state.dbError=false;
  }catch {state.dbError=true;state.library=[];}
  if(state.page==='library') el.body.innerHTML=libraryPage();
  else if($('#recent-list'))$('#recent-list').innerHTML=historyRows(state.library.slice(0,3),true);
}
async function save() {
  const row=state.record;
  if(!row||row.key||state.saving)return;
  state.saving=true;
  paint();
  try {
    const raw=JSON.stringify(row.data);
    let key;
    try {key=await sha256(new TextEncoder().encode(raw));}
    catch{
      key=Array.from(crypto.getRandomValues(new Uint32Array(4)),v=>v.toString(16).padStart(8,'0')).join('');
    }
    const existing=state.library.find(r=>r.key===key||JSON.stringify(r.data)===raw);
    const saved=existing||{key,at:Date.now(),name:row.name,data:row.data,reviewed:false,imported:row.imported};
    if(!existing)await library.save(saved);
    if(state.record===row)state.record=saved;
    await reloadLibrary();
    toast(existing?t('报告已在本机保存。','Report already saved.'):t('已保存到此浏览器的报告库。','Saved in this browser.'));
  } catch {toast(message('db'),true);}
  finally{state.saving=false;paint();}
}
async function review() {
  if(!state.record?.key)return;
  const row={...state.record,reviewed:!state.record.reviewed};
  try {
    await library.save(row);
    if(state.record?.key===row.key)state.record=row;
    await reloadLibrary();
    paint();
    toast(row.reviewed?t('已标记为人工复核。原报告未更改。','Marked as reviewed. Original report unchanged.'):t('已撤销复核标记。','Review mark removed.'));
  }catch{toast(message('db'),true);}
}
async function removeRows(key) {
  const clearAll=key===null;
  const title=clearAll?t('清空本地报告库？','Clear the report library?'):t('移除这份报告？','Remove this report?');
  const text=clearAll?t('将移除此站点保存在浏览器中的全部报告和复核标记，导出文件不受影响。','Remove all reports and review marks saved by this site in the browser. Exports remain intact.'):
    t('仅从浏览器中移除这份报告和复核标记，导出文件不受影响。','Remove the report and review mark from this browser. Exports remain intact.');
  if(!await confirmModal(title,text,t('确认移除','Remove'),true))return;
  try {
    if(clearAll)await library.clear();
    else await library.remove(key);
    if(state.record&&(clearAll||state.record.key===key)) {
      state.record={data:state.record.data,name:state.record.name,imported:state.record.imported};
    }
    await reloadLibrary();
    toast(t('已从本地报告库移除。','Removed from this browser.'));
  }catch{toast(message('db'),true);}
}
function exportJSON() {
  if(!state.record)return;
  const link=document.createElement('a');
  link.download='FallGuard-'+nameOf(state.record).replace(/\.[a-z0-9]{2,5}$/i,'').replace(/[^\p{L}\d_-]/gu,'_').slice(0,60)+
    (state.results.hash?'-'+state.results.hash.slice(0,10):'')+'.json';
  const url=URL.createObjectURL(new Blob([JSON.stringify(state.record.data,null,2)],{type:'application/json'}));
  link.href=url;
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
function clearFile() {
  if(state.fileUrl)URL.revokeObjectURL(state.fileUrl);
  state.file=null;state.fileUrl=null;state.playhead=0;state.duration=0;state.playbackError=false;
}
function validateVideo(file) {
  if(!file?.size)throw new Error('empty');
  if(!/\.(mp4|m4v|mov|webm|mkv|avi)$/i.test(file.name))throw new Error('invalidVideo');
  if(file.size>maxSize()*1024*1024)throw new Error('max');
}
function setFile(file) {
  clearFile();
  state.file=file; state.fileUrl=URL.createObjectURL(file);
  state.error='';
}
async function pickVideo(file) {
  if(!file||state.busy||state.matching)return;
  try{
    validateVideo(file);
    const linked=state.results?.hash;
    if(state.record){
      if(!linked)throw new Error('unmatched');
      state.matching=true;paint();
      if(await sha256(await file.arrayBuffer())!==linked)throw new Error('unmatched');
      state.matching=false;
      setFile(file);
      state.playhead=state.results.events[state.selected]?.startTime||0;
      toast(t('原视频校验通过，已关联当前报告。','Source video verified and linked.'));
    }else{
      state.mode='real';setFile(file);
    }
    state.page='desk';paint(false,false);
  }catch(err){state.matching=false;paint();toast(message(err),true);}
}
function reportFrom(row,links=[],keepVideo=false) {
  el.alert.className='';
  const view=parseReport(row.data,links);
  if(!keepVideo)clearFile();
  state.record=row;state.results=view;
  state.selected=Math.max(0,view.events.findIndex(e=>e.alert));
  state.selectedRole=null;state.imageKind='full_frame';
  state.playhead=view.events[state.selected]?.startTime||0;
  state.page='desk';state.error='';
  paint(true,false);
  announce(t('已打开报告，含 '+view.events.length+' 条候选。','Report opened. '+view.events.length+' candidates.'));
}
async function mayReplace() {
  if(state.busy||state.matching||state.saving)return false;
  if(!state.record||state.record.key||!state.job)return true;
  const hasEvidence=state.results?.events.some(e=>e.frames.some(f=>f.images.length));
  const note=hasEvidence?t('尚未保存这份报告。离开后当前任务的临时证据图将不可用。','This report is not saved. Temporary evidence images will no longer be available.'):
    t('尚未保存这份报告。离开前可先导出 JSON。','This report is not saved. You can export a copy before leaving.');
  return confirmModal(t('离开当前报告？','Leave the current report?'),note,t('继续','Continue'));
}
async function importFile(file) {
  if(!file||state.busy)return;
  try{
    const data=await readJSON(file);
    if(!await mayReplace())return;
    cleanup();
    reportFrom({data,name:basename(data.input_video?.path)||basename(file.name),imported:true});
  }catch(err){
    openModal(t('无法导入报告','Cannot import report'),`<p role="alert">${esc(message(err))}</p>
      <div class="buttons end"><button data-action="close" class="btn">${t('关闭','Close')}</button><button data-action="retryImport" class="btn primary">${t('重新选择','Choose another file')}</button></div>`,'small');
  }
}
async function openSaved(key) {
  if(state.busy){toast(t('本次分析结束后再打开历史报告。','Wait for the current analysis to finish.'),true);return;}
  if(state.record?.key===key){navigate('desk');return;}
  const row=state.library.find(item=>item.key===key);
  if(!row||!await mayReplace())return;
  cleanup();reportFrom(row);
}
function cleanup() {
  const id=state.job;
  if(id&&!state.busy){
    state.job=null;
    fetchData('/api/jobs/'+id,{method:'DELETE'}).catch(()=>{});
  }
}
async function resetDesk() {
  if(!await mayReplace())return;
  cleanup();
  clearFile();state.results=null;state.record=null;state.selected=0;state.page='desk';
  state.mode='real';state.error='';paint(true,false);checkStatus();
}
function selectEvent(i) {
  if (!state.results?.events[i]||state.matching)return;
  const before=state.selected;
  state.selected=i; state.selectedRole=null;
  const e=state.results.events[i];
  const v=$('#preview');
  if(v && e.startTime!==null) {
    state.playhead=e.startTime;v.pause();
    if(v.readyState>=1)v.currentTime=e.startTime;
  }else if(!v && $('.timeline'))$('.source-block').innerHTML=sourceBlock(state.results);
  if(Math.floor(before/perPage)!==Math.floor(i/perPage))$('.candidate-list').outerHTML=eventTable(state.results);
  document.querySelectorAll('.candidate,.chart-track').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.index)===i)));
  const start=$('[data-action="start"]');
  if(start)start.innerHTML=icon('play',14)+t('跳到起点','Go to start')+' '+fmtTime(e.startTime);
  $('#details').innerHTML=detailBlock(e,state.results);
  announce(t('已选择候选 '+(i+1)+'，'+decisionText(e.decision),'Selected candidate '+(i+1)+', '+decisionText(e.decision)));
}
function seekKeyframe(i) {
  const frame=state.results.events[state.selected]?.frames[i],v=$('#preview');
  if(!v||frame?.time==null)return;
  state.playhead=frame.time;
  state.selectedRole=frame.role;
  v.pause();
  if(v.readyState>0)v.currentTime=frame.time;
  document.querySelectorAll('.frame').forEach((node,n)=>node.classList.toggle('active',n===i));
  if(v.getBoundingClientRect().top<0)v.scrollIntoView({block:'center'});
}
function zoom(i) {
  const e=state.results.events[state.selected], f=e?.frames?.[i], img=f&&bestImage(f);
  if(!img)return;
  const title=fmtRole(f.role)+' · '+fmtFrame(f.frame);
  openModal(title,`<img src="${esc(img.url)}" alt="${esc(title)}">
    <p>${img.kind==='person_crop'?t('人体裁剪','Person crop'):t('全景图','Full frame')}
    ${f.time!==null?' · '+fmtTime(f.time):''}</p>`,'image');
}

let submitting, retries=0, lastStage, cameraStop;
function navigate(page) {
  el.alert.className='';
  if(state.matching)return;
  if(page===state.page) {
    window.scrollTo(0,0);
    if(page==='system')checkStatus();
    return;
  }
  state.page=page;paint(true);
  if(page==='monitor'||page==='system'||page==='desk'&&!state.busy&&!state.record)checkStatus();
  if(page==='library')reloadLibrary();
}
function updateProgress(snapshot) {
  state.progress=snapshot;
  if($('#config'))$('#config').innerHTML=progressCard();
  if(lastStage!==snapshot.stage){
    lastStage=snapshot.stage;
    if($('.progress h3'))announce($('.progress h3').textContent);
  }
}
function finishError(msg) {
  clearTimeout(progressTimer);
  state.busy=false;
  state.error=msg;
  state.progress=null;
  if(state.page!=='desk')state.page='desk';
  paint(false);checkStatus();
  if(msg)toast(msg,true);
}
function schedulePoll(seq, delay=1000) {
  clearTimeout(progressTimer);
  progressTimer=setTimeout(()=>poll(seq),delay);
}
async function poll(seq) {
  if(!state.job||!state.busy||seq!==requestSeq)return;
  const job=state.job;
  let d;
  try {
    d=await fetchData('/api/jobs/'+job,{},10000);
    if(seq!==requestSeq)return;
    if(d.id!==job)throw new Error('serverError');
    retries=0;
  }catch(err) {
    if(seq!==requestSeq)return;
    if(err.status===404||err.status===410) {state.job=null;finishError(message(err));return;}
    retries++;
    updateProgress({stage:'reconnect'});
    if(retries===3)toast(t('连接暂时中断，将继续查询当前任务。','Connection interrupted. Retrying this job.'),true);
    schedulePoll(seq,Math.min(retries*1800,10000));
    return;
  }
  if(d.status==='cancelled'){state.job=null;finishError('');toast(t('任务已取消。','Job cancelled.'));return;}
  if(d.status==='error'){
    finishError(message(d.error||'serverError'));cleanup();return;
  }
  if(d.status!=='done'){
    updateProgress(d);schedulePoll(seq);return;
  }
  state.busy=false;
  try{
    if(!d.result || d.result.mode!==(state.mode==='real'?'REAL':'MOCK'))throw new Error('schema');
    const row={name:state.mode==='real'?state.file?.name||basename(d.result.input_video?.path):'',data:d.result,imported:false};
    reportFrom(row,jobImages(d.evidence,job),state.mode==='real');
    checkStatus();
  }catch(err){finishError(message(err));}
}
async function submit() {
  if(!available())return;
  const seq=++requestSeq;
  const data=new FormData();
  if(state.mode==='real')data.append('video',state.file,state.file.name);
  data.append('mode',state.mode);data.append('model',state.model);data.append('provider','local_qwen');
  state.error='';state.job=null;state.busy=true;state.progress={stage:state.mode==='real'?'upload':'queued'};
  retries=0;lastStage=null;paint();
  submitting=new AbortController();
  try {
    const resp=await fetchData('/api/jobs',{method:'POST',body:data,signal:submitting.signal},300000);
    if(typeof resp?.id!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(resp.id))throw new Error('serverError');
    if(seq!==requestSeq){
      fetchData('/api/jobs/'+resp.id,{method:'DELETE'}).catch(()=>{});
      return;
    }
    state.job=resp.id;
    updateProgress({stage:'queued'});
    poll(seq);
  }catch(err){
    if(seq===requestSeq)finishError(message(err));
  }finally{submitting=null;}
}
async function cancel() {
  const time=requestSeq;
  if(!state.busy || !await confirmModal(t('取消这次分析？','Cancel this analysis?'),t('当前进度不会保存。','Progress will not be saved.'),t('取消任务','Cancel job'),true))return;
  if(!state.busy||time!==requestSeq)return;
  ++requestSeq;
  clearTimeout(progressTimer);
  if(state.job) {
    updateProgress({stage:'cancelling'});
    try {
      const next=await fetchData('/api/jobs/'+state.job,{method:'DELETE'});
      if(next?.status && ['queued','running','cancelling'].includes(next.status)){schedulePoll(requestSeq);return;}
    }catch(err) {
      if(err.status!==404) {
        toast(t('取消请求未确认，将继续查询任务状态。','Cancellation not confirmed. Checking job status.'),true);
        schedulePoll(requestSeq);return;
      }
    }
  }else submitting?.abort();
  state.job=null;
  finishError('');toast(t('任务已取消。','Job cancelled.'));
}
async function capture() {
  if(state.busy||state.matching)return;
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){toast(message('camera'),true);return;}
  let stream, recorder, timer, active=true, chunks=[],size=0,failed=false;
  const release=()=>{
    active=false;
    clearInterval(timer);
    if(recorder?.state==='recording')recorder.stop();
    stream?.getTracks().forEach(track=>track.stop());
    cameraStop=null;
  };
  openModal(t('录制片段','Record clip'),`<video id="camera" autoplay muted playsinline></video>
    <p id="cam-status" role="status">${t('正在请求摄像头权限…','Requesting camera access…')}</p>
    <div class="buttons end"><button class="btn" data-action="close">${t('取消','Cancel')}</button>
    <button class="btn primary" id="capture" disabled>${t('开始录制','Start recording')}</button></div>`,'camera',release);
  try {
    stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    if(!active){release();return;}
    $('#camera').srcObject=stream;
    await $('#camera').play();
    if(!active)return;
    const types=['video/webm;codecs=vp8','video/webm;codecs=vp9','video/webm','video/mp4'];
    const mime=types.find(type=>MediaRecorder.isTypeSupported(type));
    recorder=new MediaRecorder(stream,mime?{mimeType:mime}:undefined);
    recorder.ondataavailable=({data})=>{
      if(!active||!data.size)return;
      size+=data.size;
      if(size>maxSize()*1024*1024){
        failed=true;closeModal();toast(message('max'),true);return;
      }
      chunks.push(data);
    };
    recorder.onerror=()=>{failed=true;closeModal();toast(message('camera'),true);};
    recorder.onstop=()=>{
      if(!active||failed)return;
      const type=recorder.mimeType||mime||'video/webm';
      const file=new File(chunks,'capture-'+new Date().toISOString().replace(/[:.]/g,'-')+(type.startsWith('video/mp4')?'.mp4':'.webm'),{type});
      closeModal();pickVideo(file);
    };
    const status=$('#cam-status'),btn=$('#capture');
    status.textContent=t('仅录制画面。结束录制后可预览并提交分析。','Video only. Preview the recording before submitting it.');
    btn.disabled=false;
    btn.addEventListener('click',()=>{
      if(recorder.state==='recording'){recorder.stop();btn.disabled=true;return;}
      try {recorder.start(750);} catch { closeModal(); toast(message('camera'),true); return; }
      const start=Date.now();
      btn.className='btn danger';btn.disabled=true;
      setTimeout(()=>{if(active&&recorder.state==='recording')btn.disabled=false;},1100);
      btn.textContent=t('结束并使用片段','Stop & use clip');
      timer=setInterval(()=>{status.textContent=t('录制中 ','Recording ')+fmtTime((Date.now()-start)/1000).split('.')[0];},300);
    });
    cameraStop=release;
  }catch{
    if(active){closeModal();toast(message('camera'),true);}
  }
}
function action(action,button) {
  const i=Number(button.dataset.index);
  switch(action) {
    case 'monitor':mon.toLive();navigate('monitor');header();break;
    case 'ledger':case 'desk':case 'library':case 'system':navigate(action);break;
    case 'lang':
      state.lang=t('en','zh');storageWrite('lang',state.lang);paint();break;
    case 'help':help();break;
    case 'close':closeModal();break;
    case 'refresh':state.error='';checkStatus();break;
    case 'real':case 'mock':
      if(!state.busy){state.mode=action;state.error='';paint();}
      break;
    case 'video':case 'associate':el.video.click();break;
    case 'removeVideo':clearFile();state.error='';paint(false,false);break;
    case 'record':capture();break;
    case 'retryImport':closeModal();el.json.click();break;
    case 'import':el.json.click();break;
    case 'new':resetDesk();break;
    case 'open':openSaved(button.dataset.key);break;
    case 'save':save();break;
    case 'delete':removeRows(button.dataset.key);break;
    case 'clear':removeRows(null);break;
    case 'review':review();break;
    case 'all':state.query='';state.filtering='all';paint();break;
    case 'export':exportJSON();break;
    case 'raw':openModal(t('原始 JSON','Raw JSON'),`<pre>${esc(JSON.stringify(state.record.data,null,2))}</pre>`,'raw');break;
    case 'run':submit();break;
    case 'cancel':cancel();break;
    case 'select':selectEvent(i);break;
    case 'prev':case 'next':
      selectEvent((Math.floor(state.selected/perPage)+(action==='prev'?-1:1))*perPage);
      break;
    case 'start': {
      const v=$('#preview'),e=state.results?.events[state.selected];
      if(v&&e.startTime!==null){v.pause();v.currentTime=e.startTime;}
      break;
    }
    case 'full':case 'crop':
      state.imageKind=action==='full'?'full_frame':'person_crop';
      $('.evidence-block').outerHTML=evidenceRow(state.results.events[state.selected]);
      break;
    case 'seek':seekKeyframe(i);break;
    case 'zoom':zoom(i);break;
  }
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-action]');
  if(b&&!b.disabled) {
    action(b.dataset.action,b);
    if(e.detail===0&&!b.isConnected&&!el.dlg.open){
      const same=Array.from(document.querySelectorAll('button[data-action]')).find(x=>x.dataset.action===b.dataset.action&&x.dataset.index===b.dataset.index);
      same?.focus({preventScroll:true});
    }
  }
});
el.dlg.addEventListener('cancel',e=>{e.preventDefault();closeModal();});
el.dlg.addEventListener('click',e=>{
  if(e.target===el.dlg){
    const r=el.dlg.getBoundingClientRect();
    if(e.clientX<r.left||e.clientY<r.top||e.clientX>r.right||e.clientY>r.bottom)closeModal();
  }
});
document.addEventListener('change',e=>{
  const x=e.target;
  if(x===el.video){const f=x.files[0];x.value='';pickVideo(f);}
  if(x===el.json){const f=x.files[0];x.value='';importFile(f);}
  if(x.name==='model'&&['small','nano'].includes(x.value)&&!state.busy){
    state.model=x.value;state.error='';refreshInfo();
    $('input[name=model]:checked')?.focus({preventScroll:true});
  }
  if(x.id==='filter'){state.filtering=x.value;$('#library-list').innerHTML=filteredRows();}
});
document.addEventListener('input',e=>{
  if(e.target.id==='search'){state.query=e.target.value;$('#library-list').innerHTML=filteredRows();}
});
document.addEventListener('error',e=>{
  if(e.target.matches?.('.frame-image img')){
    const target=e.target.closest('.frame-image');
    target.outerHTML=`<div class="frame-missing">${t('图像已不可用','Unavailable')}</div>`;
  }
},true);
let dragTimer;
for(const type of ['dragenter','dragover','drop']){
  document.addEventListener(type,e=>{
    if(!e.dataTransfer?.types?.includes('Files'))return;
    if(['monitor','ledger'].includes(state.page)){e.preventDefault();return;}
    e.preventDefault();
    if(state.busy||state.matching||el.dlg.open)return;
    const zone=$('[data-drop]');
    clearTimeout(dragTimer);
    if(type!=='drop'){
      zone?.classList.add('dragging');
      dragTimer=setTimeout(()=>zone?.classList.remove('dragging'),200);
      return;
    }
    zone?.classList.remove('dragging');
    const files=e.dataTransfer.files;
    if(files.length!==1){toast(t('每次请拖入一个文件。','Drop one file at a time.'),true);return;}
    if(/\.json$/i.test(files[0].name))importFile(files[0]);
    else if(zone||state.results?.hash&&state.page==='desk')pickVideo(files[0]);
    else toast(t('请先打开视频分析工作台。','Open the analysis workspace first.'),true);
  });
}
window.addEventListener('beforeunload',e=>{
  if(mon.liveCount()||state.busy||state.matching||(state.record&&!state.record.key&&state.job)){
    e.preventDefault();e.returnValue=true;
  }
});
window.addEventListener('pagehide',e=>{
  cameraStop?.();
  if(!e.persisted&&state.job&&!state.busy)fetch('/api/jobs/'+state.job,{method:'DELETE',keepalive:true}).catch(()=>{});
});
const mon=createMonitorUI({root:$('#monitor'),t,icon,esc,openModal,closeModal,confirmModal,toast,
  getServer:()=>state.server,offline:()=>state.offline,hasJob:()=>state.busy,
  refreshStatus:()=>checkStatus(),navigate,fmtTime,fmtDate,announce});
paint();checkStatus(true);reloadLibrary();
