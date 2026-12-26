// The monitoring wall keeps one media element and one independent controller per source.
// Persist configuration and human decisions, never image/video content or camera device IDs.
const CFG = 'fallguard:zones:v1', ALERT = 'fallguard:incident:v1:', FILE='fallguard-monitor-v1';
const states = ['open','acknowledged','closed','false_positive'];
const knownSources=['camera','rtsp','file','sample'];
const isLive=source=>source==='camera'||source==='rtsp';
const cameraId=key=>typeof key==='string'&&/^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/.test(key);
const active = s => ['starting','running','paused','stopping'].includes(s);
const unhandled = item => ['open','acknowledged'].includes(item.state);
const uid = () => Array.from(crypto.getRandomValues(new Uint32Array(4)),n=>n.toString(16).padStart(8,'0')).join('');
const safeKey = key => typeof key==='string' && /^[a-f0-9]{32}$/.test(key);
const clean = (x,n=80)=>typeof x==='string'?x.replace(/[\0-\x08\x0b-\x1f\u202a-\u202e\u2066-\u2069]/g,'').trim().slice(0,n):'';
const idText = (s,n=160)=>typeof s==='number'&&Number.isSafeInteger(s)?String(s):clean(s,n);
const positive = n=>Number.isFinite(n)&&n>=0?n:null;
const dateValue = n=>Number.isFinite(n)&&n>0&&n<8640000000000000;
const sampleKey = value=>['sample-fall','sample-adl'].includes(value);
const object = value => value && typeof value==='object' && !Array.isArray(value);

function validateConfig(c) {
  if(!object(c)||!Array.isArray(c.areas)||!Array.isArray(c.points)||c.areas.length>256||c.points.length>1024)throw Error('format');
  const ids=new Set(), cameras=new Set();
  const areas=c.areas.map(a=>{
    if(!object(a)||!safeKey(a.id)||!clean(a.name,40)||ids.has(a.id))throw Error('area');
    ids.add(a.id);return {id:a.id,name:clean(a.name,40)};
  });
  const points=c.points.map(p=>{
    if(!object(p)||!safeKey(p.id)||!clean(p.name,40)||ids.has(p.id)||!areas.some(a=>a.id===p.area)||
       !['camera','rtsp','file'].includes(p.source))throw Error('point');
    const row={id:p.id,name:clean(p.name,40),area:p.area,source:p.source};
    if(p.source==='rtsp'){
      if(!cameraId(p.cameraKey)||cameras.has(p.cameraKey))throw Error('camera');
      cameras.add(p.cameraKey);row.cameraKey=p.cameraKey;
    }
    ids.add(p.id);return row;
  });
  return {areas,points,masked:!!c.masked,boxes:c.boxes!==false,trails:c.trails!==false};
}
function readEvent(ev) {
  // The HTTP stream returns a list; archive replays and local backups use named roles.
  const core=Array.isArray(ev.keyframes)?Object.fromEntries(ev.keyframes
    .filter(x=>object(x)&&['before','during','after'].includes(x.role))
    .map(x=>[x.role,x.frame])):ev.keyframes;
  return {
    id:idText(ev.id),track:idText(ev.track),phase:clean(ev.phase,32),
    startTime:positive(ev.startTime),endTime:positive(ev.endTime),
    startFrame:positive(ev.startFrame),endFrame:positive(ev.endFrame),readyFrame:positive(ev.readyFrame),readyTime:positive(ev.readyTime),
    confidence:positive(ev.confidence)<=1?positive(ev.confidence):null,decidedAt:clean(ev.decidedAt,50),
    reason:clean(ev.reason,3000),semantic:clean(ev.semantic,80),delivered:ev.delivered===true,
    parentId:idText(ev.parentId),duplicateOf:idText(ev.duplicateOf),possibleDuplicateOf:idText(ev.possibleDuplicateOf),alert:ev.alert===true,
    receiptWaitMs:positive(ev.receiptWaitMs),eventId:idText(ev.eventId),modelReason:clean(ev.modelReason,3500),
    keyframes:object(core)&&Object.keys(core).length?{before:positive(core.before),during:positive(core.during),after:positive(core.after)}:null,
    overlapFrame:positive(ev.overlapFrame),overlapIou:positive(ev.overlapIou),
    contextFrames:Array.isArray(ev.contextFrames)?ev.contextFrames.filter(n=>positive(n)!==null).slice(0,2):[]
  };
}
function readIncident(raw) {
  if(!object(raw)||!safeKey(raw.key)||!dateValue(raw.at)||!knownSources.includes(raw.source)||!states.includes(raw.state)||
      !(safeKey(raw.areaId)||sampleKey(raw.areaId))||!(safeKey(raw.pointId)||sampleKey(raw.pointId))||
      !object(raw.event)||raw.event.alert!==true||!idText(raw.event.id)||!Array.isArray(raw.actions))throw Error('incident');
  if((raw.source==='sample')!==(sampleKey(raw.areaId)&&sampleKey(raw.pointId)))throw Error('sample');
  const actions=raw.actions.map(a=>{
    if(!object(a)||!dateValue(a.at)||!states.includes(a.state))throw Error('action');
    return {at:a.at,state:a.state,note:clean(a.note,1000)};
  });
  return {
    key:raw.key, at:raw.at,areaId:raw.areaId,pointId:raw.pointId,source:raw.source,
    areaName:clean(raw.areaName,40),pointName:clean(raw.pointName,40),
    sessionId:idText(raw.sessionId),event:readEvent(raw.event),state:raw.state,actions,
    // Copies restored from a file are not silently treated as locally observed evidence.
    restored:raw.restored===true
  };
}
const paths={
  rooms:'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
  focus:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M9 9h6v6H9z',
  target:'M3 8V5q0-2 2-2h3m8 0h3q2 0 2 2v3m0 8v3q0 2-2 2h-3m-8 0H5q-2 0-2-2v-3M7 7h10v10H7z',
  trail:'M3 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0m14-10a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 17h9a2.5 2.5 0 0 0 0-5H8a2.5 2.5 0 0 1 0-5h9',
  bell:'M5 10a7 7 0 0 1 14 0v3l2 4H3l2-4v-3ZM9 20q3 3 6 0',
  pencil:'m4 15-1 6 6-1L21 8l-5-5ZM13 6l5 5',
  pause:'M8 5v14M16 5v14',
  resume:'M7 4v16l13-8z',
  layers:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
  disconnect:'M4 4l16 16M6.2 6.2 3 8v8h12m0-10v7l6-4v7l-4-2M9 6h6',
  ellipsis:'M4 12h.1M12 12h.1M20 12h.1',
  repeat:'M20 10a8.5 8.5 0 1 0-.8 6M20 4v6h-6',
  select:'M8 7h8v10H8zM2 8V3h5m10 0h5v5m0 8v5h-5m-10 0H2v-5'
};

export function createMonitorUI({root,t,icon,esc,openModal,closeModal,confirmModal,toast,getServer,offline,hasJob,refreshStatus,navigate,fmtTime,fmtDate,announce}) {
  const $=q=>document.querySelector(q);
  const I=(name,size=17)=>Object.hasOwn(paths,name)?`<svg class="ic" width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="${name==='ellipsis'?3:1.75}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`:icon(name,size);
  const attrs=(cmd,label)=>`data-mon="${cmd}" aria-label="${esc(label)}" title="${esc(label)}"`;
  const ctrl=(cmd,label,ic,more='')=>`<button ${attrs(cmd,label)} class="icon-btn" ${more}>${I(ic)}</button>`;
  const btn=(cmd,label,ic='',cls='btn',more='')=>`<button data-mon="${cmd}" class="${cls}" ${more}>${ic?I(ic,16):''}${label}</button>`;
  const modeLabel=source=>({sample:t('样例回放','Sample'),camera:t('本机摄像头','Local camera'),rtsp:t('网络摄像头','Network camera'),file:t('录像测试','Video test')})[source]||'—';
  const addLabel=()=>fileMode?t('添加测试点','Add test source'):t('接入摄像头','Connect camera');
  const cameraList=()=>getServer()?.network_cameras||[];
  const fmtIndex=n=>positive(n)!==null?t('第 '+n+' 帧','Frame '+n):'—';
  const stamp=n=>dateValue(n)?new Date(n).toLocaleTimeString(t('zh-CN','en-GB'),{hour12:false}):'—';
  const sourceTag=source=>`<span class="kind-tag ${source}">${modeLabel(source)}</span>`;
  const sampleRows=()=>[
    {area:'sample-fall',id:'sample-fall',name:t('样例 01','Sample 01'),source:'sample',sampleId:'fall',zone:t('演示区 A','Demo A')},
    {area:'sample-adl',id:'sample-adl',name:t('样例 02','Sample 02'),source:'sample',sampleId:'adl',zone:t('演示区 B','Demo B')}
  ];
  const statusLabel=code=>({
    idle:t('未接入','Offline'),starting:t('接入中','Connecting'),running:t('监测中','Live'),
    paused:t('已暂停','Paused'),stopping:t('停止中','Stopping'),ended:t('已结束','Ended'),
    stopped:t('已停止','Stopped'),disconnected:t('连接中断','Disconnected'),error:t('接入失败','Error')
  })[code]||'—';
  const eventState=e=>({
    open:t('待核实','Unverified'),acknowledged:t('已确认','Confirmed'),closed:t('已处置','Resolved'),
    false_positive:t('误报','False alarm')
  })[e]||'—';
  const eventTag=k=>`<span class="incident-status ${k}">${eventState(k)}</span>`;
  const qualityLabel=p=>({
    pending:t('研判中','Pending'),fall:t('跌倒','Fall'),not_fall:t('未跌倒','No fall'),
    duplicate:t('重复抑制','Duplicate'),uncertain:t('不确定','Uncertain'),
    error:t('研判失败','Failed')
  })[p]||t('待核查','Check');
  const conf=x=>typeof x==='number'&&x>=0&&x<=1?Math.round(x*100)+'%':'—';
  const points=new Map();
  let config={areas:[],points:[],boxes:true,trails:true},incidents=[];
  let haveStorage=true, page='', selectedArea='all', focus='', sample=false, fileMode=false;
  let recordsFilter='all',recordsSource='actual',recordsArea='all',recordsQuery='',recordPage=0;
  let queueTab='alerts',schedule=0,sampleAvailable=false,opening='',pinnedQueue=false;
  function storageProblem(){
    haveStorage=false;
    toast(t('浏览器保存失败，请导出备份以保留记录。','Could not save in this browser. Export a backup.'),true);
  }
  function load() {
    try{
      const raw=localStorage.getItem(CFG);
      if(raw)config=validateConfig(JSON.parse(raw));
      for(let n=0;n<localStorage.length;n++){
        const k=localStorage.key(n);
        if(!k.startsWith(ALERT))continue;
        try{
          const row=readIncident(JSON.parse(localStorage.getItem(k)));
          if(k===ALERT+row.key)incidents.push(row);
        }catch{haveStorage=false;}
      }
      incidents.sort((a,b)=>b.at-a.at);
    }catch{storageProblem();}
  }
  function saveConfig() {
    try{localStorage.setItem(CFG,JSON.stringify(config));}
    catch{storageProblem();}
  }
  function saveIncident(row) {
    try{localStorage.setItem(ALERT+row.key,JSON.stringify(row));}
    catch{storageProblem();}
  }
  load();

  const allNodes=()=>Array.from(points.values());
  const cameraCount=()=>allNodes().filter(x=>isLive(x.p.source)&&active(x.status)).length;
  const realTime=()=>!fileMode&&!sample;
  const matchesMode=src=>sample?src==='sample':fileMode?src==='file':isLive(src);
  const liveCount=()=>allNodes().filter(x=>x.p.source!=='sample'&&active(x.status)).length;
  const anySample=()=>allNodes().some(x=>x.p.source==='sample'&&active(x.status));
  const areaName=p=>p.zone||config.areas.find(x=>x.id===p.area)?.name||t('未分区','Unassigned');
  const rowArea=row=>sampleKey(row.areaId)?sampleRows().find(x=>x.area===row.areaId)?.zone||row.areaName:row.areaName;
  const rowPoint=row=>sampleKey(row.pointId)?sampleRows().find(x=>x.id===row.pointId)?.name||row.pointName:row.pointName;
  const inScope=p=>matchesMode(p.source)&&(selectedArea==='all'||selectedArea===p.area);
  const scoped=()=>allNodes().filter(st=>inScope(st.p));
  const scopeIncidents=()=>incidents.filter(row=>inScope({area:row.areaId,source:row.source}));
  const waiting=()=>scopeIncidents().filter(unhandled);
  const selectedRows=()=>scoped().filter(st=>!focus||st.p.id===focus);
  function currentCandidates() {
    return scoped().flatMap(st=>st.events.map(ev=>({st,ev})));
  }
  const pending=(st,ev)=>ev.phase==='pending'&&!ev.alert&&!st.seen.has(ev.id)&&
    (isLive(st.p.source)?st.status==='running'&&!st.stale&&!!ev.id:active(st.status));
  const pendingCount=()=>currentCandidates().filter(({st,ev})=>pending(st,ev)).length;
  const outsideReview=st=>isLive(st.p.source)&&(!inScope(st.p)||focus&&focus!==st.p.id)&&
    st.events.some(ev=>pending(st,ev));
  const availableSamples=()=>getServer()?.samples===true;
  function headerTags(){
    const count=incidents.filter(x=>isLive(x.source)&&unhandled(x)).length;
    if($('#nav-alerts')){
      $('#nav-alerts').hidden=!count;
      $('#nav-alerts').textContent=count>99?'99+':String(count);
    }
    if($('#nav-live')){
      $('#nav-live').hidden=!cameraCount();
      $('#nav-live').title=t('正在运行的监测点','Monitoring sources')+' '+cameraCount();
    }
  }
  root.innerHTML=`<div id="monitor-wall">
    <div class="mon-heading" id="wall-heading"></div>
    <div id="signal-note"></div>
    <div class="outside-notices">
      <div id="other-alerts" role="alert" hidden></div>
      <div id="other-reviews" role="status" aria-live="polite" hidden></div>
    </div>
    <div class="mon-toolbar" id="wall-filters"></div>
    <div class="wall-workspace">
      <div id="picture-wall"></div>
      <aside class="activity surface" id="activity"></aside>
    </div>
    <section id="recent-actions"></section>
  </div><div id="incident-log"></div>
  <input type="file" id="mon-file" hidden accept="video/*,.mp4,.webm,.avi,.mov,.m4v,.mkv">
  <input type="file" id="mon-restore" hidden accept=".json,application/json">`;

  function pool() {
    const desired=[...config.points,...sampleRows()];
    for(const st of allNodes()) {
      if(!desired.some(p=>p.id===st.p.id)&&!active(st.status)){
        st.tile.remove();points.delete(st.p.id);
      }
    }
    for(const p of desired) {
      const existing=points.get(p.id);
      if(existing){existing.p=p;continue;}
      const tile=document.createElement('article');
      tile.className='feed surface';tile.dataset.point=p.id;
      tile.innerHTML=`<div class="feed-top"></div>
       <div class="feed-view">
         <video muted playsinline disablepictureinpicture preload="none"></video>
         <img class="network-view" alt="" hidden>
         <svg class="tracking" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"></svg>
         <div class="feed-status"></div><div class="feed-overlay"></div>
         <span class="feed-health" hidden></span>
       </div>
       <div class="feed-bottom"><div class="feed-stats"></div><div class="feed-actions"></div></div>
       <div class="feed-error" role="alert" hidden></div>`;
      const video=tile.querySelector('video');
      video.muted=true;
      const st={p,tile,video,status:'idle',stats:{},events:[],seen:new Set(),tracks:[],paths:new Map(),
        sessionId:'',noticed:new Map(),token:0,agent:null,error:'',file:null,device:'',lastVisible:0,runAt:0,freezeTimer:0};
      points.set(p.id,st);$('#picture-wall').append(tile);
    }
    for(const st of allNodes()){
      const {p,video}=st;
      if(sample&&p.source==='sample'&&sampleAvailable&&st.status==='idle') {
        const poster='/api/samples/'+p.sampleId+'/poster';
        if(video.getAttribute('poster')!==poster)video.setAttribute('poster',poster);
      }else if(!sample||p.source!=='sample'||!sampleAvailable)video.removeAttribute('poster');
    }
  }
  function cardStatus(st){
    if(st.p.source==='sample'){
      if(st.status==='idle')return t('待回放','Ready');
      if(st.status==='running')return t('回放中','Playing');
      if(st.status==='ended')return t('回放结束','Finished');
    }
    if(st.status==='running'&&st.p.source==='file')return t('送检中','Analyzing');
    return statusLabel(st.status);
  }
  function renderTile(st) {
    const {p,tile,status}=st, playing=active(status), isSample=p.source==='sample';
    const tool=(key,label,ic,extra='')=>ctrl(key,label,ic,` data-id="${p.id}" ${extra}`);
    const command=(key,label,ic,cls='text-btn',more='')=>btn(key,label,ic,cls,` data-id="${p.id}" ${more}`);
    const focusOn=focus===p.id;
    tile.dataset.input=p.source;
    st.video.hidden=p.source==='rtsp';
    tile.querySelector('.network-view').hidden=p.source!=='rtsp'||!playing;
    tile.classList.toggle('focused',focusOn);
    tile.querySelector('.feed-top').innerHTML=`<div class="point-title"><strong title="${esc(areaName(p))}">${esc(areaName(p))}</strong><span title="${esc(p.name)}">${esc(p.name)}</span></div>
      <div class="point-tools">${!isSample?tool('edit',t('编辑监测点','Edit source'),'pencil',playing?'disabled':''):''}
        ${tool('focus',focusOn?t('返回多画面','Show all sources'):t('聚焦此画面','Focus on this source'),focusOn?'rooms':'expand')}</div>`;
    tile.querySelector('.feed-status').innerHTML=`<span class="source-flag ${status}"><i></i>${cardStatus(st)}</span>${sourceTag(p.source)}`;
    const overlay=tile.querySelector('.feed-overlay');
    let content='',controls='';
    if(!playing) {
      const isStopped=['stopped','ended','disconnected','error'].includes(status);
      const title=isSample?isStopped?t('重新回放','Replay'):t('播放样例','Play sample'):isLive(p.source)?status==='disconnected'?t('重新连接','Reconnect'):t('开始监测','Start monitoring'):
        st.file?t('重新送检','Restart feed'):t('选择录像送检','Choose video');
      const symbol=isSample?(isStopped?'repeat':'play'):isLive(p.source)?'video':'folder';
      if(isSample&&sampleAvailable)content=command('start',title,symbol,'play-sample');
      else if(!isSample) {
        content=`<div class="connect-prompt">${command('start',title,symbol,'btn compact')}<p>${p.source==='rtsp'?esc(cameraList().find(c=>c.id===p.cameraKey)?.label||t('请核对设备配置','Check device setup')):p.source==='camera'?t('启动时需授权摄像头','Requires camera permission'):t('按播放进度采样研判','Sampled during playback')}</p></div>`;
      }
      if(!isSample&&p.source==='file'&&st.file)controls=tool('replace',t('更换录像','Replace video'),'folder');
    } else {
      if(status==='starting')content=`<div class="feed-loading"><span class="spin"></span>${isSample?t('读取回放','Loading sample'):isLive(p.source)?t('正在连接设备并准备模型','Connecting camera and loading models'):t('正在接入','Connecting')}</div>`;
      if(!isLive(p.source)&&['running','paused'].includes(status)){
        controls+=tool(status==='running'?'pause':'resume',status==='running'?t('暂停','Pause'):t('继续','Resume'),status==='running'?'pause':'resume');
      }
      controls+=command('stop',t('停止','Stop'),'stop','text-btn stop-button',status==='stopping'?'disabled':'');
    }
    overlay.innerHTML=content;
    overlay.hidden=!content;
    tile.querySelector('.feed-actions').innerHTML=controls;
    const problem=tile.querySelector('.feed-error');
    problem.hidden=!st.error;
    problem.textContent=st.error;
    tile.dataset.status=status;
    updateStats(st);draw(st);
  }
  function updateStats(st){
    const {p,tile,stats:s,status}=st;
    const label=tile.querySelector('.feed-stats');
    let text='';
    if(p.source==='sample'){
      text=positive(s.frameId)!==null?fmtIndex(s.frameId):t('脱敏录像 · 存档结果','Masked video · Archived results');
      if(positive(s.frameId)!==null)text+='  ·  '+t('存档研判','Archived results');
    }else if(positive(s.processed)!==null){
      text=t('已处理 '+s.processed+' 帧',s.processed+' processed');
      if(positive(s.fps)!==null)text+='   ·   '+Number(s.fps).toFixed(1)+' fps';
      if(positive(s.lagMs)!==null)text+='   ·   '+(p.source==='rtsp'?t('跟踪 ','Tracking '):t('往返 ','Round trip '))+(s.lagMs>=1000?(s.lagMs/1000).toFixed(1)+' s':Math.round(s.lagMs)+' ms');
      if(positive(s.dropped)>0&&p.source!=='rtsp')text+='   ·   '+t('跳过 '+s.dropped+' 个采样时隙',s.dropped+' skipped slots');
    }else if(active(status))text=t('等待处理结果','Waiting for results');
    else text=isLive(p.source)?t('待连接摄像头','Camera not connected'):st.file?st.file.name:t('未选择录像','No video selected');
    if(positive(s.sourceTime)!==null)text=fmtTime(s.sourceTime)+(text?'  ·  '+text:'');
    const health=tile.querySelector('.feed-health');
    let hint='';
    if(status==='running'&&isLive(p.source)){
      const ev=st.events.find(e=>pending(st,e));
      if(st.stale)hint=t('画面未更新，请检查连接','No fresh frames');
      else if(ev){
        const observed=st.noticed.get(ev.id);
        const seconds=observed?Math.max(0,Math.floor((performance.now()-observed.start)/1000)):0;
        hint=t('疑似跌倒 · 正在研判','Possible fall · In review')+(seconds?' '+seconds+' s':'');
        if(s.ageMs>600)hint+=t(' · 跟踪滞后',' · Tracking delayed');
      }
      else if(s.ageMs>600)hint=t('跟踪滞后','Tracking delayed');
      else if(s.reviewQueue>5)hint=t('等待研判 '+s.reviewQueue+' 帧',s.reviewQueue+' frames queued');
    }
    health.hidden=!hint;
    if(health.textContent!==hint)health.textContent=hint;
    if(label.textContent!==text){label.textContent=text;label.title=text;}
  }
  function draw(st) {
    const svg=st.tile.querySelector('.tracking');
    const w=positive(st.stats.width)||st.video.videoWidth,h=positive(st.stats.height)||st.video.videoHeight;
    if(st.stale||!w||!h||st.tile.hidden||!['running','paused','ended'].includes(st.status)||(!config.boxes&&!config.trails)){
      svg.replaceChildren();return;
    }
    const factor=Math.max(1,w/Math.max(st.tile.clientWidth,245));
    const size=factor*12;
    const out=[];
    for(const m of st.tracks.slice(0,100)){
      const box=m?.box;
      if(!Array.isArray(box)||box.length!==4||!box.every(Number.isFinite))continue;
      const [x1,y1,x2,y2]=box;
      if(x2<=x1||y2<=y1)continue;
      const tone=['fallen','falling'].includes(m.label)?'#ffb273':'#73e3bc';
      const history=Array.isArray(m.trail)?m.trail:st.paths.get(String(m.id))||[];
      if(config.trails&&history.length>1){
        const path=history.slice(-40).filter(a=>Array.isArray(a)&&a.length===2&&a.every(Number.isFinite)).map(a=>a.join(',')).join(' ');
        out.push(`<polyline points="${path}" stroke="${tone}" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/>`);
      }
      if(!config.boxes)continue;
      const raw=clean(m.label,30);
      const posture={standing:t('站立','Standing'),sitting:t('坐姿','Sitting'),lying:t('躺卧','Lying'),fallen:t('倒地','Fallen'),falling:t('倒地','Falling')};
      const tag='#'+idText(m.id,16)+' '+(Object.hasOwn(posture,raw)?posture[raw]:raw)+' '+conf(m.score);
      const th=1.6*size,tw=Math.min(w,Array.from(tag).reduce((a,c)=>a+(c.charCodeAt(0)>127?1:.58),1.3)*size);
      const x=Math.max(0,Math.min(w-tw,x1)),y=y1<th?Math.max(0,y1):y1-th;
      out.push(`<rect x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}" fill="none" stroke="${tone}" stroke-width="1.85" vector-effect="non-scaling-stroke"/>
       <rect x="${x}" y="${y}" width="${tw}" height="${th}" fill="${tone}"/>
       <text x="${x+.45*size}" y="${y+size*1.16}" font-size="${size}" font-weight="600" fill="#102929">${esc(tag)}</text>`);
    }
    svg.setAttribute('viewBox','0 0 '+w+' '+h);
    svg.innerHTML=out.join('');
  }

  function statsHTML(){
    const list=scoped();
    const count=code=>list.filter(st=>st.status===code).length;
    const running=count('running'),paused=count('paused'),lost=count('disconnected')+count('error');
    const pending=pendingCount(),alerts=waiting().length;
    const modes=[
      [running,sample?t('回放中','Playing'):fileMode?t('测试中','Testing'):t('监测中','Live'),'on'],
      [paused,statusLabel('paused'),'paused'],
      [lost,t('连接异常','Disconnected'),'lost']
    ].filter(([n])=>n);
    if(!modes.length){
      const code=['starting','stopping','ended','stopped','idle'].find(code=>count(code));
      modes.push([count(code),code?cardStatus(list.find(st=>st.status===code)):t('监测点','Sources'),'']);
    }
    const summary=modes.map(([n,label,tone],i)=>`<div><i class="monitor-dot ${tone}"></i>${label}<b>${n}${!i&&list.length?`<span> / ${list.length}</span>`:''}</b></div>`).join('');
    return `${summary}
       <div>${t('研判中','Pending')}<b>${pending}</b></div>
       <div class="${alerts?'needs-review':''}">${t('待处置','Open alerts')}<b>${alerts}</b></div>`;
  }
  function controlsHTML() {
    const list=selectedRows(),live=list.filter(x=>active(x.status));
    const startable=list.filter(x=>!active(x.status));
    const anyStart=startable.length>0;
    let extra='';
    if(sample&&live.length){
      const paused=live.every(st=>st.status==='paused');
      extra=btn(paused?'resume-all':'pause-all',paused?t('继续回放','Resume'):t('暂停回放','Pause'),paused?'resume':'pause','btn compact',live.some(st=>!['running','paused'].includes(st.status))?'disabled':'');
    }
    if(sample&&!live.length&&anyStart){
      const started=startable.some(st=>st.status!=='idle');
      extra+=btn('start-all',started?t('重新回放','Replay'):list.length>1?t('同步回放','Play both'):t('开始回放','Play sample'),started?'repeat':'play','btn compact primary');
    }
    if(realTime()&&startable.filter(st=>st.p.source==='rtsp').length>1)
      extra+=btn('start-network',t('启动网络监测','Start network cameras'),'play','btn compact primary');
    if(live.length)extra+=btn('stop-all',list.length>1?(selectedArea==='all'?t('全部停止','Stop all'):t('停止本区','Stop area')):t('停止','Stop'),'stop','btn compact');
    return extra;
  }
  function wallHeader(){
    const heading=sample?t('样例回放','Sample playback'):fileMode?t('录像送检测试','Recorded stream test'):t('多房间实时监测','Live room monitoring');
    $('#wall-heading').innerHTML=`<div class="heading-main"><h1>${heading}</h1>
       <div class="stats-line">${statsHTML()}</div></div>
     <div class="buttons">
       ${realTime()?'':btn('actual',t('返回实时监测','Back to monitoring'),'rooms','btn')}
       ${sample?'':btn('manage',t('区域管理','Manage areas'),'layers','btn')}
       ${sample?'':btn('add',addLabel(),'plus','btn primary')}
     </div>`;
    $('#picture-wall').classList.toggle('masked',!!config.masked&&realTime());
    const areas=sample?sampleRows().map(p=>({id:p.area,name:p.zone})):config.areas;
    const choices=[{id:'all',name:t('全部区域','All areas')},...areas];
    $('#wall-filters').innerHTML=`<div class="wall-tabs">
      ${realTime()?'':`<span class="test-label">${t('非实时输入','Recorded input')}</span>`}
      <label class="area-select">${I('rooms',15)}
        <select id="area-filter" aria-label="${t('按区域查看','Filter by area')}">
        ${choices.map(c=>`<option value="${c.id}" ${selectedArea===c.id?'selected':''}>${esc(c.name)}</option>`).join('')}</select>
      </label>
    </div>
    <div class="wall-options">
      ${focus?btn('unfocus',t('多画面','Grid'),'rooms','text-btn'):''}
      ${realTime()?btn('mask',t('模糊画面','Blur video'),'disconnect','overlay-toggle','aria-pressed="'+!!config.masked+'"'):''}
      ${btn('boxes',t('人体框','Boxes'),'target','overlay-toggle','aria-pressed="'+config.boxes+'"')}
      ${btn('trails',t('轨迹','Trails'),'trail','overlay-toggle','aria-pressed="'+config.trails+'"')}
      <div class="stream-actions">${controlsHTML()}</div>
    </div>`;
    note();otherAlerts();
  }
  function otherAlerts(){
    const slot=$('#other-alerts');
    const others=incidents.filter(row=>isLive(row.source)&&unhandled(row)&&
      (!realTime()||selectedArea!=='all'&&selectedArea!==row.areaId||focus&&focus!==row.pointId));
    const first=others[0];
    const scope=!realTime()?'实时监测':focus&&others.some(row=>selectedArea==='all'||selectedArea===row.areaId)?'当前画面外':'其他区域';
    const summary=t(scope+'有 '+others.length+' 条待处置告警',others.length+(others.length===1?' open alert':' open alerts')+' outside this view');
    const markup=first?`${I('bell',17)}<span>${summary} · ${esc(rowArea(first))} / ${esc(rowPoint(first))}</span>
      ${btn('outside',t('查看告警','View alert'),'right','text-btn','data-key="'+first.key+'"')}`:'';
    slot.hidden=!first;
    if(slot.dataset.cache!==markup){slot.innerHTML=markup;slot.dataset.cache=markup;}
    // A review is transient. Link once per hidden live feed, never through the incident ledger.
    const reviews=$('#other-reviews'),hidden=allNodes().filter(outsideReview);
    const label=(realTime()?'':t('实时监测 · ','Live · '))+t('疑似跌倒 · 研判中','Possible fall · In review');
    const links=hidden.map(({p,token})=>{
      const name=esc(areaName(p))+' / '+esc(p.name);
      return `<button data-mon="outside-review" data-id="${p.id}" data-token="${token}" title="${name}">
        <span>${name}</span><strong>${t('查看画面','View feed')}${I('right',14)}</strong></button>`;
    }).join('');
    const content=links?`<div class="review-caption">${I('clock',16)}${label}</div><div class="review-links">${links}</div>`:'';
    reviews.hidden=!content;
    if(reviews.dataset.cache!==content){reviews.innerHTML=content;reviews.dataset.cache=content;}
  }
  function note() {
    const notices=[];
    if(!haveStorage)notices.push(t('浏览器存储受限，请导出备份。','Browser storage unavailable. Export a backup.'));
    if(!realTime()&&cameraCount())notices.push(t('实时监测仍在运行。','Live monitoring is still active.'));
    if(!sample&&getServer()?.camera_problem)notices.push(t('网络摄像头配置或解码组件异常，请检查服务端。','Check the camera catalog and decoder.'));
    if(!sample&&offline())notices.push(t('分析服务未连接。','Analysis service disconnected.'));
    if(!sample&&hasJob())notices.push(t('录像分析正在使用推理设备，请在任务结束后接入。','Finish the offline job before starting monitoring.'));
    if(!sample&&getServer()&&!getServer().ready)notices.push(t('服务器模型或设备尚未就绪。','The inference service is not ready.'));
    const block=$('#signal-note');
    block.hidden=!notices.length;
    block.innerHTML=notices.length?`<span>${I('alert',15)}${notices.join(' ')}</span>${btn('refresh',t('刷新','Refresh'),'refresh','text-btn')}`:'';
  }
  function drawGrid(){
    const list=selectedRows();
    const grid=$('#picture-wall');
    grid.classList.toggle('one',list.length===1);
    grid.classList.toggle('empty',!list.length);
    for(const st of allNodes()){
      st.tile.hidden=!list.includes(st);
      if(!st.tile.hidden){renderTile(st);feedWarnings(st);}
    }
    grid.querySelector('.no-feeds')?.remove();
    if(!list.length) {
      const hasArea=selectedArea!=='all';
      const heading=fileMode?t('尚未添加录像测试点','No test sources'):hasArea?t('本区尚未接入摄像头','No cameras in this area'):t('接入第一台摄像头','Connect your first camera');
      const desc=fileMode?t('在此按播放进度采样，测试结果单独保存。','Recorded input is sampled during playback and logged separately.'):
        t('选择区域，连接本机或网络摄像头。启动后可同时查看各房间画面，按区域核实跌倒告警。','Choose an area and connect a local or network camera. Start monitoring to see live rooms and review alerts by area.');
      grid.insertAdjacentHTML('beforeend',`<div class="no-feeds surface">
        ${I(fileMode?'film':'video',34)}<h2>${heading}</h2><p>${desc}</p>
        <div class="buttons">${btn('add',addLabel(),'plus','btn primary')}</div>
        ${fileMode?'':`<span class="setup-note">${t('仅在启动后采集画面。刷新或离开页面会中断监测。','Capture starts on request. Refreshing or leaving this page interrupts monitoring.')}</span>`}</div>`);
    }
  }
  function queueHTML() {
    const matches=waiting();
    const records=currentCandidates().sort((a,b)=>(b.ev.phase==='pending')-(a.ev.phase==='pending')||b.st.runAt-a.st.runAt||b.ev.startTime-a.ev.startTime);
    const rows=queueTab==='alerts'?matches:records;
    const list=rows.slice(0,100).map(item=>{
      if(queueTab==='alerts') {
        return `<button class="queue-item alert-row" data-mon="inspect" data-key="${item.key}">
          <div><strong>${esc(rowArea(item))} · ${esc(rowPoint(item))}</strong>${eventTag(item.state)}</div>
          <div><span>${t('轨迹 ','Track ')}${esc(item.event.track||'—')} · ${fmtIndex(item.event.startFrame)}</span>
            <span>${stamp(item.at)} ${I('right',14)}</span></div>
          ${item.event.possibleDuplicateOf?`<small class="maybe">${t('可能重复，请核实','Possible duplicate. Verify.')}</small>`:''}
         </button>`;
      }
      const {st,ev}=item;
      if(ev.alert){const row=incidents.find(x=>x.pointId===st.p.id&&x.sessionId===st.sessionId&&x.event.id===ev.id);if(row)return `<button class="queue-item" data-mon="inspect" data-key="${row.key}"><div><strong>${esc(rowArea(row))} · ${esc(rowPoint(row))}</strong>${eventTag(row.state)}</div><div><span>${t('轨迹 ','Track ')}${esc(ev.track||'—')} · ${fmtIndex(ev.startFrame)}</span><span>${fmtTime(ev.startTime)} ${I('right',14)}</span></div></button>`;}
      const phase=ev.phase==='pending'&&!active(st.status)?t('未完成','Incomplete'):qualityLabel(ev.phase);
      return `<button class="queue-item" data-mon="event" data-id="${st.p.id}" data-index="${st.events.indexOf(ev)}">
       <div><strong>${esc(areaName(st.p))} · ${esc(st.p.name)}</strong><span class="incident-status ${['pending','uncertain','error'].includes(ev.phase)?'acknowledged':'closed'}">${phase}</span></div>
       <div><span>${t('轨迹 ','Track ')}${esc(ev.track||'—')} · ${fmtIndex(ev.startFrame)}</span><span>${fmtTime(ev.startTime)} ${I('right',14)}</span></div>
      </button>`;
    }).join('');
    const emptyTitle=queueTab==='alerts'?t('暂无待处置告警','No open alerts'):t('暂无研判记录','No decisions yet');
    const emptyHint=queueTab==='alerts'?t('告警出现后，可在这里核实并记录处置。','Review alerts and record follow-up here.'):
      t('触发后显示候选片段与语义研判结果。','Candidate windows and review results appear here.');
    return `<div class="queue-head">
      <h2>${sample?t('样例事件','Sample events'):t('监测事件','Events')}</h2>
      ${btn('records',t('查看记录','History'),'right','text-btn')}
     </div>
     <div class="queue-tabs">
       ${btn('alerts',t('待处置','Alerts')+'<b>'+matches.length+'</b>','','','aria-pressed="'+(queueTab==='alerts')+'"')}
       ${btn('candidates',t('候选研判','Candidates')+'<b>'+records.length+'</b>','','','aria-pressed="'+(queueTab==='candidates')+'"')}
     </div>
     ${list?`<div class="queue-list">${list}</div>`:`<div class="empty-queue">${I(queueTab==='alerts'?'bell':'clock',27)}<h3>${emptyTitle}</h3><p>${emptyHint}</p></div>`}
     <div class="queue-foot">${sample?t('回放使用脱敏录像和存档研判，不运行模型。','Masked footage and archived decisions. No inference.'):
       fileMode?t('按播放进度采样。记录仅用于录像测试。','Sampled during playback for testing only.'):
       t('疑似跌倒先显示研判状态，判为跌倒后进入待处置。跟踪耗时或帧往返时间不含后续语义研判。','Possible falls appear during review. Fall decisions enter the open queue. Tracking and frame round trips exclude subsequent semantic review.')}</div>`;
  }
  function entryRow(row){
    const point=esc(rowPoint(row)),area=esc(rowArea(row)),time=fmtDate(row.at),second=stamp(row.at);
    const marker=row.restored?`<small>${t('已导入','Imported')}</small>`:'';
    return `<div class="ledger-line">
      <div><time title="${esc(second)}">${esc(time)}</time>${marker}</div>
      <div><b>${area}</b><span>${point}</span></div>
      <div>${sourceTag(row.source)}</div>
      <div>${t('轨迹 ','Track ')}${esc(row.event.track||'—')}<span> · ${fmtIndex(row.event.startFrame)}</span></div>
      <div>${eventTag(row.state)}</div>
      <div>${btn('inspect',unhandled(row)?t('核实处置','Review'):t('查看详情','Details'),'right','text-btn','data-key="'+row.key+'"')}</div>
    </div>`;
  }
  function rowsHTML(list,empty) {
    return list.length?`<div class="surface ledger-table">
      <div class="ledger-line column-head"><div>${t('记录时间','Logged at')}</div><div>${t('区域与监测点','Area and source')}</div><div>${t('来源','Source')}</div>
      <div>${t('触发位置','Trigger')}</div><div>${t('处置状态','Status')}</div><div>${t('操作','Action')}</div></div>
      ${list.map(entryRow).join('')}</div>`:`<div class="empty-row">${I('archive',19)}<span>${empty}</span></div>`;
  }
  function recentHTML(){
    const list=scopeIncidents().slice(0,4);
    return `<div class="module-title"><h2>${sample?t('样例告警记录','Sample alert history'):t('最近告警','Recent alerts')}</h2>
      ${btn('records',t('全部记录','All alerts'),'right','text-btn')}</div>
      ${rowsHTML(list,sample?t('样例告警与实际监测记录分开保存。','Sample alerts are separate from monitoring records.'):t('当前区域暂无告警记录。','No recorded alerts in this area.'))}`;
  }
  function areaOptions() {
    const groups=new Map();
    const accepts=source=>recordsSource==='all'||(recordsSource==='actual'?isLive(source):source===recordsSource);
    for(const row of incidents)if(accepts(row.source)&&!groups.has(row.areaId))groups.set(row.areaId,rowArea(row));
    if(recordsSource!=='sample')for(const area of config.areas)groups.set(area.id,area.name);
    if(accepts('sample'))for(const p of sampleRows())groups.set(p.area,p.zone);
    if(!groups.has(recordsArea))recordsArea='all';
    return [[ 'all',t('全部区域','All areas') ],...groups.entries()];
  }
  function filtered() {
    const q=recordsQuery.toLocaleLowerCase().trim();
    return incidents.filter(row=>{
      if(recordsSource==='actual'&&!isLive(row.source)||!['actual','all'].includes(recordsSource)&&row.source!==recordsSource)return false;
      if(recordsFilter==='active'&&!unhandled(row)||!['all','active'].includes(recordsFilter)&&row.state!==recordsFilter)return false;
      if(recordsArea!=='all'&&row.areaId!==recordsArea)return false;
      return !q||[rowArea(row),rowPoint(row),row.event.track,row.event.id,row.sessionId,...row.actions.map(a=>a.note)].some(v=>v.toLocaleLowerCase().includes(q));
    });
  }
  function select(id,list,value,label) {
    return `<select id="${id}" aria-label="${label}">${list.map(([k,v])=>`<option value="${esc(k)}" ${value===k?'selected':''}>${esc(v)}</option>`).join('')}</select>`;
  }
  function drawLedger(){
    const sourceOpts=[['actual',t('实时监测','Live cameras')],...knownSources.map(k=>[k,modeLabel(k)]),['all',t('全部来源','All sources')]];
    const filterOpts=[['all',t('全部状态','All statuses')],['active',t('待处置','Open')],...states.map(k=>[k,eventState(k)])];
    $('#incident-log').innerHTML=`<div class="page-heading"><div><h1>${t('告警记录','Alert history')}</h1>
     <p>${t('按区域核查告警与处置过程。记录时间按本机时区显示。','Review alerts by room and status. Times use the browser time zone.')}</p></div>
     <div class="buttons">${btn('save-log',t('导出筛选结果','Export filtered'),'download','btn primary')}</div></div>
     <div class="ledger-filter">
       ${select('src-select',sourceOpts,recordsSource,t('来源','Source'))}
       ${select('zone-select',areaOptions(),recordsArea,t('区域','Area'))}
       ${select('state-select',filterOpts,recordsFilter,t('处置状态','Status'))}
       <label class="search">${I('search',16)}<input id="alert-query" maxlength="120" type="search" value="${esc(recordsQuery)}" aria-label="${t('搜索告警','Search alerts')}" placeholder="${t('搜索房间、轨迹或处置说明','Search rooms, tracks or notes')}"></label>
     </div>
     <div id="filtered-logs"></div>`;
    drawFiltered();
  }
  function drawFiltered(){
    const list=filtered(),perPage=15;
    const pages=Math.max(1,Math.ceil(list.length/perPage));
    recordPage=Math.min(pages-1,Math.max(0,recordPage));
    const selected=list.slice(recordPage*perPage,(recordPage+1)*perPage);
    $('#filtered-logs').innerHTML=rowsHTML(selected,t('未找到相应告警。','No matching alerts.'))+
      `<div class="ledger-pagination"><span>${t('共 '+list.length+' 条告警',list.length+' alerts')}</span>
      ${pages>1?`<div>${ctrl('prev-page',t('上一页','Previous'),'back',recordPage===0?'disabled':'')}${recordPage+1} / ${pages}${ctrl('next-page',t('下一页','Next'),'arrow',recordPage===pages-1?'disabled':'')}</div>`:''}</div>`;
    $('#incident-log [data-mon="save-log"]').disabled=!list.length;
  }
  function feedWarnings(st){
    const row=incidents.find(x=>x.source===st.p.source&&x.pointId===st.p.id&&unhandled(x));
    st.tile.dataset.hasAlert=String(!!row);
    st.tile.classList.toggle('active-error',['error','disconnected'].includes(st.status));
    const spot=st.tile.querySelector('.point-tools');
    const old=spot.querySelector('.feed-warning');
    if(old&&old.dataset.key===row?.key)return;
    old?.remove();
    if(row)spot.insertAdjacentHTML('afterbegin',`<button class="feed-warning" data-mon="inspect" data-key="${row.key}" title="${eventState(row.state)}" aria-label="${eventState(row.state)}">${I('bell',14)}${eventState(row.state)}</button>`);
  }
  function updateFeeds() {
    if(schedule)return;
    schedule=setTimeout(()=>{
      schedule=0;headerTags();
      if(page==='ledger'){drawFiltered();return;}
      if(page!=='monitor')return;
      otherAlerts();selectedRows().forEach(feedWarnings);
      $('.stats-line').innerHTML=statsHTML();
      $('.stream-actions').innerHTML=controlsHTML();
      const markup=queueHTML();
      if($('#activity').dataset.cache!==markup){
        const scroll=$('.queue-list')?.scrollTop||0;
        $('#activity').innerHTML=markup;
        $('#activity').dataset.cache=markup;
        if($('.queue-list'))$('.queue-list').scrollTop=scroll;
      }
      $('#recent-actions').innerHTML=recentHTML();
    },24);
  }
  function redraw(){
    pool();
    if(!scoped().some(x=>x.p.id===focus))focus='';
    wallHeader();drawGrid();
    const markup=queueHTML();
    $('#activity').innerHTML=markup;
    $('#activity').dataset.cache=markup;
    $('#recent-actions').innerHTML=recentHTML();
    headerTags();
    if(page==='ledger')drawLedger();
  }
  function render(next){
    page=next;
    root.hidden=!['monitor','ledger'].includes(page);
    $('#monitor-wall').hidden=page!=='monitor';
    $('#incident-log').hidden=page!=='ledger';
    if(!root.hidden)redraw();
  }
  function refresh(){
    if(!offline()){
      sampleAvailable=availableSamples();

      if(!sampleAvailable&&!anySample()&&!scopeIncidents().length&&sample){sample=false;selectedArea='all';}
    }
    if(page==='monitor')redraw();
    headerTags();
  }

  function logIncidents(st) {
    for(const ev of st.events){
      if(ev.alert!==true||!ev.id)continue;
      if(st.seen.has(ev.id)){
        const existing=incidents.find(x=>x.pointId===st.p.id&&x.sessionId===st.sessionId&&x.event.id===ev.id);
        if(existing&&ev.possibleDuplicateOf&&!existing.event.possibleDuplicateOf){
          existing.event=ev;saveIncident(existing);
        }
        continue;
      }
      st.seen.add(ev.id);
      const row={key:uid(),at:Date.now(),areaId:st.p.area,pointId:st.p.id,source:st.p.source,
        areaName:areaName(st.p),pointName:st.p.name,sessionId:st.sessionId,event:ev,state:'open',actions:[],restored:false};
      incidents.unshift(row);saveIncident(row);
      const label=(st.p.source==='sample'?t('样例告警','Sample alert'):st.p.source==='file'?t('录像测试告警','Test alert'):t('跌倒告警','Fall alert'))+' · '+areaName(st.p)+' / '+st.p.name;
      announce(label);
      if(isLive(st.p.source)||matchesMode(st.p.source)){
        pinnedQueue=false;
        if(page==='monitor'&&inScope(st.p))queueTab='alerts';
        // On the wall the persistent red action already identifies the source. A second
        // toast over the lower edge can obscure the current camera's review status.
        else if(page!=='monitor'||!isLive(st.p.source))toast(label,true);
      }
    }
  }
  function dataUpdate(st,data) {
    const prev=st.status, prevEvents=st.events, wasStale=st.stale;
    if(data.sessionId)st.sessionId=idText(data.sessionId);
    if(data.status)st.status=data.status;
    if(data.message)st.error=clean(data.message,360);
    if(Array.isArray(data.tracks))st.tracks=data.tracks;
    let changed=false;
    if(Array.isArray(data.events)){
      let events=data.events.map(readEvent);
      if(isLive(st.p.source)&&events.length>1){
        // One row per event in this feed. A repeated pending item cannot override a decision.
        const unique=new Map();
        for(const ev of events){
          const prior=unique.get(ev.id);
          if(!prior||ev.alert||!prior.alert&&(prior.phase==='pending'||ev.phase!=='pending'))unique.set(ev.id,ev);
        }
        events=[...unique.values()];
      }
      changed=prevEvents.length!==events.length||events.some((x,i)=>x.id!==prevEvents[i].id||
        x.phase!==prevEvents[i].phase||x.alert!==prevEvents[i].alert||x.possibleDuplicateOf!==prevEvents[i].possibleDuplicateOf);
      st.events=events;
      if(isLive(st.p.source)){
        // This browser clock measures notification-to-notification wait only.
        const now=performance.now();
        for(const ev of st.events){
          const mark=st.noticed.get(ev.id);
          if(ev.phase==='pending'&&!mark)st.noticed.set(ev.id,{start:now});
          if(ev.alert&&mark){
            mark.end??=now;
            ev.receiptWaitMs=Math.round(mark.end-mark.start);
          }
        }
        const known=new Set(st.events.map(e=>e.id));
        for(const id of st.noticed.keys())if(!known.has(id))st.noticed.delete(id);
      }
      if(changed)logIncidents(st);
    }
    for(const k of ['frameId','sourceTime','width','height','processed','fps','lagMs','dropped','reviewQueue','ageMs','inputAgeMs']){
      if(k in data)st.stats[k]=positive(data[k]);
    }
    if(isLive(st.p.source)){
      clearTimeout(st.freezeTimer);
      const wait=1500-(st.stats.inputAgeMs||0);
      st.stale=st.status==='running'&&wait<=0;
      if(st.status==='running'&&!st.stale){
        st.freezeTimer=setTimeout(()=>{
          if(st.status!=='running')return;
          st.stale=true;draw(st);updateStats(st);
          if(st.events.some(ev=>ev.phase==='pending'))updateFeeds();
        },wait);
      }
    }
    if((changed||wasStale!==st.stale)&&!pinnedQueue&&!waiting().length&&pendingCount())queueTab='candidates';
    if(prev!==st.status){
      if(st.status==='running'&&st.p.source==='camera'){
        const track=st.video.srcObject?.getVideoTracks()[0];
        if(track)st.device=track.getSettings()?.deviceId||st.device;
      }
      if(st.p.source!=='sample'&&['ended','error','disconnected'].includes(st.status))refreshStatus();
      renderTile(st);
    }else{
      updateStats(st);draw(st);
    }
    if(changed||prev!==st.status||wasStale!==st.stale)updateFeeds();
  }
  async function start(st) {
    if(!st||active(st.status))return;
    const p=st.p,s=getServer();
    if(p.source!=='sample'){
      if(!s?.ready){toast(t('推理服务未就绪，请检查运行环境。','Check the inference environment before connecting.'),true);refreshStatus();return;}
      if(hasJob()||(s.busy&&!s.streams&&!liveCount())){toast(t('当前设备正在处理其他任务，请稍后重试。','Another task is using the inference service.'),true);return;}
      if(Math.max(liveCount(),s.streams||0)>=(s.stream_limit||4)){
        toast(t('当前已达到监测路数上限。','No monitoring slots are available.'),true);refreshStatus();return;
      }
      if(p.source==='rtsp'&&(s.camera_problem||!cameraList().some(c=>c.id===p.cameraKey))){
        toast(t('请在服务端配置此摄像头，再更新连接。','Configure the camera on the server, then update this connection.'),true);
        editPoint(p.id);return;
      }
      if(p.source==='file'&&!st.file){pickFile(st);return;}
      if(p.source==='camera'){
        const cameras=allNodes().filter(x=>x!==st&&x.p.source==='camera'&&active(x.status));
        if(cameras.some(x=>!st.device||x.device===st.device)){
          toast(t('请在监测点设置中选择未被使用的摄像头。','Select a different camera in source settings.'),true);editPoint(st.p.id);return;
        }
      }
    }else if(!sampleAvailable)return;
    st.agent=null;
    const token=++st.token;
    st.status='starting'; st.error='';st.stale=false;clearTimeout(st.freezeTimer);st.events=[];st.seen.clear();st.noticed.clear();
    st.runAt=Date.now();st.sessionId='';st.stats={};st.tracks=[];st.paths.clear();
    renderTile(st);updateFeeds();
    const fail=reason=>{
      if(token!==st.token)return;
      st.error=clean(reason,360)||t('接入中断，请检查服务。','Connection failed. Check the service.');
      st.status='disconnected';st.tracks=[];renderTile(st);updateFeeds();
    };
    try {
      const {createMonitor,createNetworkMonitor}=await import('./stream.js');
      if(token!==st.token||st.status!=='starting')return;
      st.agent=(p.source==='rtsp'?createNetworkMonitor:createMonitor)({
        image:st.tile.querySelector('.network-view'),
        video:st.video,onFrames:(session,event,photos)=>{
          if(token===st.token)rememberPhotos(session,event,photos);
        },onUpdate:data=>{if(token===st.token)dataUpdate(st,data);},onError:fail
      });
      await st.agent.start({source:p.source,cameraKey:p.cameraKey,file:st.file,deviceId:st.device,sampleId:p.sampleId,pointId:p.id});
    }catch(e){if(st.status!=='disconnected')fail(e.message);}
  }
  async function stop(st) {
    if(!st||!active(st.status)||st.status==='stopping')return;
    const agent=st.agent;
    st.status='stopping';renderTile(st);updateFeeds();
    try{if(agent)await agent.stop();}
    catch(e){st.error=clean(e.message,240);}
    if(st.agent!==agent)return;
    st.agent=null;st.token++;
    clearTimeout(st.freezeTimer);st.stale=false;st.status=st.error?'disconnected':'stopped';st.tracks=[];
    st.video.pause();st.video.srcObject=null;st.video.removeAttribute('src');
    if(st.p.source==='sample')st.video.poster='/api/samples/'+st.p.sampleId+'/poster';
    st.video.load();renderTile(st);updateFeeds();if(st.p.source!=='sample')refreshStatus();
  }
  async function pauseOrResume(st,resume) {
    if(!st?.agent||st.p.source==='camera')return;
    try{
      if(resume&&st.status==='paused')await st.agent.resume();
      if(!resume&&st.status==='running')st.agent.pause();
    }catch{
      toast(t('媒体无法继续，请停止后重新连接。','Playback could not resume. Stop and reconnect.'),true);
    }
  }
  function pickFile(st) {
    if(!st||active(st.status))return;
    opening=st.p.id;$('#mon-file').value='';$('#mon-file').click();
  }
  function useFile(st,file) {
    if(!file||!st||active(st.status))return;
    if(!file.size||!/\.(mp4|webm|mov|m4v|mkv|avi)$/i.test(file.name)){
      toast(t('请选取可播放的录像文件。','Choose a playable recording.'),true);return;
    }
    st.file=file;
    start(st);
  }
  function switchMode(demo,recorded=false){
    if(demo&&!sampleAvailable&&!anySample())return;
    sample=demo;fileMode=recorded;selectedArea='all';focus='';queueTab='alerts';pinnedQueue=false;redraw();
  }
  function focusPoint(id) {
    const st=points.get(id);
    if(!st)return;
    if(!inScope(st.p)){
      sample=st.p.source==='sample';fileMode=st.p.source==='file';selectedArea='all';
    }
    focus=focus===id?'':id;
    if(page!=='monitor')navigate('monitor');else redraw();
  }
  function selectRows() {
    recordsSource=sample?'sample':fileMode?'file':'actual';recordsArea=selectedArea;recordsQuery='';recordPage=0;recordsFilter='all';
    navigate('ledger');
  }
  function download(name,value) {
    const link=document.createElement('a');
    const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json;charset=utf-8'}));
    link.download='FallGuard-'+name+'-'+new Date().toISOString().slice(0,19).replace(/:/g,'-')+'.json';
    link.href=url;document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  const logExport=rows=>({format:'fallguard-incidents-v1',exportedAt:new Date().toISOString(),incidents:rows});
  function exportBackup() {
    download('monitor',{format:FILE,exportedAt:new Date().toISOString(),config,incidents});
  }
  async function restoreBackup(file) {
    if(!file)return;
    if(liveCount()||anySample()){toast(t('请先停止所有监测和回放。','Stop monitoring and playback first.'),true);return;}
    let restored,rows;
    try {
      if(file.size>20*1024*1024)throw Error();
      const data=JSON.parse(await file.text());
      if(data.format!==FILE||!Array.isArray(data.incidents))throw Error();
      restored=validateConfig(data.config);
      rows=data.incidents.map(raw=>({...readIncident(raw),restored:true}));
    }catch{
      toast(t('备份文件格式无效，请选择监测配置备份。','Choose a valid monitoring backup.'),true);return;
    }
    const extra=rows.filter(row=>!incidents.some(r=>r.key===row.key));
    const changes=restored.points.length;
    if(!await confirmModal(t('恢复监测配置？','Restore monitoring setup?'),
      t('将用备份中的 '+restored.areas.length+' 个区域和 '+changes+' 个监测点替换当前配置，并追加 '+extra.length+' 条记录。已有告警不被覆盖。','Replace the setup with '+restored.areas.length+' areas and '+changes+' sources, and add '+extra.length+' records. Existing alerts are preserved.'),
      t('确认恢复','Restore'),true))return;
    for(const st of allNodes()){st.tile.remove();st.file=null;st.device='';}
    points.clear();
    config=restored;saveConfig();
    const known=new Set(incidents.map(r=>r.key));
    for(const row of extra)if(!known.has(row.key)){known.add(row.key);incidents.push(row);saveIncident(row);}
    incidents.sort((a,b)=>b.at-a.at);
    switchMode(false);
    toast(t('配置已恢复。请手动重新接入各监测点。','Setup restored. Reconnect each source manually.'));
  }
  function validation(msg){
    const node=$('#mon-dialog-warning');if(node){node.textContent=msg;node.hidden=false;}
  }
  const warning='<p id="mon-dialog-warning" hidden role="alert"></p>';
  function manage(){
    const areas=config.areas.map(a=>{
      const all=config.points.filter(p=>p.area===a.id),list=all.filter(p=>matchesMode(p.source));
      return `<div class="area-item">
        <div class="area-name"><b>${esc(a.name)}</b><span>${t(list.length+' 个监测点',list.length+' sources')}</span>
          ${ctrl('rename',t('修改区域名称','Rename area'),'pencil','data-id="'+a.id+'"')}
          ${ctrl('remove-area',all.length?t('请先移动或移除监测点','Move or remove sources first'):t('移除空区域','Remove empty area'),'trash','data-id="'+a.id+'" '+(all.length?'disabled':''))}
        </div>
        ${list.map(p=>{
          const live=active(points.get(p.id)?.status);
          return `<div class="area-point">
            <span>${I(p.source==='file'?'film':'video',16)}${esc(p.name)}</span>
            ${live?btn('stop',t('停止','Stop'),'stop','text-btn','data-id="'+p.id+'"'):
              btn('edit',t('编辑','Edit'),'pencil','text-btn','data-id="'+p.id+'"')}
           </div>`;
        }).join('')}
        ${btn('add',addLabel(),'plus','text-btn','data-area="'+a.id+'"')}
      </div>`;
    }).join('');
    openModal(t('区域管理','Manage areas'),`<div class="zone-block">
       <div class="buttons">${btn('new-area',t('添加区域','New area'),'plus','btn compact primary')}
       ${btn('backup',t('导出备份','Backup'),'download','btn compact')}
       ${btn('restore',t('恢复备份','Restore'),'import','btn compact')}</div>
       <p class="micro">${t('备份包含监测点配置、告警与处置记录，不包含录像、图片和摄像头权限。','Backups include sources, alerts and actions. Media and camera permissions are excluded.')}</p>
       ${areas||`<div class="zone-empty">${t('尚未配置区域。可为房间、走廊等位置分别添加监测点。','Create areas for rooms, hallways and other locations.')}</div>`}
      </div>`,'monitor-dialog');
  }
  function editArea(id) {
    const existing=config.areas.find(a=>a.id===id);
    openModal(existing?t('修改区域名称','Rename area'):t('添加区域','New area'),`<form id="area-form" data-id="${id||''}">
      <label class="mon-field">${t('区域名称','Area name')}<input maxlength="40" required name="area" value="${esc(existing?.name)}" placeholder="${t('如一楼走廊','e.g. First floor')}"></label>
      ${warning}<div class="buttons end">${btn('manage',t('返回','Back'),'','btn','type="button"')}
      <button class="btn primary" type="submit">${t('保存','Save')}</button></div></form>`,'small');
    $('#area-form input').focus();
  }
  function submitArea(form) {
    const name=clean(form.elements.area.value,40),id=form.dataset.id;
    if(!name||config.areas.some(a=>a.id!==id&&a.name===name))return validation(t('请填写未使用的区域名称。','Enter a unique area name.'));
    const existing=config.areas.find(a=>a.id===id);
    if(existing)existing.name=name;
    else config.areas.push({id:uid(),name});
    saveConfig();switchMode(false,fileMode);manage();
  }
  async function removeArea(id) {
    const area=config.areas.find(a=>a.id===id);
    if(!area||config.points.some(p=>p.area===id))return;
    if(!await confirmModal(t('移除空区域？','Remove empty area?'),area.name,t('移除','Remove'),true))return;
    config.areas=config.areas.filter(a=>a.id!==id);saveConfig();if(selectedArea===id)selectedArea='all';
    redraw();manage();
  }
  async function listDevices(current) {
    const menu=$('#camera-select');
    if(!menu||!navigator.mediaDevices?.enumerateDevices)return;
    try{
      const devices=await navigator.mediaDevices.enumerateDevices();
      if(menu!==$('#camera-select'))return;
      let n=0;
      for(const d of devices.filter(d=>d.kind==='videoinput'&&d.deviceId)){
        n++;
        menu.add(new Option(d.label||t('摄像头 '+n,'Camera '+n),d.deviceId));
      }
      if(current&&Array.from(menu.options).some(o=>o.value===current))menu.value=current;
    }catch{/* Device selection may be unavailable until permission is granted. */}
  }
  function editPoint(id,areaId) {
    const st=points.get(id);
    if(st&&active(st.status))return;
    const p=st?.p;
    const initArea=p?.area||areaId||(config.areas.some(a=>a.id===selectedArea)?selectedArea:config.areas[0]?.id)||'new';
    const options=[...config.areas.map(a=>[a.id,a.name]),['new',t('+ 新建区域','+ New area')]];
    openModal(p?t('编辑监测点','Edit source'):addLabel(),`<form id="source-form" data-id="${id||''}">
      <label class="mon-field">${t('所属区域','Area')}${select('edit-zone',options,initArea,t('所属区域','Area'))}</label>
      <label class="mon-field" id="new-zone-row">${t('区域名称','Area name')}<input name="zone" maxlength="40" placeholder="${t('如一楼客厅','e.g. Living room')}"></label>
      <label class="mon-field">${t('监测点名称','Source name')}<input required maxlength="40" name="point" value="${esc(p?.name)}" placeholder="${t('如东侧机位','e.g. East camera')}"></label>
      <fieldset class="mon-field" ${fileMode?'hidden':''}><legend>${t('接入方式','Input')}</legend><div class="mon-method">
       ${(fileMode?['file']:['camera','rtsp']).map(k=>`<label><input type="radio" name="method" value="${k}" ${(p?.source||(fileMode?'file':'camera'))===k?'checked':''}>${modeLabel(k)}</label>`).join('')}
      </div></fieldset>
      <label class="mon-field" id="camera-row">${t('当前浏览器的摄像头','Browser camera')}
        <select id="camera-select"><option value="">${t('默认摄像头','Default camera')}</option></select></label>
      <label class="mon-field" id="network-row" hidden>${t('服务端设备','Server device')}
        ${select('network-select',[[ '',t('请选择设备','Select camera') ],...cameraList().map(c=>[c.id,c.label])],p?.cameraKey||'',t('服务端设备','Server device'))}</label>
      <p id="source-hint" class="micro"></p>${warning}
      <div class="buttons end">${p?btn('remove-point',t('移除','Remove'),'trash','text-btn remove-source','type="button" data-id="'+p.id+'"'):''}
       ${btn('close-form',t('取消','Cancel'),'','btn','type="button"')}
       ${fileMode?'':`<button class="btn" type="submit" value="save">${t('仅保存','Save only')}</button>`}
       <button class="btn primary" type="submit" value="start">${fileMode?t('选择录像','Select video'):t('保存并开始监测','Save and start')}</button>
      </div>
    </form>`,'monitor-dialog');
    sourceFields();if(!fileMode)listDevices(st?.device);
    $(initArea==='new'?'#source-form [name=zone]':'#source-form [name=point]').focus();
  }
  function sourceFields() {
    const form=$('#source-form');if(!form)return;
    const newArea=$('#edit-zone').value==='new',camera=form.elements.method.value==='camera';
    $('#new-zone-row').hidden=!newArea;
    form.elements.zone.required=newArea;
    const net=form.elements.method.value==='rtsp';
    const unavailable=net&&(!cameraList().length||!!getServer()?.camera_problem);
    $('#camera-row').hidden=!camera;$('#network-row').hidden=!net||unavailable;
    $('#network-select').required=net&&!unavailable;
    form.querySelectorAll('[type=submit]').forEach(b=>b.disabled=unavailable);
    $('#source-hint').textContent=camera?t('启动时浏览器会请求授权。采样画面发往当前服务器，停止后释放设备。','Allow access to start. Sampled frames go to the current server. Stopping releases the camera.'):
      !net?t('仅用于录像测试。','Recorded input for testing only.'):
      unavailable?t('服务端尚无可用设备。请先配置私有摄像头清单 artifacts/private/cameras.json 并重启服务。','No cameras available. Configure artifacts/private/cameras.json on the server and restart.'):
        t('服务器直接接收 RTSP 视频流。切换区域时，各路监测持续运行。','The server receives RTSP directly. Switching areas keeps all cameras running.');
  }
  function submitPoint(form,run) {
    const p=config.points.find(x=>x.id===form.dataset.id);
    let area=$('#edit-zone').value;
    const name=clean(form.elements.point.value,40),source=form.elements.method.value, zone=clean(form.elements.zone.value,40);
    const camera=source==='camera'?$('#camera-select').value:'',key=$('#network-select').value;
    if(source==='rtsp'){
      if(!cameraList().some(c=>c.id===key)||!cameraId(key))return validation(t('请选择可用设备。','Select an available device.'));
      if(config.points.some(x=>x.cameraKey===key&&x.id!==p?.id))return validation(t('该设备已分配给其他监测点。','Camera assigned to another source.'));
    }
    if(!name)return validation(t('请填写监测点名称。','Enter a source name.'));
    if(area==='new'){
      if(!zone||config.areas.some(x=>x.name===zone))return validation(t('请填写未使用的区域名称。','Enter a unique area name.'));
      area=uid();config.areas.push({id:area,name:zone});
    }
    if(config.points.some(x=>x.area===area&&x.id!==p?.id&&x.name===name))return validation(t('此区域已有同名监测点。','That source name is already in use in this area.'));
    const id=p?.id||uid();
    if(p){
      const st=points.get(id);
      if(active(st.status))return;
      if(p.source!==source||st.device!==camera||source==='rtsp'&&p.cameraKey!==key){
        st.video.pause();st.video.srcObject=null;st.video.removeAttribute('src');st.video.load();
        st.file=null;st.events=[];st.stats={};st.status='idle';st.error='';st.tracks=[];
      }
      Object.assign(p,{name,area,source});delete p.cameraKey;
    }else config.points.push({id,name,area,source});
    if(source==='rtsp')config.points.find(x=>x.id===id).cameraKey=key;
    saveConfig();closeModal();
    if(selectedArea!=='all')selectedArea=area;
    focus='';redraw();
    const saved=points.get(id);saved.device=camera;
    saved.tile.scrollIntoView({block:'nearest'});
    if(run)start(saved);
    else toast(t('已保存。点击“开始监测”接入摄像头。','Saved. Start monitoring to connect the camera.'));
  }
  async function removePoint(id) {
    const st=points.get(id);if(!st||active(st.status)||st.p.source==='sample')return;
    if(!await confirmModal(t('移除监测点？','Remove source?'),t('保留该点已有的告警和处置记录。','Existing alerts and dispositions will remain available.'),t('移除','Remove'),true))return;
    config.points=config.points.filter(p=>p.id!==id);saveConfig();redraw();manage();
  }

  // Frame previews remain in this document's memory. Nothing from this map is serialized.
  const shots=new Map();
  let bytes=0;
  function prunePhotos(){
    for(const [k,v] of shots){
      if(v.until>Date.now()&&shots.size<=32&&bytes<=24*1024*1024)break;
      bytes-=v.bytes;shots.delete(k);
    }
  }
  function rememberPhotos(session,event,photos){
    const key=session+'/'+event;if(shots.has(key))return;
    const count=photos.reduce((n,x)=>n+x.jpeg.size,0);
    shots.set(key,{photos,bytes:count,until:Date.now()+15*60*1000});bytes+=count;
    prunePhotos();
  }
  setInterval(prunePhotos,30000);
  window.addEventListener('pagehide',()=>{shots.clear();bytes=0;releasePhoto();});
  let currentURL='';
  function releasePhoto(){
    if(currentURL)URL.revokeObjectURL(currentURL);
    currentURL='';
  }
  function mountPhotos(event,session){
    const holder=$('dialog[open] .monitor-photos');if(!holder)return;
    const labels={scene_before:t('前场景','Context before'),before:t('前帧','Before'),during:t('中帧','During'),
      after:t('后帧','After'),scene_after:t('后场景','Context after')};
    const panel=holder.querySelector('figure'),keys=holder.querySelector('.photo-keys');
    function show(i){
      releasePhoto();prunePhotos();
      const item=shots.get(session+'/'+event.id)?.photos[i];
      if(!item){keys.replaceChildren();panel.textContent=t('画面缓存已过期。','Frame previews have expired.');return;}
      const title=(labels[item.role]||'')+' · '+fmtIndex(item.frame)+' · '+fmtTime(item.at);
      currentURL=URL.createObjectURL(item.jpeg);
      const im=document.createElement('img'),caption=document.createElement('figcaption');
      im.src=currentURL;im.alt=title;caption.textContent=title;
      panel.replaceChildren(im,caption);
      [...keys.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    }
    holder.addEventListener('toggle',()=>{
      releasePhoto();panel.replaceChildren();keys.replaceChildren();
      if(!holder.open||!holder.isConnected)return;
      prunePhotos();
      const group=shots.get(session+'/'+event.id)?.photos||[];
      group.forEach((x,i)=>{
        const button=document.createElement('button');button.type='button';
        button.textContent=(labels[x.role]||'')+' '+x.frame;
        button.addEventListener('click',()=>show(i));keys.appendChild(button);
      });
      show(Math.max(0,group.findIndex(x=>x.role==='during')));
    });
  }
  function evidence(e,origin,sessionId,imported=false) {
    const labelOnly=isLive(origin)&&/^Camera classification with ([1-8]) views: (fall|not_fall|uncertain)\.$/.exec(e.reason);
    const cameraViews=labelOnly&&labelOnly[2]===e.semantic?Number(labelOnly[1]):0;
    const rows=[
      [t('轨迹','Track'),e.track||'—'],[t('语义判断','Semantic review'),qualityLabel(e.semantic||e.phase)],
      [t('候选起点','Candidate start'),fmtTime(e.startTime)],[t('候选终点','Candidate end'),fmtTime(e.endTime)],
      [t('起始帧','Start frame'),e.startFrame??'—'],[t('截止帧','End frame'),e.endFrame??'—'],
      cameraViews?[t('研判输入','Review input'),t(cameraViews+' 幅图像',cameraViews+' images')]:[t('模型置信度','Model confidence'),conf(e.confidence)],[t('通知送达','Notification delivery'),e.delivered?t('已记录','Recorded'):t('无送达记录','Not recorded')]
    ];
    if(isLive(origin)&&positive(e.receiptWaitMs)!==null)rows.push([t('候选至告警','Review wait'),(e.receiptWaitMs/1000).toFixed(2)+' s']);
    if(e.keyframes)rows.push([t('核心帧','Core frames'),[e.keyframes.before,e.keyframes.during,e.keyframes.after].map(n=>n??'—').join(' / ')]);
    if(e.contextFrames.length)rows.push([t('场景帧','Context frames'),e.contextFrames.join(' / ')]);
    const notes=[];
    if(e.parentId)notes.push(t('重检来源','Recheck of')+' '+e.parentId);
    if(e.duplicateOf)notes.push(t('与候选 '+e.duplicateOf+' 重复，系统已抑制告警。','Suppressed as a duplicate of '+e.duplicateOf+'.'));
    if(e.readyFrame!==null&&origin==='sample')notes.push(t('回放至第 '+e.readyFrame+' 帧时，判定所需的画面已齐备。','All frames used by this archived decision are available by frame '+e.readyFrame+'.'));
    if(origin==='sample'&&e.reason)notes.push(e.reason);
    if(origin!=='sample'&&e.phase==='error')notes.push(t('语义复核未完成，请人工核实。','Semantic review incomplete. Manual review is required.'));
    if(isLive(origin)&&positive(e.receiptWaitMs)!==null)notes.push(t('等待时间按本页首次收到候选和告警的时刻计算。','Wait is timed between first receipt of the candidate and the alert in this tab.'));
    if(origin!=='sample'&&e.alert)notes.push(t('语义研判为跌倒。请结合画面和现场情况核实。','Fall detected. Verify the frames and check the scene.'));
    if(origin!=='sample'&&e.possibleDuplicateOf&&e.overlapFrame!==null&&e.overlapIou!==null){
      notes.push(t('两条轨迹在第 '+e.overlapFrame+' 帧的人体框交并比为 '+e.overlapIou.toFixed(3)+'。','Box IoU at frame '+e.overlapFrame+': '+e.overlapIou.toFixed(3)+'.'));
    }
    const original=cameraViews?t('实时研判仅返回类别，不提供置信度或文字解释。','Live review returns only the class, without a score or explanation.'):origin==='sample'?e.modelReason:e.reason;
    prunePhotos();
    const photos=origin==='sample'||!e.keyframes?'':(!imported&&shots.has(sessionId+'/'+e.id)
      ?'<details class="monitor-photos"><summary>'+t('查看关键帧','View keyframes')+I('down',15)+'</summary><div class="photo-keys"></div><figure></figure><p class="micro">'+t('显示当前会话缓存的完整采样帧。计时及帧号按本次会话记录，导出时不含画面。','Submitted full frames from this tab. Frame numbers and times are session-relative. Images are excluded from exports.')+'</p></details>'
      :'<p class="micro">'+t('本页没有该次事件的临时画面，记录保留帧号。','Temporary images for this session are unavailable. Frame references are retained.')+'</p>');
    if(e.phase==='pending')notes.push(t('研判尚未完成。','Review pending.'));
    return `${e.possibleDuplicateOf?`<p class="duplicate-note">${I('alert')}<span><b>${t('可能重复，请核实','Possible duplicate. Verify.')}</b>
          ${t('同一监测点的另一候选','Another candidate from the same source')} <code>${esc(e.possibleDuplicateOf)}</code> ${t('与此记录存在重叠。两项均独立保留。','overlaps this record. Both are retained independently.')}</span></p>`:''}
      <dl class="event-numbers">${rows.map(([k,v])=>`<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
      ${photos}
      ${notes.map(note=>`<p class="event-explain">${esc(note)}</p>`).join('')}
      <details class="event-reference"><summary>${t('原始研判与会话','Original decision and session')}${I('down',15)}</summary>
        ${original?`<blockquote>${esc(original)}</blockquote>`:''}
        <p>${t('候选','Candidate')} · ${esc(e.id)}</p>
        ${e.eventId?`<p>${t('事件','Event')} · ${esc(e.eventId)}</p>`:''}
        <p>${t('会话','Session')} · ${esc(sessionId||'—')}</p>
        ${e.decidedAt?`<p>${origin==='sample'?t('归档决策时间','Archived decision'):t('决策时间','Decision time')} · ${esc(e.decidedAt)}</p>`:''}
      </details>`;
  }
  function inspectCandidate(st,i){
    const e=st?.events?.[i];if(!e)return;
    const title=areaName(st.p)+' · '+st.p.name;
    openModal(t('候选研判','Candidate review'),`<div class="event-source"><h3>${esc(title)}</h3>${sourceTag(st.p.source)}</div>
       ${evidence(e,st.p.source,st.sessionId)}
       ${e.phase==='pending'&&!active(st.status)?`<p class="event-explain">${t('会话结束前未取得最终判定。','No final decision before the session ended.')}</p>`:''}
       <div class="buttons end">${btn('view-point',t('查看监测点','View source'),'focus','btn','data-id="'+st.p.id+'"')}</div>`,'monitor-dialog',releasePhoto);
    mountPhotos(e,st.sessionId);
  }
  function inspect(key) {
    const row=incidents.find(x=>x.key===key);if(!row)return;
    const e=row.event,existing=points.get(row.pointId);
    const area=rowArea(row)+' · '+rowPoint(row);
    const sampleNote=row.source==='file'?t('录像测试记录。','Recorded test.'):row.source==='sample'?t('样例回放记录，不属于实际监测告警。','Sample playback. This is not a monitoring alert.'):'';
    const actions=row.actions.map(item=>`<li><div>${eventTag(item.state)}<time>${esc(fmtDate(item.at))}</time></div>
      ${item.note?`<p>${esc(item.note)}</p>`:''}</li>`).join('');
    const update=(state,label,cls='btn')=>btn('disposition',label,'',cls,` data-key="${row.key}" data-next="${state}"`);
    openModal(t('告警核实与处置','Review alert'),`<div class="incident-summary">
     <div class="event-source"><h3>${esc(area)}</h3>${eventTag(row.state)}</div>
     <div class="event-source subtitle">${sourceTag(row.source)}<span>${t('记录时间','Logged')} · ${esc(fmtDate(row.at))}</span>
       ${existing?btn('view-point',t('查看监测点','View source'),'focus','text-btn','data-id="'+row.pointId+'"'):''}</div>
     ${sampleNote?`<p class="micro">${sampleNote}</p>`:''}
     ${evidence(e,row.source,row.sessionId,row.restored)}
     ${actions?`<ol class="actions-list">${actions}</ol>`:''}
     <label class="mon-field">${t('处置说明','Action notes')}
      <textarea id="incident-note" rows="2" maxlength="1000" placeholder="${t('记录核实情况或后续处理','Record findings or follow-up')}"></textarea>
     </label>
     <p class="micro">${t('仅记录本次操作，不发送外部通知。','This records your action only. No notification is sent.')}</p>
     <div class="buttons end">
       ${btn('save-row',t('导出','Export'),'download','text-btn export-row','data-key="'+key+'"')}
       ${update('note',t('添加备注','Add note'))}
       ${unhandled(row)?update('false_positive',t('标记误报','False alarm')):''}
       ${row.state==='open'?update('acknowledged',t('确认告警','Confirm alert'),'btn primary'):
          row.state==='acknowledged'?update('closed',t('完成处置','Resolve'),'btn primary'):
          update('open',t('重新核实','Reopen'))}
     </div>${warning}</div>`,'monitor-dialog incident-dialog',releasePhoto);
    if(!row.restored)mountPhotos(e,row.sessionId);
  }
  function disposition(key,next){
    const row=incidents.find(x=>x.key===key);
    if(!row||!states.includes(next)&&next!=='note')return;
    const note=clean($('#incident-note')?.value,1000);
    if(next==='note'&&!note)return validation(t('请填写备注内容。','Enter a note.'));
    if(next!=='note')row.state=next;
    row.actions.push({at:Date.now(),state:row.state,note});
    saveIncident(row);
    if(next==='acknowledged'||next==='note'||next==='open')inspect(key);else closeModal();
    updateFeeds();
    if(page==='ledger')drawFiltered();
    if(!$('#dialog').open)toast(t('处置状态已更新。','Disposition updated.'));
  }
  async function execute(el) {
    const {mon:cmd,id,area,index,key,next}=el.dataset;
    const st=points.get(id);
    switch(cmd) {
      case 'actual':switchMode(false);refreshStatus();break;
      case 'samples':if(!sampleAvailable){toast(t('样例暂不可用。','Samples unavailable.'),true);break;}switchMode(true);navigate('monitor');break;
      case 'files':switchMode(false,true);navigate('monitor');break;
      case 'outside':{
        const row=incidents.find(x=>x.key===key);if(!row)break;
        sample=fileMode=false;selectedArea=config.areas.some(a=>a.id===row.areaId)?row.areaId:'all';
        focus='';queueTab='alerts';pinnedQueue=false;redraw();inspect(key);break;
      }
      case 'outside-review':{
        // Recheck on click: the decision or a disconnect can arrive before the next UI refresh.
        if(!st||st.token!==Number(el.dataset.token)||!outsideReview(st)){otherAlerts();break;}
        const fromTest=!realTime();
        sample=fileMode=false;selectedArea=st.p.area;focus=st.p.id;pinnedQueue=false;
        queueTab=waiting().length?'alerts':'candidates';redraw();
        if(fromTest)refreshStatus();
        st.tile.querySelector('[data-mon="focus"]')?.focus({preventScroll:true});
        st.tile.scrollIntoView({block:'nearest'});
        break;
      }
      case 'mask':config.masked=!config.masked;saveConfig();redraw();break;
      case 'start-network':selectedRows().filter(st=>st.p.source==='rtsp').forEach(start);break;
      case 'refresh':refreshStatus();break;
      case 'boxes':case 'trails':
        config[cmd]=!config[cmd];saveConfig();el.setAttribute('aria-pressed',String(config[cmd]));selectedRows().forEach(draw);break;
      case 'manage':manage();break;
      case 'add':case 'edit':editPoint(id,area);break;
      case 'remove-point':removePoint(id);break;
      case 'new-area':case 'rename':editArea(id);break;
      case 'remove-area':removeArea(id);break;
      case 'close-form':closeModal();break;
      case 'backup':exportBackup();break;
      case 'restore':$('#mon-restore').value='';$('#mon-restore').click();break;
      case 'focus':focusPoint(id);break;
      case 'unfocus':focus='';redraw();break;
      case 'view-point':closeModal();focus='';focusPoint(id);break;
      case 'start':start(st);break;
      case 'start-all':selectedRows().filter(x=>x.p.source==='sample').forEach(start);break;
      case 'stop':await stop(st);if($('#dialog').open&&$('.zone-block'))manage();break;
      case 'stop-all':selectedRows().forEach(stop);break;
      case 'pause':case 'resume':pauseOrResume(st,cmd==='resume');break;
      case 'pause-all':case 'resume-all':selectedRows().forEach(x=>pauseOrResume(x,cmd==='resume-all'));break;
      case 'replace':pickFile(st);break;
      case 'alerts':case 'candidates':
        queueTab=cmd;pinnedQueue=true;$('#activity').innerHTML=queueHTML();$('#activity').removeAttribute('data-cache');break;
      case 'records':selectRows();break;
      case 'event':inspectCandidate(st,Number(index));break;
      case 'inspect':inspect(key);break;
      case 'disposition':disposition(key,next);break;
      case 'save-row':download('incident',logExport(incidents.filter(r=>r.key===key)));break;
      case 'save-log':download('incidents',logExport(filtered()));break;
      case 'prev-page':case 'next-page':recordPage+=cmd==='prev-page'?-1:1;drawFiltered();break;
    }
  }
  document.addEventListener('click',e=>{
    const el=e.target.closest('button[data-mon]');
    if(!el||el.disabled)return;
    e.preventDefault();
    execute(el).catch(()=>toast(t('操作未完成，请检查当前连接。','Could not complete this action. Check the connection.'),true));
  });
  document.addEventListener('submit',e=>{
    if(!['area-form','source-form'].includes(e.target.id))return;
    e.preventDefault();
    if(e.target.id==='area-form')submitArea(e.target);else submitPoint(e.target,e.submitter?.value==='start');
  });
  document.addEventListener('change',e=>{
    const el=e.target;
    switch(el.id) {
      case 'edit-zone':sourceFields();break;
      case 'mon-file':useFile(points.get(opening),el.files?.[0]);break;
      case 'mon-restore':restoreBackup(el.files?.[0]);break;
      case 'area-filter':selectedArea=el.value;focus='';pinnedQueue=false;queueTab=waiting().length?'alerts':currentCandidates().length?'candidates':'alerts';redraw();break;
      case 'src-select':recordsSource=el.value;recordsArea='all';recordPage=0;drawLedger();break;
      case 'zone-select':recordsArea=el.value;recordPage=0;drawFiltered();break;
      case 'state-select':recordsFilter=el.value;recordPage=0;drawFiltered();break;
    }
    if(el.name==='method')sourceFields();
  });
  document.addEventListener('input',e=>{
    if(e.target.id==='alert-query'){recordsQuery=e.target.value;recordPage=0;drawFiltered();}
  });
  window.addEventListener('storage',e=>{
    if(!e.key?.startsWith(ALERT)||!e.newValue)return;
    try{
      const row=readIncident(JSON.parse(e.newValue));
      const existing=incidents.findIndex(v=>v.key===row.key);
      if(existing===-1)incidents.unshift(row);else incidents[existing]=row;
      updateFeeds();
    }catch{/* Ignore incompatible data from another browser tab. */}
  });
  window.addEventListener('resize',()=>{if(page==='monitor')selectedRows().forEach(draw);});
  return {render,refresh,liveCount,cameraCount,headerTags,realTime,toLive:()=>{if(!realTime())switchMode(false);}};
}
