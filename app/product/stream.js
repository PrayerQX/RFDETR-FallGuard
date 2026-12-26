// One controller per monitoring point. Never request a camera until the user starts it.
const WAIT_MS = 110000, TARGET = 10;
const sleep = ms => new Promise(r => setTimeout(r,ms));
const id = () => crypto.randomUUID();
function message(code){
  const zh=document.documentElement.lang.startsWith('zh');
  const texts={
    camera:['无法启用此摄像头，请检查授权与设备占用情况。','Camera unavailable. Check access and device usage.'],
    video:['无法播放视频，请检查文件格式。','Unable to play the video. Check the file format.'],
    sample:['未安装样例或回放记录不完整。','Sample assets unavailable or incomplete.'],
    disconnection:['监测连接中断，请检查网络并重新连接。','Monitoring disconnected. Check the connection and retry.'],
    404:['监测会话已结束，请重新连接。','Session expired. Reconnect this point.'],
    409:['服务正在执行其他任务，或画面参数已变化。请重新接入。','Service busy or video parameters changed. Reconnect the source.'],
    429:['已达监测路数上限。','The active stream limit was reached.'],
    503:['当前推理环境不可用，请检查运行环境。','The inference service is not ready. Check the runtime.'],
    500:['本路分析中断，请重新接入。','Processing failed. Reconnect this point.']
  };
  return (texts[code]||texts.disconnection)[zh?0:1];
}
async function json(url,opts={},wait=WAIT_MS){
  const ctrl=new AbortController(),timer=setTimeout(()=>ctrl.abort(),wait);
  try {
    const response=await fetch(url,{...opts,cache:'no-store',signal:ctrl.signal});
    if(!response.ok)throw new Error(message(response.status));
    return await response.json();
  }finally{clearTimeout(timer)}
}
async function loaded(video){
  if(video.readyState>=2&&video.videoWidth) return;
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(fail,17000);
    function clean(){clearTimeout(timer);video.removeEventListener('loadeddata',done);video.removeEventListener('error',fail)}
    function done(){clean();resolve()}
    function fail(){clean();reject(new Error(message('video')))}
    video.addEventListener('loadeddata',done);video.addEventListener('error',fail);
  });
}
function until(frames,t){
  let l=0,r=frames.length;
  while(l+1<r){const m=(l+r)>>1;if(frames[m].t<=t+1e-6)l=m;else r=m;}
  return frames[l];
}
function replayEvents(records,current,done){
  return records.filter(e=>e.startFrame<=current.id).map(e=>{
    // Reveal archived decisions only after their last required image is available.
    const ready=e.readyFrame??e.endFrame;
    if(done || (Number.isFinite(ready)&&current.id>=ready))return e;
    return {id:e.id,track:e.track,startFrame:e.startFrame,startTime:e.startTime,
      endFrame:null,endTime:null,phase:'pending',alert:false,reason:'',confidence:null,
      decidedAt:null,delivered:false,parentId:e.parentId||null};
  });
}
// Keep a rolling, per-session buffer of the exact JPEGs submitted by this tab.
export function createMonitor({video,onUpdate,onError,onFrames}){
  const recent=new Map(),packed=new Set();
  let size=0;
  function remember(frame,jpeg,at){
    recent.set(frame,{jpeg,at});size+=jpeg.size;
    while(recent.size>180||size>16*1024*1024){
      const first=recent.keys().next().value;
      size-=recent.get(first).jpeg.size;recent.delete(first);
    }
  }
  function gather(events){
    if(!onFrames||source==='sample')return;
    for(const ev of events){
      if(!uid||!ev.id||ev.phase==='pending'||packed.has(ev.id))continue;
      const photos=[];
      function ref(frame,role){
        const item=recent.get(frame);
        if(item)photos.push({frame,role,...item});
      }
      if(ev.contextFrames?.length===2)ref(ev.contextFrames[0],'scene_before');
      for(const x of ev.keyframes||[])ref(x.frame,x.role);
      if(ev.contextFrames?.length===2)ref(ev.contextFrames[1],'scene_after');
      if(photos.length)onFrames(uid,ev.id,photos);
      packed.add(ev.id);
      if(packed.size>512)packed.delete(packed.values().next().value);
    }
  }
  let source=null,uid='',media=null,blobURL='',active=false,paused=false,closing=false,ended=false;
  let sample=null,timer=null,loop=null,begin=null,ending=null,last=0,startTime=0,pauseStart=0,waited=0;
  let sampleFrame=-1,processed=0,skipped=0,lastSent=-1,sequence=0,received=0;
  const paths=new Map(),seen=new Map();
  video.muted=true;video.defaultMuted=true;video.playsInline=true;video.autoplay=false;video.preload='auto';
  const paint=data=>onUpdate({...data,sessionId:uid,source});
  function tracked(items,now){
    for(const [k,history] of paths)if(now-history.t>3)paths.delete(k);
    return items.map(x=>{
      const points=paths.get(x.id)?.points||[],[a,b,c,d]=x.box;
      points.push([(a+c)*.5,(b+d)*.5]);if(points.length>18)points.shift();
      paths.set(x.id,{points,t:now});return {...x,trail:points.slice()};
    })
  }
  function keepEvents(rows){
    gather(rows);
    for(const e of rows)seen.set(e.id,e);
    if(seen.size>256)for(const [key,e] of seen){
      if(seen.size<=256)break;
      if(e.phase!=='pending')seen.delete(key);
    }
    return [...seen.values()];
  }
  function release(){
    clearInterval(timer);timer=null;active=false;
    recent.clear();packed.clear();size=0;
    video.pause();if(media){media.getTracks().forEach(x=>x.stop());media=null}
    if(blobURL){URL.revokeObjectURL(blobURL);blobURL=''}
    window.removeEventListener('pagehide',abandon);
  }
  function abandon(){
    const session=uid;closing=true;release();
    if(session&&source!=='sample')fetch('/api/streams/'+session,{method:'DELETE',keepalive:true}).catch(()=>{});
  }
  async function considerFailure(err){
    if(ended)return;
    ended=true;closing=true;release();
    const text=err?.name==='AbortError'||err?.name==='TypeError'?message('disconnection'):
      (err?.message||message('disconnection'));
    paint({status:'disconnected',message:text,tracks:[]});onError?.(text);
    if(uid&&source!=='sample')json('/api/streams/'+uid,{method:'DELETE'}).catch(()=>{});
  }
  function showSample(done=false){
    const row=done?sample.frames[sample.frames.length-1]:until(sample.frames,video.currentTime);
    if(sampleFrame===row.id&&!done)return;
    sampleFrame=row.id;
    paint({status:done?'ended':paused?'paused':'running',frameId:row.id,sourceTime:row.t,
      width:sample.width,height:sample.height,processed:row.id+1,fps:null,lagMs:null,
      tracks:tracked(row.tracks,row.t),events:replayEvents(sample.events,row,done),dropped:0});
  }
  async function playReplay(){
    while(active&&!closing&&!video.ended){
      if(!paused)showSample();
      await sleep(23);
    }
    if(active&&!closing&&video.ended){showSample(true);ended=true;release()}
  }
  async function processFrames(){
    const canvas=document.createElement('canvas');
    const w=video.videoWidth,h=video.videoHeight,scale=Math.min(1,960/Math.max(w,h),Math.sqrt(960*540/(w*h)));
    canvas.width=Math.max(32,Math.round(w*scale));
    canvas.height=Math.max(32,Math.round(h*scale));
    const context=canvas.getContext('2d',{alpha:false});
    let firstSeen=0;
    while(active&&!closing){
      if(source==='file'&&video.ended)break;
      if(source==='camera'&&(!media?.active||media.getVideoTracks().every(t=>t.readyState==='ended'))){
        throw new Error(message('camera'));
      }
      if(paused){await sleep(90);continue}
      const now=performance.now(),at=source==='camera'?(now-startTime)/1e3:video.currentTime;
      if(video.readyState<2 || at<lastSent+1/TARGET-0.003){
        if(now-last>12500&&source==='camera')throw new Error(message('camera'));
        await sleep(12);continue;
      }
      if(!firstSeen)firstSeen=now;
      if(lastSent>=0)skipped+=Math.max(0,Math.floor((at-lastSent)*TARGET+.2)-1);
      lastSent=at;last=now;
      context.drawImage(video,0,0,canvas.width,canvas.height);
      const jpeg=await new Promise(ok=>canvas.toBlob(ok,'image/jpeg',.90));
      if(!jpeg)throw new Error(message('video'));
      remember(sequence,jpeg,at);
      // A recorded file can wait for processing. A live camera instead supplies its latest frame.
      let held=false;
      const hold=setTimeout(()=>{
        if(source==='file'&&!video.paused&&!video.ended&&!closing&&!paused){video.pause();held=true}
      },95);
      const route='/api/streams/'+uid+'?frame='+sequence+++'&at='+at.toFixed(6);
      const answer=await json(route,{method:'PUT',body:jpeg,headers:{'Content-Type':'image/jpeg'}})
        .finally(()=>clearTimeout(hold));
      if(held&&!closing&&!paused)await video.play();
      if(!active||ended)return;
      const end=performance.now();processed=answer.processed;received=end-now;last=end;
      const fps=processed>1?(processed-1)*1e3/Math.max(100,end-firstSeen-waited):0;
      paint({...answer,tracks:tracked(answer.tracks,at),events:keepEvents(answer.events),
        status:closing?'stopping':paused?'paused':'running',fps,lagMs:Math.round(received),dropped:skipped});
    }
    if(active&&!closing)await finalize();
  }
  async function finalize(){
    if(ending)return ending;
    if(ended)return;
    ending=(async()=>{
      closing=true;clearInterval(timer);video.pause();
      if(source!=='sample'&&uid){
        paint({status:'stopping'});
        const end=await json('/api/streams/'+uid,{method:'DELETE'});
        paint({...end,status:'ended',events:keepEvents(end.events),tracks:[],dropped:skipped});
      }else paint({status:'ended',tracks:[]});
      ended=true;release()
    })();
    return ending;
  }
  async function launch(opts){
    if(active||begin&&uid||ended)throw new Error('Use a new monitor instance for each session.');
    source=opts.source;
    if(!['file','camera','sample'].includes(source))throw new Error(message('video'));
    active=true;paint({status:'starting',events:[],tracks:[],processed:0,dropped:0,sourceTime:0,
      fps:0,frameId:0,lagMs:null,message:''});
    try{
      video.pause();video.srcObject=null;video.removeAttribute('src');video.loop=false;
      if(source==='sample'){
        const sid=opts.sampleId;
        if(!['fall','adl'].includes(sid))throw new Error(message('sample'));
        uid='replay-'+id();
        sample=await json('/api/samples/'+sid+'/replay');
        if(!sample?.frames?.length||!sample.events)throw new Error(message('sample'));
        video.src='/api/samples/'+sid+'/video';
      }else if(source==='camera'){
        try{
          media=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:1280},
            height:{ideal:720},...(opts.deviceId?{deviceId:{exact:opts.deviceId}}:{})}});
        }catch{throw new Error(message('camera'))}
        if(closing){release();return}
        video.srcObject=media;
        await video.play();
      }else{
        if(!opts.file)throw new Error(message('video'));
        blobURL=URL.createObjectURL(opts.file);video.src=blobURL;
      }
      if(source!=='camera')video.load();
      await loaded(video);
      if(closing){release();return}
      if(source!=='sample'){
        const started=await json('/api/streams?source='+source,{method:'POST',body:''});
        uid=started.sessionId;
        if(closing){await finalize();return}
        timer=setInterval(()=>{
          if(active&&!closing&&uid)json('/api/streams/'+uid+'/keep',{method:'POST',body:''})
            .catch(e=>{if(!closing)void considerFailure(e)});
        },28000)
      }
      window.addEventListener('pagehide',abandon);
      if(source!=='camera')await video.play();
      startTime=last=performance.now();
      paint({status:'running',width:video.videoWidth,height:video.videoHeight});
      loop=(source==='sample'?playReplay():processFrames()).catch(considerFailure);
    }catch(e){await considerFailure(e);throw e}
  }
  return {
    start(options){begin=launch(options);return begin},
    async stop(){
      if(ended)return;
      closing=true;video.pause();clearInterval(timer);
      if(media)media.getTracks().forEach(t=>t.stop());
      paint({status:'stopping'});
      try{await begin;await loop;await finalize()}catch(e){await considerFailure(e)}
    },
    pause(){
      if(!active||closing||paused||source==='camera')return;
      paused=true;pauseStart=performance.now();video.pause();paint({status:'paused'});
    },
    async resume(){
      if(!active||closing||!paused||source==='camera')return;
      waited+=performance.now()-pauseStart;last=performance.now();
      paused=false;await video.play();paint({status:'running'});
    }
  }
}

// One server-owned RTSP subscription per point. Only opaque device keys enter the browser.
// Keep pulling while a different area is selected. Never poll the private camera address.
export function createNetworkMonitor({image,onUpdate,onFrames,onError}){
  let uid='',opening,ending,closing=false,abandoned=false,preview=-1,processed=-1;
  const captured=new Set(),pending=new Set(),history=new Map();
  let tracks=[];
  const route=()=>'/api/camera-sessions/'+uid;
  const description=problem=>message(({expired:'expired',analysis:500,connection:'rtsp',interrupted:'rtsp'})[problem]||'disconnection');
  function gather(events){
    if(!uid||!onFrames)return;
    for(const ev of events||[]){
      if(ev.phase==='pending'||!ev.id||captured.has(ev.id))continue;
      const refs=[...(ev.keyframes||[])];
      if(ev.contextFrames?.length===2){
        refs.unshift({frame:ev.contextFrames[0],role:'scene_before'});
        refs.push({frame:ev.contextFrames[1],role:'scene_after'});
      }
      if(!refs.length)continue;
      captured.add(ev.id);
      if(captured.size>512)captured.delete(captured.values().next().value);
      const session=uid;
      const photos=Promise.all(refs.map(async({role,frame})=>{
        if(!Number.isSafeInteger(frame)||frame<0)return;
        try{
          const r=await fetch(route()+'/frames/'+frame,{cache:'no-store',signal:AbortSignal.timeout(5000)});
          if(!r.ok)return;
          const jpeg=await r.blob(),at=Number(r.headers.get('X-Frame-Time'));
          if(jpeg.type==='image/jpeg'&&Number.isFinite(at))return {role,frame,jpeg,at};
        }catch{/* Missing evidence must never suppress an alert. */}
      })).then(items=>{
        const kept=items.filter(Boolean);
        if(kept.length&&!abandoned)onFrames(session,ev.id,kept);
      }).finally(()=>pending.delete(photos));
      pending.add(photos);
    }
  }
  function abandon(){
    closing=abandoned=true;
    if(uid)fetch(route(),{method:'DELETE',keepalive:true}).catch(()=>{});
    image.removeAttribute('src');
  }
  async function finish(problem='',reason=''){
    if(ending)return ending;
    closing=true;onUpdate({status:'stopping',tracks:[]});
    ending=(async()=>{
      let result={};
      try{
        await opening;
        if(uid&&!abandoned){
          await Promise.allSettled([...pending]);
          result=await json(route(),{method:'DELETE'});
          problem=problem||result.problem;
        }
      }catch(e){reason=reason||(e.name==='Error'?e.message:message('disconnection'));}
      window.removeEventListener('pagehide',abandon);
      image.removeAttribute('src');history.clear();captured.clear();
      if(abandoned)return;
      const text=reason||(problem?description(problem):'');
      onUpdate({...result,sessionId:uid,source:'rtsp',status:text?'disconnected':'ended',message:text,tracks:[]});
      if(text)onError?.(text);
    })();
    return ending;
  }
  function trail(data){
    if(data.processed!==processed){
      processed=data.processed;
      for(const [id,row] of history)if(data.sourceTime-row.at>3)history.delete(id);
      tracks=(data.tracks||[]).map(t=>{
        const [x,y,u,v]=t.box,points=history.get(t.id)?.points||[];
        points.push([(x+u)/2,(y+v)/2]);if(points.length>18)points.shift();
        history.set(t.id,{at:data.sourceTime,points});return {...t,trail:points.slice()};
      });
    }
    return data.aligned&&data.ageMs<600&&data.inputAgeMs<1500?tracks:[];
  }
  async function loop(){
    try{
      while(!closing){
        const before=performance.now();
        const data=await json(route()+'?after='+preview,{},8000);
        if(closing)return;
        if(data.preview){
          image.src='data:image/jpeg;base64,'+data.preview;
          preview=data.previewId;delete data.preview;
        }
        gather(data.events);
        onUpdate({...data,tracks:trail(data)});
        if(['disconnected','ended'].includes(data.status)){
          await finish(data.problem||'interrupted');return;
        }
        await sleep(Math.max(10,95-(performance.now()-before)));
      }
    }catch(e){if(!closing)await finish('',e.name==='Error'?e.message:message('disconnection'));}
  }
  return {
    async start({cameraKey}){
      if(opening||closing)throw Error('A new monitor is required for each session.');
      onUpdate({status:'starting',source:'rtsp',events:[],tracks:[]});
      window.addEventListener('pagehide',abandon);
      opening=json('/api/cameras/'+encodeURIComponent(cameraKey)+'/sessions',{method:'POST',body:''})
        .then(data=>{uid=data.sessionId;if(abandoned)abandon();});
      try{await opening;if(!closing)void loop();}
      catch(e){if(!closing)await finish('',e.name==='Error'?e.message:message('disconnection'));}
    },
    stop(){return finish();}
  };
}
