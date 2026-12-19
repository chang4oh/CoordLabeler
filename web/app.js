'use strict';
const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const frames = [];
const MAX_FRAMES = 240, MAX_PIXELS = 32000000, MAX_FRAME_PIXELS = 4000000;
let totalPixels=0, current=0, selected=-1, mode='combined', playing=false, timer=0;
let worker, engineReady=false, processing=false, loading=false, exporting=false, fullResult=false;
let scale=1, offsetX=0, offsetY=0, fitPending=true, dragging=null;
const controls=['edge','background','epsilon','spacing','smoothing','dotSize','opacity','border'];
const value=id=>Number($(id).value);
const clamp=(n,min,max)=>Math.max(min,Math.min(max,n));
const settings=()=>({drones:clamp(value('drones')||300,2,2000),edge:value('edge'),background:value('background'),minRegion:clamp(value('minRegion')||80,10,5000),epsilon:value('epsilon'),spacing:value('spacing'),smoothing:value('smoothing')});
function status(message){$('status').textContent=message;}
function buttonState(){
  const busy=processing||loading||exporting;
  for(const id of ['files','folder','emptyOpen','clear']) $(id).disabled=busy;
  for(const id of ['loadDemo','emptyDemo']) $(id).disabled=busy||frames.length>0;
  $('run').disabled=!engineReady||!frames.length||busy;
  $('perception').disabled=$('run').disabled;
  $('csv').disabled=!fullResult||busy;
  $('png').disabled=!frames.length||busy;
  $('video').disabled=!frames.length||busy||typeof MediaRecorder==='undefined'||!HTMLCanvasElement.prototype.captureStream;
  $('cancel').hidden=!processing;
}
function initWorker(){
  engineReady=false;
  $('engineState').className='engine-state';
  $('engineState').textContent='Loading C++ engine…';
  worker=new Worker('worker.js');
  worker.onmessage=({data})=>{
    if(data.type==='ready'){
      engineReady=true;$('engineState').className='engine-state ready';$('engineState').textContent='C++ / WebAssembly ready';
    }else if(data.type==='progress'){
      $('progress').value=data.progress;status('Processing… '+data.progress+'%');
    }else if(data.type==='result'){
      data.results.forEach((r,i)=>{Object.assign(frames[i],r);frames[i].edgeCanvas=null;});
      processing=false;fullResult=data.results.some(r=>r.drones.length);
      $('progress').value=100;
      status(fullResult?'Pipeline complete. '+frames.length+' frame(s) processed.':'Perception and segmentation complete.');
      updateFrames();updateFrame();
    }else if(data.type==='error'){
      processing=false;$('progress').value=0;status(data.message);
      if(!engineReady){$('engineState').textContent='Engine failed to load';$('engineState').className='engine-state error';}
    }
    buttonState();
  };
  worker.onerror=event=>{
    processing=false;engineReady=false;status(event.message||'WebAssembly worker failed. Reload to retry.');
    $('engineState').textContent='Engine error';$('engineState').className='engine-state error';buttonState();
  };
  worker.postMessage({type:'init'});
  buttonState();
}
function clearResults(){
  for(const f of frames){f.drones=null;f.regions=null;f.edges=null;f.edgeCanvas=null;}
  fullResult=false;selected=-1;$('progress').value=0;
}
function makeCanvas(image,w,h){
  const c=document.createElement('canvas');c.width=w;c.height=h;
  const cctx=c.getContext('2d',{willReadFrequently:true});
  cctx.fillStyle='white';cctx.fillRect(0,0,w,h);cctx.drawImage(image,0,0,w,h);
  return c;
}
function addFrame(image,w,h,name){
  if(frames.length>=MAX_FRAMES||w*h>MAX_FRAME_PIXELS||totalPixels+w*h>MAX_PIXELS)
    throw new Error('Browser memory limit reached (240 frames, 4 MP/frame, 32 MP total). Use smaller media.');
  frames.push({image:makeCanvas(image,w,h),width:w,height:h,name,drones:null,regions:null,edges:null,edgeCanvas:null});
  totalPixels+=w*h;
}

/* Original, procedurally drawn mascot. Exact repeated geometry and a limited
 * palette produce a useful segmentation / temporal-tracking sample. */
function mascotFrame(frameIndex,frameCount){
  const c=document.createElement('canvas');c.width=400;c.height=320;
  const g=c.getContext('2d');
  const phase=2*Math.PI*frameIndex/frameCount;
  const bob=5*Math.sin(phase),wave=.18*Math.sin(phase),blink=frameIndex===7;
  const navy='#172849',gold='#f8c641',amber='#e99428',cream='#fff0b3',teal='#24b9ba',violet='#6959bd';
  g.fillStyle='#ffffff';g.fillRect(0,0,c.width,c.height);
  g.save();g.translate(200,160+bob);g.lineCap='round';g.lineJoin='round';
  function shape(color,path,line=4){g.beginPath();path(g);g.fillStyle=color;g.fill();if(line){g.strokeStyle=navy;g.lineWidth=line;g.stroke();}}
  function oval(x,y,rx,ry,fill,stroke=4){shape(fill,p=>p.ellipse(x,y,rx,ry,0,0,Math.PI*2),stroke);}
  function stroke(color,width,path){g.beginPath();path(g);g.strokeStyle=color;g.lineWidth=width;g.stroke();}
  // Curved, striped comet tail, distinctive round-tipped antennae.
  g.save();g.translate(62,49);g.rotate(wave);
  shape(amber,p=>{p.moveTo(-7,19);p.bezierCurveTo(45,42,95,13,91,-35);p.bezierCurveTo(68,-18,82,14,42,9);p.bezierCurveTo(27,6,15,-1,8,-9);p.closePath();});
  oval(91,-36,18,16,teal);
  g.restore();
  // Body, feet and short arms.
  oval(-24,91,23,14,amber);oval(24,91,23,14,amber);
  oval(0,52,56,49,gold);
  g.save();g.translate(-46,34);g.rotate(-wave);oval(-9,5,16,24,gold);g.restore();
  g.save();g.translate(49,33);g.rotate(.3+wave);oval(8,3,15,24,gold);g.restore();
  oval(0,59,32,28,cream,0);
  // A teal-and-violet electrical emblem on the belly.
  shape(teal,p=>{p.moveTo(3,37);p.lineTo(-17,63);p.lineTo(-1,63);p.lineTo(-5,82);p.lineTo(18,55);p.lineTo(4,55);p.closePath();},2);
  // Round antenna stalks rather than pointed animal ears.
  stroke(navy,11,p=>{p.moveTo(-35,-70);p.quadraticCurveTo(-51,-100,-55,-105);});
  stroke(navy,11,p=>{p.moveTo(35,-70);p.quadraticCurveTo(51,-100,55,-105);});
  oval(-55,-106,16,16,violet);oval(55,-106,16,16,teal);
  oval(0,-32,66,52,gold);
  // Small orange tuft, notched face patch, dark wide-set eyes.
  shape(amber,p=>{p.moveTo(-21,-80);p.quadraticCurveTo(-7,-100,0,-91);p.quadraticCurveTo(18,-102,24,-79);p.closePath();},3);
  oval(0,-19,43,32,cream,0);
  if(blink){
    stroke(navy,4,p=>{p.moveTo(-38,-28);p.quadraticCurveTo(-29,-21,-20,-28);p.moveTo(20,-28);p.quadraticCurveTo(29,-21,38,-28);});
  }else{
    oval(-30,-31,9,13,navy,0);oval(30,-31,9,13,navy,0);
    oval(-27,-36,3,4,'#ffffff',0);oval(33,-36,3,4,'#ffffff',0);
  }
  oval(0,-13,5,4,navy,0);
  stroke(navy,3,p=>{p.moveTo(-12,-2);p.quadraticCurveTo(0,11,12,-2);});
  // Electric sparks drift around the mascot.
  const spark=(x,y,size)=>{
    shape(teal,p=>{p.moveTo(x,y-size);p.lineTo(x+size*.25,y-size*.25);p.lineTo(x+size,y);p.lineTo(x+size*.25,y+size*.25);p.lineTo(x,y+size);p.lineTo(x-size*.25,y+size*.25);p.lineTo(x-size,y);p.lineTo(x-size*.25,y-size*.25);p.closePath();},2);
  };
  spark(-101,-40+7*Math.cos(phase),13);spark(105,-73-7*Math.cos(phase),10);
  g.restore();return c;
}
function loadMascotDemo(){
  if(loading||processing||exporting||frames.length)return;
  stop();
  const frameCount=12;
  loading=true;buttonState();
  try{
    for(let i=0;i<frameCount;i++){
      const picture=mascotFrame(i,frameCount);
      addFrame(picture,picture.width,picture.height,'Volt critter · '+String(i+1).padStart(2,'0'));
    }
    clearResults();current=0;fitPending=true;$('fps').value=12;
    status('Original Volt critter demo loaded: 12 frames. Run the pipeline or choose Play.');
  }catch(e){status(e.message);}
  loading=false;updateFrames();updateFrame();buttonState();
}

function waitEvent(el,event,timeout=12000){
  return new Promise((resolve,reject)=>{
    const done=()=>{cleanup();resolve();}, fail=()=>{cleanup();reject(new Error('Unable to decode media in this browser.'));};
    const t=setTimeout(fail,timeout);
    function cleanup(){clearTimeout(t);el.removeEventListener(event,done);el.removeEventListener('error',fail);}
    el.addEventListener(event,done,{once:true});el.addEventListener('error',fail,{once:true});
  });
}
async function loadVideo(file){
  const url=URL.createObjectURL(file), v=document.createElement('video');
  v.muted=true;v.playsInline=true;v.preload='auto';
  try{
    const metadata=waitEvent(v,'loadedmetadata');v.src=url;await metadata;
    if(!Number.isFinite(v.duration)||v.duration<=0||!v.videoWidth) throw new Error('Unsupported video.');
    if(v.readyState<2) await waitEvent(v,'loadeddata');
    const count=Math.min(MAX_FRAMES-frames.length, Math.max(1,Math.ceil(v.duration*12)));
    if(count<1) throw new Error('No frame slots left.');
    const budget=Math.min(MAX_FRAME_PIXELS,(MAX_PIXELS-totalPixels)/count);
    if(budget<1024) throw new Error('Not enough frame memory.');
    const s=Math.min(1,Math.sqrt(budget/(v.videoWidth*v.videoHeight)));
    const w=Math.max(1,Math.floor(v.videoWidth*s)),h=Math.max(1,Math.floor(v.videoHeight*s));
    for(let i=0;i<count;i++){
      const t=Math.min(i/12,Math.max(0,v.duration-.002));
      if(Math.abs(v.currentTime-t)>.0001){const seek=waitEvent(v,'seeked');v.currentTime=t;await seek;}
      addFrame(v,w,h,file.name+' · '+(i+1));
      if(i%6===0)status('Decoding '+file.name+' — '+(i+1)+' / '+count);
    }
    const notes=[];
    if(s<1)notes.push('resized to '+w+'×'+h);
    if(count<Math.ceil(v.duration*12))notes.push('trimmed to '+count+' frames');
    return notes.length?file.name+': '+notes.join(', ')+'.':'';
  }finally{v.removeAttribute('src');v.load();URL.revokeObjectURL(url);}
}
async function loadImage(file){
  if(/\.gif$/i.test(file.name)&&typeof ImageDecoder!=='undefined'){
    const decoder=new ImageDecoder({data:await file.arrayBuffer(),type:'image/gif'});
    try{
      await decoder.tracks.ready;
      const count=Math.min(decoder.tracks.selectedTrack.frameCount,MAX_FRAMES-frames.length);
      for(let i=0;i<count;i++){
        const {image}=await decoder.decode({frameIndex:i});
        try{addFrame(image,image.displayWidth,image.displayHeight,file.name+' · '+(i+1));}finally{image.close();}
      }
      return count<decoder.tracks.selectedTrack.frameCount?file.name+': trimmed GIF to '+count+' frames.':'';
    }finally{decoder.close();}
  }
  const bitmap=await createImageBitmap(file);
  try{addFrame(bitmap,bitmap.width,bitmap.height,file.name);}finally{bitmap.close();}
  return /\.gif$/i.test(file.name)?file.name+': only the first GIF frame is available in this browser.':'';
}
async function loadMedia(list){
  if(loading||processing||exporting)return;
  const files=Array.from(list).filter(f=>/^image\/|^video\//.test(f.type)||/\.(png|jpe?g|gif|webp|bmp|mp4|webm|mov|m4v|avi|mkv)$/i.test(f.name))
    .sort((a,b)=>(a.webkitRelativePath||a.name).localeCompare(b.webkitRelativePath||b.name,undefined,{numeric:true}));
  if(!files.length){status('No supported media selected.');return;}
  stop();loading=true;buttonState();
  const old=frames.length, notes=[];
  for(const f of files){
    status('Loading '+f.name+'…');
    try{
      const note=await (/^video\//.test(f.type)||/\.(mp4|webm|mov|m4v|avi|mkv)$/i.test(f.name)?loadVideo(f):loadImage(f));
      if(note)notes.push(note);
    }catch(e){notes.push(f.name+': '+e.message);}
    if(frames.length>=MAX_FRAMES||totalPixels>=MAX_PIXELS)break;
  }
  if(frames.length!==old){clearResults();current=old;fitPending=true;}
  loading=false;status((frames.length-old)+' frame(s) added. '+notes.join(' '));
  updateFrames();updateFrame();buttonState();
}
function updateFrames(){
  const parent=$('frames');parent.replaceChildren();
  frames.forEach((f,i)=>{
    const row=document.createElement('button');row.className='frame'+(i===current?' active':'')+(f.drones?' processed':'');
    const dot=document.createElement('span');dot.className='dot';
    const name=document.createElement('span');name.textContent=String(i+1).padStart(2,'0')+'  '+f.name;
    row.title=f.name;row.append(dot,name);row.onclick=()=>go(i);parent.append(row);
  });
  $('frameCount').textContent=frames.length+' frame(s)';$('seek').max=Math.max(0,frames.length-1);
  $('empty').hidden=!!frames.length;
}
function go(i){
  if(!frames.length)return;
  const next=clamp(i,0,frames.length-1);
  if(frames[current]?.width!==frames[next].width||frames[current]?.height!==frames[next].height)fitPending=true;
  current=next;selected=-1;updateFrame();
  for(const [j,row] of Array.from($('frames').children).entries())row.classList.toggle('active',j===current);
}
function updateFrame(){
  const f=frames[current];
  $('seek').value=current;
  $('position').textContent=frames.length?(current+1)+' / '+frames.length:'0 / 0';
  $('frameInfo').textContent=f?f.name+' · '+f.width+'×'+f.height+' px':'No frame loaded';
  let active=0,reserved=0;const d=f?.drones;
  if(d)for(let i=0;i<d.length;i+=8)d[i+6]?active++:reserved++;
  $('metrics').textContent=f?'Active: '+active+' · Reserved: '+reserved+' · Regions: '+((f.regions?.length||0)/8):'Active: — · Reserved: — · Regions: —';
  $('droneCount').textContent=d?String(d.length/8):'';
  updateDroneList();draw();buttonState();
}
function updateDroneList(){
  const list=$('droneList');list.replaceChildren();const d=frames[current]?.drones;
  if(!d?.length){list.textContent='Run the pipeline to inspect drone coordinates.';return;}
  for(let i=0;i<d.length;i+=8){
    const row=document.createElement('button');row.className='drone-row'+(selected===d[i]?' active':'');
    const swatch=document.createElement('span');swatch.className='dot';swatch.style.backgroundColor='rgb('+d[i+3]+','+d[i+4]+','+d[i+5]+')';
    const coords=document.createElement('span');coords.textContent='#'+d[i]+'  ('+d[i+1].toFixed(1)+', '+d[i+2].toFixed(1)+') '+(d[i+6]?'ACT':'RSV');
    row.append(swatch,coords);row.onclick=()=>{selected=selected===d[i]?-1:d[i];updateDroneList();draw();};list.append(row);
  }
}
function fit(){
  const f=frames[current];if(!f)return;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  scale=Math.min(w/f.width,h/f.height)*.90;
  offsetX=(w-f.width*scale)/2;offsetY=(h-f.height*scale)/2;fitPending=false;
}
function paint(c,f,index,overlays,selection){
  if(mode==='drones'){c.fillStyle=$('backgroundColor').value;c.fillRect(0,0,f.width,f.height);}
  else c.drawImage(f.image,0,0);
  if(overlays&&$('edges').checked&&f.edges?.length){
    if(!f.edgeCanvas){
      const ec=document.createElement('canvas');ec.width=f.width;ec.height=f.height;
      const cc=ec.getContext('2d'),im=cc.createImageData(f.width,f.height);
      for(let i=0;i<f.edges.length;i++)if(f.edges[i]){im.data[i*4]=255;im.data[i*4+1]=190;im.data[i*4+3]=180;}
      cc.putImageData(im,0,0);f.edgeCanvas=ec;
    }c.drawImage(f.edgeCanvas,0,0);
  }
  if(overlays&&$('regions').checked&&f.regions?.length){
    const r=f.regions;c.lineWidth=Math.max(1,1/scale);
    for(let i=0;i<r.length;i+=8){c.strokeStyle='rgba(95,212,255,.9)';c.strokeRect(r[i+4],r[i+5],r[i+6]-r[i+4]+1,r[i+7]-r[i+5]+1);}
  }
  if(mode==='images')return;
  const radius=value('dotSize'), opacity=value('opacity'), border=value('border'), circle=$('shape').value==='circle';
  function dots(d,ghost,color){
    if(!d)return;
    for(let i=0;i<d.length;i+=8){
      const active=d[i+6];if(!active&&!$('reserved').checked)continue;
      c.globalAlpha=ghost?ghost:opacity*(active?1:.4);
      c.fillStyle=color||'rgb('+d[i+3]+','+d[i+4]+','+d[i+5]+')';const x=d[i+1],y=d[i+2];
      c.beginPath();
      if(circle)c.arc(x,y,radius,0,Math.PI*2);else c.rect(x-radius,y-radius,2*radius,2*radius);
      c.fill();
      if(border>0){c.lineWidth=border;c.strokeStyle='#ffffff';c.stroke();}
      if(selection&&d[i]===selected&&!ghost){c.globalAlpha=1;c.lineWidth=Math.max(1,1.5/scale);c.strokeStyle='#ffe081';c.beginPath();c.arc(x,y,radius+3/scale,0,Math.PI*2);c.stroke();}
    }
    c.globalAlpha=1;
  }
  if($('onion').checked){dots(frames[index-1]?.drones,.20,'#779fff');dots(frames[index+1]?.drones,.20,'#ff9d77');}
  dots(f.drones,0,null);
}
function draw(){
  const width=canvas.clientWidth,height=canvas.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1);
  if(!width||!height)return;
  if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
  const f=frames[current];if(!f)return;
  if(fitPending)fit();ctx.save();ctx.translate(offsetX,offsetY);ctx.scale(scale,scale);
  ctx.beginPath();ctx.rect(0,0,f.width,f.height);ctx.clip();paint(ctx,f,current,true,true);ctx.restore();
}
function stop(){playing=false;clearTimeout(timer);$('play').textContent='▶ Play';}
function play(){
  if(playing){stop();return;}if(!frames.length)return;playing=true;$('play').textContent='Ⅱ Pause';
  function tick(){if(!playing)return;go((current+1)%frames.length);timer=setTimeout(tick,1000/clamp(value('fps')||24,1,60));}tick();
}
function run(perceptionOnly){
  if(!engineReady||processing||loading||!frames.length)return;
  stop();clearResults();processing=true;buttonState();updateFrames();updateFrame();status('Preparing image data…');
  try{
    const inputs=frames.map(f=>({width:f.width,height:f.height,pixels:f.image.getContext('2d').getImageData(0,0,f.width,f.height).data.buffer}));
    worker.postMessage({type:'run',frames:inputs,config:settings(),perceptionOnly},inputs.map(f=>f.pixels));
  }catch(e){processing=false;status(e.message);buttonState();}
}
function fileName(){return $('name').value.trim().replace(/[^a-zA-Z0-9_.-]/g,'_')||'droneshow';}
function save(blob,name){
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function exportCSV(){
  const rows=['id,x,y,frame,r,g,b,status'];
  frames.forEach((f,j)=>{const d=f.drones;if(!d)return;for(let i=0;i<d.length;i+=8)rows.push([d[i],d[i+1],d[i+2],j,d[i+3],d[i+4],d[i+5],d[i+6]?'ACTIVE':'RESERVED'].join(','));});
  save(new Blob([rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}),fileName()+'_drones.csv');status('Drone CSV downloaded.');
}
function renderOutput(index,target){
  const f=frames[index],c=target.getContext('2d'),s=Math.min(target.width/f.width,target.height/f.height);
  c.fillStyle=$('backgroundColor').value;c.fillRect(0,0,target.width,target.height);c.save();
  c.translate((target.width-f.width*s)/2,(target.height-f.height*s)/2);c.scale(s,s);
  c.beginPath();c.rect(0,0,f.width,f.height);c.clip();paint(c,f,index,false,false);c.restore();
}
function exportPNG(){
  const f=frames[current];if(!f)return;
  const c=document.createElement('canvas');c.width=f.width;c.height=f.height;renderOutput(current,c);
  c.toBlob(b=>{if(b)save(b,fileName()+'_'+String(current).padStart(4,'0')+'.png');},'image/png');
}
async function exportVideo(){
  stop();exporting=true;buttonState();let stream;
  try{
    const f=frames[0],fps=clamp(value('fps')||24,1,60),c=document.createElement('canvas');
    c.width=f.width+(f.width%2);c.height=f.height+(f.height%2);renderOutput(0,c);
    stream=c.captureStream(fps);
    const mime=['video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm'].find(x=>MediaRecorder.isTypeSupported(x));
    if(!mime)throw new Error('WebM encoding is not supported by this browser.');
    const recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:6000000}),parts=[];
    const completed=new Promise((resolve,reject)=>{recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data);};recorder.onstop=()=>resolve(new Blob(parts,{type:'video/webm'}));recorder.onerror=e=>reject(e.error||new Error('Recording failed.'));});
    recorder.start();
    for(let i=0;i<frames.length;i++){renderOutput(i,c);status('Encoding video '+(i+1)+' / '+frames.length+' (keep this tab active).');await new Promise(r=>setTimeout(r,1000/fps));}
    recorder.stop();const blob=await completed;save(blob,fileName()+'.webm');status('WebM video downloaded.');
  }catch(e){status(e.message);}finally{stream?.getTracks().forEach(t=>t.stop());exporting=false;buttonState();}
}
for(const id of controls){const update=()=>{$(id+'Value').textContent=$(id).value;draw();};$(id).addEventListener('input',update);update();}
for(const id of ['reserved','edges','regions','shape','backgroundColor','onion'])$(id).addEventListener('change',draw);
$('modes').addEventListener('click',e=>{const b=e.target.closest('[data-mode]');if(!b)return;mode=b.dataset.mode;for(const b2 of $('modes').children)b2.classList.toggle('selected',b2===b);draw();});
for(const id of ['files','emptyOpen','drop'])$(id).onclick=()=>$('fileInput').click();
$('drop').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('fileInput').click();}};
$('folder').onclick=()=>$('folderInput').click();
$('loadDemo').onclick=loadMascotDemo;$('emptyDemo').onclick=loadMascotDemo;
for(const id of ['fileInput','folderInput'])$(id).onchange=e=>{loadMedia(e.target.files);e.target.value='';};
for(const zone of [$('drop'),$('viewport')]){
  zone.addEventListener('dragover',e=>{e.preventDefault();$('drop').classList.add('over');});
  zone.addEventListener('dragleave',()=>$('drop').classList.remove('over'));
  zone.addEventListener('drop',e=>{e.preventDefault();$('drop').classList.remove('over');loadMedia(e.dataTransfer.files);});
}
$('clear').onclick=()=>{stop();frames.length=0;totalPixels=0;current=0;clearResults();updateFrames();updateFrame();status('All frames cleared.');};
$('run').onclick=()=>run(false);$('perception').onclick=()=>run(true);
$('cancel').onclick=()=>{worker.terminate();processing=false;clearResults();status('Processing canceled.');initWorker();updateFrame();};
$('play').onclick=play;$('prev').onclick=()=>go(current-1);$('next').onclick=()=>go(current+1);$('seek').oninput=e=>go(Number(e.target.value));
$('fit').onclick=()=>{fitPending=true;draw();};
$('actual').onclick=()=>{const f=frames[current];if(!f)return;scale=1;offsetX=(canvas.clientWidth-f.width)/2;offsetY=(canvas.clientHeight-f.height)/2;fitPending=false;draw();};
$('csv').onclick=exportCSV;$('png').onclick=exportPNG;$('video').onclick=exportVideo;
canvas.addEventListener('wheel',e=>{if(!frames.length)return;e.preventDefault();const x=e.offsetX,y=e.offsetY,s=clamp(scale*Math.exp(-e.deltaY*.0015),.03,30);offsetX=x-(x-offsetX)*s/scale;offsetY=y-(y-offsetY)*s/scale;scale=s;draw();},{passive:false});
canvas.onpointerdown=e=>{if(!frames.length)return;canvas.setPointerCapture(e.pointerId);dragging={x:e.clientX,y:e.clientY,ox:offsetX,oy:offsetY,moved:false};};
canvas.onpointermove=e=>{if(!dragging)return;const dx=e.clientX-dragging.x,dy=e.clientY-dragging.y;if(Math.abs(dx)+Math.abs(dy)>3)dragging.moved=true;if(dragging.moved){canvas.classList.add('dragging');offsetX=dragging.ox+dx;offsetY=dragging.oy+dy;draw();}};
canvas.onpointerup=e=>{if(!dragging)return;const moved=dragging.moved;dragging=null;canvas.classList.remove('dragging');if(moved)return;const d=frames[current]?.drones;if(!d)return;let closest=9/scale,hit=-1;for(let i=0;i<d.length;i+=8){if(!d[i+6]&&!$('reserved').checked)continue;const dist=Math.hypot(d[i+1]-(e.offsetX-offsetX)/scale,d[i+2]-(e.offsetY-offsetY)/scale);if(dist<closest){closest=dist;hit=d[i];}}selected=selected===hit?-1:hit;updateDroneList();draw();};
canvas.onpointercancel=()=>{dragging=null;canvas.classList.remove('dragging');};
window.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName))return;if(e.key==='ArrowLeft'){e.preventDefault();go(current-1);}else if(e.key==='ArrowRight'){e.preventDefault();go(current+1);}else if(e.key.toLowerCase()==='f'){fitPending=true;draw();}});
new ResizeObserver(()=>{fitPending=true;draw();}).observe($('viewport'));
initWorker();updateFrames();buttonState();draw();
