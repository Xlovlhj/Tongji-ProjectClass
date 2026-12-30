'use strict';
const $=id=>document.getElementById(id);
const names={other:'干扰物',syrup:'糖浆瓶',tablets:'片剂瓶',drops:'滴眼液'},
 phases={wait_dock:'等待四足停稳',scan_dock:'腕部寻找背筐',dock_settle:'定位筐边标记',return_home:'机械臂回位',scan_table:'转向药台',table_settle:'拟合桌面',qwen:'千问识别',reobserve:'重新测量药台',pregrasp:'对准抓取点',approach:'下探',close:'闭合夹爪',test_lift:'试提',verify_lift:'检查双侧接触',raise:'提升',wrist_inspection:'带药复查背筐',wrist_measurement:'校验筐位',carry:'移至筐口',lower:'放入防倒座',release:'松开夹爪',retreat:'抬起',clear_basket:'退出背筐',park_arm:'返回药台',verify_table:'核对剩余物品',exit_station:'退出交接区',exit_clear:'检查通道净空',verify_cargo:'狗背相机复核',released:'允许出发',navigate:'激光 SLAM 与在线 A*',arrival:'到站复核'};
const set=(id,value)=>$(id).textContent=value;
const last=(list,t)=>{let a=0,b=list.length;while(a<b){let i=(a+b)>>1;if(list[i].t<=t+.00001)a=i+1;else b=i}return list[a-1]};


const saved=JSON.parse($('data').textContent);
const online=!saved, terminalOnly=online&&location.pathname==='/terminal', storageKey='ward-demo-speed-v1';
let configuredGait='';
const gaitName=mode=>mode==='pretrained'?'预训练步态':mode==='analytic'?'解析步态':'';
function recordGait(record,live){
    if(record.handoff_only)return '仅交接';
    if(!live&&record.failure&&!record.navigation?.length)return '未启动导航';
    // Only historical recordings predate gait metadata. Live loading can precede policy startup.
    return gaitName(record.gait?.mode??(live?configuredGait:'analytic'))
}
function onlineNotice(){
    const gait=configuredGait?gaitName(configuredGait)+'　/　':'';
    set('notice',gait+'选药会调用千问，可能产生费用　·　仅供教学仿真，请勿输入个人信息')
}
let r=null,q={},d={},g={},events={},maps=[],stages=[],stage=-1,frame,lastMap;
let t=0,end=0,playing=false,running=false,loading=false,revision='',job=null,generation=0;
let previous=0,speed=1,pending=null,writing=false,speedDelay,editing=false,formError=false;
let zoomId='',lastPanel='',labelKey='',targetKey='',replayTime=-1;
const pad=x=>String(x).padStart(2,'0');
const timestamp=s=>pad(Math.floor(s/60))+':'+pad(Math.floor(s)%60)+'.'+Math.floor((s+1e-7)*10)%10;
const buttons=['交接定位','视觉选药','夹取提升','装筐复核','自主导航','到床停稳'].map((title,i)=>{
    if(i){
        const rule=document.createElement('i');
        rule.className='joint';
        $('nav').append(rule)
    }
    const btn=document.createElement('button');
    btn.innerHTML='<span class="num">'+(i+1)+'</span>'+title;
    btn.disabled=true;
    btn.onclick=()=>jump(stages[i]);
    $('nav').append(btn);
    return btn;
});

function error(msg){
    $('error').hidden=!msg;
    set('error',msg||'')
}
function link(connected){
    $('network').classList.toggle('off',!connected);
    set('mode',online?(connected?'仿真服务已连接':'连接中断 · 重试中'):'离线回放')
}
function status(label,mode){
    set('status',label);
    $('status').dataset.mode=mode
}

// The middle of the slider is exactly 1x. Numeric entry supports all hundredths.
function scaleToRate(n){
    return n<=500 ? .1+.9*n/500 : 1+3*(n-500)/500
}
function rateToScale(v){
    return Math.round(v<=1?(v-.1)/.9*500:500+(v-1)*500/3)
}
function paintSpeed(){
    const n=rateToScale(speed);
    if(running)set("duration",speed.toFixed(2)+"×");
    $('scale').value=n;
    $('scale').style.setProperty('--pct',(n/10)+'%');
    $('scale').setAttribute('aria-valuetext',speed.toFixed(2)+' 倍');
    if(!editing)$('rate').value=speed.toFixed(2);
    $('slower').disabled=speed<=.1;
    $('faster').disabled=speed>=4;
    set('speedName',online?'仿真倍速':'回放倍速');
    $('speedBar').title=online?(running?'调节本轮仿真，实际速度受计算能力限制':'用于下一轮仿真'):'调节录像播放速度'
}
function chooseSpeed(raw,remote=false){
    if(raw===''||!Number.isFinite(Number(raw))){paintSpeed();return}
    const next=Math.max(.1,Math.min(4,Math.round(Number(raw)*100)/100));
    if(playing)advance(performance.now());
    speed=next;
    paintSpeed();
    if(remote)return;
    try{localStorage.setItem(storageKey,String(speed))}catch{}
    if(online&&running){
        pending=speed;
        clearTimeout(speedDelay);
        speedDelay=setTimeout(pushRate,75)
    }
}
async function pushRate(){
    if(!job||!running||pending===null||writing)return;
    const requested=pending,id=job;
    pending=null;writing=true;
    let retry=false;
    try{
        const res=await fetch('/speed',{method:'POST',headers:{'Content-Type':'application/json'},
                                        body:JSON.stringify({job:id,rate:requested})});
        if(res.status===409)return;
        if(!res.ok)throw Error();
        if(id===job){rateSentAt=performance.now();link(true)}
    }catch{
        if(job===id&&running){
            link(false);retry=true;
            if(pending===null)pending=requested
        }
    }finally{
        writing=false;
        if(pending!==null)setTimeout(pushRate,retry?500:0)
    }
}
$('scale').oninput=e=>chooseSpeed(scaleToRate(+e.target.value));
$('slower').onclick=()=>chooseSpeed(speed-.1);
$('faster').onclick=()=>chooseSpeed(speed+.1);
$('reset').onclick=()=>chooseSpeed(1);
$('rate').onfocus=e=>{editing=true;e.target.select()};
$('rate').onblur=e=>{editing=false;chooseSpeed(e.target.value)};
$('rate').onchange=e=>chooseSpeed(e.target.value);
$('rate').onkeydown=e=>{
    if(e.key==='Enter'){e.preventDefault();e.target.blur()}
    if(e.key==='Escape'){e.target.value=speed.toFixed(2);e.target.blur()}
};
try{chooseSpeed(localStorage.getItem(storageKey)||1,true)}catch{paintSpeed()}

function busy(on){
    running=on;
    document.body.classList.toggle('running',on);
    for(const id of ['send','bed','item','orderInput'])$(id).disabled=on;
    for(const id of ['play','minus','plus','seek','again'])$(id).disabled=online||!r?.frames?.length;
    buttons.forEach((btn,i)=>btn.disabled=online||stages[i]==null);
    $('send').querySelector('span').textContent=on?'执行中':'开始新任务';
    if(!on){pending=null;clearTimeout(speedDelay)}
    paintSpeed()
}
function photo(path){
    return !path||!online||path.startsWith('data:')?path:'/assets/'+r.run_id+'/'+path
}
const pics={};
function showPic(id,path){
    if(!path||pics[id]===path)return;
    pics[id]=path;
    const el=$(id);
    el.onload=()=>{if(pics[id]===path){el.hidden=false;updateZoom(id)}};
    el.onerror=()=>{if(pics[id]===path)delete pics[id]};
    el.src=photo(path)
}

function prepare(data,on){
    const fresh=!r||r.run_id!==data.run_id,ended=running&&!on;
    r=data;q=r.qwen;d=q.decision||{};g=r.grasp||{};
    end=r.sim_s;
    if(fresh||ended){
        pause();stage=-1;lastMap=null;frame=null;lastPanel='';labelKey='';targetKey='';
        t=online?end:0
    }
    if(on)t=end;
    events=Object.fromEntries(r.events.map(e=>[e.name,e.t]));
    maps=r.navigation.filter(n=>n.map);
    stages=[0,events.qwen,events.pregrasp,events.wrist_inspection,events.navigate,events.arrival];
    busy(on);
    set('order',q.instruction);$('order').title=q.instruction;
    if(on)status('实时仿真','live');
    else if(!online)status('任务回放','replay');
    else if(r.passed)status('配送完成','done');
    else status('任务中止','failed');
    $('details').disabled=!r.input;
    $('seek').max=end;
    if(!online){
        $('ticks').replaceChildren();
        for(const s of stages.slice(1)){
            if(s==null||s>=end)continue;
            const mark=document.createElement('i');
            mark.style.left=100*s/end+'%';
            $('ticks').append(mark)
        }
    }
    if(r.frames.length)render();
    else if(!on)error(r.failure||'没有可用的传感器画面')
}
function panel(title,badge,metrics,note){
    const key=JSON.stringify([title,badge,metrics,note]);
    if(key===lastPanel)return;
    lastPanel=key;set('focus',title);set('badge',badge);set('desc',note);
    $('metrics').replaceChildren();
    for(const [k,v,u] of metrics){
        const row=document.createElement('div'),label=document.createElement('span'),b=document.createElement('strong'),small=document.createElement('small');
        label.textContent=k;b.textContent=v;small.textContent=u||'';
        b.append(small);row.append(label,b);$('metrics').append(row)
    }
}
function showTelemetry(k,n){
    const checks=r.checks.filter(c=>c.t<=t+.001),ok=checks.filter(c=>c.ok).length;
    if(k===0)panel('交接位扫描','UR5e',
      [['感知相机',2,'台'],['腕部深度','RGB-D'],['定位标记','ArUco']],
      '机器狗停稳后，机械臂先空手定位背筐，再转向药台。');
    else if(k===1&&!d.slot)panel('视觉识别',r.failure?'未通过':'等待千问',
      [['桌面候选',q.candidate_count??'—','件'],['输入','RGB'],['深度','RGB-D']],
      '深度图定位候选物。千问读取带编号的腕部图像和指令，选择目标。');
    else if(k===1)panel('视觉选药','RGB-D',
      [['桌面候选',q.candidate_count,'件'],['干扰物',d.items.filter(x=>x==='other').length,'件'],['目标床位',Number(r.bed.slice(-2)),'号']],
      (q.status==='OFFLINE_REPLAY'?'核对本轮编号图后，按归档结果选中 ':'深度图给出位置和编号。千问选中 ')+d.slot+' 号'+names[d.medicine]+'，腕部复拍确认位置后开始抓取。');
    else if(k===2)panel('夹爪规划','2F-85',
      [['离桌高度',g.height_above_surface_m?(1000*g.height_above_surface_m).toFixed(1):'—','mm'],['闭合方向',g.close_yaw_world_rad==null?'—':Math.round(g.close_yaw_world_rad*180/Math.PI),'°'],['邻物间隙',g.clearance_m?(1000*g.clearance_m).toFixed(1):'—','mm']],
      '夹持高度取实测瓶高的 42%。夹爪闭合后，检查双侧接触并试提。');
    else if(k===3)panel('装筐与交接',checks.length?'背筐复核':'腕部复测',
      [['选中编号',d.slot??'—'],['目标床位',Number(r.bed.slice(-2)),'号'],['复核通过',ok,'帧']],
      '放下后回看药台，核对其余物品。狗背相机检测到筐内单件药瓶，机械臂退出后放行。');
    else if(n)panel(k===5?'停靠结果':'在线导航','SLAM + A* · '+recordGait(r,running),
      [['距停靠点',(n.dist*(k===5?100:1)).toFixed(k===5?1:2),k===5?'cm':'m'],['规划次数',n.p],['背筐通过',ok+'/'+checks.length]],
      k===5?'停靠距离由 SLAM 估算。机器狗到站停稳后，背筐相机再次复核物品。':'激光扫描更新占据栅格，A* 根据障碍重规划。背筐相机每秒检查一次。');
    if(!running&&t>=end){
        if(!r.passed){set('focus','任务中止');set('badge','未通过');set('desc',r.failure||'未通过检查');lastPanel=''}
        else if(r.handoff_only){set('desc','交接完成。本轮只验证装药与放行，机器狗未执行导航。');lastPanel=''}
        else if(r.timing&&r.timing.effective_rate){
            const note=q.status==='OFFLINE_REPLAY'?'本轮复用归档选药结果。':'识别等待单独计时。';
            set('desc','SLAM 估计到站距离。运动用时 '+r.timing.active_wall_s.toFixed(2)+' 秒，平均 '+r.timing.effective_rate.toFixed(3)+'×。'+note);lastPanel=''
        }
    }
}

function highlight(show){
    const obj=r.observations?.[d.slot-1];
    $('target').toggleAttribute('hidden',!(show&&obj));
    if(!show||!obj||targetKey===r.run_id)return;
    targetKey=r.run_id;
    const [x0,y0,w,h]=obj.box_px;
    const x=x0-16,y=y0-13,bx=x0+w+16,by=y0+h+15,cx=x0+w/2;
    $('focusRect').setAttribute('d','M'+x+' '+(y+34)+'v-34h34 M'+(bx-34)+' '+y+'h34v34 M'+bx+' '+(by-34)+'v34h-34 M'+(x+34)+' '+by+'h-34v-34');
    const tagX=Math.min(1036,Math.max(16,cx-114));
    $('callLine').setAttribute('d','M'+cx+' '+by+'v42');
    $('callTag').setAttribute('transform','translate('+tagX+' '+(by+41)+')');
    set('callText',pad(d.slot)+'  '+names[d.medicine])
}
function selection(wasAsked){
    const reply=wasAsked&&d.slot;
    const key=[r.run_id,reply,wasAsked,q.elapsed_s,q.status,running].join('_');
    if(key===labelKey)return;
    labelKey=key;
    set('model',q.model);
    const archived=q.status==='OFFLINE_REPLAY';
    const elapsed=Number.isFinite(q.elapsed_s)&&q.elapsed_s>0?q.elapsed_s.toFixed(2)+' s':'';
    const latency=archived?'归档选药'+(elapsed?' · 原请求 '+elapsed:''):elapsed;
    set('latency',reply?latency:'');
    $('details').title=archived?'查看本轮核对归档结果的编号图':'查看发送给千问的实际图片';
    $('modal').querySelector('h2').textContent=archived?'归档选药核对 · 本轮腕部编号图':'发送给千问的腕部编号图';
    $('labels').replaceChildren();
    $('answers').replaceChildren();
    if(!reply){
        const text=wasAsked?(r.failure?q.status||r.failure:'千问正在识别候选物…'):'等待腕部相机拍摄药台';
        set('choice',wasAsked?(r.failure?'选药未通过，已停止抓取':'图像与指令已提交'):'等待选药');
        set('response',text);set('explain',text);
        const hint=document.createElement('div');
        hint.className='emptyReply';hint.textContent=text;$('labels').append(hint);
        return
    }
    set('response','{\n  "items": '+JSON.stringify(d.items)+',\n  "slot": '+d.slot+', "medicine": '+JSON.stringify(d.medicine)+', "bed": '+d.bed+'\n}');
    set('choice','选中 '+d.slot+' 号'+names[d.medicine]+'　→　'+d.bed+' 号床');
    const note=archived?'本轮核对编号图后复用千问的归档结果，未发起新请求。':'图中编号来自深度分割，物品类别由千问判断。';
    set('explain',[q.model,latency,'选中 '+d.slot+' 号。'+note].filter(Boolean).join('　·　'));
    const img=new Image(),boxes=r.observations||[],crops=[];
    d.items.forEach((item,i)=>{
        const tag=document.createElement('span'),tile=document.createElement('div'),cut=document.createElement('div'),idx=document.createElement('i'),canvas=document.createElement('canvas'),name=document.createElement('span');
        tag.textContent=(i+1)+'　'+(names[item]||item);name.textContent=names[item]||item;
        tile.className='candidate';cut.className='cut';idx.textContent=i+1;
        if(i+1===d.slot){tag.className='winner';tile.classList.add('winner')}
        canvas.width=216;canvas.height=148;
        cut.append(canvas);tile.append(cut,idx,name);$('labels').append(tile);$('answers').append(tag);
        crops.push(canvas)
    });
    img.onload=()=>{
        if(labelKey!==key)return;
        crops.forEach((canvas,i)=>{
            if(!boxes[i])return;
            const [x,y,w,h]=boxes[i].box_px,H=Math.max(163,h+44,w*.9),W=H*216/148;
            const ctx=canvas.getContext('2d');ctx.imageSmoothingQuality='high';
            const ratio=img.naturalWidth/1280;
            ctx.drawImage(img,(x+(w-W)/2)*ratio,(y+(h-H)/2)*ratio,W*ratio,H*ratio,0,0,216,148)
        })
    };
    const raw=r.frames.find(f=>f.phase==='qwen'&&f.w);
    img.src=photo(online?'pickup_rgb.png':raw?.w||r.input)
}
$('json').onclick=()=>{
    const open=$('response').hidden;
    $('json').setAttribute('aria-pressed',String(open));
    $('response').hidden=!open;$('labels').hidden=open
};
$('details').onclick=()=>{
    if(!running)pause();
    $('original').src=photo(r.input);
    $('modal').showModal()
};

const chart=$('chart'),ctx=chart.getContext('2d'),base=new Image();
const pt=([x,y])=>[(x-r.grid_origin[0])/r.cell_m*2.5,(279-(y-r.grid_origin[1])/r.cell_m)*2.5];
function drawMap(){
    if(!r||!lastMap||!base.complete||!base.naturalWidth)return;
    const n=last(r.navigation,t);if(!n)return;
    ctx.imageSmoothingEnabled=false;ctx.drawImage(base,0,0,1000,700);
    ctx.fillStyle='#09111d50';ctx.fillRect(0,0,1000,700);
    ctx.fillStyle='#c1e8ff24';
    for(let y=0;y<=700;y+=25)for(let x=0;x<=1000;x+=25)ctx.fillRect(x,y,2,2);
    function line(points,color,dash){
        ctx.beginPath();
        points.forEach((p,i)=>i?ctx.lineTo(...pt(p)):ctx.moveTo(...pt(p)));
        ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle=color;ctx.lineWidth=5;
        ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])
    }
    line(lastMap.path||[],'#ffce70',[11,11]);
    const trail=r.trail||r.navigation.filter(e=>e.t<=t+.00001).map(e=>[e.x,e.y]);
    line([...trail,[n.x,n.y]],'#65f5d6',[]);
    const [gx,gy]=pt(r.goals[r.bed]);
    ctx.font='600 23px "Microsoft YaHei",sans-serif';ctx.fillStyle='#ffcf78';
    ctx.beginPath();ctx.arc(gx,gy,9,0,7);ctx.fill();
    ctx.beginPath();ctx.arc(gx,gy,19,0,7);ctx.strokeStyle='#ffc45899';ctx.lineWidth=2;ctx.stroke();
    ctx.fillText(Number(r.bed.slice(-2))+' 号床',gx-30,gy-31);
    const [x,y]=pt([n.x,n.y]);
    ctx.save();ctx.translate(x,y);ctx.rotate(-n.yaw);
    ctx.beginPath();ctx.arc(0,0,29,0,7);ctx.fillStyle='#7affdb29';ctx.fill();
    ctx.fillStyle='#fff';ctx.strokeStyle='#007364';ctx.lineWidth=4;
    ctx.beginPath();ctx.moveTo(22,0);ctx.lineTo(-13,13);ctx.lineTo(-7,0);ctx.lineTo(-13,-13);
    ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();
    updateZoom('chart')
}
base.onload=drawMap;
let logOffset=0,follow=true,followPreview=true;
const atBottom=el=>el.scrollHeight-el.scrollTop-el.clientHeight<8;
const lastScroll=new WeakMap();
function pin(el){
    el.scrollTop=el.scrollHeight;
    lastScroll.set(el,el.scrollTop)
}
function scrollOutput(){
    if(followPreview&&!terminalOnly)pin($('terminal'));
    if(follow&&$('consoleLog').open)pin($('history'))
}
// Delayed scroll events from previous writes and rewrapping are not user scrolls.
function trackScroll(el,following){
    const previous=lastScroll.get(el)??0;
    lastScroll.set(el,el.scrollTop);
    if(el.scrollTop<previous)return atBottom(el);
    return following||atBottom(el)
}
const logLayout=new ResizeObserver(scrollOutput);
logLayout.observe($('terminal'));logLayout.observe($('history'));
window.addEventListener('resize',scrollOutput);
$('terminal').onscroll=()=>{followPreview=trackScroll($('terminal'),followPreview)};
function followOutput(on){
    follow=on;
    $('followLog').setAttribute('aria-pressed',String(on));
    set('followLog',on?'跟随输出':'跳至最新');
    if(on)scrollOutput()
}
$('followLog').onclick=()=>followOutput(!follow);
$('history').onscroll=()=>{
    if($('consoleLog').open&&follow!==trackScroll($('history'),follow))followOutput(!follow)
};
$('saveLog').onclick=()=>{
    const a=document.createElement('a');
    a.download=job+'.log';
    a.href=URL.createObjectURL(new Blob([$('history').textContent],{type:'text/plain;charset=utf-8'}));
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
};
function writeOutput(text,reset=false){
    const term=$('terminal'),history=$('history');
    if(reset){term.replaceChildren();history.replaceChildren();followPreview=true}
    if(text){
        if(!terminalOnly)term.append(text);
        history.append(text)
    }
    scrollOutput()
}
function syncOutput(p){
    if(p.offset===0&&logOffset)writeOutput('',true);
    if(p.lines.length)writeOutput(p.lines.join(''));
    logOffset=p.offset+p.lines.length;
    $('saveLog').disabled=!logOffset;
    set('logmode',logOffset?logOffset+' 行':'');
    set('logJob',p.job?p.order+'　·　'+p.job:'等待新任务');
    set('logState',p.busy?'实时接收':p.error|| (p.exit_code!=null?'退出码 '+p.exit_code:''));
    $('logState').classList.toggle('failed',!!p.error);
    scrollOutput()
}
function replayEvents(){
    const lines=r.events.filter(e=>e.t<=t+.0001).map(e=>[e.t,e.t.toFixed(2)+'  '+e.name+'  '+(phases[e.name]||'')]);
    r.navigation.forEach((p,i)=>{
        if(i%20===0&&p.t<=t)lines.push([p.t,p.t.toFixed(2)+'  SLAM  A* #'+p.p+'  ·  '+p.dist.toFixed(2)+' m'])
    });
    const text=lines.sort((a,b)=>a[0]-b[0]).map(v=>v[1]).join('\n');
    if($('terminal').textContent!==text)writeOutput(text,true)
}


function render(){
    if(!r?.frames?.length)return;
    const f=last(r.frames,t)||r.frames[0],n=last(r.navigation,t),key=last(r.events,t)?.name||'wait_dock';
    const k=stages.reduce((at,s,i)=>s!=null&&s<=t+.00001?i:at,0);
    const changed=k!==stage;
    if(changed){
        stage=k;
        buttons.forEach((btn,i)=>{
            const previous=i<k;
            btn.classList.toggle('active',i===k);btn.classList.toggle('passed',previous);
            btn.setAttribute('aria-current',i===k?'step':'false');
            btn.firstChild.innerHTML=previous?'<svg class="ic"><use href="#i-check"/></svg>':i+1
        })
    }
    set('time',timestamp(t));
    set('liveTime',timestamp(t));
    set('duration',running?speed.toFixed(2)+'×':timestamp(end));
    $('seek').value=t;
    $('seek').style.setProperty('--pct',(100*t/(end||1))+'%');
    set('clock','T + '+t.toFixed(2)+' s');
    set('action',!running&&!r.passed&&t>=end?r.failure:phases[key]||key);
    if(running)set('liveMessage',key==='qwen'&&!d.slot?'千问识别中':'仿真时间');
    if(!running&&t<end&&frame===f&&!changed&&replayTime===n?.t)return;
    replayTime=n?.t;frame=f;
    const m=last(maps,t);
    chart.hidden=!m;$('waiting').hidden=!!m;$('mapHint').hidden=!m;
    document.querySelector('.screen').classList.toggle('mapping',!!m);
    set('feed',m?'腕部 · 选药回顾':'腕部相机');
    const selected=q.status==='OFFLINE_REPLAY'?'归档结果已确认':'千问已选中目标';
    set('visionLabel',k===1?(d.slot?selected:r.failure?'选药未通过':'等待千问返回'):'UR5e  /  RGB-D');
    const wrist=((k===1||m)&&(r.selected||r.input))||(key==='wrist_measurement'&&r.tray)||f.w;
    showPic('wrist',wrist);
    highlight(k===1&&!!d.slot);
    showPic('topView',f.top);
    showPic('dog',(key==='arrival'&&r.arrival)||(key==='verify_cargo'&&r.check)||f.b);
    if(m){
        if(m.map!==lastMap?.map){
            lastMap=m;base.src=photo(m.map)
        }else drawMap()
    }else lastMap=null;
    selection(k>0);
    if(!online)replayEvents();
    showTelemetry(k,n);
    if(!running){
        if(t<end)status(playing?'回放中':'任务回放','replay');
        else if(!r.passed)status('任务中止','failed');
        else status(r.handoff_only?'交接完成':'配送完成','done')
    }
}
function pause(){
    playing=false;
    $('play').setAttribute('aria-label','播放');
    $('play').firstChild.firstChild.setAttribute('href','#i-play');
    if(!online&&r&&t<end)status('任务回放','replay')
}
function jump(value){
    if(online||!r||value==null)return;
    pause();t=Math.max(0,Math.min(end,value));frame=null;render()
}
function start(){
    if(online||playing||!r?.frames?.length)return;
    if(t>=end)t=0;
    playing=true;previous=performance.now();
    $('play').setAttribute('aria-label','暂停');
    $('play').firstChild.firstChild.setAttribute('href','#i-pause');
    frame=null;render();requestAnimationFrame(tick)
}
function advance(now){
    t=Math.min(end,t+Math.max(0,now-previous)*.001*speed);
    previous=Math.max(previous,now);render();
    if(t>=end)pause()
}
function tick(now){
    if(!playing||!r)return;
    if(now-previous>=16)advance(now);
    if(playing)requestAnimationFrame(tick)
}
$('again').onclick=()=>{jump(0);start()};
$('play').onclick=()=>playing?pause():start();
$('seek').oninput=e=>jump(+e.target.value);
$('minus').onclick=()=>jump(t-5);
$('plus').onclick=()=>jump(t+5);
document.addEventListener('keydown',e=>{
    if(document.querySelector('dialog[open]')||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.key==='1'){chooseSpeed(1);return}
    if(online||!r)return;
    if(e.code==='Space'){e.preventDefault();$('play').click()}
    else if(['ArrowLeft','ArrowRight'].includes(e.code)){e.preventDefault();jump(t+(e.code==='ArrowLeft'?-5:5))}
});
let zoomIdCache='';
function updateZoom(id){
    if(!$('zoom').open||zoomId!==id)return;
    if(id==='chart')$('bigMap').getContext('2d').drawImage(chart,0,0);
    else if($(id).src!==zoomIdCache){$('large').src=$(id).src;zoomIdCache=$(id).src}
}
for(const box of document.querySelectorAll('[data-show]')){
    box.onclick=()=>{
        zoomId=box.dataset.show;
        if($(zoomId).hidden)return;
        const isMap=zoomId==='chart';
        $('large').hidden=isMap;$('bigMap').hidden=!isMap;
        set('zoomCaption',isMap?'SLAM 建图　/　青色为轨迹，黄色为规划路径':box.querySelector('.glass').textContent);
        $('zoom').showModal();updateZoom(zoomId)
    }
}
for(const dlg of document.querySelectorAll('dialog')){
    dlg.querySelector('.dismiss, #shut, #close').onclick=()=>dlg.close();
    dlg.addEventListener('click',e=>{
        if(e.target!==dlg||terminalOnly)return;
        const b=dlg.getBoundingClientRect();
        if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dlg.close()
    })
}
$('openLog').onclick=()=>{$('consoleLog').showModal();followOutput(true)};
$('popLog').onclick=e=>{
    if(e.ctrlKey||e.metaKey||e.shiftKey)return;
    const win=window.open('/terminal','wardTerminal','popup,width=920,height=640');
    if(win){e.preventDefault();win.focus()}
};
$('help').onclick=()=>{if(!running)pause();$('guide').showModal()};
$('full').onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
    catch{error('浏览器未允许全屏，可按 F11 进入全屏。')}
};

function syncForm(){
    const v=$('orderInput').value;
    if(/糖浆|syrup/i.test(v))$('item').selectedIndex=1;
    else if(/片剂|药片|tablet/i.test(v))$('item').selectedIndex=0;
    else if(/滴眼液|眼药水|drops/i.test(v))$('item').selectedIndex=2;
    if(/[一1]/.test(v))$('bed').selectedIndex=0;
    else if(/[二2]/.test(v))$('bed').selectedIndex=1
}
function clearRun(id,order){
    job=id;logOffset=0;followOutput(true);writeOutput('',true);
    set('logmode','');$('saveLog').disabled=true;
    if(terminalOnly)return;
    for(const dlg of [$('zoom'),$('modal')])if(dlg.open)dlg.close();
    pause();r=null;stage=-1;lastMap=null;frame=null;revision='';stages=[];labelKey='';
    base.removeAttribute('src');zoomIdCache='';
    document.querySelector('.screen').classList.remove('mapping');
    for(const id of ['topView','wrist','dog','chart','mapHint']){
        $(id).hidden=true;delete pics[id];
        $(id).removeAttribute('src')
    }
    $('target').setAttribute('hidden','');
    $('waiting').hidden=false;$('details').disabled=true;
    $('labels').replaceChildren();$('metrics').replaceChildren();
    buttons.forEach((b,i)=>{b.disabled=true;b.classList.remove('active','passed');b.removeAttribute('aria-current');b.firstChild.textContent=i+1});
    set('order',order||'等待配送指令');$('order').title=order||'';
    set('response','等待腕部拍摄药台。');set('model','待调用');set('action',job?'准备场景':'等待场景加载');
    set('choice','等待选药');set('latency','');set('liveMessage','正在初始化');
    set('focus',job?'准备场景':'任务状态');set('desc','');set('badge','');set('liveTime','00:00.0');
    set('clock','');set('feed','腕部相机');set('visionLabel','UR5e');
    status(job?'启动中':'待命',job?'live':'idle')
}
function recording(p){
    const hasRecording=p.video||p.replay;
    $('liveTime').hidden=!r;
    $('runId').hidden=!p.job;set('runId',p.job||'');
    $('capture').classList.toggle('recording',p.busy&&!p.saving);
    for(const id of ['video','replay']){
        $(id).hidden=!p[id];
        if(p[id])$(id).href='/'+id+'/'+p.job;
        else $(id).removeAttribute('href')
    }
    if(p.saving){
        status('保存中','saving');
        set('recStatus','正在保存');set('liveMessage','生成本轮录像');
        $('send').querySelector('span').textContent='保存中'
    }else if(p.busy){
        set('recStatus',r?'录制中':'准备录制')
    }else if(p.job){
        set('recStatus',p.video?'录像已保存':hasRecording?'仅保存了网页回放':'未生成录像');
        set('liveMessage',r?'仿真用时':'请查看终端')
    }else{
        set('recStatus','自动录制');set('liveMessage','每次提交都会重新运行仿真')
    }
}
let pollTimer;
async function poll(){
    if(loading)return;
    const token=generation,began=performance.now();
    let delay;
    try{
        const query=new URLSearchParams({since:revision,job:job||'',offset:logOffset});
        const res=await fetch((terminalOnly?'/terminal/output?':'/pulse?')+query,{cache:'no-store',signal:AbortSignal.timeout(9000)});
        if(!res.ok)throw Error();
        const p=await res.json();
        if(token!==generation)return;
        link(true);
        if(p.job!==job){
            clearRun(p.job,p.order);pending=null;
            if(p.busy&&!terminalOnly)chooseSpeed(p.rate,true)
        }
        syncOutput(p);
        if(terminalOnly){delay=p.busy?180:800;return}
        if(p.configured_gait&&p.configured_gait!==configuredGait){
            configuredGait=p.configured_gait;
            onlineNotice()
        }
        if(p.busy&&pending===null&&!writing&&!editing&&speed!==p.rate&&began>rateSentAt)chooseSpeed(p.rate,true);
        if(p.busy||!formError)error(p.error);
        if(p.unchanged)return;
        if(p.record){
            prepare(p.record,p.busy);
            revision=p.revision
        }else{
            busy(p.busy);
            if(!p.busy&&p.error){
                status('任务中止','failed');set('action','任务中止');set('focus','任务中止');set('desc',p.error)
            }
        }
        recording(p)
    }catch(e){
        if(token!==generation)return;
        link(false);delay=900;
        error('连接中断，正在重新连接仿真服务。')
    }finally{
        if(token===generation)pollTimer=setTimeout(poll,delay??(running?Math.max(12,87-(performance.now()-began)):1000))
    }
}
let rateSentAt=0;
$('orderInput').oninput=()=>{formError=false;error('');syncForm()};
$('item').onchange=$('bed').onchange=()=>{
    formError=false;error('');
    $('orderInput').value='把'+$('item').value+'送到'+$('bed').value
};
$('planner').onsubmit=async e=>{
    e.preventDefault();
    if(!online||running||loading)return;
    pause();loading=true;formError=false;generation++;busy(true);error('');
    clearTimeout(pollTimer);
    try{
        const res=await fetch('/start',{method:'POST',headers:{'Content-Type':'application/json'},
              body:JSON.stringify({instruction:$('orderInput').value.trim(),rate:speed})});
        const p=await res.json();
        if(!res.ok){busy(false);formError=true;error(p.error||'指令提交失败');return}
        clearRun(p.job,$('orderInput').value.trim());
        recording({...p,busy:true});
        if(pending!==null)pushRate()
    }catch{
        busy(false);formError=true;error('未收到启动确认，正在核对任务状态。')
    }finally{loading=false;poll()}
};
if(terminalOnly){
    document.title='任务终端 · 病房配送';
    document.body.classList.add('detached');
    $('consoleLog').show();poll()
}else if(online){
    $('planner').hidden=false;
    $('capture').hidden=false;$('popLog').hidden=false;
    document.querySelector('.timeline').hidden=true;
    onlineNotice();
    busy(false);poll()
}else{
    link(true);
    document.title='离线回放 · '+saved.qwen.instruction;
    set('terminalTitle','事件摘要');set('historyTitle','事件摘要');
    set('logSource','按录像进度显示任务阶段与导航摘要');set('logJob',saved.run_id);
    $('saveLog').hidden=true;$('followLog').hidden=true;
    for(const id of ['history','terminal'])$(id).dataset.empty='等待第一个任务事件';
    set('notice','离线回放　·　'+recordGait(saved,false)+'　·　时间轴基于仿真时钟　·　仅供教学');
    prepare(saved,false)
}
