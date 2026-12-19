// Offline viewer. World coordinates and part numbers follow the exported OBJ.
// The body stays fixed. Each remaining part approaches its actual glue plane.
const order = [2,5,6,7,8,1,3,4,9];
const spread = [[0,0,39],[0,0,0],[-21,0,71],[21,0,71],[-10,-43,-28],
                [10,-43,-28],[-44,0,0],[44,0,0],[76,26,22]];
const approach = [[0,0,33],[0,0,0],[-4,0,23],[4,0,23],[0,-28,0],[0,-28,0],
                  [-28,0,0],[28,0,0],[0,35,0]];
const angles = [[.58,.39],[.34,.24],[-.57,.68],[.57,.68],[-.77,.28],[.77,.28],
                [-.88,.28],[.88,.28],[2.4,.25]];
const instructions = [
    "Приложите плоский низ головы к шее. Мордочка должна смотреть в сторону передних лап.",
    "Поставьте туловище широкой стороной вниз. Передняя сторона слегка наклонена, на неё крепятся лапы.",
    "Приклейте левое ухо основанием к макушке. Острый край направьте наружу, розовую сторону — вперёд.",
    "Приклейте правое ухо симметрично левому. Проверьте направление обоих ушей.",
    "Приложите заднюю грань лапы к груди слева. Совместите подошву с низом туловища.",
    "Расположите вторую лапу справа на той же высоте. Обе подошвы должны касаться стола.",
    "Приклейте левое бедро к боку туловища. Совместите нижние края и направьте пальцы вперёд.",
    "Примерьте правое бедро с другой стороны. Проверьте устойчивость фигурки и приклейте деталь.",
    "Приложите скошенное основание хвоста к спине. Кончик хвоста направьте вверх."
];
const palette = ['#ffb18e','#85c3b3','#f2c771','#efa5ab','#92c3e7','#b6b2ec','#bfce8c','#e9b48c','#93cecc'];
const home = [.42,.18];
const clamp = (x,min,max) => Math.max(min,Math.min(max,x));
const ease = t => t*t*(3-2*t);
const add = (a,b) => a.map((v,i)=>v+b[i]);
const sub = (a,b) => a.map((v,i)=>v-b[i]);
const mul = (a,s) => a.map(v=>v*s);
const dot = (a,b) => a.reduce((sum,v,i)=>sum+v*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit = a => mul(a,1/Math.hypot(...a));
const mean = points => mul(points.reduce(add,[0,0,0]),1/points.length);
const normal = ([a,b,c]) => unit(cross(sub(b,a),sub(c,a)));
const packed = hex => {
    const c = parseInt(hex.slice(1),16);
    return 0xff000000 | (c&255)<<16 | (c&0xff00) | c>>>16;
};

function readMesh(text) {
    const vertices=[], groups=[], faces=[];
    let group=0;
    for (const line of text.split(/\r?\n/)) {
        const row=line.trim().split(/\s+/);
        if (row[0]==='g') group=Number(row[1].split('_')[1])-1;
        if (row[0]==='v') vertices.push(row.slice(1).map(Number));
        if (row[0]==='f') {
            const ids=row.slice(1).map(x=>Number(x.split('/')[0])-1);
            for (const id of ids) groups[id]=group;
            faces.push({ids,group,texture:faces.length,normal:normal(ids.map(i=>vertices[i]))});
        }
    }
    return {vertices,groups,faces};
}

function assemblyPose(mode,step,progress,expansion) {
    return spread.map((offset,i)=>{
        if (mode!=='assemble') return mul(offset,expansion);
        const rank=order.indexOf(i+1);
        if (rank>step) return null;
        return rank===step ? mul(approach[i],1-progress) : [0,0,0];
    });
}

function cameraAxes(yaw,pitch) {
    const camera=[Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch)];
    const right=[Math.cos(yaw),Math.sin(yaw),0];
    return [right,cross(camera,right),camera];
}

function projection(world,axes,w,h,zoom,solo=false) {
    const [right,up,camera]=axes;
    const x=world.map(v=>dot(v,right)), y=world.map(v=>dot(v,up));
    const left=Math.min(...x), bottom=Math.min(...y);
    const dx=Math.max(...x)-left, dy=Math.max(...y)-bottom;
    const narrow=w<600, top=narrow?56:70, base=h<335?20:narrow?65:87;
    const scale=zoom*Math.min(Math.max(1,w-(narrow?92:154))/dx,Math.max(1,h-top-base)/dy,solo?Infinity:h/113);
    return v=>[w/2+(dot(v,right)-left-dx/2)*scale,
               (h+top-base)/2-(dot(v,up)-bottom-dy/2)*scale,dot(v,camera)];
}

function visibleFaces(mesh,offsets,axes,colors) {
    const [right,up,camera]=axes;
    const light=unit(add(add(mul(right,-.55),mul(up,.68)),mul(camera,.85)));
    const result=[];
    for (const face of mesh.faces) {
        if (!offsets[face.group] || dot(face.normal,camera)<=0) continue;
        const diffuse=Math.max(0,dot(face.normal,light));
        const shade=.71+.33*diffuse+.055*dot(face.normal,camera);
        result.push({...face,shade,color:colors ? packed(palette[face.group]) : null});
    }
    return result;
}

// Highlight both matching polygons in world space. They share the mesh depth
// buffer, so rotating the model cannot expose a patch through another part.
function glueFaces(part,records,offsets,project,points,visible,camera) {
    const {support,contact}=records[part];
    if (!contact) return;
    for (const group of [support-1,part]) {
        const ids=contact.map(v=>{
            const pos=add(v,offsets[group]);
            return points.push(project(add(pos,mul(camera,.08))))-1;
        });
        visible.push({ids,group,color:packed('#ff833d')});
    }
}

const $ = id => document.getElementById(id);
const canvas=$('scene'), ctx=canvas.getContext('2d');
const shadow=$('shadow'), floor=shadow.getContext('2d');
const mesh=readMesh(obj);
const records=assemblyData;
const maxHeight=Math.max(...mesh.vertices.map(v=>v[2]))-Math.min(...mesh.vertices.map(v=>v[2]));
const buffers={};
let width=0, height=0, mode='model', selected=-1, step=0;
let yaw=home[0], pitch=home[1], zoom=1, colors=false, spinning=false;
let playing=false, elapsed=0, expansion=0, lastTime=0, pending=false;
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const textureImages=textureData.map(entry=>{
    const image=new Image();
    image.onload=requestDraw;
    image.src=entry.src;
    return image;
});

function drawShadows(world,offsets,project) {
    floor.clearRect(0,0,width,height);
    if (pitch<-.12) return;
    floor.fillStyle='#334036';
    floor.globalAlpha=clamp((pitch+.12)*5,0,1);
    for (const face of mesh.faces) {
        if (!offsets[face.group] || face.normal[2]>-.25) continue;
        floor.beginPath();
        face.ids.forEach((id,i)=>{
            const [x,y,z]=world[id];
            const [u,v]=project([x+.17*z,y+.12*z,Math.min(0,z)]);
            if (i) floor.lineTo(u,v); else floor.moveTo(u,v);
        });
        floor.fill();
    }
}

function drawLabels(points) {
    // Keep the number outside small parts, particularly ears on narrow screens.
    ctx.save();
    ctx.scale(canvas.width/width,canvas.height/height);
    ctx.lineWidth=1.4;
    ctx.strokeStyle='#284848';
    const used=[];
    for (const [i,label] of labels.entries()) {
        const part=points.slice(0,mesh.vertices.length).filter((_,id)=>mesh.groups[id]===i);
        const [x,y]=mean(part);
        const side=x<width/2?-1:1;
        const edge=side*Math.max(...part.map(p=>p[0]*side));
        const left=clamp(edge+side*20,18,width-18);
        let top=clamp(y,60,height-68);
        for (const [u,v] of used) {
            if (Math.abs(left-u)<32 && Math.abs(top-v)<32) top=v+(v>height/2?-34:34);
        }
        label.hidden=x<0 || x>width || y<0 || y>height || expansion<.65;
        if (label.hidden) continue;
        used.push([left,top]);
        label.style.left=left+'px';
        label.style.top=top+'px';
        ctx.beginPath();
        ctx.moveTo(edge-side*5,y);
        ctx.lineTo(left,top);
        ctx.stroke();
    }
    ctx.restore();
}

function draw() {
    const active=order[step]-1;
    const progress=ease(clamp((elapsed-1350)/900,0,1));
    const offsets=assemblyPose(mode,step,progress,ease(expansion));
    const paper=mode==='nets', solo=paper && nets.solo;
    if (solo) offsets.forEach((_,i)=>{ if (i!==selected) offsets[i]=null; });
    const world=mesh.vertices.map((v,i)=>offsets[mesh.groups[i]] ? add(v,offsets[mesh.groups[i]]) : null);
    const axes=cameraAxes(yaw,pitch);
    const bounds=world.filter(Boolean);
    // Reserve the approach path, so the camera holds still while gluing.
    if (mode==='assemble' && step<order.length) {
        mesh.vertices.forEach((v,i)=>{
            if (mesh.groups[i]===active) bounds.push(v,add(v,approach[active]));
        });
    }
    const project=projection(bounds,axes,width,height,zoom,solo);
    const points=world.map(v=>v ? project(v) : [0,0,0]);
    const visible=visibleFaces(mesh,offsets,axes,colors);
    if (mode==='assemble' && step>0 && step<order.length && progress<.95) {
        glueFaces(active,records,offsets,project,points,visible,axes[2]);
    }
    if (solo) floor.clearRect(0,0,width,height);
    else drawShadows(world,offsets,project);
    drawTexture(points,{faces:visible,buffers,selected:mode==='assemble' ? -1 : selected,
        highlight:paper ? nets.highlight : undefined});
    if (mode==='explode') drawLabels(points);
}

function requestDraw() {
    if (pending) return;
    pending=true;
    requestAnimationFrame(frame);
}

function frame(time) {
    pending=false;
    const dt=lastTime ? Math.min(time-lastTime,100) : 0;
    const target=mode==='explode'?1:0;
    if (spinning) yaw+=dt*.00038;
    if (expansion!==target) expansion=reduced.matches?target:clamp(expansion+Math.sign(target-expansion)*dt/520,0,1);
    if (playing) {
        elapsed+=dt;
        if (elapsed>=2800) setStep(step+1);
    }
    draw();
    const moving=playing || spinning || expansion!==target;
    lastTime=moving ? time : 0;
    if (moving) requestDraw();
}

function resize() {
    width=canvas.clientWidth;
    height=canvas.clientHeight;
    const ratio=Math.min(Math.max(devicePixelRatio,1.4),2,Math.sqrt(1600000/(width*height)));
    canvas.width=Math.round(width*ratio);
    canvas.height=Math.round(height*ratio);
    shadow.width=width;
    shadow.height=height;
    requestDraw();
}

function press(button,active) {
    button.setAttribute('aria-pressed',String(active));
}

const rows=[], labels=[];
const allOption=new Option('Все детали','-1');
$('choice').add(allOption);
records.forEach(({name,page},i)=>{
    const row=document.createElement('button');
    const badge=document.createElement('span');
    badge.className='number';
    badge.textContent=i+1;
    badge.style.background=palette[i];
    const sheet=document.createElement('small');
    sheet.textContent='Лист '+page;
    row.append(badge,document.createTextNode(name),sheet);
    row.onclick=()=>choose(i);
    rows.push(row);
    $('list').append(row);
    const option=new Option((i+1)+'. '+name+' · Лист '+page,String(i));
    $('choice').add(option);
    const label=document.createElement('button');
    label.textContent=i+1;
    label.setAttribute('aria-label',name+' · Лист '+page);
    label.onclick=row.onclick;
    labels.push(label);
    $('labels').append(label);
});

function refresh() {
    const assembly=mode==='assemble', done=step===order.length;
    for (const id of modes) press($(id),id===mode);
    $('paper').hidden=mode!=='nets';
    $('paper').parentElement.classList.toggle('withNets',mode==='nets');
    $('instructions').hidden=!assembly;
    $('panelTitle').hidden=assembly;
    $('labels').hidden=mode!=='explode';
    $('hint').hidden=assembly;
    $('hint').textContent=mode==='explode' ?
        'Выберите номер на модели или деталь в списке. Стороны указаны при взгляде спереди.' :
        'Поверните кота пальцем или мышью. Нажмите на деталь, чтобы узнать её номер и лист PDF.';
    $('info').classList.toggle('active',selected>=0);
    $('info').textContent=selected<0 ? '9 деталей  ·  '+Math.round(maxHeight)+' мм' :
        (selected+1)+' · '+records[selected].name+' · Лист '+records[selected].page;
    if (assembly) {
        $('stepsTitle').textContent=done?'Сборка завершена':'Шаг '+(step+1)+' из 9';
        $('progress').value=step;
        $('page').textContent=done?'':'Лист '+records[selected].page+' · PDF';
        $('stepName').textContent=done?'Кот готов!':(selected+1)+'. '+records[selected].name;
        $('description').textContent=done?'Проверьте, что все четыре лапы стоят ровно.':
            instructions[selected]+(step && !records[selected].contact?' Сверьте место склейки со схемой PDF.':'');
        $('play').textContent=playing?'Ⅱ  Пауза':done?'↻  Повторить':elapsed?'▶  Продолжить':'▶  Смотреть';
        $('prev').disabled=step===0;
        $('next').disabled=done;
    }
    press($('spin'),spinning);
    press($('parts'),colors);
    allOption.hidden=assembly&&!done;
    allOption.textContent=assembly?'Готовая модель':'Все детали';
    $('choice').value=String(selected);
    rows.forEach((row,i)=>{
        press(row,i===selected);
        press(labels[i],i===selected);
        row.style.order=assembly ? order.indexOf(i+1) : i;
        row.querySelector('small').textContent=(assembly && order.indexOf(i+1)<step ? '✓  ' : '')+'Лист '+records[i].page;
    });
    updateAngles();
    requestDraw();
}

function updateAngles() {
    for (const [id,value] of [['front',0],['side',Math.PI/2],['back',Math.PI]]) {
        press($(id),pitch===0 && yaw===value && !spinning);
    }
}

function stopMotion() {
    playing=false;
    spinning=false;
}

function setStep(value) {
    step=clamp(value,0,order.length);
    selected=step===order.length ? -1 : order[step]-1;
    if (selected<0) playing=false;
    elapsed=0;
    zoom=1;
    [yaw,pitch]=angles[selected] || home;
    refresh();
}

function setMode(value) {
    stopMotion();
    mode=value;
    if (mode==='nets') {
        expansion=0;
        nets.open(selected);
        return;
    }
    if (mode==='assemble') {
        expansion=0;
        setStep(0);
        return;
    }
    selected=-1;
    resetCamera();
}

function choose(i,fromScene=false) {
    stopMotion();
    if (mode==='assemble') {
        setStep(i<0 ? order.length : order.indexOf(i+1));
        return;
    }
    selected=i===selected ? -1 : i;
    if (selected>=0 && mode==='model' && !fromScene) {
        [yaw,pitch]=angles[i];
        zoom=1;
    }
    refresh();
}

function resetCamera() {
    stopMotion();
    zoom=1;
    [yaw,pitch]=mode==='explode' ? [.23,.24] : mode==='assemble' && selected>=0 ? angles[selected] : home;
    if (mode==='nets' && nets.solo && nets.highlight.length) [yaw,pitch]=netAngles(mesh,nets.highlight);
    refresh();
}

function turn(a,b) {
    stopMotion();
    yaw=a;
    pitch=clamp(b,-1.45,1.45);
    refresh();
}

function magnify(factor) {
    zoom=clamp(zoom*factor,.5,3.5);
    requestDraw();
}

const modes=['model','explode','nets','assemble'];
const nets=createNetViewer();
for (const name of modes) $(name).onclick=()=>setMode(name);
$('choice').onchange=event=>choose(Number(event.target.value));
$('front').onclick=()=>turn(0,0);
$('side').onclick=()=>turn(Math.PI/2,0);
$('back').onclick=()=>turn(Math.PI,0);
$('reset').onclick=resetCamera;
$('plus').onclick=()=>magnify(1.2);
$('minus').onclick=()=>magnify(1/1.2);
$('parts').onclick=()=>{colors=!colors; refresh();};
$('spin').onclick=()=>{playing=false; spinning=!spinning; refresh();};
$('help').onclick=()=>{stopMotion(); refresh(); $('tips').showModal();};
$('close').onclick=()=>$('tips').close();
$('prev').onclick=()=>{stopMotion(); setStep(step-1);};
$('next').onclick=()=>{stopMotion(); setStep(step+1);};
$('play').onclick=()=>{
    spinning=false;
    if (step===order.length) setStep(0);
    playing=!playing;
    refresh();
};

canvas.addEventListener('keydown',event=>{
    switch (event.key) {
        case 'ArrowRight': turn(yaw+.15,pitch); break;
        case 'ArrowLeft': turn(yaw-.15,pitch); break;
        case 'ArrowUp': turn(yaw,pitch+.12); break;
        case 'ArrowDown': turn(yaw,pitch-.12); break;
        case '+': case '=': magnify(1.2); break;
        case '-': magnify(1/1.2); break;
        case 'Home': resetCamera(); break;
        default: return;
    }
    event.preventDefault();
});
canvas.addEventListener('wheel',event=>{
    event.preventDefault();
    magnify(Math.exp(-event.deltaY*.001));
},{passive:false});

const pointers=new Map();
let tap=null;
const coordinates=event=>[event.clientX,event.clientY];
const span=()=>Math.hypot(...sub(...pointers.values()));
canvas.addEventListener('pointerdown',event=>{
    if (event.button!==0) return;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId,coordinates(event));
    tap=pointers.size===1 ? coordinates(event) : null;
    stopMotion();
    refresh();
});
canvas.addEventListener('pointermove',event=>{
    if (!pointers.has(event.pointerId)) return;
    const point=coordinates(event);
    const delta=sub(point,pointers.get(event.pointerId));
    const distance=pointers.size===2 ? span() : 0;
    pointers.set(event.pointerId,point);
    if (tap && Math.hypot(...sub(point,tap))>5) tap=null;
    if (distance>0) magnify(span()/distance);
    if (!tap && pointers.size===1) {
        yaw+=delta[0]*.009;
        pitch=clamp(pitch+delta[1]*.009,-1.45,1.45);
        updateAngles();
        requestDraw();
    }
});
canvas.addEventListener('pointerup',event=>{
    if (!pointers.delete(event.pointerId) || !tap || !buffers.groups) return;
    tap=null;
    const rect=canvas.getBoundingClientRect();
    const x=Math.floor((event.clientX-rect.left)*canvas.width/rect.width);
    const y=Math.floor((event.clientY-rect.top)*canvas.height/rect.height);
    if (x<0 || y<0 || x>=canvas.width || y>=canvas.height) return;
    const pixel=y*canvas.width+x;
    if (mode==='nets') {
        nets.pick(buffers.faceIds[pixel]-1);
        return;
    }
    const id=buffers.groups[pixel]-1;
    if (id>=0 || mode!=='assemble') choose(id,true);
});
for (const type of ['pointercancel','lostpointercapture']) canvas.addEventListener(type,event=>{
    pointers.delete(event.pointerId);
    tap=null;
});

new ResizeObserver(resize).observe(canvas);
resize();
refresh();
