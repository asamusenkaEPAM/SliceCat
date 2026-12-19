// Paper coordinates are millimetres from the upper left of each A4 sheet.
// Face indices are local to a part on paper, global in the OBJ picking buffer.
function indexNets(mesh,nets) {
    const ids=nets.map(()=>[]);
    const local=mesh.faces.map(({group},index)=>ids[group].push(index)-1);
    return {ids,local};
}

function netAngles(mesh,highlight) {
    // A slight oblique view keeps a box-shaped part recognisably 3D. Looking
    // along the shared edge preserves equal visibility of both sides of a seam.
    const normals=highlight.map(i=>mesh.faces[i].normal);
    const front=unit(normals.reduce(add,[0,0,0]));
    const tilt=normals.length===2 ? unit(cross(...normals)) : [.8,-.5,.65];
    const [x,y,z]=unit(add(front,mul(tilt,.28)));
    return [Math.atan2(x,-y),Math.asin(clamp(z,-1,1))];
}

function netBounds(net) {
    const points=net.faces.flat().concat(net.seams.flatMap(s=>s.tab));
    const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
    const x=Math.min(...xs), y=Math.min(...ys);
    return [x-5,y-5,Math.max(...xs)-x+10,Math.max(...ys)-y+10];
}

function createNetViewer() {
    const {ids,local}=indexNets(mesh,netData);
    const sheet=$('sheet'), parts=$('netPart'), items=$('netItem');
    const pages=[...new Set(records.map(r=>r.page))].sort((a,b)=>a-b);
    let page=0, group=-1, item='', isolated=false, enlarged=false, highlight=[];
    const pageButtons=new Map();
    const svg=(parent,tag,attrs={},text='')=>{
        const element=document.createElementNS('http://www.w3.org/2000/svg',tag);
        for (const [key,value] of Object.entries(attrs)) element.setAttribute(key,value);
        if (text) element.textContent=text;
        parent.append(element);
        return element;
    };

    function drawPart(i) {
        const net=netData[i];
        const layer=svg(sheet,'g',{'data-group':i});
        const [x,y]=net.origin;
        const transform=net.rotated ? 'matrix(0 -1 1 0 '+x+' '+y+')' : 'translate('+x+' '+y+')';
        net.faces.forEach((points,f)=>{
            const id=ids[i][f], entry=textureData[id];
            if (entry) {
                const clip=svg(layer,'clipPath',{id:'panel'+id});
                svg(clip,'polygon',{points});
                const image=svg(layer,'g',{'clip-path':'url(#panel'+id+')',class:'coat'});
                const [u,v]=entry.lo, [a,b]=entry.hi;
                svg(image,'image',{x:u,y:-b,width:a-u,height:b-v,transform,
                    preserveAspectRatio:'none',href:entry.src});
            }
            svg(layer,'polygon',{points,'data-face':f,class:'panel',fill:'transparent'});
        });
        for (const points of net.folds) svg(layer,'polyline',{points,class:'fold'});
        for (const seam of net.seams) {
            const [p,q,r,s]=seam.tab;
            // The tab is inset at both ends of its hinge.
            const [a,b]=Math.hypot(...sub(seam.base[0],p))<Math.hypot(...sub(seam.base[1],p))
                ? seam.base : [...seam.base].reverse();
            svg(layer,'polygon',{points:seam.tab,'data-seam':seam.number,fill:'#e4efeb'});
            svg(layer,'polyline',{points:[a,p,s,r,q,b],class:'line'});
            svg(layer,'polyline',{points:[p,q],class:'fold'});
            svg(layer,'polyline',{points:seam.edge,class:'line'});
            svg(layer,'polyline',{points:seam.edge,'data-seam':seam.number,
                fill:'none',stroke:'transparent','stroke-width':2});
        }
        svg(layer,'g',{class:'marks','pointer-events':'none'});
        for (const {text,point,angle,size} of net.labels) {
            const attrs={class:'digits',transform:'translate('+point+') rotate('+angle+')','font-size':size};
            if (text.includes('.')) attrs['data-seam']=text;
            else attrs['pointer-events']='none';
            svg(layer,'text',attrs,text);
        }
    }

    function drawSheet() {
        sheet.replaceChildren();
        svg(sheet,'rect',{width:210,height:297,fill:'white',stroke:'#c6d3cd'});
        svg(sheet,'text',{x:15,y:15,'font-size':5.5,'font-weight':700},'SliceCat  /  Лист '+page);
        svg(sheet,'text',{x:195,y:15,'text-anchor':'end','font-size':4},'A4  ·  100%');
        records.forEach((part,i)=>{ if (part.page===page) drawPart(i); });
        svg(sheet,'text',{x:15,y:282,'font-size':3.6},'Сплошная линия — рез. Пунктир — сгиб. Соедините одинаковые номера.');
        for (const [n,button] of pageButtons) press(button,n===page);
    }

    function syncSheet() {
        const net=netData[group];
        const seam=net?.seams.find(s=>s.number===item);
        const faces=seam ? seam.faces : item!=='' ? [Number(item)] : [];
        highlight=faces.map(f=>ids[group][f]);
        sheet.classList.toggle('enlarged',enlarged);
        sheet.setAttribute('viewBox',enlarged && net ? netBounds(net).join(' ') : '0 0 210 297');
        for (const layer of sheet.querySelectorAll('[data-group]')) {
            const active=Number(layer.dataset.group)===group;
            layer.style.display=enlarged && !active ? 'none' : '';
            layer.style.opacity=active || !net ? 1 : .52;
            for (const panel of layer.querySelectorAll('.panel')) {
                panel.classList.toggle('chosen',active && (item==='' || faces.includes(Number(panel.dataset.face))));
            }
            for (const label of layer.querySelectorAll('.digits')) {
                label.classList.toggle('chosen',active && label.dataset.seam===item);
            }
            const marks=layer.querySelector('.marks');
            marks.replaceChildren();
            if (active && seam) {
                svg(marks,'polygon',{points:seam.tab,fill:'#ffb366',stroke:'#cd4d19','stroke-width':.6});
                svg(marks,'polyline',{points:seam.edge,class:'pair'});
            }
        }
        parts.value=String(group);
        items.replaceChildren(new Option('Все грани',''));
        items.disabled=!net;
        if (net) {
            net.faces.forEach((_,f)=>items.add(new Option('Грань '+(f+1),String(f))));
            net.seams.forEach(s=>items.add(new Option('Шов '+s.number,s.number)));
            items.value=item;
        }
        $('solo').disabled=$('focusNet').disabled=!net;
        $('focusNet').textContent=enlarged?'Весь лист':'Крупнее';
        press($('solo'),isolated);
        press($('wholeCat'),!isolated);
        $('netHint').textContent=seam ?
            'Шов '+item+' · Подогните оранжевый клапан и приклейте его изнутри к выделенному ребру с тем же номером.' :
            item ? 'Грань '+(faces[0]+1)+' выделена на листе и в 3D. Нажмите на клапан или номер, чтобы найти пару.' :
            'Выберите грань на коте или на листе. Нажмите на клапан или номер шва, чтобы найти пару.';
    }

    function select(i,value='',solo=false,fromScene=false,pageNumber=records[i]?.page || page) {
        stopMotion();
        group=selected=i;
        item=value;
        isolated=solo && i>=0;
        if (i<0) enlarged=false;
        if (page!==pageNumber) {
            page=pageNumber;
            drawSheet();
        }
        syncSheet();
        if (!fromScene) {
            zoom=1;
            [yaw,pitch]=highlight.length ? netAngles(mesh,highlight) : angles[group] || home;
        }
        refresh();
    }

    for (const n of pages) {
        const button=document.createElement('button');
        button.textContent=n;
        button.setAttribute('aria-label','Лист '+n);
        button.onclick=()=>select(-1,'',false,false,n);
        pageButtons.set(n,button);
        $('pages').append(button);
    }
    parts.add(new Option('Все детали','-1'));
    records.forEach(({name},i)=>parts.add(new Option((i+1)+'. '+name,String(i))));
    parts.onchange=()=>select(Number(parts.value),'',true);
    items.onchange=()=>select(group,items.value,true);
    $('solo').onclick=()=>select(group,item,true);
    $('wholeCat').onclick=()=>select(-1);
    $('focusNet').onclick=()=>{enlarged=!enlarged; syncSheet();};
    $('paperColor').disabled=!textureData.length;
    press($('paperColor'),!!textureData.length);
    $('paperColor').onclick=()=>{
        const off=sheet.classList.toggle('unpainted');
        press($('paperColor'),!off);
    };
    sheet.addEventListener('click',event=>{
        const node=event.target.closest('[data-face],[data-seam]');
        if (!node) return;
        select(Number(node.closest('[data-group]').dataset.group),node.dataset.seam ?? node.dataset.face,true);
    });
    return {
        open(i) { enlarged=false; select(i,'',false,false,records[i]?.page || pages[0]); },
        pick(id) {
            if (id>=0) select(mesh.faces[id].group,String(local[id]),isolated,true);
            else select(-1);
        },
        get solo() { return isolated; },
        get highlight() { return highlight; }
    };
}
