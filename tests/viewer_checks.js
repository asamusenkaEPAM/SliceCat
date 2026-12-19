// Run the viewer's projection and rasterizer without a browser or GPU.
const {obj,records,nets}=JSON.parse(require('fs').readFileSync(0,'utf8'));
const assert=require('node:assert/strict');
const mesh=readMesh(obj);
const textureData=[],textureImages=[];
const buffers={};
const ctx={
    createImageData:(width,height)=>({width,height,data:new Uint8ClampedArray(width*height*4)}),
    putImageData:()=>{}
};
let width,height,canvas;
function render(mode,step,progress,expansion=0) {
    const offsets=assemblyPose(mode,step,progress,expansion);
    const world=mesh.vertices.map((v,i)=>offsets[mesh.groups[i]] ? add(v,offsets[mesh.groups[i]]) : null);
    const axes=cameraAxes(...(mode==='explode' ? [.23,.24] : angles[order[step]-1] || home));
    const project=projection(world.filter(Boolean),axes,width,height,1);
    const points=world.map(v=>v ? project(v) : [0,0,0]);
    const visible=visibleFaces(mesh,offsets,axes,true);
    if (mode==='assemble' && step>0 && step<9 && progress<.95)
        glueFaces(order[step]-1,records,offsets,project,points,visible,axes[2]);
    const groups=drawTexture(points,{faces:visible,buffers});
    const ids=new Set(groups);
    ids.delete(0);
    return {ids,highlight:buffers.pixels.includes(packed('#ff833d')>>>0)};
}
assert.deepEqual([...order].sort(),[1,2,3,4,5,6,7,8,9]);
for ([width,height] of [[320,380],[800,600]]) {
    canvas={width,height};
    const all=render('explode',0,0,1);
    assert.equal(all.ids.size,9);
    for (let step=0;step<order.length;step++) {
        const active=order[step];
        const initial=assemblyPose('assemble',step,0,0);
        const end=assemblyPose('assemble',step,1,0);
        assert.equal(initial.filter(Boolean).length,step+1);
        if (step>0) assert.ok(order.slice(0,step).includes(records[active-1].support));
        for (const offset of end.filter(Boolean)) assert.equal(Math.hypot(...offset),0);
        const {ids,highlight}=render('assemble',step,0);
        assert.ok(ids.has(active));
        assert.equal(highlight,step>0);
        for (const id of ids) assert.ok(order.slice(0,step+1).includes(id));
    }
    render('model',9,1);
    const model=buffers.pixels.slice();
    assert.equal(render('assemble',9,1).highlight,false);
    assert.deepEqual(buffers.pixels,model);
}
// Both triangles cover the same pixels. The frontmost one wins regardless of draw order.
const triangles=[[0,0,4],[32,0,4],[0,32,4],[0,0,1],[32,0,1],[0,32,1]];
const near={ids:[0,1,2],group:4,texture:7,color:packed('#804020'),shade:.5};
const far={ids:[3,4,5],group:0,texture:0,color:packed('#abcdef')};
for (const faces of [[near,far],[far,near]]) {
    const ids=drawTexture(triangles,{faces,buffers});
    assert.equal(ids[width+1],5);
    assert.equal(buffers.faceIds[width+1],8);
    assert.equal(buffers.faceIds[width*40],0);
    assert.equal(buffers.pixels[width+1],packed('#402010')>>>0);
    assert.equal(ids[width*40],0);
}

// Every panel is selectable on its own, even if hidden in the assembled model.
const index=indexNets(mesh,nets);
width=320; height=275; canvas={width,height};
for (const [group,net] of nets.entries()) {
    const [x,y,w,h]=netBounds(net);
    const offsets=nets.map((_,i)=>i===group?[0,0,0]:null);
    const corners=mesh.vertices.filter((_,i)=>mesh.groups[i]===group);
    const panels=net.faces.map((face,f)=>{
        for (const [u,v] of face) assert.ok(u>x && u<x+w && v>y && v<y+h);
        return [f];
    });
    for (const faces of panels.concat(net.seams.map(s=>s.faces))) {
        const highlight=faces.map(f=>index.ids[group][f]);
        const axes=cameraAxes(...netAngles(mesh,highlight));
        const project=projection(corners,axes,width,height,1,true);
        drawTexture(mesh.vertices.map(project),{faces:visibleFaces(mesh,offsets,axes,true),buffers,highlight});
        for (const id of highlight) {
            assert.ok(buffers.faceIds.includes(id+1));
            assert.equal(mesh.faces[id].group,group);
            assert.ok(faces.includes(index.local[id]));
        }
        assert.ok(buffers.pixels.includes(0xff2063eb));
    }
}
