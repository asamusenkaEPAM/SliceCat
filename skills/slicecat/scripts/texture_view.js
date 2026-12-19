// Rasterize at device resolution. A shared pixel-centre convention and depth
// buffer handle both coplanar fan diagonals and partially occluded components.
function drawTexture(projected, scene = {}) {
    const w = canvas.width, h = canvas.height;
    const cache = scene.buffers || {};
    if (cache.frame?.width !== w || cache.frame?.height !== h) {
        cache.frame = ctx.createImageData(w,h);
        cache.pixels = new Uint32Array(cache.frame.data.buffer);
        cache.depth = new Float32Array(w*h);
        cache.groups = new Uint8Array(w*h);
        cache.faceIds = new Uint16Array(w*h);
    }
    const {frame,pixels,depth,groups,faceIds} = cache;
    pixels.fill(0);
    depth.fill(-Infinity);
    groups.fill(0);
    faceIds.fill(0);
    const points = projected.map(([x,y,z])=>[x*w/width,y*h/height,z]);
    for (const face of scene.faces || faces) {
        const entry = textureData[face.texture], image = textureImages[face.texture];
        const solid = face.color ?? (image?.naturalWidth && image.complete ? null : 0xffe5eeef);
        if (solid === null && !entry.pixels) {
            const surface = document.createElement('canvas');
            surface.width=image.width; surface.height=image.height;
            const paint = surface.getContext('2d');
            paint.drawImage(image,0,0);
            entry.pixels = new Uint32Array(paint.getImageData(0,0,image.width,image.height).data.buffer);
            entry.uv = entry.xy.map(([x,y])=>[(x-entry.lo[0])/(entry.hi[0]-entry.lo[0])*image.width,
                (entry.hi[1]-y)/(entry.hi[1]-entry.lo[1])*image.height]);
        }
        for (let i=1;i+1<face.ids.length;i++) {
            const indices = [0,i,i+1];
            const [a,b,c] = indices.map(j=>points[face.ids[j]]);
            const [s,t,u] = solid === null ? indices.map(j=>entry.uv[j]) : [];
            const shade = face.shade ?? 1;
            const faceId = (face.texture ?? -1)+1;
            const highlighted = scene.highlight?.includes(face.texture);
            const dx=b[0]-a[0], dy=b[1]-a[1], ex=c[0]-a[0], ey=c[1]-a[1];
            const det=dx*ey-dy*ex;
            if (Math.abs(det)<1e-8) continue;
            const xmin=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0])));
            const xmax=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
            const ymin=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1])));
            const ymax=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
            for(let y=ymin;y<=ymax;y++) for(let x=xmin;x<=xmax;x++) {
                const px=x+.5-a[0], py=y+.5-a[1];
                const v=(px*ey-py*ex)/det, q=(dx*py-dy*px)/det, r=1-v-q;
                if(Math.min(r,v,q)<-1e-9) continue;
                const j=y*w+x, z=r*a[2]+v*b[2]+q*c[2];
                if(z<depth[j]) continue;
                let color = solid;
                if (solid === null) {
                    const tx=Math.max(0,Math.min(image.width-1,Math.floor(r*s[0]+v*t[0]+q*u[0])));
                    const ty=Math.max(0,Math.min(image.height-1,Math.floor(r*s[1]+v*t[1]+q*u[1])));
                    color=entry.pixels[ty*image.width+tx];
                }
                const red=Math.min(255,Math.round((color&255)*shade));
                const green=Math.min(255,Math.round(((color>>>8)&255)*shade));
                const blue=Math.min(255,Math.round(((color>>>16)&255)*shade));
                pixels[j]=highlighted ?
                    0xff000000|(((blue+57)>>1)<<16)|(((green+137)>>1)<<8)|((red+255)>>1) :
                    0xff000000|(blue<<16)|(green<<8)|red;
                groups[j]=face.group+1;
                faceIds[j]=faceId;
                depth[j]=z;
            }
        }
    }
    // Outline the visible silhouette only, including partial occlusion.
    if (scene.selected >= 0 || scene.highlight?.length) {
        const ids = scene.highlight?.length ? faceIds : groups;
        const radius = Math.max(1,Math.round(2*w/width));
        for (let y=radius;y<h-radius;y++) for (let x=radius;x<w-radius;x++) {
            const i=y*w+x;
            const id=ids[i];
            if (!id || (ids===faceIds ? !scene.highlight.includes(id-1) : id!==scene.selected+1)) continue;
            if (ids[i-radius] !== id || ids[i+radius] !== id ||
                ids[i-radius*w] !== id || ids[i+radius*w] !== id) pixels[i]=0xff2063eb;
        }
    }
    ctx.putImageData(frame,0,0);
    return groups;
}
