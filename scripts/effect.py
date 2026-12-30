"""Eight by six photo mosaic. Each cell has a timed plate index."""
import json
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageColor,ImageChops,ImageOps

@lru_cache(maxsize=1)
def setup(a):
    grid=Image.new('L',(960,720));d=ImageDraw.Draw(grid)
    for k in range(1,8):d.line((k*120-1,0,k*120-1,720),192,2)
    for k in range(1,6):d.line((0,k*120-1,960,k*120-1),192,2)
    y,x=np.ogrid[:720,:960]
    radius=np.hypot(x-201.6,y-244.8)/192
    glow=np.stack([np.interp(radius,[0,.09,.16,1],a) for a in [[255,255,144,0],[251,255,98,0],[209,198,49,0]]],axis=2)
    return json.loads((a/'plan.json').read_text()),grid,Image.fromarray(glow.astype('uint8'))

def ease(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)

# Normalized focal points by composition slot. The viewport remains inside each replacement.
FOCUS=((.5,.5),(.5,.5),(.553,.5),(.5,.5),(.5,.633),(.556,.5),(.567,.5),(.5,.692),(.5,.5),(.5,.5))
cache={}
def plate(k,images):
    if k in cache:return cache[k]
    if k<0:
        src=images[-k-1];u,v=src.size;ax,ay=FOCUS[-k-1]
        c=min(u,v);l=max(0,min(u-c,u*ax-c/2));t=max(0,min(v-c,v*ay-c/2))
        cache[k]=src.resize((120,120),Image.Resampling.LANCZOS,(l,t,l+c,t+c))
        return cache[k]
    src=images[k%10];im=Image.new('RGB',(960,720))
    x,y,w,h={14:(120,120,720,600),16:(0,0,480,720),15:(480,0,480,720)}.get(k,(360,240,240,240) if k>=30 else (0,0,960,720))
    z=1.22 if k>=30 else 1;ax,ay=(.55,.47) if k>=30 else FOCUS[k%10]
    u,v=src.size;m=max(w/u,h/v)*z
    a,b=w/m,h/m
    l=min(u-a,max(0,u*ax-a/2));t=min(v-b,max(0,v*ay-b/2))
    im.paste(src.resize((w,h),Image.Resampling.LANCZOS,(max(0,l),max(0,t),min(u,l+a),min(v,t+b))),(x,y))
    if k in [12,22,26,39,36]:
        tint={12:['234599','714d86','061e58'],26:['f6cf9c','fc7139','c55631']}.get(k,['ffcc86','f99748','8e3634'])
        colors=np.array([ImageColor.getrgb('#'+s) for s in tint],dtype=np.float32)
        gr=np.stack([np.interp(np.arange(720),[0,360,719],c) for c in colors.T],axis=1)[:,None,:].astype('f')/255
        v=np.asarray(im,dtype='f')/255
        result=np.where(gr<=.5,2*gr*v,1-2*(1-gr)*(1-v))
        a=.8 if k==12 else .56
        im=Image.fromarray(np.clip((result*a+v*(1-a))*255,0,255).astype('uint8'))
    cache[k]=im
    return im

def render(f,images,cfg,assets):
    timeline,grid,glow=setup(assets)
    out=Image.new('RGB',(960,720))
    sunset=ease((f-254)/44)
    for j,k in enumerate(timeline[f]):
        x,y=j%8*120,j//8*120
        box=(x,y,x+120,y+120)
        tile=plate(k,images)
        if k>=0:tile=tile.crop(box)
        if k==12 and sunset:tile=Image.blend(tile,plate(22,images).crop(box),sunset)
        out.paste(tile,(x,y))
    if f>=264:out=Image.blend(out,ImageChops.screen(out,glow),ease((f-264)/10))
    alpha=.53*ease((f-3)/7)*(1-ease((f-283)/13))
    if alpha:out.paste('#16110f',(0,0,960,720),grid.point(lambda p:p*alpha))
    return out
