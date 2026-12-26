"""User-selected final HLSL pass. Never load executable shaders from an EFX."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from PySide6.QtGui import QImage
from file_handlers.mmtr import light_passes as lp
from file_handlers.mmtr.resident import Resident, RENDER_TARGET
from .level import StagePasses

PRESETS={
    '原色':'return rgb;',
    '剪影 · 角色分离':"""float y = luma(rgb);
float ink = step(timing.z, y * fx.w + actor * 0.19);
float paper = 0.06 + 0.11 * ink;
return lerp(paper.xxx, lerp(0.048, 0.96, ink).xxx, actor);""",
    '反相刀光':"""float cut = step(timing.z, luma(rgb) * fx.w);
float d = abs(uv.y - 0.48 + (uv.x - 0.5) * 0.43);
float streak = 1.0 - smoothstep(0.001, 0.014, d);
return lerp((1.0-cut).xxx, float3(1,0.8,0.42),streak);""",
    '角色遮罩':'return actor.xxx;',
    '线性深度':'return (1.0 / (1.0 + 0.15 * depth * fx.w)).xxx;',
    '边缘':'float d = length(float2(ddx(depth), ddy(depth)));\nreturn lerp(rgb, 0.01.xxx, smoothstep(0.02,0.09,d * fx.w));',
}
TEMPLATE=Path(__file__).with_name('screen.hlsl').read_text(encoding='utf8')

def source_for(body):
    if not body.strip() or len(body)>16384 or '#' in body:
        raise ValueError('请输入不含预处理指令的 HLSL 函数体，上限 16 KiB。')
    return TEMPLATE.replace('// BODY',
        'float3 effect(float3 rgb, float2 uv, float depth, float actor){\n#line 1\n'+body+'\n}\n')

@dataclass
class Filter:
    body:str='return rgb;'
    enabled:bool=False
    ev:float=0.
    auto:bool=False
    ao:float=0.
    focus:float=3.6
    aperture:float=0.
    aa:bool=False
    motion:float=0.
    mix:float=1.
    gain:float=1.
    threshold:float=.47
    issue:str=''
    _history:object=field(default=None,repr=False)
    device:object=field(default=None,repr=False)
    fullscreen=StagePasses.fullscreen

    def apply(self,body):
        lp._compiled(source_for(body),'ps_5_0')
        self.body=body
        self.clear()
        self.issue=''

    def clear(self):
        self._history=None
        if self.device is not None:
            self.device.close()
            self.device=None

    def render(self,scene,image,tick):
        img=image.convertToFormat(QImage.Format_RGBA8888)
        size=w,h=img.width(),img.height()
        raw=bytes(img.constBits())
        past=self._history
        key=(id(scene),size,scene.level,getattr(scene,'room_code',None),self.body)
        previous=None
        if self.motion and past and past[0]==key:
            if past[1]+1==tick:previous=past[2]
            elif past[1]==tick:previous=past[3]
        valid=previous is not None
        exposure=2.**self.ev
        if self.auto:
            grid=np.frombuffer(raw,'u1').reshape(h,w,4)[::max(h//64,1),::max(w//64,1),:3]
            exposure*=float(np.clip(95./max(1.,np.mean(grid)),.5,2.8))
        data=np.zeros((h,w,2),np.float32)
        data[:,:,0]=250.
        if scene.depth is not None:
            np.divide(scene.zoom*3.6*min(h,w*.77),scene.depth,
                      out=data[:,:,0],where=scene.depth>1e-6)
        mask=scene.actor_mask
        if mask is not None:
            data[:,:,1]=mask.reshape(h,mask.shape[0]//h,w,mask.shape[1]//w).mean((1,3))
        params=np.float32([w,h,1/w,1/h,exposure,self.ao,self.focus,self.aperture,
                          self.aa,self.motion,self.mix,self.gain,tick,tick/60.,self.threshold,valid])
        if self.device is None:self.device=Resident(True)
        dev=self.device
        owned=[]
        def texture(fmt,flags,content=None):
            handle=dev.texture(fmt,size,flags,content)
            owned.append(handle)
            return handle
        try:
            color=texture(28,0,raw)
            depth=texture(16,0,data.tobytes())
            prev=texture(28,0,previous) if valid else color
            target=texture(28,RENDER_TARGET)
            cb=dev.buffer(params.tobytes())
            owned.append(cb)
            dev.pending.append(self.fullscreen(source_for(self.body),
                [(28,color),(16,depth),(28,prev)],(28,target),size,cb))
            pixels=dev.flush([target])[0]
            self._history=(key,tick,raw,previous) if self.motion else None
            self.issue=''
            return QImage(pixels,w,h,w*4,QImage.Format_RGBA8888).copy()
        finally:
            dev.release(owned)
