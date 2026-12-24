"""Stock RE4R motion sampling and rigid weapon joint binding. All game inputs are read-only."""
from pathlib import Path
import os, functools, hashlib
from dataclasses import dataclass
import numpy as np
from . import models
from file_handlers.motion.decode import read_file
from file_handlers.motion.pose import MotionSampler,Rig

BANK='natives/stm/_chainsaw/animation/ch/cha0/motlist/cha0_wp5000h.motlist.663'
JACK='natives/stm/_chainsaw/animation/ch/chc0/motlist/0th/chc0_jack_pl_0th_com.motlist.663'
WEAPON='natives/stm/_chainsaw/character/wp/wp50/wp5003/00/wp5003_00.mesh.221108797'
SWINGS=('0630_attack_1st','0640_attack_2nd','0650_attack_3rd')
@functools.lru_cache(1)
def archive():
    from file_handlers.pak.reader import CachedPakReader
    if not os.environ.get('RE4R_GAME'):raise ValueError('请设置 RE4R_GAME 环境变量')
    game=Path(os.environ['RE4R_GAME'])
    paks=sorted(game.glob('re_chunk_000*.pak'))
    if not paks:raise ValueError('找不到原版资源。请指定 RE4R_GAME 或 RE4R_STM。')
    return CachedPakReader.from_paks([str(p) for p in paks],game='RE4')
def data(path):
    if os.environ.get('RE4R_STM'):
        source=Path(os.environ['RE4R_STM'])/path.removeprefix('natives/stm/')
        if source.is_file():return source.read_bytes()
    from .events import original_resource
    raw=original_resource(path.removeprefix('natives/stm/'))
    if raw is None:raise ValueError('原版资源不可用 '+Path(path).name)
    return raw

@functools.lru_cache(2)
def motion_bank(path):
    raw=data(path)
    bank=read_file(raw)
    rig=Rig.of_skeleton(next(e.item.skeleton for e in bank.entries if getattr(e.item,'skeleton',None)))
    return bank,rig,hashlib.sha256(raw).hexdigest()

@functools.lru_cache(6)
def sample_clip(name,path=BANK):
    bank,rig,digest=motion_bank(path)
    motion=bank.entries[name].item if isinstance(name,int) else next((e.item for e in bank.entries if e.item and e.item.name.endswith('_'+name)),None)
    if motion is None or getattr(motion,'fps',None)!=60 or not 1<=motion.end_frame<=900:raise ValueError('不支持该 MOT')
    sampler=MotionSampler(motion)
    rows,slots=rig.bind(sampler.hashes)
    poses=[]
    for frame in range(int(motion.end_frame)+1):
        values,mask=sampler.sample(frame)
        posed=[v.copy() for v in rig.base]
        for j in range(3):
            active=mask[j][slots]
            posed[j][rows[active]]=values[j][slots[active]]
        poses.append(rig.models(rig.locals(posed,rows)))
    world=np.array(poses)
    if not np.isfinite(world).all():raise ValueError('无效骨骼变换')
    world.flags.writeable=False
    return motion,rig,world,digest

@functools.lru_cache(4)
def weapon(number='5003'):
    if number not in ('5000','5001','5003','5006'):raise ValueError('不支持的武器')
    raw=data(WEAPON.replace('5003',number))
    class Source:
        def get(self,key,ext):return raw
    res=models.Resources(Source())
    key=f'wp{number}_00.mesh'
    mesh=res.resource(key)
    if not mesh or mesh.names[-3:]!=['root','_00','_100'] or mesh.bone_remap_indices!=[1]:
        raise ValueError('需要 WP5003 的 root / _00 武器骨')
    rest=np.array(mesh.world_matrices,np.float32).reshape(-1,4,4).transpose(0,2,1)
    pieces=[(v,ix) for group in res.geometry(key)[:1] for v,ix,_ in group]
    points=np.concatenate([v[:,:3] for v,ix in pieces])
    tip=points[np.argmax(points[:,2])]
    return pieces,tip,rest,hashlib.sha256(raw).hexdigest()

# Estimated from a separate 1101 recording. Only grip correction, not camera or playback rate,
# transfers to the three ordinary swings. The mesh length always comes from the weapon.
CALIBRATION=(-.086,-.022,.020,-.436,.023)
def mount(correct,fit=None):
    x,y,z,rx,ry=(fit if fit is not None else CALIBRATION) if correct else (-.078,-.03,0,0,0)
    axis=np.array([rx,ry,1.])
    axis/=np.linalg.norm(axis)
    side=np.cross([0.,1.,0.],axis)
    side/=np.linalg.norm(side)
    m=np.eye(4,dtype=np.float32)
    m[:3,:3]=np.stack([side,np.cross(axis,side),axis],axis=1)
    m[:3,3]=[x,y,z]
    return m

def gate(actions,first,stop):
    # User-supplied player commands take precedence at the same tick.
    return {0:'pause',first:'start',stop:'kill',**(actions or {})}

def merc(role,suffix='wp5000h'):
    return f'natives/stm/_mercenaries/animation/ch/{role}/motlist/{role}_{suffix}.motlist.663'
BANKS={'CHA0  ·  战斗刀':BANK,'CHA8  ·  战斗刀':merc('cha8'),'CHI2  ·  战斗刀':merc('chi2'),
       'CHI2  ·  刃臂':merc('chi2','f7_bladeh'),'CHI4  ·  战斗刀':merc('chi4'),'CHI5  ·  战斗刀':merc('chi5')}
for role in ('chd6','che2','chfa'):
    prefix='_anotherorder' if role=='chfa' else '_chainsaw'
    BANKS[role.upper()+'  ·  攻击']=f'natives/stm/{prefix}/animation/ch/{role}/motlist/{role}_attack.motlist.663'
@functools.lru_cache(16)
def choices(path):
    bank,rig,_=motion_bank(path)
    if not rig.names:raise ValueError('动作库没有骨骼')
    return [(j,m.name,int(m.end_frame)) for j,entry in enumerate(bank.entries)
            if (m:=entry.item) and getattr(m,'fps',None)==60 and 1<=m.end_frame<=900]
def joint_of(c):
    return next(((it.fields|it.extras).get('jointName','') for it in c.items if it.type=='ParentOptions'),'')


class Driver:
    def __init__(self,code,offset=0,correct=True,anchor='root',bank=BANK,owner=None,weapon_id="5003",registered=False):
        self.ref=code=='1101'
        self.bank=JACK if self.ref else bank
        name=code if isinstance(code,int) else '1101_knife_stealth_kill_B' if self.ref else next(k for k in SWINGS if k.startswith(code))
        m,self.rig,poses,self.digest=sample_clip(name,self.bank)
        self.code=code if isinstance(code,str) else next((x for x in m.name.split('_') if x.isdigit()),str(code))
        self.has_weapon='wp5000h' in bank
        self.name=m.name
        self.correct=correct
        self.index={k:i for i,k in enumerate(self.rig.names)}
        self.last=len(poses)-1
        self.window=(41,57) if self.ref else (0,self.last)
        self.timed=False
        if not self.ref:
            keys=[prop for seq in m.sequences if getattr(seq,'clip',None) and seq.clip.roots
                  for node in seq.clip.roots[0].children if node.name.endswith('MotionColliderTrack')
                  for prop in node.properties if prop.name=='KeyNameForm' and prop.keys and 0<=prop.begin_frame<prop.end_frame<=self.last+1]
            if keys:
                key=next((p for p in keys if p.keys[0].value=='KnifeAttackCombo'),keys[0])
                self.window=(int(key.begin_frame),min(self.last,int(key.end_frame)))
                self.timed=True
        self.first=max(0,min(self.last-1,self.window[0]+offset))
        self.stop=min(self.last+1,self.first+self.window[1]-self.window[0]+6)
        self.weapon_id=weapon_id
        self.parts,tip,rest,self.weapon_digest=weapon(weapon_id)
        self.world=poses.copy()
        self.registered=registered and self.ref and correct and weapon_id=='5000'
        fit=None
        if self.registered:
            # The grapple EFX already contains MOT-relative delays, including F55/F60.
            self.first=max(0,offset)
            self.stop=self.last+1
            import json
            data=json.loads(Path(__file__).with_name('registration.json').read_text(encoding='utf8'))
            self.registration=data['params']
            self.pan_keys=data['late_frames'],np.array(data['late']).T
            fit=self.registration[9:14]
            # Resample a continuous 60-Hz window. Interpolate back to unwarped
            # time over eight ticks at either edge, avoiding a jump on seeks.
            frames=np.arange(len(poses))
            sample=np.interp(frames,[0,33,41,60,68,self.last],[0,33,data['clock'][0],data['clock'][-1],68,self.last])
            k=np.minimum(self.last-1,sample.astype(int))
            self.world[:]=poses[k]+(poses[k+1]-poses[k])*(sample-k)[:,None,None,None]
            u,_,vt=np.linalg.svd(self.world[33:69,:,:3,:3])
            self.world[33:69,:,:3,:3]=u@vt
        # One constant camera pivot, so root travel within the swing survives.
        self.humanoid=set(motion_bank(BANK)[1].names)-{'Null_Offset'} <= set(self.index)
        pivot=poses[sum(self.window)//2,self.index.get('Hip',0),:3,3].copy()
        if self.humanoid:pivot[1]=0
        self.pivot=pivot
        self.world[:,:,:3,3]-=pivot
        if owner:
            matrices=np.array([owner(f) for f in range(self.last+1)],np.float32).reshape(-1,4,4).transpose(0,2,1)
            self.world[:]=matrices[:,None]@self.world
        self.target=None
        if self.registered:
            from types import SimpleNamespace
            _,rig,other,_=sample_clip('1101_knife_stealth_kill_B',JACK.replace('jack_pl','grapple'))
            matched=other[k]+(other[k+1]-other[k])*(sample-k)[:,None,None,None]
            u,_,vt=np.linalg.svd(matched[:,:,:3,:3])
            matched[:,:,:3,:3]=u@vt
            matched[:,:,:3,3]-=pivot
            if owner:matched=matrices[:,None]@matched
            self.target=SimpleNamespace(index={v:i for i,v in enumerate(rig.names)},world=matched.astype(np.float32))
        self.hand=self.world[:,self.index.get('R_Hand',0)]
        self.wep=self.world[:,self.index.get('R_Wep',0)]
        self.root=self.wep@mount(correct,fit)@rest[0]
        self.blade=self.root@np.linalg.inv(rest[0])@rest[1]
        self.tips=self.blade[:,:3,3]+self.blade[:,:3,:3]@tip
        self.anchor=anchor
        tip_pose=self.root.copy()
        tip_pose[:,:3,3]=self.tips
        from ..editor.owner import CastJoints
        names=self.rig.names
        pose=self.world
        if self.has_weapon:
            names=(*names,'@weapon','@tip','_00')
            pose=np.concatenate((pose,self.root[:,None],tip_pose[:,None],self.blade[:,None]),axis=1)
        if self.target:
            names=(*names,*('CHC0/'+name for name in self.target.index))
            pose=np.concatenate((pose,self.target.world),axis=1)
        self.poses=pose
        self.joints=CastJoints(names,pose,None,{k:('L' if k[0]=='R' else 'R')+k[1:] for k in names if k.startswith(('R_','L_'))})

        self.parent=self.world[:,self.index[anchor]].copy() if anchor in self.index and anchor!='root' else self.root.copy()
        if not self.has_weapon and anchor not in self.index:self.parent=self.world[:,0].copy()
        if not self.has_weapon and anchor=='root':self.parent=self.world[:,self.index.get('root',0)].copy()
        if anchor=='tip':self.parent[:,:3,3]=self.tips
        self.owners=[tuple(v.T.ravel().tolist()) for v in self.parent]
    def __call__(self,f):
        return self.owners[min(max(0,int(f)),self.last)]
    def actions(self,actions):
        return gate(actions,self.first,self.stop)
