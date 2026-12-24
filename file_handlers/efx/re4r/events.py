"""RE4 resources, original container mapping and nested timeline instances."""
from pathlib import Path
from functools import lru_cache
import os
from ..document import EfxDocument

@lru_cache(1)
def readers():
    from .weapon_motion import archive
    from file_handlers.pak.reader import CachedPakReader
    try:
        core=archive()
        folder=Path(core.pak_file_priority[0]).parent/'dlc'
        extra=sorted(folder.glob('*.pak'))
        if not extra:return (core,)
        return core,CachedPakReader.from_paks(list(map(str,extra)),game='RE4')
    except (ValueError,OSError):return ()

def original_resource(name):
    if os.environ.get('RE4R_NO_PAK')=='1':return
    for reader in readers():
        entry=reader.get_file('natives/stm/'+name)
        if entry:return entry.read()

class EventGraph:
    def init_events(self,adapt):
        self.adapt=adapt
        self.parents={}
        self.track_ids={}
        self.trigger={}
        self.originals={}
        self.editable={}
        self.references={}
        self.external={}
        self.problems=[]
        self.events=[]
        self.event_positions={}
        self.gpu_owners={}
        self._ids={}
        self._next=len(self.original.effect.emitters)
        self._depth=0
        self._total=0
    def load_child(self,path):
        key=path.lstrip('@').replace('\\','/').casefold()
        if key not in self.external:
            self.external[key]=None
            try:
                if len(self.external)>128:raise ValueError('外部 EFX 超过 128 份')
                if not key.endswith('.efx'):raise ValueError('需要 RE4 EFX 路径')
                raw=self.assets.get(key,'3539837')
                if not raw:raise ValueError('找不到子特效')
                if len(raw)>32*1024*1024:raise ValueError('外部 EFX 过大')
                doc=EfxDocument.read(raw,3539837)
                effect=self.adapt(doc.effect)
                self.references[id(effect)]=key
                self.external[key]=effect
            except Exception as ex:
                self.problems.append(f'{key} · {ex}')
        return self.external[key]
    def describe(self,effect,*args,**kwargs):
        self._depth+=1
        self._total+=len(effect.emitters)
        try:
            if self._depth>12 or self._total>4096:raise ValueError('子特效嵌套过深或轨道过多')
            if sum(item.fields.get('maxParticles',0) for row in effect.emitters for item in row.items if item.type=='Spawn')>20000:
                raise ValueError('子特效容量超出预览限制')
            tracks=super().describe(effect,*args,**kwargs)
            for track in tracks:
                for launch in track.launches():
                    for why,path in launch.files:
                        self.problems.append(f'{why} · {path}')
            return tracks
        finally:self._depth-=1
    def record_layer(self,i,track):
        original=self.originals.get(id(track.container))
        if original is not None:self.editable[i]=original
    def active_runs(self,play,now,source=None):
        for run in play.runs:
            t=run.track
            if source is None:
                i=t.index
            else:
                # CPU instances of one child track share a draw layer. GPU age/slot state is per instance.
                gpu=run.emitter.gpu is not None
                parent,kind,action,ref,slot,idx=source
                key=(parent,id(t),id(run) if gpu else 0)
                if key not in self._ids:
                    self._ids[key]=self._next
                    self.parents[self._next]=parent
                    self.trigger[self._next]=(kind,action,ref,t.index,now)
                    self._next+=1
                i=self._ids[key]
            self.track_ids[id(t)]=i
            if t.launch or t.collide or t.branch:self.record_layer(i,t)
            yield run,i
            for launch,ctrl in ((t.launch,run.launcher),(t.branch,run.brancher),(t.collide,run.collider)):
                if launch is None or ctrl is None:continue
                for slot,inst in enumerate(ctrl.pool):
                    if not inst.active and inst.stamp!=now:continue
                    for idx,(child,(nested,_,outside)) in enumerate(zip(inst.plays,launch.plays)):
                        ref=self.references.get(id(nested),'') if outside else ''
                        kind=launch.item.type
                        action=launch.item.fields[self.rules['launch']['action']]
                        if inst.stamp==now and now not in self.paused:
                            self.events.append((now,i,kind,action,ref,slot))
                            if inst.owner is not None:
                                self.event_positions[len(self.events)-1]=tuple(inst.owner[12:15])
                        yield from self.active_runs(child,now,(i,kind,action,ref,slot,idx))
