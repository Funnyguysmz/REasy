"""RE4R EFX editor panel with CPU and Direct3D 11 preview."""
from .stage import *
from PySide6.QtCore import QTimer,QSignalBlocker
from PySide6.QtGui import QKeySequence,QShortcut
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QPushButton,QComboBox,QCheckBox,
    QFileDialog,QMessageBox,QColorDialog,QHBoxLayout,QVBoxLayout,QSizePolicy,QDoubleSpinBox,QSpinBox)
from file_handlers.efx.efx_handler import EfxHandler
from file_handlers.efx.editor.efx_editor import EfxEditor
from file_handlers.efx.edits import set_fields
from file_handlers.clip.editor.transport import Transport
from ui.styles import apply_theme,get_color_scheme
import traceback
DEMO=[('踢击烟尘','smoke_kick_0000',6,4),('刀击火花','knife_hit_0000',5,5),('枪口焰','muzzle_0001',2,11),('消散黑烟','ao_chfa_0002_vanish_0100',15,1)]
DEMO.extend([('刀刃残影','wp5003_knife_0000',12,1),('斩击火花','spark_knife_slash_0000',5,5),('挥刀光晕','slash_knife_0000',8,1)])
DEMO.extend([('木屑冲击','knife_hit_0004',10,4),('木屑与火星','knife_hit_0005',11,8),
             ('液体飞溅','knife_hit_0002',7,2),('刀击飞溅','blood_knife_slash_0000',5,9)])
DEMO.extend([('GPU 烟尘','334_00_vanish_0002',22,3),('GPU 碎石','334_00_vanish_0001',82,0),
             ('GPU 格挡','knife_parry_0000',6,1),('GPU 消散','csa145_s00_vanish_0000',18,4)])
def setup():
    app=QApplication.instance() or QApplication(sys.argv[:1])
    fonts()
    app.setStyle('Fusion')
    app.setFont(font(13))
    apply_theme(app,get_color_scheme('#52c9b0'))
    return app
def bar(layout):
    row=QHBoxLayout()
    row.setContentsMargins(8,4,8,4)
    row.setSpacing(7)
    layout.addLayout(row)
    return row
def button(row,text,call):
    b=QPushButton(text)
    b.clicked.connect(lambda _=False:call())
    row.addWidget(b)
    return b
class Host(EfxHandler):
    def __init__(self,path):
        super().__init__()
        self.filepath=str(path)
        self.assets=Assets(path)
        if not self.filepath.lower().endswith('.efx.3539837'):raise ValueError('只读取 .efx.3539837 文件')
        self.raw=path.read_bytes()
        if not self.can_handle(self.raw):raise ValueError('EFX 文件头错误')
        self.read(self.raw)
        if self.document.write()!=self.raw:raise ValueError('原文件未通过逐字节回写检查')
    def resolve_resource(self,path):
        suffix={'uvs':'7','tex':'143221013','mesh':'221108797','mdf2':'32','efx':'3539837'}.get(path.lower().rsplit('.',1)[-1])
        raw=self.assets.get(path,suffix) if suffix else None
        return (path+'.'+suffix,raw) if raw else None
class Canvas(QWidget):
    def __init__(self,state):
        super().__init__()
        self.playback=state.playback
        self.scene=None
        self.problem=''
        self.setMinimumHeight(135)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self.playback.frame_changed.connect(lambda _:self.update())
        self.setToolTip('左键旋转   ·   右键平移   ·   滚轮缩放   ·   双击复位')
    def paintEvent(self,event):
        p=QPainter(self)
        try:
            if not self.scene:
                p.fillRect(self.rect(),QColor('#14191f'))
                p.setPen(QColor('#ffbb94'))
                p.drawText(self.rect().adjusted(24,12,-24,-12),Qt.AlignCenter|Qt.TextWordWrap,self.problem)
                return
            s=self.scene
            f=int(self.playback.frame)
            try:n=s.draw(p,self.width(),self.height(),f)
            except Exception as ex:
                self.problem=str(ex)
                p.fillRect(self.rect(),QColor('#14191f'))
                p.setPen(QColor('#ffbb94'))
                p.drawText(self.rect().adjusted(20,20,-20,-20),Qt.AlignCenter|Qt.TextWordWrap,
                           '绘制失败，可切换快速模式或检查本机资源。'+str(ex)[:300])
                return
            self.problem=getattr(getattr(s,'screen',None),'issue','')
            p.setFont(font(12,True,True))
            p.setPen(QColor('#273746' if s.light else '#b2cbd6'))
            if s.gpu_layers:
                ng=sum(map(len,gpu.visible(s,f).values()))
                api='D3D12 MMTR' if s.mesh_submitted else 'D3D12 + 11' if s.fx_drawn.intersection(s.gpu_layers) else 'D3D11'
                p.drawText(15,23,f'{api}   /   {f:03} F    GPU {ng}     CPU {max(0,n-ng)}')
            else:p.drawText(15,23,f'CPU   /   {f:03} F    {n:02} LIVE')
            if s.distortions and s.distort and s.focus is None and not s.points:
                p.drawText(15,59 if s.models else 42,f'DIST   /   {s.refracted:,} SAMPLES')
            if s.sim.driver:
                d=s.sim.driver
                p.drawText(15,61,f'MOT {d.code}   /   {d.anchor}   /   60 Hz')
                if s.skinned:
                    label='MMTR' if s.native_mat and s.materials and not s.points else 'FAST'
                    if label=='MMTR' and s.native_fx:
                        p.drawText(15,99,f'VSDF  /  {len(s.fx_drawn):02} layers' + (f'  /  fallback {len(s.fx_fallback)}' if s.fx_fallback else '') + ('  /  error' if getattr(s,'fx_errors',[]) or s.sim.fx_failures else ''))
                    p.drawText(15,80,f'{label}  /  WP{d.weapon_id}' + ('   HIT' if s.hit else ''))
            if s.models:
                count=sum(len(batch) for i,batch in s.sim.meshes[min(max(f,0),s.last)].items() if i in s.models and s.visible(i))
                if s.focus is not None:count=n
                p.drawText(15,42,f'MESH  /   {count if s.show_mesh else 0:03}     '+('WIRE' if s.points else 'MDF2' if s.materials else 'CLAY'))
            if s.camera_track is not None:
                from .camera_motion import sample_index
                i=sample_index(s.camera_track,f,s.camera_frame)
                key=s.camera_track.frames[i]
                label=f'MCAM   F{i}   /   {s.camera_track.fps} Hz   /   {math.degrees(key.fov_rad):.2f} deg'
            else:label=f'{s.zoom:.2f}x   {math.degrees(s.yaw)%360:03.0f} deg'
            p.drawText(15,self.height()-13,label)
        finally:p.end()
    def mousePressEvent(self,event):
        self.setFocus()
        self.start=event.position()
        self.setCursor(Qt.ClosedHandCursor)
    def mouseReleaseEvent(self,e):self.setCursor(Qt.OpenHandCursor)
    def mouseMoveEvent(self,e):
        if not e.buttons() or not self.scene or self.scene.camera_track is not None or not hasattr(self,'start'):return
        d=e.position()-self.start
        self.start=e.position()
        s=self.scene
        if e.buttons()&Qt.RightButton:s.dx+=d.x();s.dy+=d.y()
        else:s.yaw+=d.x()*.009;s.pitch=max(-1.5,min(1.5,s.pitch+d.y()*.009))
        self.update()
    def wheelEvent(self,e):
        if self.scene and self.scene.camera_track is None:
            self.scene.zoom=min(12,max(.1,self.scene.zoom*1.15**(e.angleDelta().y()/120)))
            self.update()
    def mouseDoubleClickEvent(self,e):self.reset()
    def reset(self):
        if self.scene and self.scene.camera_track is None:self.scene.reset();self.update()
class Panel(QWidget):
    def __init__(self,ed):
        super().__init__()
        self.ed=ed
        from .screen import Filter
        self.screen=Filter()
        self.studio=None
        self.overrides={}
        self.room_choice='auto'
        self.free_efx=False
        self.supersample=False
        self.native_room=True
        self.calibrated=True
        self.reference_grade=False
        self.camera_track=None
        self.camera_frame=None
        self.camera_world=True
        self.room_solid=False
        self.offset_xyz=(0.,0.,0.)
        self.angle_offset=0.
        self.tl=ed.workbench.timeline
        self.tl.re4_shared=True
        self.tl.view.re4_panel=self
        self.tl.rules=self.tl.rules | {"re4_gpu_preview":True}
        self.state=ed.state
        self.stage=ed.workbench.stage
        self.bindings={}
        self.bank=None
        self.state.staged=True
        layout=QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        line=bar(layout)
        self.layers=QComboBox()
        self.layers.setMinimumWidth(95)
        self.layers.setMaximumWidth(238)
        self.layers.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        line.addWidget(self.layers,1)
        self.solo=QCheckBox('独显')
        line.addWidget(self.solo)
        self.color=button(line,'颜色',self.choose)
        self.ribbon=QCheckBox('Ribbon')
        self.ribbon.setChecked(True)
        self.gpu=QCheckBox('GPU')
        self.gpu.setChecked(True)
        self.mesh=QCheckBox('Mesh')
        self.mesh.setChecked(True)
        self.focus=QCheckBox('近看')
        self.focus.setToolTip('跟随选中模型层的首个活动实例，逐帧自动居中并适配大小')
        self.material=QCheckBox('材质')
        self.material.setChecked(True)
        self.material.setToolTip('关闭后显示无贴图的灰模')
        self.arc=QCheckBox('测试轨迹')
        self.arc.setChecked(any(k in Path(ed.handler.filepath).name for k in ('wp5003_knife','slash_knife_')))
        self.arc.setToolTip('给挂点施加 16 帧测试动作。仅影响预览，不写入 EFX。')
        self.points=QCheckBox('线框')
        self.grid=QCheckBox('网格')
        self.grid.setChecked(True)
        self.light=QCheckBox('浅底')
        for b in (self.gpu,self.mesh,self.material,self.focus,self.ribbon,self.arc,self.points,self.grid,self.light):line.addWidget(b)
        self.fxbar=QWidget()
        extras=QHBoxLayout(self.fxbar)
        extras.setContentsMargins(8,2,8,3)
        self.distort=QCheckBox('扭曲')
        self.distort.setChecked(True)
        self.distort.setToolTip('读取当前场景并按原版 Distortion 属性重新采样')
        self.backdrop=QCheckBox('场景底图')
        self.backdrop.setToolTip('静态参考图，仅影响预览。未提供深度和相机数据')
        self.physical=QCheckBox('刀光高亮')
        self.physical.setChecked(True)
        self.physical.setToolTip('CPU Ribbon 的 Physical 模式按纹理亮度和曝光近似合成')
        for b in (self.distort,self.backdrop,self.physical):
            extras.addWidget(b)
            b.toggled.connect(self.options)
        button(extras,'载入背景',self.load_background)
        self.inspect=button(extras,'扭曲参数',self.open_distortion)
        extras.addStretch(1)
        layout.addWidget(self.fxbar)
        self.eventbar=QWidget()
        ev=QHBoxLayout(self.eventbar)
        ev.setContentsMargins(8,2,8,3)
        self.children=QCheckBox('子特效')
        self.children.setToolTip('同步显示内嵌与外部子轨，关闭后仍保留事件和父级计时')
        self.polygons=QCheckBox('Polygon')
        self.overlay2d=QCheckBox('2D')
        for ctrl in (self.children,self.polygons,self.overlay2d):
            ctrl.setChecked(True)
            ctrl.toggled.connect(self.options)
            ev.addWidget(ctrl)
        self.events=QComboBox()
        self.events.setMaximumWidth(510)
        self.events.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        self.events.activated.connect(lambda *_:self.event_jump())
        ev.addWidget(self.events,1)
        self.jump=button(ev,'定位事件',self.event_jump)
        self.reload_fx=button(ev,'重载依赖',self.reload_assets)
        ev.addStretch()
        layout.addWidget(self.eventbar)
        self.drivebar=QWidget()
        drive=QHBoxLayout(self.drivebar)
        drive.setContentsMargins(8,2,8,2)
        self.role=QComboBox()
        from .weapon_motion import BANKS
        self.role.addItem('快捷动作',None)
        for name,path in BANKS.items():self.role.addItem(name,path)
        self.role.setToolTip('原版 MOTLIST · 选择角色动作库，或用上方角色场景读取预制体')
        self.role.setMaximumWidth(136)
        self.role.currentIndexChanged.connect(self.change_bank)
        self.clip=QComboBox()
        self.clip.setMaxVisibleItems(22)
        self.clip.setMaximumWidth(200)
        self.clip.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.clip.setMinimumContentsLength(10)
        for label,code in [('动作关闭',None),('0630 · 第一刀','0630'),('0640 · 第二刀','0640'),('0650 · 第三刀','0650'),('1101 · 参考动作','1101')]:
            self.clip.addItem(label,code)
        self.clip.setToolTip('读取原版 MOTLIST。动作编号和完整名称也可在角色动作列表中检索。')
        self.quick=[(self.clip.itemText(j),self.clip.itemData(j)) for j in range(1,self.clip.count())]
        self.bone=QComboBox()
        self.bone.setMaximumWidth(160)
        self.bone.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.bone.setMinimumContentsLength(9)
        self.bone.setToolTip('当前发射器的预览挂点，优先于整份文件。不会修改 EFX。')
        self.bone.activated.connect(self.mount_bone)
        self.anchor=QComboBox()
        self.anchor.setMaximumWidth(110)
        for label,name in [('按 EFX 挂点','auto'),('刀尖','tip'),('武器根骨','root'),('右手','R_Hand')]:self.anchor.addItem(label,name)
        self.offset=QSpinBox()
        self.offset.setRange(-900,900)
        self.offset.setMaximumWidth(92)
        self.offset.setPrefix('Δ ')
        self.offset.setSuffix(' F')
        self.offset.setToolTip('相对攻击判定起点调整 EFX 播放时机。只影响预览')
        self.correct=QCheckBox('握位校准')
        self.correct.setChecked(True)
        self.correct.setToolTip('参考另一段实机持刀画面估算的固定握位，非游戏运行时挂点')
        self.actor=QCheckBox('角色')
        self.actor.setChecked(True)
        self.follow=QCheckBox('跟随')
        self.follow.setToolTip('镜头跟随髋部的水平位移。仅改变取景。')
        self.follow.toggled.connect(self.options)
        extras.insertWidget(0,self.follow)
        self.trail=QCheckBox('刀尖轨迹')
        self.trail.setToolTip('金色显示刀尖轨迹，青色标出武器根骨')
        self.fx=QCheckBox('特效')
        self.fx.setChecked(True)
        for w in (self.role,self.clip,self.anchor,self.bone,self.offset,self.correct,self.actor,self.trail,self.fx):drive.addWidget(w)
        drive.setSpacing(4)
        self.hit=button(drive,'定位动作',self.peak)
        drive.addStretch(1)
        layout.addWidget(self.drivebar)
        self.actorbar=QWidget()
        opts=QHBoxLayout(self.actorbar)
        opts.setContentsMargins(8,2,8,2)
        self.skin=QComboBox()
        self.skin.addItems(['骨骼人偶','CHA000 · 快速','CHA000 · 原生 MMTR'])
        self.skin.setToolTip('角色使用本机 RE4 原版模型。原生 MMTR 首次编译需要数秒。快速模式使用简化材质。')
        self.weapon=QComboBox()
        for code in ('5003','5000','5001','5006'):self.weapon.addItem('WP'+code,code)
        self.occlude=QCheckBox('深度')
        self.occlude.setChecked(True)
        self.wall=QCheckBox('碰撞墙')
        self.wall.setToolTip('可向 Stage 增加双面测试墙，金圈标出刀刃扫掠交点。带场景碰撞的粒子使用同一组面。')
        self.wall_z=QDoubleSpinBox()
        self.wall_z.setRange(-5.,5.)
        self.wall_z.setSingleStep(.05)
        self.wall_z.setValue(.69)
        self.wall_z.setSuffix(' m')
        self.wall_z.setEnabled(False)
        self.sun=QDoubleSpinBox()
        self.sun.setRange(.05,6.)
        self.sun.setSingleStep(.25)
        self.sun.setValue(1.55)
        self.sun.setPrefix('主光 × ')
        self.reg=QCheckBox('双人对位')
        self.lock_ref=QCheckBox('实录机位')
        self.lock_ref.setChecked(True)
        self.lock_ref.toggled.connect(self.options)
        self.reg.setToolTip('1101 + WP5000 双人动作。F41–60 对位刀具，F61–76 跟随头部，取消实录机位后可自由旋转。')
        self.reg.setEnabled(False)
        for widget in (self.skin,self.weapon,self.occlude,self.sun,self.wall,self.wall_z,self.reg,self.lock_ref):
            opts.addWidget(widget)
        opts.addStretch()
        layout.addWidget(self.actorbar)
        self.renderbar=QWidget()
        row=QHBoxLayout(self.renderbar)
        row.setContentsMargins(0,0,0,0)
        self.level=QComboBox()
        self.level.addItems(['工作灯','清晨 · st40_200','暮色 · st40_200','夜蓝 · st43_300','旧采石场 · st47_101'])
        self.level.setToolTip('从本机 PAK 载入关卡几何、光源、反射探针和分区参数。场景与着色器中可单独选择 SCN。')
        self.native_particles=QCheckBox('原生粒子')
        self.native_particles.setToolTip('开启深度后使用 RE4 粒子光照、面片和条带着色器。GPU 面片和拖尾复用原版像素着色器，支持的单材质 GPU 网格走原生 MMTR。')
        self.shadows=QCheckBox('动态阴影')
        self.post=QCheckBox('分区后处理')
        self.shadows.setChecked(True)
        self.post.setChecked(True)
        self.local_lights=QCheckBox('局部灯')
        self.reflections=QCheckBox('探针')
        for item in (self.local_lights,self.reflections):item.setChecked(True)
        row.addWidget(self.level)
        self.level.currentIndexChanged.connect(self.room_changed)
        for item in (self.native_particles,self.shadows,self.post,self.local_lights,self.reflections):
            row.addWidget(item)
            item.toggled.connect(self.options)
        row.addStretch()
        self.renderbar.hide()
        layout.addWidget(self.renderbar)
        self.cv=Canvas(self.state)
        self.skin.currentIndexChanged.connect(self.room_changed)
        self.sun.valueChanged.connect(self.options)
        self.occlude.toggled.connect(self.options)
        self.wall.toggled.connect(self.wall_z.setEnabled)
        self.wall.toggled.connect(self.refresh)
        self.wall_z.valueChanged.connect(self.refresh)
        self.weapon.currentIndexChanged.connect(self.bind_motion)
        self.reg.toggled.connect(self.bind_motion)
        self.reg.toggled.connect(self.select_registered_model)
        self.studio_button=button(line,'场景与着色器',self.open_studio)
        button(line,'复位',self.cv.reset)
        layout.addWidget(self.cv,1)
        self.transport=self.stage.transport
        self.transport.rate_spin.setValue(15)
        self.transport.rate_spin.setToolTip('60 为原速，15 为四分之一慢放')
        self.transport.rate_spin.setMinimumWidth(55)
        self.transport.play_button.setToolTip('播放 / 暂停   Space')
        # The host Stage owns the shared transport.
        self.note=QLabel('')
        self.note.setStyleSheet('padding:3px 9px;color:#a7b4c1;font-size:12px')
        self.note.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        layout.addWidget(self.note)
        self.debounce=QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.refresh)
        for sig in (self.state.changed,self.tl.frames.valueChanged,self.tl.sample.valueChanged,self.tl.player.changed):
            sig.connect(lambda *_:self.debounce.start(150))
        self.state.selection_changed.connect(self.sync)
        self.layers.currentIndexChanged.connect(self.options)
        self.layers.activated.connect(self.select)
        self.arc.toggled.connect(self.refresh)
        for b in (self.gpu,self.mesh,self.material,self.focus,self.ribbon,self.solo,self.grid,self.points,self.light):b.toggled.connect(self.options)
        for sig in (self.clip.currentIndexChanged,self.anchor.currentIndexChanged,self.offset.valueChanged,self.correct.toggled):sig.connect(self.bind_motion)
        for b in (self.actor,self.trail,self.fx):b.toggled.connect(self.options)
        self.tl.frames.setValue(240)
        self.debounce.stop()
        self.refresh()
    def open_studio(self):
        if not self.studio:
            from .studio import Studio
            self.studio=Studio(self)
        self.studio.show()
        self.studio.raise_()

    def room_changed(self,*_):
        if self.room_solid:self.refresh()
        else:self.options()

    def room_options(self,level):
        from .location import SKIES,default_angle
        code=SKIES[level] if self.room_choice=='auto' else self.room_choice
        if not level:code=None
        offset=list(self.offset_xyz)
        if code=='st47_101':offset[2]+=.21
        angle=self.angle_offset+default_angle(code)
        return dict(room_code=code,room_offset=tuple(offset),room_angle=angle)

    def install_banks(self,browser):
        from PySide6.QtWidgets import QTreeWidgetItem
        from .weapon_motion import BANKS,choices
        tree=browser.motions
        browser.search.setPlaceholderText('搜索角色动作或编号')
        def fill():
            if browser.preview.prefab is not None:return
            with QSignalBlocker(tree):
                tree.clear()
                browser.pin_button.hide()
                browser.unpin_button.hide()
                tree.setColumnWidth(0,193)
                for role,(title,path) in enumerate(BANKS.items(),1):
                    try:entries=choices(path)
                    except (OSError,ValueError,StopIteration):continue
                    group=QTreeWidgetItem(tree,[title,str(len(entries))])
                    group.setToolTip(0,path)
                    for code,name,end in entries:
                        item=QTreeWidgetItem(group,[name,str(end)])
                        item.setData(0,Qt.UserRole+9,(role,code))
                        item.setToolTip(0,name)
                        if self.bank==path and self.clip.currentData()==code:tree.setCurrentItem(item)
                    group.setExpanded(self.role.currentIndex()==role or not self.bank and role==1)
                browser._filter(browser.search.text())
        def chosen(item,*_):
            pair=item.data(0,Qt.UserRole+9) if item is not None else None
            if pair:
                self.role.setCurrentIndex(pair[0])
                self.clip.setCurrentIndex(self.clip.findData(pair[1]))
        tree.currentItemChanged.connect(chosen)
        def search(text):
            for i in range(tree.topLevelItemCount()):
                row=tree.topLevelItem(i)
                if row.childCount() and row.child(0).data(0,Qt.UserRole+9):
                    row.setExpanded(any(not row.child(k).isHidden() for k in range(row.childCount())) if text else i==max(0,self.role.currentIndex()-1))
        browser.search.textChanged.connect(search)
        browser.preview.scene.renderables_changed.connect(fill)
        fill()
    def change_bank(self,*_):
        from .weapon_motion import choices
        path=self.role.currentData()
        try:
            items=[(f'{name}  /  {end} F',n) for n,name,end in choices(path)] if path else self.quick
        except Exception as ex:
            self.note.setText(str(ex))
            with QSignalBlocker(self.role):self.role.setCurrentIndex(self.role.findData(self.bank))
            return
        self.bank=path
        with QSignalBlocker(self.anchor):self.anchor.setCurrentIndex(0)
        with QSignalBlocker(self.clip):
            self.clip.clear()
            self.clip.addItem('动作关闭',None)
            for label,code in items:self.clip.addItem(label,code)
            self.clip.setCurrentIndex(next((j for j in range(self.clip.count()) if '0630_attack_1st' in self.clip.itemText(j) or '0000_slash_up' in self.clip.itemText(j)),0))
        self.bind_motion()
    def mount_bone(self,*_):
        scene=self.cv.scene
        if not scene:return
        item=scene.sim.editable.get(self.layers.currentData())
        if not item:return
        value=self.bone.currentData()
        if value:self.bindings[id(item)]=value
        else:self.bindings.pop(id(item),None)
        self.debounce.stop()
        self.refresh()
    def track_selected(self,track):
        if not self.cv.scene:return
        sim=self.cv.scene.sim
        i=sim.track_ids.get(id(track))
        j=self.layers.findData(i)
        if j>=0:self.layers.setCurrentIndex(j)
        # External tracks belong to another document. Never send a foreign
        # container to this editor or its undo stack.
        self.state.select([track.container] if self.state.structure.alive(track.container) else [])
        self.options()
    def event_jump(self):
        sim=self.cv.scene.sim if self.cv.scene else None
        event=self.events.currentData()
        if not sim or event is None:return
        self.transport.stop()
        tick,parent,kind,action,ref=event
        index=next((j for j,ev in enumerate(sim.events) if ev[:5]==event),None)
        if index is not None:self.cv.scene.locate(index)
        target=next((i for i,(k,a,r,_,_) in sim.trigger.items()
                     if sim.parents[i]==parent and (k,a,r)==(kind,action,ref) and self.layers.findData(i)>=0),None)
        if target is not None:
            self.layers.setCurrentIndex(self.layers.findData(target))
            self.select()
        self.state.playback.set_frame(tick)
        self.cv.update()
    def select_registered_model(self,on):
        if on:
            self.skin.setCurrentIndex(2)
            self.follow.setChecked(False)
    def reload_assets(self):
        for name in ('character','native_actor'):
            if hasattr(self.ed.handler.assets,name):delattr(self.ed.handler.assets,name)
        self.ed.handler.assets.get.cache_clear()
        self.ed.handler.assets.uv.cache_clear()
        self.ed.handler.assets.models=models.Resources(self.ed.handler.assets)
        self.refresh()
    def peak(self):
        scene=self.cv.scene
        if scene and scene.sim.driver:
            self.transport.stop()
            d=scene.sim.driver
            self.state.playback.set_frame(min(scene.last,d.first+64) if d.registered else min(scene.last,max(d.first,d.first+d.window[1]-d.window[0]-2 if d.timed or d.ref else (d.first+d.stop)//2)))
    def bind_motion(self,*_):
        self.transport.stop()
        if self.sender() is self.clip and self.clip.currentData()=='1101' and self.tl.frames.value()<300:
            self.tl.frames.setValue(300)
        self.debounce.stop()
        self.refresh()
        self.peak()
    def refresh(self):
        old=self.cv.scene
        idx=self.layers.currentData()
        try:
            code=self.clip.currentData()
            self.state.re4_wall=self.wall_z.value() if code is not None and self.wall.isChecked() else None
            ready=code=='1101' and self.weapon.currentData()=='5000' and self.correct.isChecked()
            self.reg.setEnabled(ready)
            self.lock_ref.setVisible(ready and self.reg.isChecked())
            if not ready:
                with QSignalBlocker(self.reg):self.reg.setChecked(False)
            driver=None
            automatic=self.anchor.currentData()=='auto'
            if code is not None:
                from .weapon_motion import Driver,BANK,joint_of
                from ..editor.owner import OwnerPath
                names={joint_of(row) for row in self.ed.document.effect.emitters}-{''}
                anchor=self.anchor.currentData()
                if automatic:anchor='R_Hand' if names=={'R_Hand'} else 'root' if names=={'root'} else 'Hip'
                driver=Driver(code,self.offset.value(),self.correct.isChecked(),anchor,self.bank or BANK,
                              OwnerPath(self.state.owner) if self.state.owner else None,
                              weapon_id=self.weapon.currentData(),registered=self.reg.isChecked())
                if self.free_efx:driver.first,driver.stop=0,driver.last+1
                if self.tl.frames.value()<driver.last+1:
                    with QSignalBlocker(self.tl.frames):self.tl.frames.setValue(driver.last+1)
            previous=getattr(self.tl,'re4_driver',None)
            if previous or driver:
                self.tl.re4_driver=driver
                self.tl._changed()
            triangles=None
            if self.room_solid and driver and self.skin.currentIndex()==2:
                from .location import nearby_faces
                from types import SimpleNamespace
                level=self.level.currentIndex()
                triangles=nearby_faces(SimpleNamespace(level=level,sim=SimpleNamespace(driver=driver),
                                                      **self.room_options(level)))
            sim=Preview(self.ed.document,self.ed.handler.assets,self.tl.frames.value(),self.tl.sample.value(),self.tl.player.actions(),arc=self.arc.isChecked(),driver=driver,stage=self.state,bindings=self.bindings,automatic=automatic,room_faces=triangles)
            scene=Scene(sim,Path(self.ed.handler.filepath).name)
            if old:scene.backplate=old.backplate
            if old and bool(driver)==bool(old.sim.driver) and sim.arc==old.sim.arc and old.reverse==scene.reverse:
                for k in ('zoom','yaw','pitch','dx','dy','pivot_x','pivot_z','light','points','grid','backplate','backdrop'):setattr(scene,k,getattr(old,k))
                if 'csa028_s00_woodchip_0000' in scene.name:scene.span,scene.center=old.span,old.center
            else:
                self.grid.setChecked(scene.grid)
                self.backdrop.setChecked(scene.backdrop)
            self.backdrop.setEnabled(not scene.backplate.isNull())
            self.actorbar.setVisible(bool(driver))
            self.renderbar.setVisible(bool(driver and driver.humanoid and self.skin.currentIndex()==2))
            if driver is None and self.wall.isChecked():
                with QSignalBlocker(self.wall):self.wall.setChecked(False)
                self.wall_z.setEnabled(False)
            self.skin.setEnabled(bool(driver and driver.humanoid))
            self.weapon.setEnabled(bool(driver and driver.has_weapon))
            self.follow.setVisible(bool(driver and 'Hip' in driver.index))
            self.fxbar.setVisible(bool(driver) or bool(scene.distortions) or any(m and m[1]==1 and sim.layers[k]['kind'] in ribbon.KINDS for k,m in scene.layer.items()))
            self.distort.setVisible(bool(scene.distortions))
            self.inspect.setVisible(bool(scene.distortions))
            self.physical.setVisible(any(m and m[1]==1 and sim.layers[k]['kind'] in ribbon.KINDS and k not in scene.distortions for k,m in scene.layer.items()))
            self.cv.scene=scene
            self.tl.show_re4_preview(sim)
            self.events.clear()
            for tick,parent,kind,action,ref in dict.fromkeys(event[:5] for event in sim.events):
                label='外部 '+Path(ref).stem if ref else '内嵌'
                self.events.addItem(f'F{tick:03}    #{parent}   {kind} → A{action}  /  {label}',(tick,parent,kind,action,ref))
            have=bool(self.ed.document.effect.actions)
            self.children.setVisible(have)
            self.events.setVisible(have)
            self.events.setEnabled(bool(sim.events))
            self.events.setPlaceholderText('当前时间段未触发子特效')
            self.jump.setVisible(have)
            self.jump.setEnabled(bool(sim.events))
            self.reload_fx.setVisible(have)
            self.events.setToolTip('\n'.join([*sim.external,*sim.problems]) or '根据父粒子的原版生命周期定位事件')
            polygon=any(l['kind'] in (*ribbon.POLYS,'TypeGpuPolygon') for l in sim.layers.values())
            self.polygons.setVisible(polygon)
            self.overlay2d.setVisible(bool(scene.flat))
            self.eventbar.setVisible(have or polygon or bool(scene.flat))
            self.layers.clear()
            for parent in sorted(set(sim.parents.values())-scene.layer.keys()):
                if parent in sim.editable:
                    self.layers.addItem(f'{parent:02}  触发器  {sim.editable[parent].name}',parent)
            nr=0
            for i in scene.layer:
                tag=('GB','GR','GM','GL','GP')[scene.gpu_layers[i].kind] if i in scene.gpu_layers else 'M' if i in scene.models else 'R' if sim.layers[i]['kind'] in ribbon.KINDS else 'B'
                layer=sim.layers[i]
                if i in scene.flat:tag='2D'
                if layer['kind']=='TypePolygon':tag='P'
                if layer['kind']=='TypePolygonTrail':tag='PT'
                nr+=int(tag in ('R','PT'))
                if i in sim.parents:
                    kind,action,ref,local,first=sim.trigger[i]
                    tag=f'↳ {sim.parents[i]} / A{action} / '+('外' if ref else '内')+f'{local}  '+tag
                if i in scene.distortions:tag+=' · 扭曲'
                joint=sim.bindings.get(i) or ('? '+sim.missing_joints[i] if i in sim.missing_joints else '')
                self.layers.addItem(f'{i:02}  {tag}  {joint}  {sim.layers[i]["name"]}',i)
            self.gpu.setVisible(bool(scene.gpu_layers))
            if scene.gpu_layers:self.gpu.setToolTip(next(iter(scene.gpu_layers.values())).adapter+'  /  D3D11 · SM5')
            gm=any(o.kind==2 for o in scene.gpu_layers.values())
            gr=any(o.kind in (1,3) for o in scene.gpu_layers.values())
            self.mesh.setVisible(bool(scene.models) or gm)
            self.material.setVisible(bool(scene.models) or gm)
            self.focus.setVisible(bool(scene.models))
            self.ribbon.setVisible(nr>0 or gr)
            self.drivebar.setVisible(True)
            with QSignalBlocker(self.bone):
                self.bone.clear()
                self.bone.addItem('跟随默认',None)
                if sim.joints:
                    for bone in sim.joints.names:self.bone.addItem({'@weapon':'武器根骨','@tip':'刀尖'}.get(bone,bone),bone)

            self.arc.setVisible((nr>0 or self.arc.isChecked()) and not driver)
            for c in (self.anchor,self.offset,self.correct,self.actor,self.trail,self.fx,self.hit):c.setEnabled(bool(driver))
            self.ribbon.setEnabled(nr>0 or gr)
            self.layers.setCurrentIndex(max(0,self.layers.findData(idx)))
            self.light.setChecked(scene.light)
            end=min(scene.last,23) if sim.arc and not have else scene.last
            self.state.playback.set_end_frame(end)
            if self.state.playback.frame>end:self.state.playback.set_frame(end)
            self.options()
            self.sync()
            self.note.setText(f'CPU {len(scene.layer)-len(scene.gpu_layers)}    ·    GPU {len(scene.gpu_layers)}    ·    跳过 {len(scene.omitted)}    |    拖动旋转   右键平移   滚轮缩放')
            if driver:
                self.anchor.model().item(1).setEnabled(driver.has_weapon)
                self.anchor.setItemText(2,'武器根骨' if driver.has_weapon else '角色根骨')
                self.anchor.model().item(3).setEnabled('R_Hand' in driver.index)
                self.trail.setEnabled(driver.has_weapon)
                self.correct.setEnabled(driver.has_weapon)
                lo,hi=driver.window
                stamp='参考区间' if driver.ref else '攻击判定' if driver.timed else '动作范围'
                self.note.setText(f'{driver.name}   ·   {stamp} {lo}–{hi}   ·   EFX 起帧 {driver.first}    |    挂点 {len(set(sim.bindings.values()))}   ·   未匹配 {len(sim.missing_joints)}')
            if have:self.note.setText(f'触发 {len(sim.events)}   ·   子层 {len(sim.parents.keys() & scene.layer.keys())}   ·   外部文件 {len(sim.external)}    |    跳过 {len(scene.omitted)}    ·    依赖问题 {len(sim.problems)}')
            self.note.setToolTip('\n'.join([*sim.problems,*(f'{i:02}   {v}' for i,v in scene.omitted.items())]) or '已加载可用图层')
            if sim.missing_joints:self.note.setToolTip(self.note.toolTip()+'\n'+str(sim.missing_joints))
            if scene.untextured:self.note.setToolTip(self.note.toolTip()+'\n无 UVSequence，使用纯色层 '+str(sorted(scene.untextured)))
            if not scene.layer and not have:
                self.note.setText('仅逻辑轨道，无可见几何' if not scene.omitted else '未能加载绘制层，悬停查看原因')
        except Exception as ex:
            traceback.print_exc()
            self.cv.scene=None
            self.events.clear()
            self.tl.view.show_timeline(None)
            self.state.timeline=None
            self.cv.problem=str(ex)
            self.note.setText('预览未生成，检查资源或撤销刚才的操作')
            self.state.played.emit()
            self.transport.stop()
        self.cv.update()
    def options(self,*_):
        s=self.cv.scene
        if not s:return
        s.screen=self.screen
        s.supersample=self.supersample
        s.native_room=self.native_room
        s.calibrated=self.calibrated
        s.reference_grade=self.reference_grade
        s.camera_track=self.camera_track
        s.camera_frame=self.camera_frame
        s.camera_world=self.camera_world
        s.overrides=self.overrides
        if s.sim.driver:
            s.skinned=self.skin.currentIndex()>0 and s.sim.driver.humanoid
            s.native_mat=self.skin.currentIndex()==2
            self.renderbar.setVisible(s.native_mat and s.skinned)
            s.native_fx=self.native_particles.isChecked()
            s.level=self.level.currentIndex()
            for key,value in self.room_options(s.level).items():setattr(s,key,value)
            s.quarry_fit=s.room_code=='st47_101'
            s.local_lights=self.local_lights.isChecked()
            s.reflections=self.reflections.isChecked()
            for item in (self.local_lights,self.reflections):item.setVisible(bool(s.room_code))
            s.shadows=self.shadows.isChecked()
            s.post=self.post.isChecked()
            self.shadows.setEnabled(bool(s.level))
            self.post.setEnabled(bool(s.level))
            self.native_particles.setEnabled(self.occlude.isChecked())
            s.exposure=self.sun.value()
            s.occlude=self.occlude.isChecked()
            s.world_view=s.skinned or self.wall.isChecked() or s.sim.collision_solid is not None
            if getattr(s,'match_camera',False) and not (self.lock_ref.isChecked() and s.skinned):s.reset()
            s.match_camera=s.sim.driver.registered and s.skinned and self.lock_ref.isChecked()
            s.reverse=s.sim.driver.registered and s.skinned
            self.follow.setEnabled(not s.match_camera)
            s.rig_visible=self.actor.isChecked()
            if s.follow_hip and not self.follow.isChecked():s.pivot_x=s.pivot_z=0.
            s.follow_hip=self.follow.isChecked()
            s.trace=self.trail.isChecked() and s.sim.driver.has_weapon
            s.show_effect=self.fx.isChecked()
        elif s.sim.collision_solid is not None or 'csa028_s00_woodchip_0000' in s.name:
            s.world_view=True
        s.children=self.children.isChecked()
        s.polygons=self.polygons.isChecked()
        s.overlay2d=self.overlay2d.isChecked()
        s.distort=self.distort.isChecked()
        s.physical=self.physical.isChecked()
        s.backdrop=self.backdrop.isChecked()
        self.inspect.setEnabled(self.layers.currentData() in s.distortions)
        self.light.setEnabled(not s.backdrop)
        s.show_gpu=self.gpu.isChecked()
        s.show_mesh=self.mesh.isChecked()
        s.materials=self.material.isChecked()
        self.material.setEnabled(s.show_mesh and not self.points.isChecked())
        model=s.models.get(self.layers.currentData())
        self.focus.setEnabled(model is not None)
        s.focus=self.layers.currentData() if self.focus.isChecked() and model else None
        self.layers.setToolTip(model.info() if model else 'M 模型  /  B 面片  /  R 条带  /  P 多边形  /  PT 多边形拖尾  /  2D 屏幕')
        gl=s.gpu_layers.get(self.layers.currentData())
        if gl:self.layers.setToolTip(gpu.KINDS[gl.kind]+'\n'+gl.info)
        key=self.layers.currentData()
        container=s.sim.editable.get(key)
        self.bone.setEnabled(bool(s.sim.joints and container and key not in s.sim.parents and any(it.type=='ParentOptions' for it in container.items)))
        override=self.bindings.get(id(container))
        self.bone.setCurrentIndex(max(0,self.bone.findData(override)))
        if self.bone.count():self.bone.setItemText(0,s.sim.bindings.get(key,'未绑定') if s.sim.joints else '逐层挂点')
        if override and self.bone.count():self.bone.setItemText(0,'恢复默认')
        if key in s.sim.trigger:
            kind,action,ref,local,first=s.sim.trigger[key]
            self.layers.setToolTip(f'父轨 {s.sim.parents[key]} · {kind} · A{action} · 首次触发 F{first}\n'+(ref+'（外部引用，只读）' if ref else '内嵌层，可在当前文档编辑'))
        self.color.setEnabled(key in s.sim.editable and key in s.layer)
        self.inspect.setEnabled(key in s.distortions and key in s.sim.editable)
        s.ribbons=self.ribbon.isChecked()
        s.solo=self.layers.currentData() if self.solo.isChecked() else None
        s.points,s.grid,s.light=self.points.isChecked(),self.grid.isChecked(),self.light.isChecked()
        self.cv.update()
    def sync(self,*_):
        c=self.state.container_of(self.state.current)
        i=next((k for k,v in self.cv.scene.sim.editable.items() if v is c),None) if self.cv.scene else None
        j=self.layers.findData(i)
        if j>=0:self.layers.setCurrentIndex(j)
        self.options()
    def item(self):
        i=self.layers.currentData()
        if not self.cv.scene:return
        layer=self.cv.scene.sim.editable.get(i)
        if not layer:return
        return next((x for x in layer.items if x.type in ('TypeBillboard3D','TypeBillboard2D','TypeMesh',*ribbon.KINDS,*gpu.KINDS)),None)
    def select(self,*_):
        item=self.item()
        if item:self.state.select([item])
        elif self.cv.scene and self.layers.currentData() in self.cv.scene.sim.editable:
            self.state.select([self.cv.scene.sim.editable[self.layers.currentData()]])
        elif self.cv.scene and self.layers.currentData() in self.cv.scene.sim.trigger:
            self.state.select([])
        self.options()
    def load_background(self):
        path,_=QFileDialog.getOpenFileName(self,'载入静态场景参考图','','Images (*.png *.jpg *.jpeg *.bmp *.webp)')
        if not path or not self.cv.scene:return
        try:self.cv.scene.backplate=distortion.read_scene(path)
        except (ValueError,OSError) as ex:
            QMessageBox.warning(self,'读取失败',str(ex))
            return
        self.backdrop.setEnabled(True)
        self.backdrop.setChecked(True)
        self.grid.setChecked(False)
        self.options()
    def open_distortion(self):
        i=self.layers.currentData()
        if i is None:return
        if not self.cv.scene or i not in self.cv.scene.sim.editable:return
        item=next((v for v in self.cv.scene.sim.editable[i].items if v.type=='Distortion'),None)
        if item:self.state.select([item])
    def choose(self):
        item=self.item()
        if not item:return
        prefix=gpu.PREFIX[gpu.KINDS.index(item.type)] if item.type in gpu.KINDS else '' if item.type=='TypeMesh' else ribbon.prefix(item.type)
        keys=[prefix+'color.'+k for k in 'rgba']
        if not all(k in item.fields for k in keys):return
        was=QColor(*(item.fields[k] for k in keys))
        color=QColorDialog.getColor(was,self,'图层颜色与透明度',QColorDialog.ShowAlphaChannel)
        if color.isValid():set_fields(self.ed.document,item,dict(zip(keys,color.getRgb())),'图层颜色')
def attach(ed):
    if hasattr(ed,'re4_panel'):return ed.re4_panel
    path=Path(ed.handler.filepath)
    if hasattr(ed.handler,'re4_assets'):
        ed.handler.assets=ed.handler.re4_assets
    elif not hasattr(ed.handler,'assets'):
        ed.handler.assets=Assets(path,ed.handler.resolve_resource)
    panel=Panel(ed)
    # A hidden tab can be shown again. Release per-document devices only on
    # destruction, including in headless consumers without a running event loop.
    from weakref import ref
    assets_ref=ref(ed.handler.assets)
    screen_ref=ref(panel.screen)
    def release_stage(*_):
        screen=screen_ref()
        if screen is not None:screen.clear()
        assets=assets_ref()
        actor=getattr(assets,'native_actor',None)
        if actor is not None:
            assets.native_actor=None
            actor.frame.close()
            actor.mesh.close()
    panel.destroyed.connect(release_stage)
    tabs=ed.workbench.upper
    ed.workbench.stage.mount_re4(panel)
    tabs.setTabText(tabs.indexOf(ed.workbench.stage),'Stage  ·  RE4R')
    tabs.setCurrentWidget(ed.workbench.stage)
    ed.splitter.setSizes([242,965,378])
    ed.workbench.setSizes([560,226])
    tick,layer=next(((f,i) for _,k,f,i in DEMO if k in path.name),(0,0))
    if panel.cv.scene:
        if type(ed.handler) is EfxHandler:
            if 'knife_hit_0000' in path.name:tick,layer=4,7
            if 'spark_knife_slash_0000' in path.name:tick,layer=6,5
            if 'wp5003_knife_0000' in path.name:tick,layer=13,1
        panel.layers.setCurrentIndex(max(0,panel.layers.findData(layer)))
        panel.select()
        ed.state.playback.set_frame(min(tick,panel.cv.scene.last))
    if not isinstance(ed.handler,Host):
        def step(delta):
            panel.transport.stop()
            state=ed.state.playback
            state.set_frame(min(state.end_frame,max(0,int(state.frame)+delta)))
        for key,fn in [('Left',lambda:step(-1)),('Right',lambda:step(1))]:
            QShortcut(QKeySequence(key),ed,fn).setContext(Qt.WidgetWithChildrenShortcut)
    ed.re4_panel=panel
    return panel
