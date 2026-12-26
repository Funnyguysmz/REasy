"""Per-document controls. Edits stay in the preview and never mutate a resource."""
from pathlib import Path
import math
from PySide6.QtCore import QTimer,Qt,QSignalBlocker
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QTabWidget,QWidget,
    QPushButton,QLabel,QComboBox,QCheckBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QFileDialog)
from .screen import PRESETS
from .location import ROOMS,SKIES,root_for


def number(lo,hi,value,step=.05):
    item=QDoubleSpinBox()
    item.setDecimals(4)
    item.setRange(lo,hi)
    item.setSingleStep(step)
    item.setValue(value)
    item.setKeyboardTracking(False)
    return item


def buttons(form,*actions):
    line=QHBoxLayout()
    for name,method in actions:
        button=QPushButton(name)
        button.setAutoDefault(False)
        button.clicked.connect(lambda checked=False,fn=method:fn())
        line.addWidget(button)
    form.addRow(line)


class Studio(QDialog):
    def __init__(self,panel):
        super().__init__(panel)
        self.panel=panel
        self.fx=panel.screen
        self.setWindowTitle('RE4R   /   场景与着色器')
        self.resize(570,670)
        layout=QVBoxLayout(self)
        self.tabs=QTabWidget()
        layout.addWidget(self.tabs)
        self.status=QLabel('参数只影响本页预览，不写入游戏和 EFX。')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.room_page()
        self.material_page()
        self.shader_page()
        self.optics_page()
        self.diagnostics=QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.tabs.addTab(self.diagnostics,'绘制诊断')
        self.tabs.currentChanged.connect(self.changed_tab)
        self.poll=QTimer(self,interval=525)
        self.poll.timeout.connect(self.check)
        self.file=None
        self.stamp=None

    def page(self,name):
        page=QWidget()
        self.tabs.addTab(page,name)
        form=QFormLayout(page)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(10)
        return form

    def showEvent(self,event):
        super().showEvent(event)
        self.poll.start()
        self.check()
        self.changed_tab(self.tabs.currentIndex())

    def hideEvent(self,event):
        self.poll.stop()
        super().hideEvent(event)

    def changed_tab(self,index):
        if index==1:self.scan()
        if index==4:self.describe()

    def describe(self):
        s=self.panel.cv.scene
        rows=[]
        if s:
            sim=s.sim
            rows.append(f'F{int(self.panel.state.playback.frame)}    当前帧粒子')
            for i in sorted(s.fx_submitted|s.mesh_submitted|s.cpu_submitted):
                if i in s.cpu_submitted:
                    rows.append(f'{i:02}  CPU Mesh · DeferredStatic 已提交')
                    continue
                if i in s.mesh_submitted:
                    rows.append(f'{i:02}  GPU Mesh · DeferredStatic 已提交')
                    continue
                g=s.gpu_layers.get(i)
                program=('RibbonShader' if g.kind==1 else 'BillboardShader') if g else sim.fx_programs.get(i,'VSDF')
                result='有颜色输出' if i in s.fx_drawn else '无可见输出，回退兼容绘制'
                rows.append(f'{i:02}  {program} · {result}')
            if len(rows)==1:rows.append('没有提交原生粒子')
            rows.extend(f'{i:02}  {error}' for i,error in sim.fx_failures.items())
            rows.extend(getattr(s,'fx_errors',()))
            actor=getattr(sim.assets,'native_actor',None)
            if actor and s.native_mat:
                rows.append('\n本模型已构建的 MMTR 程序 · 非逐帧计数')
                for purpose,name,target,program in sorted(getattr(actor.mesh,'stage_programs',())):
                    rows.append(f'{purpose}  /  {name}  [{target}, {program}]')
            info=getattr(s,'level_info',{})
            if info.get('room'):
                rows.append(f"\n环境 MMTR · {info.get('native_instances',0)} / {info['instances']} 实例")
                rows.extend(f'{name}  ×  {n}' for name,n in info.get('native_masters',{}).items())
                rows.extend(f'{name}  /  {why}' for name,why in info.get('material_errors',{}).items())
                rows.append('其余表面使用预览着色器。')
                if info.get('fallback_reason'):rows.append(info['fallback_reason'])
            rows.append('屏幕 HLSL 已启用' if self.fx.enabled else '屏幕 HLSL 已关闭')
        content='\n'.join(rows) or '等待预览'
        if content!=self.diagnostics.toPlainText():
            scroll=self.diagnostics.verticalScrollBar()
            pos=scroll.value()
            self.diagnostics.setPlainText(content)
            scroll.setValue(pos)

    def room_page(self):
        f=self.page('关卡')
        self.choice=QComboBox()
        self.choice.setEditable(True)
        self.choice.addItems(['跟随光照预设','仅环境光',*ROOMS])
        f.addRow('场景 SCN',self.choice)
        self.shift=[number(-9999,9999,0,.25) for i in range(3)]
        for axis,box in zip('XYZ',self.shift):f.addRow('位置偏移 '+axis+'  /  m',box)
        self.spin=number(-360,360,0,5)
        f.addRow('旋转偏移  /  °',self.spin)
        self.native=QCheckBox('原生环境 MMTR · 优先近景和大型物件')
        self.native.setChecked(self.panel.native_room)
        f.addRow(self.native)
        self.camera_fit=QCheckBox('旧采石场 1101 · 校准镜头')
        self.camera_fit.setChecked(self.panel.calibrated)
        f.addRow(self.camera_fit)
        self.grade=QCheckBox('旧采石场 1101 · 录像参考调色（需后处理）')
        self.grade.setToolTip('仅在对位镜头下使用。深度分区调色，不执行 RTGI。')
        self.grade.setChecked(self.panel.reference_grade)
        f.addRow(self.grade)
        self.solid=QCheckBox('附近 4.5 m 预览网格参与碰撞')
        f.addRow(self.solid)
        self.full=QCheckBox('从 F0 起播放特效，不受动作攻击窗口限制')
        self.full.setChecked(self.panel.free_efx)
        f.addRow(self.full)
        buttons(f,('加载 / 应用',self.place),('复位位置',self.home))
        self.stats=QLabel()
        self.stats.setWordWrap(True)
        f.addRow(self.stats)
        text=QLabel('先选原生 MMTR 和关卡光照。可输入其他 stNN_NNN 尝试静态场景，未标定的关卡从道具中心开始。碰撞使用附近可见模型的三角面。')
        text.setWordWrap(True)
        f.addRow(text)

    def home(self):
        for w in self.shift+[self.spin]:w.setValue(0)
        self.place()

    def place(self):
        p=self.panel
        code=self.choice.currentText().strip().lower()
        if code=='跟随光照预设':code='auto'
        elif code=='仅环境光':code=None
        else:
            from .location import parts
            try:
                root_for(code)
                if not parts(code):raise ValueError('未找到关卡资源 '+code)
            except (ValueError,KeyError,OSError) as exc:
                self.status.setText(str(exc))
                return
        p.native_room=self.native.isChecked()
        p.calibrated=self.camera_fit.isChecked()
        p.reference_grade=self.grade.isChecked()
        p.free_efx=self.full.isChecked()
        p.room_choice=code
        p.offset_xyz=tuple(w.value() for w in self.shift)
        p.angle_offset=math.radians(self.spin.value())
        p.room_solid=self.solid.isChecked()
        if code and p.level.currentIndex()==0:
            with QSignalBlocker(p.level):
                p.level.setCurrentIndex(SKIES.index(code) if code in SKIES else 1)
        self.fx.clear()
        p.refresh()
        self.status.setText(p.cv.problem or '已应用场景设置。')

    def material_page(self):
        f=self.page('原生材质')
        self.slot=QComboBox()
        self.param=QComboBox()
        self.master=QLabel()
        self.master.setWordWrap(True)
        self.master.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.catalog={}
        for w in (self.slot,self.param):
            w.setMinimumContentsLength(16)
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        f.addRow('材质',self.slot)
        f.addRow('MMTR',self.master)
        f.addRow('MDF 参数',self.param)
        self.channels=[number(-1e6,1e6,0) for j in range(4)]
        for axis,w in zip('XYZW',self.channels):
            f.addRow(axis,w)
            w.valueChanged.connect(self.tune)
        buttons(f,('读取当前模型',self.scan),('恢复此值',self.undo),('全部恢复',self.undo_all))
        self.slot.currentIndexChanged.connect(self.fields)
        self.param.currentIndexChanged.connect(self.values)

    def scan(self):
        s=self.panel.cv.scene
        a=getattr(s.sim.assets,'native_actor',None) if s else None
        self.catalog=a.parameters if a and s.native_mat else {}
        old=self.slot.currentData()
        with QSignalBlocker(self.slot):
            self.slot.clear()
            for key in self.catalog:self.slot.addItem('  /  '.join(key),key)
            if old in self.catalog:self.slot.setCurrentIndex(list(self.catalog).index(old))
        self.fields()

    def fields(self):
        name,values=self.catalog.get(self.slot.currentData(),('',{}))
        self.master.setText(name or '等待原生 MMTR 首次渲染，完成后点击读取当前模型。')
        with QSignalBlocker(self.param):
            self.param.clear()
            self.param.addItems(sorted(values,key=lambda x:(x!='BaseColor',x)))
        self.values()

    def values(self):
        slot=self.slot.currentData()
        name=self.param.currentText()
        default=self.catalog.get(slot,('',{}))[1].get(name,())
        v=self.panel.overrides.get(slot,{}).get(name,default)
        for i,w in enumerate(self.channels):
            with QSignalBlocker(w):
                w.setEnabled(i<len(v))
                w.setValue(v[i] if i<len(v) else 0)

    def tune(self):
        slot=self.slot.currentData()
        key=self.param.currentText()
        if slot and key:
            self.panel.overrides.setdefault(slot,{})[key]=tuple(w.value() for w in self.channels if w.isEnabled())
            self.panel.cv.update()

    def undo(self):
        self.panel.overrides.get(self.slot.currentData(),{}).pop(self.param.currentText(),None)
        self.values()
        self.panel.cv.update()

    def undo_all(self):
        self.panel.overrides.clear()
        self.values()
        self.panel.cv.update()

    def shader_page(self):
        f=self.page('屏幕 HLSL')
        self.enable=QCheckBox('启用屏幕着色和镜头设置')
        self.enable.toggled.connect(lambda on:self.set_fx('enabled',on))
        f.addRow(self.enable)
        self.combo=QComboBox()
        self.combo.addItems(PRESETS.keys())
        f.addRow('模板',self.combo)
        info=QLabel('float3 effect(float3 rgb, float2 uv, float depth, float actor)   ·   填入函数体。depth 为米，actor 包含角色、武器和原生不透明粒子。')
        info.setWordWrap(True)
        f.addRow(info)
        self.body=QPlainTextEdit()
        self.body.setPlainText(self.fx.body)
        f.addRow(self.body)
        self.combo.activated.connect(self.preset)
        buttons(f,('编译并应用',self.compile),('载入',self.load),('另存函数体',self.save))
        self.watch=QCheckBox('监视手动载入的本地文件')
        f.addRow(self.watch)
        self.fx_box(f,'mix','混合',0,1)
        self.fx_box(f,'gain','fx.w  强度',0,8)
        self.fx_box(f,'threshold','timing.z  阈值',0,1)

    def preset(self,i):
        self.watch.setChecked(False)
        self.body.setPlainText(PRESETS[self.combo.itemText(i)])
        self.compile()

    def compile(self):
        try:self.fx.apply(self.body.toPlainText())
        except (ValueError,OSError,RuntimeError) as exc:
            self.status.setText('保留上次编译结果 · '+str(exc).replace('\0','')[:250])
            return
        self.enable.setChecked(True)
        self.panel.cv.update()
        self.status.setText('ps_5_0 编译通过，已应用到最终画面。')

    def load(self):
        path=QFileDialog.getOpenFileName(self,'载入可信的本地函数体','','HLSL (*.hlsl *.txt)')[0]
        if path:
            self.file=Path(path)
            self.stamp=None
            self.reload()

    def reload(self):
        try:
            stamp=self.file.stat().st_mtime_ns
            if stamp==self.stamp:return
            if self.file.stat().st_size>16384:raise ValueError('文件超过 16 KiB')
            self.body.setPlainText(self.file.read_text(encoding='utf-8-sig'))
            self.stamp=stamp
            self.compile()
        except (ValueError,OSError) as exc:self.status.setText(str(exc))

    def save(self):
        path=QFileDialog.getSaveFileName(self,'保存函数体','','HLSL (*.hlsl)')[0]
        if path:
            try:Path(path).write_text(self.body.toPlainText(),encoding='utf8')
            except OSError as exc:self.status.setText(str(exc))

    def fx_box(self,form,key,title,lo,hi):
        w=number(lo,hi,getattr(self.fx,key))
        form.addRow(title,w)
        w.valueChanged.connect(lambda value:self.set_fx(key,value))

    def set_fx(self,key,value):
        setattr(self.fx,key,value)
        if key=='enabled' and not value:
            self.fx.clear()
            self.fx.issue=''
        self.panel.cv.update()

    def sample(self,on):
        self.panel.supersample=on
        self.panel.options()

    def load_camera(self):
        path=QFileDialog.getOpenFileName(self,'载入相机轨道','','Camera list (*.mcamlist.22)')[0]
        if not path:return
        from file_handlers.mcamlist import decode_mcamlist
        try:
            track=decode_mcamlist(Path(path).read_bytes())
        except (ValueError,OSError) as exc:
            self.status.setText('相机未切换 · '+str(exc))
            return
        self.set_camera(track)

    def set_camera(self,track):
        self.panel.camera_track=track
        with QSignalBlocker(self.cam_frame):
            self.cam_frame.setMaximum(len(track.frames)-1 if track else -1)
            self.cam_frame.setValue(-1)
        self.cam_frame.setEnabled(bool(track))
        self.status.setText(f'已加载相机 · {len(track.frames)} 帧 · {track.fps} Hz' if track else '已恢复原镜头')
        self.camera_changed()

    def camera_changed(self,*_):
        value=self.cam_frame.value()
        self.panel.camera_frame=None if value<0 else value
        self.panel.camera_world=self.cam_world.isChecked()
        self.fx.clear()
        self.panel.options()
        self.panel.cv.update()

    def optics_page(self):
        f=self.page('镜头')
        buttons(f,('载入 .mcamlist.22',self.load_camera),('卸载相机轨道',lambda:self.set_camera(None)))
        self.cam_frame=QSpinBox()
        track=self.panel.camera_track
        self.cam_frame.setRange(-1,len(track.frames)-1 if track else -1)
        self.cam_frame.setSpecialValueText('跟随时间轴')
        self.cam_frame.setValue(-1 if self.panel.camera_frame is None else self.panel.camera_frame)
        self.cam_frame.setEnabled(bool(track))
        self.cam_frame.setToolTip('按 60 Hz 时间轴采样，超出时停留在末帧。手动选帧可独立检查整条轨道。')
        self.cam_frame.valueChanged.connect(self.camera_changed)
        f.addRow('相机帧',self.cam_frame)
        self.cam_world=QCheckBox('有场景时将相机从关卡坐标转换到预览坐标')
        self.cam_world.setChecked(self.panel.camera_world)
        self.cam_world.toggled.connect(self.camera_changed)
        f.addRow(self.cam_world)
        self.ss=QCheckBox('2×2 超采样 · 原生视口小于 140 万像素时有效')
        self.ss.setChecked(self.panel.supersample)
        self.ss.toggled.connect(self.sample)
        f.addRow(self.ss)
        f.addRow(QLabel('需在屏幕 HLSL 页启用，可选原色模板。'))
        for key,title in [('aa','边缘平滑'),('auto','自动曝光')]:
            box=QCheckBox(title)
            box.toggled.connect(lambda value,k=key:self.set_fx(k,value))
            f.addRow(box)
        for args in [('ev','曝光补偿 / EV',-4,4),('ao','屏幕空间遮蔽',0,1),
                     ('focus','对焦距离 / m',.1,250),('aperture','景深模糊',0,16),
                     ('motion','运动模糊',0,1)]:
            self.fx_box(f,*args)
        note=QLabel('运动模糊只在连续帧之间估计。深度与遮罩需要角色、原生 MMTR、深度和关卡光照。')
        note.setWordWrap(True)
        f.addRow(note)

    def check(self):
        if self.watch.isChecked() and self.file:self.reload()
        s=self.panel.cv.scene
        stats=getattr(s,'level_info',{})
        if self.tabs.currentIndex()==1 and s:
            actor=getattr(s.sim.assets,'native_actor',None)
            if actor and self.catalog is not actor.parameters:self.scan()
        if self.tabs.currentIndex()==4:self.describe()
        if self.fx.issue:self.status.setText(self.fx.issue)
        if self.panel.cv.problem:self.stats.setText(self.panel.cv.problem[:180])
        elif stats.get('room'):
            self.stats.setText(f"{stats['room']}    {stats['instances']} 实例    {stats['materials']} 表面\n"
                f"{stats.get('native_instances',0)} 原生环境实例    {len(stats.get('native_masters',{}))} 种 MMTR\n"
                f"{stats['spots']} 局部灯    {stats['probes']} 探针    "
                f"{stats['cutouts']} 裁切贴图    {stats['terrain']} 地表层\n"
                f"{stats['plain']} 纯色表面    {stats['overflow']} 贴图超限    {len(stats['missing'])} 项缺失    {getattr(s.sim,'room_count',0)} 碰撞面")
        else:self.stats.setText('没有加载关卡几何。')
