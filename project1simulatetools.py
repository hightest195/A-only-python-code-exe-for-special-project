import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QTableWidget, QTableWidgetItem, QPushButton, QLabel, QMessageBox, 
                             QDialog, QComboBox, QSpinBox, QCheckBox)
from PyQt5.QtGui import QColor, QPalette, QKeyEvent
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import threading
from collections import deque
import platform
import sounddevice as sd

# ===================== 核心配置参数 =====================
# 音频参数（统一48kHz，匹配专业音频标准）
AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2  # 立体声
AUDIO_BLOCKSIZE = 1024  # 音频块大小，平衡延迟和稳定性
# 波形显示缓冲区
WAVE_BUFFER_SIZE = 2048
# 版本号
VERSION = "1.5.0_AudioDualOutput"

# ===================== 全局数据 =====================
# 音频数据缓冲区
# 原始音频（蓝牙输出，电脑原声）
audio_raw_left = deque(maxlen=WAVE_BUFFER_SIZE)
audio_raw_right = deque(maxlen=WAVE_BUFFER_SIZE)
# 调制后音频（3.5mm输出）
audio_mod_left = deque(maxlen=WAVE_BUFFER_SIZE)
audio_mod_right = deque(maxlen=WAVE_BUFFER_SIZE)

# 初始化缓冲区
for _ in range(WAVE_BUFFER_SIZE):
    audio_raw_left.append(0)
    audio_raw_right.append(0)
    audio_mod_left.append(0)
    audio_mod_right.append(0)

lock = threading.Lock()
running = True
paused = False
audio_running = False  # 音频流运行状态

# 选取范围变量
select_start = -1
select_end = -1
# 四图高亮对象
select_highlight_raw_left = None
select_highlight_raw_right = None
select_highlight_mod_left = None
select_highlight_mod_right = None

# ===================== 【重点】用户自定义调制代码接口 =====================
# 在这里编写你的音频调制代码，输入是原始立体声音频数据，输出是调制后的立体声数据
# 输入格式：numpy数组，形状为 (采样点数, 2)，dtype=float32，范围[-1.0, 1.0]
# 输出格式：必须和输入形状、类型完全一致
# 无自定义代码时，默认直接返回原始数据（直通输出）
def audio_modulation(input_audio: np.ndarray) -> np.ndarray:
    """
    音频调制函数，3.5mm接口输出的音频将经过此函数处理
    :param input_audio: 原始电脑原声，形状(采样点数, 2)，左声道[:,0]，右声道[:,1]
    :return: 调制后的音频，必须和输入格式完全一致
    """
    # ==============================================
    # 【你的调制代码写在这里】
    # 示例1：音量放大1.5倍： output_audio = input_audio * 1.5
    # 示例2：左声道不变，右声道反相： output_audio = input_audio.copy(); output_audio[:,1] = -output_audio[:,1]
    # 示例3：添加混响、调频、加密等自定义处理
    # ==============================================
    
    # 默认：无调制，直接输出原声
    output_audio = input_audio.copy()
    
    # 防止音频溢出，限制范围在[-1.0, 1.0]
    output_audio = np.clip(output_audio, -1.0, 1.0)
    return output_audio
# ==========================================================================

# ===================== 音频设备管理 =====================
def get_audio_devices():
    """获取系统所有音频输入输出设备"""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    # 找到WASAPI hostapi（Windows下最佳音频API，支持环回）
    wasapi_idx = None
    for i, api in enumerate(hostapis):
        if api['name'] == 'Windows WASAPI':
            wasapi_idx = i
            break
    
    # 分类输出设备
    output_devices = []
    loopback_devices = []  # 环回设备（用于捕获电脑原声）
    for idx, dev in enumerate(devices):
        if dev['max_output_channels'] >= 2:
            output_devices.append({
                'id': idx,
                'name': dev['name'],
                'hostapi': dev['hostapi'],
                'default_samplerate': dev['default_samplerate']
            })
        # 环回设备（WASAPI的输出设备支持loopback）
        if dev['hostapi'] == wasapi_idx and dev['max_output_channels'] >= 2:
            loopback_devices.append({
                'id': idx,
                'name': dev['name'] + " (环回捕获)",
                'hostapi': dev['hostapi']
            })
    return output_devices, loopback_devices, wasapi_idx

# ========== 独立显示波形图的弹窗类（和原有功能完全一致） ==========
class SingleWaveDialog(QDialog):
    def __init__(self, title, time_data, wave_data, color, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setGeometry(200, 200, 1300, 800)
        
        self.time_data = time_data
        self.wave_data = wave_data
        self.color = color
        self.zoom_scale = 1.0
        
        self.setStyleSheet("background-color: #1a1a1a;")
        layout = QVBoxLayout(self)
        
        self.fig, self.ax = plt.subplots(figsize=(13, 7))
        self.fig.patch.set_facecolor('#1a1a1a')
        self.ax.set_facecolor('#1a1a1a')
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        
        self.cursor_line = None
        self.mouse_in_axes = False
        
        self.line, = self.ax.plot(time_data, wave_data, color=color, linewidth=1.0)
        self.ax.set_title(title, fontsize=19, color='#ffffff')
        self.ax.set_xlabel("时间 (ms)", fontsize=16, color='#ffffff')
        self.ax.set_ylabel("音频幅值", fontsize=16, color='#ffffff')
        self.ax.tick_params(axis='x', colors='#ffffff', labelsize=14)
        self.ax.tick_params(axis='y', colors='#ffffff', labelsize=14)
        self.ax.grid(True, alpha=0.3, color='#666666')
        
        self.y_max = np.max(np.abs(wave_data))
        self.y_min = -self.y_max
        y_margin = (self.y_max - self.y_min) * 0.1
        self.ax.set_ylim(self.y_min - y_margin, self.y_max + y_margin)
        self.ax.set_xlim(0, time_data[-1])
        
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        self.canvas.mpl_connect('scroll_event', self.on_mouse_scroll)
        
        self.canvas.draw()

    def on_axes_enter(self, event):
        if event.inaxes == self.ax:
            self.mouse_in_axes = True
            if self.cursor_line is None:
                self.cursor_line = self.ax.axvline(x=event.xdata, color='#ffffff', linewidth=0.7, linestyle='-')
            self.canvas.draw_idle()

    def on_axes_leave(self, event):
        if event.inaxes == self.ax:
            self.mouse_in_axes = False
            if self.cursor_line is not None:
                self.cursor_line.remove()
                self.cursor_line = None
            self.canvas.draw_idle()

    def on_mouse_move(self, event):
        if self.mouse_in_axes and event.inaxes == self.ax:
            if self.cursor_line is not None:
                self.cursor_line.set_xdata([event.xdata, event.xdata])
                self.canvas.draw_idle()

    def on_mouse_scroll(self, event):
        if event.inaxes == self.ax:
            scale_factor = 1.1 if event.button == 'up' else 0.9
            self.zoom_scale *= scale_factor
            y_range = (self.y_max - self.y_min) / self.zoom_scale
            y_center = (self.y_max + self.y_min) / 2
            self.ax.set_ylim(y_center - y_range/2, y_center + y_range/2)
            self.canvas.draw_idle()

# ===================== 主窗口 =====================
class AudioVisualizer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"双路音频输出工具 {VERSION}")
        self.setGeometry(100, 100, 1700, 1200)
        self.setMinimumWidth(1500)

        # 音频设备初始化
        self.output_devices, self.loopback_devices, self.wasapi_idx = get_audio_devices()
        self.audio_stream = None
        self.bt_device_id = None
        self.wired_device_id = None
        self.loopback_device_id = None

        self.setup_chinese_font()
        self.setup_dark_theme()

        # 主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # ========== 新增：音频设备控制区 ==========
        audio_control_layout = QHBoxLayout()
        audio_control_layout.addWidget(QLabel("【音频输出控制】"))
        
        # 蓝牙输出设备选择
        audio_control_layout.addWidget(QLabel("蓝牙输出设备："))
        self.bt_device_combo = QComboBox()
        self.bt_device_combo.setMinimumWidth(250)
        for dev in self.output_devices:
            self.bt_device_combo.addItem(dev['name'], dev['id'])
        # 自动识别蓝牙设备
        for i, dev in enumerate(self.output_devices):
            if 'bluetooth' in dev['name'].lower() or '蓝牙' in dev['name'] or 'headset' in dev['name'].lower():
                self.bt_device_combo.setCurrentIndex(i)
                break
        audio_control_layout.addWidget(self.bt_device_combo)
        
        # 3.5mm有线输出设备选择
        audio_control_layout.addWidget(QLabel("3.5mm有线输出设备："))
        self.wired_device_combo = QComboBox()
        self.wired_device_combo.setMinimumWidth(250)
        for dev in self.output_devices:
            self.wired_device_combo.addItem(dev['name'], dev['id'])
        # 自动识别有线设备
        for i, dev in enumerate(self.output_devices):
            if 'speaker' in dev['name'].lower() or '耳机' in dev['name'] or '扬声器' in dev['name'] or 'headphone' in dev['name'].lower():
                if 'bluetooth' not in dev['name'].lower() and '蓝牙' not in dev['name']:
                    self.wired_device_combo.setCurrentIndex(i)
                    break
        audio_control_layout.addWidget(self.wired_device_combo)
        
        # 环回捕获设备选择
        audio_control_layout.addWidget(QLabel("原声捕获设备："))
        self.loopback_combo = QComboBox()
        self.loopback_combo.setMinimumWidth(250)
        for dev in self.loopback_devices:
            self.loopback_combo.addItem(dev['name'], dev['id'])
        if self.loopback_devices:
            self.loopback_combo.setCurrentIndex(0)
        audio_control_layout.addWidget(self.loopback_combo)
        
        audio_control_layout.addStretch()
        main_layout.addLayout(audio_control_layout)

        # 音频启停按钮区
        audio_btn_layout = QHBoxLayout()
        self.start_audio_btn = QPushButton("启动音频传输")
        self.start_audio_btn.setMinimumWidth(180)
        self.start_audio_btn.setStyleSheet("background-color: #2d882d;")
        self.start_audio_btn.clicked.connect(self.start_audio)
        
        self.stop_audio_btn = QPushButton("停止音频传输")
        self.stop_audio_btn.setMinimumWidth(180)
        self.stop_audio_btn.setStyleSheet("background-color: #c9302c;")
        self.stop_audio_btn.setEnabled(False)
        self.stop_audio_btn.clicked.connect(self.stop_audio)
        
        self.refresh_dev_btn = QPushButton("刷新设备列表")
        self.refresh_dev_btn.setMinimumWidth(150)
        self.refresh_dev_btn.clicked.connect(self.refresh_devices)
        
        audio_btn_layout.addWidget(self.start_audio_btn)
        audio_btn_layout.addWidget(self.stop_audio_btn)
        audio_btn_layout.addWidget(self.refresh_dev_btn)
        self.audio_status_label = QLabel("音频状态：未启动")
        audio_btn_layout.addWidget(self.audio_status_label)
        audio_btn_layout.addStretch()
        main_layout.addLayout(audio_btn_layout)

        # ========== 4个波形图（和原有功能完全一致） ==========
        self.fig, ((self.ax_raw_left, self.ax_raw_right), 
                   (self.ax_mod_left, self.ax_mod_right)) = plt.subplots(2, 2, figsize=(16, 8), sharex=True)
        self.fig.patch.set_facecolor('#1a1a1a')
        self.axes_list = [self.ax_raw_left, self.ax_raw_right, self.ax_mod_left, self.ax_mod_right]
        self.axes_names = ["原始左(蓝牙输出)", "原始右(蓝牙输出)", "调制左(3.5mm输出)", "调制右(3.5mm输出)"]
        for ax in self.axes_list:
            ax.set_facecolor('#1a1a1a')
            ax.axvline(x=0, color='#555555', linewidth=0.8, linestyle='-')
            ax.axhline(y=0, color='#555555', linewidth=0.8, linestyle='-')
        self.fig.subplots_adjust(hspace=0.22, wspace=0.18)
        self.canvas = FigureCanvas(self.fig)
        main_layout.addWidget(self.canvas)

        # 鼠标跟随垂直线
        self.cursor_lines = [None, None, None, None]
        self.mouse_in_axes = False
        self.current_mouse_x = 0
        # 四图独立缩放比例
        self.zoom_scales = [1.0, 1.0, 1.0, 1.0]
        # X轴偏移量
        self.x_offset = 0
        self.x_step = 5
        self.x_total_range = WAVE_BUFFER_SIZE / AUDIO_SAMPLE_RATE * 1000

        # ========== 波形初始化 ==========
        self.time_axis = np.linspace(0, self.x_total_range, WAVE_BUFFER_SIZE)
        self.line_raw_left, = self.ax_raw_left.plot(self.time_axis, np.zeros(WAVE_BUFFER_SIZE), color='#1f77b4', linewidth=0.9)
        self.line_raw_right, = self.ax_raw_right.plot(self.time_axis, np.zeros(WAVE_BUFFER_SIZE), color='#ff4b4b', linewidth=0.9)
        self.line_mod_left, = self.ax_mod_left.plot(self.time_axis, np.zeros(WAVE_BUFFER_SIZE), color='#1f77b4', linewidth=0.9, linestyle='--')
        self.line_mod_right, = self.ax_mod_right.plot(self.time_axis, np.zeros(WAVE_BUFFER_SIZE), color='#ff4b4b', linewidth=0.9, linestyle='--')
        
        # 波形图样式
        self.ax_raw_left.set_title("原始左声道(蓝牙输出)", fontsize=16, color='#ffffff', pad=10)
        self.ax_raw_left.set_ylabel("音频幅值", fontsize=14, color='#ffffff')
        self.ax_raw_left.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_raw_left.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_raw_left.grid(True, alpha=0.3, color='#666666')
        self.ax_raw_left.text(0.01, 0.98, '蓝牙原声', color='#1f77b4', fontsize=13, 
                              transform=self.ax_raw_left.transAxes, va='top', fontweight='bold')

        self.ax_raw_right.set_title("原始右声道(蓝牙输出)", fontsize=16, color='#ffffff', pad=10)
        self.ax_raw_right.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_raw_right.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_raw_right.grid(True, alpha=0.3, color='#666666')
        self.ax_raw_right.text(0.01, 0.98, '蓝牙原声', color='#ff4b4b', fontsize=13, 
                              transform=self.ax_raw_right.transAxes, va='top', fontweight='bold')

        self.ax_mod_left.set_title("调制左声道(3.5mm输出)", fontsize=16, color='#ffffff', pad=10)
        self.ax_mod_left.set_xlabel("时间 (ms)", fontsize=14, color='#ffffff')
        self.ax_mod_left.set_ylabel("音频幅值", fontsize=14, color='#ffffff')
        self.ax_mod_left.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_mod_left.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_mod_left.grid(True, alpha=0.3, color='#666666')
        self.ax_mod_left.text(0.01, 0.98, '3.5mm调制', color='#1f77b4', fontsize=13, 
                              transform=self.ax_mod_left.transAxes, va='top', fontweight='bold')

        self.ax_mod_right.set_title("调制右声道(3.5mm输出)", fontsize=16, color='#ffffff', pad=10)
        self.ax_mod_right.set_xlabel("时间 (ms)", fontsize=14, color='#ffffff')
        self.ax_mod_right.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_mod_right.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_mod_right.grid(True, alpha=0.3, color='#666666')
        self.ax_mod_right.text(0.01, 0.98, '3.5mm调制', color='#ff4b4b', fontsize=13, 
                              transform=self.ax_mod_right.transAxes, va='top', fontweight='bold')
        self.ax_mod_right.set_xlim(0, self.x_total_range)

        # ========== 功能按钮区 ==========
        btn_layout = QHBoxLayout()
        self.pause_btn = QPushButton("暂停波形刷新")
        self.pause_btn.setMinimumWidth(150)
        self.pause_btn.clicked.connect(self.toggle_pause)
        
        self.reset_btn = QPushButton("重置选取")
        self.reset_btn.setMinimumWidth(150)
        self.reset_btn.clicked.connect(self.reset_select)
        
        self.auto_btn = QPushButton("AUTO 自动Y轴")
        self.auto_btn.setMinimumWidth(180)
        self.auto_btn.clicked.connect(self.auto_y_axis)
        
        self.apply_btn = QPushButton("应用修改到波形")
        self.apply_btn.setMinimumWidth(180)
        self.apply_btn.clicked.connect(self.apply_modify)
        self.apply_btn.setEnabled(False)

        btn_layout.addWidget(self.pause_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.auto_btn)
        self.status_label = QLabel("波形状态：运行中 | A/D键左右移动波形")
        self.status_label.setMaximumWidth(600)
        btn_layout.addWidget(self.status_label)
        btn_layout.addStretch()
        btn_layout.addWidget(self.apply_btn)
        main_layout.addLayout(btn_layout)

        # ========== 数据表格区 ==========
        table_layout = QHBoxLayout()
        # 左声道表格
        left_table_widget = QWidget()
        left_table_layout = QVBoxLayout(left_table_widget)
        left_table_layout.addWidget(QLabel("左声道原始音频数据（选取范围内）"))
        self.left_table = QTableWidget()
        self.left_table.setColumnCount(2)
        self.left_table.setHorizontalHeaderLabels(["采样点序号", "音频幅值"])
        self.setup_table_dark_theme(self.left_table)
        left_table_layout.addWidget(self.left_table)
        table_layout.addWidget(left_table_widget)

        # 右声道表格
        right_table_widget = QWidget()
        right_table_layout = QVBoxLayout(right_table_widget)
        right_table_layout.addWidget(QLabel("右声道原始音频数据（选取范围内）"))
        self.right_table = QTableWidget()
        self.right_table.setColumnCount(2)
        self.right_table.setHorizontalHeaderLabels(["采样点序号", "音频幅值"])
        self.setup_table_dark_theme(self.right_table)
        right_table_layout.addWidget(self.right_table)
        table_layout.addWidget(right_table_widget)

        main_layout.addLayout(table_layout)

        # 绑定鼠标事件
        self.canvas.mpl_connect('button_press_event', self.on_mouse_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        self.canvas.mpl_connect('scroll_event', self.on_mouse_scroll)

        # 波形刷新动画
        self.ani = FuncAnimation(self.fig, self.update_wave, interval=20, blit=False)

    # ========== 音频核心回调函数 ==========
    def audio_callback(self, indata, outdata, frames, time, status):
        global audio_running
        if status:
            print(f"音频状态警告：{status}")
        if not audio_running:
            outdata[:] = 0
            return

        # 输入是环回捕获的电脑原声（indata）
        raw_audio = indata.copy()
        
        # 1. 调制处理：3.5mm输出的音频
        mod_audio = audio_modulation(raw_audio)
        
        # 2. 双路输出
        # 蓝牙设备输出原声（第一路输出）
        if self.bt_stream:
            self.bt_stream.write(raw_audio)
        # 3.5mm设备输出调制后音频（第二路输出）
        if self.wired_stream:
            self.wired_stream.write(mod_audio)

        # 3. 数据写入波形缓冲区，同步到界面显示
        with lock:
            # 左声道数据
            left_raw = raw_audio[:, 0]
            left_mod = mod_audio[:, 0]
            # 右声道数据
            right_raw = raw_audio[:, 1]
            right_mod = mod_audio[:, 1]
            
            # 写入缓冲区
            for l_raw, r_raw, l_mod, r_mod in zip(left_raw, right_raw, left_mod, right_mod):
                audio_raw_left.append(l_raw)
                audio_raw_right.append(r_raw)
                audio_mod_left.append(l_mod)
                audio_mod_right.append(r_mod)

        # 回调必须填充outdata（无意义，仅用于保持流开启）
        outdata[:] = 0

    # ========== 启动音频传输 ==========
    def start_audio(self):
        global audio_running
        try:
            # 获取选中的设备ID
            self.bt_device_id = self.bt_device_combo.currentData()
            self.wired_device_id = self.wired_device_combo.currentData()
            self.loopback_device_id = self.loopback_combo.currentData()

            if self.bt_device_id is None or self.wired_device_id is None or self.loopback_device_id is None:
                QMessageBox.warning(self, "错误", "请选择有效的音频设备")
                return

            # 检查设备是否重复
            if self.bt_device_id == self.wired_device_id:
                QMessageBox.warning(self, "警告", "蓝牙和3.5mm输出设备不能为同一个，否则会出现混音")
                return

            # 开启蓝牙输出流
            self.bt_stream = sd.OutputStream(
                device=self.bt_device_id,
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                blocksize=AUDIO_BLOCKSIZE,
                dtype='float32'
            )
            self.bt_stream.start()

            # 开启3.5mm有线输出流
            self.wired_stream = sd.OutputStream(
                device=self.wired_device_id,
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                blocksize=AUDIO_BLOCKSIZE,
                dtype='float32'
            )
            self.wired_stream.start()

            # 开启环回捕获流（核心，捕获电脑原声）
            self.audio_stream = sd.Stream(
                device=(self.loopback_device_id, None),
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                blocksize=AUDIO_BLOCKSIZE,
                dtype='float32',
                extra_settings=sd.WasapiSettings(loopback=True),
                callback=self.audio_callback
            )
            self.audio_stream.start()

            audio_running = True
            self.audio_status_label.setText("音频状态：运行中 | 蓝牙输出原声，3.5mm输出调制音频")
            self.start_audio_btn.setEnabled(False)
            self.stop_audio_btn.setEnabled(True)
            self.bt_device_combo.setEnabled(False)
            self.wired_device_combo.setEnabled(False)
            self.loopback_combo.setEnabled(False)
            self.refresh_dev_btn.setEnabled(False)

        except Exception as e:
            self.stop_audio()
            QMessageBox.critical(self, "音频启动失败", f"错误信息：{str(e)}")

    # ========== 停止音频传输 ==========
    def stop_audio(self):
        global audio_running
        audio_running = False

        # 关闭所有音频流
        if hasattr(self, 'audio_stream') and self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None
        if hasattr(self, 'bt_stream') and self.bt_stream:
            self.bt_stream.stop()
            self.bt_stream.close()
            self.bt_stream = None
        if hasattr(self, 'wired_stream') and self.wired_stream:
            self.wired_stream.stop()
            self.wired_stream.close()
            self.wired_stream = None

        # 更新UI状态
        self.audio_status_label.setText("音频状态：已停止")
        self.start_audio_btn.setEnabled(True)
        self.stop_audio_btn.setEnabled(False)
        self.bt_device_combo.setEnabled(True)
        self.wired_device_combo.setEnabled(True)
        self.loopback_combo.setEnabled(True)
        self.refresh_dev_btn.setEnabled(True)

    # ========== 刷新设备列表 ==========
    def refresh_devices(self):
        self.output_devices, self.loopback_devices, self.wasapi_idx = get_audio_devices()
        
        # 刷新下拉框
        self.bt_device_combo.clear()
        for dev in self.output_devices:
            self.bt_device_combo.addItem(dev['name'], dev['id'])
        
        self.wired_device_combo.clear()
        for dev in self.output_devices:
            self.wired_device_combo.addItem(dev['name'], dev['id'])
        
        self.loopback_combo.clear()
        for dev in self.loopback_devices:
            self.loopback_combo.addItem(dev['name'], dev['id'])

    # 中文乱码修复
    def setup_chinese_font(self):
        system_name = platform.system()
        if system_name == "Windows":
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
        elif system_name == "Darwin":
            plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS']
        else:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    # 黑色主题设置
    def setup_dark_theme(self):
        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(26, 26, 26))
        palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
        palette.setColor(QPalette.Base, QColor(40, 40, 40))
        palette.setColor(QPalette.AlternateBase, QColor(55, 55, 55))
        palette.setColor(QPalette.ToolTipBase, QColor(26, 26, 26))
        palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
        palette.setColor(QPalette.Text, QColor(255, 255, 255))
        palette.setColor(QPalette.Button, QColor(60, 60, 60))
        palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
        palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
        palette.setColor(QPalette.Link, QColor(42, 130, 218))
        palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
        palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
        QApplication.setPalette(palette)

        self.setStyleSheet("""
            QPushButton {
                background-color: #3c3c3c;
                color: #ffffff;
                border: 1px solid #555555;
                padding: 10px 20px;
                border-radius: 10px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #4c4c4c;
            }
            QPushButton:pressed {
                background-color: #5c5c5c;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                color: #666666;
            }
            QLabel {
                color: #ffffff;
                font-size: 14px;
                font-weight: 500;
            }
            QComboBox, QSpinBox {
                background-color: #3c3c3c;
                color: #ffffff;
                border: 1px solid #555555;
                padding: 8px;
                border-radius: 6px;
                font-size: 14px;
                min-width: 100px;
            }
            QCheckBox {
                color: #ffffff;
                font-size: 14px;
            }
        """)

    # 表格主题设置
    def setup_table_dark_theme(self, table):
        table.setStyleSheet("""
            QTableWidget {
                background-color: #282828;
                color: #ffffff;
                gridline-color: #444444;
                border: 1px solid #444444;
                border-radius: 6px;
            }
            QTableWidget::item {
                padding: 8px;
                border: none;
                font-size: 14px;
            }
            QTableWidget::item:selected {
                background-color: #2a82da;
            }
            QHeaderView::section {
                background-color: #3c3c3c;
                color: #ffffff;
                padding: 8px;
                border: 1px solid #555555;
                font-weight: bold;
                font-size: 14px;
                border-radius: 5px;
            }
            QTableWidget QTableCornerButton::section {
                background-color: #3c3c3c;
                border: 1px solid #555555;
                border-radius: 5px;
            }
        """)

    # AUTO按钮功能
    def auto_y_axis(self):
        self.zoom_scales = [1.0, 1.0, 1.0, 1.0]
        for i in range(4):
            self.update_y_axis(i)
        self.canvas.draw_idle()
        self.status_label.setText("已重置为AUTO自动Y轴模式 | A/D键左右移动波形")

    # 鼠标事件处理
    def on_axes_enter(self, event):
        if event.inaxes in self.axes_list:
            self.mouse_in_axes = True
            self.current_mouse_x = event.xdata
            for i, ax in enumerate(self.axes_list):
                if self.cursor_lines[i] is None:
                    self.cursor_lines[i] = ax.axvline(x=event.xdata, color='#ffffff', linewidth=0.6, linestyle='-')
            self.canvas.draw_idle()

    def on_axes_leave(self, event):
        if event.inaxes in self.axes_list:
            if self.canvas.widgetUnderMouse() != self.canvas:
                self.mouse_in_axes = False
                for i in range(4):
                    if self.cursor_lines[i] is not None:
                        self.cursor_lines[i].remove()
                        self.cursor_lines[i] = None
                self.canvas.draw_idle()

    def on_mouse_move(self, event):
        if self.mouse_in_axes and event.inaxes in self.axes_list:
            self.current_mouse_x = event.xdata
            for i in range(4):
                if self.cursor_lines[i] is not None:
                    self.cursor_lines[i].set_xdata([event.xdata, event.xdata])
            self.canvas.draw_idle()

    def on_mouse_scroll(self, event):
        if event.inaxes in self.axes_list:
            ax_idx = self.axes_list.index(event.inaxes)
            scale_factor = 1.15 if event.button == 'up' else 0.85
            self.zoom_scales[ax_idx] *= scale_factor
            self.update_y_axis(ax_idx)
            self.canvas.draw_idle()
            self.status_label.setText(f"手动缩放{self.axes_names[ax_idx]}波形 | 点击AUTO按钮恢复自动适配")

    def on_mouse_click(self, event):
        global select_start, select_end
        if event.inaxes not in self.axes_list:
            return

        # 右键双击：单独显示波形
        if event.button == 3 and event.dblclick:
            if event.inaxes == self.ax_raw_left:
                title = "原始左声道(蓝牙输出)"
                with lock:
                    data = np.array(audio_raw_left)
                color = '#1f77b4'
            elif event.inaxes == self.ax_raw_right:
                title = "原始右声道(蓝牙输出)"
                with lock:
                    data = np.array(audio_raw_right)
                color = '#ff4b4b'
            elif event.inaxes == self.ax_mod_left:
                title = "调制左声道(3.5mm输出)"
                with lock:
                    data = np.array(audio_mod_left)
                color = '#1f77b4'
            else:
                title = "调制右声道(3.5mm输出)"
                with lock:
                    data = np.array(audio_mod_right)
                color = '#ff4b4b'
            dialog = SingleWaveDialog(title, self.time_axis, data, color, self)
            dialog.exec_()
            return

        # 左键单击：选取范围（仅暂停时）
        if event.button == 1 and not event.dblclick and paused:
            click_x = event.xdata
            sample_idx = np.argmin(np.abs(self.time_axis - click_x))
            if select_start == -1:
                select_start = sample_idx
                self.status_label.setText(f"已选起点：{sample_idx}，请点击终点 | A/D键左右移动波形")
            elif select_end == -1:
                select_end = sample_idx
                if select_start > select_end:
                    select_start, select_end = select_end, select_start
                self.status_label.setText(f"已选范围：{select_start} ~ {select_end}，共{select_end-select_start+1}个采样点 | A/D键左右移动波形")
                self.apply_btn.setEnabled(True)
                self.load_table_data()

    # 键盘事件：A/D键左右移动
    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_A:
            self.x_offset = max(0, self.x_offset - self.x_step)
            self.update_x_limits()
        elif event.key() == Qt.Key_D:
            max_offset = self.x_total_range * 0.7
            self.x_offset = min(max_offset, self.x_offset + self.x_step)
            self.update_x_limits()
        else:
            super().keyPressEvent(event)

    def update_x_limits(self):
        x_min = self.x_offset
        x_max = self.x_offset + self.x_total_range
        for ax in self.axes_list:
            ax.set_xlim(x_min, x_max)
        self.canvas.draw_idle()

    # AUTO Y轴核心函数
    def update_y_axis(self, ax_idx):
        if ax_idx == 0:
            with lock:
                data = np.array(audio_raw_left)
        elif ax_idx == 1:
            with lock:
                data = np.array(audio_raw_right)
        elif ax_idx == 2:
            with lock:
                data = np.array(audio_mod_left)
        else:
            with lock:
                data = np.array(audio_mod_right)
        
        y_max = np.max(data)
        y_min = np.min(data)
        y_range = y_max - y_min
        y_margin = y_range * 0.1 if y_range != 0 else 0.1
        
        final_y_min = y_min - y_margin
        final_y_max = y_max + y_margin
        final_range = (final_y_max - final_y_min) / self.zoom_scales[ax_idx]
        final_center = (final_y_max + final_y_min) / 2
        
        self.axes_list[ax_idx].set_ylim(final_center - final_range/2, final_center + final_range/2)

    # 波形更新函数
    def update_wave(self, frame):
        global select_highlight_raw_left, select_highlight_raw_right
        global select_highlight_mod_left, select_highlight_mod_right
        
        if not paused:
            with lock:
                left_np_raw = np.array(audio_raw_left)
                right_np_raw = np.array(audio_raw_right)
                left_np_mod = np.array(audio_mod_left)
                right_np_mod = np.array(audio_mod_right)
            
            self.line_raw_left.set_ydata(left_np_raw)
            self.line_raw_right.set_ydata(right_np_raw)
            self.line_mod_left.set_ydata(left_np_mod)
            self.line_mod_right.set_ydata(right_np_mod)
            
            for i in range(4):
                if abs(self.zoom_scales[i] - 1.0) < 0.01:
                    self.update_y_axis(i)

        # 更新选取高亮
        if select_start != -1 and select_end != -1:
            highlights = [select_highlight_raw_left, select_highlight_raw_right, 
                         select_highlight_mod_left, select_highlight_mod_right]
            for h in highlights:
                if h is not None:
                    h.remove()
            t_start = self.time_axis[select_start]
            t_end = self.time_axis[select_end]
            select_highlight_raw_left = self.ax_raw_left.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_raw_right = self.ax_raw_right.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_mod_left = self.ax_mod_left.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_mod_right = self.ax_mod_right.axvspan(t_start, t_end, color='yellow', alpha=0.2)

        # 确保直线始终存在
        if self.mouse_in_axes and self.cursor_lines[0] is None:
            for i, ax in enumerate(self.axes_list):
                self.cursor_lines[i] = ax.axvline(x=self.current_mouse_x, color='#ffffff', linewidth=0.6, linestyle='-')

    # 加载数据到表格
    def load_table_data(self):
        global select_start, select_end
        with lock:
            left_np = np.array(audio_raw_left)
            right_np = np.array(audio_raw_right)

        select_len = select_end - select_start + 1
        self.left_table.setRowCount(select_len)
        for i in range(select_len):
            idx = select_start + i
            self.left_table.setItem(i, 0, QTableWidgetItem(str(idx)))
            self.left_table.setItem(i, 1, QTableWidgetItem(f"{left_np[idx]:.6f}"))

        self.right_table.setRowCount(select_len)
        for i in range(select_len):
            idx = select_start + i
            self.right_table.setItem(i, 0, QTableWidgetItem(str(idx)))
            self.right_table.setItem(i, 1, QTableWidgetItem(f"{right_np[idx]:.6f}"))

    # 应用修改到波形
    def apply_modify(self):
        global select_start, select_end
        if select_start == -1 or select_end == -1:
            return

        with lock:
            left_list_mod = list(audio_mod_left)
            right_list_mod = list(audio_mod_right)

            select_len = select_end - select_start + 1
            for i in range(select_len):
                idx = select_start + i
                try:
                    new_left_val = float(self.left_table.item(i, 1).text())
                    new_right_val = float(self.right_table.item(i, 1).text())
                    new_left_val = np.clip(new_left_val, -1.0, 1.0)
                    new_right_val = np.clip(new_right_val, -1.0, 1.0)
                    left_list_mod[idx] = new_left_val
                    right_list_mod[idx] = new_right_val
                except:
                    QMessageBox.warning(self, "警告", f"第{i}行数据格式错误，已跳过")
                    continue

            audio_mod_left.clear()
            audio_mod_left.extend(left_list_mod)
            audio_mod_right.clear()
            audio_mod_right.extend(right_list_mod)

        QMessageBox.information(self, "成功", "已应用修改，调制后波形已更新！")
        self.canvas.draw()

    # 暂停/继续波形刷新
    def toggle_pause(self):
        global paused
        paused = not paused
        if paused:
            self.pause_btn.setText("继续波形刷新")
            self.status_label.setText("已暂停波形刷新，可点击波形选取范围 | A/D键左右移动波形")
        else:
            self.pause_btn.setText("暂停波形刷新")
            self.reset_select()
            self.status_label.setText("波形状态：运行中 | A/D键左右移动波形")

    # 重置选取
    def reset_select(self):
        global select_start, select_end
        global select_highlight_raw_left, select_highlight_raw_right
        global select_highlight_mod_left, select_highlight_mod_right
        
        select_start = -1
        select_end = -1
        highlights = [select_highlight_raw_left, select_highlight_raw_right, 
                     select_highlight_mod_left, select_highlight_mod_right]
        for i in range(4):
            if highlights[i] is not None:
                highlights[i].remove()
                highlights[i] = None
        
        self.left_table.setRowCount(0)
        self.right_table.setRowCount(0)
        self.apply_btn.setEnabled(False)
        self.status_label.setText("波形状态：运行中 | A/D键左右移动波形")
        self.canvas.draw()

    # 窗口关闭事件
    def closeEvent(self, event):
        global running, audio_running
        running = False
        audio_running = False
        # 关闭所有音频流
        self.stop_audio()
        event.accept()

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 启动警告弹窗
    warn_box = QMessageBox()
    warn_box.setWindowTitle("警告")
    warn_box.setText("注意：该程序仅适用于专用类型代码\n使用前请先在系统中配对连接好蓝牙耳机，插入3.5mm耳机")
    warn_box.setIcon(QMessageBox.Warning)
    confirm_btn = warn_box.addButton("是，我已了解", QMessageBox.AcceptRole)
    warn_box.setStyleSheet("""
        QLabel{
            font-size:24px;
            color: #ffffff;
            min-width: 600px;
            padding: 30px;
        } 
        QPushButton{
            font-size:20px; 
            color: #ffffff;
            padding:15px 40px;
            min-width: 180px;
            border-radius: 10px;
            background-color: #3c3c3c;
            border: 1px solid #555555;
        }
        QPushButton:hover{
            background-color: #4c4c4c;
        }
        QMessageBox{
            background-color: #1a1a1a;
            min-width: 700px;
        }
    """)
    warn_box.exec_()

    # 启动主窗口
    window = AudioVisualizer()
    window.show()

    sys.exit(app.exec_())