import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QTableWidget, QTableWidgetItem, QPushButton, QLabel, QMessageBox, QDialog)
from PyQt5.QtGui import QColor, QPalette, QKeyEvent
from PyQt5.QtCore import Qt
import threading
from collections import deque
import platform

# ===================== 配置参数（与STM32端完全匹配） =====================
SAMPLE_RATE = 48000
BUFFER_SIZE = 2048  # 波形显示的总采样点数
ITM_TARGET = "stm32f103c8"
ITM_CHANNEL = 0

# ========== 版本号保持1.4.1不变 ==========
VERSION = "1.4.1"
# ==========================================

# ===================== 全局数据 =====================
# 原始数据缓冲区
left_data_raw = deque(maxlen=BUFFER_SIZE)
right_data_raw = deque(maxlen=BUFFER_SIZE)
# 修改后数据缓冲区
left_data_mod = deque(maxlen=BUFFER_SIZE)
right_data_mod = deque(maxlen=BUFFER_SIZE)
# 初始化缓冲区
for _ in range(BUFFER_SIZE):
    left_data_raw.append(0)
    right_data_raw.append(0)
    left_data_mod.append(0)
    right_data_mod.append(0)

lock = threading.Lock()
running = True
paused = False

# 选取范围变量
select_start = -1
select_end = -1
# 四图高亮对象
select_highlight_raw_left = None
select_highlight_raw_right = None
select_highlight_mod_left = None
select_highlight_mod_right = None

# ===================== ITM数据接收线程（PA13/14，优化后带校验） =====================
def itm_receive_thread():
    from pyocd.core.helpers import ConnectHelper
    from pyocd.debug.itm import ITMDecoder

    print("正在连接ST-Link，接收PA13/14的ADC原始信号...")
    try:
        with ConnectHelper.session_with_chosen_probe(target_override=ITM_TARGET) as session:
            target = session.target
            itm = ITMDecoder(session)
            
            target.resume()
            itm.enable(ITM_CHANNEL)
            print("连接成功！开始接收ADC原始数字信号...")

            def itm_data_callback(channel, data):
                global paused
                # 帧校验，仅处理通道0、4字节完整帧、数据范围合法的音频数据
                if channel == ITM_CHANNEL and len(data) == 4 and not paused:
                    try:
                        left_raw = np.int16(int.from_bytes(data[0:2], byteorder='little', signed=True))
                        right_raw = np.int16(int.from_bytes(data[2:4], byteorder='little', signed=True))
                        # 校验16位有符号数范围，过滤异常数据
                        if -32768 <= left_raw <= 32767 and -32768 <= right_raw <= 32767:
                            with lock:
                                left_data_raw.append(left_raw)
                                right_data_raw.append(right_raw)
                                # 原始数据同步到修改数据（未修改时保持一致）
                                left_data_mod.append(left_raw)
                                right_data_mod.append(right_raw)
                    except:
                        pass

            itm.subscribe(ITM_CHANNEL, itm_data_callback)
            
            while running:
                itm.poll()
    except Exception as e:
        print(f"连接失败：{e}")
        QMessageBox.critical(None, "错误", f"ST-Link连接失败：{str(e)}\n请确认ST-Link已连接、芯片处于调试运行状态")

# ========== 增强：独立显示波形图的弹窗类（带垂直线+滚轮缩放+AUTO Y轴） ==========
class SingleWaveDialog(QDialog):
    def __init__(self, title, time_data, wave_data, color, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setGeometry(200, 200, 1300, 800)
        
        # 数据保存
        self.time_data = time_data
        self.wave_data = wave_data
        self.color = color
        self.zoom_scale = 1.0  # 缩放比例
        
        # 设置黑色主题
        self.setStyleSheet("background-color: #1a1a1a;")
        
        # 布局
        layout = QVBoxLayout(self)
        
        # 创建单独的波形图
        self.fig, self.ax = plt.subplots(figsize=(13, 7))
        self.fig.patch.set_facecolor('#1a1a1a')
        self.ax.set_facecolor('#1a1a1a')
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        
        # 鼠标跟随垂直线
        self.cursor_line = None
        self.mouse_in_axes = False
        
        # 绘制波形
        self.line, = self.ax.plot(time_data, wave_data, color=color, linewidth=1.0)
        self.ax.set_title(title, fontsize=19, color='#ffffff')
        self.ax.set_xlabel("时间 (ms)", fontsize=16, color='#ffffff')
        self.ax.set_ylabel("ADC原始数值", fontsize=16, color='#ffffff')
        self.ax.tick_params(axis='x', colors='#ffffff', labelsize=14)
        self.ax.tick_params(axis='y', colors='#ffffff', labelsize=14)
        self.ax.grid(True, alpha=0.3, color='#666666')
        
        # AUTO Y轴：自动识别最大最小值，留出10%空余
        self.y_max = np.max(np.abs(wave_data))
        self.y_min = -self.y_max
        y_margin = (self.y_max - self.y_min) * 0.1
        self.ax.set_ylim(self.y_min - y_margin, self.y_max + y_margin)
        self.ax.set_xlim(0, time_data[-1])
        
        # 绑定鼠标事件
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        self.canvas.mpl_connect('scroll_event', self.on_mouse_scroll)
        
        self.canvas.draw()

    # 鼠标进入事件
    def on_axes_enter(self, event):
        if event.inaxes == self.ax:
            self.mouse_in_axes = True
            if self.cursor_line is None:
                self.cursor_line = self.ax.axvline(x=event.xdata, color='#ffffff', linewidth=0.7, linestyle='-')
            self.canvas.draw_idle()

    # 鼠标离开事件
    def on_axes_leave(self, event):
        if event.inaxes == self.ax:
            self.mouse_in_axes = False
            if self.cursor_line is not None:
                self.cursor_line.remove()
                self.cursor_line = None
            self.canvas.draw_idle()

    # 零延迟鼠标移动
    def on_mouse_move(self, event):
        if self.mouse_in_axes and event.inaxes == self.ax:
            if self.cursor_line is not None:
                self.cursor_line.set_xdata([event.xdata, event.xdata])
                self.canvas.draw_idle()

    # 滚轮缩放
    def on_mouse_scroll(self, event):
        if event.inaxes == self.ax:
            # 滚轮向上：放大，滚轮向下：缩小
            scale_factor = 1.1 if event.button == 'up' else 0.9
            self.zoom_scale *= scale_factor
            
            # 计算新的Y轴范围
            y_range = (self.y_max - self.y_min) / self.zoom_scale
            y_center = (self.y_max + self.y_min) / 2
            self.ax.set_ylim(y_center - y_range/2, y_center + y_range/2)
            self.canvas.draw_idle()
# ==============================================================

# ===================== 主窗口 =====================
class AudioVisualizer(QMainWindow):
    def __init__(self):
        super().__init__()
        # 窗口标题保持不变
        self.setWindowTitle(f"Project 1 Test Tool {VERSION} (By SGH)")
        self.setGeometry(100, 100, 1600, 1100)

        # 中文乱码修复
        self.setup_chinese_font()

        # 灰黑色主题+超大按钮文字设置
        self.setup_dark_theme()

        # 主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # ========== 4个波形图布局（2行2列） ==========
        self.fig, ((self.ax_raw_left, self.ax_raw_right), 
                   (self.ax_mod_left, self.ax_mod_right)) = plt.subplots(2, 2, figsize=(16, 8), sharex=True)
        self.fig.patch.set_facecolor('#1a1a1a')
        # 四图统一设置灰黑色背景
        self.axes_list = [self.ax_raw_left, self.ax_raw_right, self.ax_mod_left, self.ax_mod_right]
        self.axes_names = ["原始左", "原始右", "修改左", "修改右"]
        for ax in self.axes_list:
            ax.set_facecolor('#1a1a1a')
        self.fig.subplots_adjust(hspace=0.35, wspace=0.25)  # 调整四图间距
        self.canvas = FigureCanvas(self.fig)
        main_layout.addWidget(self.canvas)

        # 鼠标跟随垂直线（四图同步）
        self.cursor_lines = [None, None, None, None]  # 原始左、原始右、修改左、修改右
        self.mouse_in_axes = False  # 标记鼠标是否在波形图内
        self.current_mouse_x = 0  # 记录当前鼠标X位置
        # 四图独立缩放比例
        self.zoom_scales = [1.0, 1.0, 1.0, 1.0]
        # X轴偏移量（用于左右移动）
        self.x_offset = 0
        self.x_step = 50  # 每次移动的步长（ms）
        self.x_total_range = BUFFER_SIZE / SAMPLE_RATE * 1000  # 总时间范围

        # ========== 四波形图初始化与样式设置 ==========
        self.time_axis = np.linspace(0, self.x_total_range, BUFFER_SIZE)
        # 原始左声道
        self.line_raw_left, = self.ax_raw_left.plot(self.time_axis, np.zeros(BUFFER_SIZE), color='#1f77b4', linewidth=0.9)
        # 原始右声道
        self.line_raw_right, = self.ax_raw_right.plot(self.time_axis, np.zeros(BUFFER_SIZE), color='#ff4b4b', linewidth=0.9)
        # 修改左声道
        self.line_mod_left, = self.ax_mod_left.plot(self.time_axis, np.zeros(BUFFER_SIZE), color='#1f77b4', linewidth=0.9, linestyle='--')
        # 修改右声道
        self.line_mod_right, = self.ax_mod_right.plot(self.time_axis, np.zeros(BUFFER_SIZE), color='#ff4b4b', linewidth=0.9, linestyle='--')
        
        # 原始左声道图样式
        self.ax_raw_left.set_title("原始左声道", fontsize=16, color='#ffffff', pad=10)
        self.ax_raw_left.set_ylabel("ADC数值", fontsize=14, color='#ffffff')
        self.ax_raw_left.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_raw_left.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_raw_left.grid(True, alpha=0.3, color='#666666')
        self.ax_raw_left.text(0.01, 0.98, '原始', color='#1f77b4', fontsize=13, 
                              transform=self.ax_raw_left.transAxes, va='top', fontweight='bold')

        # 原始右声道图样式
        self.ax_raw_right.set_title("原始右声道", fontsize=16, color='#ffffff', pad=10)
        self.ax_raw_right.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_raw_right.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_raw_right.grid(True, alpha=0.3, color='#666666')
        self.ax_raw_right.text(0.01, 0.98, '原始', color='#ff4b4b', fontsize=13, 
                              transform=self.ax_raw_right.transAxes, va='top', fontweight='bold')

        # 修改左声道图样式
        self.ax_mod_left.set_title("修改左声道", fontsize=16, color='#ffffff', pad=10)
        self.ax_mod_left.set_xlabel("时间 (ms)", fontsize=14, color='#ffffff')
        self.ax_mod_left.set_ylabel("ADC数值", fontsize=14, color='#ffffff')
        self.ax_mod_left.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_mod_left.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_mod_left.grid(True, alpha=0.3, color='#666666')
        self.ax_mod_left.text(0.01, 0.98, '修改', color='#1f77b4', fontsize=13, 
                              transform=self.ax_mod_left.transAxes, va='top', fontweight='bold')

        # 修改右声道图样式
        self.ax_mod_right.set_title("修改右声道", fontsize=16, color='#ffffff', pad=10)
        self.ax_mod_right.set_xlabel("时间 (ms)", fontsize=14, color='#ffffff')
        self.ax_mod_right.tick_params(axis='y', colors='#ffffff', labelsize=12)
        self.ax_mod_right.tick_params(axis='x', colors='#ffffff', labelsize=12)
        self.ax_mod_right.grid(True, alpha=0.3, color='#666666')
        self.ax_mod_right.text(0.01, 0.98, '修改', color='#ff4b4b', fontsize=13, 
                              transform=self.ax_mod_right.transAxes, va='top', fontweight='bold')
        self.ax_mod_right.set_xlim(0, self.x_total_range)

        # ========== 核心修改：新增独立AUTO按钮，与暂停接收同样式 ==========
        btn_layout = QHBoxLayout()
        self.pause_btn = QPushButton("暂停接收")
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.reset_btn = QPushButton("重置选取")
        self.reset_btn.clicked.connect(self.reset_select)
        # 新增独立AUTO按钮
        self.auto_btn = QPushButton("AUTO 自动Y轴")
        self.auto_btn.clicked.connect(self.auto_y_axis)
        self.apply_btn = QPushButton("应用修改到波形")
        self.apply_btn.clicked.connect(self.apply_modify)
        self.apply_btn.setEnabled(False)

        # 按钮布局
        btn_layout.addWidget(self.pause_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.auto_btn)
        self.status_label = QLabel("选取范围状态：未选取 | A/D键左右移动波形")
        btn_layout.addWidget(self.status_label)
        btn_layout.addStretch()
        btn_layout.addWidget(self.apply_btn)
        main_layout.addLayout(btn_layout)
        # ==============================================================

        # 3. 原始数据表格区域
        table_layout = QHBoxLayout()
        # 左声道表格
        left_table_widget = QWidget()
        left_table_layout = QVBoxLayout(left_table_widget)
        left_table_layout.addWidget(QLabel("左声道原始数字信号（选取范围内）"))
        self.left_table = QTableWidget()
        self.left_table.setColumnCount(2)
        self.left_table.setHorizontalHeaderLabels(["采样点序号", "ADC原始值"])
        self.setup_table_dark_theme(self.left_table)
        left_table_layout.addWidget(self.left_table)
        table_layout.addWidget(left_table_widget)

        # 右声道表格
        right_table_widget = QWidget()
        right_table_layout = QVBoxLayout(right_table_widget)
        right_table_layout.addWidget(QLabel("右声道原始数字信号（选取范围内）"))
        self.right_table = QTableWidget()
        self.right_table.setColumnCount(2)
        self.right_table.setHorizontalHeaderLabels(["采样点序号", "ADC原始值"])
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

        # 全量重绘，彻底解决直线不稳定问题
        self.ani = FuncAnimation(self.fig, self.update_wave, interval=20, blit=False)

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

    # 按钮主题设置，AUTO按钮自动继承同样式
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

        # 按钮样式统一，AUTO按钮自动适配
        self.setStyleSheet("""
            QPushButton {
                background-color: #3c3c3c;
                color: #ffffff;
                border: 1px solid #555555;
                padding: 10px 30px;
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

    # ========== 核心新增：AUTO按钮点击事件 ==========
    def auto_y_axis(self):
        # 重置所有波形图的缩放比例为1.0
        self.zoom_scales = [1.0, 1.0, 1.0, 1.0]
        # 为每个波形图更新自动Y轴
        for i in range(4):
            self.update_y_axis(i)
        # 刷新画布
        self.canvas.draw_idle()
        # 更新状态提示
        self.status_label.setText("已重置为AUTO自动Y轴模式 | A/D键左右移动波形")
    # ======================================================

    # 四图同步：鼠标进入波形图事件
    def on_axes_enter(self, event):
        if event.inaxes in self.axes_list:
            self.mouse_in_axes = True
            self.current_mouse_x = event.xdata
            # 四图同步创建垂直线
            for i, ax in enumerate(self.axes_list):
                if self.cursor_lines[i] is None:
                    self.cursor_lines[i] = ax.axvline(x=event.xdata, color='#ffffff', linewidth=0.6, linestyle='-')
            self.canvas.draw_idle()

    # 四图同步：鼠标离开波形图事件
    def on_axes_leave(self, event):
        if event.inaxes in self.axes_list:
            # 检查鼠标是否还在其他图上
            if self.canvas.widgetUnderMouse() != self.canvas:
                self.mouse_in_axes = False
                for i in range(4):
                    if self.cursor_lines[i] is not None:
                        self.cursor_lines[i].remove()
                        self.cursor_lines[i] = None
                self.canvas.draw_idle()

    # 零延迟鼠标移动
    def on_mouse_move(self, event):
        if self.mouse_in_axes and event.inaxes in self.axes_list:
            self.current_mouse_x = event.xdata
            # 直接更新所有直线位置
            for i in range(4):
                if self.cursor_lines[i] is not None:
                    self.cursor_lines[i].set_xdata([event.xdata, event.xdata])
            self.canvas.draw_idle()

    # 主界面四图滚轮缩放
    def on_mouse_scroll(self, event):
        if event.inaxes in self.axes_list:
            # 找到当前鼠标在哪个图上
            ax_idx = self.axes_list.index(event.inaxes)
            
            # 滚轮向上：放大，滚轮向下：缩小
            scale_factor = 1.15 if event.button == 'up' else 0.85
            self.zoom_scales[ax_idx] *= scale_factor
            
            # 重新计算Y轴范围
            self.update_y_axis(ax_idx)
            self.canvas.draw_idle()
            # 更新状态提示
            self.status_label.setText(f"手动缩放{self.axes_names[ax_idx]}波形 | 点击AUTO按钮恢复自动适配")

    # 鼠标点击事件（左键选取，右键双击单独显示）
    def on_mouse_click(self, event):
        global select_start, select_end
        
        # 检查是否在波形图内
        if event.inaxes not in self.axes_list:
            return

        # 右键双击：单独显示波形图
        if event.button == 3 and event.dblclick:
            # 判断点击的是哪个图
            if event.inaxes == self.ax_raw_left:
                title = "原始左声道波形"
                with lock:
                    data = np.array(left_data_raw)
                color = '#1f77b4'
            elif event.inaxes == self.ax_raw_right:
                title = "原始右声道波形"
                with lock:
                    data = np.array(right_data_raw)
                color = '#ff4b4b'
            elif event.inaxes == self.ax_mod_left:
                title = "修改左声道波形"
                with lock:
                    data = np.array(left_data_mod)
                color = '#1f77b4'
            else:  # 修改右声道
                title = "修改右声道波形"
                with lock:
                    data = np.array(right_data_mod)
                color = '#ff4b4b'
            
            # 弹出单独显示窗口
            dialog = SingleWaveDialog(title, self.time_axis, data, color, self)
            dialog.exec_()
            return

        # 左键单击：选取范围（仅暂停时）
        if event.button == 1 and not event.dblclick and paused:
            click_x = event.xdata
            sample_idx = np.argmin(np.abs(self.time_axis - click_x))

            # 第一次点击：选起点
            if select_start == -1:
                select_start = sample_idx
                self.status_label.setText(f"已选起点：{sample_idx}，请点击终点 | A/D键左右移动波形")
            # 第二次点击：选终点
            elif select_end == -1:
                select_end = sample_idx
                # 确保起点<终点
                if select_start > select_end:
                    select_start, select_end = select_end, select_start
                self.status_label.setText(f"已选范围：{select_start} ~ {select_end}，共{select_end-select_start+1}个采样点 | A/D键左右移动波形")
                self.apply_btn.setEnabled(True)
                # 加载选中范围的原始数据到表格
                self.load_table_data()

    # A/D键左右移动波形
    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_A:
            # A键：向左移动
            self.x_offset = max(0, self.x_offset - self.x_step)
            self.update_x_limits()
        elif event.key() == Qt.Key_D:
            # D键：向右移动
            max_offset = self.x_total_range * 0.7  # 最大移动到70%位置
            self.x_offset = min(max_offset, self.x_offset + self.x_step)
            self.update_x_limits()
        else:
            super().keyPressEvent(event)

    def update_x_limits(self):
        # 更新所有图的X轴范围，确保连续
        x_min = self.x_offset
        x_max = self.x_offset + self.x_total_range
        for ax in self.axes_list:
            ax.set_xlim(x_min, x_max)
        self.canvas.draw_idle()

    # AUTO Y轴核心更新函数
    def update_y_axis(self, ax_idx):
        # 获取对应的数据
        if ax_idx == 0:
            with lock:
                data = np.array(left_data_raw)
        elif ax_idx == 1:
            with lock:
                data = np.array(right_data_raw)
        elif ax_idx == 2:
            with lock:
                data = np.array(left_data_mod)
        else:
            with lock:
                data = np.array(right_data_mod)
        
        # 自动识别最大最小值
        y_max = np.max(data)
        y_min = np.min(data)
        
        # 留出10%的空余
        y_range = y_max - y_min
        y_margin = y_range * 0.1 if y_range != 0 else 100
        
        # 应用缩放比例
        final_y_min = y_min - y_margin
        final_y_max = y_max + y_margin
        final_range = (final_y_max - final_y_min) / self.zoom_scales[ax_idx]
        final_center = (final_y_max + final_y_min) / 2
        
        # 设置Y轴范围
        self.axes_list[ax_idx].set_ylim(final_center - final_range/2, final_center + final_range/2)

    # 四图同步：波形更新函数
    def update_wave(self, frame):
        global select_highlight_raw_left, select_highlight_raw_right
        global select_highlight_mod_left, select_highlight_mod_right
        
        # 更新波形数据
        if not paused:
            with lock:
                left_np_raw = np.array(left_data_raw)
                right_np_raw = np.array(right_data_raw)
                left_np_mod = np.array(left_data_mod)
                right_np_mod = np.array(right_data_mod)
            
            # 更新四个波形
            self.line_raw_left.set_ydata(left_np_raw)
            self.line_raw_right.set_ydata(right_np_raw)
            self.line_mod_left.set_ydata(left_np_mod)
            self.line_mod_right.set_ydata(right_np_mod)
            
            # AUTO Y轴：仅在缩放比例为1时自动更新
            for i in range(4):
                if abs(self.zoom_scales[i] - 1.0) < 0.01:
                    self.update_y_axis(i)

        # 四图同步更新选取高亮
        if select_start != -1 and select_end != -1:
            # 移除旧高亮
            highlights = [select_highlight_raw_left, select_highlight_raw_right, 
                         select_highlight_mod_left, select_highlight_mod_right]
            for h in highlights:
                if h is not None:
                    h.remove()
            # 创建新高亮
            t_start = self.time_axis[select_start]
            t_end = self.time_axis[select_end]
            select_highlight_raw_left = self.ax_raw_left.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_raw_right = self.ax_raw_right.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_mod_left = self.ax_mod_left.axvspan(t_start, t_end, color='yellow', alpha=0.2)
            select_highlight_mod_right = self.ax_mod_right.axvspan(t_start, t_end, color='yellow', alpha=0.2)

        # 四图同步确保直线始终存在
        if self.mouse_in_axes and self.cursor_lines[0] is None:
            for i, ax in enumerate(self.axes_list):
                self.cursor_lines[i] = ax.axvline(x=self.current_mouse_x, color='#ffffff', linewidth=0.6, linestyle='-')

    # 加载原始数据到表格
    def load_table_data(self):
        global select_start, select_end
        with lock:
            left_np = np.array(left_data_raw)
            right_np = np.array(right_data_raw)

        select_len = select_end - select_start + 1
        # 更新左声道表格
        self.left_table.setRowCount(select_len)
        for i in range(select_len):
            idx = select_start + i
            self.left_table.setItem(i, 0, QTableWidgetItem(str(idx)))
            self.left_table.setItem(i, 1, QTableWidgetItem(str(left_np[idx])))

        # 更新右声道表格
        self.right_table.setRowCount(select_len)
        for i in range(select_len):
            idx = select_start + i
            self.right_table.setItem(i, 0, QTableWidgetItem(str(idx)))
            self.right_table.setItem(i, 1, QTableWidgetItem(str(right_np[idx])))

    # 应用修改到波形
    def apply_modify(self):
        global select_start, select_end
        if select_start == -1 or select_end == -1:
            return

        with lock:
            left_list_mod = list(left_data_mod)
            right_list_mod = list(right_data_mod)

            select_len = select_end - select_start + 1
            for i in range(select_len):
                idx = select_start + i
                try:
                    new_left_val = int(self.left_table.item(i, 1).text())
                    new_right_val = int(self.right_table.item(i, 1).text())
                    left_list_mod[idx] = new_left_val
                    right_list_mod[idx] = new_right_val
                except:
                    QMessageBox.warning(self, "警告", f"第{i}行数据格式错误，已跳过")
                    continue

            left_data_mod.clear()
            left_data_mod.extend(left_list_mod)
            right_data_mod.clear()
            right_data_mod.extend(right_list_mod)

        QMessageBox.information(self, "成功", "已应用修改，修改后波形已更新！")
        self.canvas.draw()

    # 暂停/继续接收功能
    def toggle_pause(self):
        global paused
        paused = not paused
        if paused:
            self.pause_btn.setText("继续接收")
            self.status_label.setText("已暂停，可点击波形选取范围 | A/D键左右移动波形")
        else:
            self.pause_btn.setText("暂停接收")
            self.reset_select()
            self.status_label.setText("正在接收数据，暂停后可选取范围 | A/D键左右移动波形")

    # 重置选取功能
    def reset_select(self):
        global select_start, select_end
        global select_highlight_raw_left, select_highlight_raw_right
        global select_highlight_mod_left, select_highlight_mod_right
        
        select_start = -1
        select_end = -1
        
        # 移除四图高亮
        highlights = [select_highlight_raw_left, select_highlight_raw_right, 
                     select_highlight_mod_left, select_highlight_mod_right]
        for i in range(4):
            if highlights[i] is not None:
                highlights[i].remove()
                highlights[i] = None
        
        # 清空表格
        self.left_table.setRowCount(0)
        self.right_table.setRowCount(0)
        self.apply_btn.setEnabled(False)
        self.status_label.setText("选取范围状态：未选取 | A/D键左右移动波形")
        self.canvas.draw()

    # 窗口关闭事件
    def closeEvent(self, event):
        global running
        running = False
        event.accept()

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 超大警告弹窗，保持不变
    warn_box = QMessageBox()
    warn_box.setWindowTitle("警告")
    warn_box.setText("注意：该程序仅适用于专用类型代码")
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

    window = AudioVisualizer()
    window.show()

    receive_thread = threading.Thread(target=itm_receive_thread, daemon=True)
    receive_thread.start()

    sys.exit(app.exec_())