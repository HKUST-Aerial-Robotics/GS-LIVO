# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
# rqt live view of the Gaussian map; the node renders every view on its GPU (src/gs_viewer.cpp), the same as for web/viewer.html.
import json
import math
import threading
import time
import urllib.request

import numpy as np
import rospy
from python_qt_binding.QtCore import QLineF, QSize, Qt, QTimer, Signal
from python_qt_binding.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from python_qt_binding.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget
from rqt_gui_py.plugin import Plugin

MODES = [('follow', 'Follow'), ('chase', 'Follow + heading'), ('first', 'Camera view'), ('free', 'Free')]
SHAPES = ['Splats', 'Ellipsoids', 'Points']
COLOURS = ['RGB', 'Thin axis', 'LiDAR normal', 'Angle to LiDAR normal', 'Distance to LiDAR plane', 'Longest axis', 'Shortest axis',
           'Opacity', 'Depth', 'Sliding window (green)']
# colour modes with a scale: name, unit, default maximum
SCALES = {3: ('Thin axis to LiDAR normal', '°', 90), 4: ('Distance to LiDAR plane', 'cm', 5), 5: ('Longest axis', 'cm', 30),
          6: ('Shortest axis', 'cm', 5), 7: ('Opacity', '', 1), 8: ('Depth', 'm', 30)}
UPS = ['+z', '-z', '+y', '-y', '+x', '-x']
RESOLUTIONS = [('Full', 1.0), ('3/4', 0.75), ('1/2', 0.5)]
START_DIST, NEAR = 8.0, 0.05


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# rows of Rcw: the camera axes (right, down, forward) in the world
def pose_r(T):
    return np.array([T[0:3], T[4:7], T[8:11]], dtype=float)


def pose_c(T):
    return -pose_r(T).T @ np.array([T[3], T[7], T[11]], dtype=float)


def labelled(text, widget):
    box = QWidget()
    layout = QHBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel(text))
    layout.addWidget(widget)
    return box


def slider(lo, hi, value):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.setFixedWidth(110)
    return s


class Canvas(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)

    def sizeHint(self):
        return QSize(1280, 720)

    def paintEvent(self, event):
        self.owner.paint(self)

    def mousePressEvent(self, e):
        self.owner.press(e)

    def mouseMoveEvent(self, e):
        self.owner.move(e)

    def mouseReleaseEvent(self, e):
        self.owner.drag = None

    def mouseDoubleClickEvent(self, e):
        self.owner.pick(e)

    def wheelEvent(self, e):
        self.owner.wheel(e)

    def keyPressEvent(self, e):
        if e.text():
            self.owner.keys.add(e.text().lower())

    def keyReleaseEvent(self, e):
        if e.text() and not e.isAutoRepeat():
            self.owner.keys.discard(e.text().lower())

    def focusOutEvent(self, e):
        self.owner.keys.clear()


class ViewerWidget(QWidget):
    frame_ready = Signal(object)
    trajectory_ready = Signal(object)
    images_ready = Signal(object)

    def __init__(self, url):
        super().__init__()
        self.url, self.opener = url, urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.target, self.dist, self.yaw, self.pitch = np.zeros(3), START_DIST, math.pi, 0.5
        self.state, self.started, self.last_center, self.image, self.shown = None, False, None, None, None
        self.traj, self.traj_n, self.keys, self.drag = np.zeros((0, 3)), 0, set(), None
        self.fps, self.last_frame, self.offline = 0.0, 0.0, False
        self.lock, self.request, self.running = threading.Lock(), None, True

        self.mode, self.shape, self.color, self.up, self.res = QComboBox(), QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for key, label in MODES:
            self.mode.addItem(label, key)
        self.shape.addItems(SHAPES)
        self.color.addItems(COLOURS)
        self.up.addItems(UPS)
        for label, scale in RESOLUTIONS:
            self.res.addItem(label, scale)
        self.show_traj, self.show_cam, self.show_grid, self.white = (QCheckBox('Trajectory'), QCheckBox('Camera'), QCheckBox('Grid'),
                                                                     QCheckBox('White'))
        self.show_traj.setChecked(True)
        self.show_cam.setChecked(True)
        self.show_img, self.images_on = QCheckBox('Images'), True
        self.show_img.setChecked(True)
        reset = QPushButton('Go to current position')
        reset.clicked.connect(self.reset_view)
        # sliders in hundredths (Point px: tenths); Size is the logarithm of the scale factor
        self.max, self.size, self.px, self.op = slider(10, 300, 100), slider(-300, 150, 0), slider(5, 60, 15), slider(0, 90, 5)
        self.max_box, self.size_box = labelled('Scale max', self.max), labelled('Size', self.size)
        self.px_box, self.op_box = labelled('Point px', self.px), labelled('Min opacity', self.op)

        row1, row2 = QHBoxLayout(), QHBoxLayout()
        for w in (labelled('View', self.mode), labelled('Shape', self.shape), labelled('Colour', self.color), labelled('Up', self.up),
                  labelled('Resolution', self.res), self.show_traj, self.show_cam, self.show_grid, self.white, self.show_img, reset):
            row1.addWidget(w)
        row1.addStretch(1)
        for w in (self.max_box, self.size_box, self.px_box, self.op_box):
            row2.addWidget(w)
        row2.addStretch(1)
        row2.addWidget(QLabel('Left drag: rotate · right drag or Shift: pan · wheel: zoom · double click: rotate about that point · '
                              'W A S D Q E: move'))
        self.canvas, self.status = Canvas(self), QLabel('Connecting to ' + url)
        layout = QVBoxLayout(self)
        layout.addLayout(row1)
        layout.addLayout(row2)
        self.cam_img, self.ren_img, self.panel = QLabel(), QLabel(), QWidget()
        side = QVBoxLayout(self.panel)
        side.setContentsMargins(0, 0, 0, 0)
        for caption, label in (('Camera image', self.cam_img), ('Rendered by the mapping at the same pose', self.ren_img)):
            label.setFixedWidth(400)
            label.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
            side.addWidget(QLabel(caption))
            side.addWidget(label)
        side.addStretch(1)
        middle = QHBoxLayout()
        middle.addWidget(self.canvas, 1)
        middle.addWidget(self.panel)
        layout.addLayout(middle, 1)
        layout.addWidget(self.status)
        self.show_img.toggled.connect(self.panel.setVisible)
        for c in (self.shape, self.color):
            c.currentIndexChanged.connect(self.update_controls)
        self.update_controls()

        self.frame_ready.connect(self.on_frame)
        self.trajectory_ready.connect(self.on_trajectory)
        self.images_ready.connect(self.on_images)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.worker = threading.Thread(target=self.fetch_loop, daemon=True)
        self.worker.start()

    def stop(self):
        self.running = False
        self.timer.stop()
        self.worker.join(timeout=2.0)

    def mode_key(self):
        return self.mode.currentData()

    def set_mode(self, key):
        self.mode.setCurrentIndex(self.mode.findData(key))

    def up_basis(self):
        s = self.up.currentText()
        i = 'xyz'.index(s[1])
        up, e1 = np.zeros(3), np.zeros(3)
        up[i] = -1.0 if s[0] == '-' else 1.0
        e1[(i + 1) % 3] = 1.0
        return up, e1, np.cross(up, e1)

    def view_camera(self):
        st = self.state
        if self.mode_key() == 'first' and st and st['poses']:
            return pose_r(st['T']), pose_c(st['T']), 2 * math.atan(st['cam'][5] / 2 / st['cam'][1])
        up, e1, e2 = self.up_basis()
        cp = math.cos(self.pitch)
        d = e1 * cp * math.cos(self.yaw) + e2 * cp * math.sin(self.yaw) + up * math.sin(self.pitch)
        f = -d
        r = unit(np.cross(f, up))
        return np.array([r, np.cross(f, r), f]), self.target + d * self.dist, 1.0

    def heading_yaw(self):
        up, e1, e2 = self.up_basis()
        f = pose_r(self.state['T'])[2]
        flat = f - up * f.dot(up)
        return math.atan2(-flat.dot(e2), -flat.dot(e1))

    def go_to_current(self):
        if not self.state or not self.state['poses']:
            return
        self.dist, self.pitch, self.yaw = START_DIST, 0.45, self.heading_yaw()
        up, e1, e2 = self.up_basis()
        # look at a point ahead of the camera, level with it
        self.target = pose_c(self.state['T']) - 0.4 * START_DIST * (e1 * math.cos(self.yaw) + e2 * math.sin(self.yaw))

    def follow(self):
        st = self.state
        if not st or not st['poses']:
            return
        c = pose_c(st['T'])
        if not self.started:
            self.started = True
            self.go_to_current()
        elif self.mode_key() in ('follow', 'chase') and self.last_center is not None:
            self.target = self.target + (c - self.last_center)
            if self.mode_key() == 'chase':
                d = self.heading_yaw() - self.yaw
                self.yaw += 0.2 * math.atan2(math.sin(d), math.cos(d))
        self.last_center = c

    def set_camera(self, C, target):
        up, e1, e2 = self.up_basis()
        d = C - target
        n = np.linalg.norm(d)
        direction = d / n if n > 0 else up
        self.target, self.dist = np.array(target, dtype=float), max(0.1, n)
        self.pitch = max(-1.5, min(1.5, math.asin(max(-1.0, min(1.0, direction.dot(up))))))
        self.yaw = math.atan2(direction.dot(e2), direction.dot(e1))

    def leave_first(self):
        if self.state and self.state['poses']:
            c = pose_c(self.state['T'])
            self.set_camera(c, c + 3 * pose_r(self.state['T'])[2])
        self.set_mode('follow')

    def reset_view(self):
        self.go_to_current()
        if self.mode_key() == 'first':
            self.set_mode('follow')

    def frame_size(self):
        W, H = max(1, self.canvas.width()), max(1, self.canvas.height())
        s = self.res.currentData() * min(1.0, 1600.0 / W, 1000.0 / H)
        return max(64, int(round(W * s))), max(64, int(round(H * s)))

    def scale_max(self):
        s = SCALES.get(self.color.currentIndex())
        return s[2] * self.max.value() / 100.0 if s else 1.0

    def view_query(self, cam):
        R, C, fov = cam
        w, h = self.frame_size()
        T = ','.join('%.5f' % x for k in range(3) for x in (R[k][0], R[k][1], R[k][2], -R[k].dot(C)))
        return 'w=%d&h=%d&fov=%.5f&shape=%d&color=%d&max=%.4f&size=%.3f&px=%.1f&op=%.2f&bg=%d&T=%s' % (
            w, h, fov, self.shape.currentIndex(), self.color.currentIndex(), self.scale_max(), math.exp(self.size.value() / 100.0),
            self.px.value() / 10.0, self.op.value() / 100.0, 1 if self.white.isChecked() else 0, T)

    def tick(self):
        if self.keys and self.mode_key() != 'first':
            R = self.view_camera()[0]
            up, s = self.up_basis()[0], 0.02 * self.dist
            ahead = unit(R[2] - up * R[2].dot(up))
            for k, v, sign in (('w', ahead, 1), ('s', ahead, -1), ('d', R[0], 1), ('a', R[0], -1), ('e', up, 1), ('q', up, -1)):
                if k in self.keys:
                    self.target = self.target + sign * s * v
        cam = self.view_camera()
        self.images_on = self.show_img.isChecked()
        with self.lock:
            self.request = (self.view_query(cam), cam) if self.isVisible() else None

    # runs in its own thread; the node limits the rate to gs/viewer_max_fps
    def fetch_loop(self):
        last_query, seq, next_slow, next_images = None, -1, 0.0, 0.0
        while self.running:
            with self.lock:
                req = self.request
            if req is None:
                time.sleep(0.3)
                continue
            query, cam = req
            same = 1 if query == last_query and not self.offline else 0
            try:
                r = self.opener.open('%s/frame?%s&seq=%d&same=%d' % (self.url, query, seq, same), timeout=10)
                state = json.loads(r.headers.get('X-State') or 'null')
                data = r.read() if r.status == 200 else b''
                image = QImage.fromData(data, 'JPG') if data else None
                if image is not None and image.isNull():
                    image = None
                if state:
                    seq = state['seq']
                if image is not None:
                    last_query = query
                self.offline = False
                self.frame_ready.emit((state, image, cam))
                if image is None:
                    time.sleep(0.06)
                if state and time.time() > next_slow:
                    next_slow = time.time() + 0.5
                    self.fetch_trajectory(state)
                if state and self.images_on and time.time() > next_images:
                    next_images = time.time() + 0.2
                    self.fetch_images()
            except Exception:
                self.offline = True
                self.frame_ready.emit((None, None, None))
                time.sleep(1.0)

    def fetch_trajectory(self, state):
        if state['poses'] < self.traj_n:
            self.traj_n = 0
            self.trajectory_ready.emit(None)
        if state['poses'] > self.traj_n:
            points = json.loads(self.opener.open('%s/trajectory?from=%d' % (self.url, self.traj_n), timeout=10).read())
            if points:
                points = np.array(points, dtype=float).reshape(-1, 3)
                self.traj_n += len(points)
                self.trajectory_ready.emit(points)

    # the camera image and the rendering of the mapping at the same pose, 400 pixels wide
    def fetch_images(self):
        images = []
        for k in (0, 1):
            r = self.opener.open('%s/image?k=%d' % (self.url, k), timeout=10)
            data = r.read() if r.status == 200 else b''
            image = QImage.fromData(data, 'JPG') if data else None
            images.append(image if image is not None and not image.isNull() else None)
        self.images_ready.emit(images)

    def on_images(self, images):
        for label, image in zip((self.cam_img, self.ren_img), images):
            if image is not None:
                label.setPixmap(QPixmap.fromImage(image).scaledToWidth(label.width(), Qt.SmoothTransformation))

    def on_trajectory(self, points):
        if points is None:
            self.traj, self.started, self.last_center = np.zeros((0, 3)), False, None
        else:
            self.traj = np.vstack([self.traj, points])

    def on_frame(self, item):
        state, image, cam = item
        if state is None:
            self.status.setText('No connection to GS-LIVO at %s, retrying…' % self.url)
            return
        self.state = state
        self.follow()
        if image is not None:
            self.image, self.shown = image, cam
            t = time.time()
            self.fps = 0.8 * self.fps + 0.2 / max(1e-3, t - self.last_frame)
            self.last_frame = t
        self.canvas.update()
        self.show_stats()

    def show_stats(self):
        st = self.state
        rate = 'idle' if time.time() - self.last_frame > 1.5 else '%.1f Hz' % self.fps
        text = 'Gaussians %s · in the window %s · frames %d · PSNR %s · mapping step %s · view rendering %.0f ms · %s' % (
            format(st['n'], ','), format(st['win'], ','), st['poses'], '%.2f dB' % st['psnr'] if st['psnr'] else '–',
            '%.0f ms' % st['step'] if st['step'] else 'idle', st['render'], rate)
        s = SCALES.get(self.color.currentIndex())
        if s:
            text += ' · %s: 0 to %.3g %s' % (s[0], self.scale_max(), s[1])
        self.status.setText(text)

    def update_controls(self):
        shape = self.shape.currentIndex()
        self.size_box.setVisible(shape != 2)
        self.px_box.setVisible(shape == 2)
        self.op_box.setVisible(shape != 0)
        self.max_box.setVisible(self.color.currentIndex() in SCALES)

    def paint(self, canvas):
        p = QPainter(canvas)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(canvas.rect(), QColor(255, 255, 255) if self.white.isChecked() else QColor(20, 22, 26))
        if self.image is not None:
            p.drawImage(canvas.rect(), self.image)
        if self.shown is not None and self.state:
            self.draw_overlay(p, canvas.width(), canvas.height())
        if not self.state or not self.state['n']:
            p.setPen(QColor(150, 150, 150))
            p.drawText(canvas.rect(), Qt.AlignCenter, 'Waiting for the first Gaussians…' if self.state else 'Connecting to ' + self.url)
        p.end()

    def draw_overlay(self, p, W, H):
        R, C, fov = self.shown
        f, cx, cy = H / 2 / math.tan(fov / 2), W / 2, H / 2

        # world segments a[i]-b[i], clipped at the near plane of the shown view
        def lines(a, b, colour, width):
            if len(a) == 0:
                return
            pa, pb = (np.asarray(a) - C) @ R.T, (np.asarray(b) - C) @ R.T
            keep = (pa[:, 2] >= NEAR) | (pb[:, 2] >= NEAR)
            pa, pb = pa[keep], pb[keep]
            za, zb = pa[:, 2:3], pb[:, 2:3]
            pa = np.where(za < NEAR, pa + (pb - pa) * (NEAR - za) / np.where(za < NEAR, zb - za, 1), pa)
            pb = np.where(zb < NEAR, pb + (pa - pb) * (NEAR - zb) / np.where(zb < NEAR, za - zb, 1), pb)
            centre = np.array([cx, cy])
            ua, ub = centre + f * pa[:, :2] / pa[:, 2:3], centre + f * pb[:, :2] / pb[:, 2:3]
            p.setPen(QPen(colour, width))
            p.drawLines([QLineF(a0, a1, b0, b1) for (a0, a1), (b0, b1) in zip(ua, ub)])

        first = self.mode_key() == 'first'
        if self.show_grid.isChecked():
            up, e1, e2 = self.up_basis()
            i = np.arange(-20, 21)[:, None]
            lines(np.vstack([e1 * i - 20 * e2, e2 * i - 20 * e1]), np.vstack([e1 * i + 20 * e2, e2 * i + 20 * e1]),
                  QColor(150, 160, 170, 90), 1)
            for k, colour in enumerate((QColor('#e5484d'), QColor('#46a758'), QColor('#4a8ff7'))):
                lines(np.zeros((1, 3)), np.eye(3)[k:k + 1], colour, 2)
        if self.show_traj.isChecked() and not first and len(self.traj) > 1:
            lines(self.traj[:-1], self.traj[1:], QColor('#ffb454'), 2)
        if self.show_cam.isChecked() and not first and self.state['poses']:
            Rc, c = pose_r(self.state['T']), pose_c(self.state['T'])
            fx, fy, px, py, w, h = self.state['cam']
            z = max(0.4, 0.04 * self.dist)
            corners = [c + Rc[0] * (u - px) / fx * z + Rc[1] * (v - py) / fy * z + Rc[2] * z for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
            lines([c] * 4 + corners, corners + corners[1:] + corners[:1], QColor('#4fd1ff'), 2)

    def press(self, e):
        self.canvas.setFocus()
        self.drag = (e.x(), e.y(), e.button() != Qt.LeftButton or bool(e.modifiers() & Qt.ShiftModifier))

    def move(self, e):
        if self.drag is None:
            return
        x0, y0, pan = self.drag
        dx, dy = e.x() - x0, e.y() - y0
        self.drag = (e.x(), e.y(), pan)
        if self.mode_key() == 'first':
            self.leave_first()
        if pan:
            R, _, fov = self.view_camera()
            k = 2 * self.dist * math.tan(fov / 2) / max(1, self.canvas.height())
            self.target = self.target - R[0] * dx * k - R[1] * dy * k
        else:
            if self.mode_key() == 'chase':
                self.set_mode('follow')
            self.yaw -= dx * 0.006
            self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.006))

    def wheel(self, e):
        d = e.angleDelta().y()
        if not d:
            return
        if self.mode_key() == 'first':
            self.leave_first()
        self.dist = max(0.1, min(300.0, self.dist * math.exp(-math.copysign(0.12, d))))

    def pick(self, e):
        if self.shown is None:
            return
        cam = self.shown
        w, h = self.frame_size()
        u = min(w - 1, int(e.x() / max(1, self.canvas.width()) * w))
        v = min(h - 1, int(e.y() / max(1, self.canvas.height()) * h))
        try:
            z = float(self.opener.open('%s/pick?%s&u=%d&v=%d' % (self.url, self.view_query(cam), u, v), timeout=5).read())
        except Exception:
            return
        if not z > 0:
            return
        if self.mode_key() == 'first':
            self.leave_first()
        R, C, fov = cam
        f = h / 2 / math.tan(fov / 2)
        # the camera stays where it is and turns to the picked point
        self.set_camera(C, C + R[0] * (u - w / 2) / f * z + R[1] * (v - h / 2) / f * z + R[2] * z)
        self.set_mode('free')

    def save(self, settings):
        for name in ('mode', 'shape', 'color', 'up', 'res'):
            settings.set_value(name, getattr(self, name).currentIndex())
        for name in ('max', 'size', 'px', 'op'):
            settings.set_value(name, getattr(self, name).value())
        for name in ('show_traj', 'show_cam', 'show_grid', 'white', 'show_img'):
            settings.set_value(name, getattr(self, name).isChecked())

    def restore(self, settings):
        for name in ('mode', 'shape', 'color', 'up', 'res', 'max', 'size', 'px', 'op'):
            v = settings.value(name)
            if v is not None:
                w = getattr(self, name)
                (w.setCurrentIndex if isinstance(w, QComboBox) else w.setValue)(int(v))
        for name in ('show_traj', 'show_cam', 'show_grid', 'white', 'show_img'):
            v = settings.value(name)
            if v is not None:
                getattr(self, name).setChecked(v in (True, 'true', '1', 1))


class GsLivoViewer(Plugin):
    def __init__(self, context):
        super().__init__(context)
        self.setObjectName('GsLivoViewer')
        try:
            address, port = rospy.get_param('/gs/viewer_address', '127.0.0.1'), int(rospy.get_param('/gs/viewer_port', 8090))
        except Exception:
            address, port = '127.0.0.1', 8090
        self._widget = ViewerWidget('http://%s:%d' % ('127.0.0.1' if address == '0.0.0.0' else address, port or 8090))
        title = 'GS-LIVO Gaussian map'
        if context.serial_number() > 1:
            title += ' (%d)' % context.serial_number()
        self._widget.setWindowTitle(title)
        context.add_widget(self._widget)
        QTimer.singleShot(500, self._standalone_window)

    # rqt -s names its window after the plugin id and makes it small; leave the window alone when other plugins share it
    def _standalone_window(self):
        window = self._widget.window()
        if window is self._widget or not window.windowTitle().endswith(' - rqt') or 'GsLivoViewer' not in window.windowTitle():
            return
        window.setWindowTitle(self._widget.windowTitle())
        if window.height() < 600:
            window.resize(max(window.width(), 1280), 860)

    def shutdown_plugin(self):
        self._widget.stop()

    def save_settings(self, plugin_settings, instance_settings):
        self._widget.save(instance_settings)

    def restore_settings(self, plugin_settings, instance_settings):
        self._widget.restore(instance_settings)
