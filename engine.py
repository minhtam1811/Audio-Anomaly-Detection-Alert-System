"""Lõi xử lý của hệ thống cảnh báo âm thanh (theo sơ đồ 3.1 của đề tài):

Microphone -> Thu âm & cắt khung trượt (RingBuffer) -> Log-Mel -> 2D-CNN
           -> Alert Engine (làm mượt -> phân ngưỡng -> ngắt nhịp) -> Còi báo động / SQLite / Dashboard
"""
import os, sys, csv, json, time, queue, sqlite3, threading
from collections import deque
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
DB_PATH = os.path.join(HERE, "events.db")
SETTINGS_PATH = os.path.join(HERE, "settings.json")
BG = "background_normal"

# Nhóm sự kiện theo bảng mục 2 của đề tài
GROUPS = {
    "glass_break": "An ninh", "gunshot_explosion": "An ninh", "door_forced": "An ninh",
    "scream": "Con người", "cry_help": "Con người", "fire_alarm_siren": "Cháy nổ",
    "loud_impact": "Sự cố", "air_leak_hiss": "Rò rỉ", "background_normal": "Bình thường",
}
LEVEL_ORDER = ["Bình thường", "Trung bình / Cao", "Cao", "Khẩn cấp"]


def to_mono_16k(y, sr, target=16000):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != target:
        g = gcd(int(sr), target)
        y = resample_poly(y, target // g, int(sr) // g).astype(np.float32)
    return y


def level_db(wave):
    return max(-100.0, float(20 * np.log10(np.sqrt(np.mean(np.square(wave))) + 1e-12)))


def load_audio(path, sr=16000):
    y, file_sr = sf.read(path, dtype="float32", always_2d=False)
    return to_mono_16k(y, file_sr, sr)


class RingBuffer:
    """Bộ đệm vòng tròn (mục 3.2): luôn giữ đúng `size` mẫu mới nhất của luồng âm thanh."""

    def __init__(self, size):
        self.buf = np.zeros(size, np.float32)
        self.size, self.pos, self.filled = size, 0, 0

    def write(self, x):
        x = np.asarray(x, np.float32)[-self.size:]
        n = len(x)
        end = self.pos + n
        if end <= self.size:
            self.buf[self.pos:end] = x
        else:
            k = self.size - self.pos
            self.buf[self.pos:] = x[:k]
            self.buf[:n - k] = x[k:]
        self.pos = end % self.size
        self.filled = min(self.size, self.filled + n)

    def read(self):
        """Trả về `size` mẫu theo đúng thứ tự thời gian (cũ -> mới)."""
        return np.concatenate([self.buf[self.pos:], self.buf[:self.pos]])


class Detector:
    """Nạp model.keras + features.py + config.json (xuất từ notebook train) và dự đoán 1 khung 1 giây."""

    def __init__(self, model_dir=MODEL_DIR):
        for f in ["model.keras", "features.py", "config.json"]:
            if not os.path.exists(os.path.join(model_dir, f)):
                raise FileNotFoundError(f"Thiếu {f} trong thư mục {model_dir}")
        sys.path.insert(0, model_dir)
        import tensorflow as tf
        import keras
        from features import logmel
        self._tf, self._logmel = tf, logmel
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
            self.cfg = json.load(fh)
        self.model = keras.models.load_model(os.path.join(model_dir, "model.keras"))
        self.classes = self.cfg["classes"]
        self.info = {d["label"]: d for d in self.cfg["label_map"]}
        self.sr = int(self.cfg["sr"])
        self.win = int(self.sr * self.cfg["window_s"])
        self.hop = int(self.sr * self.cfg["hop_s"])
        self.settings = self._load_settings()
        self.analyze(np.zeros(self.win, np.float32))            # chạy nháp cho lần đầu không bị chậm

    # Tham số Alert Engine: mặc định lấy từ config.json, có thể chỉnh trên giao diện và lưu vào settings.json
    def _load_settings(self):
        s = {"thresholds": dict(self.cfg["thresholds"]),
             "window": self.cfg.get("smoothing", {}).get("window", 3),
             "min_hits": self.cfg.get("smoothing", {}).get("min_hits", 2),
             "cooldown_s": self.cfg.get("cooldown_s", 10),
             "silence_db": -60}
        if os.path.exists(SETTINGS_PATH):
            with open(SETTINGS_PATH, encoding="utf-8") as fh:
                saved = json.load(fh)
            s["thresholds"].update(saved.get("thresholds", {}))
            s.update({k: v for k, v in saved.items() if k != "thresholds"})
        return s

    def save_settings(self):
        with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
            json.dump(self.settings, fh, ensure_ascii=False, indent=2)

    def features(self, wave):
        """Log-Mel [số khung, 64] (dùng đúng hàm của lúc train)."""
        return self._logmel(self._tf.constant(wave, self._tf.float32)).numpy()

    def analyze(self, wave):
        """Trả về (xác suất 9 lớp, log-Mel, mức âm lượng dB, thời gian suy luận ms)."""
        t0 = time.perf_counter()
        feat = self.features(wave)
        db = level_db(wave)
        if db < self.settings["silence_db"]:                    # im lặng -> bình thường, không cần chạy CNN
            p = np.zeros(len(self.classes), np.float32)
            p[self.classes.index(BG)] = 1.0
        else:
            p = self.model(feat[None, ..., None], training=False).numpy()[0]
        return p, feat, db, (time.perf_counter() - t0) * 1000


class AlertEngine:
    """Mục 3.4: Xác suất dự đoán -> Làm mượt thời gian -> Phân ngưỡng theo lớp -> Ngắt nhịp -> Kích hoạt cảnh báo.

    - Phân ngưỡng: khung được tính là "có sự kiện c" khi c là lớp cao nhất VÀ xác suất >= ngưỡng riêng của c.
    - Làm mượt: chỉ công nhận khi c xuất hiện ở ít nhất `min_hits` trong `window` khung liên tiếp gần nhất.
    - Ngắt nhịp: sau khi báo c, không báo lại c trong `cooldown_s` giây.
    """

    def __init__(self, classes, settings):
        self.classes, self.s = classes, settings
        self.reset()

    def reset(self):
        self.hits = {c: deque(maxlen=int(self.s["window"])) for c in self.classes if c != BG}
        self.last = {}

    def update(self, probs, t):
        if any(h.maxlen != int(self.s["window"]) for h in self.hits.values()):   # cấu hình vừa đổi
            self.hits = {c: deque(h, maxlen=int(self.s["window"])) for c, h in self.hits.items()}
        top = int(np.argmax(probs))
        fired = []
        for c, h in self.hits.items():
            i = self.classes.index(c)
            h.append(top == i and probs[i] >= self.s["thresholds"].get(c, 0.5))
            if sum(h) >= int(self.s["min_hits"]) and t - self.last.get(c, -1e9) >= float(self.s["cooldown_s"]):
                self.last[c] = t
                fired.append((c, float(probs[i])))
        return fired

    def state(self, t):
        """Trạng thái để hiển thị: số khung đạt ngưỡng trong cửa sổ làm mượt, thời gian ngắt nhịp còn lại."""
        cd = float(self.s["cooldown_s"])
        return {c: (sum(h), max(0.0, cd - (t - self.last.get(c, -1e9)))) for c, h in self.hits.items()}


class EventDB:
    """Ghi vết lịch sử sự kiện vào SQLite (mục 1.2.5) và tra cứu (mục 1.2.6)."""

    def __init__(self, path=DB_PATH):
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, label TEXT, name_vi TEXT, grp TEXT,
            level TEXT, confidence REAL, source TEXT)""")
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(events)")]
        if "grp" not in cols:
            self.conn.execute("ALTER TABLE events ADD COLUMN grp TEXT")
        self.conn.commit()

    def add(self, label, name_vi, level, confidence, source, ts=None):
        ts = ts or time.strftime("%Y-%m-%d %H:%M:%S")
        grp = GROUPS.get(label, "")
        with self.lock:
            self.conn.execute("INSERT INTO events (ts, label, name_vi, grp, level, confidence, source) "
                              "VALUES (?,?,?,?,?,?,?)", (ts, label, name_vi, grp, level, round(confidence, 3), source))
            self.conn.commit()
        return dict(ts=ts, label=label, name_vi=name_vi, grp=grp, level=level, confidence=confidence, source=source)

    def query(self, label=None, level=None, grp=None, date_from=None, date_to=None, text=None, limit=1000):
        sql, args = "SELECT ts, name_vi, grp, level, confidence, source FROM events WHERE 1=1", []
        for col, val in [("label", label), ("level", level), ("grp", grp)]:
            if val:
                sql += f" AND {col} = ?"; args.append(val)
        if date_from:
            sql += " AND ts >= ?"; args.append(date_from)
        if date_to:
            sql += " AND ts <= ?"; args.append(date_to + " 23:59:59" if len(date_to) == 10 else date_to)
        if text:
            sql += " AND (name_vi LIKE ? OR source LIKE ?)"; args += [f"%{text}%"] * 2
        sql += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def stats(self):
        with self.lock:
            return self.conn.execute("SELECT name_vi, level, COUNT(*) FROM events GROUP BY label "
                                     "ORDER BY COUNT(*) DESC").fetchall()

    def export_csv(self, rows, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["Thời gian", "Sự kiện", "Nhóm", "Mức cảnh báo", "Độ tin cậy", "Nguồn"])
            w.writerows(rows)


def beep(level):
    """Còi báo động: phát âm báo qua loa theo mức cảnh báo, không chặn luồng xử lý."""
    pattern = {"Khẩn cấp": (1000, 4, 0.15), "Cao": (880, 2, 0.2)}.get(level, (700, 1, 0.25))

    def _play():
        try:
            import sounddevice as sd
            sr, (freq, n, dur) = 22050, pattern
            t = np.arange(int(sr * dur)) / sr
            tone = (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            gap = np.zeros(int(sr * 0.08), np.float32)
            sd.play(np.concatenate([np.concatenate([tone, gap])] * n), sr, blocking=True)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_play, daemon=True).start()


class LiveMonitor:
    """Luồng thời gian thực: nguồn âm (micro hoặc tệp phát mô phỏng) -> RingBuffer 1 s
    -> cứ mỗi 0,5 s suy luận 1 lần -> Alert Engine -> còi / SQLite / giao diện."""

    def __init__(self, det, on_update, on_alert, db=None, device=None, sound=True):
        self.det, self.on_update, self.on_alert, self.db, self.device, self.sound = \
            det, on_update, on_alert, db, device, sound
        self.engine = AlertEngine(det.classes, det.settings)
        self.q, self.running, self.stream, self.sr_in = queue.Queue(), False, None, det.sr
        self.source = "micro"

    def start_mic(self):
        import sounddevice as sd
        try:                                              # ưu tiên mở micro ở 16 kHz
            self.sr_in = self.det.sr
            self.stream = sd.InputStream(samplerate=self.sr_in, channels=1, dtype="float32",
                                         blocksize=self.det.hop // 5, device=self.device, callback=self._cb)
        except Exception:                                 # micro không hỗ trợ 16 kHz -> mở tần số mặc định rồi resample
            self.sr_in = int(sd.query_devices(self.device, "input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.sr_in, channels=1, dtype="float32",
                                         blocksize=int(self.sr_in * 0.1), device=self.device, callback=self._cb)
        self.source = "micro"
        self._start_worker()
        self.stream.start()

    def start_file(self, path, play_audio=True, on_end=None):
        """Phát mô phỏng: đẩy tệp vào đúng luồng thời gian thực với tốc độ thật (dùng khi demo không có micro tốt)."""
        y = load_audio(path, self.det.sr)
        self.sr_in, self.source = self.det.sr, f"phát mô phỏng: {os.path.basename(path)}"
        self._start_worker()

        def feeder():
            if play_audio:
                try:
                    import sounddevice as sd
                    sd.play(y, self.det.sr)
                except Exception:
                    pass
            blk, t0 = self.det.sr // 10, time.perf_counter()
            for k, s in enumerate(range(0, len(y), blk)):
                if not self.running:
                    break
                self.q.put(y[s:s + blk].copy())
                time.sleep(max(0.0, t0 + (k + 1) * 0.1 - time.perf_counter()))
            if on_end and self.running:
                on_end()
        threading.Thread(target=feeder, daemon=True).start()

    def stop(self):
        self.running = False
        if self.stream is not None:
            self.stream.stop(); self.stream.close(); self.stream = None
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def _start_worker(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _cb(self, indata, frames, time_info, status):
        self.q.put(indata[:, 0].copy())

    def _run(self):
        det = self.det
        ring, new = RingBuffer(det.win), 0
        while self.running:
            try:
                chunk = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if self.sr_in != det.sr:
                chunk = to_mono_16k(chunk, self.sr_in, det.sr)
            ring.write(chunk)
            new += len(chunk)
            if new < det.hop or ring.filled < det.win:
                continue
            new = 0
            probs, feat, db, ms = det.analyze(ring.read())
            now = time.time()
            fired = self.engine.update(probs, now)
            self.on_update(dict(probs=probs, feat=feat, db=db, ms=ms, state=self.engine.state(now)))
            for label, conf in fired:
                inf = det.info[label]
                ev = dict(label=label, name_vi=inf["name_vi"], level=inf["level"], confidence=conf,
                          source=self.source)
                ev = self.db.add(**ev) if self.db else {**ev, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                         "grp": GROUPS.get(label, "")}
                if self.sound:
                    beep(inf["level"])
                self.on_alert(ev)


def analyze_file(path, det, db=None):
    """Kiểm thử bằng tệp (mục 1.2.6): chạy đúng quy trình khung trượt + Alert Engine như khi nghe micro."""
    y = load_audio(path, det.sr)
    if len(y) < det.win:
        y = np.pad(y, (0, det.win - len(y)))
    engine = AlertEngine(det.classes, det.settings)
    events, timeline = [], []
    for s in range(0, len(y) - det.win + 1, det.hop):
        t = s / det.sr
        probs, _, db_lvl, _ = det.analyze(y[s:s + det.win])
        top = int(np.argmax(probs))
        timeline.append(dict(t=t, label=det.classes[top], name_vi=det.info[det.classes[top]]["name_vi"],
                             p=float(probs[top]), db=db_lvl))
        for label, conf in engine.update(probs, t):
            inf = det.info[label]
            ev = dict(label=label, name_vi=inf["name_vi"], level=inf["level"], confidence=conf,
                      source=f"tệp: {os.path.basename(path)} @ {t:.1f}s")
            ev = db.add(**ev) if db else {**ev, "grp": GROUPS.get(label, "")}
            ev["t"] = t
            events.append(ev)
    spec = det.features(y[:30 * det.sr])                       # ảnh phổ (tối đa 30 s đầu) để hiển thị
    return events, timeline, spec
