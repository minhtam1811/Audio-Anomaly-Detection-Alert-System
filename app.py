"""Hệ thống giám sát và cảnh báo sự kiện bất thường dựa trên âm thanh — chương trình demo.

Cách chạy:
    python app.py                          # bảng điều khiển giám sát (mặc định)
    python app.py --file am_thanh.wav      # kiểm thử 1 tệp, in kết quả ra màn hình, không mở giao diện
    python app.py --nogui                  # nghe micro, in cảnh báo ra màn hình (không giao diện)
    python app.py --list-devices           # liệt kê micro để chọn bằng --device <số>
"""
import argparse, os, queue, threading, time

import numpy as np

from engine import (Detector, EventDB, LiveMonitor, analyze_file, BG, GROUPS, LEVEL_ORDER)

COLORS = {"Bình thường": "#2e7d32", "Trung bình / Cao": "#f9a825", "Cao": "#ef6c00", "Khẩn cấp": "#c62828"}
PIPELINE = "Micro → Khung trượt 1 s / 0,5 s (Ring Buffer) → Log-Mel → 2D-CNN → Alert Engine → Còi | SQLite | Dashboard"


def _colormap():
    """Bảng màu kiểu 'magma' (giống hình Log-Mel trong đề tài) dùng cho ảnh phổ."""
    anchors = np.array([[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]], float)
    x = np.linspace(0, 1, 256)
    xp = np.linspace(0, 1, len(anchors))
    return np.stack([np.interp(x, xp, anchors[:, k]) for k in range(3)], 1).astype(np.uint8)


CMAP = _colormap()
VMIN, VMAX = -14.0, 8.0          # khoảng giá trị log-Mel để tô màu


def spec_to_photo(tk, spec, width, height):
    """spec [số khung, 64] -> tk.PhotoImage (tần số thấp ở dưới), co giãn về width x height."""
    if spec.shape[0] == 0:
        spec = np.full((1, 64), VMIN)
    cols = np.linspace(0, spec.shape[0] - 1, width).astype(int)
    rows = np.linspace(spec.shape[1] - 1, 0, height).astype(int)
    img = spec[cols][:, rows].T
    idx = np.clip((img - VMIN) / (VMAX - VMIN) * 255, 0, 255).astype(np.uint8)
    rgb = CMAP[idx]
    ppm = f"P6 {width} {height} 255 ".encode() + rgb.tobytes()
    return tk.PhotoImage(data=ppm, format="PPM")


def run_gui(det, db, device=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("Hệ thống giám sát và cảnh báo sự kiện bất thường dựa trên âm thanh")
    root.geometry("1180x820")
    style = ttk.Style()
    style.configure("Treeview", rowheight=22)
    ui_q = queue.Queue()
    st = {"monitor": None, "hold_until": 0.0, "spec": np.full((500, 64), VMIN), "photo": None, "fphoto": None}
    names = [det.info[c]["name_vi"] for c in det.classes]
    name2label = {det.info[c]["name_vi"]: c for c in det.classes}

    banner = tk.Label(root, text="SẴN SÀNG — chọn nguồn âm để bắt đầu giám sát", font=("Segoe UI", 20, "bold"),
                      fg="white", bg="#455a64", pady=14)
    banner.pack(fill="x")
    nb = ttk.Notebook(root); nb.pack(fill="both", expand=True, padx=6, pady=6)

    # ================= TAB 1: GIÁM SÁT TRỰC TIẾP =================
    t1 = ttk.Frame(nb, padding=6); nb.add(t1, text="  Giám sát trực tiếp  ")
    bar = ttk.Frame(t1); bar.pack(fill="x")
    b_mic = ttk.Button(bar, text="🎤 Nghe micro"); b_mic.pack(side="left")
    b_sim = ttk.Button(bar, text="⏯ Phát mô phỏng từ tệp…"); b_sim.pack(side="left", padx=6)
    b_stop = ttk.Button(bar, text="■ Dừng", state="disabled"); b_stop.pack(side="left")
    snd = tk.BooleanVar(value=True)
    ttk.Checkbutton(bar, text="Còi báo động", variable=snd).pack(side="left", padx=12)
    lbl_meter = ttk.Label(bar, text="Âm lượng: — dB   |   Độ trễ suy luận: — ms"); lbl_meter.pack(side="right")
    ttk.Label(t1, text=PIPELINE, foreground="#555").pack(fill="x", pady=(4, 2))

    spec_box = ttk.LabelFrame(t1, text="Ảnh phổ Log-Mel trực tiếp (5 giây gần nhất, 64 dải Mel)", padding=4)
    spec_box.pack(fill="x")
    SPEC_W, SPEC_H = 1120, 150
    canvas = tk.Canvas(spec_box, width=SPEC_W, height=SPEC_H, bg="black", highlightthickness=0); canvas.pack()
    spec_item = canvas.create_image(0, 0, anchor="nw")

    cls_box = ttk.LabelFrame(t1, text="Xác suất dự đoán và trạng thái Alert Engine", padding=6)
    cls_box.pack(fill="x", pady=4)
    heads = ["Sự kiện", "Nhóm", "Mức cảnh báo", "Xác suất", "", "Ngưỡng", "Làm mượt", "Ngắt nhịp"]
    for j, h in enumerate(heads):
        ttk.Label(cls_box, text=h, font=("Segoe UI", 9, "bold")).grid(row=0, column=j, sticky="w", padx=4)
    rows = {}
    for r, c in enumerate(det.classes, start=1):
        inf = det.info[c]
        ttk.Label(cls_box, text=inf["name_vi"], width=30).grid(row=r, column=0, sticky="w", padx=4)
        ttk.Label(cls_box, text=GROUPS.get(c, ""), width=11).grid(row=r, column=1, sticky="w")
        ttk.Label(cls_box, text=inf["level"], width=15, foreground=COLORS.get(inf["level"])).grid(row=r, column=2, sticky="w")
        pb = ttk.Progressbar(cls_box, length=300, maximum=100); pb.grid(row=r, column=3, padx=4, pady=1)
        pv = ttk.Label(cls_box, text="0%", width=5); pv.grid(row=r, column=4)
        th = ttk.Label(cls_box, text="", width=7); th.grid(row=r, column=5)
        sm = ttk.Label(cls_box, text="", width=9); sm.grid(row=r, column=6)
        cd = ttk.Label(cls_box, text="", width=9); cd.grid(row=r, column=7)
        rows[c] = (pb, pv, th, sm, cd)

    def refresh_thresholds():
        for c, (_, _, th, sm, _) in rows.items():
            if c != BG:
                th.config(text=f"{det.settings['thresholds'].get(c, 0.5):.2f}")
                sm.config(text=f"0/{det.settings['window']}")
    refresh_thresholds()

    recent_box = ttk.LabelFrame(t1, text="Cảnh báo gần đây", padding=4)
    recent_box.pack(fill="both", expand=True)
    rcols = ("ts", "name", "grp", "level", "conf", "src")
    recent = ttk.Treeview(recent_box, columns=rcols, show="headings", height=5)
    for c, title, w in zip(rcols, ["Thời gian", "Sự kiện", "Nhóm", "Mức cảnh báo", "Độ tin cậy", "Nguồn"],
                           [150, 260, 90, 120, 90, 330]):
        recent.heading(c, text=title); recent.column(c, width=w, anchor="w")
    recent.pack(fill="both", expand=True)

    # ================= TAB 2: LỊCH SỬ & TRA CỨU =================
    t2 = ttk.Frame(nb, padding=6); nb.add(t2, text="  Lịch sử & tra cứu  ")
    flt = ttk.Frame(t2); flt.pack(fill="x")
    f_name = ttk.Combobox(flt, values=["Tất cả"] + names[1:], width=28, state="readonly"); f_name.set("Tất cả")
    f_level = ttk.Combobox(flt, values=["Tất cả"] + LEVEL_ORDER[1:], width=16, state="readonly"); f_level.set("Tất cả")
    f_grp = ttk.Combobox(flt, values=["Tất cả", "An ninh", "Con người", "Cháy nổ", "Sự cố", "Rò rỉ"], width=11,
                         state="readonly"); f_grp.set("Tất cả")
    f_from, f_to, f_text = ttk.Entry(flt, width=11), ttk.Entry(flt, width=11), ttk.Entry(flt, width=16)
    for lab, w in [("Sự kiện", f_name), ("Mức", f_level), ("Nhóm", f_grp), ("Từ ngày", f_from),
                   ("Đến ngày", f_to), ("Tìm", f_text)]:
        ttk.Label(flt, text=lab).pack(side="left", padx=(8, 2)); w.pack(side="left")
    ttk.Label(t2, text="Ngày nhập dạng YYYY-MM-DD, ví dụ 2026-10-20. Để trống = không lọc.",
              foreground="#777").pack(anchor="w", pady=2)
    hb = ttk.Frame(t2); hb.pack(fill="x", pady=4)
    hcols = ("ts", "name", "grp", "level", "conf", "src")
    htree = ttk.Treeview(t2, columns=hcols, show="headings")
    for c, title, w in zip(hcols, ["Thời gian", "Sự kiện", "Nhóm", "Mức cảnh báo", "Độ tin cậy", "Nguồn"],
                           [150, 260, 90, 120, 90, 400]):
        htree.heading(c, text=title); htree.column(c, width=w, anchor="w")
    htree.pack(fill="both", expand=True)
    hstat = ttk.Label(t2, text=""); hstat.pack(anchor="w", pady=4)
    st["hrows"] = []

    def do_query():
        v = lambda w: None if w.get() in ("", "Tất cả") else w.get().strip()
        rows_ = db.query(label=name2label.get(v(f_name)) if v(f_name) else None, level=v(f_level), grp=v(f_grp),
                         date_from=v(f_from), date_to=v(f_to), text=v(f_text))
        htree.delete(*htree.get_children())
        for ts, name, grp, level, conf, src in rows_:
            htree.insert("", "end", values=(ts, name, grp, level, f"{conf:.0%}", src))
        st["hrows"] = rows_
        by_level = {lv: sum(1 for r in rows_ if r[3] == lv) for lv in LEVEL_ORDER[1:]}
        hstat.config(text=f"Kết quả: {len(rows_)} sự kiện   |   " +
                     "   ".join(f"{lv}: {n}" for lv, n in by_level.items()))

    def do_export():
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="lich_su_canh_bao.csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            db.export_csv(st["hrows"], path)
            messagebox.showinfo("Xuất CSV", f"Đã lưu {len(st['hrows'])} dòng vào\n{path}")
    ttk.Button(hb, text="🔍 Tra cứu", command=do_query).pack(side="left")
    ttk.Button(hb, text="💾 Xuất CSV", command=do_export).pack(side="left", padx=6)
    nb.bind("<<NotebookTabChanged>>", lambda e: do_query() if nb.index("current") == 1 else None)

    # ================= TAB 3: KIỂM THỬ BẰNG TỆP =================
    t3 = ttk.Frame(nb, padding=6); nb.add(t3, text="  Kiểm thử bằng tệp  ")
    fb = ttk.Frame(t3); fb.pack(fill="x")
    lbl_file = ttk.Label(fb, text="Chưa chọn tệp")
    ttk.Button(fb, text="📂 Chọn tệp âm thanh và phân tích…", command=lambda: pick_and_analyze()).pack(side="left")
    lbl_file.pack(side="left", padx=10)
    ttk.Label(t3, text="Tệp được cắt khung 1 s / trượt 0,5 s và đi qua đúng Alert Engine như khi nghe micro.",
              foreground="#555").pack(anchor="w", pady=2)
    fspec_box = ttk.LabelFrame(t3, text="Ảnh phổ Log-Mel của tệp (tối đa 30 giây đầu)", padding=4)
    fspec_box.pack(fill="x")
    fcanvas = tk.Canvas(fspec_box, width=SPEC_W, height=SPEC_H, bg="black", highlightthickness=0); fcanvas.pack()
    fspec_item = fcanvas.create_image(0, 0, anchor="nw")
    pan = ttk.Panedwindow(t3, orient="horizontal"); pan.pack(fill="both", expand=True, pady=4)
    ev_box = ttk.LabelFrame(pan, text="Cảnh báo sau Alert Engine", padding=4); pan.add(ev_box, weight=1)
    tl_box = ttk.LabelFrame(pan, text="Dự đoán từng khung 1 giây", padding=4); pan.add(tl_box, weight=1)
    ftree = ttk.Treeview(ev_box, columns=("t", "name", "level", "conf"), show="headings")
    for c, title, w in zip(("t", "name", "level", "conf"), ["Giây", "Sự kiện", "Mức", "Độ tin cậy"], [60, 240, 110, 80]):
        ftree.heading(c, text=title); ftree.column(c, width=w, anchor="w")
    ftree.pack(fill="both", expand=True)
    ttree = ttk.Treeview(tl_box, columns=("t", "name", "p", "db"), show="headings")
    for c, title, w in zip(("t", "name", "p", "db"), ["Giây", "Lớp cao nhất", "Xác suất", "dB"], [60, 260, 80, 70]):
        ttree.heading(c, text=title); ttree.column(c, width=w, anchor="w")
    tsb = ttk.Scrollbar(tl_box, orient="vertical", command=ttree.yview); ttree.configure(yscroll=tsb.set)
    ttree.pack(side="left", fill="both", expand=True); tsb.pack(side="right", fill="y")

    def pick_and_analyze(path=None):
        path = path or filedialog.askopenfilename(title="Chọn tệp âm thanh",
                                                  filetypes=[("Âm thanh", "*.wav *.flac *.ogg"), ("Tất cả", "*.*")])
        if path:
            lbl_file.config(text=f"Đang phân tích {os.path.basename(path)}…")
            threading.Thread(target=lambda: ui_q.put(("file",) + _safe_analyze(path)), daemon=True).start()

    def _safe_analyze(path):
        try:
            return (path,) + analyze_file(path, det, db) + (None,)
        except Exception as e:
            return (path, [], [], np.zeros((0, 64)), e)

    # ================= TAB 4: CẤU HÌNH ALERT ENGINE =================
    t4 = ttk.Frame(nb, padding=10); nb.add(t4, text="  Cấu hình cảnh báo  ")
    ttk.Label(t4, text="Alert Engine (mục 3.4):  Xác suất dự đoán → Làm mượt thời gian → Phân ngưỡng → Ngắt nhịp → "
                       "Kích hoạt cảnh báo", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))
    g = ttk.LabelFrame(t4, text="Ngưỡng theo từng lớp (Per-Class Thresholding)", padding=8); g.pack(fill="x")
    th_vars = {}
    for r, c in enumerate([c for c in det.classes if c != BG]):
        ttk.Label(g, text=det.info[c]["name_vi"], width=34).grid(row=r // 2, column=(r % 2) * 2, sticky="w", padx=4, pady=2)
        v = tk.DoubleVar(value=det.settings["thresholds"].get(c, 0.5))
        ttk.Spinbox(g, from_=0.05, to=0.99, increment=0.05, textvariable=v, width=6, format="%.2f").grid(
            row=r // 2, column=(r % 2) * 2 + 1, padx=(0, 30))
        th_vars[c] = v
    g2 = ttk.LabelFrame(t4, text="Làm mượt thời gian và ngắt nhịp", padding=8); g2.pack(fill="x", pady=8)
    v_win, v_hits = tk.IntVar(value=det.settings["window"]), tk.IntVar(value=det.settings["min_hits"])
    v_cd, v_sil = tk.DoubleVar(value=det.settings["cooldown_s"]), tk.DoubleVar(value=det.settings["silence_db"])
    for r, (lab, var, lo, hi, inc, hint) in enumerate([
            ("Số khung xét (N)", v_win, 1, 10, 1, "số khung 1 s liên tiếp gần nhất được xét"),
            ("Số khung tối thiểu vượt ngưỡng (K)", v_hits, 1, 10, 1, "chỉ báo khi ≥ K trên N khung cùng một sự kiện"),
            ("Thời gian ngắt nhịp (giây)", v_cd, 0, 120, 1, "không báo lại cùng một sự kiện trong khoảng này"),
            ("Ngưỡng im lặng (dBFS)", v_sil, -90, -20, 5, "nhỏ hơn mức này coi là im lặng, không chạy mô hình")]):
        ttk.Label(g2, text=lab, width=36).grid(row=r, column=0, sticky="w", pady=2)
        ttk.Spinbox(g2, from_=lo, to=hi, increment=inc, textvariable=var, width=7).grid(row=r, column=1)
        ttk.Label(g2, text=hint, foreground="#777").grid(row=r, column=2, sticky="w", padx=8)

    def apply_settings(save=True):
        try:
            s = det.settings
            for c, v in th_vars.items():
                s["thresholds"][c] = round(min(0.99, max(0.01, float(v.get()))), 2)
            s["window"] = max(1, int(v_win.get()))
            s["min_hits"] = min(s["window"], max(1, int(v_hits.get())))
            s["cooldown_s"] = max(0.0, float(v_cd.get()))
            s["silence_db"] = float(v_sil.get())
            v_hits.set(s["min_hits"])
            if save:
                det.save_settings()
            refresh_thresholds()
            messagebox.showinfo("Cấu hình", "Đã áp dụng" + (" và lưu vào settings.json" if save else ""))
        except Exception as e:
            messagebox.showerror("Cấu hình", f"Giá trị không hợp lệ: {e}")

    def reset_defaults():
        for c, v in th_vars.items():
            v.set(det.cfg["thresholds"].get(c, 0.5))
        v_win.set(det.cfg.get("smoothing", {}).get("window", 3)); v_hits.set(det.cfg.get("smoothing", {}).get("min_hits", 2))
        v_cd.set(det.cfg.get("cooldown_s", 10)); v_sil.set(-60)
    bb = ttk.Frame(t4); bb.pack(fill="x")
    ttk.Button(bb, text="✔ Áp dụng và lưu", command=apply_settings).pack(side="left")
    ttk.Button(bb, text="↺ Về mặc định (config.json)", command=reset_defaults).pack(side="left", padx=6)

    # ================= ĐIỀU KHIỂN & CẬP NHẬT GIAO DIỆN =================
    def show_normal():
        banner.config(text="✓ BÌNH THƯỜNG — đang giám sát", bg=COLORS["Bình thường"])

    def show_alert(ev, add_recent=True):
        banner.config(text=f"⚠ {ev['level'].upper()} — {ev['name_vi']} ({ev['confidence']:.0%})",
                      bg=COLORS.get(ev["level"], "#c62828"))
        st["hold_until"] = time.time() + 5                     # giữ màu cảnh báo 5 giây
        if add_recent:
            recent.insert("", 0, values=(ev["ts"], ev["name_vi"], ev.get("grp", ""), ev["level"],
                                         f"{ev['confidence']:.0%}", ev["source"]))

    def new_monitor():
        return LiveMonitor(det, on_update=lambda d: ui_q.put(("upd", d)), on_alert=lambda ev: ui_q.put(("alert", ev)),
                           db=db, device=device, sound=snd.get())

    def set_running(on, text=None):
        b_mic.config(state="disabled" if on else "normal"); b_sim.config(state="disabled" if on else "normal")
        b_stop.config(state="normal" if on else "disabled")
        if on:
            show_normal()
        else:
            banner.config(text=text or "ĐÃ DỪNG", bg="#455a64")

    def start_mic():
        try:
            m = new_monitor(); m.start_mic()
        except Exception as e:
            messagebox.showerror("Lỗi micro", f"Không mở được micro:\n{e}\n\nThử: python app.py --list-devices")
            return
        st["monitor"] = m; set_running(True)

    def start_sim(path=None):
        path = path or filedialog.askopenfilename(title="Chọn tệp để phát mô phỏng",
                                                  filetypes=[("Âm thanh", "*.wav *.flac *.ogg"), ("Tất cả", "*.*")])
        if not path:
            return
        m = new_monitor()
        m.start_file(path, play_audio=snd.get(), on_end=lambda: ui_q.put(("sim_end",)))
        st["monitor"] = m; set_running(True)

    def stop(text=None):
        if st["monitor"]:
            st["monitor"].stop(); st["monitor"] = None
        set_running(False, text)
    b_mic.config(command=start_mic); b_sim.config(command=start_sim); b_stop.config(command=stop)

    def poll():
        try:
            while True:
                msg = ui_q.get_nowait()
                kind = msg[0]
                if kind == "upd":
                    d = msg[1]
                    if st["monitor"]:
                        st["monitor"].sound = snd.get()
                    for c, (pb, pv, th, sm, cd) in rows.items():
                        p = float(d["probs"][det.classes.index(c)]) * 100
                        pb["value"] = p; pv.config(text=f"{p:.0f}%")
                        if c != BG:
                            hits, left = d["state"][c]
                            sm.config(text=f"{hits}/{det.settings['window']}",
                                      foreground="#c62828" if hits >= det.settings["min_hits"] else "#000")
                            cd.config(text=f"{left:.0f} s" if left > 0 else "—")
                    lbl_meter.config(text=f"Âm lượng: {d['db']:6.1f} dB   |   Độ trễ suy luận: {d['ms']:5.1f} ms")
                    hop_frames = int(det.cfg["hop_s"] * 100)          # 0,5 s = 50 khung log-Mel
                    st["spec"] = np.vstack([st["spec"], d["feat"][-hop_frames:]])[-500:]
                    st["photo"] = spec_to_photo(tk, st["spec"], SPEC_W, SPEC_H)
                    canvas.itemconfig(spec_item, image=st["photo"])
                    if time.time() > st["hold_until"]:
                        show_normal()
                elif kind == "alert":
                    show_alert(msg[1])
                elif kind == "sim_end":
                    root.after(1500, lambda: stop("ĐÃ PHÁT HẾT TỆP MÔ PHỎNG"))
                elif kind == "file":
                    _, path, events, timeline, spec, err = msg
                    if err:
                        messagebox.showerror("Lỗi đọc tệp", f"{path}\n{err}")
                        lbl_file.config(text="Lỗi đọc tệp"); continue
                    lbl_file.config(text=f"{os.path.basename(path)} — {len(timeline)} khung, {len(events)} cảnh báo")
                    st["fphoto"] = spec_to_photo(tk, spec, SPEC_W, SPEC_H)
                    fcanvas.itemconfig(fspec_item, image=st["fphoto"])
                    ftree.delete(*ftree.get_children()); ttree.delete(*ttree.get_children())
                    for ev in events:
                        ftree.insert("", "end", values=(f"{ev['t']:.1f}", ev["name_vi"], ev["level"], f"{ev['confidence']:.0%}"))
                        show_alert(ev, add_recent=False)
                    if not events:
                        ftree.insert("", "end", values=("", "Không có sự kiện bất thường", "", ""))
                    for x in timeline:
                        ttree.insert("", "end", values=(f"{x['t']:.1f}", x["name_vi"], f"{x['p']:.2f}", f"{x['db']:.0f}"),
                                     tags=("ev",) if x["label"] != BG else ())
                    ttree.tag_configure("ev", foreground="#c62828")
        except queue.Empty:
            pass
        root.after(40, poll)

    for row in db.query(limit=8):
        recent.insert("", "end", values=row[:4] + (f"{row[4]:.0%}", row[5]))

    def on_close():
        if st["monitor"]:
            st["monitor"].stop()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    # Dùng cho kiểm thử tự động: DEMO_AUTOTEST="sim:<tệp>" hoặc "file:<tệp>" hoặc "tab:<số>"
    auto = os.environ.get("DEMO_AUTOTEST", "")
    for item in filter(None, auto.split(";")):
        k, _, val = item.partition(":")
        if k == "sim":
            root.after(1000, lambda p=val: start_sim(p))
        elif k == "file":
            root.after(1000, lambda p=val: pick_and_analyze(p))
        elif k == "tab":
            root.after(1200, lambda i=int(val): nb.select(i))
    poll()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Demo cảnh báo âm thanh")
    ap.add_argument("--file", help="kiểm thử 1 tệp âm thanh rồi thoát")
    ap.add_argument("--nogui", action="store_true", help="nghe micro, in cảnh báo ra màn hình")
    ap.add_argument("--device", type=int, default=None, help="số thứ tự micro (xem --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    print("Đang nạp mô hình…")
    det, db = Detector(), EventDB()
    print("Các lớp:", ", ".join(det.classes))

    if args.file:
        events, timeline, _ = analyze_file(args.file, det, db)
        print(f"\n{os.path.basename(args.file)}: {len(timeline)} khung 1 s (trượt {det.cfg['hop_s']} s)")
        for x in timeline:
            print(f"  {x['t']:6.1f}s  {x['label']:18s} {x['p']:.2f}  {x['db']:6.1f} dB" + ("" if x["label"] == BG else "  <-"))
        print(f"\nCảnh báo sau Alert Engine: {len(events)}")
        for ev in events:
            print(f"  ⚠ {ev['t']:6.1f}s  [{ev['level']}] {ev['name_vi']} ({ev['confidence']:.0%})")
        return

    if args.nogui:
        m = LiveMonitor(det, on_update=lambda d: None,
                        on_alert=lambda ev: print(f"⚠ {ev['ts']} [{ev['level']}] {ev['name_vi']} ({ev['confidence']:.0%})"),
                        db=db, device=args.device)
        m.start_mic()
        print("Đang nghe micro… (Ctrl+C để dừng)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            m.stop()
        return

    run_gui(det, db, args.device)


if __name__ == "__main__":
    main()
