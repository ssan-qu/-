"""羊了个羊助手 - offline desktop frontend for tile-puzzle-solvers."""
from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

from puzzle_solvers.match3_solver import solve_layered_match3
from puzzle_solvers.match3_verifier import Tile
from puzzle_solvers.tile_push_solver import solve_tile_push
from puzzle_solvers.sum10_solver import solve_sum10


class AssistantApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("羊了个羊助手")
        self.root.geometry("760x560")
        self.root.minsize(620, 440)
        self.input_path: Path | None = None
        self.last_result: dict | None = None
        self.events: queue.Queue = queue.Queue()

        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="羊了个羊助手", font=("Microsoft YaHei UI", 19, "bold")).pack(anchor="w")
        ttk.Label(main, text="离线棋盘求解工具｜读取棋盘 JSON，计算并验证解法", foreground="#666").pack(anchor="w", pady=(2, 14))

        settings = ttk.LabelFrame(main, text="求解设置", padding=10)
        settings.pack(fill="x")
        row = ttk.Frame(settings)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="棋盘类型").pack(side="left")
        self.mode = tk.StringVar(value="match3")
        self.mode_box = ttk.Combobox(row, textvariable=self.mode, state="readonly", width=24,
                                     values=("match3", "tile-push", "sum10"))
        self.mode_box.pack(side="left", padx=(8, 20))
        ttk.Label(row, text="搜索秒数").pack(side="left")
        self.seconds = tk.StringVar(value="10")
        ttk.Entry(row, textvariable=self.seconds, width=8).pack(side="left", padx=8)
        ttk.Label(row, text="并行线程").pack(side="left")
        self.workers = tk.StringVar(value="自动")
        ttk.Entry(row, textvariable=self.workers, width=8).pack(side="left", padx=8)

        file_row = ttk.Frame(settings)
        file_row.pack(fill="x", pady=(8, 2))
        self.file_label = ttk.Label(file_row, text="尚未选择棋盘 JSON 文件", foreground="#666")
        self.file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="选择棋盘文件…", command=self.choose_file).pack(side="right")

        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=12)
        self.run_btn = ttk.Button(actions, text="开始求解", command=self.start)
        self.run_btn.pack(side="left")
        self.save_btn = ttk.Button(actions, text="保存结果 JSON…", command=self.save_result, state="disabled")
        self.save_btn.pack(side="left", padx=8)
        self.status = tk.StringVar(value="就绪")
        ttk.Label(actions, textvariable=self.status).pack(side="right")

        output_frame = ttk.LabelFrame(main, text="求解结果", padding=8)
        output_frame.pack(fill="both", expand=True)
        self.output = tk.Text(output_frame, wrap="word", font=("Consolas", 10), height=18)
        scroll = ttk.Scrollbar(output_frame, command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        self.output.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.output.insert("end", "请选择棋盘 JSON 文件，然后点击“开始求解”。\n\n"
                          "输入格式沿用项目 CLI：match3 使用 tiles 数组；tile-push 与 sum10 使用 grid 数组。")
        self.root.after(100, self.poll_events)

    def choose_file(self):
        name = filedialog.askopenfilename(title="选择棋盘 JSON", filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        if name:
            self.input_path = Path(name)
            self.file_label.configure(text=str(self.input_path))

    def start(self):
        if not self.input_path:
            messagebox.showwarning("缺少文件", "请先选择棋盘 JSON 文件。")
            return
        try:
            seconds = float(self.seconds.get())
            workers_text = self.workers.get().strip()
            workers = None if workers_text in ("", "自动") else int(workers_text)
            if seconds <= 0 or (workers is not None and workers <= 0):
                raise ValueError
            data = json.loads(self.input_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("输入错误", f"无法读取参数或 JSON 文件：{exc}")
            return
        mode = self.mode.get()
        self.run_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.status.set("正在求解…")
        self.output.delete("1.0", "end")
        self.output.insert("end", "正在运行求解器，请稍候…")
        threading.Thread(target=self.solve_worker, args=(mode, data, seconds, workers), daemon=True).start()

    def solve_worker(self, mode, data, seconds, workers):
        try:
            if mode == "match3":
                tiles = [Tile(id=str(t.get("id", i)), type=int(t["type"]), x=int(t["x"]),
                              y=int(t["y"]), layer=int(t["layer"]), meta_type=int(t.get("meta_type", 0)))
                         for i, t in enumerate(data["tiles"])]
                result = solve_layered_match3(tiles, seconds=seconds, workers=workers,
                    dynamic_seed=data.get("dynamic_seed"), normal_pool_size=data.get("normal_pool_size"))
            elif mode == "tile-push":
                result = solve_tile_push(data["grid"], seconds=seconds, workers=workers)
            else:
                result = solve_sum10(data["grid"], seconds=seconds, workers=workers)
            self.events.put(("done", result))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self.run_btn.configure(state="normal")
                if kind == "done":
                    self.last_result = payload
                    self.status.set(f"完成：{payload.get('status', 'unknown')}")
                    self.output.delete("1.0", "end")
                    self.output.insert("end", json.dumps(payload, ensure_ascii=False, indent=2))
                    self.save_btn.configure(state="normal")
                else:
                    self.status.set("求解失败")
                    self.output.delete("1.0", "end")
                    self.output.insert("end", payload)
                    messagebox.showerror("求解失败", payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)

    def save_result(self):
        if self.last_result is None:
            return
        name = filedialog.asksaveasfilename(title="保存求解结果", defaultextension=".json",
                                            initialfile="羊了个羊助手-求解结果.json",
                                            filetypes=[("JSON 文件", "*.json")])
        if name:
            Path(name).write_text(json.dumps(self.last_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            messagebox.showinfo("保存成功", "求解结果已保存。")


if __name__ == "__main__":
    window = tk.Tk()
    AssistantApp(window)
    window.mainloop()
