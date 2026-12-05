import atexit
import re
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil


class ResourceMonitor:
    """Samples RAM and CPU of this Python process and its child processes in a background thread.

    Usage:
        monitor = ResourceMonitor("models/resources_1")
        monitor.set_stage("Loading data")
        ...
    Files <prefix>.csv, <prefix>_stages.csv and one PNG per stage in <prefix>_plots/ are written on every stage change
    and at exit (also when the script crashes with an exception).
    """

    def __init__(self, out_prefix, interval = 1.0):

        self.out_prefix = Path(out_prefix)
        self.out_prefix.parent.mkdir(parents = True, exist_ok = True)
        self.plots_dir = self.out_prefix.parent / f"{self.out_prefix.name}_plots"
        self.interval = interval
        self.stage = "start"
        self.rows = []
        self.process = psutil.Process()
        self.cpu_count = psutil.cpu_count()
        self.start_time = time.perf_counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target = self._run, daemon = True)
        self._thread.start()
        atexit.register(self.stop)

    def _run(self):

        tracked = {} # reuse Process objects, cpu_percent() needs the previous call as baseline

        while not self._stop.wait(self.interval):

            ram = 0
            cpu = 0

            processes = [self.process] + self.process.children(recursive = True)

            for p in processes:
                try:
                    p = tracked.setdefault(p.pid, p)
                    ram += p.memory_info().rss
                    cpu += p.cpu_percent()
                except psutil.Error: # child exited between listing and reading
                    pass

            self.rows.append({
                "time_s": round(time.perf_counter() - self.start_time, 1),
                "stage": self.stage,
                "ram_gb": ram / 2**30,
                "cpu_percent": cpu / self.cpu_count, # 100% = all cores busy
                "processes": len(processes),
                "system_ram_percent": psutil.virtual_memory().percent,
            })

    def set_stage(self, name):

        self.save()
        self.stage = name

    def save(self):

        if not self.rows:
            return

        df = pd.DataFrame(list(self.rows))
        df.to_csv(self.out_prefix.with_suffix(".csv"), index = False)

        stages = df.groupby("stage", sort = False).agg(
            start_s = ("time_s", "min"),
            end_s = ("time_s", "max"),
            peak_ram_gb = ("ram_gb", "max"),
            mean_ram_gb = ("ram_gb", "mean"),
            peak_cpu_percent = ("cpu_percent", "max"),
            mean_cpu_percent = ("cpu_percent", "mean"),
            peak_system_ram_percent = ("system_ram_percent", "max"),
        )
        stages["duration_s"] = stages["end_s"] - stages["start_s"]
        stages.to_csv(self.out_prefix.parent / f"{self.out_prefix.name}_stages.csv")

        self.plots_dir.mkdir(exist_ok = True)

        for i, (name, stage_df) in enumerate(df.groupby("stage", sort = False), start = 1):

            seconds = stage_df["time_s"] - stage_df["time_s"].iloc[0] # time since stage start

            fig, (ax_ram, ax_cpu) = plt.subplots(2, 1, figsize = (10, 6), sharex = True)

            ax_ram.plot(seconds, stage_df["ram_gb"], marker = ".", markersize = 3)
            ax_ram.set_ylabel("RAM (GB)")
            ax_ram.set_ylim(0, stage_df["ram_gb"].max() * 1.15) # headroom so a flat line isn't hidden in the frame
            ax_ram.set_title(f"{name}\npeak RAM: {stage_df['ram_gb'].max():.2f} GB, mean CPU: {stage_df['cpu_percent'].mean():.0f}%")

            ax_cpu.plot(seconds, stage_df["cpu_percent"], color = "tab:orange", marker = ".", markersize = 3)
            ax_cpu.set_ylabel("CPU (% of all cores)")
            ax_cpu.set_xlabel("Time since stage start (s)")
            ax_cpu.set_ylim(0, 105)

            fig.tight_layout()
            safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
            fig.savefig(self.plots_dir / f"{i:02d}_{safe_name}.png")
            plt.close(fig)

    def stop(self):

        if self._stop.is_set():
            return

        self._stop.set()
        self._thread.join()
        self.save()
        print("\nResource usage saved:", self.out_prefix.with_suffix(".csv"), self.plots_dir)


if __name__ == "__main__":
    # self-check: python src/model_training/resource_monitor.py
    import sys
    import tempfile

    prefix = Path(tempfile.mkdtemp()) / "selfcheck"
    monitor = ResourceMonitor(prefix, interval = 0.2)
    monitor.set_stage("idle")
    time.sleep(1)
    monitor.set_stage("allocate")
    data = bytearray(300 * 2**20)
    time.sleep(1)
    monitor.stop()

    df = pd.read_csv(prefix.with_suffix(".csv"))
    stages = pd.read_csv(prefix.parent / "selfcheck_stages.csv", index_col = "stage")
    assert set(df["stage"]) == {"idle", "allocate"}, df["stage"].unique()
    assert stages.loc["allocate", "peak_ram_gb"] > stages.loc["idle", "peak_ram_gb"] + 0.2
    plots = sorted(p.name for p in monitor.plots_dir.glob("*.png"))
    assert plots == ["01_idle.png", "02_allocate.png"], plots
    print("OK", file = sys.stderr)
