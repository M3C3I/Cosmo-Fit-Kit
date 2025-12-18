from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Import your pipeline pieces
from fit import load_config, build_logposterior, run_grid, run_mh  # type: ignore
from datasets import load_datasets, SNData, BAOData, H0Prior, CMBCompressedData  # type: ignore

# Try to import data_fetcher for the dataset fetching UI
try:
    from data_fetcher import (
        get_datasets_by_category,
        get_builtin_dataset,
        fetch_dataset_for_gui,
        get_dataset_info,
        DatasetInfo,
        H0_MEASUREMENTS,
        BAO_MEASUREMENTS,
        CMB_COMPRESSED,
        SN_SOURCES,
        clear_cache,
    )
    DATA_FETCHER_AVAILABLE = True
except ImportError:
    DATA_FETCHER_AVAILABLE = False


def _open_file(path: str) -> None:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if os.name == "nt":
        os.startfile(str(p))  # type: ignore[attr-defined]
    else:
        import subprocess
        if sys.platform == "darwin":
            subprocess.check_call(["open", str(p)])
        else:
            subprocess.check_call(["xdg-open", str(p)])


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _result_to_jsonable(res: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": res.method,
        "free_param_names": list(res.free_param_names),
        "best_params": dict(res.best_params),
        "best_logpost": float(res.best_logpost),
        "best_like": {
            "loglike_total": float(res.best_like.loglike_total),
            "chi2_total": float(res.best_like.chi2_total),
            "n_data": int(res.best_like.n_data),
            "per_dataset": {
                k: {kk: float(vv) for kk, vv in v.items()}
                for k, v in res.best_like.per_dataset.items()
            },
        },
        "n_evals": int(res.n_evals),
        "acceptance_rate": (None if res.acceptance_rate is None else float(res.acceptance_rate)),
        "metadata": dict(res.metadata) if isinstance(res.metadata, dict) else {},
    }
    return out


class App(ttk.Frame):
    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master)
        self.master.title("Cosmo Fit Kit")
        self.master.geometry("1100x850")

        self.msg_q: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()

        self.config_path = tk.StringVar(value="")
        self.output_dir = tk.StringVar(value="")  # default = config dir
        self.status = tk.StringVar(value="Choose a config.json to begin.")
        
        # Data fetcher variables
        self.dataset_category = tk.StringVar(value="")
        self.dataset_choice = tk.StringVar(value="")
        self.dataset_output_dir = tk.StringVar(value="")
        self.force_download = tk.BooleanVar(value=False)

        self._build_ui()
        self._poll_queue()
        self._set_summary("No summary yet.\nValidate, dry run, or run.")

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 6}

        # Create a notebook (tabbed interface)
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, **pad)
        
        # Tab 1: Fitting
        fit_frame = ttk.Frame(notebook)
        notebook.add(fit_frame, text="  Fitting  ")
        
        # Tab 2: Data Fetcher
        fetch_frame = ttk.Frame(notebook)
        notebook.add(fetch_frame, text="  Dataset Fetcher  ")
        
        # =========== FITTING TAB ===========
        top = ttk.LabelFrame(fit_frame, text="Inputs")
        top.pack(fill="x", **pad)

        r0 = ttk.Frame(top)
        r0.pack(fill="x", **pad)

        ttk.Label(r0, text="Config JSON:").pack(side="left")
        ttk.Entry(r0, textvariable=self.config_path).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(r0, text="Browse…", command=self._browse_config).pack(side="left")

        r1 = ttk.Frame(top)
        r1.pack(fill="x", **pad)

        ttk.Label(r1, text="Output dir (optional):").pack(side="left")
        ttk.Entry(r1, textvariable=self.output_dir).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(r1, text="Browse…", command=self._browse_outdir).pack(side="left")

        r2 = ttk.Frame(top)
        r2.pack(fill="x", **pad)

        self.btn_validate = ttk.Button(r2, text="Validate config + datasets", command=self._validate)
        self.btn_dryrun = ttk.Button(r2, text="Dry run (1 eval)", command=self._dry_run)
        self.btn_run = ttk.Button(r2, text="Run fit", command=self._run)
        self.btn_open_results = ttk.Button(r2, text="Open results.json", command=self._open_results, state="disabled")
        self.btn_open_chain = ttk.Button(r2, text="Open chain.csv", command=self._open_chain, state="disabled")

        self.btn_validate.pack(side="left", padx=4)
        self.btn_dryrun.pack(side="left", padx=4)
        self.btn_run.pack(side="left", padx=4)
        self.btn_open_results.pack(side="left", padx=20)
        self.btn_open_chain.pack(side="left", padx=4)

        mid = ttk.Frame(fit_frame)
        mid.pack(fill="x", **pad)

        ttk.Label(mid, textvariable=self.status).pack(side="left")

        self.pbar = ttk.Progressbar(mid, mode="indeterminate")
        self.pbar.pack(side="right", fill="x", expand=True, padx=8)

        summaryf = ttk.LabelFrame(fit_frame, text="Summary")
        summaryf.pack(fill="x", **pad)

        self.summary = tk.Text(summaryf, height=8, wrap="word")
        self.summary.pack(fill="x", expand=False, padx=8, pady=8)

        logf = ttk.LabelFrame(fit_frame, text="Log")
        logf.pack(fill="both", expand=True, **pad)

        self.log = tk.Text(logf, wrap="word")
        self.log.pack(fill="both", expand=True, padx=8, pady=8)

        # =========== DATA FETCHER TAB ===========
        self._build_fetcher_ui(fetch_frame, pad)

        self.pack(fill="both", expand=True)
    
    def _build_fetcher_ui(self, parent: ttk.Frame, pad: dict) -> None:
        """Build the data fetcher tab UI."""
        if not DATA_FETCHER_AVAILABLE:
            ttk.Label(
                parent, 
                text="Data fetcher not available.\nEnsure data_fetcher.py is in the same directory.",
                font=("TkDefaultFont", 12)
            ).pack(pady=50)
            return
        
        # Dataset selection frame
        select_frame = ttk.LabelFrame(parent, text="Select Dataset")
        select_frame.pack(fill="x", **pad)
        
        # Category dropdown
        cat_row = ttk.Frame(select_frame)
        cat_row.pack(fill="x", **pad)
        
        ttk.Label(cat_row, text="Category:", width=15).pack(side="left")
        categories = list(get_datasets_by_category().keys())
        self.category_combo = ttk.Combobox(
            cat_row, 
            textvariable=self.dataset_category,
            values=categories,
            state="readonly",
            width=40
        )
        self.category_combo.pack(side="left", padx=8)
        self.category_combo.bind("<<ComboboxSelected>>", self._on_category_change)
        
        # Dataset dropdown
        ds_row = ttk.Frame(select_frame)
        ds_row.pack(fill="x", **pad)
        
        ttk.Label(ds_row, text="Dataset:", width=15).pack(side="left")
        self.dataset_combo = ttk.Combobox(
            ds_row, 
            textvariable=self.dataset_choice,
            values=[],
            state="readonly",
            width=40
        )
        self.dataset_combo.pack(side="left", padx=8)
        self.dataset_combo.bind("<<ComboboxSelected>>", self._on_dataset_change)
        
        # Dataset info display
        info_frame = ttk.LabelFrame(parent, text="Dataset Information")
        info_frame.pack(fill="x", **pad)
        
        self.dataset_info_text = tk.Text(info_frame, height=6, wrap="word", state="disabled")
        self.dataset_info_text.pack(fill="x", padx=8, pady=8)
        
        # Output settings
        out_frame = ttk.LabelFrame(parent, text="Output Settings")
        out_frame.pack(fill="x", **pad)
        
        out_row1 = ttk.Frame(out_frame)
        out_row1.pack(fill="x", **pad)
        
        ttk.Label(out_row1, text="Output directory:", width=15).pack(side="left")
        ttk.Entry(out_row1, textvariable=self.dataset_output_dir, width=50).pack(side="left", padx=8)
        ttk.Button(out_row1, text="Browse…", command=self._browse_dataset_outdir).pack(side="left")
        
        out_row2 = ttk.Frame(out_frame)
        out_row2.pack(fill="x", **pad)
        
        ttk.Checkbutton(
            out_row2, 
            text="Force re-download (ignore cache)", 
            variable=self.force_download
        ).pack(side="left", padx=8)
        
        # Action buttons
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill="x", **pad)
        
        self.btn_fetch = ttk.Button(
            btn_frame, 
            text="Fetch / Save Dataset", 
            command=self._fetch_dataset,
            width=25
        )
        self.btn_fetch.pack(side="left", padx=8)
        
        self.btn_fetch_all_bao = ttk.Button(
            btn_frame, 
            text="Fetch All BAO Datasets", 
            command=self._fetch_all_bao,
            width=25
        )
        self.btn_fetch_all_bao.pack(side="left", padx=8)
        
        ttk.Button(
            btn_frame, 
            text="Clear Download Cache", 
            command=self._clear_cache,
            width=20
        ).pack(side="left", padx=8)
        
        # Fetch log
        log_frame = ttk.LabelFrame(parent, text="Fetch Log")
        log_frame.pack(fill="both", expand=True, **pad)
        
        self.fetch_log = tk.Text(log_frame, wrap="word", height=15)
        self.fetch_log.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Initialize with first category
        if categories:
            self.dataset_category.set(categories[0])
            self._on_category_change(None)
    
    def _on_category_change(self, event) -> None:
        """Handle category dropdown change."""
        category = self.dataset_category.get()
        if not category:
            return
        
        datasets_by_cat = get_datasets_by_category()
        if category in datasets_by_cat:
            dataset_ids = sorted(datasets_by_cat[category].keys())
            self.dataset_combo["values"] = dataset_ids
            if dataset_ids:
                self.dataset_choice.set(dataset_ids[0])
                self._on_dataset_change(None)
    
    def _on_dataset_change(self, event) -> None:
        """Handle dataset dropdown change."""
        dataset_id = self.dataset_choice.get()
        if not dataset_id:
            return
        
        info = get_dataset_info(dataset_id)
        if info:
            self.dataset_info_text.config(state="normal")
            self.dataset_info_text.delete("1.0", "end")
            
            lines = [
                f"Name: {info.name}",
                f"Type: {info.dataset_type}",
                f"Description: {info.description}",
                f"Reference: {info.reference}",
            ]
            
            if info.source_url:
                lines.append(f"Source: {info.source_url[:80]}...")
            
            if info.data:
                if info.dataset_type == "h0prior":
                    h0_data = info.data
                    lines.append(f"H0 = {h0_data.get('H0_mean_km_s_Mpc', '?')} ± {h0_data.get('H0_sigma_km_s_Mpc', '?')} km/s/Mpc")
                elif info.dataset_type == "bao":
                    entries = info.data.get("entries", [])
                    z_vals = [str(e.get("z", "?")) for e in entries[:3]]
                    lines.append(f"Redshifts: z = {', '.join(z_vals)}{'...' if len(entries) > 3 else ''}")
            
            self.dataset_info_text.insert("1.0", "\n".join(lines))
            self.dataset_info_text.config(state="disabled")
    
    def _browse_dataset_outdir(self) -> None:
        """Browse for dataset output directory."""
        d = filedialog.askdirectory(title="Select output directory for datasets")
        if d:
            self.dataset_output_dir.set(d)
    
    def _fetch_log(self, msg: str) -> None:
        """Add message to fetch log."""
        self.fetch_log.insert("end", msg + "\n")
        self.fetch_log.see("end")
        self.fetch_log.update_idletasks()
    
    def _fetch_dataset(self) -> None:
        """Fetch the selected dataset."""
        dataset_id = self.dataset_choice.get()
        if not dataset_id:
            messagebox.showwarning("No dataset", "Please select a dataset first.")
            return
        
        out_dir = self.dataset_output_dir.get().strip()
        if not out_dir:
            messagebox.showwarning("No output directory", "Please select an output directory.")
            return
        
        out_path = Path(out_dir) / f"{dataset_id}.json"
        
        self._fetch_log(f"Fetching {dataset_id}...")
        
        try:
            success, msg, _ = fetch_dataset_for_gui(
                dataset_id,
                out_path,
                force_download=self.force_download.get()
            )
            
            if success:
                self._fetch_log(f"✅ {msg}")
            else:
                self._fetch_log(f"❌ {msg}")
                
        except Exception as e:
            self._fetch_log(f"❌ Error: {e}")
    
    def _fetch_all_bao(self) -> None:
        """Fetch all BAO datasets."""
        out_dir = self.dataset_output_dir.get().strip()
        if not out_dir:
            messagebox.showwarning("No output directory", "Please select an output directory.")
            return
        
        self._fetch_log("\n=== Fetching all BAO datasets ===")
        
        success_count = 0
        fail_count = 0
        
        for dataset_id in sorted(BAO_MEASUREMENTS.keys()):
            out_path = Path(out_dir) / f"{dataset_id}.json"
            
            try:
                success, msg, _ = fetch_dataset_for_gui(dataset_id, out_path)
                if success:
                    self._fetch_log(f"✅ {dataset_id}")
                    success_count += 1
                else:
                    self._fetch_log(f"❌ {dataset_id}: {msg}")
                    fail_count += 1
            except Exception as e:
                self._fetch_log(f"❌ {dataset_id}: {e}")
                fail_count += 1
        
        self._fetch_log(f"\nDone: {success_count} succeeded, {fail_count} failed")
    
    def _clear_cache(self) -> None:
        """Clear the download cache."""
        try:
            clear_cache()
            self._fetch_log("✅ Cache cleared")
            messagebox.showinfo("Cache cleared", "Download cache has been cleared.")
        except Exception as e:
            self._fetch_log(f"❌ Error clearing cache: {e}")
            messagebox.showerror("Error", f"Failed to clear cache: {e}")

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Select config.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.config_path.set(path)
            if not self.output_dir.get().strip():
                self.output_dir.set(str(Path(path).resolve().parent))
            self.status.set("Ready. Validate, dry run, or run.")

    def _browse_outdir(self) -> None:
        d = filedialog.askdirectory(title="Select output directory")
        if d:
            self.output_dir.set(d)

    def _log(self, s: str) -> None:
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.update_idletasks()  # Force update for immediate scroll

    def _set_summary(self, s: str) -> None:
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", s)
        self.summary.see("1.0")

    def _poll_queue(self) -> None:
        messages_processed = 0
        try:
            while True:
                msg = self.msg_q.get_nowait()
                self._log(msg)
                messages_processed += 1
                # Process in batches to avoid UI lag
                if messages_processed >= 50:
                    break
        except queue.Empty:
            pass
        # Force scroll to end after batch processing
        if messages_processed > 0:
            self.log.see("end")
        self.after(100, self._poll_queue)

    def _set_running(self, running: bool) -> None:
        if running:
            self.btn_run.config(state="disabled")
            self.btn_validate.config(state="disabled")
            self.btn_dryrun.config(state="disabled")
            self.btn_open_results.config(state="disabled")
            self.btn_open_chain.config(state="disabled")
            self.pbar.start(10)
        else:
            self.btn_run.config(state="normal")
            self.btn_validate.config(state="normal")
            self.btn_dryrun.config(state="normal")
            self.pbar.stop()

    def _resolve_paths(self, cfg_path: str, cfg: Any) -> list[str]:
        cfg_dir = Path(cfg_path).resolve().parent
        out: list[str] = []
        for p in cfg.dataset_paths:
            pp = Path(p)
            out.append(str(pp if pp.is_absolute() else (cfg_dir / pp).resolve()))
        return out

    def _dataset_type_counts(self, datasets: list[Any]) -> dict[str, int]:
        c = {"SN": 0, "BAO": 0, "H0": 0, "CMB": 0}
        for d in datasets:
            if isinstance(d, SNData):
                c["SN"] += 1
            elif isinstance(d, BAOData):
                c["BAO"] += 1
            elif isinstance(d, H0Prior):
                c["H0"] += 1
            elif isinstance(d, CMBCompressedData):
                c["CMB"] += 1
        return c

    def _validate_rd_consistency(self, cfg: Any, datasets: list[Any]) -> list[str]:
        """
        Stricter validation related to BAO->rd requirements.
        Returns a list of checklist lines (some may be warnings).
        Raises ValueError for hard inconsistencies that would definitely fail at runtime.
        """
        lines: list[str] = []
        has_bao = any(isinstance(d, BAOData) for d in datasets)

        rd_spec = None
        for ps in cfg.params:
            if ps.name == "rd_Mpc":
                rd_spec = ps
                break

        if not has_bao:
            lines.append("✔ No BAO datasets detected → rd not required by likelihood.")
            lines.append(f"✔ rd_mode = {cfg.rd_mode}")
            return lines

        lines.append(f"✔ BAO datasets detected → rd_mode = {cfg.rd_mode}")

        if cfg.rd_mode == "predicted":
            lines.append("✔ BAO will use predicted r_d from early-universe parameters (Omega_b_h2, Omega_c_h2, Tcmb_K, Neff).")
            if rd_spec is None:
                lines.append("✔ No rd_Mpc nuisance specified (recommended for rd_mode='predicted').")
            else:
                lines.append("⚠ rd_Mpc is present in config but will be ignored (rd_mode='predicted').")
            # Early-universe inputs sanity (hard failures if obviously invalid)
            if not (cfg.Tcmb_K > 0 and np.isfinite(cfg.Tcmb_K)):
                raise ValueError("rd_mode='predicted' requires finite Tcmb_K > 0.")
            if not (cfg.Neff >= 0 and np.isfinite(cfg.Neff)):
                raise ValueError("rd_mode='predicted' requires finite Neff >= 0.")
            return lines

        # rd_mode == "free" (legacy behavior)
        lines.append("✔ rd_mode='free' → rd_Mpc nuisance is REQUIRED and must remain > 0 in all proposals.")

        if rd_spec is None:
            raise ValueError("Config missing ParamSpec for rd_Mpc, but BAO datasets are present and rd_mode='free'.")

        # Hard failures: rd fixed <=0, or grid/mh starting values guarantee invalid usage
        if rd_spec.prior == "fixed":
            v = float(rd_spec.value)
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"rd_Mpc is fixed to {v}, but BAO requires rd_Mpc > 0.")
            lines.append(f"✔ rd_Mpc fixed to {v} (>0).")

        elif cfg.method == "mh":
            st = float(rd_spec.start)
            if not (np.isfinite(st) and st > 0):
                raise ValueError(f"MH start for rd_Mpc is {st}, but BAO requires rd_Mpc > 0.")
            lines.append(f"✔ rd_Mpc MH start = {st} (>0).")
            # prior details (soft checks)
            if rd_spec.prior == "uniform":
                lo = float(rd_spec.min)
                hi = float(rd_spec.max)
                if hi <= 0:
                    raise ValueError(f"rd_Mpc uniform prior max={hi} <= 0, but BAO requires rd_Mpc > 0.")
                if lo <= 0:
                    lines.append(f"⚠ rd_Mpc uniform prior min={lo} ≤ 0; proposals may hit invalid rd and get rejected.")
                else:
                    lines.append(f"✔ rd_Mpc uniform prior bounds [{lo}, {hi}] are > 0.")
            elif rd_spec.prior == "normal":
                mu = float(rd_spec.mean)
                sig = float(rd_spec.sigma)
                if mu <= 0:
                    lines.append(f"⚠ rd_Mpc normal prior mean={mu} ≤ 0; many proposals may be invalid.")
                else:
                    lines.append(f"✔ rd_Mpc normal prior mean={mu}, sigma={sig} (check tail vs 0).")

        elif cfg.method == "grid":
            g = np.asarray(rd_spec.grid, dtype=float)
            if g.size == 0:
                raise ValueError("Grid method requires a non-empty rd_Mpc grid when rd_Mpc is not fixed.")
            if not np.any(np.isfinite(g)):
                raise ValueError("rd_Mpc grid has no finite values.")
            if np.all(g <= 0):
                raise ValueError("All rd_Mpc grid values are <= 0, but BAO requires rd_Mpc > 0.")
            if np.any(g <= 0):
                lines.append("⚠ rd_Mpc grid includes non-positive values; those grid points will fail/return -inf.")
            lines.append(f"✔ rd_Mpc grid has {int(np.sum(g > 0))}/{g.size} positive values.")

        else:
            lines.append("⚠ Unknown method; cannot validate rd_Mpc proposal behavior.")

        return lines

    def _model_override_lines(self, cfg: Any) -> list[str]:
        lines: list[str] = []
        if cfg.model != "flat_lcdm":
            lines.append(f"✔ Model = {cfg.model} → no forced flat-ΛCDM overrides.")
            return lines

        lines.append("✔ Model = flat_lcdm → will FORCE Omega_k=0, w0=-1, wa=0 at runtime.")
        # warn if user is trying to fit those anyway
        def _get_spec(name: str) -> Any | None:
            for ps in cfg.params:
                if ps.name == name:
                    return ps
            return None

        for pname, forced in [("Omega_k", 0.0), ("w0", -1.0), ("wa", 0.0)]:
            ps = _get_spec(pname)
            if ps is None:
                continue
            if ps.prior != "fixed":
                lines.append(f"⚠ {pname} is not fixed, but will be overridden to {forced}. Consider fixing it to reduce dimension.")
            else:
                v = float(ps.value)
                if v != forced:
                    lines.append(f"⚠ {pname} is fixed to {v}, but flat_lcdm will override it to {forced} anyway.")
                else:
                    lines.append(f"✔ {pname} fixed to {forced} (matches flat_lcdm override).")
        return lines

    def _make_like_summary(self, title: str, logpost: float, like: Any, extras: dict[str, Any] | None = None) -> str:
        lines: list[str] = []
        lines.append(title)
        lines.append("")
        lines.append(f"logpost: {logpost}")
        lines.append(f"loglike_total: {float(like.loglike_total)}")
        lines.append(f"chi2_total: {float(like.chi2_total)}")
        lines.append(f"n_data: {int(like.n_data)}")
        if extras:
            for k, v in extras.items():
                lines.append(f"{k}: {v}")
        lines.append("")
        lines.append("Per-dataset:")
        per = like.per_dataset if hasattr(like, "per_dataset") else {}
        for name in sorted(per.keys()):
            v = per[name]
            chi2 = v.get("chi2", float("nan"))
            ll = v.get("loglike", float("nan"))
            failed = v.get("failed", 0.0)
            lines.append(f"  - {name}: chi2={chi2}, loglike={ll}, failed={failed}")
        return "\n".join(lines)

    def _validate(self) -> None:
        cfg_path = self.config_path.get().strip()
        if not cfg_path:
            messagebox.showerror("Missing config", "Pick a config.json first.")
            return

        try:
            cfg = load_config(cfg_path)
            ds_paths = self._resolve_paths(cfg_path, cfg)

            self.msg_q.put("=== Validation checklist ===")
            self.msg_q.put(f"Config: {str(Path(cfg_path).resolve())}")
            self.msg_q.put("Resolved dataset paths:")
            for p in ds_paths:
                self.msg_q.put(f"  - {p}")

            datasets = load_datasets(ds_paths)
            counts = self._dataset_type_counts(datasets)
            self.msg_q.put(f"Detected dataset types: SN={counts['SN']}  BAO={counts['BAO']}  H0={counts['H0']}  CMB={counts['CMB']}")

            # rd consistency checks (stricter / actionable)
            for line in self._validate_rd_consistency(cfg, datasets):
                self.msg_q.put(line)

            # model override messaging
            for line in self._model_override_lines(cfg):
                self.msg_q.put(line)

            # integration settings summary
            integ = cfg.integration
            self.msg_q.put(
                f"✔ Integration: method={integ.method}, rtol={integ.rtol}, atol={integ.atol}, n0={integ.n0}, nmax={integ.nmax}"
            )

            # radiation summary
            if cfg.include_radiation:
                self.msg_q.put(f"✔ Radiation enabled: Tcmb_K={cfg.Tcmb_K}, Neff={cfg.Neff}")
            else:
                self.msg_q.put("✔ Radiation disabled: Omega_r=0 (everywhere, including closure).")
                if cfg.rd_mode == "predicted" and counts["BAO"] > 0:
                    self.msg_q.put("⚠ rd_mode='predicted' will still use Tcmb_K/Neff for r_d prediction (early-universe).")

            self.msg_q.put("✅ Validation OK.")
            self.status.set("Validation OK.")

            # Summary panel update (quick glance)
            summary_lines: list[str] = []
            summary_lines.append("Validation OK")
            summary_lines.append(f"Config: {Path(cfg_path).name}")
            summary_lines.append(f"Datasets: SN={counts['SN']}  BAO={counts['BAO']}  H0={counts['H0']}  CMB={counts['CMB']}")
            summary_lines.append(f"Model: {cfg.model}")
            summary_lines.append(f"Method: {cfg.method}")
            summary_lines.append(f"rd_mode: {cfg.rd_mode}")
            if counts["BAO"] > 0:
                summary_lines.append("rd_Mpc: REQUIRED (>0)" if cfg.rd_mode == "free" else "rd_Mpc: predicted")
            else:
                summary_lines.append("rd_Mpc: not required (no BAO)")
            if cfg.model == "flat_lcdm":
                summary_lines.append("Overrides: Omega_k=0, w0=-1, wa=0")
            self._set_summary("\n".join(summary_lines))

        except Exception as e:
            self.status.set("Validation failed.")
            self.msg_q.put("❌ Validation failed:")
            self.msg_q.put(str(e))
            self.msg_q.put(traceback.format_exc())
            self._set_summary("Validation failed.\nSee log for details.")
            messagebox.showerror("Validation failed", str(e))

    def _dry_run(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        cfg_path = self.config_path.get().strip()
        if not cfg_path:
            messagebox.showerror("Missing config", "Pick a config.json first.")
            return

        self.stop_flag.clear()
        self._set_running(True)
        self.status.set("Dry running…")

        self.worker = threading.Thread(target=self._dry_run_worker, args=(cfg_path,), daemon=True)
        self.worker.start()

    def _dry_run_worker(self, cfg_path: str) -> None:
        try:
            self.msg_q.put(f"[Dry run] Loading config: {cfg_path}")
            cfg = load_config(cfg_path)

            ds_paths = self._resolve_paths(cfg_path, cfg)
            self.msg_q.put("[Dry run] Loading datasets:")
            for p in ds_paths:
                self.msg_q.put(f"  - {p}")
            datasets = load_datasets(ds_paths)

            self.msg_q.put("[Dry run] Building log-posterior…")
            logpost = build_logposterior(cfg, datasets)

            # Choose a single theta:
            # - For MH: use ParamSpec.start for each free parameter
            # - For Grid: use first element of ParamSpec.grid for each free parameter
            free_specs = [ps for ps in cfg.params if ps.prior != "fixed"]
            theta = np.empty(len(free_specs), dtype=float)
            chosen: list[str] = []
            for i, ps in enumerate(free_specs):
                val = None
                if getattr(ps, "start", None) is not None and np.isfinite(float(ps.start)):  # type: ignore[arg-type]
                    val = float(ps.start)  # type: ignore[arg-type]
                    chosen.append(f"{ps.name}=start({val})")
                elif getattr(ps, "grid", None) is not None and ps.grid is not None and len(ps.grid) > 0:  # type: ignore[attr-defined]
                    val = float(ps.grid[0])  # type: ignore[index]
                    chosen.append(f"{ps.name}=grid0({val})")
                else:
                    raise ValueError(f"[Dry run] No start/grid available for free parameter {ps.name!r}.")
                theta[i] = val

            self.msg_q.put("[Dry run] Evaluating log-posterior at:")
            for s in chosen:
                self.msg_q.put(f"  - {s}")

            lp, bd = logpost(theta)

            # Update summary panel on UI thread
            summary = self._make_like_summary(
                title="Dry run summary (1 eval)",
                logpost=float(lp),
                like=bd,
                extras={"model": cfg.model, "method": cfg.method, "rd_mode": cfg.rd_mode},
            )

            def done_ui() -> None:
                self._set_running(False)
                self.status.set("Dry run finished.")
                self._set_summary(summary)

            self.master.after(0, done_ui)

            self.msg_q.put("")
            self.msg_q.put("✅ Dry run complete.")
            self.msg_q.put(f"logpost: {lp}")
            self.msg_q.put(f"loglike_total: {bd.loglike_total}")
            self.msg_q.put(f"chi2_total: {bd.chi2_total}")
            self.msg_q.put(f"n_data: {bd.n_data}")

        except Exception as e:
            tb = traceback.format_exc()
            self.msg_q.put("❌ Dry run failed:")
            self.msg_q.put(str(e))
            self.msg_q.put(tb)

            def err_ui() -> None:
                self._set_running(False)
                self.status.set("Dry run failed.")
                self._set_summary("Dry run failed.\nSee log for details.")
                messagebox.showerror("Dry run failed", str(e))

            self.master.after(0, err_ui)

    def _run(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        cfg_path = self.config_path.get().strip()
        if not cfg_path:
            messagebox.showerror("Missing config", "Pick a config.json first.")
            return

        out_dir = self.output_dir.get().strip()
        if not out_dir:
            out_dir = str(Path(cfg_path).resolve().parent)
            self.output_dir.set(out_dir)

        self.stop_flag.clear()
        self._set_running(True)
        self.status.set("Running…")

        self.worker = threading.Thread(target=self._run_worker, args=(cfg_path, out_dir), daemon=True)
        self.worker.start()

    def _run_worker(self, cfg_path: str, out_dir: str) -> None:
        try:
            self.msg_q.put(f"Loading config: {cfg_path}")
            cfg = load_config(cfg_path)

            ds_paths = self._resolve_paths(cfg_path, cfg)
            self.msg_q.put("Loading datasets:")
            for p in ds_paths:
                self.msg_q.put(f"  - {p}")
            datasets = load_datasets(ds_paths)

            self.msg_q.put("Building log-posterior…")
            logpost = build_logposterior(cfg, datasets)

            self.msg_q.put(f"Running method: {cfg.method}")
            if cfg.method == "grid":
                res = run_grid(cfg, logpost)
            else:
                res = run_mh(cfg, logpost)

            # Resolve output directory relative to config directory if it's a relative path
            cfg_dir = Path(cfg_path).resolve().parent
            out_dir_p = Path(out_dir)
            if not out_dir_p.is_absolute():
                out_dir_p = (cfg_dir / out_dir_p).resolve()
            else:
                out_dir_p = out_dir_p.resolve()
            out_dir_p.mkdir(parents=True, exist_ok=True)

            results_path = out_dir_p / "results.json"

            # Add SHA256 metadata for reproducibility (config + dataset files)
            cfg_abs = str(Path(cfg_path).resolve())
            sha256_meta = {
                "config": _sha256_file(cfg_abs),
                "datasets": {p: _sha256_file(str(Path(p).resolve())) for p in ds_paths},
            }

            result_obj = _result_to_jsonable(res)
            result_obj.setdefault("metadata", {})
            if not isinstance(result_obj["metadata"], dict):
                result_obj["metadata"] = {}
            result_obj["metadata"]["sha256"] = sha256_meta

            results_path.write_text(json.dumps(result_obj, indent=2, sort_keys=True), encoding="utf-8")

            chain_path = out_dir_p / "chain.csv"

            # MH chain is written by fit.py main normally; here we write it if present
            if res.method == "mh" and res.chain is not None and res.chain_logpost is not None:
                with open(chain_path, "w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(list(res.free_param_names) + ["logpost"])
                    for row, lp in zip(res.chain, res.chain_logpost):
                        w.writerow([f"{float(x):.16e}" for x in row] + [f"{float(lp):.16e}"])

            # Build summary text
            extras: dict[str, Any] = {"method": cfg.method, "model": cfg.model, "rd_mode": cfg.rd_mode}
            if res.method == "mh":
                extras["acceptance_rate"] = res.acceptance_rate
                extras["n_samples"] = (None if res.chain is None else int(res.chain.shape[0]))
            extras["best_params"] = res.best_params

            summary = self._make_like_summary(
                title="Run summary",
                logpost=float(res.best_logpost),
                like=res.best_like,
                extras=extras,
            )

            self.msg_q.put("")
            self.msg_q.put("✅ Done.")
            self.msg_q.put(f"Best logpost: {res.best_logpost}")
            self.msg_q.put(f"Best params: {res.best_params}")
            self.msg_q.put(f"Wrote: {results_path}")
            if chain_path.exists():
                self.msg_q.put(f"Wrote: {chain_path}")

            # flip UI back on main thread
            def done_ui() -> None:
                self._set_running(False)
                self.status.set("Finished.")
                self._set_summary(summary)
                self.btn_open_results.config(state="normal")
                if chain_path.exists():
                    self.btn_open_chain.config(state="normal")

            self.master.after(0, done_ui)

        except Exception as e:
            tb = traceback.format_exc()
            self.msg_q.put("❌ Run failed:")
            self.msg_q.put(str(e))
            self.msg_q.put(tb)

            def err_ui() -> None:
                self._set_running(False)
                self.status.set("Failed.")
                self._set_summary("Run failed.\nSee log for details.")
                messagebox.showerror("Run failed", str(e))

            self.master.after(0, err_ui)

    def _open_results(self) -> None:
        out_dir = self.output_dir.get().strip() or str(Path(self.config_path.get()).resolve().parent)
        p = str(Path(out_dir) / "results.json")
        try:
            _open_file(p)
        except Exception as e:
            messagebox.showerror("Open failed", str(e))

    def _open_chain(self) -> None:
        out_dir = self.output_dir.get().strip() or str(Path(self.config_path.get()).resolve().parent)
        p = str(Path(out_dir) / "chain.csv")
        try:
            _open_file(p)
        except Exception as e:
            messagebox.showerror("Open failed", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass
    App(root)
    root.mainloop()
