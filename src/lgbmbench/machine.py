"""What a run ran on: the machine (hardware, decides the results directory) and the software.

The machine id names the results directory, results/<machine id>/. It is built from the CPU vendor,
family/model numbers and CPU count, so two runs on the same kind of machine land in the same place:

    intel-6-207-4cpu    Intel, family 6, model 207 (Emerald Rapids), 4 CPUs

On a shared cloud host (a Claude Code cloud session) the id gets a prefix, so those
noisier runs never mix with a dedicated machine's in one directory, and `environment` names the platform:

    ccr-intel-6-207-4cpu    Claude Code cloud session
"""
import functools
import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import distribution, version
from pathlib import Path

from lgbmbench.paths import ROOT


def cpuinfo():
    """First value of every key in /proc/cpuinfo (= the first CPU's). On Windows, the same keys
    (vendor_id, cpu family, model, model name, flags) from the registry and numpy's CPU feature detection."""
    if platform.system() == "Windows":
        return cpuinfo_windows()
    info = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        k, _, v = line.partition(":")
        info.setdefault(k.strip(), v.strip())
    return info


def cpuinfo_windows():
    import re
    import winreg

    from numpy._core._multiarray_umath import __cpu_features__
    # platform.processor(): "AMD64 Family 23 Model 49 Stepping 0, AuthenticAMD"
    m = re.search(r"Family (\d+) Model (\d+).*, (\w+)", platform.processor())
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return {"vendor_id": m and m[3], "cpu family": m and m[1], "model": m and m[2], "model name": name,
            "flags": " ".join(f.lower() for f, on in __cpu_features__.items() if on)}


def environment():
    """The shared cloud platform this runs on, or None on a machine of one's own."""
    if os.environ.get("CLAUDE_CODE_REMOTE"):
        return "claude-code-cloud"
    return None


PREFIX = {"claude-code-cloud": "ccr-"}


def machine():
    info = cpuinfo()
    env = environment()
    vendor = {"GenuineIntel": "intel", "AuthenticAMD": "amd"}.get(info.get("vendor_id"), platform.machine())
    family_model = f"{info.get('cpu family')}/{info.get('model')}"
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return dict(id=PREFIX.get(env, "") + f"{vendor}-{family_model.replace('/', '-')}-{os.cpu_count()}cpu",
                cpu=info.get("model name") or platform.processor(), vendor=vendor, cpu_family_model=family_model,
                n_cpus=os.cpu_count(),
                isa=[f for f in ("avx2", "avx512f", "asimd", "sve") if f in info.get("flags", info.get("Features", "")).split()],
                governor=gov.read_text().strip() if gov.exists() else None, environment=env)


@functools.cache
def code_version():
    """Commit and uv.lock hash, read once per process: a commit made while a campaign runs (results, notes)
    must not change what its later scenarios record."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "-uno") else ""),
                uv_lock_sha256=hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest())


def software():
    return dict(date=datetime.now(UTC).isoformat(timespec="seconds"), platform=platform.platform(),
                python=platform.python_version(), numpy=version("numpy"), **code_version())


def package_version(pkg):
    """Package version, plus the commit for packages installed from git."""
    vcs = json.loads(distribution(pkg).read_text("direct_url.json") or "{}").get("vcs_info", {})
    return version(pkg) + (f"@{vcs['commit_id'][:10]}" if "commit_id" in vcs else "")
