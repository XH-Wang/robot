"""下载并校验 CIFAR-10 官方数据集。

优先 torchvision.datasets.CIFAR10 下载；失败时回退到官方地址的 requests（并发 Range 分块）或 curl。
已有完整数据时不重复下载；不上传云端。
"""

import hashlib
import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CIFAR10_MD5, CIFAR10_URL, CONFIG_DIR, DATA_DIR,
                    EXTRACT_DIR_NAME, REQUIRED_FILES, TAR_NAME)

TOTAL_SIZE = 170498071
N_PARTS = 8


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_extracted_complete() -> bool:
    d = DATA_DIR / EXTRACT_DIR_NAME
    return d.is_dir() and all((d / name).is_file() for name in REQUIRED_FILES)


def extract_tar(tar_path: Path):
    import tarfile
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(str(DATA_DIR))


def download_parallel_requests(tar_path: Path, n_parts=N_PARTS):
    """使用 HTTP Range 从官方地址并发下载（urllib 标准库，无第三方依赖），最后合并压缩包。"""
    import urllib.request

    part_dir = DATA_DIR / ".cifar_parts"
    part_dir.mkdir(exist_ok=True)
    chunk = (TOTAL_SIZE + n_parts - 1) // n_parts

    def fetch(i):
        start = i * chunk
        end = min(TOTAL_SIZE - 1, (i + 1) * chunk - 1)
        part = part_dir / f"part_{i:02d}"
        if part.is_file() and part.stat().st_size == end - start + 1:
            return i, part.stat().st_size
        headers = {"Range": f"bytes={start}-{end}"}
        for attempt in range(5):
            try:
                req = urllib.request.Request(CIFAR10_URL, headers=headers)
                with urllib.request.urlopen(req, timeout=180) as r:
                    with part.open("wb") as f:
                        while True:
                            blk = r.read(1024 * 256)
                            if not blk:
                                break
                            f.write(blk)
                if part.stat().st_size == end - start + 1:
                    return i, part.stat().st_size
            except Exception:
                if attempt == 4:
                    raise
        raise RuntimeError(f"分块 {i} 大小不符")

    with ThreadPoolExecutor(max_workers=n_parts) as ex:
        futs = [ex.submit(fetch, i) for i in range(n_parts)]
        for fut in as_completed(futs):
            fut.result()

    with tar_path.open("wb") as out:
        for i in range(n_parts):
            with (part_dir / f"part_{i:02d}").open("rb") as f:
                while True:
                    b = f.read(1024 * 1024)
                    if not b:
                        break
                    out.write(b)
    for i in range(n_parts):
        (part_dir / f"part_{i:02d}").unlink()
    part_dir.rmdir()


def main():
    import torchvision

    tar_path = DATA_DIR / TAR_NAME
    info = {
        "url": CIFAR10_URL,
        "redirected_host": "cave.cs.toronto.edu",
        "expected_md5": CIFAR10_MD5,
        "data_dir": str(DATA_DIR),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    timing_path = CONFIG_DIR / "download_timing.json"
    if is_extracted_complete() and timing_path.is_file():
        tinfo = json.loads(timing_path.read_text(encoding="utf-8"))
        info["status"] = "downloaded_and_verified"
        info["download_seconds"] = tinfo["download_seconds"]
        info["download_method"] = tinfo["method"]
    elif is_extracted_complete():
        info["status"] = "already_present_skip_download"
        info["download_seconds"] = 0.0
        info["download_method"] = "none"
    elif tar_path.is_file() and tar_path.stat().st_size == TOTAL_SIZE and md5_of(tar_path) == CIFAR10_MD5:
        extract_tar(tar_path)
        info["status"] = "downloaded_and_verified"
        info["download_method"] = "requests (HTTP Range, 8 并发, 官方地址)"
        info["download_seconds"] = None  # 由外层下载器记录到 download_timing.json
    else:
        t0 = time.perf_counter()
        method = None
        err_log = []

        # 1) 优先 torchvision（设置 socket 超时避免长时间阻塞）
        old_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(20)
        try:
            torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True)
            torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True)
            if tar_path.is_file() and is_extracted_complete():
                method = "torchvision.datasets.CIFAR10"
        except Exception as e:
            err_log.append(f"torchvision: {type(e).__name__}: {e}")
        finally:
            socket.setdefaulttimeout(old_timeout)

        # 2) 回退 requests（官方地址，8 路 Range 并发）
        if method is None:
            try:
                download_parallel_requests(tar_path)
                extract_tar(tar_path)
                method = f"requests (HTTP Range, {N_PARTS} 并发, 官方地址)"
            except Exception as e:
                err_log.append(f"requests_range: {type(e).__name__}: {e}")

        # 3) 回退 curl
        if method is None:
            try:
                subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-",
                                "-o", str(tar_path), CIFAR10_URL], check=True, timeout=1800)
                extract_tar(tar_path)
                method = "curl"
            except Exception as e:
                err_log.append(f"curl: {type(e).__name__}: {e}")

        info["download_seconds"] = round(time.perf_counter() - t0, 3)
        info["download_method"] = method
        info["fallback_errors"] = err_log
        if method is None:
            raise RuntimeError(f"所有下载方式均失败: {err_log}")

    # 完整性校验
    if tar_path.is_file():
        info["tar_file"] = str(tar_path)
        info["tar_size_bytes"] = tar_path.stat().st_size
        info["tar_size_MiB"] = round(tar_path.stat().st_size / 1024 ** 2, 4)
        info["md5"] = md5_of(tar_path)
        info["sha256"] = sha256_of(tar_path)
        info["md5_match"] = (info["md5"] == CIFAR10_MD5)
        if not info["md5_match"]:
            raise RuntimeError(f"MD5 校验失败: {info['md5']} != {CIFAR10_MD5}")
    elif is_extracted_complete():
        info["tar_file"] = None
        info["note"] = "仅存在解压目录，未保留压缩包"

    if not is_extracted_complete():
        raise RuntimeError("解压目录不完整")

    train_ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False)
    test_ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False)
    from collections import Counter
    info["train_samples"] = len(train_ds)
    info["test_samples"] = len(test_ds)
    import numpy as np
    _arr = np.asarray(train_ds[0][0])  # HWC PIL
    info["image_shape_chw"] = [_arr.shape[2], _arr.shape[0], _arr.shape[1]]
    info["classes"] = train_ds.classes
    info["class_to_idx"] = train_ds.class_to_idx
    info["train_class_counts"] = {train_ds.classes[i]: c for i, c in sorted(Counter(train_ds.targets).items())}
    info["test_class_counts"] = {test_ds.classes[i]: c for i, c in sorted(Counter(test_ds.targets).items())}
    info["verified"] = (len(train_ds) == 50000 and len(test_ds) == 10000 and info["md5_match"])

    (CONFIG_DIR / "download_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if not info["verified"]:
        raise RuntimeError("数据集样本校验失败")


if __name__ == "__main__":
    main()
