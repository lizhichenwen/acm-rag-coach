# -*- coding: utf-8 -*-
"""一键启动答辩演示环境：后端 API + Streamlit 前端，并等到「可登录」再提示。

为什么需要它：
    旧流程要手动开两个终端，先 `serve` 再 `streamlit run`，然后自己刷新浏览器。
    启动瞬间 RAG 索引/重排模型正在后台预热（约 10~20s，CPU 吃满），这时打开页面
    登录，前端首屏脚本加载 + 后台预热抢 CPU，观感就是"登录要等 8-9 秒"。
    本脚本把这段等待前移到**启动阶段**：等 healthz / readyz / 前端端口都就绪后
    才打印 READY 并自动打开浏览器，评委看到的是已经预热好的系统。

用法（在项目根目录）：
    venv\\Scripts\\python.exe scripts\\start_demo.py
    venv\\Scripts\\python.exe scripts\\start_demo.py --fast        # 不等 RAG 预热
    venv\\Scripts\\python.exe scripts\\start_demo.py --no-browser  # 不自动开浏览器
    venv\\Scripts\\python.exe scripts\\start_demo.py --api-port 8000 --web-port 8501

停止：Ctrl+C（会一并结束后端/前端子进程）。
日志：data/logs/demo_backend.log / data/logs/demo_frontend.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Windows 控制台默认 GBK：直接 print 中文/符号可能 UnicodeEncodeError 崩掉启动脚本。
# 统一按 UTF-8 输出；cmd 里若显示乱码，执行一次 `chcp 65001` 即可。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend" / "app.py"
LOG_DIR = ROOT / "data" / "logs"
_OPEN_LOGS: list = []  # 子进程日志句柄，退出时统一关闭


def _pick_python() -> str:
    """优先用项目 venv 的 Python（依赖都装在那里）。"""
    venv_py = ROOT / "venv" / "Scripts" / "python.exe"
    if venv_py.exists() and Path(sys.executable).resolve() != venv_py.resolve():
        return str(venv_py)
    return sys.executable


def _status(url: str, timeout: float = 1.0) -> int | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:  # /readyz 未就绪时是 503
        return exc.code
    except Exception:
        return None


def _wait(url: str, timeout: float, ok=(200,), interval: float = 0.2) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if _status(url) in ok:
            return True
        time.sleep(interval)
    return False


def _spawn(cmd: list[str], log_name: str, env: dict) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_DIR / log_name, "ab")
    _OPEN_LOGS.append(log)
    log.write(f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 启动: {' '.join(cmd)} =====\n".encode())
    log.flush()
    creationflags = 0
    if os.name == "nt":
        # 单独进程组：Ctrl+C 只发给本脚本，子进程由 finally 统一终止
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                            env=env, creationflags=creationflags)


def _stop(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"  正在停止 {name} …", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="一键启动 ACM 智能陪练演示环境")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=8501)
    parser.add_argument("--fast", action="store_true",
                        help="不等待 RAG 索引/重排预热完成（仍会在后台预热）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--timeout", type=float, default=120.0, help="等待服务就绪的总超时（秒）")
    args = parser.parse_args()

    py = _pick_python()
    api = f"http://127.0.0.1:{args.api_port}"
    web = f"http://127.0.0.1:{args.web_port}"
    env = dict(os.environ)
    env["API_BASE"] = api
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    backend = frontend = None
    started = time.perf_counter()
    print("=" * 64)
    print(" ACM 智能陪练系统 · 一键启动")
    print(f" Python : {py}")
    print(f" API    : {api}")
    print(f" Web    : {web}")
    print("=" * 64, flush=True)

    try:
        # ---------- 1. 后端 ----------
        t = time.perf_counter()
        if _status(api + "/healthz") == 200:
            print("[1/4] 后端已在运行，跳过启动")
        else:
            backend = _spawn([py, "-m", "acm_coach.cli", "serve",
                              "--host", "127.0.0.1", "--port", str(args.api_port)],
                             "demo_backend.log", env)
            if not _wait(api + "/healthz", timeout=args.timeout):
                print("[1/4] [失败] 后端启动超时，请看 data/logs/demo_backend.log")
                return 1
        print(f"[1/4] 后端已就绪  {time.perf_counter() - t:.1f}s  (/healthz 200)")

        # ---------- 2. 前端（与 RAG 预热并行启动，省 2~3s） ----------
        t = time.perf_counter()
        if _status(web + "/_stcore/health") == 200:
            print("[2/4] 前端已在运行，跳过启动")
        else:
            frontend = _spawn([py, "-m", "streamlit", "run", str(FRONTEND),
                               "--server.headless", "true",
                               "--server.port", str(args.web_port),
                               "--server.fileWatcherType", "none"],
                              "demo_frontend.log", env)
            if not _wait(web + "/_stcore/health", timeout=args.timeout):
                print("[2/4] [失败] 前端启动超时，请看 data/logs/demo_frontend.log")
                return 1
        print(f"[2/4] 前端已就绪  {time.perf_counter() - t:.1f}s  ({web})")

        # ---------- 3. RAG 预热 ----------
        t = time.perf_counter()
        if args.fast:
            print("[3/4] --fast：跳过 RAG 预热等待（后台继续预热，首问可能略慢）")
        elif _wait(api + "/readyz", timeout=args.timeout, ok=(200,), interval=0.3):
            print(f"[3/4] RAG 索引/重排模型预热完成  {time.perf_counter() - t:.1f}s  (/readyz 200)")
        else:
            print(f"[3/4] [警告] RAG 预热超过 {args.timeout:.0f}s 仍未完成，先继续（首个检索请求会等待）")

        # ---------- 4. 打开浏览器（触发首屏脚本执行，提前付掉首屏加载） ----------
        if not args.no_browser:
            webbrowser.open(web)
            time.sleep(0.5)  # 浏览器连接并跑完首屏脚本，登录时页面已是热的
        total = time.perf_counter() - started
        print(f"[4/4] 演示环境就绪，总耗时 {total:.1f}s")
        print("-" * 64)
        print(" [就绪] 现在可以登录：浏览器已打开则直接登录；未打开请手动访问：")
        print(f"    前端  {web}")
        print(f"    接口文档  {api}/docs")
        print(" 停止服务：Ctrl+C")
        print("=" * 64, flush=True)

        # 保持前台，直到 Ctrl+C 或任一子进程退出
        while True:
            if backend is not None and backend.poll() is not None:
                print("⚠️ 后端进程已退出，请查看 data/logs/demo_backend.log")
                return 1
            if frontend is not None and frontend.poll() is not None:
                print("⚠️ 前端进程已退出，请查看 data/logs/demo_frontend.log")
                return 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在停止服务 …")
        return 0
    finally:
        _stop(frontend, "前端")
        _stop(backend, "后端")
        for _log in _OPEN_LOGS:
            try:
                _log.close()
            except Exception:
                pass
        print("已停止全部服务。")


if __name__ == "__main__":
    raise SystemExit(main())
