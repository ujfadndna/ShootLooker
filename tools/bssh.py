#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端 ssh 包装：dropbear 2019.78 只认密码、只出 ssh-rsa 主机密钥、无 sftp-server。

用法:
  python tools/bssh.py "<远端命令>"                 执行命令；stdin/stdout 二进制透传（可接 tar 管道）
  python tools/bssh.py --get /远端/文件 本地文件     拉单文件（远端 cat → 落盘，二进制安全）
  python tools/bssh.py --put 本地文件 /远端/路径     推单文件（stdin → 远端 cat > 文件）
  python tools/bssh.py --get-dir /远端/目录 本地目录  整目录拉回（远端 tar -cf - → 流式解包，二进制安全）
  python tools/bssh.py --push-dir 本地目录 /远端/目录 整目录推上去（tar 流式上传）
  python tools/bssh.py --script 本地脚本            本地脚本内容整体作为远端命令（绕开 cmd.exe 对 > | & 的解析）
  python tools/bssh.py --alive                      只探活；退出码 0 = ssh 可用

认证走 SSH_ASKPASS 密码通道（OpenSSH ≥ 8.4 的 SSH_ASKPASS_REQUIRE=force；密码取环境变量 BOARD_PASS，默认 root），
主机密钥不校验也不写入 ~/.ssh/known_hosts（rootfs 重烧后主机密钥会变）。
地址取环境变量 BOARD_HOST / BOARD_USER，默认 root@192.168.1.100。
"""
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

HOST = os.environ.get("BOARD_HOST", "192.168.1.100")
USER = os.environ.get("BOARD_USER", "root")
PASS = os.environ.get("BOARD_PASS", "root")

SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=NUL",
    "-o", "HostKeyAlgorithms=+ssh-rsa",
    "-o", "PubkeyAuthentication=no",
    "-o", "PreferredAuthentications=password",
    "-o", "ConnectTimeout=10",
    "-o", "NumberOfPasswordPrompts=1",
]


def askpass():
    """生成 askpass 批处理（内容只有一行 @echo <密码>），返回路径。"""
    d = os.path.join(tempfile.gettempdir(), "shootlooker")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "askpass.bat")
    with open(p, "w") as fh:
        fh.write("@echo %s\r\n" % PASS)
    return p


def ssh_env():
    env = dict(os.environ)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["SSH_ASKPASS"] = askpass()
    env["DISPLAY"] = "none:0"
    return env


def ssh_argv(remote_cmd):
    return ["ssh"] + SSH_OPTS + ["%s@%s" % (USER, HOST), remote_cmd]


def run(remote_cmd, stdin=None, stdout=None, timeout=None):
    """返回 CompletedProcess；stderr 始终单独捕获（不混进 stdout 的二进制流）。
    timeout 到期时 subprocess.run 会杀掉 ssh 并抛 TimeoutExpired（部分输出在 exc.stdout）。"""
    return subprocess.run(ssh_argv(remote_cmd), stdin=stdin, stdout=stdout,
                          stderr=subprocess.PIPE, env=ssh_env(), timeout=timeout)


def pull_dir(remote_dir, local_dir):
    """远端目录整体拉回本地（tar-over-ssh 流式，二进制安全）。返回 (ssh 退出码, 文件名列表)。"""
    os.makedirs(local_dir, exist_ok=True)
    names = []
    with open(os.path.join(local_dir, "_pull_stderr.log"), "wb") as err:  # stderr 不与数据流共用管道
        proc = subprocess.Popen(ssh_argv("cd %s && tar -cf - ." % shlex.quote(remote_dir)),
                                stdout=subprocess.PIPE, stderr=err, env=ssh_env())
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for m in tf:
                name = os.path.basename(m.name)  # 只收普通文件、只取文件名，不按归档内路径落盘
                if not m.isfile() or name in ("", ".", ".."):
                    continue
                with tf.extractfile(m) as src, open(os.path.join(local_dir, name), "wb") as out:
                    shutil.copyfileobj(src, out)
                names.append(name)
        proc.stdout.close()
        rc = proc.wait()
    return rc, names


def push_dir(local_dir, remote_dir):
    """本地目录整体推到远端（tar-over-ssh 流式上传）。返回 (退出码, 文件数)。"""
    from pathlib import Path
    files = sorted(p for p in Path(local_dir).rglob("*") if p.is_file())
    proc = subprocess.Popen(ssh_argv("mkdir -p %s && tar -xf - -C %s" % (shlex.quote(remote_dir), shlex.quote(remote_dir))),
                            stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=ssh_env())
    with tarfile.open(fileobj=proc.stdin, mode="w") as tf:
        for f in files:
            tf.add(str(f), arcname=Path(f).relative_to(local_dir).as_posix())
    proc.stdin.close()
    rc = proc.wait()
    err = proc.stderr.read().decode("utf-8", "replace").strip()
    if err:
        print("[ssh stderr] " + err, file=sys.stderr)
    return rc, len(files)


def report(proc, binary=False):
    err = proc.stderr.decode("utf-8", "replace").strip()
    if err:
        print("[ssh stderr] " + err, file=sys.stderr)
    if proc.returncode != 0:
        print("[ssh rc=%d]" % proc.returncode, file=sys.stderr)
    return proc.returncode


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] == "--alive":
        return report(run("true"))
    if argv[0] == "--script":
        # 本地脚本整体作为远端命令：绕开 cmd.exe 对 > | & $ 的解析，复杂命令一律走这里
        if len(argv) != 2:
            print("用法: --script 本地脚本文件", file=sys.stderr)
            return 2
        with open(argv[1], "r", encoding="utf-8") as fh:
            return report(run(fh.read().replace("\r\n", "\n")))
    if argv[0] == "--get":
        if len(argv) != 3:
            print("用法: --get /远端/文件 本地文件", file=sys.stderr)
            return 2
        remote, local = argv[1], argv[2]
        out_dir = os.path.dirname(os.path.abspath(local))
        os.makedirs(out_dir, exist_ok=True)
        with open(local, "wb") as fh:
            rc = report(run("cat %s" % shlex.quote(remote), stdout=fh))
        size = os.path.getsize(local) if os.path.exists(local) else -1
        print("GET %s -> %s (%d bytes)" % (remote, local, size))
        return rc or (1 if size <= 0 else 0)
    if argv[0] == "--put":
        if len(argv) != 3:
            print("用法: --put 本地文件 /远端/路径", file=sys.stderr)
            return 2
        local, remote = argv[1], argv[2]
        with open(local, "rb") as fh:
            rc = report(run("cat > %s" % shlex.quote(remote), stdin=fh))
        print("PUT %s -> %s" % (local, remote))
        return rc
    if argv[0] == "--get-dir":
        if len(argv) != 3:
            print("用法: --get-dir /远端/目录 本地目录", file=sys.stderr)
            return 2
        rc, names = pull_dir(argv[1], argv[2])
        print("GET_DIR %s -> %s (%d files: %s)" % (argv[1], argv[2], len(names), " ".join(names)))
        return rc
    if argv[0] == "--push-dir":
        if len(argv) != 3:
            print("用法: --push-dir 本地目录 /远端/目录", file=sys.stderr)
            return 2
        rc, n = push_dir(argv[1], argv[2])
        print("PUSH_DIR %s -> %s (%d files)" % (argv[1], argv[2], n))
        return rc
    return report(run(" ".join(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
