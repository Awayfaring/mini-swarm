"""The task directory as git sees it: the start snapshot and the final diff, on this machine (local mode) or of the
volume the containers share (docker mode, Volume).

Nothing here moves a branch, a tag or the index of your checkout. A snapshot is a commit object built from a temporary
index (`git add -A` of the directory, so uncommitted and untracked files count and ignored ones do not), with HEAD as
its parent (the end snapshot: the start one), in a private git directory (the repository's objects as alternates, none
of its config or hooks; its exclude file and your global one copied), referenced by no ref. Diffs are
`git diff --binary <start> <end>` with paths from the repository's top level. Every git run here reads no global or
system config and no GIT_* variable of yours, and has a time limit and capped output.

Volume: a container run never gets your checkout. The start snapshot is copied as a tar into a named volume, which
every agent container mounts; at the end a fresh container of the same image (no network, a memory and a time limit)
diffs the volume against that tar with a git directory of its own and prints the diff, the only thing read back.
"""

import os
import selectors
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from miniswarm.queue.units_sh import read_file

IDENT = {"GIT_AUTHOR_NAME": "mini-swarm", "GIT_AUTHOR_EMAIL": "mini-swarm@localhost",
         "GIT_COMMITTER_NAME": "mini-swarm", "GIT_COMMITTER_EMAIL": "mini-swarm@localhost"}
NO_USER_CONFIG = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}   # nor its diff format or filters
KEEP_ENV = ("GIT_EXEC_PATH",)   # the only GIT_* variable of yours git gets
KEEP = ("core.filemode", "core.symlinks", "core.ignorecase", "core.precomposeunicode", "core.autocrlf", "core.eol")
TIMEOUT = 900   # seconds for one git run or helper container
MAX_OUTPUT_BYTES = 1 << 30   # of one git run or helper container (the diff): past it, the run fails
MAX_STDERR_BYTES = 1 << 16
MEMORY = "4g"   # of a helper container
MOUNT, START = "/mswarm", "/mswarm-start"   # where a helper container gets the volume and the start files
# in a fresh container: $1 the volume, $2 the start files (tree.tar, exclude), the rest the pathspec. The volume goes
# away after this, so what git must not read is deleted from it first: .git entries (no nested repository, nothing
# of the agents' git), FIFOs, devices and sockets.
DIFF_SCRIPT = r"""set -e
clean() {
  for f in "$1"/* "$1"/.[!.]* "$1"/..?*; do
    if [ "${f##*/}" = .git ]; then rm -rf "$f"
    elif [ -L "$f" ]; then :
    elif [ -d "$f" ]; then clean "$f"
    elif [ -e "$f" ] && [ ! -f "$f" ]; then rm -f "$f"
    fi
  done
}
w=$1 s=$2 t=/tmp/mswarm-diff.$$
shift 2
trap 'rm -rf "$t"' EXIT
export GIT_DIR="$t/git" GIT_INDEX_FILE="$t/index" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null HOME="$t"
mkdir -p "$t/base"
git init -q --bare "$GIT_DIR"
tar -x -f "$s/tree.tar" -C "$t/base"
cd "$t/base"
git --work-tree=. add -A -f .
base=$(git write-tree)
clean "$w"
cd "$w"
git --work-tree=. -c core.excludesFile="$s/exclude" add -A --ignore-errors -- "$@" || [ $? = 1 ]   # 1: some left out
end=$(git write-tree)
git diff --binary "$base" "$end" -- "$@"
"""
# $0 the start tar, $1 the volume. The files are made writable for every user: agents may run as another (--user).
FILL_SCRIPT = """command -v git >/dev/null || { echo "the image has no git" >&2; exit 1; }
tar -x -f "$0" -C "$1" && exec chmod -R a+rwX "$1"
"""


def mount_opts(first: str, more: str) -> str:
    """The options of a mount: `first` and the swarm's `more` (":z", ...), e.g. ":ro,z"."""
    return f":{first}" + ("," + more[1:] if more.startswith(":") else more)


class Aborted(Exception):
    """The run was ended at once (`abort_event`, the CLI's second signal): its commands in flight were killed and its
    containers removed, and nothing was collected."""


def run(cmd: list[str], cwd=None, env: dict | None = None,
        abort: threading.Event | None = None) -> tuple[int, bytes, bytes]:
    """`cmd` in a session of its own: (returncode, stdout, stderr), returncode -1 when it ran out of TIMEOUT or wrote
    more than MAX_OUTPUT_BYTES (it is killed). `abort` set: it is killed and Aborted raised."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, start_new_session=True)
    out, err, end = bytearray(), bytearray(), time.monotonic() + TIMEOUT
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(p.stdout, selectors.EVENT_READ, out)
            sel.register(p.stderr, selectors.EVENT_READ, err)
            while sel.get_map():
                if abort is not None and abort.is_set():
                    raise Aborted("ended at once: nothing collected")
                if time.monotonic() >= end:
                    return -1, b"", b"no answer in %ds" % TIMEOUT
                for key, _ in sel.select(min(1.0, max(0.0, end - time.monotonic()))):
                    if not (data := os.read(key.fd, 1 << 16)):
                        sel.unregister(key.fileobj)
                    elif key.data is out:
                        out += data
                        if len(out) > MAX_OUTPUT_BYTES:
                            return -1, b"", b"more than %d bytes of output" % MAX_OUTPUT_BYTES
                    elif len(err) < MAX_STDERR_BYTES:
                        err += data
        try:
            return p.wait(max(0.0, end - time.monotonic())), bytes(out), bytes(err)
        except subprocess.TimeoutExpired:
            return -1, b"", b"no answer in %ds" % TIMEOUT
    finally:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:   # it ended just now
                pass
            p.wait()
        p.stdout.close()
        p.stderr.close()


def run_git(args, cwd, env: dict | None = None, abort: threading.Event | None = None):
    """git `args` in `cwd` without your config: (returncode, stdout, stderr), as run()."""
    full = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k in KEEP_ENV} \
        | NO_USER_CONFIG | IDENT | (env or {})
    return run(["git", *args], cwd, full, abort=abort)


def git(repo: str | Path, *args: str, env: dict | None = None, check: bool = True,
        abort: threading.Event | None = None) -> bytes:
    rc, out, err = run_git(list(args), repo, env, abort)
    if check and rc:
        raise RuntimeError(f"git {' '.join(args)} in {repo} failed: {err.decode(errors='replace').strip()[:2000]}")
    return out


def _global_excludes() -> bytes:
    """Your global ignore file (core.excludesFile, by default ~/.config/git/ignore), which the harness's git, reading
    no global config, would not see: its patterns are copied into the private exclude file."""
    try:
        path = subprocess.run(["git", "config", "--global", "--get", "--path", "core.excludesFile"],
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=30).stdout.decode().strip()
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        path = ""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    try:
        return read_file(Path(path or Path(base) / "git" / "ignore").resolve(), limit=1 << 20)   # a link is common
    except (OSError, ValueError):
        return b""


@dataclass
class Repo:
    """The git view of the task directory `workdir`: its work tree `top`, the pathspec of `workdir` in it, and the
    paths left out of every snapshot (the run directory, when it lies inside)."""
    workdir: Path
    top: Path
    exclude: list[Path] = field(default_factory=list)
    git_dir: Path | None = None    # top's own git directory (its HEAD)
    objects: Path | None = None    # the repository's object store
    excludes: bytes = b""          # your global ignore patterns and the repository's info/exclude
    _config: str = field(default="", repr=False)
    _tmp: tempfile.TemporaryDirectory | None = field(default=None, repr=False)
    _snaps: Path | None = field(default=None, repr=False)
    abort: threading.Event | None = field(default=None, repr=False)   # set: the git running is killed (Aborted)

    @classmethod
    def find(cls, workdir: str | Path, exclude: list[str | Path] = (),
             abort: threading.Event | None = None) -> "Repo | None":
        """The Repo of `workdir`, or None if it is in no repository; ValueError if git cannot use the one it is in."""
        workdir = Path(workdir).resolve()
        try:
            rc, out, err = run_git(["rev-parse", "--path-format=absolute", "--show-toplevel", "--absolute-git-dir",
                                    "--show-object-format", "--git-path", "objects", "--git-path", "info/exclude"],
                                   workdir, abort=abort)
        except FileNotFoundError:   # no git on this machine
            return None
        if rc:
            if b"not a git repository" in err:
                return None
            raise ValueError(f"git cannot use the repository of {workdir}: {err.decode(errors='replace').strip()}")
        top, git_dir, fmt, objects, info_exclude = out.decode().splitlines()
        config = f"[core]\n\trepositoryformatversion = 1\n\tbare = false\n[extensions]\n\tobjectformat = {fmt}\n"
        for key in KEEP:
            value = git(top, "config", "--get", key, check=False, abort=abort).decode().strip()
            if value and value.replace("-", "").isalnum():
                config += f"[core]\n\t{key.split('.')[1]} = {value}\n"
        try:
            excl = read_file(Path(info_exclude), limit=1 << 20)
        except (OSError, ValueError):
            excl = b""
        return cls(workdir, Path(top), [Path(p).resolve() for p in exclude], Path(git_dir), Path(objects),
                   _global_excludes() + b"\n" + excl, config, tempfile.TemporaryDirectory(prefix="mini-swarm-git-"),
                   abort=abort)

    def pathspec(self) -> list[str]:
        """`workdir` and the exclusions as pathspecs relative to the top."""
        spec = [f":(literal){self.workdir.relative_to(self.top).as_posix() or '.'}"]   # a `*` in a name is no glob
        for p in self.exclude:
            if p.is_relative_to(self.top):
                spec.append(f":(exclude,literal){p.relative_to(self.top).as_posix()}")
        return spec

    def _store(self) -> Path:
        """The private git directory of snapshots and diffs (one per Repo, in a temporary directory)."""
        if self._snaps is None:
            d = self._snaps = Path(self._tmp.name) / "git"
            for sub in ("refs", "objects/info", "info"):
                (d / sub).mkdir(parents=True)
            (d / "HEAD").write_text("ref: refs/heads/main\n")
            (d / "config").write_text(self._config)
            (d / "objects" / "info" / "alternates").write_text(f"{self.objects}\n")
            (d / "info" / "exclude").write_bytes(self.excludes)
            (d / "info" / "attributes").write_text("* -export-ignore -export-subst\n")   # archive() copies as is
        return self._snaps

    def _git(self, *args: str, **kw) -> bytes:
        """git on the work tree `top` with the private git directory."""
        return git(self.top, f"--git-dir={self._store()}", f"--work-tree={self.top}", *args, abort=self.abort, **kw)

    def snapshot(self, log: Callable[[str], None] = lambda _: None, base: str = "") -> str:
        """A commit of the work tree as it is now, in this Repo's private store (kept while the Repo lives), with
        parent `base` (a snapshot; by default HEAD). Files git cannot read (an unreadable file, an empty nested
        repository) are told to `log` and keep their state in `base`. RuntimeError if git fails."""
        head = base or git(self.top, f"--git-dir={self.git_dir}", "rev-parse", "-q", "--verify", "HEAD^{commit}",
                           check=False, abort=self.abort).decode().strip()   # HEAD, or "" (none)
        with tempfile.TemporaryDirectory(dir=self._tmp.name) as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            if head:
                self._git("read-tree", head, env=env)
            rc, _, err = run_git([f"--git-dir={self._store()}", f"--work-tree={self.top}", "add", "-A",
                                  "--ignore-errors", "--", *self.pathspec()], self.top, env, self.abort)
            if rc not in (0, 1):   # 1: some files could not be added
                raise RuntimeError(f"git add -A in {self.top} failed: {err.decode(errors='replace').strip()[:2000]}")
            if rc:
                log("left out of the snapshot: " + err.decode(errors="replace").strip()[:2000])
            tree = self._git("write-tree", env=env).decode().strip()
            return self._git("commit-tree", tree, *(["-p", head] if head else []), "-m", "mini-swarm snapshot",
                             env=env).decode().strip()

    def diff(self, start: str, end: str) -> bytes:
        return self._git("diff", "--binary", start, end, "--", *self.pathspec())

    def archive(self, commit: str, path: Path) -> None:
        """The files of `commit` as a tar at `path`."""
        self._git("archive", "--format=tar", f"--output={path}", commit)

    def gitlinks(self, commit: str) -> list[str]:
        """The nested repositories and submodules (gitlinks) in `commit`: archive() writes them as empty directories."""
        out = self._git("ls-tree", "-r", "-z", "--full-tree", commit)
        return [e.split(b"\t", 1)[1].decode(errors="replace") for e in out.split(b"\0") if e.startswith(b"160000 ")]

    def new_gitlinks(self, start: str, end: str) -> list[str]:
        """The nested repositories (gitlinks: a directory with its own commits) `end` adds or changes: only their
        commit is in the diff, not the files in them."""
        out = self._git("diff-tree", "-r", "-z", "--no-renames", start, end, "--", *self.pathspec())
        fields = out.split(b"\0")
        return [fields[i + 1].decode(errors="replace") for i in range(0, len(fields) - 1, 2)
                if fields[i].split(b" ")[1:2] == [b"160000"]]


class Volume:
    """The checkout of a container run: a named volume of `executable` (docker, podman) filled from the start files
    in the directory `start` (tree.tar: the start snapshot; exclude: the ignore patterns), mounted by every agent
    container; diff() takes what the agents left there in a fresh container of `image`."""

    def __init__(self, executable: str, image: str, start: Path, mount_options: str = "",
                 abort: threading.Event | None = None):
        self.exe, self.image, self.start, self.abort = executable, image, start, abort
        self.ro = mount_opts("ro", mount_options)
        self.name, self.created = f"mswarm-{uuid.uuid4().hex[:12]}", False

    def create(self) -> None:
        self.created = True   # before: a client that times out may leave a volume (rm -f of none is harmless)
        p = subprocess.run([self.exe, "volume", "create", self.name], capture_output=True, timeout=120,
                           start_new_session=True)
        if p.returncode:
            raise RuntimeError(f"volume create failed: {p.stderr.decode(errors='replace').strip()[-2000:]}")
        self._run("fill", "sh", "-c", FILL_SCRIPT, f"{START}/tree.tar", MOUNT)

    def diff(self, pathspec: list[str]) -> tuple[bytes, bytes]:
        """`git diff --binary` from the start snapshot to the volume, paths from the top, and what git said of the files
        it left out (unreadable, invalid paths); RuntimeError if it fails."""
        return self._run("diff", "sh", "-c", DIFF_SCRIPT, "sh", MOUNT, START, *pathspec)

    def _run(self, what: str, *cmd: str) -> tuple[bytes, bytes]:
        """`cmd` in a fresh container of the image (not its entrypoint) with the volume and the start files: its stdout
        and stderr."""
        name, rc, err = f"{self.name}-{what}", -1, b""
        try:
            rc, out, err = run([self.exe, "run", "--rm", "--name", name, "--network", "none", "--memory", MEMORY,
                                "-v", f"{self.name}:{MOUNT}:nocopy", "-v", f"{self.start}:{START}{self.ro}",
                                "--entrypoint", "", self.image, *cmd], abort=self.abort)
        finally:
            if rc == -1:   # killed: its container may still run
                try:
                    subprocess.run([self.exe, "rm", "-f", name], capture_output=True, timeout=120,
                                   start_new_session=True)
                except (OSError, subprocess.SubprocessError):
                    pass
        if rc:
            raise RuntimeError(f"{what} container failed: {err.decode(errors='replace').strip()[-2000:]}")
        return out, err

    def remove(self) -> str:
        """Remove the volume (once), and first any container still using it (one whose `run -d` timed out or was
        killed, so no agent got it): "" or the error."""
        if not self.created:
            return ""
        self.created = False
        try:
            p = subprocess.run([self.exe, "ps", "-aq", "--filter", f"volume={self.name}"], capture_output=True,
                               timeout=120, start_new_session=True)
            if ids := p.stdout.decode(errors="replace").split():
                subprocess.run([self.exe, "rm", "-f", *ids], capture_output=True, timeout=120, start_new_session=True)
            p = subprocess.run([self.exe, "volume", "rm", "-f", self.name], capture_output=True, timeout=120,
                               start_new_session=True)
            if p.returncode:
                return p.stderr.decode(errors="replace").strip()[:2000] or f"exit {p.returncode}"
            return ""
        except (OSError, subprocess.SubprocessError) as e:
            return repr(e)[:2000]
