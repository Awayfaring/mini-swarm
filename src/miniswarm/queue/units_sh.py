"""The harness side of the work queue: the agents run units.sh (copied to <run>/queue/bin/units), the harness folds
and changes the same files here. `path` is the queue directory (<run>/queue/units): open.txt, claimed.txt, done.txt
and events.log, plain files under flock on <dir>/lock. fold and apply take the same lock with fcntl.flock (waiting at
most LOCK_TIMEOUT, then refusing: an agent can hold the lock forever), so the harness and the agents never interleave
a read-check-write and the harness never reads a move half done.

The agents can write everything under <run> (it is mounted into their containers), so the harness never runs their
copy of the CLI and never follows what they plant there: the queue directory and its files are opened through a
directory fd as regular files only, never through a symlink (open_file), a file is rewritten through a new temporary
file (write_file), and reads are bounded (MAX_READ bytes and MAX_LINES lines per fold).
"""
import contextlib
import errno
import fcntl
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "units.sh"
FILES = ("open.txt", "claimed.txt", "done.txt", "events.log")
MAX_WHY = 240   # characters, as units.sh cuts them
MAX_READ = 64 << 20   # bytes one fold reads from the queue's files; more is a damaged queue (ValueError)
MAX_LINES = 200_000   # and lines: millions of tiny ones would cost GBs of memory where the fold runs
LOCK_TIMEOUT = 60   # seconds to wait for the queue's lock (any agent can hold it, e.g. with a process that never ends)
_SAFE = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
_UID = re.compile(r"u[0-9]{1,9}")   # a unit id the harness reads (units.sh ignores longer ones too)


def open_file(name, flags=os.O_RDONLY, dir_fd=None):
    """os.open for a file of the queue, which anyone sharing it can replace with anything at any time: never
    through a symlink (O_NOFOLLOW), never waiting on a FIFO (O_NONBLOCK), and only a regular file (OSError otherwise;
    a FIFO or device found first is not opened at all). `name` is relative to `dir_fd` when given."""
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        if not flags & os.O_CREAT:
            raise
    else:
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file (the queue is damaged)", os.fspath(name))
    fd = os.open(name, flags | _SAFE, 0o644, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file (the queue is damaged)", os.fspath(name))
    except BaseException:
        os.close(fd)
        raise
    return fd


def lock(fd):
    """flock(LOCK_EX) on `fd`, waiting at most LOCK_TIMEOUT seconds (OSError ETIMEDOUT after that): whoever shares
    the queue can hold its lock forever, and the harness must not wait for it. A busy lock is waited for by a blocking
    flock on a dup of `fd` in a thread (so this caller queues as fairly as units.sh's flock); if that thread gets the
    lock after the caller gave up, it lets go of it at once."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    except BlockingIOError:
        pass
    dup, done, state, guard = os.dup(fd), threading.Event(), {"abandoned": False, "error": None}, threading.Lock()

    def wait_for_it():
        try:
            fcntl.flock(dup, fcntl.LOCK_EX)
        except OSError as e:
            state["error"] = e
        with guard:
            if state["abandoned"] and state["error"] is None:
                fcntl.flock(dup, fcntl.LOCK_UN)   # the caller gave up: let go at once
            os.close(dup)   # the lock stays with the open file `fd` shares
            done.set()

    threading.Thread(target=wait_for_it, daemon=True).start()
    if not done.wait(LOCK_TIMEOUT):
        with guard:
            if not done.is_set():
                state["abandoned"] = True
                raise OSError(errno.ETIMEDOUT, "the queue's lock is held for over %ds (by a process that does not "
                              "end?)" % LOCK_TIMEOUT)
    if state["error"] is not None:
        raise state["error"]


def open_dir(path):
    """A directory of the queue as an fd for open_file and write_file (never through a symlink)."""
    return os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _SAFE)


def read_fd(fd, limit=MAX_READ):
    """The bytes of a regular file, by pread (a file that shrinks meanwhile ends early); ValueError past `limit`
    bytes."""
    out, pos = [], 0
    while True:
        data = os.pread(fd, min(1 << 20, limit + 1 - pos), pos)
        if not data:
            return b"".join(out)
        out.append(data)
        pos += len(data)
        if pos > limit:
            raise ValueError("a queue file is over %d bytes (the queue is damaged)" % limit)


def read_file(name, dir_fd=None, limit=MAX_READ):
    fd = open_file(name, dir_fd=dir_fd)
    try:
        return read_fd(fd, limit)
    finally:
        os.close(fd)


def write_file(dir_fd, name, data):
    """Replace file `name` in directory `dir_fd` with `data`: written to a new file under a random name (O_EXCL, so
    nothing planted there is written through), then renamed over `name` (a symlink there is replaced, not
    followed)."""
    tmp = "%s.%s.tmp" % (name, os.urandom(8).hex())
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _SAFE, 0o644, dir_fd=dir_fd)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise


def counts(state):
    c = {"total": len(state), "open": 0, "claimed": 0, "done": 0}
    for u in state.values():
        c[u["status"]] += 1
    return c


def claims(state, agent):
    return [uid for uid, u in state.items() if u["status"] == "claimed" and u["owner"] == agent]


def uid_of(raw):
    """`u7`, `U7` and `7` all name u7."""
    raw = str(raw).strip().lower()
    return "u" + raw if raw.isdigit() else raw


def _state_word(u):
    if u["status"] == "claimed":
        return "claimed by %s" % u["owner"]
    if u["status"] == "done":
        return "done by %s" % u["done_by"]
    return "open"


def install(run_dir: Path) -> Path:
    """units.sh at <run>/bin/units and the empty queue <run>/units (its files, lock and seen/: agents only ever append
    to them), created by the harness in a directory without either (FileExistsError otherwise: nothing left over from
    another run is reused). Returns the queue directory."""
    cli = run_dir / "bin" / "units"
    q = run_dir / "units"
    for p in (run_dir / "bin", q):
        if os.path.lexists(p):
            raise FileExistsError("%s exists: the queue is installed in a new directory" % p)
    (run_dir / "bin").mkdir(parents=True)
    shutil.copyfile(SCRIPT, cli)
    cli.chmod(0o755)
    (q / "seen").mkdir(parents=True)
    for name in FILES + ("lock",):
        (q / name).touch()
    return q


def _lines(d, name, errors, budget):
    """The lines of file `name` in directory fd d, split at b"\n" only (str.splitlines also breaks at \f, \v,
    \x1c-\x1e, \x85, U+2028/9); `budget`: [bytes, lines] the fold may still read (ValueError past either)."""
    try:
        data = read_file(name, dir_fd=d, limit=budget[0])
    except FileNotFoundError:
        return []
    budget[0] -= len(data)
    budget[1] -= data.count(b"\n")
    if budget[1] < 0:
        raise ValueError("the queue's files are over %d lines (the queue is damaged)" % MAX_LINES)
    return [line.decode("utf-8", errors).split("\t") for line in data.split(b"\n") if line]


def _num(uid):
    """The number of unit id `uid` (u1 .. u999999999), or None: any other text an agent wrote in place of an id
    (non-ASCII digits such as "u²", thousands of digits) is skipped, as units.sh skips it."""
    return int(uid[1:]) if _UID.fullmatch(uid) else None


def fold(path):
    """The queue: {id: unit} in id order. unit: id, title, note, by, status (open | claimed | done), owner (claimed),
    outcome and done_by (done); a done unit's note reads "" (done.txt keeps none). Read under the queue's lock (at most
    LOCK_TIMEOUT, then OSError), so a move is never seen half done; a unit found in two files (a writer killed between
    the two writes of a move) counts as in the later of open, claimed, done.
    Bytes that are not UTF-8 read as U+FFFD; apply reads them with surrogateescape to write them back."""
    q = Path(path)
    if not os.path.lexists(q):
        return {}
    with _locked(q) as d:   # a move (claim, release) between two of the reads would hide or double a unit
        return _fold_files(d, "replace")


def _fold_files(d, errors):
    """fold of the plain files in the queue directory open as fd d."""
    by, budget = {}, [MAX_READ, MAX_LINES]
    for f in _lines(d, "events.log", errors, budget):
        if len(f) >= 4 and f[2] == "add":
            by.setdefault(f[3], f[1])
    units = {}
    for name in ("open.txt", "claimed.txt", "done.txt"):
        for f in _lines(d, name, errors, budget):
            n = _num(f[0])
            if n is None:
                continue
            f += [""] * (4 - len(f))
            u = {"id": f[0], "title": "", "note": "", "by": by.get(f[0], "?"), "status": "open", "owner": None,
                 "outcome": None, "done_by": None}
            if name == "open.txt":
                u.update(title=f[1], note=f[2])
            elif name == "claimed.txt":
                u.update(status="claimed", owner=f[1], title=f[2], note=f[3])
            else:
                u.update(status="done", done_by=f[1], title=f[2], outcome=f[3])
            units[n] = u
    return {u["id"]: u for _, u in sorted(units.items())}


def _clean(text):
    return " ".join(str(text or "").split())


def _put(d, name, line):
    """Append one line to file `name` in directory fd d (caller holds the lock), first ending a torn last line, as
    units.sh does. The file is rewritten through a new one (write_file), not opened for writing: under rootful docker
    the agents' units.sh replaces files as root, and the harness may read them but not write them in place."""
    try:
        old = read_file(name, dir_fd=d)
    except FileNotFoundError:
        old = b""
    if old and not old.endswith(b"\n"):
        old += b"\n"
    write_file(d, name, old + (line + "\n").encode("utf-8", "surrogateescape"))


def _drop(d, name, uid):
    """Remove unit uid's line from file `name` in directory fd d, as units.sh's grep -v: in bytes, split at b"\n"
    only, other lines kept as is."""
    head = uid.encode() + b"\t"
    keep = [line + b"\n" for line in read_file(name, dir_fd=d).split(b"\n") if line and not line.startswith(head)]
    write_file(d, name, b"".join(keep))


def apply(path, by, op, **fields):
    """One queue operation under the lock: (ok, text) with units.sh's messages; ok False means refused (exit 1). The
    harness uses one, op release: id, why; by="harness" may release any unit."""
    ok, text = _apply(path, by, op, **fields)
    return ok, text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


@contextlib.contextmanager
def _locked(q):
    """The queue directory q open as a directory fd, under the lock units.sh takes (waiting at most LOCK_TIMEOUT: an
    agent can hold the lock forever)."""
    dfd = open_dir(q)
    try:
        fd = open_file("lock", os.O_RDONLY | os.O_CREAT, dir_fd=dfd)   # flock needs no write access
        try:
            lock(fd)
            try:
                yield dfd
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    finally:
        os.close(dfd)


def _apply(path, by, op, **fields):
    if op != "release":
        raise ValueError("unknown op %r" % op)
    o, c, _, e = FILES
    with _locked(Path(path)) as dfd:
        state = _fold_files(dfd, "surrogateescape")   # titles and notes are written back byte for byte
        uid = uid_of(fields["id"]) if fields.get("id") is not None else None
        if uid is None:
            return False, "release needs a unit id"
        if uid not in state:
            return False, "no unit %s (units ls --all)" % uid
        u = state[uid]
        if u["status"] != "claimed" or (u["owner"] != by and by != "harness"):
            return False, "%s is %s, not claimed by you" % (uid, _state_word(u))
        _put(dfd, o, "\t".join((uid, u["title"], u["note"])))
        _drop(dfd, c, uid)
        _put(dfd, e, "\t".join((str(int(time.time())), by, "release", uid, _clean(fields.get("why"))[:MAX_WHY])))
        return True, "released %s" % uid
