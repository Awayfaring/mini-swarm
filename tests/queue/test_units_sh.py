"""The work queue: queue/units.sh as agents run it (the host sh here; dash and mawk in a task image when podman has
one), its recorded outputs on a scripted scenario, and the harness side queue/units_sh.py (fold/apply over the same
files and lock)."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from miniswarm.queue import units_sh as us
from tests.helpers import TEST_IMAGES, need_image, podman

SH = us.SCRIPT
GOLDEN = Path(__file__).parents[1] / "data" / "units_scenario.json"   # SCENARIO's outputs and state
TRAILER = "(%d new: units ls --new)"


def _env(agent, max_claims, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNITS_")}
    env |= {"AGENT_ID": agent} | (extra or {})
    if max_claims is not None:
        env["UNITS_MAX_CLAIMS"] = str(max_claims)
    return env


def sh(q, agent, *args, stdin=None, max_claims=None, env=None):
    """units.sh run with the host sh: (exit code, stdout, stderr)."""
    r = subprocess.run(["sh", str(SH), *args], env=_env(agent, max_claims, {"UNITS_DIR": str(q), **(env or {})}),
                       capture_output=True, text=True, input=stdin)
    return r.returncode, r.stdout, r.stderr


def out(r):
    """(code, stdout without the trailer)."""
    text = r[1].rstrip("\n")
    lines = text.splitlines()
    if lines and lines[-1].startswith("(") and lines[-1].endswith(" new: units ls --new)"):
        text = "\n".join(lines[:-1])
    return r[0], text


# --- command semantics ------------------------------------------------------------------------------

def test_add_merges_equal_titles_and_add_f(tmp_path):
    q = tmp_path / "units"
    assert out(sh(q, "a0", "add", "numpy/lib/npyio.py", "loadtxt paths")) == (0, "added u1 numpy/lib/npyio.py")
    assert out(sh(q, "a0", "add", "  NumPy/lib/npyio.py ")) == (0, "exists u1 (open) numpy/lib/npyio.py")
    (tmp_path / "list.txt").write_text("numpy/fft\n\nnumpy/ma/core.py\nnumpy/lib/npyio.py\nnumpy/FFT\n")
    assert out(sh(q, "a1", "add", "-f", str(tmp_path / "list.txt"))) == (0, "added 2 (u2-u3), existing 2 (u1 u2)")
    assert out(sh(q, "a1", "add", "-f", "-", stdin="numpy/linalg")) == (0, "added 1 (u4)")
    state = us.fold(q)
    assert [u["title"] for u in state.values()] == ["numpy/lib/npyio.py", "numpy/fft", "numpy/ma/core.py",
                                                     "numpy/linalg"]
    assert state["u1"]["note"] == "loadtxt paths" and state["u4"]["by"] == "a1"
    code, _, err = sh(q, "a0", "add", "x" * 200)
    assert code == 0 and "title cut to 160" in err and len(us.fold(q)["u5"]["title"]) == 160
    assert sh(q, "a0", "add")[0] == 2 and sh(q, "a0", "frobnicate")[0] == 2 and sh(q, "a0", "ls", "x")[0] == 2
    assert sh(q, "", "ls")[0] == 2   # no AGENT_ID
    assert sh(q, "a0")[0] == 2 and sh(q, "a0", "--help")[0] == 0   # the text: SCENARIO's help step
    code, _, err = sh(q, "a0", "add", "a\tb\nc", "tab\there")   # tabs and newlines cannot break a line
    assert code == 0 and us.fold(q)["u6"]["title"] == "a b c" and us.fold(q)["u6"]["note"] == "tab here"


def test_claim_oldest_by_id_and_the_claim_cap(tmp_path):
    q = tmp_path / "units"
    for t in ("m1", "m2", "m3", "m4"):
        sh(q, "a0", "add", t)
    assert out(sh(q, "a1", "claim")) == (0, "claimed u1 m1")
    assert out(sh(q, "a2", "claim", "u1")) == (1, "u1 is claimed by a1")
    assert out(sh(q, "a2", "claim", "3")) == (0, "claimed u3 m3")   # bare number accepted
    assert out(sh(q, "a1", "claim", "U1")) == (0, "you already hold u1 m1")
    assert out(sh(q, "a1", "claim")) == (0, "claimed u2 m2")
    assert out(sh(q, "a1", "claim")) == (1, "you hold 2 claims (u1 u2): finish or release one first")
    assert out(sh(q, "a1", "claim", max_claims=3)) == (0, "claimed u4 m4")
    assert out(sh(q, "a5", "claim")) == (1, "no open unit; add one")
    assert out(sh(q, "a5", "claim", "u9")) == (1, "no unit u9 (units ls --all)")
    assert out(sh(q, "a5", "claim", "u01")) == (1, "no unit u01 (units ls --all)")
    sh(q, "a2", "release", "u3")
    sh(q, "a1", "release", "u1")
    assert out(sh(q, "a6", "claim")) == (0, "claimed u1 m1")   # released units return in id order


def test_done_and_release_only_by_the_owner(tmp_path):
    q = tmp_path / "units"
    sh(q, "a0", "add", "m1", "the note")
    sh(q, "a0", "add", "m2")
    sh(q, "a1", "claim", "u1")
    assert out(sh(q, "a2", "done", "u1", "stole it")) == (1, "u1 is claimed by a1, not you")
    assert out(sh(q, "a2", "release", "u1")) == (1, "u1 is claimed by a1, not claimed by you")
    assert out(sh(q, "a1", "release", "u1", "too big")) == (0, "released u1")
    assert us.fold(q)["u1"]["note"] == "the note"   # the note survives the round trip through claimed.txt
    assert out(sh(q, "a2", "claim", "u1")) == (0, "claimed u1 m1")
    assert out(sh(q, "a2", "done", "u1", "fixed loadtxt usecols<0; test_io green")) == (0, "done u1")
    assert out(sh(q, "a1", "claim", "u1")) == (1, "u1 is done (a2): fixed loadtxt usecols<0; test_io green")
    assert out(sh(q, "a3", "done", "u2", "skipped: generated code")) == (0, "done u2")   # an open unit
    assert sh(q, "a3", "done", "u2", "again")[0] == 1
    assert sh(q, "a3", "done", "u2")[0] == 2 and sh(q, "a3", "done", "u2", "  ")[0] == 2   # no outcome
    assert out(sh(q, "a3", "release", "u2")) == (1, "u2 is done by a3, not claimed by you")
    assert (q / "open.txt").read_text() == "" and (q / "claimed.txt").read_text() == ""
    assert (q / "done.txt").read_text().splitlines() == [
        "u1\ta2\tm1\tfixed loadtxt usecols<0; test_io green", "u2\ta3\tm2\tskipped: generated code"]


def test_ls_and_ls_all_lines(tmp_path):
    q = tmp_path / "units"
    for t in ("numpy/fft", "numpy/ma/core.py", "numpy/linalg"):
        sh(q, "a2", "add", t)
    sh(q, "a0", "claim", "u2")
    sh(q, "a1", "claim", "u3")
    sh(q, "a1", "done", "u3", "nothing found: NaN lens")
    code, text = out(sh(q, "a0", "ls"))
    assert code == 0 and text.splitlines() == ["open 1  claimed 1  done 1  yours: u2", "u1  numpy/fft  (added by a2)"]
    assert out(sh(q, "a9", "ls"))[1].splitlines()[0] == "open 1  claimed 1  done 1  yours: none"
    assert out(sh(q, "a0", "ls", "--all"))[1].splitlines() == [
        "units 3: open 1, claimed 1, done 1",
        "a0 holds u2, done 0",
        "a1 holds nothing, done 1",
        "u3  [done by a1] numpy/linalg -> nothing found: NaN lens",
        "u2  [claimed by a0] numpy/ma/core.py",
        "u1  [open] numpy/fft"]
    sh(q, "a2", "add", "-f", "-", stdin="\n".join(f"m{i}" for i in range(40)))
    lines = out(sh(q, "a0", "ls"))[1].splitlines()
    assert len(lines) == 1 + 30 + 1 and lines[-1] == "... 11 more open (not listed; units claim with no id takes the oldest)"
    assert len(out(sh(q, "a0", "ls", "--all"))[1].splitlines()) == 1 + 2 + 20


def test_ls_new_shows_others_events_once_per_agent(tmp_path):
    q = tmp_path / "units"
    sh(q, "a3", "add", "numpy/random/_generator.pyx")
    sh(q, "a0", "add", "mine")                # own events are left out
    sh(q, "a5", "claim", "u1")
    us.apply(q, "harness", "release", id="u1", why="a5 finished (submitted)")
    sh(q, "a4", "claim", "u1")
    sh(q, "a4", "done", "u1", "fixed integers(); test_generator green")
    assert out(sh(q, "a0", "ls", "--new"))[1].splitlines() == [
        "5 new since your last look:",
        "+ u1 [a3] numpy/random/_generator.pyx",
        "~ u1 claimed by a5",
        "- u1 released by harness (a5 finished (submitted))",
        "~ u1 claimed by a4",
        "= u1 [a4] done: fixed integers(); test_generator green"]
    assert out(sh(q, "a0", "ls", "--new"))[1] == "nothing new"
    assert out(sh(q, "a3", "ls", "--new"))[1].startswith("5 new")   # a3's mark is its own
    sh(q, "a3", "add", "later")
    assert out(sh(q, "a0", "ls", "--new"))[1].splitlines() == ["1 new since your last look:", "+ u3 [a3] later"]
    (q / "seen" / "a0").write_text("999\n")   # events.log rewritten by hand: start over
    assert out(sh(q, "a0", "ls", "--new"))[1].startswith("6 new")


def test_new_trailer_after_writes(tmp_path):
    q = tmp_path / "units"
    sh(q, "a1", "add", "m1")
    sh(q, "a1", "add", "m2")
    assert sh(q, "a0", "claim")[1] == "claimed u1 m1\n" + TRAILER % 2 + "\n"
    assert sh(q, "a1", "claim")[1] == "claimed u2 m2\n" + TRAILER % 1 + "\n"   # a0's claim
    sh(q, "a0", "ls", "--new")
    assert sh(q, "a0", "done", "u1", "ok")[1] == "done u1\n"   # nothing new: no trailer
    sh(q, "a1", "done", "u2", "ok")
    assert sh(q, "a0", "add", "m3")[1] == "added u3 m3\n" + TRAILER % 1 + "\n"
    assert sh(q, "a0", "ls")[1].splitlines()[-1] == "u3  m3  (added by a0)"   # ls has none


def test_append_after_a_torn_line_starts_a_new_line(tmp_path):
    q = tmp_path / "units"
    sh(q, "a0", "add", "m1")
    with open(q / "open.txt", "a") as f:
        f.write("u2\ttorn")
    assert out(sh(q, "a0", "claim", "u1")) == (0, "claimed u1 m1")
    assert out(sh(q, "a0", "add", "m3")) == (0, "added u3 m3")
    assert (q / "open.txt").read_text() == "u2\ttorn\nu3\tm3\t\n"
    assert out(sh(q, "a1", "claim", "u1")) == (1, "u1 is claimed by a0")
    assert us.claims(us.fold(q), "a0") == ["u1"]


def test_a_failed_append_removes_nothing(tmp_path):
    """The destination file cannot be written (as on a full disk): exit 2 and the unit stays where it was."""
    q = tmp_path / "units"
    sh(q, "a0", "add", "m1")
    sh(q, "a0", "add", "m2")
    before = {n: (q / n).read_bytes() for n in ("open.txt", "events.log")}
    (q / "claimed.txt").chmod(0o444)
    if os.access(q / "claimed.txt", os.W_OK):
        pytest.skip("running as root: a read-only file is still writable")
    code, text, err = sh(q, "a1", "claim")
    assert (code, text) == (2, "") and f"units: cannot write {q}/claimed.txt (disk full?)" in err
    assert {n: (q / n).read_bytes() for n in before} == before and (q / "claimed.txt").read_bytes() == b""
    (q / "done.txt").chmod(0o444)
    assert sh(q, "a1", "done", "u1", "skipped: x")[0] == 2
    assert {n: (q / n).read_bytes() for n in before} == before


def test_a_failed_copy_leaves_the_source_whole(tmp_path):
    """grep -v fails half-way through the copy (exit 2, as on a full disk): no mv, no tmp file, exit 2."""
    q = tmp_path / "units"
    for i in range(1, 4):
        sh(q, "a0", "add", f"m{i}")
    open_before = (q / "open.txt").read_bytes()
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "grep").write_text('#!/bin/sh\nhead -c 5 "$3"; echo "grep: write error" >&2; exit 2\n')
    (fake / "grep").chmod(0o755)
    code, text, err = sh(q, "a1", "claim", env={"PATH": f"{fake}:{os.environ['PATH']}"})
    assert (code, text) == (2, "") and f"units: cannot write {q}/open.txt (disk full?)" in err
    assert (q / "open.txt").read_bytes() == open_before and not list(q.glob("*.tmp*"))
    assert us.counts(us.fold(q)) == {"total": 3, "open": 2, "claimed": 1, "done": 0}   # claimed.txt wins


# --- the harness side (units_sh.py) -------------------------------------------------------------------

def test_fold_reads_the_files_and_skips_bad_lines(tmp_path):
    q = tmp_path / "units"
    assert us.fold(q) == {} and us.fold(tmp_path / "missing") == {}
    q.mkdir()
    (q / "open.txt").write_text("u2\tm2\tnote two\nnot a unit\nu10\tm10\t\n")
    (q / "claimed.txt").write_text("u1\ta3\tm1\t\n")
    (q / "done.txt").write_text("u3\ta4\tm3\tfixed\nu10\ta5\tm10\tdone too\n")   # u10 half-moved: done wins
    (q / "events.log").write_text("1\ta0\tadd\tu1\tm1\n1\ta1\tadd\tu2\tm2\n")
    state = us.fold(q)
    assert list(state) == ["u1", "u2", "u3", "u10"]
    assert state["u1"] == {"id": "u1", "title": "m1", "note": "", "by": "a0", "status": "claimed", "owner": "a3",
                           "outcome": None, "done_by": None}
    assert state["u2"]["note"] == "note two" and state["u2"]["by"] == "a1" and state["u3"]["by"] == "?"
    assert (state["u10"]["status"], state["u10"]["done_by"], state["u10"]["outcome"]) == ("done", "a5", "done too")
    assert us.claims(state, "a3") == ["u1"]
    assert out(sh(q, "a9", "add", "m11")) == (0, "added u11 m11")   # next id after the highest


@pytest.mark.skipif(not shutil.which("flock") or not shutil.which("setsid"), reason="needs flock and setsid")
def test_m9_a_lock_an_agent_never_lets_go_of_costs_the_harness_a_bounded_wait(tmp_path, monkeypatch):
    """M9: an agent's process that holds the queue's lock and never ends (setsid survives the command's timeout)
    made the harness's release wait forever; it now waits LOCK_TIMEOUT, then refuses (logged as queue_error)."""
    import time
    q = tmp_path / "units"
    sh(q, "a1", "add", "x")
    sh(q, "a1", "claim", "u1")
    holder = subprocess.Popen(["setsid", "flock", str(q / "lock"), "sleep", "30"])
    try:
        time.sleep(0.5)
        monkeypatch.setattr(us, "LOCK_TIMEOUT", 1)
        t0 = time.monotonic()
        with pytest.raises(OSError, match="lock is held"):
            us.apply(q, "harness", "release", id="u1", why="a1 finished")
        assert time.monotonic() - t0 < 3
    finally:
        os.killpg(holder.pid, 9)   # flock and its sleep, which holds the lock too
        holder.wait()
    assert us.apply(q, "harness", "release", id="u1", why="a1 finished") == (True, "released u1")


def test_m17_the_harness_writes_queue_files_it_cannot_write_in_place(tmp_path):
    """M17: under rootful docker, units.sh's mv leaves open.txt owned by root (0644): the harness may read it but
    not open it for writing. It rewrites the file through a new one in its own directory instead."""
    q = tmp_path / "units"
    sh(q, "a1", "add", "x")
    sh(q, "a1", "add", "y")
    sh(q, "a1", "claim", "u1")
    for name in ("open.txt", "claimed.txt", "events.log", "lock"):
        (q / name).chmod(0o444)
    assert us.apply(q, "harness", "release", id="u1", why="a1 finished") == (True, "released u1")
    assert (q / "open.txt").read_text() == "u2\ty\t\nu1\tx\t\n" and (q / "claimed.txt").read_text() == ""
    assert (q / "events.log").read_text().splitlines()[-1].endswith("\tharness\trelease\tu1\ta1 finished")


BREAKS = ["\f", "\v", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\u2028", "\u2029", "\r"]


def test_harness_release_keeps_other_lines_byte_identical(tmp_path):
    """Lines holding str.splitlines breaks and bytes that are not UTF-8 (written by hand or an older
    script): the harness's release removes only its unit's line and writes the title back unchanged."""
    q = tmp_path / "units"
    q.mkdir()
    other = [f"u{i}\tagent{i}\tt{i}{b}u99\tforged\t".encode() for i, b in enumerate(BREAKS, start=2)]
    other.append(b"u20\ta1\tcaf\xc3\tnote \xff")
    (q / "claimed.txt").write_bytes(b"u1\ta1\tbad \xc3 title\tn\xe9\n" + b"\n".join(other) + b"\n")
    (q / "open.txt").write_bytes(b"")
    assert us.apply(q, "harness", "release", id="u1", why="done") == (True, "released u1")
    assert (q / "claimed.txt").read_bytes() == b"\n".join(other) + b"\n"
    assert (q / "open.txt").read_bytes() == b"u1\tbad \xc3 title\tn\xe9\n"   # not U+FFFD
    state = us.fold(q)
    assert "u99" not in state and len(state) == len(other) + 1
    assert state["u1"]["title"] == "bad � title"   # what readers see; the file keeps the byte
    assert us.apply(q, "harness", "release", id="u20")[1] == "released u20"
    assert (q / "open.txt").read_bytes().endswith(b"u20\tcaf\xc3\tnote \xff\n")
    r = subprocess.run(["sh", str(SH), "add", b"caf\xc3"], env=_env("a0", None, {"UNITS_DIR": str(q)}),
                       capture_output=True)
    assert r.returncode == 0 and r.stdout.startswith(b"exists u20 (open) caf\xc3\n")   # still merges


def test_clean_collapses_every_line_break_python_splits_at(tmp_path):
    q = tmp_path / "units"
    title = "x" + "".join(b + f"y{i}" for i, b in enumerate(BREAKS)) + " \t"
    assert out(sh(q, "a0", "add", title, "n\fm o")) == (0, "added u1 " + " ".join(title.split()))
    assert (q / "open.txt").read_text() == "u1\t%s\tn m o\n" % " ".join(title.split())


def test_install_creates_the_queue_and_an_executable_script(tmp_path):
    q = us.install(tmp_path)
    assert q == tmp_path / "units"
    assert all((q / n).exists() for n in ("open.txt", "claimed.txt", "done.txt", "events.log", "lock", "seen"))
    cli = tmp_path / "bin" / "units"
    assert os.access(cli, os.X_OK) and cli.read_text() == SH.read_text()
    r = subprocess.run([str(cli), "add", "m1"], env=_env("a0", None), capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (0, "added u1 m1\n")   # finds ../units beside bin/ by default


# --- a recorded scenario ---------------------------------------------------------------------------

# (agent, args, stdin, max_claims): every command, refusal and usage error the prompt describes.
SCENARIO = [
    ("a0", ["add", "numpy/lib/npyio.py", "loadtxt paths"], None, None),
    ("a0", ["add", "  NumPy/lib/npyio.py "], None, None),
    ("a1", ["add", "-f", "-"], "numpy/fft\n\nnumpy/ma/core.py\nnumpy/lib/npyio.py\nnumpy/FFT\n", None),
    ("a1", ["add", "src/it's \"quoted\" $HOME `x` \\n", "a note; with * and ?"], None, None),
    ("a0", ["add", "x" * 200], None, None),
    ("a2", ["claim"], None, None),
    ("a3", ["claim", "u1"], None, None),
    ("a3", ["claim", "3"], None, None),
    ("a2", ["claim", "U1"], None, None),
    ("a2", ["claim"], None, None),
    ("a2", ["claim"], None, None),
    ("a2", ["claim"], None, 3),
    ("a3", ["done", "u1", "stole it"], None, None),
    ("a3", ["release", "u1"], None, None),
    ("a2", ["release", "u1", "too big"], None, None),
    ("a0", ["ls"], None, None),
    ("a3", ["done", "u3", "fixed x:parse(); test_x green"], None, None),
    ("a4", ["claim", "u3"], None, None),
    ("a4", ["done", "u1", "skipped: generated code"], None, None),
    ("a4", ["done", "u1", "again"], None, None),
    ("a4", ["claim", "u9"], None, None),
    ("a4", ["release", "u3"], None, None),
    ("a0", ["ls", "--new"], None, None),
    ("a0", ["ls", "--new"], None, None),
    ("a1", ["ls", "--all"], None, None),
    ("a1", ["ls", "--new"], None, None),
    ("a5", ["claim"], None, 9),
    ("a5", ["claim"], None, 9),
    ("a5", ["claim"], None, 9),
    ("a5", ["done", "u2", "x" * 300], None, 9),
    ("a0", ["ls"], None, None),
    ("a0", ["ls", "--all"], None, None),
    ("a0", ["add"], None, None),
    ("a0", ["add", ""], None, None),
    ("a0", ["frobnicate"], None, None),
    ("a0", ["ls", "--bogus"], None, None),
    ("a0", ["claim", "u1", "u2"], None, None),
    ("a0", ["done", "u1"], None, None),
    ("a0", ["release"], None, None),
    ("a0", ["help"], None, None),
    ("a1", ["add", "brk\fa\vb\x1cc\x1fd\x85e\u2028f\u2029g", "plain note"], None, None),
    ("a1", ["add", "BRK a b c d e f g"], None, None),
    ("a2", ["add", "é" * 170, "naïve → café"], None, None),
    ("a2", ["add", "x" * 159 + "é"], None, None),
    ("a2", ["add", "y" * 159 + "éé"], None, None),
    ("a2", ["add", "-f", "-"], "z" * 159 + "—\n" + "w" * 160 + "→\n", None),
    ("a2", ["done", "u7", "skipped: " + "fixed parse — ok → " * 12], None, None),
    ("a2", ["done", "u8", "skipped: " + "— → é " * 50], None, None),
    ("a2", ["ls", "--all"], None, None),
]


def _recorded():
    """SCENARIO's (exit code, stdout, stderr) per step and the queue's state after it, as recorded in GOLDEN."""
    data = json.loads(GOLDEN.read_text())
    return [tuple(step) for step in data["steps"]], data["state"]


@pytest.mark.parametrize("env", [{}, {"POSIXLY_CORRECT": "1"}], ids=["default", "posix"])
def test_the_scenario_gives_the_recorded_output(tmp_path, env):
    """Same inputs, same exit codes, stdout and stderr, and the same queue state as recorded."""
    want, want_state = _recorded()
    q = tmp_path / "sh"
    got = [sh(q, a, *args, stdin=stdin, max_claims=m, env=env) for a, args, stdin, m in SCENARIO]
    for step, w, g in zip(SCENARIO, want, got):
        assert g == w, step
    assert us.fold(q) == want_state


def test_harness_release_gives_the_agents_messages(tmp_path):
    q = tmp_path / "units"
    for t in ("m1", "m2"):
        sh(q, "a0", "add", t)
    sh(q, "a1", "claim", "u2")
    ops = [("harness", dict(id="u2", why="a1 finished"), (True, "released u2")),
           ("a2", dict(id="u2"), (False, "u2 is open, not claimed by you")),
           ("a2", dict(id="u7"), (False, "no unit u7 (units ls --all)")),
           ("a2", dict(id=None), (False, "release needs a unit id"))]
    for by, kw, want in ops:
        assert us.apply(q, by, "release", **kw) == want, (by, kw)
    assert [u["status"] for u in us.fold(q).values()] == ["open", "open"]


@podman
def test_the_scenario_in_a_task_image_without_python(tmp_path):
    """The same scenario inside a task image (dash, mawk 1.3.4, no python3) gives the recorded output."""
    image = TEST_IMAGES[0]
    need_image(image)
    want, want_state = _recorded()
    w = tmp_path / "w"
    (w / "units").mkdir(parents=True)
    shutil.copy(SH, w / "units.sh")
    lines = ["command -v python3 && echo HAS_PYTHON3", "cd /w"]
    for i, (a, args, stdin, m) in enumerate(SCENARIO):
        if stdin is not None:
            (w / f"in{i}").write_text(stdin)
        env = f"AGENT_ID={a} UNITS_DIR=/w/units" + (f" UNITS_MAX_CLAIMS={m}" if m else "")
        redirect = f" < /w/in{i}" if stdin is not None else " < /dev/null"
        lines.append(f"env {env} sh /w/units.sh {' '.join(shlex.quote(x) for x in args)}{redirect}"
                     f" > /w/out{i} 2> /w/err{i}; echo $? > /w/rc{i}")
    (w / "run.sh").write_text("\n".join(lines) + "\n")
    r = subprocess.run(["podman", "run", "--rm", "--network", "none", "-v", f"{w}:/w", image, "sh", "/w/run.sh"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "HAS_PYTHON3" not in r.stdout, r.stderr
    for i, step in enumerate(SCENARIO):
        got = (int((w / f"rc{i}").read_text()), (w / f"out{i}").read_text(), (w / f"err{i}").read_text())
        assert got == want[i], step
    assert us.fold(w / "units") == want_state
