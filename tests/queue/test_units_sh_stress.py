"""Concurrency stress of the work queue: queue/units.sh run by many agents at once,
on the host sh and (MINISWARM_PODMAN_TESTS=1) inside images without python3, next to the harness
side queue/units_sh.py taking the same lock.

Each agent is a small POSIX sh worker (WORKER below) that logs one line per command; the checks replay
events.log (every write is one event, appended under the lock, so its order is the order of the writes)
and read the three state files.

    python -m pytest -q tests/queue/test_units_sh_stress.py
    MINISWARM_PODMAN_TESTS=1 python -m pytest -q tests/queue/test_units_sh_stress.py
"""
from __future__ import annotations

import collections
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from miniswarm.queue import units_sh as us
from tests.helpers import TEST_IMAGES, need_image, podman

# One stress agent. Logs `op <TAB> exit <TAB> id-or-title <TAB> first output line` per command.
#   adder AGENT FILE         units add each line of FILE
#   claimer AGENT MAXREL     claim until nothing is open and nothing held; done or (at most MAXREL
#                            times) release the oldest held unit; now and then a claim over the cap
#   fighter AGENT ID ROUNDS  claim ID by name and release it, ROUNDS times
WORKER = r"""
U=${UNITS:?}
mode=$1 me=$2 arg=$3
AGENT_ID=$me
export AGENT_ID
first() { printf '%s\n' "$1" | head -n 1; }
case $mode in
adder)
    while IFS= read -r t; do
        r=$(sh "$U" add "$t" 2>/dev/null); c=$?
        printf 'add\t%s\t%s\t%s\n' "$c" "$t" "$(first "$r")"
    done <"$arg"
    ;;
claimer)
    rel=0 held= n=0
    while :; do
        r=$(sh "$U" claim 2>&1); c=$?
        f=$(first "$r")
        printf 'claim\t%s\t-\t%s\n' "$c" "$f"
        case $f in
            "claimed u"*) id=${f#claimed }; held="$held ${id%% *}" ;;
            "no open unit"*) [ -n "$held" ] || break ;;
        esac
        set -- $held
        if [ $# -ge 2 ] && [ $((n % 4)) = 1 ]; then
            r=$(sh "$U" claim 2>&1); c=$?
            f=$(first "$r")
            printf 'claim3\t%s\t-\t%s\n' "$c" "$f"
            case $f in "claimed u"*) id=${f#claimed }; held="$held ${id%% *}"; set -- $held ;; esac
        fi
        if [ $# -ge 2 ] || { [ $# -ge 1 ] && [ "$c" != 0 ]; }; then
            id=$1; shift; held="$*"; n=$((n + 1))
            if [ $rel -lt "$arg" ] && [ $((n % 3)) = 0 ]; then
                r=$(sh "$U" release "$id" "race $me" 2>&1); c=$?; rel=$((rel + 1)); op=release
            else
                r=$(sh "$U" done "$id" "ok $me" 2>&1); c=$?; op=done
            fi
            printf '%s\t%s\t%s\t%s\n' "$op" "$c" "$id" "$(first "$r")"
        fi
    done
    ;;
fighter)
    i=0
    while [ $i -lt "$4" ]; do
        i=$((i + 1))
        r=$(sh "$U" claim "$arg" 2>&1); c=$?
        printf 'claim\t%s\t%s\t%s\n' "$c" "$arg" "$(first "$r")"
        if [ $c = 0 ]; then
            r=$(sh "$U" release "$arg" "fight $me" 2>&1); c=$?
            printf 'release\t%s\t%s\t%s\n' "$c" "$arg" "$(first "$r")"
        fi
    done
    ;;
esac
"""

# KILLER AGENT N: N units commands in the background, each killed with SIGKILL after 0-29 ms.
KILLER = r"""
AGENT_ID=$1 UNITS_MAX_CLAIMS=2
export AGENT_ID UNITS_MAX_CLAIMS
n=$2 i=0
while [ $i -lt "$n" ]; do
    i=$((i + 1))
    case $((i % 6)) in
        0|1) set -- claim ;;
        2) set -- done "u$((i % 150 + 1))" "ok $i" ;;
        3) set -- release "u$((i % 150 + 1))" "why $i" ;;
        4) set -- add "killer unit $((i % 30))" "note $i" ;;
        5) set -- ls --new ;;
    esac
    sh "$UNITS" "$@" >/dev/null 2>&1 &
    pid=$!
    sleep "0.0$(( (i * 7) % 30 / 10 ))$(( (i * 3) % 10 ))"
    kill -9 $pid 2>/dev/null
    wait $pid 2>/dev/null
done
"""


# --- helpers ------------------------------------------------------------------------------------------

def setup(tmp_path, titles=()):
    """A run dir with bin/units, the queue units/ and the worker scripts; seeded with `titles`."""
    q = us.install(tmp_path)
    (tmp_path / "worker.sh").write_text(WORKER)
    (tmp_path / "killer.sh").write_text(KILLER)
    if titles:
        assert units(tmp_path, "seed", "add", "-f", "-", stdin="\n".join(titles).encode())[0] == 0
    return q


def _env(run, agent=None, max_claims=2):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNITS")}
    env |= {"UNITS": str(run / "bin" / "units"), "UNITS_DIR": str(run / "units"),
            "UNITS_MAX_CLAIMS": str(max_claims)}
    if agent:
        env["AGENT_ID"] = agent
    return env


def units(run, agent, *args, stdin=None):
    r = subprocess.run(["sh", str(run / "bin" / "units"), *args], env=_env(run, agent), input=stdin,
                       capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def run_host(run, specs, max_claims=2):
    """Start every worker (name, args) at once with the host sh; their logs by name."""
    procs = {name: subprocess.Popen(["sh", str(run / "worker.sh"), *args], env=_env(run, None, max_claims),
                                    stdout=subprocess.PIPE, text=True, errors="replace") for name, args in specs}
    return {name: p.communicate(timeout=120)[0] for name, p in procs.items()}


def start_pod(run, specs, image, max_claims=2):
    """The same workers inside one container (run dir mounted at /w); logs land in <run>/out/."""
    (run / "out").mkdir(exist_ok=True)
    lines = [f"export UNITS=/w/bin/units UNITS_DIR=/w/units UNITS_MAX_CLAIMS={max_claims}",
             "command -v python3 && echo HAS_PYTHON3"]
    for name, args in specs:
        argv = " ".join(shlex.quote(str(a).replace(str(run), "/w")) for a in args)
        lines.append(f"sh /w/worker.sh {argv} >/w/out/{name}.log 2>&1 &")
    lines.append("wait")
    (run / "run.sh").write_text("\n".join(lines) + "\n")
    return subprocess.Popen(["podman", "run", "--rm", "--network", "none", "-v", f"{run}:/w", image,
                             "sh", "/w/run.sh"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def pod_logs(run, specs):
    return {name: (run / "out" / f"{name}.log").read_text(errors="replace") for name, _ in specs}


def log_lines(logs):
    for name, text in logs.items():
        for line in text.splitlines():
            op, code, arg, first = line.split("\t", 3)
            yield name, op, int(code), arg, first


def events(q):
    return [line.split("\t") for line in (q / "events.log").read_text(errors="replace").splitlines()]


def replay(q, max_claims=2):
    """Violations found by replaying events.log, and the final status per unit."""
    bad, status, owner, held = [], {}, {}, collections.defaultdict(set)
    for _ts, agent, op, uid, _text in events(q):
        s = status.get(uid)
        if op == "add":
            if s is not None:
                bad.append(f"{uid} added twice")
            status[uid] = "open"
        elif op == "claim":
            if s != "open":
                bad.append(f"{uid} claimed by {agent} while {s} (owner {owner.get(uid)})")
            status[uid], owner[uid] = "claimed", agent
            held[agent].add(uid)
            if len(held[agent]) > max_claims:
                bad.append(f"{agent} holds {sorted(held[agent])} > {max_claims}")
        elif op == "done":
            if s == "done":
                bad.append(f"{uid} done twice")
            if s == "claimed":
                if owner[uid] != agent:
                    bad.append(f"{uid} done by {agent}, held by {owner[uid]}")
                held[owner[uid]].discard(uid)
            status[uid] = "done"
        elif op == "release":
            if s != "claimed":
                bad.append(f"{uid} released while {s}")
            else:
                held[owner[uid]].discard(uid)
            status[uid] = "open"
        else:
            bad.append(f"unknown op {op}")
    return bad, status


def file_problems(q, after_kill=False):
    """Torn ends, malformed lines, a unit in two files and tmp files (both allowed after a kill: the
    later file wins, and the next drop overwrites the tmp file)."""
    bad, where = [], collections.defaultdict(list)
    for name, nf in (("open.txt", 3), ("claimed.txt", 4), ("done.txt", 4), ("events.log", 5)):
        raw = (q / name).read_bytes()
        if raw and not raw.endswith(b"\n"):
            bad.append(f"{name}: torn last line")
        for line in raw.decode("utf-8", "replace").splitlines():
            f = line.split("\t")
            if len(f) != nf or not re.fullmatch(r"u\d+", f[0 if nf < 5 else 3]):
                bad.append(f"{name}: bad line {line!r}")
            elif nf < 5:
                where[f[0]].append(name)
    if not after_kill:
        bad += [f"{uid} in {w}" for uid, w in where.items() if len(w) > 1]
        bad += [p.name for p in q.iterdir() if p.name.endswith(".tmp") or ".tmp." in p.name]
    return bad


def gapless(state):
    return list(state) == [f"u{i}" for i in range(1, len(state) + 1)]


def lock_is_free(q):
    return subprocess.run(["flock", "-w", "5", str(q / "lock"), "true"]).returncode == 0


def drain(run, n=8):
    """The harness releases every claim, then n claimers finish the queue."""
    q = run / "units"
    for uid, u in us.fold(q).items():
        if u["status"] == "claimed":
            us.apply(q, "harness", "release", id=uid, why="drain")
    run_host(run, [(f"d{i}", ["claimer", f"d{i}", "0"]) for i in range(n)])
    return us.fold(q)


TITLES = [f"pkg/mod_{i:03d}.py: check edge case {i}" for i in range(200)]


def adder_specs(run, rng, n_adders, dups=40):
    """Each adder gets its share of TITLES plus `dups` titles of others, in case and spacing variants."""
    def variant(t):
        return rng.choice([t, t.upper(), "  " + t.replace(" ", "   ") + " ", t.title()])
    specs = []
    for a in range(n_adders):
        mine = [variant(t) for t in TITLES[a::n_adders] + rng.sample(TITLES, dups)]
        rng.shuffle(mine)
        f = run / f"titles{a}.txt"
        f.write_text("\n".join(mine) + "\n")
        specs.append((f"a{a}", ["adder", f"a{a}", str(f)]))
    return specs


def norm(title):
    return " ".join(title.lower().split())   # titles equal but for case and spacing are one unit


def check_adds(q, logs, n_titles=len(TITLES)):
    state = us.fold(q)
    assert gapless(state) and len(state) == n_titles, list(state)[-3:]
    ids = {norm(u["title"]): uid for uid, u in state.items()}
    assert set(ids) == {norm(t) for t in TITLES}          # one unit per title: no lost add, no duplicate
    added = 0
    for name, op, code, title, first in log_lines(logs):
        m = re.match(r"(added|exists) (u\d+) ", first)
        assert code == 0 and m and ids[norm(title)] == m[2], (name, title, first)
        added += m[1] == "added"
    n_events = sum(1 for e in events(q) if e[2] == "add")
    return added, n_events


def check_drained(q, logs, total, max_claims=2):
    bad, status = replay(q, max_claims)
    assert bad == []
    assert collections.Counter(status.values()) == {"done": total}
    assert us.counts(us.fold(q)) == {"total": total, "open": 0, "claimed": 0, "done": total}
    assert file_problems(q) == []
    claimed_events = collections.Counter((e[1], e[3]) for e in events(q) if e[2] == "claim")
    claimed_said = collections.Counter()
    for name, op, code, _, first in log_lines(logs):
        if op == "claim3" and code:   # a claim over the cap; after a harness release it may win or find none
            assert code == 1 and first.startswith((f"you hold {max_claims} claims", "no open unit")), (name, first)
        if op.startswith("claim") and code == 0:
            claimed_said[(name, first.split()[1])] += 1
    assert claimed_said == claimed_events   # an agent told "claimed uN" is the one the log names, and only it


# --- (1) parallel adds --------------------------------------------------------------------------------

def test_parallel_adders_dedupe_and_gapless_ids(tmp_path):
    """8 adders, 200 titles, 520 adds with duplicates in case and spacing variants: every title once, ids
    u1..u200, every adder told the id its title has."""
    q = setup(tmp_path)
    specs = adder_specs(tmp_path, random.Random(1), 8)
    logs = run_host(tmp_path, specs)
    added, n_events = check_adds(q, logs)
    assert n_events == 200 and added == 200
    assert file_problems(q) == [] and replay(q)[0] == []


# --- (2) parallel claimers, (6) the harness reading and writing meanwhile ------------------------------

def test_parallel_claimers_drain_the_queue(tmp_path):
    """20 claimers with UNITS_MAX_CLAIMS 2 drain 150 units, doing, releasing and claiming over the cap.
    Meanwhile the harness counts under the lock (total always 150), releases claims as on_finish does,
    and one agent follows every change with ls --new (each event seen exactly once)."""
    total = 150
    q = setup(tmp_path, [f"unit {i}" for i in range(total)])
    stop = threading.Event()
    bad_counts, released, seen = [], collections.Counter(), []

    def harness():
        rng = random.Random(3)
        while not stop.is_set():
            state = us.fold(q)   # under the lock
            c = us.counts(state)
            if c["total"] != total or c["open"] + c["claimed"] + c["done"] != total:
                bad_counts.append(c)
            held = us.claims(state, f"c{rng.randrange(20)}")
            if held and rng.random() < 0.3:
                released[us.apply(q, "harness", "release", id=held[0], why="finished")[0]] += 1
            time.sleep(0.005)

    def observer():
        while True:
            last = stop.is_set()
            code, text, _ = units(tmp_path, "obs", "ls", "--new")
            lines = text.splitlines()
            assert code == 0 and lines
            if lines[0] != "nothing new":
                assert int(lines[0].split()[0]) == len(lines) - 1, lines[0]
                seen.extend(lines[1:])
            if last:
                return

    threads = [threading.Thread(target=harness), threading.Thread(target=observer)]
    [t.start() for t in threads]   # noqa: E702
    logs = run_host(tmp_path, [(f"c{i}", ["claimer", f"c{i}", "3"]) for i in range(20)])
    stop.set()
    [t.join() for t in threads]   # noqa: E702
    assert bad_counts == []
    check_drained(q, logs, total)
    want = [{"add": f"+ {uid} [{agent}] {text}", "claim": f"~ {uid} claimed by {agent}",
             "done": f"= {uid} [{agent}] done: {text}",
             "release": f"- {uid} released by {agent}" + (f" ({text})" if text else "")}[op]
            for _ts, agent, op, uid, text in events(q)]
    assert seen == want


# --- (3) release and re-claim races -------------------------------------------------------------------

def test_release_and_reclaim_races(tmp_path):
    """10 agents fight over two units by name (claim, release, again), the harness releasing them too:
    never two holders, refusals name the holder, each agent's "claimed" matches its event."""
    q = setup(tmp_path, ["hot one", "hot two", "cold"])
    stop = threading.Event()
    harness = collections.Counter()

    def release_loop():
        while not stop.is_set():
            for uid in ("u1", "u2"):
                harness[us.apply(q, "harness", "release", id=uid, why="harness")[0]] += 1
            time.sleep(0.003)

    t = threading.Thread(target=release_loop)
    t.start()
    logs = run_host(tmp_path, [(f"f{i}", ["fighter", f"f{i}", f"u{1 + i % 2}", "25"]) for i in range(10)])
    stop.set()
    t.join()
    bad, status = replay(q, max_claims=2)
    assert bad == [] and status["u3"] == "open"
    assert file_problems(q) == []
    claimed = collections.Counter()
    for name, op, code, uid, first in log_lines(logs):
        if op == "claim":
            assert (code, first.split()[0]) in ((0, "claimed"), (1, uid)), first
            if code == 1:
                assert re.fullmatch(rf"{uid} is claimed by (f\d+)", first), first
            else:
                claimed[(name, uid)] += 1
        else:   # a release fails only when the harness released the unit first
            assert code == 0 or re.match(rf"{uid} is (open|claimed by f\d+), not claimed by you", first), first
    assert claimed == collections.Counter((e[1], e[3]) for e in events(q) if e[2] == "claim")
    assert sum(claimed.values()) >= 20 and harness[True] >= 1


# --- (4) hostile text ---------------------------------------------------------------------------------

HOSTILE = ["it's a \"quote\" test", "back\\slash \\n not newline \\\\ double", "$HOME $(id) `whoami` ${x:-y} $1 $@",
           "tab\there\tand\ttabs", "percent %s %d %% and -n -e", "-n", "-e", "--", "*glob* ? [a-z] ~ !",
           "naïve café 日本語", "'", "\"", "\\", "ends with \\", "regex ^.*$ [[:space:]] \\1 & | ( )", "cr\rhere",
           "new\nline", "x\\$'\"`%s " * 200, "-f x", "a;b&&c||d>e<f", "u1", "7", "\x01ctl\x7f",
           "IT'S A \"QUOTE\"   test"]


def _cut(text, n):
    return " ".join(text.split())[:n]


def test_hostile_titles_notes_and_outcomes_round_trip(tmp_path):
    """Titles, notes and outcomes with quotes, tabs, newlines, backslashes, dollars, globs, printf
    formats, option-like words and 1.6 kB text, added and done in parallel: stored
    with whitespace collapsed and cut at 160/1000/240 characters, the last title merging with the first."""
    q = setup(tmp_path)
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda it: units(tmp_path, f"a{it[0] % 6}", "add", it[1], "note " + it[1]),
                          enumerate(HOSTILE[:-1])))
    assert all(r[0] == 0 and r[1].startswith("added u") for r in res), [r for r in res if r[0]]
    code, text, _ = units(tmp_path, "a0", "add", HOSTILE[-1], "other note")
    assert code == 0 and text.startswith(f"exists u{res[0][1].split()[1][1:]} (open) {HOSTILE[0]}")
    state = us.fold(q)
    assert len(state) == len(HOSTILE) - 1 and gapless(state)
    by_title = {u["title"]: u for u in state.values()}
    for t in HOSTILE[:-1]:
        u = by_title[_cut(t, 160)]
        assert u["note"] == _cut("note " + t, 1000), t

    def finish(i_uid):
        i, uid = i_uid
        agent = f"b{i % 5}"
        return uid, i, units(tmp_path, agent, "claim", uid), units(tmp_path, agent, "done", uid, "fixed " + HOSTILE[i])

    with ThreadPoolExecutor(10) as ex:
        fins = list(ex.map(finish, enumerate(state)))
    state = us.fold(q)
    for uid, i, claim, done in fins:
        assert claim[0] == 0 and done[0] == 0, (claim, done)
        assert state[uid]["outcome"] == _cut("fixed " + HOSTILE[i], 240), HOSTILE[i]
    assert file_problems(q) == [] and replay(q, max_claims=5)[0] == []
    code, text, _ = units(tmp_path, "z", "ls", "--all")
    assert code == 0 and text.startswith(f"units {len(state)}: open 0, claimed 0, done {len(state)}\n")
    code, text, _ = units(tmp_path, "z", "ls", "--new")
    assert code == 0 and text.splitlines()[0] == f"{3 * len(state)} new since your last look:"


# --- (5) kill -9 --------------------------------------------------------------------------------------

@pytest.mark.parametrize("group", [False, True], ids=["script", "process-group"])
def test_kill_9_mid_operation_leaves_no_stuck_lock_or_torn_file(tmp_path, group):
    """600 commands from 16 threads, each SIGKILLed 0-30 ms in (the script alone, its awk/grep children
    finishing; or its whole process group): the lock is free, no file is torn or malformed, ids stay
    gapless, a unit caught mid-move counts once, and the queue still drains."""
    q = setup(tmp_path, [f"unit {i}" for i in range(150)])
    outcomes = collections.Counter()

    def one(i):
        rng = random.Random(i)
        agent = f"k{i % 12}"
        mine = us.claims(us.fold(q), agent)
        op = rng.choice(["claim", "claim", "done", "release", "add", "ls", "new"])
        args = {"claim": ["claim"], "done": ["done", (mine or [f"u{rng.randint(1, 150)}"])[0], f"ok {i}"],
                "release": ["release", (mine or ["u1"])[0], f"why {i}"], "add": ["add", f"new {i % 40}", f"n {i}"],
                "ls": ["ls", "--all"], "new": ["ls", "--new"]}[op]
        p = subprocess.Popen(["sh", str(tmp_path / "bin" / "units"), *args], env=_env(tmp_path, agent),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(rng.random() * 0.03)
        try:
            os.killpg(p.pid, signal.SIGKILL) if group else os.kill(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        outcomes["killed" if p.wait() == -signal.SIGKILL else "ran"] += 1

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, range(600)))
    assert outcomes["killed"] > 300
    deadline = time.time() + 10
    while not lock_is_free(q) and time.time() < deadline:   # orphaned children finish
        pass
    assert lock_is_free(q)
    assert file_problems(q, after_kill=True) == []
    state = us.fold(q)
    assert gapless(state) and len(state) >= 150
    total = len(state)
    state = drain(tmp_path)
    assert us.counts(state) == {"total": total, "open": 0, "claimed": 0, "done": total}
    assert file_problems(q, after_kill=True) == []


# --- defects found by this stress (regression tests) -------------------------------------------------

def test_fold_sees_a_unit_being_released(tmp_path, monkeypatch):
    """The runner folds while agents work (releasing a finished agent's claims). The reader is made to pause between
    open.txt and claimed.txt, as a preempted reader does, while an agent releases its unit. Without the lock the fold
    saw total 0 (the truth: u1 open); now the release waits for the fold."""
    q = setup(tmp_path, ["only unit"])
    assert units(tmp_path, "a1", "claim")[0] == 0
    lines, release = us._lines, []

    def slow(d, name, *args):
        out = lines(d, name, *args)
        if name == "open.txt" and not release:
            release.append(subprocess.Popen(["sh", str(tmp_path / "bin" / "units"), "release", "u1", "giving up"],
                                            env=_env(tmp_path, "a1"), stdout=subprocess.DEVNULL))
            time.sleep(0.5)   # time enough to move the unit, if the fold did not hold the lock
        return out

    monkeypatch.setattr(us, "_lines", slow)
    state = us.fold(q)
    assert us.counts(state) == {"total": 1, "open": 0, "claimed": 1, "done": 0}
    assert release[0].wait(timeout=60) == 0
    monkeypatch.undo()
    assert us.counts(us.fold(q)) == {"total": 1, "open": 1, "claimed": 0, "done": 0}


def test_ls_all_with_an_id_gap_lists_only_real_units(tmp_path):
    """units.sh ls --all read st[k] for missing ids (awk creates the entry), then listed a phantom 'uK  [ by ] ' for
    every id gap."""
    q = setup(tmp_path)
    (q / "open.txt").write_text("u1\tfirst\t\nu3\tthird\t\n")   # u2 lost
    code, text, _ = units(tmp_path, "a0", "ls", "--all")
    assert code == 0 and text == "units 2: open 2, claimed 0, done 0\nu3  [open] third\nu1  [open] first\n"


# --- in task images without python3 (podman) ----------------------------------------------------------

def _pod_done(p):
    out, err = p.communicate(timeout=300)
    assert p.returncode == 0 and "HAS_PYTHON3" not in out, err


@podman
@pytest.mark.parametrize("image", TEST_IMAGES)
def test_pod_and_host_adders_share_one_queue(tmp_path, image):
    """8 adders in the container (dash, mawk) and 4 on the host (bash, gawk), one queue through the bind
    mount: the flock is the same lock on both sides."""
    need_image(image)
    q = setup(tmp_path)
    rng = random.Random(2)
    specs = adder_specs(tmp_path, rng, 12, dups=30)
    p = start_pod(tmp_path, specs[:8], image)
    time.sleep(1.0)
    logs = run_host(tmp_path, specs[8:])
    _pod_done(p)
    logs |= pod_logs(tmp_path, specs[:8])
    added, n_events = check_adds(q, logs)
    assert n_events == 200 and file_problems(q) == [] and replay(q)[0] == []


@podman
@pytest.mark.parametrize("image", TEST_IMAGES)
def test_pod_and_host_claimers_drain_one_queue(tmp_path, image):
    """12 claimers in the container, 8 on the host, the harness releasing claims and counting under the
    lock: no unit held twice, the cap holds, every unit done once."""
    need_image(image)
    total = 200
    q = setup(tmp_path, [f"unit {i}" for i in range(total)])
    pod_specs = [(f"c{i}", ["claimer", f"c{i}", "3"]) for i in range(12)]
    stop, bad_counts = threading.Event(), []

    def harness():
        rng = random.Random(4)
        while not stop.is_set():
            claimed = [u for u, v in us.fold(q).items() if v["status"] == "claimed"]
            if claimed and rng.random() < 0.3:
                us.apply(q, "harness", "release", id=rng.choice(claimed), why="finished")
            if (c := us.counts(us.fold(q)))["total"] != total:   # fold takes the lock
                bad_counts.append(c)
            time.sleep(0.01)

    p = start_pod(tmp_path, pod_specs, image)
    time.sleep(1.0)
    t = threading.Thread(target=harness)
    t.start()
    logs = run_host(tmp_path, [(f"h{i}", ["claimer", f"h{i}", "3"]) for i in range(8)])
    _pod_done(p)
    stop.set()
    t.join()
    logs |= pod_logs(tmp_path, pod_specs)
    assert bad_counts == []
    bad, status = replay(q)
    assert bad == [] and collections.Counter(status.values()) == {"done": total}
    assert us.counts(us.fold(q))["done"] == total and file_problems(q) == []
    claimed_said = collections.Counter((n, first.split()[1]) for n, op, code, _, first in log_lines(logs)
                                       if op.startswith("claim") and code == 0)
    assert claimed_said == collections.Counter((e[1], e[3]) for e in events(q) if e[2] == "claim")
    assert all(first.startswith(("you hold 2 claims", "no open unit")) for _, op, code, _, first
               in log_lines(logs) if op == "claim3" and code)


@podman
@pytest.mark.parametrize("image", TEST_IMAGES)
def test_pod_kill_9_storm(tmp_path, image):
    """8 killers in the container, 150 commands each, SIGKILL 0-29 ms in: lock free, no torn file, drains."""
    need_image(image)
    q = setup(tmp_path, [f"unit {i}" for i in range(150)])
    (tmp_path / "run.sh").write_text("export UNITS=/w/bin/units UNITS_DIR=/w/units\n"
                                     + "".join(f"sh /w/killer.sh k{i} 150 &\n" for i in range(8)) + "wait\n")
    r = subprocess.run(["podman", "run", "--rm", "--network", "none", "-v", f"{tmp_path}:/w", image,
                        "sh", "/w/run.sh"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert lock_is_free(q) and file_problems(q, after_kill=True) == []
    state = us.fold(q)
    assert gapless(state) and len(state) >= 150
    total = len(state)
    assert us.counts(drain(tmp_path)) == {"total": total, "open": 0, "claimed": 0, "done": total}


@podman
def test_pod_hostile_text_matches_the_host(tmp_path):
    """The hostile-text script gives byte-identical files and output with dash+mawk (image v) and the
    host's sh+gawk."""
    need_image(TEST_IMAGES[0])
    texts = HOSTILE + ["x" * 159 + "é", "é" * 100]
    result = {}
    for where in ("host", "pod"):
        run = tmp_path / where
        run.mkdir()
        q = setup(run)
        base = str(run) if where == "host" else "/w"
        lines = [f"export UNITS_DIR={base}/units", f"U={base}/bin/units", f"exec >{base}/out.txt 2>&1"]
        for i, t in enumerate(texts):
            lines.append(f"AGENT_ID=a{i % 3} sh $U add {shlex.quote(t)} {shlex.quote('note ' + t)}; echo rc=$?")
        for i, t in enumerate(texts):
            lines.append(f"AGENT_ID=b sh $U claim u{i + 1}; AGENT_ID=b sh $U done u{i + 1} "
                         f"{shlex.quote('outcome ' + t)}; echo rc=$?")
        lines += ["AGENT_ID=z sh $U ls --all", "AGENT_ID=z sh $U ls --new", "AGENT_ID=b sh $U ls"]
        (run / "s.sh").write_text("\n".join(lines) + "\n")
        if where == "host":
            subprocess.run(["sh", str(run / "s.sh")], check=True, env=_env(run))
        else:
            subprocess.run(["podman", "run", "--rm", "--network", "none", "-v", f"{run}:/w", TEST_IMAGES[0],
                            "sh", "/w/s.sh"], check=True, timeout=300)
        files = {n: (q / n).read_bytes() for n in ("open.txt", "claimed.txt", "done.txt")}
        files["out"] = (run / "out.txt").read_bytes()
        files["events"] = b"\n".join(line.split(b"\t", 1)[1] for line in (q / "events.log").read_bytes().splitlines())
        result[where] = files
    assert result["pod"] == result["host"]
    assert us.counts(us.fold(tmp_path / "pod" / "units"))["done"] == len(texts) - 1


@podman
def test_pod_full_disk_does_not_lose_units(tmp_path):
    """A 1 MB tmpfs queue: 6000 open units, the disk filled to 80 kB free, then one claim. The copy of
    open.txt fails: the claim exits 2 and open.txt is left whole (u1 also in claimed.txt: claimed wins)."""
    need_image(TEST_IMAGES[0])
    shutil.copy(us.SCRIPT, tmp_path / "units")
    (tmp_path / "run.sh").write_text(r"""
export UNITS_DIR=/q AGENT_ID=a1
awk 'BEGIN { for (i = 1; i <= 6000; i++)
             printf "u%d\tunit number %d with a reasonably long title to fill space\t\n", i, i }' >/q/open.txt
printf 'u6001\ta0\tx\t\n' >/q/claimed.txt; : >/q/done.txt; : >/q/events.log; : >/q/lock; mkdir -p /q/seen
dd if=/dev/zero of=/q/filler bs=4k count=$(( $(df -k /q | awk 'NR==2 {print $4}') / 4 - 20 )) 2>/dev/null
sh /w/units claim; echo "rc=$?"
echo "open=$(grep -c . /q/open.txt) claimed=$(grep -c . /q/claimed.txt) tmp=$(ls /q | grep -c tmp)"
echo "ids=$(awk -F '\t' '!($1 in s) { s[$1] = 1; n++ } END { print n }' /q/open.txt /q/claimed.txt)"
echo "last=$(tail -n 1 /q/open.txt | cut -f1)"
""")
    r = subprocess.run(["podman", "run", "--rm", "--network", "none", "--tmpfs", "/q:size=1m", "-v",
                        f"{tmp_path}:/w", TEST_IMAGES[0], "sh", "/w/run.sh"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    # before the fix: "claimed u1 ...", rc=0, open=1256 (4744 units gone, last line torn), claimed=2
    assert "rc=2" in r.stdout and "units: cannot write /q/open.txt (disk full?)" in r.stderr, r.stdout + r.stderr
    assert "open=6000 claimed=2 tmp=0" in r.stdout and "ids=6001" in r.stdout, r.stdout + r.stderr
    assert "last=u6000" in r.stdout, r.stdout
