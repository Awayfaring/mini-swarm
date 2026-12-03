# The work queue (`units`)

When several agents work on one checkout, they share a to-do list of *units* of work (a bug, a file, an area to
check) through one bash command, `units`. A claim is atomic (when two agents claim a unit, one gets it), a title is
added once, and when an agent ends its claims go back to the queue.

The client is `units.sh`, a POSIX shell script over plain files under a `flock`. It needs `sh`, `flock`,
`awk`, `grep`, `tail`, `mv`, `rm`, `mkdir`, `mktemp`, `chmod`, `cat` and `date` wherever the agents run.

It is on when `-n` is more than 1 (`--no-queue` turns it off; settings: [swarm](config.md#swarm)). Nothing to set
up: the run installs the queue in `<run>/queue/`, and each agent's first message gets a "Team" section that names the
command (`<run>/queue/bin/units`) and how to use it.

## Commands
Each agent has an `AGENT_ID` (`a0`, `a1`, ...; a refilled agent gets a new id). Unit ids are `u1`, `u2`, ...
Exit codes: 0 done (or nothing to do), 1 refused, 2 usage error or a damaged queue. After a write,
`(N new: units ls --new)` says that other agents changed the queue.

`units ls`: counts, your claims, and up to 30 open units, oldest first.
```console
$ units ls
open 2  claimed 0  done 0  yours: none
u1  parser drops the last token on EOF - see tests/test_io.py::test_eof  (added by a0)
u2  lexer: CRLF line endings  (added by a1)
```

`units ls --new`: the other agents' changes since your last `ls --new`.
```console
$ units ls --new
2 new since your last look:
~ u2 claimed by a1
- u2 released by harness (a1 finished)
```

`units ls --all`: totals, one line per agent, and the 20 newest units with their outcomes.
```console
$ units ls --all
units 2: open 1, claimed 0, done 1
a1 holds nothing, done 1
u2  [open] lexer: CRLF line endings
u1  [done by a1] parser drops the last token on EOF -> fixed off-by-one in Parser.next
```

`units add "TITLE" ["NOTE"]`: add an open unit. A title that exists already (ignoring case and spacing) is not
added again.
```console
$ units add "Parser drops the LAST token on EOF"
exists u1 (open) parser drops the last token on EOF
```

`units add -f FILE` (`-` for stdin): one title per line, all added in one step.
```console
$ printf 'tokenizer: unicode escapes\nlexer: CRLF line endings\n' | units add -f -
added 1 (u3), existing 1 (u2)
```

`units claim [ID]`: take a unit, with no ID the oldest open one. An agent holds at most `swarm.max_claims` (2)
claims; claims never expire.
```console
$ units claim u1
u1 is claimed by a1
```

`units done ID "OUTCOME"`: close a unit you hold, or an open one to skip it.
```console
$ units done u3 "skipped: duplicate of u2"
done u3
```

`units release ID ["WHY"]`: give back a unit you hold.
```console
$ units release u2 "needs the lexer fix first"
released u2
```

Titles are cut to 160 characters, notes to 1000, outcomes and reasons to 240; `add -f` takes at most 1 MB.

To try it by hand:
```bash
export UNITS_DIR=/tmp/myqueue AGENT_ID=me
sh src/miniswarm/queue/units.sh add "first unit" && sh src/miniswarm/queue/units.sh ls
```

## Guarantees
- Commands behave as if they ran one at a time: one winner per claim, the claim limit holds, ids have no gaps,
  titles are unique.
- When an agent ends for any reason, its claims are released (`units_released` in `events.jsonl`). If `swarm`
  itself is killed hard, nothing releases them.
- The agents trust each other: any agent can edit or delete the queue's files. The harness reads the queue as
  untrusted, so a damaged queue never costs the run's `result.json` or `submission.diff`.
- A process stopped while holding `units.sh`'s lock blocks the others.
- Containers and the host share one queue: `<run>/queue/` is mounted at the same path (its `bin/` read-only).
- With rootful docker, an image whose user cannot write files owned by your uid cannot use the queue.

At the end `<run>/queue/units/` holds `open.txt`, `claimed.txt`, `done.txt` and `events.log`. To watch a run:
`tail -f <run>/queue/units/events.log`.

## Troubleshooting
**`units: PATH is not a regular file (the queue is damaged)`** or a `queue_error` event: an agent's
command damaged the queue. Later calls may fail; the run goes on.

**`units: cannot write ...`**: the queue directory is not writable; on SELinux add `-c swarm.mount_options=:z`.
