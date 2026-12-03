#!/bin/sh
# units: the work queue of a team in plain files (docs/QUEUE.md). Needs no python where the agents run.
# The commands: USAGE below.
#
# State: the directory $UNITS_DIR (default <script dir>/../units), tab-separated lines:
#   open.txt     id  title  note
#   claimed.txt  id  agent  title  note       (the note comes back to open.txt on release)
#   done.txt     id  agent  title  outcome
#   events.log   epoch  agent  op  id  text   (op add|claim|done|release; text: title, outcome or why)
#   seen/AGENT   lines of events.log this agent has seen (ls --new)
# A unit is in one of the three files; ids are u1, u2, ... (at most 9 digits; other lines are skipped) and order
# is by number. Every command holds flock on $UNITS_DIR/lock (units_sh.py, the harness side, takes the same lock). Tabs,
# newlines and the other line breaks (\v \f \034-\037 U+0085 U+2028/9) in arguments become spaces;
# lengths count characters (UTF-8): titles are cut to 160, notes to 1000, outcomes and reasons to 240, and
# add -f takes at most 1 MB. Exit codes: 0 done, 1 refused (claim lost, not yours, cap reached),
# 2 usage error or a failed write. Every agent can write $UNITS_DIR, so a state file that is a symlink
# or not a regular file is refused (exit 2) and files are rewritten through mktemp's new files.
# Needs sh, flock, awk, grep, tail, mv, rm, mkdir, mktemp, chmod, cat, date.

LC_ALL=C
export LC_ALL
USAGE='  units add "TITLE" ["NOTE"]     add a unit; a title equal to an existing one (case and spacing
                                 aside) returns that unit instead
  units add -f FILE              one title per line (FILE - reads stdin)
  units claim [ID]               take a unit (no ID: the oldest open one); at most
                                 $UNITS_MAX_CLAIMS (default 2) open claims per agent
  units done ID "OUTCOME"        close a unit you hold, or an open one ("skipped: why")
  units release ID ["WHY"]       give back a unit you hold
  units ls [--new|--all]         open units and yours | what changed since your last look |
                                 counts per agent and the newest units'
MAX_TITLE=160
MAX_OUTCOME=240
MAX_NOTE=1000
MAX_WHY=240
MAX_ADD_FILE=1048576   # add -f: bytes of titles in one call
TAB='	'

usage() { printf 'units: %s\n%s\n' "$1" "$USAGE" >&2; exit 2; }

case $0 in */*) HERE=${0%/*} ;; *) HERE=. ;; esac
Q=${UNITS_DIR:-$HERE/../units}
O=$Q/open.txt C=$Q/claimed.txt D=$Q/done.txt E=$Q/events.log
ME=${AGENT_ID:-}
[ -n "$ME" ] || usage "AGENT_ID is not set"
CTL=$(printf '\001\002\003\004\005\006\007\010\011\012\013\014\015\016\017\020\021\022\023\024\025\026\027\030\031\032\033\034\035\036\037\177.')
case $ME in *["${CTL%.}"]*) usage "AGENT_ID has a control character" ;; esac   # a tab or newline would forge lines
MAX=${UNITS_MAX_CLAIMS:-2}
case $MAX in '' | *[!0-9]*) MAX=2 ;; esac
case ${1:-} in
    '') printf '%s\n' "$USAGE"; exit 2 ;;
    -h | --help | help) printf '%s\n' "$USAGE"; exit 0 ;;
esac

# --- helpers ---------------------------------------------------------------------------------------

clean() {   # collapse whitespace and trim: tabs, newlines and the other breaks python's str.split()
            # splits at (\v \f \034-\037, U+0085, U+2028, U+2029)
    V=$1 awk 'BEGIN { s = ENVIRON["V"]
                      gsub("([ \t\r\n\v\f\034\035\036\037]|\302\205|\342\200\250|\342\200\251)+", " ", s)
                      sub(/^ /, "", s); sub(/ $/, "", s); printf "%s", s }'
}

# Lengths in characters, as python counts them: a UTF-8 character is a byte that is not 10xxxxxx, and at most 4
# bytes (a run of continuation bytes, malformed UTF-8, is not one character of any length).
CHARS='BEGIN { for (i = 128; i < 192; i++) cont[sprintf("%c", i)] = 1 }
function upto(s, n,   i, c) {   # bytes in the first n characters of s
    for (i = 1; i <= length(s); i++) if (!(substr(s, i, 1) in cont) && ++c > n) break
    return i - 1 < 4 * n ? i - 1 : 4 * n
}'

cut_to() {  # the first $2 characters of $1 (never half a character)
    V=$1 awk -v n="$2" "$CHARS"'BEGIN { s = ENVIRON["V"]; printf "%s", substr(s, 1, upto(s, n)) }'
}

too_long() {  # status 0 when $1 has more than $2 characters
    V=$1 awk -v n="$2" "$CHARS"'BEGIN { s = ENVIRON["V"]; exit upto(s, n) == length(s) }'
}

uid_of() {  # `u7`, `U7` and `7` all name u7
    V=$1 awk 'BEGIN { s = tolower(ENVIRON["V"]); gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", s)
                      if (s ~ /^[0-9]+$/) s = "u" s; printf "%s", s }'
}

regular() { # exit 2 unless $1 is a regular file or missing (a symlink or FIFO there is another agent's)
    if [ -L "$1" ] || { [ -e "$1" ] && [ ! -f "$1" ]; }; then
        printf 'units: %s is not a regular file (the queue is damaged)\n' "$1" >&2
        exit 2
    fi
}

lock() {
    mkdir -p "$Q/seen" || exit 2
    if [ -L "$Q/seen" ] || [ ! -d "$Q/seen" ]; then regular "$Q/seen"; fi
    regular "$Q/lock"
    exec 9>>"$Q/lock" || exit 2
    flock 9 || exit 2
    for f in "$O" "$C" "$D" "$E"; do regular "$f"; [ -e "$f" ] || true >>"$f" || fail "$f"; done
}

fail() { printf 'units: cannot write %s (disk full?)\n' "$1" >&2; exit 2; }

put() {     # append line $2 to file $1, first ending a torn last line (a writer killed mid-line);
            # status 1 when a write fails (callers exit before a move drops the source line)
    regular "$1"
    if [ -s "$1" ] && [ -n "$(tail -c 1 "$1")" ]; then printf '\n' >>"$1" || return 1; fi
    printf '%s\n' "$2" >>"$1"
}

replace() { # mv the new file $1 over file $2 (a symlink planted at $2 is refused, not moved into)
    regular "$2"
    chmod 644 "$1" && mv -f "$1" "$2"
}

drop() {    # remove unit $2's line from file $1; a failed copy leaves $1 alone (grep -v: 1 = no line left)
    regular "$1"
    t=$(mktemp "$1.tmp.XXXXXX") || fail "$1"
    grep -v "^$2$TAB" "$1" >"$t"
    [ $? -le 1 ] || { rm -f "$t"; fail "$1"; }
    replace "$t" "$1" || { rm -f "$t"; fail "$1"; }
}

event() {   # the state files are written already: a lost event line is reported, not fatal
    put "$E" "$(date +%s)$TAB$ME$TAB$1$TAB$2$TAB$3" 2>/dev/null ||
        printf 'units: cannot write %s (disk full?): the event is not logged\n' "$E" >&2
}

# Awk prelude: every unit from open.txt claimed.txt done.txt (ARGV 1-3), by number; adders from
# events.log (ARGV 4) when given. A later file wins, so a half-moved unit counts as moved.
LOAD='
function num(id) { return substr(id, 2) + 0 }
function word(k) { return st[k] == "open" ? "open" : st[k] " by " ow[k] }
function norm(s) { s = tolower(s); gsub(/[ \t]+/, " ", s); sub(/^ /, "", s); sub(/ $/, "", s); return s }
function q(s,   n, p, r, k) {   # s quoted for the shell
    n = split(s, p, "\047"); r = p[1]
    for (k = 2; k <= n; k++) r = r "\047\\\047\047" p[k]
    return "\047" r "\047"
}
FILENAME == ARGV[4] { if ($3 == "add" && $4 ~ /^u[0-9]+$/ && length($4) <= 10) by[num($4)] = $2; next }
$1 !~ /^u[0-9]+$/ || length($1) > 10 { next }   # ids up to u999999999 (thousands of digits would loop forever)
{ k = num($1); if (k > max) max = k }
FILENAME == ARGV[1] { st[k] = "open"; ti[k] = $2; no[k] = $3; ow[k] = ""; oc[k] = "" }
FILENAME == ARGV[2] { st[k] = "claimed"; ow[k] = $2; ti[k] = $3; no[k] = $4; oc[k] = "" }
FILENAME == ARGV[3] { st[k] = "done"; ow[k] = $2; ti[k] = $3; oc[k] = $4 }
'

state() {   # shell variables: nid, first (oldest open), mine/nmine (my claims), dup/dupword/dupti
            # (unit titled like $2), st/ow/ti/no/oc/word (unit $1; st empty: no such unit)
    eval "$(ME=$ME U=$1 T=$2 awk -F "$TAB" "$LOAD"'
    END {
        T = norm(ENVIRON["T"]); U = ENVIRON["U"]; nmine = 0
        for (k = 1; k <= max; k++) {
            if (!(k in st)) continue
            if (st[k] == "open" && first == "") first = "u" k
            if (st[k] == "claimed" && ow[k] == ENVIRON["ME"]) { mine = mine (nmine ? " " : "") "u" k; nmine++ }
            if (dup == "" && T != "" && norm(ti[k]) == T) dup = k
        }
        print "nid=u" (max + 1) " first=" first " nmine=" nmine " mine=" q(mine)
        if (dup != "") print "dup=u" dup " dupword=" q(word(dup)) " dupti=" q(ti[dup])
        else print "dup="
        k = num(U)
        if (U == "u" k && (k in st))
            print "st=" st[k] " ow=" q(ow[k]) " ti=" q(ti[k]) " no=" q(no[k]) " oc=" q(oc[k]) " word=" q(word(k))
        else print "st="
    }' "$O" "$C" "$D")"
}

seen_lines() {   # 0 when the mark is missing, or not a regular file (another agent's symlink or FIFO)
    if [ -f "$Q/seen/$ME" ] && [ ! -L "$Q/seen/$ME" ]; then cat "$Q/seen/$ME" 2>/dev/null || echo 0; else echo 0; fi
}

unseen() {  # count of others' events after this agent's seen mark
    awk -F "$TAB" -v me="$ME" -v s="$(seen_lines)" '
        { n++; if ($2 != me) m[n] = 1 }
        END { if (n < s + 0) s = 0; c = 0; for (i = s + 1; i <= n; i++) c += (i in m); print c }' "$E"
}

finish() {  # print the message (and how much is new), exit with $1
    n=$(unseen)
    if [ "$n" -gt 0 ]; then printf '%s\n(%s new: units ls --new)\n' "$2" "$n"; else printf '%s\n' "$2"; fi
    exit "$1"
}

add_one() { # title $1, note $2 -> id, added (1|0), out
    state "" "$1"
    if [ -n "$dup" ]; then
        id=$dup added=0 out="exists $dup ($dupword) $dupti"
    else
        id=$nid added=1 out="added $nid $1"
        put "$O" "$id$TAB$1$TAB$2" || fail "$O"
        event add "$id" "$1"
    fi
}

# --- commands --------------------------------------------------------------------------------------

cmd=$1
shift
case $cmd in
ls)
    case "$#:${1:-}" in
        0:) mode=ls ;;
        1:--new) mode=new ;;
        1:--all) mode=all ;;
        *) usage "ls takes no argument, --new or --all" ;;
    esac
    lock
    if [ "$mode" = new ]; then
        regular "$Q/seen/$ME"
        s=$(seen_lines)
        awk -F "$TAB" -v me="$ME" -v s="$s" '
        { n++; if ($2 != me) e[n] = $0 }
        END {
            if (n < s + 0) s = 0
            c = 0
            for (i = s + 1; i <= n; i++) if (i in e) c++
            if (!c) { print "nothing new"; exit }
            print c " new since your last look:"
            for (i = s + 1; i <= n; i++) {
                if (!(i in e)) continue
                split(e[i], f, "\t")
                if (f[3] == "add") print "+ " f[4] " [" f[2] "] " f[5]
                else if (f[3] == "claim") print "~ " f[4] " claimed by " f[2]
                else if (f[3] == "done") print "= " f[4] " [" f[2] "] done: " f[5]
                else if (f[3] == "release") print "- " f[4] " released by " f[2] (f[5] != "" ? " (" f[5] ")" : "")
            }
        }' "$E"
        n=$(awk 'END { print NR }' "$E")
        if t=$(mktemp "$Q/seen/$ME.tmp.XXXXXX"); then
            { printf '%s\n' "$n" >"$t" && replace "$t" "$Q/seen/$ME"; } || rm -f "$t"
        fi
        exit 0
    fi
    awk -F "$TAB" -v me="$ME" -v mode="$mode" "$LOAD"'
    END {
        for (k = 1; k <= max; k++) if (k in st) { n[st[k]]++; total++ }
        if (mode == "ls") {
            mine = ""
            for (k = 1; k <= max; k++) if (st[k] == "claimed" && ow[k] == me) mine = mine (mine == "" ? "" : " ") "u" k
            print "open " n["open"] + 0 "  claimed " n["claimed"] + 0 "  done " n["done"] + 0 \
                "  yours: " (mine == "" ? "none" : mine)
            shown = 0
            for (k = 1; k <= max; k++) {
                if (st[k] != "open") continue
                if (++shown > 30) continue
                print "u" k "  " ti[k] (no[k] != "" ? " - " no[k] : "") "  (added by " ((k in by) ? by[k] : "?") ")"
            }
            if (shown > 30) print "... " shown - 30 " more open (not listed; units claim with no id takes the oldest)"
            exit
        }
        print "units " total + 0 ": open " n["open"] + 0 ", claimed " n["claimed"] + 0 ", done " n["done"] + 0
        na = 0
        for (k = 1; k <= max; k++) {
            if (!(k in st) || (st[k] != "claimed" && st[k] != "done")) continue   # reading st[k] would create it
            a = ow[k]
            if (!(a in seen)) { seen[a] = 1; agents[++na] = a; held[a] = ""; ndone[a] = 0 }
            if (st[k] == "claimed") held[a] = held[a] (held[a] == "" ? "" : " ") "u" k
            else ndone[a]++
        }
        for (i = 2; i <= na; i++) {   # insertion sort, byte order
            a = agents[i]
            for (j = i - 1; j >= 1 && agents[j] > a; j--) agents[j + 1] = agents[j]
            agents[j + 1] = a
        }
        for (i = 1; i <= na; i++) {
            a = agents[i]
            print a " holds " (held[a] == "" ? "nothing" : held[a]) ", done " ndone[a]
        }
        shown = 0
        for (k = max; k >= 1 && shown < 20; k--) {
            if (!(k in st)) continue
            shown++
            print "u" k "  [" word(k) "] " ti[k] (st[k] == "done" ? " -> " oc[k] : "")
        }
    }' "$O" "$C" "$D" "$E"
    exit 0
    ;;
add)
    if [ "${1:-}" = -f ]; then
        [ $# -eq 2 ] || usage "add -f FILE"
        if [ "$2" = - ]; then text=$(cat); else text=$(cat -- "$2" 2>/dev/null) || usage "cannot read $2"; fi
        [ ${#text} -le $MAX_ADD_FILE ] || usage "add -f takes at most 1 MB of titles at a time"
        lock
        nnew=0 nold=0 firstnew= lastnew= old= long=0
        while IFS= read -r line || [ -n "$line" ]; do
            t=$(clean "$line")
            [ -n "$t" ] || continue
            if too_long "$t" $MAX_TITLE; then t=$(cut_to "$t" $MAX_TITLE) long=1; fi
            add_one "$t" ""
            if [ $added = 1 ]; then
                nnew=$((nnew + 1)) lastnew=$id
                [ -n "$firstnew" ] || firstnew=$id
            else
                nold=$((nold + 1))
                case " $old " in *" $id "*) ;; *) old=${old:+$old }$id ;; esac
            fi
        done <<EOF
$text
EOF
        [ $long = 0 ] || printf 'units: titles over %s characters were cut\n' $MAX_TITLE >&2
        out="added $nnew"
        if [ $nnew -gt 1 ]; then out="$out ($firstnew-$lastnew)"; elif [ $nnew = 1 ]; then out="$out ($firstnew)"; fi
        [ $nold = 0 ] || out="$out, existing $nold ($old)"
        finish 0 "$out"
    fi
    [ $# -ge 1 ] && [ $# -le 2 ] || usage 'add "TITLE" ["NOTE"]'
    t=$(clean "$1")
    [ -n "$t" ] || usage 'add "TITLE" ["NOTE"]'
    if too_long "$t" $MAX_TITLE; then
        printf 'units: title cut to %s characters\n' $MAX_TITLE >&2
        t=$(cut_to "$t" $MAX_TITLE)
    fi
    note=$(clean "${2:-}")
    if too_long "$note" $MAX_NOTE; then
        printf 'units: note cut to %s characters\n' $MAX_NOTE >&2
        note=$(cut_to "$note" $MAX_NOTE)
    fi
    lock
    add_one "$t" "$note"
    finish 0 "$out"
    ;;
claim)
    [ $# -le 1 ] || usage "claim [ID]"
    uid=
    [ $# = 0 ] || uid=$(uid_of "$1")
    lock
    state "$uid" ""
    [ $# = 0 ] || [ -n "$st" ] || finish 1 "no unit $uid (units ls --all)"
    if [ $# = 1 ]; then
        case " $mine " in *" $uid "*) finish 0 "you already hold $uid $ti" ;; esac
    fi
    [ "$nmine" -lt "$MAX" ] || finish 1 "you hold $nmine claims ($mine): finish or release one first"
    if [ $# = 0 ]; then
        [ -n "$first" ] || finish 1 "no open unit; add one"
        uid=$first
        state "$uid" ""
    fi
    [ "$st" != claimed ] || finish 1 "$uid is claimed by $ow"
    [ "$st" != done ] || finish 1 "$uid is done ($ow): $oc"
    put "$C" "$uid$TAB$ME$TAB$ti$TAB$no" || fail "$C"
    drop "$O" "$uid"
    event claim "$uid" "$ti"
    finish 0 "claimed $uid $ti"
    ;;
done)
    [ $# = 2 ] && [ -n "$(clean "$2")" ] ||
        usage 'done ID "OUTCOME" (one line: what you fixed and the tests run, or why nothing)'
    ! too_long "$2" $MAX_OUTCOME || printf 'units: outcome cut to %s characters\n' $MAX_OUTCOME >&2
    outcome=$(cut_to "$(clean "$2")" $MAX_OUTCOME)
    uid=$(uid_of "$1")
    lock
    state "$uid" ""
    [ -n "$st" ] || finish 1 "no unit $uid (units ls --all)"
    [ "$st" != done ] || finish 1 "$uid is already done ($ow): $oc"
    [ "$st" != claimed ] || [ "$ow" = "$ME" ] || finish 1 "$uid is claimed by $ow, not you"
    put "$D" "$uid$TAB$ME$TAB$ti$TAB$outcome" || fail "$D"
    if [ "$st" = open ]; then drop "$O" "$uid"; else drop "$C" "$uid"; fi
    event done "$uid" "$outcome"
    finish 0 "done $uid"
    ;;
release)
    [ $# -ge 1 ] && [ $# -le 2 ] || usage 'release ID ["WHY"]'
    uid=$(uid_of "$1")
    why=$(clean "${2:-}")
    if too_long "$why" $MAX_WHY; then
        printf 'units: reason cut to %s characters\n' $MAX_WHY >&2
        why=$(cut_to "$why" $MAX_WHY)
    fi
    lock
    state "$uid" ""
    [ -n "$st" ] || finish 1 "no unit $uid (units ls --all)"
    [ "$st" = claimed ] && [ "$ow" = "$ME" ] || finish 1 "$uid is $word, not claimed by you"
    put "$O" "$uid$TAB$ti$TAB$no" || fail "$O"
    drop "$C" "$uid"
    event release "$uid" "$why"
    finish 0 "released $uid"
    ;;
*)
    usage "unknown command '$cmd'"
    ;;
esac
