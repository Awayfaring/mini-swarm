#!/bin/bash
# A stand-in for `podman`/`docker` in the tests: nothing is isolated, every command runs on the host, and every call's
# argv is appended to $FAKE_PODMAN_LOG (a multi-line argument, a script, as <script>). A volume is a directory in
# $FAKE_PODMAN_LOG.d/, and a mount (-v SRC:DST) rewrites paths under DST to SRC: `run -d` keeps its mounts and prints a
# container id; `exec -w DIR [-e K=V]... ID CMD...` runs CMD in DIR (rewritten) with those variables; `run` without -d
# runs its command with its arguments rewritten.
# Agents call this at the same time, and bash writes a line longer than the file's block size (4 KiB) in several
# write()s, so lines interleaved even when logged with one printf; the lock keeps every line whole (without flock(1)
# on the host, short lines are still whole).
logged=(); for a in "$@"; do [[ $a == *$'\n'* ]] && a="<script>"; logged+=("$a"); done
{ { ! command -v flock >/dev/null || flock 9; } && printf '%s\n' "$(printf '%q ' "${logged[@]}")" >&9; } 9>> "${FAKE_PODMAN_LOG:-/dev/null}"
root="${FAKE_PODMAN_LOG:-/tmp/fake-podman.log}.d"
mounts=()   # DST=SRC

map() {   # REPLY: $1 with the longest mount target it is in replaced by that mount's source
  local m dst best=""
  REPLY=$1
  for m in "${mounts[@]}"; do
    dst=${m%%=*}
    if [[ -n $dst && ( $1 == "$dst" || $1 == "$dst"/* ) && ${#dst} -gt ${#best} ]]; then
      best=$dst REPLY=${m#*=}${1#"$dst"}
    fi
  done
}

case "$1" in
  volume)
    case "$2" in
      create) mkdir -p "$root/$3" && echo "$3" ;;
      rm) rm -rf "${root:?}/${!#}" ;;
    esac ;;
  run)
    shift; detach=
    while [ $# -gt 0 ]; do
      case "$1" in
        -d) detach=1; shift ;;
        -v) IFS=: read -r src dst _ <<< "$2"; [[ $src == /* ]] || src=$root/$src; mounts+=("$dst=$src"); shift 2 ;;
        --name|-w|-e|--network|--memory|--user|--pids-limit|--entrypoint) shift 2 ;;
        -*) shift ;;
        *) break ;;
      esac
    done
    shift   # the image
    if [ -n "$detach" ]; then
      mkdir -p "$root" && printf '%s\n' "${mounts[@]}" > "$root/mounts" && echo fakecid
      exit
    fi
    args=(); for a in "$@"; do map "$a"; args+=("$REPLY"); done
    exec "${args[@]}" ;;
  exec)
    shift; cwd=.; envs=()
    [ -f "$root/mounts" ] && mapfile -t mounts < "$root/mounts"
    while [ $# -gt 0 ]; do
      case "$1" in
        -w) cwd=$2; shift 2 ;;
        -e) envs+=("$2"); shift 2 ;;
        -i) shift ;;
        *) break ;;
      esac
    done
    shift   # the container id
    map "$cwd"
    cd "$REPLY" && exec env "${envs[@]}" "$@" ;;
  *) exit 0 ;;
esac
