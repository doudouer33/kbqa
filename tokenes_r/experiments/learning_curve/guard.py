"""Adapt the frozen guard's allocation checks without changing process control."""
from .common import sha, check, WORK, CACHE


def specialize(text):
    # NVML exposes host PIDs, distinct from the verified container service PIDs.
    # Pin only the large allocation created during the dedicated Reader session.
    # The NVML id is used for accounting only, never for signalling processes.
    start = text.index('read -r other_pid')
    text = text[:start] + 'reader_nvml=0\n' + text[text.index('restore_needed=0'):]
    start = text.index('gpu_can_start_14b()')
    text = text[:start] + """gpu_can_start_14b() {
  local live
  live="$(allocations)" || return 1
  awk -F, 'NF {
    if (NF != 2 || $1 !~ /^[0-9]+$/ || $2 !~ /^ *[0-9]+$/) bad=1
    total+=$2
  } END {exit (bad || total>6800)}' <<< "$live"
}

""" + text[text.index('gpu_has_free()'):]
    start = text.index('gpu_other_has_margin()')
    text = text[:start] + """gpu_other_has_margin() {
  local live stats reader_mib
  gpu_has_free 24000 || return 1
  live="$(allocations)" || return 1
  stats=$(awk -F, -v pinned="$reader_nvml" '
    NF {
      if (NF != 2 || $1 !~ /^[0-9]+$/ || $2 !~ /^ *[0-9]+$/) bad=1
      if ((pinned && $1==pinned) || (!pinned && $2>6800)) {
        readers++; pid=$1; mib=$2
      } else total+=$2
    }
    END {
      if (bad || (readers && total>6800) || readers>1 || (pinned && !readers)) exit 1
      print pid+0, mib+0
    }' <<< "$live") || return 1
  read -r reader_nvml reader_mib <<< "$stats" || return 1
  # During loading a small new allocation is not yet distinguishable.
  if (( reader_nvml == 0 )); then (( SECONDS < launch_time+180 )); return; fi
  gpu_has_free "$((74000 - reader_mib))"
}

""" + text[text.index('wait_for_release()'):]
    start = text.index('  awk -F,',text.index('preflight()'))
    text = text[:start] + """  awk -F, '
    NF {
      if (NF != 2 || $1 !~ /^[0-9]+$/ || $2 !~ /^ *[0-9]+$/) bad=1
      if ($2>=60000) readers++; else total+=$2
    }
    END {exit (bad || readers != 1 || total>6800)}
  ' <<< "$live"
""" + text[text.index('\n}',start):]
    text = text.replace('end=$((SECONDS + 80))','end=$((SECONDS + 300))')
    text = text.replace('while (( SECONDS < deadline ));', 'launch_time=$SECONDS\nwhile (( SECONDS < deadline ));')
    return text.replace('! gpu_other_has_margin || ! gpu_has_free 26000','! gpu_other_has_margin')


if __name__=='__main__':
    ops=CACHE/'formal-reader-tfds-shared-001-ops'
    guard=ops/'switch-gpu3.command.sh'
    check(sha(guard)=='f7b06272e80134a26084d19520cd714bb0fa04e6ff5abb5f5b76ce4ea311bb92','guard changed')
    (WORK/guard.name).write_text(specialize(guard.read_text()))
