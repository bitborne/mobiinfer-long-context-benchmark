#!/usr/bin/env python3
"""Start 32K server, simpleperf sample llama-server during one 32K decode."""
import sys, time, subprocess
sys.path.insert(0, "/workspace/mobiinfer_task/sparse_exp")
import spec_sweep as S
DEV="/data/local/tmp/mobiinfer"
S.start("34048", "host_prof", "LLAMA_MOE_LOG_EVERY_STEP=1", 5)
pid = S.sh("pidof llama-server").stdout.strip().split()[0]
print("pid", pid, flush=True)
S.req_one("req2_32k_128.json", "host_prof", "warm", 5, -1)   # warmup
# start simpleperf in background for 30 s while decode runs
S.sh(f"sh -c 'nohup simpleperf record -p {pid} -f 1000 -g -o /data/local/tmp/host32.data --duration 40 > /data/local/tmp/sp.log 2>&1 < /dev/null &' ; echo started", timeout=30)
time.sleep(1)
S.req_one("req2_32k_128.json", "host_prof", "prof", 5, 0)
time.sleep(3)
print(S.sh("ls -la /data/local/tmp/host32.data; tail -3 /data/local/tmp/sp.log", timeout=60).stdout[:500])
S.sh(f"sh -c 'nohup simpleperf record -p $(pidof llama-server) -f 1000 -g -o /data/local/tmp/host32b.data --duration 40 > /data/local/tmp/sp2.log 2>&1 < /dev/null &' ; echo started2", timeout=30)
S.req_one("req2_32k_128.json", "host_prof", "prof2", 5, 1)
print(S.sh("ls -la /data/local/tmp/host32*.data; tail -3 /data/local/tmp/sp.log /data/local/tmp/sp2.log", timeout=60).stdout[:600])
