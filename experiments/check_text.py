import os, shlex, subprocess, json, time, sys
QADB = shlex.split(os.environ.get("QADB", "adb")); DEV = os.environ.get("DEVICE_DIR", "/data/local/tmp/mobiinfer").rstrip("/")
OLD=os.environ.get("OLD_SKEL", "libggml-htp-v85-old.so"); NEW=os.environ.get("NEW_SKEL", "libggml-htp-v85-new.so")
def sh(c,t=300): return subprocess.run(QADB + ["shell", c],text=True,capture_output=True,timeout=t)
def run(mode,skel):
    subprocess.run(QADB + ["push", skel, f"{DEV}/pkg/lib/libggml-htp-v85.so"], capture_output=True)
    sh("killall llama-server 2>/dev/null; sleep 1")
    cmd=(f"cd {DEV} && rm -f chk_{mode}.log && (nohup env CTX_SIZE=34048 CTK=q8_0 CTV=q8_0 "
         f"EXTRA_ENV='LLAMA_Q4_QSA_ROW_FA=0 LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0' "
         f"sh run_qwen4_server.sh > chk_{mode}.log 2>&1 < /dev/null &) ; echo ok")
    sh(f'sh -c "{cmd}"')
    for i in range(60):
        time.sleep(2)
        if 'ok' in sh("curl -s --max-time 3 http://127.0.0.1:8080/health").stdout.lower(): break
    r=sh(f"curl -s --max-time 300 http://127.0.0.1:8080/completion -H 'Content-Type: application/json' -d @{DEV}/req2_32k_128.json",t=330)
    d=json.loads(r.stdout.strip())
    open(fos.path.join(os.environ.get("RESULTS_DIR", "results/followup_2026-12-23"), f"text_{mode}.txt"),"w").write(d["content"])
    t=d["timings"]
    print(mode, "ms/step", round(t["predicted_ms"]/(t["predicted_n"]-t["draft_n_accepted"]),1), "len", len(d["content"]), flush=True)
run("old",OLD); run("new",NEW)
