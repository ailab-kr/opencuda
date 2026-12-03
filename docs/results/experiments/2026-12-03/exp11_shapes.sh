#!/bin/bash
# Exp 11: matrix-vector time on the dense 27B's own shapes (each 30-130 MB, past the L2), OpenGPU (~/llama-ocu9) vs SYCL (~/llama-scale),
# same added perf cases in both trees' test-backend-ops.
cd ~/exp11
for T in ~/llama-ocu-src-t16 ~/llama-scale; do
  F=$T/tests/test-backend-ops.cpp
  grep -q 'exp11 27B shapes' $F && continue
  python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
key = 'static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {\n    std::vector<std::unique_ptr<test_case>> test_cases;\n'
assert key in s, 'anchor'
add = ('    // exp11 27B shapes: Qwen3.8-27B matrix-vector products (one token)\n'
       '    for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0}) {\n'
       '        test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 17408, 1, 5120, {1, 1}, {1, 1}));\n'
       '        test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 5120, 1, 17408, {1, 1}, {1, 1}));\n'
       '        test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 10240, 1, 5120, {1, 1}, {1, 1}));\n'
       '        test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 5120, 1, 6144, {1, 1}, {1, 1}));\n'
       '    }\n')
s = s.replace(key, key + add, 1); open(p, 'w').write(s); print('added', p)
EOF
done
( source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1; nice cmake --build ~/llama-ocu9 --target test-backend-ops -- -k 0 > b9t.log 2>&1; echo "ocu9 tbo rc=$?" )
( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; nice cmake --build ~/llama-scale/build --target test-backend-ops > bst.log 2>&1; echo "sycl tbo rc=$?" )
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
P='type_a=(q4_K|q5_K|q6_K|iq4_xs|iq4_nl|q8_0),type_b=f32,m=(17408|5120|10240),n=1,k=(5120|17408|6144),'
( source ~/.opencuda/env-fa.sh; OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0 timeout -s INT 1500 ~/llama-ocu9/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "$P" > sh_ocu.log 2>&1 )
ok || { echo STOP; exit 2; }
( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 1500 ~/llama-scale/build/bin/test-backend-ops perf -b SYCL0 -o MUL_MAT -p "$P" > sh_sycl.log 2>&1 )
python3 - <<'EOF'
import re
B = {'q4_K': 144/256, 'q5_K': 176/256, 'q6_K': 210/256, 'iq4_xs': 136/256, 'iq4_nl': 18/32, 'q8_0': 34/32}
def load(p):
    d = {}
    for l in open(p, errors='ignore'):
        m = re.search(r'type_a=(\w+),type_b=f32,m=(\d+),n=1,k=(\d+),.*?([\d.]+) us/run', l)
        if m: d[(m.group(1), int(m.group(2)), int(m.group(3)))] = float(m.group(4))
    return d
o, s = load('sh_ocu.log'), load('sh_sycl.log')
print(f"{'type':7s} {'m':>6s} {'k':>6s} {'MB':>6s} {'ocu us':>8s} {'GB/s':>5s} {'sycl us':>8s} {'GB/s':>5s} {'ratio':>6s}")
for key in sorted(o):
    t, m, k = key; mb = m * k * B[t] / 1e6
    so = s.get(key)
    print(f"{t:7s} {m:6d} {k:6d} {mb:6.1f} {o[key]:8.1f} {mb/o[key]*1e3:5.0f} {so if so else 0:8.1f} {(mb/so*1e3 if so else 0):5.0f} {(o[key]/so if so else 0):6.2f}")
EOF
echo "=== done $(TZ=Asia/Seoul date +%T)"
