"""llama.cpp fattn.cu (OpenGPU): one or two query rows (token generation) take the vector kernel whenever it
applies; the generic choice for a Volta-class device sent grouped-query attention to the tile kernel.
GGML_OCU_FA_TILE=1 keeps the generic choice."""
import sys
p = sys.argv[1]
s = open(p).read()
old = "    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {\n"
assert s.count(old) == 1
new = """#if defined(OCU_OPENCL_HOST_PASS) || defined(OCU_SPIRV_PATH)
    if (can_use_vector_kernel && Q->ne[1] <= 2 && getenv("GGML_OCU_FA_TILE") == nullptr) {
        return BEST_FATTN_KERNEL_VEC;
    }
#endif
""" + old
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)