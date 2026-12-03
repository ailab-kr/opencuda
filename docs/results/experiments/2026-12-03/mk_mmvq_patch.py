"""Make the llama.cpp mmvq patch for Intel GPUs through OpenCuda (a table of its own) from a pristine mmvq.cu."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)


sub("    MMVQ_PARAMETERS_ORIN\n};",
    "    MMVQ_PARAMETERS_ORIN,\n    MMVQ_PARAMETERS_INTEL_OCU, // Intel GPUs through OpenCuda (CUDA -> SPIR-V / OpenCL)\n};")
sub("static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {\n#if defined(RDNA4)",
    "static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {\n#if defined(OCU_SPIRV_PATH)\n    return MMVQ_PARAMETERS_INTEL_OCU;\n#elif defined(RDNA4)")
sub("static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {\n",
    "static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {\n#if defined(OCU_OPENCL_HOST_PASS)\n    GGML_UNUSED(cc);\n    return MMVQ_PARAMETERS_INTEL_OCU;\n#endif\n")
sub("    if (table_id == MMVQ_PARAMETERS_ORIN) {\n        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);\n    }\n",
    "    if (table_id == MMVQ_PARAMETERS_ORIN) {\n        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);\n    }\n"
    "    if (table_id == MMVQ_PARAMETERS_INTEL_OCU) {\n"
    "        // Arc Pro B70 (Xe2), 32-wide sub-groups: two warps for one column, one for more; fewer\n"
    "        // cross-warp reductions through shared memory (Qwen3.6-35B-A3B IQ3_S tg128 80.4 -> 99.6 t/s).\n"
    "        GGML_UNUSED(type);\n"
    "        return ncols_dst == 1 ? 2 : 1;\n"
    "    }\n")
sub("static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {\n",
    "static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {\n"
    "    if (table_id == MMVQ_PARAMETERS_INTEL_OCU) {\n"
    "        GGML_UNUSED(type);\n"
    "        if (ncols_dst == 1) {\n"
    "            return small_k ? nwarps : 2;\n"
    "        }\n"
    "        return ncols_dst <= 8 ? 2 : 1;\n"
    "    }\n")
open(dst, "w").write(s)
print("ok")
