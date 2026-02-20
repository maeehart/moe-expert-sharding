// SPDX-License-Identifier: MIT
// C++ extension for fast multi-stream persistent kernel dispatch on MI300X.
// Launches N persistent ASM kernels on N HIP streams from a single C++ call,
// eliminating Python per-kernel dispatch overhead (~60 us/kernel).

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <vector>
#include <string.h>

// Padding structs matching AITER's aiter_hip_common.h
struct p2 { unsigned _p0, _p1; };
struct p3 { unsigned _p0, _p1, _p2; };

// Kernel argument struct matching AITER's asm_fmoe.cu (16-byte aligned fields)
struct __attribute__((packed)) KernelArgs {
    void* ptr_O;    p2 _p0;
    void* ptr_X;    p2 _p1;
    void* ptr_GU;   p2 _p2;
    void* ptr_XC;   p2 _p3;
    void* ptr_D;    p2 _p4;
    void* ptr_XQ;   p2 _p5;
    void* ptr_GUQ;  p2 _p6;
    void* ptr_DQ;   p2 _p7;
    void* ptr_SMQ;  p2 _p8;
    void* ptr_STP;  p2 _p9;
    void* ptr_SW;   p2 _p10;
    void* ptr_SEP;  p2 _p11;
    unsigned dim;       p3 _p12;
    unsigned inter_dim; p3 _p13;
    unsigned token_cnt; p3 _p14;
    unsigned eprt_cnt;  p3 _p15;
    unsigned Xs;        p3 _p16;
    unsigned GUs;       p3 _p17;
    unsigned Ds;        p3 _p18;
    unsigned Os;        p3 _p19;
    unsigned eGUs;      p3 _p20;
    unsigned eDs;       p3 _p21;
    unsigned eGUQs;     p3 _p22;
    unsigned eDQs;      p3 _p23;
    unsigned eSMQs;     p3 _p24;
    unsigned topk;      p3 _p25;
    unsigned total_tgs; p3 _p26;
    unsigned ps_deno;   p3 _p27;
};

static hipFunction_t s_ps_func = nullptr;
static hipFunction_t s_nps_func = nullptr;
static std::vector<hipStream_t> s_streams;
static std::vector<KernelArgs> s_args;
static std::vector<int> s_block_counts;

void init_kernels(
    const std::string& ps_co_path,
    const std::string& ps_func_name,
    const std::string& nps_co_path,
    const std::string& nps_func_name,
    int max_streams
) {
    if (!s_ps_func) {
        hipModule_t m;
        hipModuleLoad(&m, ps_co_path.c_str());
        hipModuleGetFunction(&s_ps_func, m, ps_func_name.c_str());
    }
    if (!s_nps_func) {
        hipModule_t m;
        hipModuleLoad(&m, nps_co_path.c_str());
        hipModuleGetFunction(&s_nps_func, m, nps_func_name.c_str());
    }
    while ((int)s_streams.size() < max_streams) {
        hipStream_t st;
        hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
        s_streams.push_back(st);
    }
}

void prepare_args(
    torch::Tensor out,
    torch::Tensor input,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor input_scale,
    torch::Tensor w1_scale,
    torch::Tensor w2_scale,
    std::vector<torch::Tensor> sorted_ids_list,
    std::vector<torch::Tensor> sorted_weights_list,
    std::vector<torch::Tensor> sorted_expert_ids_list,
    std::vector<torch::Tensor> num_valid_list,
    int topk,
    int n_streams
) {
    int dim = w2.size(1);
    int inter_dim = w2.size(2) * (w2.size(1) / w1.size(2));

    s_args.resize(n_streams);
    s_block_counts.resize(n_streams);

    for (int i = 0; i < n_streams; i++) {
        memset(&s_args[i], 0, sizeof(KernelArgs));
        auto& a = s_args[i];
        a.ptr_O   = out.data_ptr();
        a.ptr_X   = input.data_ptr();
        a.ptr_GU  = w1.data_ptr();
        a.ptr_D   = w2.data_ptr();
        a.ptr_XC  = num_valid_list[i].data_ptr();
        a.ptr_XQ  = input_scale.data_ptr();
        a.ptr_GUQ = w1_scale.data_ptr();
        a.ptr_DQ  = w2_scale.data_ptr();
        a.ptr_SMQ = nullptr;
        a.ptr_STP = sorted_ids_list[i].data_ptr();
        a.ptr_SW  = sorted_weights_list[i].data_ptr();
        a.ptr_SEP = sorted_expert_ids_list[i].data_ptr();
        a.dim       = dim;
        a.inter_dim = inter_dim;
        a.token_cnt = out.size(0);
        a.eprt_cnt  = w1.size(0);
        a.Xs   = input.stride(0) * input.element_size();
        a.GUs  = dim;
        a.Ds   = inter_dim;
        a.Os   = dim * 2;
        a.eGUs = dim * inter_dim * 2;
        a.eDs  = inter_dim * dim;
        a.eGUQs = w1_scale.stride(0) * w1_scale.element_size();
        a.eDQs  = w2_scale.stride(0) * w2_scale.element_size();
        a.eSMQs = inter_dim * sizeof(float);
        a.topk  = topk;
        a.ps_deno = 1;

        s_block_counts[i] = sorted_expert_ids_list[i].size(0);
    }
}

void launch_ps_multi(int n_streams, int wg_per_kernel) {
    for (int i = 0; i < n_streams; i++) {
        if (s_block_counts[i] == 0) continue;
        s_args[i].total_tgs = wg_per_kernel;
        size_t sz = sizeof(KernelArgs);
        void* config[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &s_args[i],
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz,
            HIP_LAUNCH_PARAM_END
        };
        hipModuleLaunchKernel(
            s_ps_func, wg_per_kernel, 1, 1, 256, 1, 1,
            0, s_streams[i], nullptr, (void**)&config);
    }
    for (int i = 0; i < n_streams; i++)
        hipStreamSynchronize(s_streams[i]);
}

void launch_nps_multi(int n_streams) {
    for (int i = 0; i < n_streams; i++) {
        if (s_block_counts[i] == 0) continue;
        s_args[i].total_tgs = 0;
        size_t sz = sizeof(KernelArgs);
        void* config[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &s_args[i],
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz,
            HIP_LAUNCH_PARAM_END
        };
        hipModuleLaunchKernel(
            s_nps_func, 1, s_block_counts[i], 1, 256, 1, 1,
            0, s_streams[i], nullptr, (void**)&config);
    }
    for (int i = 0; i < n_streams; i++)
        hipStreamSynchronize(s_streams[i]);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_kernels", &init_kernels,
          "Load PS and NPS kernel code objects and create HIP streams");
    m.def("prepare_args", &prepare_args,
          "Pre-build kernel argument structs for each stream");
    m.def("launch_ps_multi", &launch_ps_multi,
          "Launch N persistent kernels on N streams with wg_per_kernel workgroups each");
    m.def("launch_nps_multi", &launch_nps_multi,
          "Launch N non-persistent kernels on N streams");
}
