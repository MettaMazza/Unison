/*
 * Unison v2.1 — Strictly Unsigned NVIDIA CUDA Trainer, Evaluator & Generator
 *
 * 100% bit-exact CUDA port of `phase2_host.m` + `phase2.metal`:
 * - Zero floats, zero doubles, zero halfs, zero signed integers, zero PRNG,
 * - Identical `.u2ckpt` binary format (seamless M3 Ultra Metal <-> NVIDIA H100 portability),
 * - Identical CLI flags & stdout format (`eval_suite.py` & `run_phase4_53m.py` drop-in),
 * - Optional `--dp4a 1` Lean-proved `ByteSplit.lean` pure unsigned `dp4a.u32.u32` GEMM,
 * - Compact eval memory mode (~2.2 GB VRAM for 131M `--eval-only`/`--score-rows`/`--interactive-gen`).
 */

#include "cuda_os_abi.h"
#include "phase2_kernels.cuh"

static constexpr uint32_t U2_B      = 24U;
static constexpr uint64_t U2_UNIT   = (1ULL << 24U);
static constexpr uint64_t U2_SIGN64 = (1ULL << 63U);
static constexpr uint64_t U2_MAG64  = ((1ULL << 63U) - 1ULL);
static constexpr uint64_t U2_MAGIC  = 0x554E49534F4E5632ULL; /* "UNISONV2" */

typedef struct {
    uint32_t d;
    uint32_t L;
    uint32_t H;
    uint32_t d_ffn;
    uint32_t T;
    uint32_t V;
    uint32_t score_shift;
    uint32_t logit_shift;
    uint32_t opt_mode;
    uint32_t k1;
    uint32_t k2;
    uint32_t step_policy;
    uint32_t arch_mode;
    uint32_t ffn_acts;
    uint32_t zero_init_proj;
    uint32_t wd_off;
    uint32_t doc_iso;
    uint32_t no_reentry;
    uint32_t v21_flags;
} ModelCfg;

static uint32_t log2_pow2(uint32_t x) {
    uint32_t r = 0U;
    while (x > 1U) { x >>= 1U; r += 1U; }
    return r;
}

static uint32_t bit_floor_log2(uint32_t x) {
    uint32_t r = 0U;
    while (x >= 2U) { x >>= 1U; r += 1U; }
    return r;
}

static uint32_t bit_floor_log2_u64_host(uint64_t x) {
    uint32_t r = 0U;
    while (x >= 2ULL) { x >>= 1U; r += 1U; }
    return r;
}

static uint32_t bit_floor_log2_u128(__uint128_t x) {
    uint32_t r = 0U;
    while (x >= (__uint128_t)2U) { x >>= 1U; r += 1U; }
    return r;
}

static uint32_t half_depth_shift(uint32_t dim) {
    return (log2_pow2(dim) + 1U) / 2U;
}

static uint32_t qk_score_shift(uint32_t dh) {
    uint32_t h = half_depth_shift(dh);
    return (h > 1U) ? (h - 1U) : 1U;
}

static uint32_t residual_depth_shift(uint32_t L) {
    if (L == 0U) return 0U;
    uint32_t lg = bit_floor_log2(2U * L - 1U) + 1U;
    return (lg + 1U) / 2U;
}

static uint64_t init_wht_weight(uint32_t bits, uint32_t stride, uint32_t offset,
                                uint32_t scale_shift, uint32_t row, uint32_t col) {
    uint32_t mask = (1U << bits) - 1U;
    uint32_t pr = ((2U * stride + 1U) * row + offset) & mask;
    uint32_t pc = ((2U * stride + 3U) * col + offset + 1U) & mask;
    uint32_t x = pr & pc;
    uint32_t parity = 0U;
    for (uint32_t i = 0U; i < bits; ++i) {
        parity ^= (x & 1U);
        x >>= 1U;
    }
    uint64_t mag = (scale_shift <= U2_B) ? (1ULL << (U2_B - scale_shift)) : 1ULL;
    return (parity != 0U) ? (U2_SIGN64 | mag) : mag;
}

static uint64_t init_bent_wht_weight(uint32_t bits, uint32_t stride, uint32_t offset,
                                     uint32_t scale_shift, uint32_t row, uint32_t col) {
    uint32_t mask = (1U << bits) - 1U;
    uint32_t pr = ((2U * stride + 1U) * row + offset) & mask;
    uint32_t pc = ((2U * stride + 3U) * col + offset + 1U) & mask;
    uint32_t x = (pr & pc) ^ ((col * (col + 1U)) >> 1U);
    uint32_t parity = 0U;
    for (uint32_t i = 0U; i < bits; ++i) {
        parity ^= (x & 1U);
        x >>= 1U;
    }
    uint64_t mag = (scale_shift <= U2_B) ? (1ULL << (U2_B - scale_shift)) : 1ULL;
    return (parity != 0U) ? (U2_SIGN64 | mag) : mag;
}

static uint64_t host_dp64_add(uint64_t wa, uint64_t wb) {
    uint32_t ap = (wa != 0ULL) ? 1U : 0U;
    uint32_t bp = (wb != 0ULL) ? 1U : 0U;
    if (ap == 0U) return wb;
    if (bp == 0U) return wa;
    uint32_t ad = (uint32_t)((wa >> 63U) & 1ULL);
    uint64_t am = wa & U2_MAG64;
    uint32_t bd = (uint32_t)((wb >> 63U) & 1ULL);
    uint64_t bm = wb & U2_MAG64;
    if (ad == bd) {
        uint64_t sm = am + bm;
        return (ad != 0U) ? (U2_SIGN64 | sm) : sm;
    }
    if (am > bm) return (ad != 0U) ? (U2_SIGN64 | (am - bm)) : (am - bm);
    if (bm > am) return (bd != 0U) ? (U2_SIGN64 | (bm - am)) : (bm - am);
    return 0ULL;
}

static uint64_t *dev_alloc_u64(size_t count) {
    uint64_t *p = nullptr;
    size_t nbytes = count * sizeof(uint64_t);
    if (nbytes == 0U) nbytes = sizeof(uint64_t);
    os_cuda_check(cudaMalloc((void **)&p, nbytes), "cudaMalloc u64");
    os_cuda_check(cudaMemset(p, 0, nbytes), "cudaMemset u64");
    return p;
}

static uint32_t *dev_alloc_u32(size_t count) {
    uint32_t *p = nullptr;
    size_t nbytes = count * sizeof(uint32_t);
    if (nbytes == 0U) nbytes = sizeof(uint32_t);
    os_cuda_check(cudaMalloc((void **)&p, nbytes), "cudaMalloc u32");
    os_cuda_check(cudaMemset(p, 0, nbytes), "cudaMemset u32");
    return p;
}

static uint16_t *dev_alloc_u16(size_t count) {
    uint16_t *p = nullptr;
    size_t nbytes = count * sizeof(uint16_t);
    if (nbytes == 0U) nbytes = sizeof(uint16_t);
    os_cuda_check(cudaMalloc((void **)&p, nbytes), "cudaMalloc u16");
    os_cuda_check(cudaMemset(p, 0, nbytes), "cudaMemset u16");
    return p;
}

typedef struct {
    std::string dev_name;
    uint16_t *pos_A;
    uint16_t *pos_B;
    uint32_t *pos_A_hi;
    uint32_t *pos_A_lo;
    uint32_t *pos_B_hi;
    uint32_t *pos_B_lo;
    uint32_t *pos_sumA;
    uint32_t *pos_sumB;
    uint32_t *pos_metaA;
    uint32_t *pos_metaB;
    uint64_t *pos_part;
    uint16_t *attn_Q_pos;
    uint16_t *attn_K_pos;
    uint16_t *attn_V_pos;
    uint16_t *attn_DO_pos;
    uint16_t *attn_DS_pos;
    uint32_t *attn_sumQ;
    uint32_t *attn_sumK;
    uint32_t *attn_metaQ;
    uint32_t *attn_metaK;
    uint32_t *attn_metaV;
    uint32_t *attn_metaDO;
    uint32_t *attn_metaDS;
    size_t pos_part_cap;
    uint32_t use_pos16;
    uint32_t use_dp4a;
    uint32_t use_mma_u8;
    uint32_t use_grad_ckpt;
    uint32_t profile_on;
    uint32_t sm_major;
    uint64_t p_pack_ns;
    uint64_t p_gemm_ns;
    uint64_t p_attn_mm_ns;
    uint64_t p_attn_sf_ns;
    uint64_t p_norm_ns;
    uint64_t p_loss_ns;
    uint32_t *err_buf;
} CudaCtx;

static inline uint64_t prof_begin(CudaCtx *ctx) {
    if (ctx->profile_on == 0U) return 0ULL;
    os_cuda_check(cudaDeviceSynchronize(), "prof_begin");
    return os_now_ns();
}

static inline void prof_end(CudaCtx *ctx, uint64_t t0, uint64_t *bucket) {
    if (ctx->profile_on == 0U) return;
    os_cuda_check(cudaDeviceSynchronize(), "prof_end");
    *bucket += (os_now_ns() - t0);
}

static void init_cuda_ctx(CudaCtx *ctx) {
    os_cuda_check(cudaSetDevice(0), "cudaSetDevice");
    ctx->dev_name = os_cuda_device_name();
    ctx->sm_major = os_cuda_sm_major();
    ctx->pos_A = nullptr; ctx->pos_B = nullptr;
    ctx->pos_A_hi = nullptr; ctx->pos_A_lo = nullptr;
    ctx->pos_B_hi = nullptr; ctx->pos_B_lo = nullptr;
    ctx->pos_sumA = nullptr; ctx->pos_sumB = nullptr;
    ctx->pos_metaA = nullptr; ctx->pos_metaB = nullptr;
    ctx->pos_part = nullptr;
    ctx->attn_Q_pos = nullptr; ctx->attn_K_pos = nullptr;
    ctx->attn_V_pos = nullptr; ctx->attn_DO_pos = nullptr; ctx->attn_DS_pos = nullptr;
    ctx->attn_sumQ = nullptr; ctx->attn_sumK = nullptr;
    ctx->attn_metaQ = nullptr; ctx->attn_metaK = nullptr;
    ctx->attn_metaV = nullptr; ctx->attn_metaDO = nullptr; ctx->attn_metaDS = nullptr;
    ctx->pos_part_cap = 0U;
    ctx->use_pos16 = 0U;
    ctx->use_dp4a = 0U;
    ctx->use_mma_u8 = 0U;
    ctx->use_grad_ckpt = 0U;
    ctx->profile_on = 0U;
    ctx->p_pack_ns = 0ULL; ctx->p_gemm_ns = 0ULL;
    ctx->p_attn_mm_ns = 0ULL; ctx->p_attn_sf_ns = 0ULL;
    ctx->p_norm_ns = 0ULL; ctx->p_loss_ns = 0ULL;
    ctx->err_buf = dev_alloc_u32(1U);
}

static uint32_t read_err_flags(CudaCtx *ctx) {
    uint32_t ef = 0U;
    os_cuda_check(cudaMemcpy(&ef, ctx->err_buf, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read err_buf");
    return ef;
}

static void sync_and_check(const std::string &where) {
    os_cuda_check(cudaGetLastError(), where + " launch");
    os_cuda_check(cudaDeviceSynchronize(), where + " sync");
}

typedef struct {
    size_t off_E;
    size_t off_Wout;
    size_t off_gf;
    size_t layer_base[32];
    size_t layer_stride;
    size_t loff_g1;
    size_t loff_wq;
    size_t loff_wk;
    size_t loff_wv;
    size_t loff_wo;
    size_t loff_g2;
    size_t loff_wg;
    size_t loff_wu;
    size_t loff_wd;
    size_t total_params;
} ParamLayout;

static void compute_layout(ModelCfg cfg, ParamLayout *pl) {
    size_t d = cfg.d;
    size_t df = cfg.d_ffn;
    size_t off = 0U;
    pl->off_E = off; off += (size_t)cfg.V * d;
    pl->off_gf = off; off += d;

    size_t l = 0U;
    pl->loff_g1 = l; l += d;
    pl->loff_wq = l; l += d * d;
    pl->loff_wk = l; l += d * d;
    pl->loff_wv = l; l += d * d;
    pl->loff_wo = l; l += d * d;
    pl->loff_g2 = l; l += d;
    pl->loff_wg = l; l += df * d;
    pl->loff_wu = l; l += df * d;
    pl->loff_wd = l; l += d * df;
    pl->layer_stride = l;

    for (uint32_t i = 0U; i < cfg.L; ++i) {
        pl->layer_base[i] = off;
        off += l;
    }
    if (cfg.arch_mode >= 2U) {
        pl->off_Wout = off;
        off += (size_t)cfg.V * d;
    } else {
        pl->off_Wout = pl->off_E;
    }
    pl->total_params = off;
}

static void init_model_weights(ModelCfg cfg, const ParamLayout *pl, uint64_t *W) {
    uint32_t d = cfg.d;
    uint32_t df = cfg.d_ffn;
    uint32_t bits_d = log2_pow2(d);
    uint32_t bits_df = log2_pow2(df);
    uint32_t bits_v = bit_floor_log2(cfg.V > 1U ? (cfg.V - 1U) : 1U) + 1U;
    uint32_t bits_e = (bits_v > bits_d) ? bits_v : bits_d;
    uint32_t sh_d = (cfg.arch_mode >= 1U) ? 0U : half_depth_shift(d);
    uint32_t sh_df = (cfg.arch_mode >= 1U) ? 0U : half_depth_shift(df);
    uint32_t sh_res = (cfg.arch_mode >= 1U) ? 0U : residual_depth_shift(cfg.L);

    for (uint32_t v = 0U; v < cfg.V; ++v) {
        for (uint32_t c = 0U; c < d; ++c) {
            W[pl->off_E + (size_t)v * d + c] = init_wht_weight(bits_e, 1U, 3U, 0U, v, c);
        }
    }
    if (cfg.arch_mode >= 2U) {
        for (uint32_t v = 0U; v < cfg.V; ++v) {
            for (uint32_t c = 0U; c < d; ++c) {
                W[pl->off_Wout + (size_t)v * d + c] = (cfg.zero_init_proj != 0U)
                    ? 0ULL : init_bent_wht_weight(bits_e, 13U, 29U, 0U, v, c);
            }
        }
    }
    for (uint32_t c = 0U; c < d; ++c) W[pl->off_gf + c] = U2_UNIT;

    for (uint32_t lyr = 0U; lyr < cfg.L; ++lyr) {
        size_t lb = pl->layer_base[lyr];
        uint32_t base_s = 5U + lyr * 11U;
        for (uint32_t c = 0U; c < d; ++c) {
            W[lb + pl->loff_g1 + c] = U2_UNIT;
            W[lb + pl->loff_g2 + c] = U2_UNIT;
        }
        for (uint32_t r = 0U; r < d; ++r) {
            for (uint32_t c = 0U; c < d; ++c) {
                W[lb + pl->loff_wq + (size_t)r * d + c] = init_wht_weight(bits_d, base_s + 0U, lyr + 1U, sh_d, r, c);
                W[lb + pl->loff_wk + (size_t)r * d + c] = init_wht_weight(bits_d, base_s + 2U, lyr + 3U, sh_d, r, c);
                W[lb + pl->loff_wv + (size_t)r * d + c] = init_wht_weight(bits_d, base_s + 4U, lyr + 5U, sh_d, r, c);
                W[lb + pl->loff_wo + (size_t)r * d + c] = (cfg.zero_init_proj != 0U)
                    ? 0ULL : init_wht_weight(bits_d, base_s + 6U, lyr + 7U, sh_d + sh_res, r, c);
            }
        }
        for (uint32_t r = 0U; r < df; ++r) {
            for (uint32_t c = 0U; c < d; ++c) {
                W[lb + pl->loff_wg + (size_t)r * d + c] = init_wht_weight(bits_df, base_s + 8U, lyr + 11U, sh_d, r, c);
                W[lb + pl->loff_wu + (size_t)r * d + c] = init_wht_weight(bits_df, base_s + 10U, lyr + 13U, sh_d, r, c);
            }
        }
        for (uint32_t r = 0U; r < d; ++r) {
            for (uint32_t c = 0U; c < df; ++c) {
                W[lb + pl->loff_wd + (size_t)r * df + c] = (cfg.zero_init_proj != 0U)
                    ? 0ULL : init_wht_weight(bits_df, base_s + 12U, lyr + 17U, sh_df + sh_res, r, c);
            }
        }
    }
}

/* Load exact Lean-generated rational-pi phase table from pre-exported `.u64` binary */
static uint64_t *load_phase_table_dev(const std::string &phaseFileArg, const std::string &phaseDir,
                                      uint32_t T, uint32_t dh) {
    uint32_t P = dh >> 1U;
    size_t expected_words = (size_t)T * (size_t)P * 2U;
    size_t expected_bytes = expected_words * sizeof(uint64_t);

    std::string path = phaseFileArg;
    if (path.empty()) {
        std::string fname = "phase_T" + os_u64_str(T) + "_dh" + os_u64_str(dh) + ".u64";
        std::string cand1 = phaseDir + "/" + fname;
        if (os_file_exists(cand1)) {
            path = cand1;
        } else {
            path = "unison_v2/cuda/phase_tables/" + fname;
        }
    }
    std::vector<uint8_t> raw;
    if (!os_read_file_bytes(path, raw) || raw.size() != expected_bytes) {
        os_write_err("ERR: cannot load Lean phase table " + path + " (need " + os_u64_str(expected_bytes) + " bytes)\n");
        os_clean_exit(1U);
    }
    uint64_t *d_buf = dev_alloc_u64(expected_words);
    os_cuda_check(cudaMemcpy(d_buf, raw.data(), expected_bytes, cudaMemcpyHostToDevice), "copy phase_lut");
    return d_buf;
}

typedef struct {
    uint64_t *x_in;
    uint64_t *n1;
    uint64_t *n1_raw;
    uint64_t *n1_sabs;
    uint64_t *Q_pre;
    uint64_t *K_pre;
    uint64_t *Q_raw;
    uint64_t *K_raw;
    uint64_t *Q_sabs;
    uint64_t *K_sabs;
    uint64_t *Q;
    uint64_t *K;
    uint64_t *V;
    uint64_t *P_attn;
    uint16_t *P_u16;
    uint64_t *R_attn;
    uint64_t *attn_O;
    uint64_t *x_mid;
    uint64_t *H_prev;
    uint64_t *f1_in;
    uint64_t *f1_n2;
    uint64_t *f1_n2_raw;
    uint64_t *f1_n2_sabs;
    uint64_t *f1_gate;
    uint64_t *f1_up;
    uint64_t *f1_glu;
    uint64_t *z1;
    uint64_t *m2;
    uint64_t *f2_in;
    uint64_t *f2_n2;
    uint64_t *f2_n2_raw;
    uint64_t *f2_n2_sabs;
    uint64_t *f2_gate;
    uint64_t *f2_up;
    uint64_t *f2_glu;
    uint64_t *z2_raw;
    uint64_t *z2;
} LayerActs;

typedef struct {
    ModelCfg cfg;
    ParamLayout pl;
    uint32_t B_seq;
    uint32_t N_tok;
    uint32_t need_train;
    uint64_t *phase_lut;
    uint64_t *W;
    uint64_t *W_cand;
    uint64_t *G;
    uint64_t *M_opt;
    uint64_t *S_opt;
    uint64_t *D_opt;
    uint32_t *param_shifts;
    uint32_t *tokens_buf;
    uint32_t *targets_buf;
    uint32_t *doc_start;
    uint32_t *occ_start;
    uint32_t *occ_pos;
    uint32_t *tgt_occ_start;
    uint32_t *tgt_occ_pos;
    uint64_t *g_tgt;
    std::vector<uint32_t> h_tokens;
    std::vector<uint32_t> h_targets;
    std::vector<uint32_t> h_doc_start;
    std::vector<uint32_t> h_occ_start;
    std::vector<uint32_t> h_occ_pos;
    std::vector<uint64_t> h_loss_lo;
    std::vector<uint64_t> h_loss_hi;
    std::vector<uint64_t> h_probs_last;
    std::vector<uint64_t> h_align_blocks;
    LayerActs acts[32];
    uint64_t *x_ping;
    uint64_t *x_pong;
    uint64_t *x_final;
    uint64_t *nf_out;
    uint64_t *nf_raw;
    uint64_t *nf_sabs;
    uint64_t *logits;
    uint64_t *dlogits;
    uint64_t *loss_lo;
    uint64_t *loss_hi;
    uint64_t *dx;
    uint64_t *dx_mid;
    uint64_t *dz1;
    uint64_t *dz2_raw;
    uint64_t *dm2;
    uint64_t *dH;
    uint64_t *df_in;
    uint64_t *dn_tmp;
    uint64_t *dg_row;
    uint64_t *df_glu;
    uint64_t *df_gate;
    uint64_t *df_up;
    uint64_t *dQ;
    uint64_t *dK;
    uint64_t *dQ_pre;
    uint64_t *dK_pre;
    uint64_t *ones_dh;
    uint64_t *ones_d;
    uint64_t *dV;
    uint64_t *dO;
    uint64_t *dS_attn;
    uint64_t *align_blocks;
    uint64_t *probs_last;
} ModelBuffers;

static void alloc_layer_acts(LayerActs *a, ModelCfg cfg, uint32_t B_seq, size_t N, uint32_t use_pos16, uint32_t alloc_x_in) {
    size_t d = cfg.d;
    size_t df = cfg.d_ffn;
    a->x_in       = (alloc_x_in != 0U) ? dev_alloc_u64(N * d) : nullptr;
    a->n1         = dev_alloc_u64(N * d);
    a->n1_raw     = dev_alloc_u64(N * d);
    a->n1_sabs    = dev_alloc_u64(N);
    a->Q_pre      = dev_alloc_u64(N * d);
    a->K_pre      = dev_alloc_u64(N * d);
    a->Q_raw      = dev_alloc_u64(N * d);
    a->K_raw      = dev_alloc_u64(N * d);
    a->Q_sabs     = dev_alloc_u64(N * cfg.H);
    a->K_sabs     = dev_alloc_u64(N * cfg.H);
    a->Q          = dev_alloc_u64(N * d);
    a->K          = dev_alloc_u64(N * d);
    a->V          = dev_alloc_u64(N * d);
    a->P_attn     = dev_alloc_u64((size_t)B_seq * cfg.H * cfg.T * cfg.T);
    a->P_u16      = (use_pos16 != 0U) ? dev_alloc_u16((size_t)B_seq * cfg.H * cfg.T * cfg.T) : nullptr;
    a->R_attn     = dev_alloc_u64((size_t)B_seq * cfg.H * cfg.T * cfg.T);
    a->attn_O     = dev_alloc_u64(N * d);
    a->x_mid      = dev_alloc_u64(N * d);
    a->H_prev     = dev_alloc_u64(N * d);
    a->f1_in      = dev_alloc_u64(N * d);
    a->f1_n2      = dev_alloc_u64(N * d);
    a->f1_n2_raw  = dev_alloc_u64(N * d);
    a->f1_n2_sabs = dev_alloc_u64(N);
    a->f1_gate    = dev_alloc_u64(N * df);
    a->f1_up      = dev_alloc_u64(N * df);
    a->f1_glu     = dev_alloc_u64(N * df);
    a->z1         = dev_alloc_u64(N * d);
    if (cfg.ffn_acts != 1U) {
        a->m2         = dev_alloc_u64(N * d);
        a->f2_in      = dev_alloc_u64(N * d);
        a->f2_n2      = dev_alloc_u64(N * d);
        a->f2_n2_raw  = dev_alloc_u64(N * d);
        a->f2_n2_sabs = dev_alloc_u64(N);
        a->f2_gate    = dev_alloc_u64(N * df);
        a->f2_up      = dev_alloc_u64(N * df);
        a->f2_glu     = dev_alloc_u64(N * df);
        a->z2_raw     = dev_alloc_u64(N * d);
        a->z2         = dev_alloc_u64(N * d);
    } else {
        a->m2 = nullptr; a->f2_in = nullptr; a->f2_n2 = nullptr; a->f2_n2_raw = nullptr; a->f2_n2_sabs = nullptr;
        a->f2_gate = nullptr; a->f2_up = nullptr; a->f2_glu = nullptr; a->z2_raw = nullptr; a->z2 = nullptr;
    }
}

static void populate_param_shifts(ModelBuffers *mb) {
    ModelCfg cfg = mb->cfg;
    size_t d = cfg.d;
    size_t df = cfg.d_ffn;
    std::vector<uint32_t> ps(mb->pl.total_params, 0U);
    uint32_t sh_d  = half_depth_shift(cfg.d);
    uint32_t sh_df = half_depth_shift(cfg.d_ffn);
    uint32_t lg_d  = log2_pow2(cfg.d);
    uint32_t lg_df = log2_pow2(cfg.d_ffn);
    uint32_t sh_r  = residual_depth_shift(cfg.L);
    uint32_t s_E    = (cfg.step_policy == 10U) ? sh_r : ((cfg.step_policy == 1U || cfg.step_policy == 5U || cfg.step_policy == 8U || cfg.step_policy == 9U) ? sh_d : 0U);
    uint32_t s_Wout = (cfg.step_policy == 9U || cfg.step_policy == 10U) ? lg_d : s_E;
    uint32_t s_gf   = (cfg.step_policy == 5U || cfg.step_policy == 8U || cfg.step_policy == 9U) ? sh_d : 0U;
    uint32_t s_g    = (cfg.step_policy == 4U) ? sh_r : ((cfg.step_policy == 5U || cfg.step_policy == 8U || cfg.step_policy == 9U) ? (sh_d + sh_r) : 0U);
    uint32_t s_lin = sh_d;
    uint32_t s_wo  = sh_d + sh_r;
    uint32_t s_wd  = sh_df + sh_r;
    if (cfg.step_policy == 1U || cfg.step_policy == 2U || cfg.step_policy == 6U || cfg.step_policy == 7U) {
        s_lin = lg_d; s_wo = lg_d + sh_r; s_wd = lg_df + sh_r;
    } else if (cfg.step_policy == 3U) {
        s_lin = 0U; s_wo = 0U; s_wd = 0U;
    } else if (cfg.step_policy == 4U || cfg.step_policy == 5U) {
        s_lin = sh_d + sh_r; s_wo = sh_d + 2U * sh_r; s_wd = sh_df + 2U * sh_r;
    } else if (cfg.step_policy == 8U || cfg.step_policy == 9U || cfg.step_policy == 10U) {
        s_lin = sh_d; s_wo = sh_d; s_wd = sh_df;
    } else if (cfg.step_policy == 11U) {
        s_E = sh_d; s_Wout = sh_d; s_gf = 0U; s_g = 0U; s_lin = sh_d;
        s_wo = (sh_d > sh_r) ? (sh_d - sh_r) : 0U;
        s_wd = (sh_df > sh_r) ? (sh_df - sh_r) : 0U;
    } else if (cfg.step_policy == 12U) {
        s_E = sh_d + sh_r; s_Wout = sh_d + sh_r; s_gf = sh_d + sh_r; s_g = sh_d + sh_r;
        s_lin = sh_d; s_wo = sh_d + sh_r; s_wd = sh_df + sh_r;
    } else if (cfg.step_policy == 13U) {
        /* Exact Parseval-balanced policy: uniform ΔW_eff = eta / 2^sh_df across all linear/output/norm groups */
        uint32_t sh_wd_diff = (sh_df > sh_d) ? (sh_df - sh_d) : 0U;
        s_wd = 0U;
        s_lin = sh_wd_diff;
        s_wo = sh_wd_diff;
        s_Wout = sh_wd_diff;
        s_E = sh_wd_diff;
        s_g = sh_df;
        s_gf = sh_df;
    }
    uint32_t wd_bit = 0x80000000U;
    for (size_t i = 0U; i < (size_t)cfg.V * d; ++i) ps[mb->pl.off_E + i] = s_E | wd_bit;
    if (cfg.arch_mode >= 2U) {
        for (size_t i = 0U; i < (size_t)cfg.V * d; ++i) ps[mb->pl.off_Wout + i] = s_Wout | wd_bit;
    }
    for (size_t i = 0U; i < d; ++i) ps[mb->pl.off_gf + i] = s_gf;
    for (uint32_t lyr = 0U; lyr < cfg.L; ++lyr) {
        size_t lb = mb->pl.layer_base[lyr];
        for (size_t i = 0U; i < d; ++i) {
            ps[lb + mb->pl.loff_g1 + i] = s_g;
            ps[lb + mb->pl.loff_g2 + i] = s_g;
        }
        for (size_t i = 0U; i < d * d; ++i) {
            ps[lb + mb->pl.loff_wq + i] = s_lin | wd_bit;
            ps[lb + mb->pl.loff_wk + i] = s_lin | wd_bit;
            ps[lb + mb->pl.loff_wv + i] = s_lin | wd_bit;
            ps[lb + mb->pl.loff_wo + i] = s_wo | wd_bit;
        }
        for (size_t i = 0U; i < df * d; ++i) {
            ps[lb + mb->pl.loff_wg + i] = s_lin | wd_bit;
            ps[lb + mb->pl.loff_wu + i] = s_lin | wd_bit;
        }
        for (size_t i = 0U; i < d * df; ++i) {
            ps[lb + mb->pl.loff_wd + i] = s_wd | wd_bit;
        }
    }
    os_cuda_check(cudaMemcpy(mb->param_shifts, ps.data(), mb->pl.total_params * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy param_shifts");
}

static void alloc_model_buffers(CudaCtx *ctx, ModelCfg cfg, uint32_t B_seq,
                                const std::string &phaseFileArg, const std::string &phaseDir,
                                uint32_t need_train, ModelBuffers *mb) {
    mb->cfg = cfg;
    compute_layout(cfg, &mb->pl);
    mb->B_seq = B_seq;
    mb->N_tok = B_seq * cfg.T;
    mb->need_train = need_train;
    size_t N = mb->N_tok;
    size_t d = cfg.d;
    size_t df = cfg.d_ffn;
    size_t P = mb->pl.total_params;

    mb->phase_lut = load_phase_table_dev(phaseFileArg, phaseDir, cfg.T, cfg.d / cfg.H);
    mb->W = dev_alloc_u64(P);
    {
        std::vector<uint64_t> hW(P, 0ULL);
        init_model_weights(cfg, &mb->pl, hW.data());
        os_cuda_check(cudaMemcpy(mb->W, hW.data(), P * sizeof(uint64_t), cudaMemcpyHostToDevice), "copy init W");
    }

    if (need_train != 0U) {
        mb->W_cand = dev_alloc_u64(P);
        mb->G      = dev_alloc_u64(P);
        mb->M_opt  = dev_alloc_u64(P);
        mb->S_opt  = dev_alloc_u64(P);
        mb->D_opt  = dev_alloc_u64(P);
        mb->param_shifts = dev_alloc_u32(P);
        populate_param_shifts(mb);
    } else {
        mb->W_cand = nullptr; mb->G = nullptr; mb->M_opt = nullptr;
        mb->S_opt = nullptr; mb->D_opt = nullptr; mb->param_shifts = nullptr;
    }

    mb->tokens_buf  = dev_alloc_u32(N);
    mb->targets_buf = dev_alloc_u32(N);
    mb->doc_start   = dev_alloc_u32(N);
    mb->occ_start     = dev_alloc_u32((size_t)cfg.V + 1U);
    mb->occ_pos       = dev_alloc_u32(N);
    mb->tgt_occ_start = dev_alloc_u32((size_t)cfg.V + 1U);
    mb->tgt_occ_pos   = dev_alloc_u32(N);
    mb->g_tgt         = dev_alloc_u64(N);
    mb->h_tokens.assign(N, 0U);
    mb->h_targets.assign(N, 0U);
    mb->h_doc_start.assign(N, 0U);
    mb->h_occ_start.assign((size_t)cfg.V + 1U, 0U);
    mb->h_occ_pos.assign(N, 0U);
    mb->h_loss_lo.assign(N, 0ULL);
    mb->h_loss_hi.assign(N, 0ULL);
    mb->h_probs_last.assign(cfg.V, 0ULL);
    mb->h_align_blocks.assign(256U * 4U, 0ULL);

    mb->x_ping = nullptr;
    mb->x_pong = nullptr;
    if (need_train != 0U) {
        if (ctx->use_grad_ckpt != 0U) {
            alloc_layer_acts(&mb->acts[0], cfg, B_seq, N, ctx->use_pos16, 1U);
            for (uint32_t l = 1U; l < cfg.L; ++l) {
                mb->acts[l] = mb->acts[0];
                mb->acts[l].x_in = dev_alloc_u64(N * d);
            }
        } else {
            for (uint32_t l = 0U; l < cfg.L; ++l) {
                alloc_layer_acts(&mb->acts[l], cfg, B_seq, N, ctx->use_pos16, 1U);
            }
        }
    } else {
        mb->x_ping = dev_alloc_u64(N * d);
        mb->x_pong = dev_alloc_u64(N * d);
        alloc_layer_acts(&mb->acts[0], cfg, B_seq, N, ctx->use_pos16, 0U);
        for (uint32_t l = 1U; l < cfg.L; ++l) {
            mb->acts[l] = mb->acts[0];
        }
    }

    mb->x_final = dev_alloc_u64(N * d);
    mb->nf_out  = dev_alloc_u64(N * d);
    mb->nf_raw  = dev_alloc_u64(N * d);
    mb->nf_sabs = dev_alloc_u64(N);
    mb->logits  = dev_alloc_u64(N * cfg.V);
    mb->dlogits = dev_alloc_u64(N * cfg.V);
    mb->loss_lo = dev_alloc_u64(N);
    mb->loss_hi = dev_alloc_u64(N);

    mb->ones_dh = dev_alloc_u64(cfg.d / cfg.H);
    {
        std::vector<uint64_t> odh(cfg.d / cfg.H, U2_UNIT);
        os_cuda_check(cudaMemcpy(mb->ones_dh, odh.data(), odh.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "copy ones_dh");
    }
    mb->ones_d = dev_alloc_u64(cfg.d);
    {
        std::vector<uint64_t> od(cfg.d, U2_UNIT);
        os_cuda_check(cudaMemcpy(mb->ones_d, od.data(), od.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "copy ones_d");
    }
    mb->probs_last = dev_alloc_u64(cfg.V);

    if (need_train != 0U) {
        mb->dx           = dev_alloc_u64(N * d);
        mb->dx_mid       = dev_alloc_u64(N * d);
        mb->dz1          = dev_alloc_u64(N * d);
        mb->dz2_raw      = dev_alloc_u64(N * d);
        mb->dm2          = dev_alloc_u64(N * d);
        mb->dH           = dev_alloc_u64(N * d);
        mb->df_in        = dev_alloc_u64(N * d);
        mb->dn_tmp       = dev_alloc_u64(N * d);
        mb->dg_row       = dev_alloc_u64(N * d);
        mb->df_glu       = dev_alloc_u64(N * df);
        mb->df_gate      = dev_alloc_u64(N * df);
        mb->df_up        = dev_alloc_u64(N * df);
        mb->dQ           = dev_alloc_u64(N * d);
        mb->dK           = dev_alloc_u64(N * d);
        mb->dQ_pre       = dev_alloc_u64(N * d);
        mb->dK_pre       = dev_alloc_u64(N * d);
        mb->dV           = dev_alloc_u64(N * d);
        mb->dO           = dev_alloc_u64(N * d);
        mb->dS_attn      = dev_alloc_u64((size_t)B_seq * cfg.H * cfg.T * cfg.T);
        mb->align_blocks = dev_alloc_u64(256U * 4U);
    } else {
        mb->dx = nullptr; mb->dx_mid = nullptr; mb->dz1 = nullptr; mb->dz2_raw = nullptr;
        mb->dm2 = nullptr; mb->dH = nullptr; mb->df_in = nullptr; mb->dn_tmp = nullptr;
        mb->dg_row = nullptr; mb->df_glu = nullptr; mb->df_gate = nullptr; mb->df_up = nullptr;
        mb->dQ = nullptr; mb->dK = nullptr; mb->dQ_pre = nullptr; mb->dK_pre = nullptr;
        mb->dV = nullptr; mb->dO = nullptr; mb->dS_attn = nullptr; mb->align_blocks = nullptr;
    }

    if (ctx->use_pos16 != 0U) {
        size_t max_w = (cfg.d_ffn > cfg.V) ? cfg.d_ffn : cfg.V;
        if (cfg.d > max_w) max_w = cfg.d;
        size_t max_inner = (cfg.d_ffn > cfg.d) ? cfg.d_ffn : cfg.d;
        size_t max_r = (N > max_w) ? N : max_w;
        size_t n_pad = (N + 31U) & ~(size_t)31U;
        size_t w_pad = (max_w + 31U) & ~(size_t)31U;
        size_t in_pad = (max_inner + 31U) & ~(size_t)31U;
        size_t a_elems = n_pad * w_pad;
        size_t b_elems = in_pad * w_pad;
        if (a_elems < b_elems) a_elems = b_elems;
        ctx->pos_A     = dev_alloc_u16(a_elems);
        ctx->pos_B     = dev_alloc_u16(a_elems);
        ctx->pos_A_hi  = dev_alloc_u32(a_elems >> 2U);
        ctx->pos_A_lo  = dev_alloc_u32(a_elems >> 2U);
        ctx->pos_B_hi  = dev_alloc_u32(a_elems >> 2U);
        ctx->pos_B_lo  = dev_alloc_u32(a_elems >> 2U);
        size_t meta_r = (max_r < 4U) ? 4U : max_r;
        ctx->pos_sumA  = dev_alloc_u32(max_r);
        ctx->pos_sumB  = dev_alloc_u32(max_r);
        ctx->pos_metaA = dev_alloc_u32(meta_r);
        ctx->pos_metaB = dev_alloc_u32(meta_r);
        size_t mat_max = (size_t)cfg.d_ffn * (size_t)cfg.d;
        if ((size_t)cfg.V * (size_t)cfg.d > mat_max) mat_max = (size_t)cfg.V * (size_t)cfg.d;
        ctx->pos_part_cap = 8U * mat_max;
        ctx->pos_part  = dev_alloc_u64(ctx->pos_part_cap);
        size_t attn_vec_elems = N * d;
        size_t attn_mat_elems = (size_t)B_seq * cfg.H * cfg.T * cfg.T;
        size_t attn_rows = (size_t)B_seq * cfg.H * cfg.T;
        ctx->attn_Q_pos  = dev_alloc_u16(attn_vec_elems);
        ctx->attn_K_pos  = dev_alloc_u16(attn_vec_elems);
        ctx->attn_V_pos  = dev_alloc_u16(attn_vec_elems);
        ctx->attn_DO_pos = dev_alloc_u16(attn_vec_elems);
        ctx->attn_DS_pos = dev_alloc_u16(attn_mat_elems);
        ctx->attn_sumQ   = dev_alloc_u32(attn_rows);
        ctx->attn_sumK   = dev_alloc_u32(attn_rows);
        ctx->attn_metaQ  = dev_alloc_u32(4U);
        ctx->attn_metaK  = dev_alloc_u32(4U);
        ctx->attn_metaV  = dev_alloc_u32(4U);
        ctx->attn_metaDO = dev_alloc_u32(4U);
        ctx->attn_metaDS = dev_alloc_u32(4U);
    }
}

/* Dispatch helpers mirroring Metal `phase2_host.m` 1:1 */
static inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}

static void launch_pos16_pack_rows(CudaCtx *ctx, const uint64_t *X, uint32_t R, uint32_t C, uint32_t C_pad,
                                   uint16_t *dstPos, uint32_t *dstHi, uint32_t *dstLo, uint32_t *dstSum, uint32_t *meta) {
    uint64_t tp = prof_begin(ctx);
    bool use_planar = (ctx->use_mma_u8 != 0U && ctx->sm_major >= 8U && dstHi != nullptr && dstLo != nullptr);
    if (ctx->use_pos16 >= 4U) {
        if (use_planar) {
            prod_pos16_pack_rows_perrow_u8<<<dim3(R, 1U, 1U), dim3(256U, 1U, 1U)>>>(
                X, meta, dstHi, dstLo, dstSum, make_cfg6(R, C, C_pad), ctx->err_buf);
        } else {
            prod_pos16_pack_rows_perrow<<<dim3(R, 1U, 1U), dim3(256U, 1U, 1U)>>>(
                X, meta, dstPos, dstSum, make_cfg6(R, C, C_pad), ctx->err_buf);
        }
        prof_end(ctx, tp, &ctx->p_pack_ns);
        return;
    }
    prod_pos16_zero_meta<<<dim3(1U, 1U, 1U), dim3(4U, 1U, 1U)>>>(meta);
    uint32_t total = R * C;
    uint32_t n_tg = (total + 1023U) / 1024U;
    if (n_tg > 256U) n_tg = 256U;
    if (n_tg == 0U) n_tg = 1U;
    prod_pos16_max_bitlen<<<dim3(n_tg, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        X, meta, make_cfg6(total), ctx->err_buf);
    if (use_planar) {
        prod_pos16_pack_rows_u8<<<dim3(R, 1U, 1U), dim3(256U, 1U, 1U)>>>(
            X, meta, dstHi, dstLo, dstSum, make_cfg6(R, C, C_pad), ctx->err_buf);
    } else {
        prod_pos16_pack_rows<<<dim3(R, 1U, 1U), dim3(256U, 1U, 1U)>>>(
            X, meta, dstPos, dstSum, make_cfg6(R, C, C_pad), ctx->err_buf);
    }
    prof_end(ctx, tp, &ctx->p_pack_ns);
}

static void launch_pos16_pack_trans(CudaCtx *ctx, const uint64_t *X, uint32_t R, uint32_t C, uint32_t C_pad,
                                    uint16_t *dstPos, uint32_t *dstHi, uint32_t *dstLo, uint32_t *dstSum, uint32_t *meta,
                                    uint32_t per_row) {
    uint64_t tp = prof_begin(ctx);
    bool use_planar = (ctx->use_mma_u8 != 0U && ctx->sm_major >= 8U && dstHi != nullptr && dstLo != nullptr);
    if (use_planar) {
        uint32_t z_meta = (per_row != 0U) ? R : 4U;
        cudaMemsetAsync(meta, 0, (size_t)z_meta * sizeof(uint32_t), 0);
        cudaMemsetAsync(dstSum, 0, (size_t)R * sizeof(uint32_t), 0);
        if (per_row != 0U) {
            uint32_t gy_c = (C + 255U) / 256U;
            if (gy_c == 0U) gy_c = 1U;
            if (gy_c > 32U) gy_c = 32U;
            prod_pos16_col_max_bitlen<<<dim3(ceil_div_u32(R, 32U), gy_c, 1U), dim3(32U, 8U, 1U)>>>(
                X, meta, make_cfg6(R, C), ctx->err_buf);
        } else {
            uint32_t total = R * C;
            uint32_t n_tg = (total + 1023U) / 1024U;
            if (n_tg > 256U) n_tg = 256U;
            if (n_tg == 0U) n_tg = 1U;
            prod_pos16_max_bitlen<<<dim3(n_tg, 1U, 1U), dim3(256U, 1U, 1U)>>>(
                X, meta, make_cfg6(total), ctx->err_buf);
        }
        prod_pos16_pack_trans_u8<<<dim3(ceil_div_u32(C_pad, 128U), ceil_div_u32(R, 32U), 1U), dim3(32U, 8U, 1U)>>>(
            X, meta, dstHi, dstLo, dstSum, make_cfg6(R, C, C_pad, per_row), ctx->err_buf);
        prof_end(ctx, tp, &ctx->p_pack_ns);
        return;
    }
    prod_pos16_zero_meta<<<dim3(1U, 1U, 1U), dim3(4U, 1U, 1U)>>>(meta);
    uint32_t total = R * C;
    uint32_t n_tg = (total + 1023U) / 1024U;
    if (n_tg > 256U) n_tg = 256U;
    if (n_tg == 0U) n_tg = 1U;
    prod_pos16_max_bitlen<<<dim3(n_tg, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        X, meta, make_cfg6(total), ctx->err_buf);
    prod_pos16_pack_trans<<<dim3((C_pad + 31U) / 32U, (R + 31U) / 32U, 1U), dim3(16U, 16U, 1U)>>>(
        X, meta, dstPos, make_cfg6(R, C, C_pad), ctx->err_buf);
    prod_pos16_rowsum<<<dim3(R, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        (const u16x4_t *)dstPos, dstSum, make_cfg6(R, C_pad));
    prof_end(ctx, tp, &ctx->p_pack_ns);
}

static void launch_pos16_matmul_nt(CudaCtx *ctx, uint64_t *C, uint32_t M, uint32_t N, uint32_t K_pad,
                                   uint32_t extra_sh, uint32_t accum, uint32_t allow_splitk) {
    uint64_t tp = prof_begin(ctx);
    bool use_mma128 = (ctx->use_mma_u8 != 0U && ctx->sm_major >= 8U && ctx->pos_A_hi != nullptr && ctx->pos_B_hi != nullptr);
    uint32_t gx = (N + 63U) / 64U;
    uint32_t gy = use_mma128 ? ((M + 127U) / 128U) : ((M + 63U) / 64U);
    uint32_t S = 1U;
    if (allow_splitk != 0U && ctx->pos_part != nullptr && (size_t)M * (size_t)N * 8U <= ctx->pos_part_cap) {
        uint32_t tiles = gx * gy;
        if (tiles <= 128U && K_pad >= 256U) S = 4U;
        else if (tiles <= 256U && K_pad >= 256U) S = 2U;
    }
    if (S > 1U) {
        if (use_mma128) {
            prod_gemm_nt_pos16_splitk_mma128<<<dim3(gx, gy, S), dim3(256U, 1U, 1U)>>>(
                ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_B_hi, ctx->pos_B_lo, ctx->pos_part, make_cfg6(M, N, K_pad, S));
        } else if (ctx->use_dp4a != 0U) {
            prod_gemm_nt_pos16_splitk_dp4a<<<dim3(gx, gy, S), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)ctx->pos_A, (const u16x4_t *)ctx->pos_B, ctx->pos_part, make_cfg6(M, N, K_pad, S));
        } else {
            prod_gemm_nt_pos16_splitk<<<dim3(gx, gy, S), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)ctx->pos_A, (const u16x4_t *)ctx->pos_B, ctx->pos_part, make_cfg6(M, N, K_pad, S));
        }
        uint32_t bx = (N < 16U) ? N : 16U;
        uint32_t by = (M < 16U) ? M : 16U;
        prod_gemm_pos16_reduce<<<dim3(ceil_div_u32(N, bx), ceil_div_u32(M, by), 1U), dim3(bx, by, 1U)>>>(
            ctx->pos_part, ctx->pos_sumA, ctx->pos_sumB, ctx->pos_metaA, ctx->pos_metaB,
            C, make_cfg6(M, N, K_pad, S, extra_sh, accum), ctx->err_buf);
    } else {
        if (use_mma128) {
            if (K_pad <= 8192U) {
                prod_gemm_nt_pos16_mma128<true><<<dim3(gx, gy, 1U), dim3(256U, 1U, 1U)>>>(
                    ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_B_hi, ctx->pos_B_lo,
                    ctx->pos_sumA, ctx->pos_sumB, ctx->pos_metaA, ctx->pos_metaB,
                    C, make_cfg6(M, N, K_pad, extra_sh, accum), ctx->err_buf);
            } else {
                prod_gemm_nt_pos16_mma128<false><<<dim3(gx, gy, 1U), dim3(256U, 1U, 1U)>>>(
                    ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_B_hi, ctx->pos_B_lo,
                    ctx->pos_sumA, ctx->pos_sumB, ctx->pos_metaA, ctx->pos_metaB,
                    C, make_cfg6(M, N, K_pad, extra_sh, accum), ctx->err_buf);
            }
        } else if (ctx->use_dp4a != 0U) {
            prod_gemm_nt_pos16_dp4a<<<dim3(gx, gy, 1U), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)ctx->pos_A, (const u16x4_t *)ctx->pos_B,
                ctx->pos_sumA, ctx->pos_sumB, ctx->pos_metaA, ctx->pos_metaB,
                C, make_cfg6(M, N, K_pad, extra_sh, accum), ctx->err_buf);
        } else {
            prod_gemm_nt_pos16<<<dim3(gx, gy, 1U), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)ctx->pos_A, (const u16x4_t *)ctx->pos_B,
                ctx->pos_sumA, ctx->pos_sumB, ctx->pos_metaA, ctx->pos_metaB,
                C, make_cfg6(M, N, K_pad, extra_sh, accum), ctx->err_buf);
        }
    }
    prof_end(ctx, tp, &ctx->p_gemm_ns);
}

static void launch_pos16_pack_bthd(CudaCtx *ctx, const uint64_t *X, uint32_t B_seq, uint32_t T, uint32_t H, uint32_t dh,
                                   uint16_t *dstPos, uint32_t *dstSum, uint32_t *meta) {
    prod_pos16_zero_meta<<<dim3(1U, 1U, 1U), dim3(4U, 1U, 1U)>>>(meta);
    uint32_t total = B_seq * T * H * dh;
    uint32_t n_tg = (total + 1023U) / 1024U;
    if (n_tg > 256U) n_tg = 256U;
    if (n_tg == 0U) n_tg = 1U;
    prod_pos16_max_bitlen<<<dim3(n_tg, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        X, meta, make_cfg6(total), ctx->err_buf);
    prod_pos16_pack_bthd<<<dim3(T, H, B_seq), dim3(64U, 1U, 1U)>>>(
        X, meta, dstPos, dstSum, make_cfg6(B_seq, T, H, dh), ctx->err_buf);
}

static void launch_gemm_nt_b24(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    uint32_t gx = (N + 63U) / 64U;
    uint32_t gy = (M + 31U) / 32U;
    prod_gemm_nt_tiled<<<dim3(gx, gy, 1U), dim3(16U, 16U, 1U)>>>(
        A, B, C, make_cfg6(M, N, K, extra_sh, accum), ctx->err_buf);
}

static void launch_gemm_nn_b24(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C,
                               uint32_t M, uint32_t K, uint32_t N, uint32_t extra_sh, uint32_t accum) {
    uint32_t gx = (K + 63U) / 64U;
    uint32_t gy = (M + 31U) / 32U;
    prod_gemm_nn_tiled<<<dim3(gx, gy, 1U), dim3(16U, 16U, 1U)>>>(
        A, B, C, make_cfg6(M, K, N, extra_sh, accum), ctx->err_buf);
}

static void launch_gemm_tn_b24(CudaCtx *ctx, const uint64_t *dC, const uint64_t *A, uint64_t *dW,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    uint32_t gx = (K + 63U) / 64U;
    uint32_t gy = (N + 31U) / 32U;
    prod_gemm_tn_tiled<<<dim3(gx, gy, 1U), dim3(16U, 16U, 1U)>>>(
        dC, A, dW, make_cfg6(M, N, K, extra_sh, accum), ctx->err_buf);
}

static void launch_gemm_nt(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C,
                           uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    if (ctx->use_pos16 != 0U) {
        uint32_t K_pad = (K + 31U) & ~31U;
        uint32_t aflags = (ctx->use_pos16 >= 4U) ? (accum | 6U) : accum;
        launch_pos16_pack_rows(ctx, A, M, K, K_pad, ctx->pos_A, ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_sumA, ctx->pos_metaA);
        launch_pos16_pack_rows(ctx, B, N, K, K_pad, ctx->pos_B, ctx->pos_B_hi, ctx->pos_B_lo, ctx->pos_sumB, ctx->pos_metaB);
        launch_pos16_matmul_nt(ctx, C, M, N, K_pad, extra_sh, aflags, 0U);
        return;
    }
    launch_gemm_nt_b24(ctx, A, B, C, M, N, K, extra_sh, accum);
}

static void launch_gemm_nt_reuseA(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    if (ctx->use_pos16 != 0U) {
        uint32_t K_pad = (K + 31U) & ~31U;
        uint32_t aflags = (ctx->use_pos16 >= 4U) ? (accum | 6U) : accum;
        launch_pos16_pack_rows(ctx, B, N, K, K_pad, ctx->pos_B, ctx->pos_B_hi, ctx->pos_B_lo, ctx->pos_sumB, ctx->pos_metaB);
        launch_pos16_matmul_nt(ctx, C, M, N, K_pad, extra_sh, aflags, 0U);
        return;
    }
    launch_gemm_nt_b24(ctx, A, B, C, M, N, K, extra_sh, accum);
}

static void launch_gemm_nn(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C,
                           uint32_t M, uint32_t K, uint32_t N, uint32_t extra_sh, uint32_t accum) {
    if (ctx->use_pos16 != 0U) {
        uint32_t N_pad = (N + 31U) & ~31U;
        uint32_t prB = (ctx->use_pos16 >= 6U) ? 1U : 0U;
        uint32_t aflags = (prB != 0U) ? (accum | 6U) : ((ctx->use_pos16 >= 4U) ? (accum | 2U) : accum);
        launch_pos16_pack_rows(ctx, A, M, N, N_pad, ctx->pos_A, ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_sumA, ctx->pos_metaA);
        launch_pos16_pack_trans(ctx, B, K, N, N_pad, ctx->pos_B, ctx->pos_B_hi, ctx->pos_B_lo, ctx->pos_sumB, ctx->pos_metaB, prB);
        launch_pos16_matmul_nt(ctx, C, M, K, N_pad, extra_sh, aflags, 0U);
        return;
    }
    launch_gemm_nn_b24(ctx, A, B, C, M, K, N, extra_sh, accum);
}

static void launch_gemm_tn(CudaCtx *ctx, const uint64_t *dC, const uint64_t *A, uint64_t *dW,
                           uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    if (ctx->use_pos16 != 0U) {
        uint32_t M_pad = (M + 31U) & ~31U;
        uint32_t pr = (ctx->use_pos16 >= 6U) ? 1U : 0U;
        uint32_t aflags = (pr != 0U) ? (accum | 6U) : accum;
        launch_pos16_pack_trans(ctx, dC, N, M, M_pad, ctx->pos_A, ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_sumA, ctx->pos_metaA, pr);
        launch_pos16_pack_trans(ctx, A, K, M, M_pad, ctx->pos_B, ctx->pos_B_hi, ctx->pos_B_lo, ctx->pos_sumB, ctx->pos_metaB, pr);
        launch_pos16_matmul_nt(ctx, dW, N, K, M_pad, extra_sh, aflags, 1U);
        return;
    }
    launch_gemm_tn_b24(ctx, dC, A, dW, M, N, K, extra_sh, accum);
}

static void launch_gemm_tn_reuseB(CudaCtx *ctx, const uint64_t *dC, const uint64_t *A, uint64_t *dW,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t extra_sh, uint32_t accum) {
    if (ctx->use_pos16 != 0U) {
        uint32_t M_pad = (M + 31U) & ~31U;
        uint32_t pr = (ctx->use_pos16 >= 6U) ? 1U : 0U;
        uint32_t aflags = (pr != 0U) ? (accum | 6U) : accum;
        launch_pos16_pack_trans(ctx, dC, N, M, M_pad, ctx->pos_A, ctx->pos_A_hi, ctx->pos_A_lo, ctx->pos_sumA, ctx->pos_metaA, pr);
        launch_pos16_matmul_nt(ctx, dW, N, K, M_pad, extra_sh, aflags, 1U);
        return;
    }
    launch_gemm_tn_b24(ctx, dC, A, dW, M, N, K, extra_sh, accum);
}

static void launch_zero(uint64_t *buf, uint32_t n) {
    if (n == 0U) return;
    uint32_t tg = (n < 256U) ? n : 256U;
    prod_zero_u64<<<dim3(ceil_div_u32(n, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(buf, make_cfg6(n));
}

static void launch_copy(const uint64_t *src, uint64_t *dst, uint32_t n) {
    if (n == 0U) return;
    uint32_t tg = (n < 256U) ? n : 256U;
    prod_copy_u64<<<dim3(ceil_div_u32(n, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(src, dst, make_cfg6(n));
}

static void launch_vec_add(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C, uint32_t n) {
    if (n == 0U) return;
    uint32_t tg = (n < 256U) ? n : 256U;
    prod_vec_add<<<dim3(ceil_div_u32(n, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(A, B, C, make_cfg6(n), ctx->err_buf);
}

static void launch_halfone_blend(CudaCtx *ctx, const uint64_t *A, const uint64_t *B, uint64_t *C, uint32_t n) {
    if (n == 0U) return;
    uint32_t tg = (n < 256U) ? n : 256U;
    prod_halfone_blend<<<dim3(ceil_div_u32(n, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(A, B, C, make_cfg6(n), ctx->err_buf);
}

static void launch_add_half(CudaCtx *ctx, const uint64_t *src, uint64_t *dst, uint32_t n) {
    if (n == 0U) return;
    uint32_t tg = (n < 256U) ? n : 256U;
    prod_add_half<<<dim3(ceil_div_u32(n, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(src, dst, make_cfg6(n), ctx->err_buf);
}

static void launch_glu_fwd(CudaCtx *ctx, uint32_t arch_mode, uint32_t use_swiglu,
                           const uint64_t *gate, const uint64_t *up, uint64_t *out, uint32_t n) {
    uint32_t tg = (n < 256U) ? n : 256U;
    dim3 gr(ceil_div_u32(n, tg), 1U, 1U);
    dim3 bl(tg, 1U, 1U);
    if (use_swiglu != 0U) {
        prod_fold_swiglu_fwd<<<gr, bl>>>(gate, up, out, make_cfg6(n), ctx->err_buf);
    } else if (arch_mode >= 1U) {
        prod_fold_glu_fwd<<<gr, bl>>>(gate, up, out, make_cfg6(n), ctx->err_buf);
    } else {
        prod_sft_glu_fwd<<<gr, bl>>>(gate, up, out, make_cfg6(n), ctx->err_buf);
    }
}

static void launch_glu_bwd(CudaCtx *ctx, uint32_t arch_mode, uint32_t use_swiglu,
                           const uint64_t *dy, const uint64_t *gate, const uint64_t *up,
                           uint64_t *dgate, uint64_t *dup, uint32_t n) {
    uint32_t tg = (n < 256U) ? n : 256U;
    dim3 gr(ceil_div_u32(n, tg), 1U, 1U);
    dim3 bl(tg, 1U, 1U);
    if (use_swiglu != 0U) {
        prod_fold_swiglu_bwd<<<gr, bl>>>(dy, gate, up, dgate, dup, make_cfg6(n), ctx->err_buf);
    } else if (arch_mode >= 1U) {
        prod_fold_glu_bwd<<<gr, bl>>>(dy, gate, up, dgate, dup, make_cfg6(n), ctx->err_buf);
    } else {
        prod_sft_glu_bwd<<<gr, bl>>>(dy, gate, up, dgate, dup, make_cfg6(n), ctx->err_buf);
    }
}

static void launch_norm_fwd(CudaCtx *ctx, const uint64_t *x, const uint64_t *gamma,
                            uint64_t *y, uint64_t *y_raw, uint64_t *stat_buf,
                            uint32_t N, uint32_t d, uint32_t use_rms) {
    uint64_t tp = prof_begin(ctx);
    if (use_rms != 0U) {
        prod_rms_norm_fwd<<<dim3(N, 1U, 1U), dim3(64U, 1U, 1U)>>>(
            x, gamma, y, y_raw, stat_buf, make_cfg6(N, d), ctx->err_buf);
    } else {
        prod_l1_norm_fwd<<<dim3(N, 1U, 1U), dim3(64U, 1U, 1U)>>>(
            x, gamma, y, y_raw, stat_buf, make_cfg6(N, d), ctx->err_buf);
    }
    prof_end(ctx, tp, &ctx->p_norm_ns);
}

static void launch_norm_bwd(CudaCtx *ctx, const uint64_t *dy, const uint64_t *y_raw,
                            const uint64_t *gamma, const uint64_t *stat_buf,
                            uint64_t *dx, uint64_t *dg_row, uint64_t *dG_dst,
                            uint32_t N, uint32_t d, uint32_t use_rms, uint32_t write_dgamma) {
    if (use_rms != 0U) {
        prod_rms_norm_bwd<<<dim3(N, 1U, 1U), dim3(64U, 1U, 1U)>>>(
            dy, y_raw, gamma, stat_buf, dx, dg_row, make_cfg6(N, d), ctx->err_buf);
    } else {
        prod_l1_norm_bwd<<<dim3(N, 1U, 1U), dim3(64U, 1U, 1U)>>>(
            dy, y_raw, gamma, stat_buf, dx, dg_row, make_cfg6(N, d), ctx->err_buf);
    }
    if (write_dgamma != 0U) {
        uint32_t tg = (d < 256U) ? d : 256U;
        prod_reduce_rows<<<dim3(ceil_div_u32(d, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(
            dg_row, dG_dst, make_cfg6(N, d, 1U), ctx->err_buf);
    }
}

static void launch_phase_rot(CudaCtx *ctx, uint64_t *X, const uint64_t *lut,
                             uint32_t B_seq, uint32_t T, uint32_t H, uint32_t dh, uint32_t inv) {
    uint32_t P = dh >> 1U;
    uint32_t tgx = (P < 32U) ? P : 32U;
    prod_phase_rot<<<dim3(ceil_div_u32(P, tgx), T * H, B_seq), dim3(tgx, 1U, 1U)>>>(
        X, lut, make_cfg6(B_seq, T, H, dh, inv), ctx->err_buf);
}

static void build_doc_start_and_upload(ModelBuffers *mb) {
    uint32_t T = mb->cfg.T;
    if (mb->cfg.doc_iso == 0U) {
        std::fill(mb->h_doc_start.begin(), mb->h_doc_start.end(), 0U);
    } else {
        for (uint32_t b = 0U; b < mb->B_seq; ++b) {
            size_t base = (size_t)b * (size_t)T;
            uint32_t cur = 0U;
            mb->h_doc_start[base] = 0U;
            for (uint32_t t = 1U; t < T; ++t) {
                if (mb->h_tokens[base + t - 1U] == 260U) cur = t;
                mb->h_doc_start[base + t] = cur;
            }
        }
    }
    os_cuda_check(cudaMemcpy(mb->tokens_buf, mb->h_tokens.data(), (size_t)mb->N_tok * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload tokens");
    os_cuda_check(cudaMemcpy(mb->targets_buf, mb->h_targets.data(), (size_t)mb->N_tok * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload targets");
    os_cuda_check(cudaMemcpy(mb->doc_start, mb->h_doc_start.data(), (size_t)mb->N_tok * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload doc_start");
}

static void build_embed_csr_and_upload(ModelBuffers *mb) {
    uint32_t N = mb->N_tok;
    uint32_t V = mb->cfg.V;
    std::fill(mb->h_occ_start.begin(), mb->h_occ_start.end(), 0U);
    for (uint32_t i = 0U; i < N; ++i) {
        if (mb->h_tokens[i] < V) mb->h_occ_start[mb->h_tokens[i] + 1U] += 1U;
    }
    for (uint32_t v = 0U; v < V; ++v) mb->h_occ_start[v + 1U] += mb->h_occ_start[v];
    std::vector<uint32_t> cursor(mb->h_occ_start.begin(), mb->h_occ_start.begin() + V);
    for (uint32_t i = 0U; i < N; ++i) {
        uint32_t tv = mb->h_tokens[i];
        if (tv < V) {
            mb->h_occ_pos[cursor[tv]] = i;
            cursor[tv] += 1U;
        }
    }
    os_cuda_check(cudaMemcpy(mb->occ_start, mb->h_occ_start.data(), ((size_t)V + 1U) * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload occ_start");
    os_cuda_check(cudaMemcpy(mb->occ_pos, mb->h_occ_pos.data(), (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload occ_pos");
}

static void build_target_csr_and_upload(ModelBuffers *mb) {
    uint32_t N = mb->N_tok;
    uint32_t V = mb->cfg.V;
    std::fill(mb->h_occ_start.begin(), mb->h_occ_start.end(), 0U);
    for (uint32_t i = 0U; i < N; ++i) {
        if (mb->h_targets[i] < V) mb->h_occ_start[mb->h_targets[i] + 1U] += 1U;
    }
    for (uint32_t v = 0U; v < V; ++v) mb->h_occ_start[v + 1U] += mb->h_occ_start[v];
    std::vector<uint32_t> cursor(mb->h_occ_start.begin(), mb->h_occ_start.begin() + V);
    for (uint32_t i = 0U; i < N; ++i) {
        uint32_t tv = mb->h_targets[i];
        if (tv < V) {
            mb->h_occ_pos[cursor[tv]] = i;
            cursor[tv] += 1U;
        }
    }
    os_cuda_check(cudaMemcpy(mb->tgt_occ_start, mb->h_occ_start.data(), ((size_t)V + 1U) * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload tgt_occ_start");
    os_cuda_check(cudaMemcpy(mb->tgt_occ_pos, mb->h_occ_pos.data(), (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload tgt_occ_pos");
}

static void run_layer_forward(CudaCtx *ctx, ModelBuffers *mb, const uint64_t *Wbuf,
                              uint32_t l, uint64_t *cur_x, uint64_t *next_x) {
    ModelCfg cfg = mb->cfg;
    const ParamLayout *pl = &mb->pl;
    LayerActs *a = &mb->acts[l];
    size_t lb = pl->layer_base[l];
    uint32_t B_seq = mb->B_seq;
    uint32_t T = cfg.T;
    uint32_t N = mb->N_tok;
    uint32_t d = cfg.d;
    uint32_t df = cfg.d_ffn;
    uint32_t H = cfg.H;
    uint32_t dh = d / H;
    uint32_t use_rms = (cfg.v21_flags & 1U);
    uint32_t use_swiglu = (cfg.v21_flags & 2U);
    uint32_t uncrushed = (cfg.v21_flags & 4U);
    uint32_t sh_lin = (cfg.arch_mode >= 1U) ? half_depth_shift(d) : 0U;
    uint32_t sh_wo  = (cfg.arch_mode >= 1U) ? (half_depth_shift(d) + ((uncrushed != 0U) ? 0U : residual_depth_shift(cfg.L))) : 0U;
    uint32_t sh_wd  = (cfg.arch_mode >= 1U) ? (half_depth_shift(df) + ((uncrushed != 0U) ? 0U : residual_depth_shift(cfg.L))) : 0U;

    launch_norm_fwd(ctx, cur_x, Wbuf + lb + pl->loff_g1, a->n1, a->n1_raw, a->n1_sabs, N, d, use_rms);

    launch_gemm_nt(ctx, a->n1, Wbuf + lb + pl->loff_wq, a->Q_pre, N, d, d, sh_lin, 0U);
    launch_gemm_nt_reuseA(ctx, a->n1, Wbuf + lb + pl->loff_wk, a->K_pre, N, d, d, sh_lin, 0U);
    launch_gemm_nt_reuseA(ctx, a->n1, Wbuf + lb + pl->loff_wv, a->V, N, d, d, sh_lin, 0U);
    launch_norm_fwd(ctx, a->Q_pre, mb->ones_dh, a->Q, a->Q_raw, a->Q_sabs, N * H, dh, use_rms);
    launch_norm_fwd(ctx, a->K_pre, mb->ones_dh, a->K, a->K_raw, a->K_sabs, N * H, dh, use_rms);
    launch_phase_rot(ctx, a->Q, mb->phase_lut, B_seq, T, H, dh, 0U);
    launch_phase_rot(ctx, a->K, mb->phase_lut, B_seq, T, H, dh, 0U);

    if (ctx->use_pos16 != 0U && ctx->use_pos16 != 5U && a->P_u16 != nullptr &&
        T >= 32U && (T & 31U) == 0U && dh >= 32U && (dh & 31U) == 0U) {
        uint32_t BH = B_seq * H;
        bool attn_mma = (ctx->use_mma_u8 != 0U && ctx->sm_major >= 8U);
        uint64_t ta1 = prof_begin(ctx);
        launch_pos16_pack_bthd(ctx, a->Q, B_seq, T, H, dh, ctx->attn_Q_pos, ctx->attn_sumQ, ctx->attn_metaQ);
        launch_pos16_pack_bthd(ctx, a->K, B_seq, T, H, dh, ctx->attn_K_pos, ctx->attn_sumK, ctx->attn_metaK);
        if (attn_mma) {
            prod_attn_qk_pos16_mma_u8<<<dim3(T / 32U, T / 32U, BH), dim3(128U, 1U, 1U)>>>(
                (const u16x4_t *)ctx->attn_Q_pos, (const u16x4_t *)ctx->attn_K_pos,
                ctx->attn_sumQ, ctx->attn_sumK, ctx->attn_metaQ, ctx->attn_metaK,
                a->R_attn, make_cfg6(BH, T, dh, cfg.score_shift), ctx->err_buf);
        } else {
            prod_attn_qk_pos16<<<dim3(T / 32U, T / 32U, BH), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)ctx->attn_Q_pos, (const u16x4_t *)ctx->attn_K_pos,
                ctx->attn_sumQ, ctx->attn_sumK, ctx->attn_metaQ, ctx->attn_metaK,
                a->R_attn, make_cfg6(BH, T, dh, cfg.score_shift), ctx->err_buf);
        }
        prof_end(ctx, ta1, &ctx->p_attn_mm_ns);
        uint64_t ta2 = prof_begin(ctx);
        prod_attn_softmax_pos16<<<dim3(T, BH, 1U), dim3(64U, 1U, 1U)>>>(
            a->P_attn, a->R_attn, a->P_u16, make_cfg6(BH, T, H), ctx->err_buf, mb->doc_start);
        prof_end(ctx, ta2, &ctx->p_attn_sf_ns);
        uint64_t ta3 = prof_begin(ctx);
        launch_pos16_pack_bthd(ctx, a->V, B_seq, T, H, dh, ctx->attn_V_pos, ctx->attn_sumQ, ctx->attn_metaV);
        if (attn_mma) {
            prod_attn_pv_pos16_mma_u8<<<dim3(dh / 32U, T / 32U, BH), dim3(128U, 1U, 1U)>>>(
                (const u16x4_t *)a->P_u16, (const u16x4_t *)ctx->attn_V_pos, ctx->attn_metaV,
                a->attn_O, make_cfg6(B_seq, T, H, dh), ctx->err_buf);
        } else {
            prod_attn_pv_pos16<<<dim3(dh / 32U, T / 32U, BH), dim3(16U, 16U, 1U)>>>(
                (const u16x4_t *)a->P_u16, (const u16x4_t *)ctx->attn_V_pos, ctx->attn_metaV,
                a->attn_O, make_cfg6(B_seq, T, H, dh), ctx->err_buf);
        }
        prof_end(ctx, ta3, &ctx->p_attn_mm_ns);
    } else {
        prod_causal_attn_fwd<<<dim3(T, H, B_seq), dim3(64U, 1U, 1U)>>>(
            a->Q, a->K, a->V, a->attn_O, a->P_attn, a->R_attn,
            make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf, mb->doc_start);
    }

    launch_gemm_nt(ctx, a->attn_O, Wbuf + lb + pl->loff_wo, a->x_mid, N, d, d, sh_wo, 0U);
    launch_vec_add(ctx, cur_x, a->x_mid, a->x_mid, N * d);

    if (cfg.no_reentry == 0U) {
        uint32_t tgx = (d < 64U) ? d : 64U;
        prod_reentry_btap_fwd<<<dim3(ceil_div_u32(d, tgx), T, B_seq), dim3(tgx, 1U, 1U)>>>(
            a->x_mid, a->H_prev, make_cfg6(B_seq, T, d, 1U), ctx->err_buf, mb->doc_start);
        launch_halfone_blend(ctx, a->x_mid, a->H_prev, a->f1_in, N * d);
        launch_norm_fwd(ctx, a->f1_in, Wbuf + lb + pl->loff_g2, a->f1_n2, a->f1_n2_raw, a->f1_n2_sabs, N, d, use_rms);
    } else {
        launch_norm_fwd(ctx, a->x_mid, Wbuf + lb + pl->loff_g2, a->f1_n2, a->f1_n2_raw, a->f1_n2_sabs, N, d, use_rms);
    }

    launch_gemm_nt(ctx, a->f1_n2, Wbuf + lb + pl->loff_wg, a->f1_gate, N, df, d, sh_lin, 0U);
    launch_gemm_nt_reuseA(ctx, a->f1_n2, Wbuf + lb + pl->loff_wu, a->f1_up, N, df, d, sh_lin, 0U);
    launch_glu_fwd(ctx, cfg.arch_mode, use_swiglu, a->f1_gate, a->f1_up, a->f1_glu, N * df);

    if (ctx->use_pos16 == 2U || ctx->use_pos16 == 3U) {
        launch_gemm_nt_b24(ctx, a->f1_glu, Wbuf + lb + pl->loff_wd, a->z1, N, d, df, sh_wd, 0U);
    } else {
        launch_gemm_nt(ctx, a->f1_glu, Wbuf + lb + pl->loff_wd, a->z1, N, d, df, sh_wd, 0U);
    }

    if (cfg.ffn_acts == 1U) {
        if (next_x != nullptr) launch_vec_add(ctx, a->x_mid, a->z1, next_x, N * d);
    } else {
        launch_halfone_blend(ctx, a->x_mid, a->z1, a->m2, N * d);
        if (cfg.no_reentry == 0U) {
            launch_halfone_blend(ctx, a->m2, a->H_prev, a->f2_in, N * d);
            launch_norm_fwd(ctx, a->f2_in, Wbuf + lb + pl->loff_g2, a->f2_n2, a->f2_n2_raw, a->f2_n2_sabs, N, d, use_rms);
        } else {
            launch_norm_fwd(ctx, a->m2, Wbuf + lb + pl->loff_g2, a->f2_n2, a->f2_n2_raw, a->f2_n2_sabs, N, d, use_rms);
        }
        launch_gemm_nt(ctx, a->f2_n2, Wbuf + lb + pl->loff_wg, a->f2_gate, N, df, d, sh_lin, 0U);
        launch_gemm_nt_reuseA(ctx, a->f2_n2, Wbuf + lb + pl->loff_wu, a->f2_up, N, df, d, sh_lin, 0U);
        launch_glu_fwd(ctx, cfg.arch_mode, use_swiglu, a->f2_gate, a->f2_up, a->f2_glu, N * df);
        if (ctx->use_pos16 == 2U || ctx->use_pos16 == 3U) {
            launch_gemm_nt_b24(ctx, a->f2_glu, Wbuf + lb + pl->loff_wd, a->z2_raw, N, d, df, sh_wd, 0U);
        } else {
            launch_gemm_nt(ctx, a->f2_glu, Wbuf + lb + pl->loff_wd, a->z2_raw, N, d, df, sh_wd, 0U);
        }
        launch_halfone_blend(ctx, a->z1, a->z2_raw, a->z2, N * d);
        if (next_x != nullptr) launch_vec_add(ctx, a->x_mid, a->z2, next_x, N * d);
    }
}

static void run_forward(CudaCtx *ctx, ModelBuffers *mb, const uint64_t *Wbuf,
                        uint32_t compute_grad, uint64_t *out_lo, uint64_t *out_hi) {
    build_doc_start_and_upload(mb);
    ModelCfg cfg = mb->cfg;
    const ParamLayout *pl = &mb->pl;
    uint32_t N = mb->N_tok;
    uint32_t d = cfg.d;
    uint32_t use_rms = (cfg.v21_flags & 1U);
    uint32_t fixed_gf = (cfg.v21_flags & 8U);

    uint64_t *x0_dst = (mb->need_train != 0U) ? mb->acts[0].x_in : mb->x_ping;
    {
        uint32_t tgx = (d < 64U) ? d : 64U;
        prod_embed_fwd<<<dim3(ceil_div_u32(d, tgx), N, 1U), dim3(tgx, 1U, 1U)>>>(
            mb->tokens_buf, Wbuf + pl->off_E, x0_dst, make_cfg6(N, d));
    }

    for (uint32_t l = 0U; l < cfg.L; ++l) {
        uint64_t *cur_x = (mb->need_train != 0U) ? mb->acts[l].x_in : (((l & 1U) == 0U) ? mb->x_ping : mb->x_pong);
        uint64_t *next_x = (l + 1U < cfg.L)
            ? ((mb->need_train != 0U) ? mb->acts[l + 1U].x_in : (((l & 1U) == 0U) ? mb->x_pong : mb->x_ping))
            : mb->x_final;
        run_layer_forward(ctx, mb, Wbuf, l, cur_x, next_x);
    }

    launch_norm_fwd(ctx, mb->x_final, (fixed_gf != 0U) ? mb->ones_d : (Wbuf + pl->off_gf),
                    mb->nf_out, mb->nf_raw, mb->nf_sabs, N, d, use_rms);
    launch_gemm_nt(ctx, mb->nf_out, Wbuf + pl->off_Wout, mb->logits, N, cfg.V, d, cfg.logit_shift, 0U);
    uint64_t tl = prof_begin(ctx);
    prod_loss_and_logit_grad_tg<<<dim3(N, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        mb->logits, mb->targets_buf, mb->dlogits, mb->loss_lo, mb->loss_hi,
        make_cfg6(N, cfg.V, compute_grad), ctx->err_buf);
    prof_end(ctx, tl, &ctx->p_loss_ns);
    sync_and_check("run_forward");

    os_cuda_check(cudaMemcpy(mb->h_loss_lo.data(), mb->loss_lo, (size_t)N * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy loss_lo");
    os_cuda_check(cudaMemcpy(mb->h_loss_hi.data(), mb->loss_hi, (size_t)N * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy loss_hi");
    uint64_t sum_lo = 0ULL;
    uint64_t sum_hi = 0ULL;
    for (uint32_t i = 0U; i < N; ++i) {
        sum_lo += mb->h_loss_lo[i];
        sum_hi += mb->h_loss_hi[i];
    }
    *out_lo = sum_lo / (uint64_t)N;
    *out_hi = (sum_hi + (uint64_t)N - 1ULL) / (uint64_t)N;
}

static void run_backward(CudaCtx *ctx, ModelBuffers *mb, uint32_t zero_grad_first) {
    ModelCfg cfg = mb->cfg;
    const ParamLayout *pl = &mb->pl;
    uint32_t B_seq = mb->B_seq;
    uint32_t T = cfg.T;
    uint32_t N = mb->N_tok;
    uint32_t d = cfg.d;
    uint32_t df = cfg.d_ffn;
    uint32_t H = cfg.H;
    uint32_t dh = d / H;
    uint32_t use_rms = (cfg.v21_flags & 1U);
    uint32_t use_swiglu = (cfg.v21_flags & 2U);
    uint32_t uncrushed = (cfg.v21_flags & 4U);
    uint32_t fixed_gf = (cfg.v21_flags & 8U);
    uint32_t sh_lin = (cfg.arch_mode >= 1U) ? half_depth_shift(d) : 0U;
    uint32_t sh_wo  = (cfg.arch_mode >= 1U) ? (half_depth_shift(d) + ((uncrushed != 0U) ? 0U : residual_depth_shift(cfg.L))) : 0U;
    uint32_t sh_wd  = (cfg.arch_mode >= 1U) ? (half_depth_shift(df) + ((uncrushed != 0U) ? 0U : residual_depth_shift(cfg.L))) : 0U;

    build_embed_csr_and_upload(mb);

    if (zero_grad_first != 0U) {
        launch_zero(mb->G, (uint32_t)pl->total_params);
    }

    if (ctx->use_pos16 >= 7U) {
        build_target_csr_and_upload(mb);
        prod_dlogits_extract_target<<<dim3(ceil_div_u32(N, 256U), 1U, 1U), dim3(256U, 1U, 1U)>>>(
            mb->dlogits, mb->targets_buf, mb->g_tgt, make_cfg6(N, cfg.V));
        launch_gemm_nn(ctx, mb->dlogits, mb->W + pl->off_Wout, mb->dn_tmp, N, d, cfg.V, cfg.logit_shift, 0U);
        prod_wout_dx_add_target<<<dim3(ceil_div_u32(d, 32U), ceil_div_u32(N, 8U), 1U), dim3(32U, 8U, 1U)>>>(
            mb->g_tgt, mb->targets_buf, mb->W + pl->off_Wout, mb->dn_tmp, make_cfg6(N, cfg.V, d, cfg.logit_shift), ctx->err_buf);
        launch_gemm_tn(ctx, mb->dlogits, mb->nf_out, mb->G + pl->off_Wout, N, cfg.V, d, cfg.logit_shift, 1U);
        prod_wout_dw_add_target_csr<<<dim3(ceil_div_u32(d, 32U), ceil_div_u32(cfg.V, 8U), 1U), dim3(32U, 8U, 1U)>>>(
            mb->tgt_occ_start, mb->tgt_occ_pos, mb->g_tgt, mb->nf_out, mb->G + pl->off_Wout, make_cfg6(cfg.V, d, cfg.logit_shift), ctx->err_buf);
    } else if (ctx->use_pos16 >= 6U) {
        launch_gemm_nn(ctx, mb->dlogits, mb->W + pl->off_Wout, mb->dn_tmp, N, d, cfg.V, cfg.logit_shift, 0U);
        launch_gemm_tn(ctx, mb->dlogits, mb->nf_out, mb->G + pl->off_Wout, N, cfg.V, d, cfg.logit_shift, 1U);
    } else {
        launch_gemm_nn_b24(ctx, mb->dlogits, mb->W + pl->off_Wout, mb->dn_tmp, N, d, cfg.V, cfg.logit_shift, 0U);
        launch_gemm_tn_b24(ctx, mb->dlogits, mb->nf_out, mb->G + pl->off_Wout, N, cfg.V, d, cfg.logit_shift, 1U);
    }

    launch_norm_bwd(ctx, mb->dn_tmp, mb->nf_raw,
                    (fixed_gf != 0U) ? mb->ones_d : (mb->W + pl->off_gf), mb->nf_sabs,
                    mb->dx, mb->dg_row, mb->G + pl->off_gf, N, d, use_rms, (fixed_gf != 0U) ? 0U : 1U);

    for (uint32_t rev = 0U; rev < cfg.L; ++rev) {
        uint32_t l = (cfg.L - 1U) - rev;
        LayerActs *a = &mb->acts[l];
        size_t lb = pl->layer_base[l];

        if (ctx->use_grad_ckpt != 0U && rev > 0U) {
            run_layer_forward(ctx, mb, mb->W, l, a->x_in, nullptr);
        }

        launch_copy(mb->dx, mb->dx_mid, N * d);
        launch_zero(mb->dH, N * d);

        if (cfg.ffn_acts == 1U) {
            launch_copy(mb->dx, mb->dz1, N * d);
        } else {
            launch_zero(mb->dz1, N * d);
            launch_zero(mb->dz2_raw, N * d);
            launch_add_half(ctx, mb->dx, mb->dz1, N * d);
            launch_add_half(ctx, mb->dx, mb->dz2_raw, N * d);

            if (ctx->use_pos16 == 2U || ctx->use_pos16 == 3U) {
                launch_gemm_nn_b24(ctx, mb->dz2_raw, mb->W + lb + pl->loff_wd, mb->df_glu, N, df, d, sh_wd, 0U);
            } else {
                launch_gemm_nn(ctx, mb->dz2_raw, mb->W + lb + pl->loff_wd, mb->df_glu, N, df, d, sh_wd, 0U);
            }
            if (ctx->use_pos16 >= 2U && ctx->use_pos16 <= 5U) {
                launch_gemm_tn_b24(ctx, mb->dz2_raw, a->f2_glu, mb->G + lb + pl->loff_wd, N, d, df, sh_wd, 1U);
            } else {
                launch_gemm_tn(ctx, mb->dz2_raw, a->f2_glu, mb->G + lb + pl->loff_wd, N, d, df, sh_wd, 1U);
            }
            launch_glu_bwd(ctx, cfg.arch_mode, use_swiglu, mb->df_glu, a->f2_gate, a->f2_up, mb->df_gate, mb->df_up, N * df);
            if (ctx->use_pos16 == 3U) {
                launch_gemm_nn_b24(ctx, mb->df_gate, mb->W + lb + pl->loff_wg, mb->dn_tmp, N, d, df, sh_lin, 0U);
                launch_gemm_nn_b24(ctx, mb->df_up, mb->W + lb + pl->loff_wu, mb->dn_tmp, N, d, df, sh_lin, 1U);
                launch_gemm_tn_b24(ctx, mb->df_gate, a->f2_n2, mb->G + lb + pl->loff_wg, N, df, d, sh_lin, 1U);
                launch_gemm_tn_b24(ctx, mb->df_up, a->f2_n2, mb->G + lb + pl->loff_wu, N, df, d, sh_lin, 1U);
            } else {
                launch_gemm_nn(ctx, mb->df_gate, mb->W + lb + pl->loff_wg, mb->dn_tmp, N, d, df, sh_lin, 0U);
                launch_gemm_nn(ctx, mb->df_up, mb->W + lb + pl->loff_wu, mb->dn_tmp, N, d, df, sh_lin, 1U);
                launch_gemm_tn(ctx, mb->df_gate, a->f2_n2, mb->G + lb + pl->loff_wg, N, df, d, sh_lin, 1U);
                launch_gemm_tn_reuseB(ctx, mb->df_up, a->f2_n2, mb->G + lb + pl->loff_wu, N, df, d, sh_lin, 1U);
            }
            launch_norm_bwd(ctx, mb->dn_tmp, a->f2_n2_raw, mb->W + lb + pl->loff_g2, a->f2_n2_sabs,
                            mb->df_in, mb->dg_row, mb->G + lb + pl->loff_g2, N, d, use_rms, 1U);
            if (cfg.no_reentry == 0U) {
                launch_zero(mb->dm2, N * d);
                launch_add_half(ctx, mb->df_in, mb->dm2, N * d);
                launch_add_half(ctx, mb->df_in, mb->dH, N * d);
                launch_add_half(ctx, mb->dm2, mb->dx_mid, N * d);
                launch_add_half(ctx, mb->dm2, mb->dz1, N * d);
            } else {
                launch_add_half(ctx, mb->df_in, mb->dx_mid, N * d);
                launch_add_half(ctx, mb->df_in, mb->dz1, N * d);
            }
        }

        if (ctx->use_pos16 == 2U || ctx->use_pos16 == 3U) {
            launch_gemm_nn_b24(ctx, mb->dz1, mb->W + lb + pl->loff_wd, mb->df_glu, N, df, d, sh_wd, 0U);
        } else {
            launch_gemm_nn(ctx, mb->dz1, mb->W + lb + pl->loff_wd, mb->df_glu, N, df, d, sh_wd, 0U);
        }
        if (ctx->use_pos16 >= 2U && ctx->use_pos16 <= 5U) {
            launch_gemm_tn_b24(ctx, mb->dz1, a->f1_glu, mb->G + lb + pl->loff_wd, N, d, df, sh_wd, 1U);
        } else {
            launch_gemm_tn(ctx, mb->dz1, a->f1_glu, mb->G + lb + pl->loff_wd, N, d, df, sh_wd, 1U);
        }
        launch_glu_bwd(ctx, cfg.arch_mode, use_swiglu, mb->df_glu, a->f1_gate, a->f1_up, mb->df_gate, mb->df_up, N * df);
        if (ctx->use_pos16 == 3U) {
            launch_gemm_nn_b24(ctx, mb->df_gate, mb->W + lb + pl->loff_wg, mb->dn_tmp, N, d, df, sh_lin, 0U);
            launch_gemm_nn_b24(ctx, mb->df_up, mb->W + lb + pl->loff_wu, mb->dn_tmp, N, d, df, sh_lin, 1U);
            launch_gemm_tn_b24(ctx, mb->df_gate, a->f1_n2, mb->G + lb + pl->loff_wg, N, df, d, sh_lin, 1U);
            launch_gemm_tn_b24(ctx, mb->df_up, a->f1_n2, mb->G + lb + pl->loff_wu, N, df, d, sh_lin, 1U);
        } else {
            launch_gemm_nn(ctx, mb->df_gate, mb->W + lb + pl->loff_wg, mb->dn_tmp, N, d, df, sh_lin, 0U);
            launch_gemm_nn(ctx, mb->df_up, mb->W + lb + pl->loff_wu, mb->dn_tmp, N, d, df, sh_lin, 1U);
            launch_gemm_tn(ctx, mb->df_gate, a->f1_n2, mb->G + lb + pl->loff_wg, N, df, d, sh_lin, 1U);
            launch_gemm_tn_reuseB(ctx, mb->df_up, a->f1_n2, mb->G + lb + pl->loff_wu, N, df, d, sh_lin, 1U);
        }
        launch_norm_bwd(ctx, mb->dn_tmp, a->f1_n2_raw, mb->W + lb + pl->loff_g2, a->f1_n2_sabs,
                        mb->df_in, mb->dg_row, mb->G + lb + pl->loff_g2, N, d, use_rms, 1U);

        if (cfg.no_reentry == 0U) {
            launch_add_half(ctx, mb->df_in, mb->dx_mid, N * d);
            launch_add_half(ctx, mb->df_in, mb->dH, N * d);
            uint32_t tgx = (d < 64U) ? d : 64U;
            prod_reentry_btap_bwd<<<dim3(ceil_div_u32(d, tgx), T, B_seq), dim3(tgx, 1U, 1U)>>>(
                mb->dH, mb->dx_mid, make_cfg6(B_seq, T, d, 1U), ctx->err_buf, mb->doc_start);
        } else {
            launch_vec_add(ctx, mb->dx_mid, mb->df_in, mb->dx_mid, N * d);
        }

        launch_gemm_nn(ctx, mb->dx_mid, mb->W + lb + pl->loff_wo, mb->dO, N, d, d, sh_wo, 0U);
        launch_gemm_tn(ctx, mb->dx_mid, a->attn_O, mb->G + lb + pl->loff_wo, N, d, d, sh_wo, 1U);

        if (ctx->use_pos16 != 0U && ctx->use_pos16 != 5U && a->P_u16 != nullptr &&
            T >= 32U && (T & 31U) == 0U && dh >= 32U && (dh & 31U) == 0U) {
            uint32_t BH = B_seq * H;
            bool attn_mma = (ctx->use_mma_u8 != 0U && ctx->sm_major >= 8U);
            uint64_t tb1 = prof_begin(ctx);
            launch_pos16_pack_bthd(ctx, mb->dO, B_seq, T, H, dh, ctx->attn_DO_pos, ctx->attn_sumQ, ctx->attn_metaDO);
            launch_pos16_pack_bthd(ctx, a->V, B_seq, T, H, dh, ctx->attn_V_pos, ctx->attn_sumK, ctx->attn_metaV);
            if (attn_mma) {
                prod_attn_qk_pos16_mma_u8<<<dim3(T / 32U, T / 32U, BH), dim3(128U, 1U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DO_pos, (const u16x4_t *)ctx->attn_V_pos,
                    ctx->attn_sumQ, ctx->attn_sumK, ctx->attn_metaDO, ctx->attn_metaV,
                    mb->dS_attn, make_cfg6(BH, T, dh, 0U), ctx->err_buf);
            } else {
                prod_attn_qk_pos16<<<dim3(T / 32U, T / 32U, BH), dim3(16U, 16U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DO_pos, (const u16x4_t *)ctx->attn_V_pos,
                    ctx->attn_sumQ, ctx->attn_sumK, ctx->attn_metaDO, ctx->attn_metaV,
                    mb->dS_attn, make_cfg6(BH, T, dh, 0U), ctx->err_buf);
            }
            prof_end(ctx, tb1, &ctx->p_attn_mm_ns);
            uint64_t tb2 = prof_begin(ctx);
            prod_pos16_zero_meta<<<dim3(1U, 1U, 1U), dim3(4U, 1U, 1U)>>>(ctx->attn_metaDS);
            prod_attn_ds_pos16<<<dim3(T, BH, 1U), dim3(64U, 1U, 1U)>>>(
                a->P_attn, a->R_attn, mb->dS_attn, ctx->attn_metaDS, make_cfg6(BH, T, H), ctx->err_buf, mb->doc_start);
            prod_attn_pack_ds_pos16<<<dim3(T, BH, 1U), dim3(64U, 1U, 1U)>>>(
                mb->dS_attn, ctx->attn_metaDS, ctx->attn_DS_pos, make_cfg6(BH, T), ctx->err_buf);
            prof_end(ctx, tb2, &ctx->p_attn_sf_ns);
            uint64_t tb3 = prof_begin(ctx);
            launch_pos16_pack_bthd(ctx, a->K, B_seq, T, H, dh, ctx->attn_K_pos, ctx->attn_sumK, ctx->attn_metaK);
            if (attn_mma) {
                prod_attn_bwd_dq_pos16_mma_u8<<<dim3(dh / 32U, T / 32U, BH), dim3(128U, 1U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DS_pos, (const u16x4_t *)ctx->attn_K_pos,
                    ctx->attn_metaDS, ctx->attn_metaK, mb->dQ, make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf);
            } else {
                prod_attn_bwd_dq_pos16<<<dim3(dh / 32U, T / 32U, BH), dim3(16U, 16U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DS_pos, (const u16x4_t *)ctx->attn_K_pos,
                    ctx->attn_metaDS, ctx->attn_metaK, mb->dQ, make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf);
            }
            launch_pos16_pack_bthd(ctx, a->Q, B_seq, T, H, dh, ctx->attn_Q_pos, ctx->attn_sumQ, ctx->attn_metaQ);
            if (attn_mma) {
                prod_attn_bwd_kv_pos16_mma_u8<<<dim3(dh / 32U, T / 32U, BH), dim3(128U, 1U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DS_pos, (const u16x4_t *)a->P_u16,
                    (const u16x4_t *)ctx->attn_Q_pos, (const u16x4_t *)ctx->attn_DO_pos,
                    ctx->attn_metaDS, ctx->attn_metaQ, ctx->attn_metaDO,
                    mb->dK, mb->dV, make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf);
            } else {
                prod_attn_bwd_kv_pos16<<<dim3(dh / 32U, T / 32U, BH), dim3(16U, 16U, 1U)>>>(
                    (const u16x4_t *)ctx->attn_DS_pos, (const u16x4_t *)a->P_u16,
                    (const u16x4_t *)ctx->attn_Q_pos, (const u16x4_t *)ctx->attn_DO_pos,
                    ctx->attn_metaDS, ctx->attn_metaQ, ctx->attn_metaDO,
                    mb->dK, mb->dV, make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf);
            }
            prof_end(ctx, tb3, &ctx->p_attn_mm_ns);
        } else {
            prod_causal_attn_bwd_q<<<dim3(T, H, B_seq), dim3(64U, 1U, 1U)>>>(
                a->Q, a->K, a->V, mb->dO, a->P_attn, a->R_attn, mb->dS_attn, mb->dQ,
                make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf, mb->doc_start);
            uint32_t tgx = (dh < 64U) ? dh : 64U;
            prod_causal_attn_bwd_kv<<<dim3(ceil_div_u32(dh, tgx), T, B_seq * H), dim3(tgx, 1U, 1U)>>>(
                a->Q, mb->dO, a->P_attn, mb->dS_attn, mb->dK, mb->dV,
                make_cfg6(B_seq, T, H, dh, cfg.score_shift), ctx->err_buf);
        }

        launch_phase_rot(ctx, mb->dQ, mb->phase_lut, B_seq, T, H, dh, 1U);
        launch_phase_rot(ctx, mb->dK, mb->phase_lut, B_seq, T, H, dh, 1U);
        launch_norm_bwd(ctx, mb->dQ, a->Q_raw, mb->ones_dh, a->Q_sabs, mb->dQ_pre, mb->dg_row, nullptr, N * H, dh, use_rms, 0U);
        launch_norm_bwd(ctx, mb->dK, a->K_raw, mb->ones_dh, a->K_sabs, mb->dK_pre, mb->dg_row, nullptr, N * H, dh, use_rms, 0U);

        launch_gemm_nn(ctx, mb->dQ_pre, mb->W + lb + pl->loff_wq, mb->dn_tmp, N, d, d, sh_lin, 0U);
        launch_gemm_nn(ctx, mb->dK_pre, mb->W + lb + pl->loff_wk, mb->dn_tmp, N, d, d, sh_lin, 1U);
        launch_gemm_nn(ctx, mb->dV, mb->W + lb + pl->loff_wv, mb->dn_tmp, N, d, d, sh_lin, 1U);
        launch_gemm_tn(ctx, mb->dQ_pre, a->n1, mb->G + lb + pl->loff_wq, N, d, d, sh_lin, 1U);
        launch_gemm_tn_reuseB(ctx, mb->dK_pre, a->n1, mb->G + lb + pl->loff_wk, N, d, d, sh_lin, 1U);
        launch_gemm_tn_reuseB(ctx, mb->dV, a->n1, mb->G + lb + pl->loff_wv, N, d, d, sh_lin, 1U);

        launch_norm_bwd(ctx, mb->dn_tmp, a->n1_raw, mb->W + lb + pl->loff_g1, a->n1_sabs,
                        mb->dx, mb->dg_row, mb->G + lb + pl->loff_g1, N, d, use_rms, 1U);
        launch_vec_add(ctx, mb->dx, mb->dx_mid, mb->dx, N * d);
    }

    {
        uint32_t tgx = (d < 64U) ? d : 64U;
        prod_embed_bwd_indexed<<<dim3(ceil_div_u32(d, tgx), cfg.V, 1U), dim3(tgx, 1U, 1U)>>>(
            mb->occ_start, mb->occ_pos, mb->dx, mb->G + pl->off_E, make_cfg6(cfg.V, d), ctx->err_buf);
    }
    sync_and_check("run_backward");
}

static void launch_opt_dir(CudaCtx *ctx, ModelBuffers *mb, uint32_t step_num, uint32_t restart_only) {
    uint32_t P = (uint32_t)mb->pl.total_params;
    uint32_t tg = (P < 256U) ? P : 256U;
    prod_l1_ema_dir<<<dim3(ceil_div_u32(P, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(
        mb->G, mb->M_opt, mb->S_opt, mb->D_opt,
        make_cfg6(P, mb->cfg.opt_mode, mb->cfg.k1, mb->cfg.k2, step_num, restart_only), ctx->err_buf);
    sync_and_check("prod_l1_ema_dir");
}

static uint32_t compute_optimizer_direction(CudaCtx *ctx, ModelBuffers *mb, uint32_t step_num) {
    uint32_t P = (uint32_t)mb->pl.total_params;
    uint32_t tg = (P < 256U) ? P : 256U;
    prod_l1_ema_dir<<<dim3(ceil_div_u32(P, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(
        mb->G, mb->M_opt, mb->S_opt, mb->D_opt,
        make_cfg6(P, mb->cfg.opt_mode, mb->cfg.k1, mb->cfg.k2, step_num, 0U), ctx->err_buf);
    prod_dot_align<<<dim3(256U, 1U, 1U), dim3(256U, 1U, 1U)>>>(
        mb->G, mb->D_opt, mb->param_shifts, mb->align_blocks, make_cfg6(P), ctx->err_buf);
    sync_and_check("compute_opt_dir");

    os_cuda_check(cudaMemcpy(mb->h_align_blocks.data(), mb->align_blocks, 256U * 4U * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy align");
    __uint128_t held = 0U;
    __uint128_t ret = 0U;
    for (uint32_t b = 0U; b < 256U; ++b) {
        held += (((__uint128_t)mb->h_align_blocks[b * 4U + 1U]) << 64U) | (__uint128_t)mb->h_align_blocks[b * 4U + 0U];
        ret  += (((__uint128_t)mb->h_align_blocks[b * 4U + 3U]) << 64U) | (__uint128_t)mb->h_align_blocks[b * 4U + 2U];
    }
    if (held > ret) return 0U;
    launch_opt_dir(ctx, mb, step_num, 1U);
    return 1U;
}

static void apply_candidate_step(CudaCtx *ctx, ModelBuffers *mb, uint64_t *W_dst, uint32_t k_shift) {
    uint32_t P = (uint32_t)mb->pl.total_params;
    uint32_t tg = (P < 256U) ? P : 256U;
    prod_apply_dyadic_step<<<dim3(ceil_div_u32(P, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(
        mb->W, mb->D_opt, W_dst, mb->param_shifts, make_cfg6(P, k_shift, mb->cfg.wd_off), ctx->err_buf);
    sync_and_check("apply_candidate_step");
}

/* Exact zero-axiom `UnisonV2.Core.CosineSchedule.dyadicScheduleQ` in pure unsigned arithmetic */
static uint32_t dyadic_hermite_schedule_q24(uint32_t eta_min, uint32_t eta_max,
                                            uint32_t warmup_steps, uint32_t total_steps, uint32_t t) {
    if (eta_max <= eta_min) return eta_min;
    uint64_t span = (uint64_t)(eta_max - eta_min);
    if (t < warmup_steps) {
        return eta_min + (uint32_t)(((__uint128_t)span * (__uint128_t)t) / (__uint128_t)warmup_steps);
    }
    if (t <= total_steps) {
        if (total_steps <= warmup_steps) return eta_min;
        uint64_t D = (uint64_t)(total_steps - warmup_steps);
        uint64_t k = (uint64_t)(t - warmup_steps);
        uint64_t r = D - k;
        __uint128_t h_num = (__uint128_t)r * (__uint128_t)r * (__uint128_t)(D + 2ULL * k);
        __uint128_t h_den = (__uint128_t)D * (__uint128_t)D * (__uint128_t)D;
        return eta_min + (uint32_t)(((__uint128_t)span * h_num) / h_den);
    }
    return eta_min;
}

static void apply_hermite_step_q24(CudaCtx *ctx, ModelBuffers *mb, uint64_t *W_dst, uint32_t eta_q24) {
    uint32_t P = (uint32_t)mb->pl.total_params;
    uint32_t tg = (P < 256U) ? P : 256U;
    prod_apply_dyadic_step_q24<<<dim3(ceil_div_u32(P, tg), 1U, 1U), dim3(tg, 1U, 1U)>>>(
        mb->W, mb->D_opt, W_dst, mb->param_shifts, make_cfg6(P, eta_q24, mb->cfg.wd_off), ctx->err_buf);
    sync_and_check("apply_hermite_step_q24");
}

static void load_batch_from_stream(ModelBuffers *mb, const uint32_t *stream, size_t stream_len,
                                   uint64_t seq_cursor, uint32_t seq_stride = 0U) {
    uint32_t T = mb->cfg.T;
    uint32_t stride = (seq_stride > 0U) ? seq_stride : T;
    size_t num_seqs = (seq_stride > 0U)
        ? (stream_len / (size_t)stride)
        : ((stream_len > (size_t)T) ? ((stream_len - 1U) / (size_t)T) : 1U);
    if (num_seqs == 0U) num_seqs = 1U;
    for (uint32_t b = 0U; b < mb->B_seq; ++b) {
        size_t sidx = (size_t)((seq_cursor + (uint64_t)b) % (uint64_t)num_seqs);
        size_t pos = sidx * (size_t)stride;
        for (uint32_t t = 0U; t < T; ++t) {
            mb->h_tokens[(size_t)b * T + t] = stream[pos + t];
            mb->h_targets[(size_t)b * T + t] = stream[pos + t + 1U];
        }
    }
}

static void save_checkpoint(const std::string &path, ModelBuffers *mb, uint32_t step_num, uint32_t k_star) {
    uint64_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = U2_MAGIC;
    hdr[1] = mb->cfg.d;
    hdr[2] = mb->cfg.L;
    hdr[3] = mb->cfg.H;
    hdr[4] = mb->cfg.d_ffn;
    hdr[5] = mb->cfg.T;
    hdr[6] = mb->cfg.V;
    hdr[7] = mb->cfg.score_shift;
    hdr[8] = mb->cfg.logit_shift;
    hdr[9] = (uint64_t)(mb->cfg.opt_mode & 0xFFU)
           | ((uint64_t)(mb->cfg.arch_mode & 0xFFU) << 8U)
           | ((uint64_t)((mb->cfg.ffn_acts == 1U) ? 1U : 0U) << 16U)
           | ((uint64_t)(mb->cfg.wd_off & 0xFFU) << 24U)
           | ((uint64_t)(mb->cfg.doc_iso & 0xFFU) << 32U)
           | ((uint64_t)(mb->cfg.no_reentry & 0xFFU) << 40U)
           | ((uint64_t)(mb->cfg.v21_flags & 0xFFU) << 48U);
    hdr[10] = mb->cfg.k1;
    hdr[11] = mb->cfg.k2;
    hdr[12] = step_num;
    hdr[13] = k_star;
    hdr[14] = (uint64_t)mb->pl.total_params;
    hdr[15] = (uint64_t)mb->cfg.step_policy;

    size_t bytes = mb->pl.total_params * sizeof(uint64_t);
    std::vector<uint8_t> hW(bytes, 0U);
    std::vector<uint8_t> hM(bytes, 0U);
    std::vector<uint8_t> hS(bytes, 0U);
    os_cuda_check(cudaMemcpy(hW.data(), mb->W, bytes, cudaMemcpyDeviceToHost), "ckpt copy W");
    if (mb->M_opt != nullptr) os_cuda_check(cudaMemcpy(hM.data(), mb->M_opt, bytes, cudaMemcpyDeviceToHost), "ckpt copy M");
    if (mb->S_opt != nullptr) os_cuda_check(cudaMemcpy(hS.data(), mb->S_opt, bytes, cudaMemcpyDeviceToHost), "ckpt copy S");
    if (!os_write_file_atomic(path, (const uint8_t *)hdr, sizeof(hdr), hW.data(), hM.data(), hS.data(), bytes)) {
        os_write_err("WARN: save_checkpoint failed for " + path + "\n");
    }
}

static bool load_checkpoint_bytes(const std::string &path, ModelCfg *cfg_out, uint32_t *step_out,
                                  uint32_t *kstar_out, std::vector<uint8_t> &raw_out) {
    if (!os_read_file_bytes(path, raw_out) || raw_out.size() < 16U * sizeof(uint64_t)) return false;
    const uint64_t *hdr = (const uint64_t *)raw_out.data();
    if (hdr[0] != U2_MAGIC) return false;
    cfg_out->d = (uint32_t)hdr[1];
    cfg_out->L = (uint32_t)hdr[2];
    cfg_out->H = (uint32_t)hdr[3];
    cfg_out->d_ffn = (uint32_t)hdr[4];
    cfg_out->T = (uint32_t)hdr[5];
    cfg_out->V = (uint32_t)hdr[6];
    cfg_out->score_shift = (uint32_t)hdr[7];
    cfg_out->logit_shift = (uint32_t)hdr[8];
    cfg_out->opt_mode = (uint32_t)(hdr[9] & 0xFFULL);
    cfg_out->arch_mode = (uint32_t)((hdr[9] >> 8U) & 0xFFULL);
    cfg_out->ffn_acts = (((hdr[9] >> 16U) & 0xFFULL) == 1ULL) ? 1U : 2U;
    cfg_out->wd_off = (uint32_t)((hdr[9] >> 24U) & 0xFFULL);
    cfg_out->doc_iso = (uint32_t)((hdr[9] >> 32U) & 0xFFULL);
    cfg_out->no_reentry = (uint32_t)((hdr[9] >> 40U) & 0xFFULL);
    cfg_out->v21_flags = (uint32_t)((hdr[9] >> 48U) & 0xFFULL);
    cfg_out->zero_init_proj = 0U;
    cfg_out->k1 = (uint32_t)hdr[10];
    cfg_out->k2 = (uint32_t)hdr[11];
    *step_out = (uint32_t)hdr[12];
    *kstar_out = (uint32_t)hdr[13];
    cfg_out->step_policy = (uint32_t)hdr[15];
    return true;
}

static uint32_t find_closed_cycle(const uint32_t *seq, uint32_t len, uint32_t cand) {
    if (len >= 3U && seq[len - 1U] == cand && seq[len - 2U] == cand && seq[len - 3U] == cand) {
        return 1U;
    }
    uint32_t next_len = len + 1U;
    uint32_t max_p = next_len / 2U;
    for (uint32_t p = 2U; p <= max_p; ++p) {
        bool match = true;
        for (uint32_t k = 0U; k < p; ++k) {
            uint32_t a = (k == 0U) ? cand : seq[len - k];
            uint32_t idx2 = next_len - 1U - p - k;
            uint32_t b = seq[idx2];
            if (a != b) { match = false; break; }
        }
        if (match) return p;
    }
    return 0U;
}

static void run_generate(CudaCtx *ctx, ModelBuffers *mb, const uint32_t *prompt, uint32_t prompt_len,
                         uint32_t max_new, uint32_t eos_id, std::vector<uint32_t> &out_ids) {
    uint32_t T = mb->cfg.T;
    uint32_t V = mb->cfg.V;
    std::vector<uint32_t> seq(prompt, prompt + prompt_len);
    out_ids.clear();

    for (uint32_t step = 0U; step < max_new; ++step) {
        uint32_t cur_len = (uint32_t)seq.size();
        uint32_t start = (cur_len > T) ? (cur_len - T) : 0U;
        uint32_t ctx_len = cur_len - start;
        std::fill(mb->h_tokens.begin(), mb->h_tokens.end(), 0U);
        std::fill(mb->h_targets.begin(), mb->h_targets.end(), 0U);
        for (uint32_t i = 0U; i < ctx_len; ++i) mb->h_tokens[i] = seq[start + i];

        uint64_t dummy_lo = 0ULL; uint64_t dummy_hi = 0ULL;
        run_forward(ctx, mb, mb->W, 0U, &dummy_lo, &dummy_hi);

        uint32_t last_pos = (ctx_len > 0U) ? (ctx_len - 1U) : 0U;
        prod_last_token_probs<<<dim3(1U, 1U, 1U), dim3(1U, 1U, 1U)>>>(
            mb->logits + (size_t)last_pos * (size_t)V, mb->probs_last, make_cfg6(V), ctx->err_buf);
        sync_and_check("last_probs");
        os_cuda_check(cudaMemcpy(mb->h_probs_last.data(), mb->probs_last, (size_t)V * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy probs");

        uint32_t raw_id = 0U;
        uint64_t raw_mass = mb->h_probs_last[0];
        for (uint32_t v = 1U; v < V; ++v) {
            if (mb->h_probs_last[v] > raw_mass) { raw_mass = mb->h_probs_last[v]; raw_id = v; }
        }
        uint32_t sel_id = raw_id;
        if (find_closed_cycle(seq.data(), cur_len, raw_id) != 0U) {
            bool found = false;
            uint32_t best_id = 0U;
            uint64_t best_m = 0ULL;
            for (uint32_t v = 0U; v < V; ++v) {
                if (find_closed_cycle(seq.data(), cur_len, v) == 0U) {
                    if (!found || mb->h_probs_last[v] > best_m) {
                        found = true; best_m = mb->h_probs_last[v]; best_id = v;
                    }
                }
            }
            if (found) sel_id = best_id;
        }
        seq.push_back(sel_id);
        out_ids.push_back(sel_id);
        if (sel_id == eos_id) break;
    }
}

static uint32_t parse_v21_flags(const CliArgs &args, uint32_t base_flags) {
    uint32_t f = base_flags;
    if (os_has_flag(args, "--rms-norm")) {
        if (os_parse_u32(os_get_arg(args, "--rms-norm", "0")) != 0U) f |= 1U; else f &= ~1U;
    }
    if (os_has_flag(args, "--fold-swiglu")) {
        if (os_parse_u32(os_get_arg(args, "--fold-swiglu", "0")) != 0U) f |= 2U; else f &= ~2U;
    }
    if (os_has_flag(args, "--uncrushed-res")) {
        if (os_parse_u32(os_get_arg(args, "--uncrushed-res", "0")) != 0U) f |= 4U; else f &= ~4U;
    }
    if (os_has_flag(args, "--fixed-gf")) {
        if (os_parse_u32(os_get_arg(args, "--fixed-gf", "0")) != 0U) f |= 8U; else f &= ~8U;
    }
    return f;
}

static uint32_t run_app(const CliArgs &args) {
    if (args.items.size() < 2U) {
        os_write_err("Usage: unison_cuda --bench|--train|--eval-only|--score-rows|--interactive-gen|--generate|--grad-check|--check-doc-iso|--check-v21-parity ...\n");
        return 1U;
    }
    std::string phaseFileArg = os_get_arg(args, "--phase-table-bin", "");
    std::string phaseDir     = os_get_arg(args, "--phase-dir", "unison_v2/cuda/phase_tables");

    CudaCtx ctx;
    init_cuda_ctx(&ctx);
    ctx.use_pos16     = os_parse_u32(os_get_arg(args, "--pos16", "0"));
    ctx.use_dp4a      = os_parse_u32(os_get_arg(args, "--dp4a", "0"));
    ctx.use_mma_u8    = os_parse_u32(os_get_arg(args, "--mma-u8", "0"));
    ctx.use_grad_ckpt = os_parse_u32(os_get_arg(args, "--grad-ckpt", "0"));

    if (os_has_flag(args, "--check-mma-parity")) {
        if (ctx.sm_major < 8U) {
            os_write_err("ERR: --check-mma-parity requires sm_80+ (detected sm_major=" + os_u64_str(ctx.sm_major) + ")\n");
            return 1U;
        }
        /* 1. Direct non-multiple-of-128 GEMM test (S=1 and Split-K) comparing scalar pos16 vs planar mma128 */
        const uint32_t M = 137U, N = 263U, K = 1024U, K_pad = 1024U;
        uint64_t *dA = dev_alloc_u64((size_t)M * K);
        uint64_t *dB = dev_alloc_u64((size_t)N * K);
        uint64_t *dC_ref = dev_alloc_u64((size_t)M * N);
        uint64_t *dC_mma = dev_alloc_u64((size_t)M * N);
        uint64_t *dC_sk  = dev_alloc_u64((size_t)M * N);
        std::vector<uint64_t> hA((size_t)M * K, 0ULL), hB((size_t)N * K, 0ULL);
        for (size_t i = 0U; i < hA.size(); ++i) {
            uint64_t m = (((uint64_t)i * 2654435761ULL) ^ ((uint64_t)i >> 5U)) & 0x3FFFFFFULL;
            hA[i] = ((i & 3U) == 1U && m != 0ULL) ? (U2_SIGN64 | m) : m;
        }
        for (size_t i = 0U; i < hB.size(); ++i) {
            uint64_t m = (((uint64_t)i * 2246822519ULL + 17ULL) ^ ((uint64_t)i >> 3U)) & 0x3FFFFFFULL;
            hB[i] = ((i % 5U) == 2U && m != 0ULL) ? (U2_SIGN64 | m) : m;
        }
        os_cuda_check(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "mma dA");
        os_cuda_check(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "mma dB");

        ctx.use_pos16 = 5U;
        ctx.pos_A     = dev_alloc_u16((size_t)M * K_pad);
        ctx.pos_B     = dev_alloc_u16((size_t)N * K_pad);
        ctx.pos_A_hi  = dev_alloc_u32(((size_t)M * K_pad) >> 2U);
        ctx.pos_A_lo  = dev_alloc_u32(((size_t)M * K_pad) >> 2U);
        ctx.pos_B_hi  = dev_alloc_u32(((size_t)N * K_pad) >> 2U);
        ctx.pos_B_lo  = dev_alloc_u32(((size_t)N * K_pad) >> 2U);
        ctx.pos_sumA  = dev_alloc_u32(M);
        ctx.pos_sumB  = dev_alloc_u32(N);
        ctx.pos_metaA = dev_alloc_u32(M + 4U);
        ctx.pos_metaB = dev_alloc_u32(N + 4U);
        ctx.pos_part_cap = 8U * (size_t)M * (size_t)N;
        ctx.pos_part  = dev_alloc_u64(ctx.pos_part_cap);

        ctx.use_dp4a = 0U; ctx.use_mma_u8 = 0U;
        launch_pos16_pack_rows(&ctx, dA, M, K, K_pad, ctx.pos_A, ctx.pos_A_hi, ctx.pos_A_lo, ctx.pos_sumA, ctx.pos_metaA);
        launch_pos16_pack_rows(&ctx, dB, N, K, K_pad, ctx.pos_B, ctx.pos_B_hi, ctx.pos_B_lo, ctx.pos_sumB, ctx.pos_metaB);
        launch_pos16_matmul_nt(&ctx, dC_ref, M, N, K_pad, 5U, 6U, 0U);

        ctx.use_dp4a = 0U; ctx.use_mma_u8 = 1U;
        launch_pos16_pack_rows(&ctx, dA, M, K, K_pad, ctx.pos_A, ctx.pos_A_hi, ctx.pos_A_lo, ctx.pos_sumA, ctx.pos_metaA);
        launch_pos16_pack_rows(&ctx, dB, N, K, K_pad, ctx.pos_B, ctx.pos_B_hi, ctx.pos_B_lo, ctx.pos_sumB, ctx.pos_metaB);
        launch_pos16_matmul_nt(&ctx, dC_mma, M, N, K_pad, 5U, 6U, 0U);
        launch_pos16_matmul_nt(&ctx, dC_sk,  M, N, K_pad, 5U, 6U, 1U);
        sync_and_check("check_mma_gemm");

        std::vector<uint64_t> hRef((size_t)M * N), hMma((size_t)M * N), hSk((size_t)M * N);
        os_cuda_check(cudaMemcpy(hRef.data(), dC_ref, hRef.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma hRef");
        os_cuda_check(cudaMemcpy(hMma.data(), dC_mma, hMma.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma hMma");
        os_cuda_check(cudaMemcpy(hSk.data(),  dC_sk,  hSk.size()  * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma hSk");
        uint64_t gemm_diffs = 0ULL, splitk_diffs = 0ULL;
        for (size_t i = 0U; i < hRef.size(); ++i) {
            if (hRef[i] != hMma[i]) gemm_diffs += 1ULL;
            if (hRef[i] != hSk[i])  splitk_diffs += 1ULL;
        }

        /* 2. Full mini-Transformer forward + backward parity with pos16=4 (tests mma128 GEMMs + ALL 4 mma_u8 attention kernels!) */
        ModelCfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.d = 128U; cfg.L = 2U; cfg.H = 4U; cfg.d_ffn = 256U; cfg.T = 32U; cfg.V = 256U;
        cfg.score_shift = qk_score_shift(cfg.d / cfg.H);
        cfg.logit_shift = half_depth_shift(cfg.d);
        cfg.opt_mode = 3U; cfg.k1 = 3U; cfg.k2 = 5U; cfg.step_policy = 3U;
        cfg.arch_mode = 3U; cfg.ffn_acts = 1U; cfg.zero_init_proj = 0U; cfg.wd_off = 4U;
        cfg.doc_iso = 1U; cfg.no_reentry = 1U; cfg.v21_flags = 15U;
        ctx.use_pos16 = 4U; ctx.use_grad_ckpt = 0U;
        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, 4U, phaseFileArg, phaseDir, 1U, &mb);
        for (uint32_t i = 0U; i < mb.N_tok; ++i) {
            mb.h_tokens[i] = (i * 131U + 7U) % cfg.V;
            mb.h_targets[i] = ((i + 1U) * 131U + 7U) % cfg.V;
        }
        uint64_t lo0 = 0ULL, hi0 = 0ULL, lo1 = 0ULL, hi1 = 0ULL;
        ctx.use_dp4a = 0U; ctx.use_mma_u8 = 0U;
        run_forward(&ctx, &mb, mb.W, 1U, &lo0, &hi0);
        run_backward(&ctx, &mb, 1U);
        std::vector<uint64_t> gRef(mb.pl.total_params);
        os_cuda_check(cudaMemcpy(gRef.data(), mb.G, gRef.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gRef");

        ctx.use_dp4a = 0U; ctx.use_mma_u8 = 1U;
        run_forward(&ctx, &mb, mb.W, 1U, &lo1, &hi1);
        run_backward(&ctx, &mb, 1U);
        std::vector<uint64_t> gMma(mb.pl.total_params);
        os_cuda_check(cudaMemcpy(gMma.data(), mb.G, gMma.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gMma");
        uint64_t grad_diffs = 0ULL;
        for (size_t i = 0U; i < gRef.size(); ++i) {
            if (gRef[i] != gMma[i]) grad_diffs += 1ULL;
        }
        uint64_t loss_diffs = ((lo0 != lo1) ? 1ULL : 0ULL) + ((hi0 != hi1) ? 1ULL : 0ULL);

        /* 3. Exact 0-bit parity of --grad-ckpt 1 vs 0 on pos16=6 + pos16=7 exact target-split verification */
        ctx.use_pos16 = 0U; ctx.use_mma_u8 = 0U; ctx.use_grad_ckpt = 0U;
        uint64_t lo0b = 0ULL, hi0b = 0ULL;
        run_forward(&ctx, &mb, mb.W, 1U, &lo0b, &hi0b);
        run_backward(&ctx, &mb, 1U);
        size_t wout_n = (size_t)cfg.V * (size_t)cfg.d;
        std::vector<uint64_t> gWoutB24(wout_n);
        os_cuda_check(cudaMemcpy(gWoutB24.data(), mb.G + mb.pl.off_Wout, wout_n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gWoutB24");

        ctx.use_pos16 = 6U; ctx.use_mma_u8 = 1U; ctx.use_grad_ckpt = 0U;
        uint64_t lo6a = 0ULL, hi6a = 0ULL, lo6b = 0ULL, hi6b = 0ULL;
        run_forward(&ctx, &mb, mb.W, 1U, &lo6a, &hi6a);
        run_backward(&ctx, &mb, 1U);
        std::vector<uint64_t> gP6(mb.pl.total_params);
        os_cuda_check(cudaMemcpy(gP6.data(), mb.G, gP6.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gP6");

        ctx.use_grad_ckpt = 1U;
        ModelBuffers mbC;
        alloc_model_buffers(&ctx, cfg, 4U, phaseFileArg, phaseDir, 1U, &mbC);
        mbC.h_tokens = mb.h_tokens; mbC.h_targets = mb.h_targets;
        run_forward(&ctx, &mbC, mbC.W, 1U, &lo6b, &hi6b);
        run_backward(&ctx, &mbC, 1U);
        std::vector<uint64_t> gCk(mbC.pl.total_params);
        os_cuda_check(cudaMemcpy(gCk.data(), mbC.G, gCk.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gCk");
        uint64_t ckpt_grad_diffs = 0ULL;
        for (size_t i = 0U; i < gP6.size(); ++i) {
            if (gP6[i] != gCk[i]) ckpt_grad_diffs += 1ULL;
        }
        uint64_t ckpt_loss_diffs = ((lo6a != lo6b) ? 1ULL : 0ULL) + ((hi6a != hi6b) ? 1ULL : 0ULL);

        /* 3b. pos16=7 exact target-split W_out backward: 0-bit grad_ckpt parity + Q24 error vs exact b24 */
        ctx.use_pos16 = 7U; ctx.use_mma_u8 = 1U; ctx.use_grad_ckpt = 0U;
        uint64_t lo7a = 0ULL, hi7a = 0ULL, lo7b = 0ULL, hi7b = 0ULL;
        run_forward(&ctx, &mb, mb.W, 1U, &lo7a, &hi7a);
        run_backward(&ctx, &mb, 1U);
        std::vector<uint64_t> gP7(mb.pl.total_params);
        os_cuda_check(cudaMemcpy(gP7.data(), mb.G, gP7.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gP7");

        ctx.use_grad_ckpt = 1U;
        run_forward(&ctx, &mbC, mbC.W, 1U, &lo7b, &hi7b);
        run_backward(&ctx, &mbC, 1U);
        std::vector<uint64_t> gP7c(mbC.pl.total_params);
        os_cuda_check(cudaMemcpy(gP7c.data(), mbC.G, gP7c.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "mma gP7c");
        uint64_t p7_ckpt_grad_diffs = 0ULL;
        for (size_t i = 0U; i < gP7.size(); ++i) {
            if (gP7[i] != gP7c[i]) p7_ckpt_grad_diffs += 1ULL;
        }
        uint64_t p7_ckpt_loss_diffs = ((lo7a != lo7b) ? 1ULL : 0ULL) + ((hi7a != hi7b) ? 1ULL : 0ULL);

        auto dp64_abs_diff = [](uint64_t a, uint64_t b) -> uint64_t {
            uint32_t da = (uint32_t)(a >> 63U), db = (uint32_t)(b >> 63U);
            uint64_t ma = a & UNISON_MAG64, mbv = b & UNISON_MAG64;
            if (da == db) return (ma >= mbv) ? (ma - mbv) : (mbv - ma);
            return ma + mbv;
        };
        uint64_t p6_wout_max = 0ULL, p7_wout_max = 0ULL;
        uint64_t p6_wout_sum = 0ULL, p7_wout_sum = 0ULL;
        for (size_t i = 0U; i < wout_n; ++i) {
            uint64_t ref = gWoutB24[i];
            uint64_t e6 = dp64_abs_diff(gP6[mb.pl.off_Wout + i], ref);
            uint64_t e7 = dp64_abs_diff(gP7[mb.pl.off_Wout + i], ref);
            if (e6 > p6_wout_max) p6_wout_max = e6;
            if (e7 > p7_wout_max) p7_wout_max = e7;
            p6_wout_sum += e6;
            p7_wout_sum += e7;
        }

        /* 4. Pure-SFT Hermite smooth cosine schedule smoke check (5 steps, step_policy=13, pos16=7, grad_ckpt=1, ef=0) */
        for (uint32_t s = 1U; s <= 5U; ++s) {
            run_forward(&ctx, &mbC, mbC.W, 1U, &lo7b, &hi7b);
            run_backward(&ctx, &mbC, 1U);
            launch_opt_dir(&ctx, &mbC, s, 0U);
            uint32_t eta_q24 = dyadic_hermite_schedule_q24(1007U, 10066U, 2U, 5U, s);
            apply_hermite_step_q24(&ctx, &mbC, mbC.W, eta_q24);
        }
        sync_and_check("check_hermite_smoke");

        uint32_t ef = read_err_flags(&ctx);
        os_write_out("MMA_PARITY_DONE device=" + ctx.dev_name +
                     " sm_major=" + os_u64_str(ctx.sm_major) +
                     " gemm_diffs=" + os_u64_str(gemm_diffs) +
                     " splitk_diffs=" + os_u64_str(splitk_diffs) +
                     " attn_loss_diffs=" + os_u64_str(loss_diffs) +
                     " attn_grad_diffs=" + os_u64_str(grad_diffs) +
                     " ckpt_loss_diffs=" + os_u64_str(ckpt_loss_diffs) +
                     " ckpt_grad_diffs=" + os_u64_str(ckpt_grad_diffs) +
                     " p7_ckpt_loss_diffs=" + os_u64_str(p7_ckpt_loss_diffs) +
                     " p7_ckpt_grad_diffs=" + os_u64_str(p7_ckpt_grad_diffs) +
                     " p6_wout_max=" + os_u64_str(p6_wout_max) +
                     " p7_wout_max=" + os_u64_str(p7_wout_max) +
                     " p6_wout_sum=" + os_u64_str(p6_wout_sum) +
                     " p7_wout_sum=" + os_u64_str(p7_wout_sum) +
                     " total_grads=" + os_u64_str(gRef.size()) +
                     " hermite_p7_step5_loss=[" + os_q40_decimal6(lo7b) + "," + os_q40_decimal6(hi7b) + "]" +
                     " ef=" + os_u64_str(ef) + "\n");
        return (ef == 0U && gemm_diffs == 0ULL && splitk_diffs == 0ULL &&
                loss_diffs == 0ULL && grad_diffs == 0ULL &&
                ckpt_loss_diffs == 0ULL && ckpt_grad_diffs == 0ULL &&
                p7_ckpt_loss_diffs == 0ULL && p7_ckpt_grad_diffs == 0ULL) ? 0U : 1U;
    }

    if (os_has_flag(args, "--check-v21-parity")) {
        const uint32_t R = 4U, D = 16U;
        uint64_t *bx = dev_alloc_u64(R * D);
        uint64_t *bg = dev_alloc_u64(D);
        uint64_t *by = dev_alloc_u64(R * D);
        uint64_t *byr = dev_alloc_u64(R * D);
        uint64_t *br = dev_alloc_u64(R);
        std::vector<uint64_t> px(R * D, 0ULL);
        std::vector<uint64_t> pg(D, 0ULL);
        for (uint32_t c = 0U; c < D; ++c) {
            pg[c] = (c % 3U == 0U) ? U2_UNIT : ((c % 3U == 1U) ? (U2_UNIT + (c * 1048576ULL)) : (U2_SIGN64 | (U2_UNIT >> 1U)));
        }
        px[1U * D + 7U] = 1ULL;
        for (uint32_t c = 0U; c < D; ++c) {
            uint64_t m = ((uint64_t)(c + 1U)) * 3141592ULL;
            px[2U * D + c] = ((c & 1U) != 0U) ? (U2_SIGN64 | m) : m;
            uint64_t lm = ((uint64_t)(c + 1U)) * (1ULL << 31U);
            px[3U * D + c] = ((c % 3U == 0U) ? U2_SIGN64 : 0ULL) | lm;
        }
        os_cuda_check(cudaMemcpy(bx, px.data(), px.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 bx");
        os_cuda_check(cudaMemcpy(bg, pg.data(), pg.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 bg");

        uint64_t *sg = dev_alloc_u64(D);
        uint64_t *su = dev_alloc_u64(D);
        uint64_t *sy = dev_alloc_u64(D);
        std::vector<uint64_t> psg(D, 0ULL);
        std::vector<uint64_t> psu(D, 0ULL);
        for (uint32_t c = 0U; c < D; ++c) {
            if (c == 0U) { psg[c] = 0ULL; psu[c] = U2_UNIT; }
            else if (c == 1U) { psg[c] = U2_UNIT; psu[c] = 0ULL; }
            else {
                uint64_t gm = ((uint64_t)c * 7340032ULL) + 12345ULL;
                uint64_t um = ((uint64_t)(D - c) * 5242880ULL) + 54321ULL;
                psg[c] = ((c & 1U) != 0U) ? (U2_SIGN64 | gm) : gm;
                psu[c] = ((c & 2U) != 0U) ? (U2_SIGN64 | um) : um;
            }
        }
        os_cuda_check(cudaMemcpy(sg, psg.data(), D * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 sg");
        os_cuda_check(cudaMemcpy(su, psu.data(), D * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 su");

        const uint32_t L2N = 8U;
        uint64_t *og = dev_alloc_u64(L2N);
        uint64_t *om = dev_alloc_u64(L2N);
        uint64_t *os_d = dev_alloc_u64(L2N);
        uint64_t *od = dev_alloc_u64(L2N);
        uint64_t s_init[8] = {0ULL, 16777216ULL, 16777216ULL, 16777216ULL, 1ULL, 100000000ULL, 10000000000ULL, 123456789ULL};
        uint64_t g_init[8] = {33554432ULL, 0ULL, 16777216ULL, 33554432ULL, 1ULL, 5000000ULL, 50000000000ULL, 987654321ULL};
        std::vector<uint64_t> pog(L2N, 0ULL), pom(L2N, 0ULL), pos_h(L2N, 0ULL);
        for (uint32_t i = 0U; i < L2N; ++i) {
            pos_h[i] = s_init[i];
            pog[i] = ((i & 1U) != 0U && g_init[i] != 0ULL) ? (U2_SIGN64 | g_init[i]) : g_init[i];
        }
        os_cuda_check(cudaMemcpy(og, pog.data(), L2N * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 og");
        os_cuda_check(cudaMemcpy(om, pom.data(), L2N * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 om");
        os_cuda_check(cudaMemcpy(os_d, pos_h.data(), L2N * sizeof(uint64_t), cudaMemcpyHostToDevice), "v21 os");

        launch_norm_fwd(&ctx, bx, bg, by, byr, br, R, D, 1U);
        launch_glu_fwd(&ctx, 3U, 2U, sg, su, sy, D);
        prod_l1_ema_dir<<<dim3(1U, 1U, 1U), dim3(L2N, 1U, 1U)>>>(
            og, om, os_d, od, make_cfg6(L2N, 3U, 3U, 5U, 2U, 0U), ctx.err_buf);
        sync_and_check("check_v21_parity");

        std::vector<uint64_t> py(R * D, 0ULL), pr(R, 0ULL), psy(D, 0ULL), pos_out(L2N, 0ULL);
        os_cuda_check(cudaMemcpy(py.data(), by, R * D * sizeof(uint64_t), cudaMemcpyDeviceToHost), "v21 py");
        os_cuda_check(cudaMemcpy(pr.data(), br, R * sizeof(uint64_t), cudaMemcpyDeviceToHost), "v21 pr");
        os_cuda_check(cudaMemcpy(psy.data(), sy, D * sizeof(uint64_t), cudaMemcpyDeviceToHost), "v21 psy");
        os_cuda_check(cudaMemcpy(pos_out.data(), os_d, L2N * sizeof(uint64_t), cudaMemcpyDeviceToHost), "v21 pos_out");

        std::string s = "GAMMA";
        for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(pg[c]);
        s += "\n";
        for (uint32_t r = 0U; r < R; ++r) {
            s += "RMS_X " + os_u64_str(r);
            for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(px[r * D + c]);
            s += "\nRMS_Y " + os_u64_str(r) + " " + os_u64_str(pr[r]);
            for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(py[r * D + c]);
            s += "\n";
        }
        s += "SWIGLU_IN";
        for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(psg[c]);
        for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(psu[c]);
        s += "\nSWIGLU_OUT";
        for (uint32_t c = 0U; c < D; ++c) s += " " + os_u64_str(psy[c]);
        s += "\n";
        for (uint32_t i = 0U; i < L2N; ++i) {
            s += "L2ADAM " + os_u64_str(i) + " " + os_u64_str(s_init[i]) + " " + os_u64_str(g_init[i]) + " " + os_u64_str(pos_out[i]) + "\n";
        }
        uint32_t ef = read_err_flags(&ctx);
        s += "V21_PARITY_GPU_DONE ef=" + os_u64_str(ef) + "\n";
        os_write_out(s);
        return (ef == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--check-doc-iso")) {
        ctx.use_pos16 = 0U;
        ModelCfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.d = 64U; cfg.L = 2U; cfg.H = 2U; cfg.d_ffn = 128U; cfg.T = 32U; cfg.V = 272U;
        cfg.score_shift = qk_score_shift(cfg.d / cfg.H);
        cfg.logit_shift = half_depth_shift(cfg.d);
        cfg.opt_mode = 1U; cfg.k1 = 2U; cfg.k2 = 4U; cfg.step_policy = 8U;
        cfg.arch_mode = 2U; cfg.ffn_acts = 1U; cfg.zero_init_proj = 0U; cfg.wd_off = 0U;
        cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", "1"));
        cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));
        cfg.v21_flags = parse_v21_flags(args, 0U);
        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, 1U, phaseFileArg, phaseDir, 0U, &mb);
        std::vector<uint64_t> hW(mb.pl.total_params, 0ULL);
        os_cuda_check(cudaMemcpy(hW.data(), mb.W, hW.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "dociso read W");
        for (size_t i = 0U; i < mb.pl.total_params; ++i) {
            uint64_t hmix = ((uint64_t)i * 2654435761ULL) ^ ((uint64_t)i >> 7U);
            uint64_t delta_mag = (hmix & 0xFFFFFULL) + 1U;
            uint64_t delta = ((hmix & (1ULL << 21U)) != 0ULL) ? (U2_SIGN64 | delta_mag) : delta_mag;
            hW[i] = host_dp64_add(hW[i], delta);
        }
        os_cuda_check(cudaMemcpy(mb.W, hW.data(), hW.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "dociso write W");
        for (uint32_t i = 0U; i < 10U; ++i) mb.h_tokens[i] = 10U + i * 7U;
        mb.h_tokens[10U] = 260U;
        for (uint32_t i = 11U; i < cfg.T; ++i) mb.h_tokens[i] = 50U + ((i - 11U) * 9U) % 180U;
        for (uint32_t i = 0U; i < cfg.T; ++i) mb.h_targets[i] = (i + 1U < cfg.T) ? mb.h_tokens[i + 1U] : 260U;
        uint64_t loA = 0ULL, hiA = 0ULL;
        run_forward(&ctx, &mb, mb.W, 0U, &loA, &hiA);
        std::vector<uint64_t> logitsA((size_t)cfg.T * (size_t)cfg.V, 0ULL);
        std::vector<uint64_t> logitsB((size_t)cfg.T * (size_t)cfg.V, 0ULL);
        os_cuda_check(cudaMemcpy(logitsA.data(), mb.logits, logitsA.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy logitsA");

        for (uint32_t i = 0U; i < 10U; ++i) mb.h_tokens[i] = 200U - i * 11U;
        mb.h_tokens[10U] = 260U;
        for (uint32_t i = 0U; i < cfg.T; ++i) mb.h_targets[i] = (i + 1U < cfg.T) ? mb.h_tokens[i + 1U] : 260U;
        uint64_t loB = 0ULL, hiB = 0ULL;
        run_forward(&ctx, &mb, mb.W, 0U, &loB, &hiB);
        os_cuda_check(cudaMemcpy(logitsB.data(), mb.logits, logitsB.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "copy logitsB");

        uint64_t diff_docB = 0ULL;
        for (uint32_t t = 11U; t < cfg.T; ++t) {
            for (uint32_t v = 0U; v < cfg.V; ++v) {
                size_t idx = (size_t)t * (size_t)cfg.V + (size_t)v;
                if (logitsA[idx] != logitsB[idx]) diff_docB += 1ULL;
            }
        }
        uint32_t ef = read_err_flags(&ctx);
        os_write_out("DOC_ISO_CHECK doc_iso=" + os_u64_str(cfg.doc_iso) +
                     " no_reentry=" + os_u64_str(cfg.no_reentry) +
                     " docB_logit_diffs=" + os_u64_str(diff_docB) +
                     " ef=" + os_u64_str(ef) + "\n");
        return (ef == 0U && ((cfg.doc_iso != 0U && diff_docB == 0ULL) || (cfg.doc_iso == 0U && diff_docB > 0ULL))) ? 0U : 1U;
    }

    if (os_has_flag(args, "--grad-check")) {
        ModelCfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.d = 64U; cfg.L = 2U; cfg.H = 2U; cfg.d_ffn = 128U; cfg.T = 32U; cfg.V = 272U;
        cfg.score_shift = qk_score_shift(cfg.d / cfg.H);
        cfg.logit_shift = half_depth_shift(cfg.d);
        cfg.opt_mode = 1U;
        cfg.k1 = bit_floor_log2(2U * cfg.L - 1U) + 1U;
        cfg.k2 = 2U * cfg.k1;
        cfg.step_policy = 1U;
        cfg.arch_mode   = os_parse_u32(os_get_arg(args, "--arch-v2", "2"));
        cfg.ffn_acts    = os_parse_u32(os_get_arg(args, "--ffn-acts", "1"));
        cfg.zero_init_proj = 0U;
        cfg.wd_off      = 0U;
        cfg.doc_iso     = os_parse_u32(os_get_arg(args, "--doc-iso", "0"));
        cfg.no_reentry  = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));
        cfg.v21_flags   = parse_v21_flags(args, (cfg.arch_mode >= 3U) ? 15U : 0U);
        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, 2U, phaseFileArg, phaseDir, 1U, &mb);

        size_t P = mb.pl.total_params;
        std::vector<uint64_t> hW(P, 0ULL);
        os_cuda_check(cudaMemcpy(hW.data(), mb.W, P * sizeof(uint64_t), cudaMemcpyDeviceToHost), "gc read W");
        for (size_t i = 0U; i < P; ++i) {
            uint64_t hmix = ((uint64_t)i * 2654435761ULL) ^ ((uint64_t)i >> 7U);
            uint64_t delta_mag = (hmix & 0xFFFFFULL) + 1U;
            uint64_t delta = ((hmix & (1ULL << 21U)) != 0ULL) ? (U2_SIGN64 | delta_mag) : delta_mag;
            hW[i] = host_dp64_add(hW[i], delta);
        }
        os_cuda_check(cudaMemcpy(mb.W, hW.data(), P * sizeof(uint64_t), cudaMemcpyHostToDevice), "gc write W");

        for (uint32_t i = 0U; i < mb.N_tok; ++i) {
            mb.h_tokens[i] = (i * 17U + 3U) % 256U;
            mb.h_targets[i] = (i * 23U + 11U) % 256U;
        }
        mb.h_tokens[5U] = 260U; mb.h_tokens[15U] = 260U;
        mb.h_tokens[cfg.T + 7U] = 260U; mb.h_tokens[cfg.T + 19U] = 260U;

        uint64_t lo0 = 0ULL, hi0 = 0ULL;
        run_forward(&ctx, &mb, mb.W, 1U, &lo0, &hi0);
        run_backward(&ctx, &mb, 1U);

        std::vector<uint64_t> G_ref(P, 0ULL);
        os_cuda_check(cudaMemcpy(G_ref.data(), mb.G, P * sizeof(uint64_t), cudaMemcpyDeviceToHost), "gc copy G");

        struct GroupSpec { std::string name; size_t base; size_t count; };
        std::vector<GroupSpec> groups = {
            {"E",     mb.pl.off_E,                             (size_t)cfg.V * cfg.d},
            {"Wout",  mb.pl.off_Wout,                          (size_t)cfg.V * cfg.d},
            {"gf",    mb.pl.off_gf,                            cfg.d},
            {"l0.g1", mb.pl.layer_base[0] + mb.pl.loff_g1,     cfg.d},
            {"l0.wq", mb.pl.layer_base[0] + mb.pl.loff_wq,     (size_t)cfg.d * cfg.d},
            {"l0.wk", mb.pl.layer_base[0] + mb.pl.loff_wk,     (size_t)cfg.d * cfg.d},
            {"l0.wv", mb.pl.layer_base[0] + mb.pl.loff_wv,     (size_t)cfg.d * cfg.d},
            {"l0.wo", mb.pl.layer_base[0] + mb.pl.loff_wo,     (size_t)cfg.d * cfg.d},
            {"l0.g2", mb.pl.layer_base[0] + mb.pl.loff_g2,     cfg.d},
            {"l0.wg", mb.pl.layer_base[0] + mb.pl.loff_wg,     (size_t)cfg.d_ffn * cfg.d},
            {"l0.wu", mb.pl.layer_base[0] + mb.pl.loff_wu,     (size_t)cfg.d_ffn * cfg.d},
            {"l0.wd", mb.pl.layer_base[0] + mb.pl.loff_wd,     (size_t)cfg.d * cfg.d_ffn},
            {"l1.wq", mb.pl.layer_base[1] + mb.pl.loff_wq,     (size_t)cfg.d * cfg.d},
            {"l1.wg", mb.pl.layer_base[1] + mb.pl.loff_wg,     (size_t)cfg.d_ffn * cfg.d},
            {"l1.wd", mb.pl.layer_base[1] + mb.pl.loff_wd,     (size_t)cfg.d * cfg.d_ffn},
        };

        uint64_t h_pos = (1ULL << 13U);
        uint64_t h_neg = U2_SIGN64 | h_pos;

        for (size_t g = 0U; g < groups.size(); ++g) {
            size_t best_idx = groups[g].base;
            uint64_t best_mag = 0ULL;
            for (size_t k = 0U; k < groups[g].count; ++k) {
                uint64_t m = G_ref[groups[g].base + k] & U2_MAG64;
                if (m > best_mag) { best_mag = m; best_idx = groups[g].base + k; }
            }
            uint64_t orig = hW[best_idx];
            uint64_t a_word = G_ref[best_idx];
            uint32_t a_dir = (uint32_t)((a_word >> 63U) & 1ULL);
            uint64_t a_mag = a_word & U2_MAG64;

            uint64_t wp = host_dp64_add(orig, h_pos);
            os_cuda_check(cudaMemcpy(mb.W + best_idx, &wp, sizeof(uint64_t), cudaMemcpyHostToDevice), "gc wp");
            uint64_t d1 = 0ULL, d2 = 0ULL;
            run_forward(&ctx, &mb, mb.W, 0U, &d1, &d2);
            uint64_t sum_p = 0ULL;
            for (uint32_t i = 0U; i < mb.N_tok; ++i) sum_p += mb.h_loss_lo[i] + mb.h_loss_hi[i];

            uint64_t wm = host_dp64_add(orig, h_neg);
            os_cuda_check(cudaMemcpy(mb.W + best_idx, &wm, sizeof(uint64_t), cudaMemcpyHostToDevice), "gc wm");
            run_forward(&ctx, &mb, mb.W, 0U, &d1, &d2);
            uint64_t sum_m = 0ULL;
            for (uint32_t i = 0U; i < mb.N_tok; ++i) sum_m += mb.h_loss_lo[i] + mb.h_loss_hi[i];

            os_cuda_check(cudaMemcpy(mb.W + best_idx, &orig, sizeof(uint64_t), cudaMemcpyHostToDevice), "gc restore");

            uint32_t fd_dir = (sum_m > sum_p) ? 1U : 0U;
            uint64_t diff = (sum_p >= sum_m) ? (sum_p - sum_m) : (sum_m - sum_p);
            uint64_t fd_mag = (diff + 64ULL) >> 7U;
            os_write_out("GRADCHK group=" + groups[g].name +
                         " idx=" + os_u64_str(best_idx - groups[g].base) +
                         " analytic_dir=" + os_u64_str(a_dir) +
                         " analytic_mag=" + os_u64_str(a_mag) +
                         " fd_dir=" + os_u64_str(fd_dir) +
                         " fd_mag=" + os_u64_str(fd_mag) + "\n");
        }
        uint32_t ef = read_err_flags(&ctx);
        os_write_out("GRADCHK_DONE ef=" + os_u64_str(ef) + "\n");
        return (ef == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--bench")) {
        ModelCfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.d     = os_parse_u32(os_get_arg(args, "--d", "256"));
        cfg.L     = os_parse_u32(os_get_arg(args, "--L", "4"));
        cfg.H     = os_parse_u32(os_get_arg(args, "--H", "4"));
        cfg.d_ffn = os_parse_u32(os_get_arg(args, "--d-ffn", os_u64_str(cfg.d * 2U)));
        cfg.T     = os_parse_u32(os_get_arg(args, "--T", "256"));
        cfg.V     = os_parse_u32(os_get_arg(args, "--V", "2048"));
        cfg.score_shift = qk_score_shift(cfg.d / cfg.H);
        cfg.logit_shift = half_depth_shift(cfg.d);
        cfg.opt_mode = os_parse_u32(os_get_arg(args, "--opt-mode", "3"));
        cfg.k1 = bit_floor_log2(2U * cfg.L - 1U) + 1U;
        cfg.k2 = 2U * cfg.k1;
        cfg.step_policy = os_parse_u32(os_get_arg(args, "--step-policy", "8"));
        cfg.arch_mode   = os_parse_u32(os_get_arg(args, "--arch-v2", "3"));
        cfg.ffn_acts    = os_parse_u32(os_get_arg(args, "--ffn-acts", "1"));
        cfg.zero_init_proj = os_parse_u32(os_get_arg(args, "--zero-init-proj", "0"));
        cfg.wd_off      = os_parse_u32(os_get_arg(args, "--wd-off", "4"));
        cfg.doc_iso     = os_parse_u32(os_get_arg(args, "--doc-iso", "1"));
        cfg.no_reentry  = os_parse_u32(os_get_arg(args, "--no-reentry", "1"));
        cfg.v21_flags   = parse_v21_flags(args, (cfg.arch_mode >= 3U) ? 15U : 0U);
        uint32_t B_seq = os_parse_u32(os_get_arg(args, "--B-seq", "4"));

        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, B_seq, phaseFileArg, phaseDir, 1U, &mb);
        for (uint32_t i = 0U; i < mb.N_tok; ++i) {
            mb.h_tokens[i] = (i * 131U + 7U) % cfg.V;
            mb.h_targets[i] = ((i + 1U) * 131U + 7U) % cfg.V;
        }
        uint64_t lo = 0ULL, hi = 0ULL;
        run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
        run_backward(&ctx, &mb, 1U);
        (void)compute_optimizer_direction(&ctx, &mb, 1U);

        uint32_t prof_req = os_parse_u32(os_get_arg(args, "--profile-bench", "0"));
        uint64_t fwd_ns = 0ULL, bwd_ns = 0ULL, opt_ns = 0ULL;
        uint64_t t0 = os_now_ns();
        uint32_t iters = 3U;
        for (uint32_t it = 0U; it < iters; ++it) {
            uint64_t a0 = os_now_ns();
            run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
            uint64_t a1 = os_now_ns();
            run_backward(&ctx, &mb, 1U);
            uint64_t a2 = os_now_ns();
            (void)compute_optimizer_direction(&ctx, &mb, it + 2U);
            uint64_t a3 = os_now_ns();
            fwd_ns += (a1 - a0); bwd_ns += (a2 - a1); opt_ns += (a3 - a2);
        }
        uint64_t dt_ns = os_now_ns() - t0;
        uint64_t tok_total = (uint64_t)iters * (uint64_t)mb.N_tok;
        uint64_t tok_per_sec = (dt_ns > 0ULL) ? ((tok_total * 1000000000ULL) / dt_ns) : 0ULL;
        uint32_t ef = read_err_flags(&ctx);
        os_write_out("BENCH_OK device=" + ctx.dev_name +
                     " d=" + os_u64_str(cfg.d) + " L=" + os_u64_str(cfg.L) + " H=" + os_u64_str(cfg.H) +
                     " d_ffn=" + os_u64_str(cfg.d_ffn) + " T=" + os_u64_str(cfg.T) + " V=" + os_u64_str(cfg.V) +
                     " params=" + os_u64_str(mb.pl.total_params) + " B_seq=" + os_u64_str(B_seq) +
                     " pos16=" + os_u64_str(ctx.use_pos16) + " dp4a=" + os_u64_str(ctx.use_dp4a) +
                     " mma_u8=" + os_u64_str(ctx.use_mma_u8) + " grad_ckpt=" + os_u64_str(ctx.use_grad_ckpt) +
                     " loss=[" + os_q40_decimal6(lo) + "," + os_q40_decimal6(hi) + "]" +
                     " tok_per_sec=" + os_u64_str(tok_per_sec) +
                     " fwd_ms=" + os_u64_str((fwd_ns / iters) / 1000000ULL) +
                     " bwd_ms=" + os_u64_str((bwd_ns / iters) / 1000000ULL) +
                     " opt_ms=" + os_u64_str((opt_ns / iters) / 1000000ULL) +
                     " err_flags=" + os_u64_str(ef) + "\n");
        if (prof_req != 0U) {
            ctx.profile_on = 1U;
            ctx.p_pack_ns = 0ULL; ctx.p_gemm_ns = 0ULL; ctx.p_attn_mm_ns = 0ULL;
            ctx.p_attn_sf_ns = 0ULL; ctx.p_norm_ns = 0ULL; ctx.p_loss_ns = 0ULL;
            uint64_t pf0 = os_now_ns();
            run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
            uint64_t pf1 = os_now_ns();
            uint64_t f_pack = ctx.p_pack_ns, f_gemm = ctx.p_gemm_ns, f_amm = ctx.p_attn_mm_ns;
            uint64_t f_asf = ctx.p_attn_sf_ns, f_norm = ctx.p_norm_ns, f_loss = ctx.p_loss_ns;
            ctx.p_pack_ns = 0ULL; ctx.p_gemm_ns = 0ULL; ctx.p_attn_mm_ns = 0ULL;
            ctx.p_attn_sf_ns = 0ULL; ctx.p_norm_ns = 0ULL; ctx.p_loss_ns = 0ULL;
            uint64_t pb0 = os_now_ns();
            run_backward(&ctx, &mb, 1U);
            uint64_t pb1 = os_now_ns();
            ctx.profile_on = 0U;
            os_write_out("PROF_FWD total_ms=" + os_u64_str((pf1 - pf0) / 1000000ULL) +
                         " pack_ms=" + os_u64_str(f_pack / 1000000ULL) +
                         " gemm_ms=" + os_u64_str(f_gemm / 1000000ULL) +
                         " attn_mm_ms=" + os_u64_str(f_amm / 1000000ULL) +
                         " attn_sf_ms=" + os_u64_str(f_asf / 1000000ULL) +
                         " norm_ms=" + os_u64_str(f_norm / 1000000ULL) +
                         " loss_ms=" + os_u64_str(f_loss / 1000000ULL) + "\n");
            os_write_out("PROF_BWD total_ms=" + os_u64_str((pb1 - pb0) / 1000000ULL) +
                         " pack_ms=" + os_u64_str(ctx.p_pack_ns / 1000000ULL) +
                         " gemm_ms=" + os_u64_str(ctx.p_gemm_ns / 1000000ULL) +
                         " attn_mm_ms=" + os_u64_str(ctx.p_attn_mm_ns / 1000000ULL) +
                         " attn_ds_ms=" + os_u64_str(ctx.p_attn_sf_ns / 1000000ULL) + "\n");
        }
        return (ef == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--eval-only")) {
        std::string ckptPath = os_get_arg(args, "--ckpt", "");
        std::string valPath  = os_get_arg(args, "--val-data", "");
        uint32_t B_seq       = os_parse_u32(os_get_arg(args, "--B-seq", "8"));
        uint32_t eval_b      = os_parse_u32(os_get_arg(args, "--eval-batches", "16"));
        ModelCfg cfg;
        uint32_t step_num = 0U, k_star = 0U;
        std::vector<uint8_t> ckptRaw;
        if (!load_checkpoint_bytes(ckptPath, &cfg, &step_num, &k_star, ckptRaw)) {
            os_write_err("ERR: cannot load checkpoint " + ckptPath + "\n");
            return 1U;
        }
        std::vector<uint8_t> valRaw;
        if (!os_read_file_bytes(valPath, valRaw) || valRaw.size() < 16U) {
            os_write_err("ERR: cannot read --val-data " + valPath + "\n");
            return 1U;
        }
        const uint32_t *val_stream = (const uint32_t *)valRaw.data();
        size_t val_len = valRaw.size() / sizeof(uint32_t);
        size_t max_seqs = (val_len > (size_t)cfg.T) ? ((val_len - 1U) / (size_t)cfg.T) : 1U;
        if (B_seq > max_seqs) B_seq = (uint32_t)max_seqs;
        uint32_t max_batches = (uint32_t)((max_seqs + (size_t)B_seq - 1U) / (size_t)B_seq);
        if (max_batches == 0U) max_batches = 1U;
        if (eval_b == 0U || eval_b > max_batches) eval_b = max_batches;

        if (os_has_flag(args, "--doc-iso")) cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", "0"));
        if (os_has_flag(args, "--no-reentry")) cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));

        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, B_seq, phaseFileArg, phaseDir, 0U, &mb);
        size_t bytes = mb.pl.total_params * sizeof(uint64_t);
        os_cuda_check(cudaMemcpy(mb.W, ckptRaw.data() + 16U * sizeof(uint64_t), bytes, cudaMemcpyHostToDevice), "eval upload W");

        uint32_t first_tok = os_parse_u32(os_get_arg(args, "--skip", "0"));
        uint32_t count_tok = os_parse_u32(os_get_arg(args, "--count", "0"));
        uint64_t matched_lo = 0ULL, matched_hi = 0ULL;
        uint32_t seen_tok = 0U;
        uint64_t vlo = 0ULL, vhi = 0ULL;
        for (uint32_t eb = 0U; eb < eval_b; ++eb) {
            load_batch_from_stream(&mb, val_stream, val_len, (uint64_t)eb * (uint64_t)B_seq);
            uint64_t l0 = 0ULL, h0 = 0ULL;
            run_forward(&ctx, &mb, mb.W, 0U, &l0, &h0);
            if (count_tok > 0U) {
                for (uint32_t j = 0U; j < mb.N_tok; ++j) {
                    uint32_t idx = eb * mb.N_tok + j;
                    if (idx >= first_tok && idx - first_tok < count_tok) {
                        matched_lo += mb.h_loss_lo[j];
                        matched_hi += mb.h_loss_hi[j];
                        seen_tok += 1U;
                    }
                }
            }
            vlo += l0; vhi += h0;
        }
        if (count_tok > 0U) {
            if (seen_tok != count_tok) { os_write_err("ERR: matched token count mismatch\n"); return 1U; }
            os_write_out("MATCHED count=" + os_u64_str(seen_tok) +
                         " lo=" + os_u64_str(matched_lo) +
                         " hi=" + os_u64_str(matched_hi) + "\n");
        }
        vlo /= (uint64_t)eval_b;
        vhi = (vhi + (uint64_t)eval_b - 1ULL) / (uint64_t)eval_b;
        uint32_t ef = read_err_flags(&ctx);
        os_write_out("EVAL_ONLY ckpt=" + ckptPath + " step=" + os_u64_str(step_num) +
                     " data=" + valPath + " batches=" + os_u64_str(eval_b) +
                     " tokens=" + os_u64_str((uint64_t)eval_b * (uint64_t)mb.N_tok) +
                     " doc_iso=" + os_u64_str(cfg.doc_iso) + " no_reentry=" + os_u64_str(cfg.no_reentry) +
                     " surp=[" + os_q40_decimal6(vlo) + "," + os_q40_decimal6(vhi) + "]" +
                     " ef=" + os_u64_str(ef) + "\n");
        return (ef == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--score-rows")) {
        ctx.use_pos16 = 0U;
        std::string ckptPath = os_get_arg(args, "--ckpt", "");
        std::string rowsPath = os_get_arg(args, "--rows-file", "");
        uint32_t B_seq = os_parse_u32(os_get_arg(args, "--B-seq", "8"));
        ModelCfg cfg;
        uint32_t step_num = 0U, k_star = 0U;
        std::vector<uint8_t> ckptRaw;
        if (!load_checkpoint_bytes(ckptPath, &cfg, &step_num, &k_star, ckptRaw)) {
            os_write_err("ERR: cannot load checkpoint\n"); return 1U;
        }
        if (os_has_flag(args, "--doc-iso")) cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", "0"));
        if (os_has_flag(args, "--no-reentry")) cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));
        std::vector<uint8_t> rowsRaw;
        size_t rec_u32 = (size_t)cfg.T + 2U;
        if (!os_read_file_bytes(rowsPath, rowsRaw) || (rowsRaw.size() % (rec_u32 * sizeof(uint32_t))) != 0U) {
            os_write_err("ERR: invalid --rows-file\n"); return 1U;
        }
        size_t n_rows = rowsRaw.size() / (rec_u32 * sizeof(uint32_t));
        const uint32_t *raw_rows = (const uint32_t *)rowsRaw.data();

        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, B_seq, phaseFileArg, phaseDir, 0U, &mb);
        size_t bytes = mb.pl.total_params * sizeof(uint64_t);
        os_cuda_check(cudaMemcpy(mb.W, ckptRaw.data() + 16U * sizeof(uint64_t), bytes, cudaMemcpyHostToDevice), "sr upload W");

        for (size_t base = 0U; base < n_rows; base += (size_t)B_seq) {
            std::fill(mb.h_tokens.begin(), mb.h_tokens.end(), 0U);
            std::fill(mb.h_targets.begin(), mb.h_targets.end(), 0U);
            uint32_t cnt = (uint32_t)((base + (size_t)B_seq <= n_rows) ? (size_t)B_seq : (n_rows - base));
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t *rec = raw_rows + (base + (size_t)b) * rec_u32;
                const uint32_t *rt = rec + 2U;
                for (uint32_t t = 0U; t < cfg.T; ++t) {
                    mb.h_tokens[(size_t)b * cfg.T + t] = rt[t];
                    mb.h_targets[(size_t)b * cfg.T + t] = (t + 1U < cfg.T) ? rt[t + 1U] : 0U;
                }
            }
            uint64_t dlo = 0ULL, dhi = 0ULL;
            run_forward(&ctx, &mb, mb.W, 0U, &dlo, &dhi);
            for (uint32_t b = 0U; b < cnt; ++b) {
                const uint32_t *rec = raw_rows + (base + (size_t)b) * rec_u32;
                uint32_t first = rec[0];
                uint32_t n = rec[1];
                if (first == 0U || first + n > cfg.T) { os_write_err("ERR: invalid row slice bounds\n"); return 1U; }
                uint64_t slo = 0ULL, shi = 0ULL;
                size_t row_off = (size_t)b * (size_t)cfg.T;
                for (uint32_t k = 0U; k < n; ++k) {
                    slo += mb.h_loss_lo[row_off + (size_t)(first - 1U + k)];
                    shi += mb.h_loss_hi[row_off + (size_t)(first - 1U + k)];
                }
                os_write_out("ROW " + os_u64_str(base + (size_t)b) + " " + os_u64_str(slo) + " " + os_u64_str(shi) + "\n");
            }
        }
        uint32_t ef = read_err_flags(&ctx);
        os_write_out("SCORE_ROWS_DONE count=" + os_u64_str(n_rows) + " step=" + os_u64_str(step_num) +
                     " doc_iso=" + os_u64_str(cfg.doc_iso) + " no_reentry=" + os_u64_str(cfg.no_reentry) +
                     " ef=" + os_u64_str(ef) + "\n");
        return (ef == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--interactive-gen")) {
        ctx.use_pos16 = 0U;
        std::string ckptPath = os_get_arg(args, "--ckpt", "");
        uint32_t maxNew = os_parse_u32(os_get_arg(args, "--max-new", "64"));
        uint32_t eosId  = os_parse_u32(os_get_arg(args, "--eos-id", "260"));
        ModelCfg cfg;
        uint32_t step_num = 0U, k_star = 0U;
        std::vector<uint8_t> ckptRaw;
        if (!load_checkpoint_bytes(ckptPath, &cfg, &step_num, &k_star, ckptRaw)) {
            os_write_err("ERR: cannot load checkpoint\n"); return 1U;
        }
        if (os_has_flag(args, "--doc-iso")) cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", "0"));
        if (os_has_flag(args, "--no-reentry")) cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));
        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, 1U, phaseFileArg, phaseDir, 0U, &mb);
        size_t bytes = mb.pl.total_params * sizeof(uint64_t);
        os_cuda_check(cudaMemcpy(mb.W, ckptRaw.data() + 16U * sizeof(uint64_t), bytes, cudaMemcpyHostToDevice), "ig upload W");
        os_write_out("READY step=" + os_u64_str(step_num) +
                     " doc_iso=" + os_u64_str(cfg.doc_iso) +
                     " no_reentry=" + os_u64_str(cfg.no_reentry) + "\n");

        std::string line;
        std::vector<uint32_t> out_ids;
        while (os_read_stdin_line(line)) {
            if (line.empty() || line == "QUIT") break;
            std::vector<uint32_t> prompt = os_parse_csv_u32(line);
            if (prompt.empty()) break;
            run_generate(&ctx, &mb, prompt.data(), (uint32_t)prompt.size(), maxNew, eosId, out_ids);
            std::string outStr;
            for (size_t i = 0U; i < out_ids.size(); ++i) {
                if (i > 0U) outStr += ",";
                outStr += os_u64_str(out_ids[i]);
            }
            outStr += "\n";
            os_write_out(outStr);
        }
        return (read_err_flags(&ctx) == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--generate")) {
        ctx.use_pos16 = 0U;
        std::string ckptPath = os_get_arg(args, "--ckpt", "");
        std::string promptCsv = os_get_arg(args, "--prompt-ids", "256");
        uint32_t maxNew = os_parse_u32(os_get_arg(args, "--max-new", "64"));
        uint32_t eosId  = os_parse_u32(os_get_arg(args, "--eos-id", "260"));
        ModelCfg cfg;
        uint32_t step_num = 0U, k_star = 0U;
        std::vector<uint8_t> ckptRaw;
        if (!load_checkpoint_bytes(ckptPath, &cfg, &step_num, &k_star, ckptRaw)) {
            os_write_err("ERR: cannot load checkpoint\n"); return 1U;
        }
        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, 1U, phaseFileArg, phaseDir, 0U, &mb);
        size_t bytes = mb.pl.total_params * sizeof(uint64_t);
        os_cuda_check(cudaMemcpy(mb.W, ckptRaw.data() + 16U * sizeof(uint64_t), bytes, cudaMemcpyHostToDevice), "gen upload W");
        std::vector<uint32_t> prompt = os_parse_csv_u32(promptCsv);
        std::vector<uint32_t> out_ids;
        run_generate(&ctx, &mb, prompt.data(), (uint32_t)prompt.size(), maxNew, eosId, out_ids);
        std::string outStr;
        for (size_t i = 0U; i < out_ids.size(); ++i) {
            if (i > 0U) outStr += ",";
            outStr += os_u64_str(out_ids[i]);
        }
        outStr += "\n";
        os_write_out(outStr);
        return (read_err_flags(&ctx) == 0U) ? 0U : 1U;
    }

    if (os_has_flag(args, "--train")) {
        std::string trainPath = os_get_arg(args, "--train-data", "");
        std::string valPath   = os_get_arg(args, "--val-data", "");
        std::string ckptOut   = os_get_arg(args, "--ckpt-out", "model.u2ckpt");
        std::string resumeIn  = os_get_arg(args, "--resume", "");
        std::string initFrom  = os_get_arg(args, "--init-from", "");

        std::vector<uint8_t> trainRaw;
        if (!os_read_file_bytes(trainPath, trainRaw) || trainRaw.size() < 16U) {
            os_write_err("ERR: cannot read --train-data " + trainPath + "\n"); return 1U;
        }
        const uint32_t *train_stream = (const uint32_t *)trainRaw.data();
        size_t train_len = trainRaw.size() / sizeof(uint32_t);

        std::vector<uint8_t> valRaw;
        const uint32_t *val_stream = train_stream;
        size_t val_len = train_len;
        if (!valPath.empty() && os_read_file_bytes(valPath, valRaw) && valRaw.size() >= 16U) {
            val_stream = (const uint32_t *)valRaw.data();
            val_len = valRaw.size() / sizeof(uint32_t);
        }

        ModelCfg cfg;
        memset(&cfg, 0, sizeof(cfg));
        uint32_t start_step = 0U;
        uint32_t k_star = os_parse_u32(os_get_arg(args, "--k-init", "7"));
        std::vector<uint8_t> resumeRaw;
        bool has_resume = false;
        bool init_weights_only = false;

        if (!resumeIn.empty() && load_checkpoint_bytes(resumeIn, &cfg, &start_step, &k_star, resumeRaw)) {
            has_resume = true;
            cfg.opt_mode = os_parse_u32(os_get_arg(args, "--opt-mode", os_u64_str(cfg.opt_mode)));
            cfg.step_policy = os_parse_u32(os_get_arg(args, "--step-policy", os_u64_str(cfg.step_policy)));
            cfg.k1 = os_parse_u32(os_get_arg(args, "--k1", os_u64_str(cfg.k1)));
            cfg.k2 = os_parse_u32(os_get_arg(args, "--k2", os_u64_str(cfg.k2)));
            cfg.wd_off = os_parse_u32(os_get_arg(args, "--wd-off", os_u64_str(cfg.wd_off)));
            cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", os_u64_str(cfg.doc_iso)));
            cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", os_u64_str(cfg.no_reentry)));
            cfg.v21_flags = parse_v21_flags(args, cfg.v21_flags);
            os_write_out("RESUMED " + resumeIn + " at step=" + os_u64_str(start_step) +
                         " k_star=" + os_u64_str(k_star) + " opt_mode=" + os_u64_str(cfg.opt_mode) +
                         " step_policy=" + os_u64_str(cfg.step_policy) + " k1=" + os_u64_str(cfg.k1) +
                         " k2=" + os_u64_str(cfg.k2) + " ffn_acts=" + os_u64_str(cfg.ffn_acts) +
                         " wd_off=" + os_u64_str(cfg.wd_off) + " doc_iso=" + os_u64_str(cfg.doc_iso) +
                         " no_reentry=" + os_u64_str(cfg.no_reentry) + " v21=" + os_u64_str(cfg.v21_flags) + "\n");
        } else if (!initFrom.empty() && load_checkpoint_bytes(initFrom, &cfg, &start_step, &k_star, resumeRaw)) {
            has_resume = true;
            init_weights_only = true;
            uint32_t prev_step = start_step;
            start_step = 0U;
            k_star = os_parse_u32(os_get_arg(args, "--k-init", "5"));
            cfg.opt_mode = os_parse_u32(os_get_arg(args, "--opt-mode", os_u64_str(cfg.opt_mode)));
            cfg.k1 = os_parse_u32(os_get_arg(args, "--k1", os_u64_str(cfg.k1)));
            cfg.k2 = os_parse_u32(os_get_arg(args, "--k2", os_u64_str(cfg.k2)));
            cfg.step_policy = os_parse_u32(os_get_arg(args, "--step-policy", os_u64_str(cfg.step_policy)));
            cfg.wd_off = os_parse_u32(os_get_arg(args, "--wd-off", os_u64_str(cfg.wd_off)));
            cfg.doc_iso = os_parse_u32(os_get_arg(args, "--doc-iso", os_u64_str(cfg.doc_iso)));
            cfg.no_reentry = os_parse_u32(os_get_arg(args, "--no-reentry", os_u64_str(cfg.no_reentry)));
            cfg.v21_flags = parse_v21_flags(args, cfg.v21_flags);
            os_write_out("INIT_FROM " + initFrom + " (prev_step=" + os_u64_str(prev_step) +
                         ", k_star=" + os_u64_str(k_star) + ", opt_mode=" + os_u64_str(cfg.opt_mode) + ")\n");
        } else {
            cfg.d     = os_parse_u32(os_get_arg(args, "--d", "256"));
            cfg.L     = os_parse_u32(os_get_arg(args, "--L", "4"));
            cfg.H     = os_parse_u32(os_get_arg(args, "--H", "4"));
            cfg.d_ffn = os_parse_u32(os_get_arg(args, "--d-ffn", os_u64_str(cfg.d * 2U)));
            cfg.T     = os_parse_u32(os_get_arg(args, "--T", "256"));
            cfg.V     = os_parse_u32(os_get_arg(args, "--V", "2048"));
            cfg.score_shift = os_parse_u32(os_get_arg(args, "--score-shift", os_u64_str(qk_score_shift(cfg.d / cfg.H))));
            cfg.logit_shift = half_depth_shift(cfg.d);
            cfg.opt_mode = os_parse_u32(os_get_arg(args, "--opt-mode", "0"));
            uint32_t def_k1 = bit_floor_log2(2U * cfg.L - 1U) + 1U;
            cfg.k1 = os_parse_u32(os_get_arg(args, "--k1", os_u64_str(def_k1)));
            cfg.k2 = os_parse_u32(os_get_arg(args, "--k2", os_u64_str(2U * cfg.k1)));
            cfg.step_policy = os_parse_u32(os_get_arg(args, "--step-policy", "1"));
            cfg.arch_mode   = os_parse_u32(os_get_arg(args, "--arch-v2", "0"));
            cfg.ffn_acts    = os_parse_u32(os_get_arg(args, "--ffn-acts", "2"));
            cfg.zero_init_proj = os_parse_u32(os_get_arg(args, "--zero-init-proj", "0"));
            cfg.wd_off      = os_parse_u32(os_get_arg(args, "--wd-off", "0"));
            cfg.doc_iso     = os_parse_u32(os_get_arg(args, "--doc-iso", "0"));
            cfg.no_reentry  = os_parse_u32(os_get_arg(args, "--no-reentry", "0"));
            cfg.v21_flags   = parse_v21_flags(args, (cfg.arch_mode >= 3U) ? 15U : 0U);
        }

        uint32_t B_seq          = os_parse_u32(os_get_arg(args, "--B-seq", "8"));
        uint32_t dir_accum      = os_parse_u32(os_get_arg(args, "--dir-accum", "1"));
        uint32_t sel_accum      = os_parse_u32(os_get_arg(args, "--sel-accum", "1"));
        uint32_t sel_pos16      = os_parse_u32(os_get_arg(args, "--sel-pos16", "0"));
        uint32_t disjoint       = os_parse_u32(os_get_arg(args, "--disjoint-sel", "1"));
        uint32_t steps          = os_parse_u32(os_get_arg(args, "--steps", "200"));
        uint32_t log_every      = os_parse_u32(os_get_arg(args, "--log-every", "10"));
        uint32_t eval_every     = os_parse_u32(os_get_arg(args, "--eval-every", "50"));
        uint32_t eval_batch     = os_parse_u32(os_get_arg(args, "--eval-batches", "8"));
        uint32_t save_every     = os_parse_u32(os_get_arg(args, "--save-every", "50"));
        uint64_t seq_offset     = os_parse_u64(os_get_arg(args, "--seq-offset", "0"));
        uint32_t seq_stride     = os_parse_u32(os_get_arg(args, "--seq-stride", "0"));
        uint32_t win_steps      = os_parse_u32(os_get_arg(args, "--window-steps", "0"));
        uint32_t fixed_k        = os_parse_u32(os_get_arg(args, "--fixed-k", "0"));
        uint32_t k_min          = os_parse_u32(os_get_arg(args, "--k-min", "0"));
        uint32_t k_widen_streak = os_parse_u32(os_get_arg(args, "--k-widen-streak", "2"));
        std::string lrSchedArg  = os_get_arg(args, "--lr-schedule", "pow2");
        uint32_t use_hermite    = (lrSchedArg == "hermite") ? 1U : 0U;
        uint32_t eta_max_q24    = os_parse_u32(os_get_arg(args, "--eta-max-q24", "8388608")); /* 2^23 = 0.5 (k=1) */
        uint32_t eta_min_q24    = os_parse_u32(os_get_arg(args, "--eta-min-q24", "1048576")); /* 2^20 = 1/16 (k=4) */
        uint32_t warmup_steps   = os_parse_u32(os_get_arg(args, "--warmup-steps", "28"));
        uint32_t sched_total    = os_parse_u32(os_get_arg(args, "--sched-total-steps", os_u64_str(start_step + steps)));
        std::string kStartArg   = os_get_arg(args, "--k-start", "");
        if (!kStartArg.empty()) k_star = os_parse_u32(kStartArg);
        if (fixed_k > 0U) k_star = fixed_k;
        if (k_star < k_min) k_star = k_min;

        ModelBuffers mb;
        alloc_model_buffers(&ctx, cfg, B_seq, phaseFileArg, phaseDir, 1U, &mb);
        if (has_resume) {
            size_t bytes = mb.pl.total_params * sizeof(uint64_t);
            const uint8_t *raw = resumeRaw.data() + 16U * sizeof(uint64_t);
            os_cuda_check(cudaMemcpy(mb.W, raw, bytes, cudaMemcpyHostToDevice), "resume W");
            if (!init_weights_only) {
                os_cuda_check(cudaMemcpy(mb.M_opt, raw + bytes, bytes, cudaMemcpyHostToDevice), "resume M");
                os_cuda_check(cudaMemcpy(mb.S_opt, raw + 2U * bytes, bytes, cudaMemcpyHostToDevice), "resume S");
            }
            resumeRaw.clear();
            resumeRaw.shrink_to_fit();
        }

        os_write_out("TRAIN_START device=" + ctx.dev_name +
                     " d=" + os_u64_str(cfg.d) + " L=" + os_u64_str(cfg.L) + " H=" + os_u64_str(cfg.H) +
                     " d_ffn=" + os_u64_str(cfg.d_ffn) + " T=" + os_u64_str(cfg.T) + " V=" + os_u64_str(cfg.V) +
                     " params=" + os_u64_str(mb.pl.total_params) + " opt_mode=" + os_u64_str(cfg.opt_mode) +
                     " step_policy=" + os_u64_str(cfg.step_policy) + " k1=" + os_u64_str(cfg.k1) +
                     " k2=" + os_u64_str(cfg.k2) + " wd_off=" + os_u64_str(cfg.wd_off) +
                     " doc_iso=" + os_u64_str(cfg.doc_iso) + " no_reentry=" + os_u64_str(cfg.no_reentry) +
                     " v21=" + os_u64_str(cfg.v21_flags) + " pos16=" + os_u64_str(ctx.use_pos16) +
                     " dp4a=" + os_u64_str(ctx.use_dp4a) + " mma_u8=" + os_u64_str(ctx.use_mma_u8) +
                     " grad_ckpt=" + os_u64_str(ctx.use_grad_ckpt) + " sel_pos16=" + os_u64_str(sel_pos16) +
                     " B_seq=" + os_u64_str(B_seq) + " dir_accum=" + os_u64_str(dir_accum) +
                     " sel_accum=" + os_u64_str(sel_accum) + " disjoint=" + os_u64_str(disjoint) +
                     " win_steps=" + os_u64_str(win_steps) + " steps=" + os_u64_str(steps) +
                     " seq_offset=" + os_u64_str(seq_offset) + "\n");

        uint64_t t_start = os_now_ns();
        uint64_t tokens_seen = 0ULL;
        uint32_t accepts = 0U, holds = 0U, restarts = 0U;
        uint64_t best_val_hi = 0xFFFFFFFFFFFFFFFFULL;

        if (use_hermite != 0U) {
            /* Continuous zero-rollback pure-SFT smooth Hermite LR schedule (CosineSchedule.lean, 0 axioms) */
            for (uint32_t s = 1U; s <= steps; ++s) {
                uint32_t step = start_step + s;
                uint64_t dir_cursor = seq_offset + (uint64_t)(s - 1U) * (uint64_t)dir_accum * (uint64_t)B_seq;
                uint64_t dir_lo_sum = 0ULL;
                for (uint32_t a = 0U; a < dir_accum; ++a) {
                    load_batch_from_stream(&mb, train_stream, train_len, dir_cursor + (uint64_t)a * (uint64_t)B_seq, seq_stride);
                    uint64_t lo = 0ULL, hi = 0ULL;
                    run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
                    run_backward(&ctx, &mb, (a == 0U) ? 1U : 0U);
                    dir_lo_sum += lo;
                    tokens_seen += (uint64_t)mb.N_tok;
                }
                uint64_t dir_lo = dir_lo_sum / (uint64_t)dir_accum;
                uint32_t eta_q24 = dyadic_hermite_schedule_q24(eta_min_q24, eta_max_q24, warmup_steps, sched_total, step - 1U);
                launch_opt_dir(&ctx, &mb, step, 0U);
                apply_hermite_step_q24(&ctx, &mb, mb.W, eta_q24);
                accepts += 1U;
                uint32_t ef = read_err_flags(&ctx);
                if (ef != 0U) {
                    os_write_err("FATAL: err_flags=" + os_u64_str(ef) + " at hermite step " + os_u64_str(step) + "\n");
                    return 1U;
                }
                if (s == 1U || s % log_every == 0U || s == steps) {
                    uint64_t dt_s = (os_now_ns() - t_start) / 1000000000ULL;
                    uint64_t tps = (dt_s > 0ULL) ? (tokens_seen / dt_s) : 0ULL;
                    os_write_out("step=" + os_u64_str(step) + " tok=" + os_u64_str(tokens_seen) +
                                 " dir_lo=" + os_q40_decimal6(dir_lo) +
                                 " eta_q24=" + os_u64_str(eta_q24) +
                                 " tok/s=" + os_u64_str(tps) + " ef=" + os_u64_str(ef) + "\n");
                }
                if (eval_every > 0U && (step % eval_every == 0U || s == steps)) {
                    uint64_t vlo = 0ULL, vhi = 0ULL;
                    for (uint32_t eb = 0U; eb < eval_batch; ++eb) {
                        load_batch_from_stream(&mb, val_stream, val_len, (uint64_t)eb * (uint64_t)B_seq);
                        uint64_t l0 = 0ULL, h0 = 0ULL;
                        run_forward(&ctx, &mb, mb.W, 0U, &l0, &h0);
                        vlo += l0; vhi += h0;
                    }
                    vlo /= (uint64_t)eval_batch;
                    vhi = (vhi + (uint64_t)eval_batch - 1ULL) / (uint64_t)eval_batch;
                    os_write_out("EVAL step=" + os_u64_str(step) +
                                 " val_surp=[" + os_q40_decimal6(vlo) + "," + os_q40_decimal6(vhi) + "]" +
                                 " best_val_hi=" + ((best_val_hi == 0xFFFFFFFFFFFFFFFFULL) ? std::string("inf") : os_q40_decimal6(best_val_hi)) + "\n");
                    if (vhi < best_val_hi) {
                        best_val_hi = vhi;
                        if (save_every > 0U && step % save_every != 0U && s < steps) {
                            save_checkpoint(ckptOut + ".best", &mb, step, 0U);
                        }
                    }
                }
                if (save_every > 0U && (step % save_every == 0U || s == steps)) {
                    save_checkpoint(ckptOut, &mb, step, 0U);
                }
            }
            uint32_t ef_fin = read_err_flags(&ctx);
            os_write_out("TRAIN_DONE schedule=hermite final_step=" + os_u64_str(start_step + steps) +
                         " accepts=" + os_u64_str(accepts) + " holds=0" +
                         " best_val_hi=" + ((best_val_hi == 0xFFFFFFFFFFFFFFFFULL) ? std::string("inf") : os_q40_decimal6(best_val_hi)) +
                         " ef=" + os_u64_str(ef_fin) + "\n");
            return (ef_fin == 0U) ? 0U : 1U;
        }

        if (win_steps >= 2U) {
            size_t pbytes = mb.pl.total_params * sizeof(uint64_t);
            size_t free_vram = 0U, total_vram = 0U;
            (void)cudaMemGetInfo(&free_vram, &total_vram);
            bool snap_on_dev = (free_vram > 3U * pbytes + (size_t)2U * 1024U * 1024U * 1024U);
            uint64_t *dW_snap = snap_on_dev ? dev_alloc_u64(mb.pl.total_params) : nullptr;
            uint64_t *dM_snap = snap_on_dev ? dev_alloc_u64(mb.pl.total_params) : nullptr;
            uint64_t *dS_snap = snap_on_dev ? dev_alloc_u64(mb.pl.total_params) : nullptr;
            std::vector<uint8_t> hW_snap(snap_on_dev ? 0U : pbytes);
            std::vector<uint8_t> hM_snap(snap_on_dev ? 0U : pbytes);
            std::vector<uint8_t> hS_snap(snap_on_dev ? 0U : pbytes);

            uint32_t opt_step = start_step;
            uint32_t consec_acc = 0U;
            uint32_t n_wins = (steps + win_steps - 1U) / win_steps;
            uint32_t step = start_step;

            for (uint32_t wi = 0U; wi < n_wins; ++wi) {
                uint32_t h_cur = ((step + win_steps) <= (start_step + steps)) ? win_steps : (start_step + steps - step);
                uint64_t win_seqs = (uint64_t)h_cur * (uint64_t)dir_accum * (uint64_t)B_seq;
                uint64_t sel_seqs = (uint64_t)sel_accum * (uint64_t)B_seq;
                uint64_t win_base_seq = seq_offset + (uint64_t)wi * (win_seqs + sel_seqs);
                uint64_t sel_cursor = win_base_seq + win_seqs;

                if (snap_on_dev) {
                    os_cuda_check(cudaMemcpy(dW_snap, mb.W, pbytes, cudaMemcpyDeviceToDevice), "snap W d2d");
                    os_cuda_check(cudaMemcpy(dM_snap, mb.M_opt, pbytes, cudaMemcpyDeviceToDevice), "snap M d2d");
                    os_cuda_check(cudaMemcpy(dS_snap, mb.S_opt, pbytes, cudaMemcpyDeviceToDevice), "snap S d2d");
                } else {
                    os_cuda_check(cudaMemcpy(hW_snap.data(), mb.W, pbytes, cudaMemcpyDeviceToHost), "snap W d2h");
                    os_cuda_check(cudaMemcpy(hM_snap.data(), mb.M_opt, pbytes, cudaMemcpyDeviceToHost), "snap M d2h");
                    os_cuda_check(cudaMemcpy(hS_snap.data(), mb.S_opt, pbytes, cudaMemcpyDeviceToHost), "snap S d2h");
                }
                uint32_t snap_opt_step = opt_step;

                uint32_t saved_pos16 = ctx.use_pos16;
                if (sel_pos16 == 0U) ctx.use_pos16 = 0U;
                uint64_t base_lo = 0ULL, base_hi = 0ULL;
                for (uint32_t a = 0U; a < sel_accum; ++a) {
                    load_batch_from_stream(&mb, train_stream, train_len, sel_cursor + (uint64_t)a * (uint64_t)B_seq);
                    uint64_t l0 = 0ULL, h0 = 0ULL;
                    run_forward(&ctx, &mb, mb.W, 0U, &l0, &h0);
                    base_lo += l0; base_hi += h0;
                }
                ctx.use_pos16 = saved_pos16;
                base_lo /= (uint64_t)sel_accum;
                base_hi = (base_hi + (uint64_t)sel_accum - 1ULL) / (uint64_t)sel_accum;

                uint64_t dir_lo_last = 0ULL, dir_q0 = 0ULL, dir_q1 = 0ULL, dir_q2 = 0ULL;
                for (uint32_t j = 0U; j < h_cur; ++j) {
                    uint64_t dc = win_base_seq + (uint64_t)j * (uint64_t)dir_accum * (uint64_t)B_seq;
                    uint64_t dls = 0ULL;
                    for (uint32_t a = 0U; a < dir_accum; ++a) {
                        load_batch_from_stream(&mb, train_stream, train_len, dc + (uint64_t)a * (uint64_t)B_seq);
                        uint64_t lo = 0ULL, hi = 0ULL;
                        run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
                        run_backward(&ctx, &mb, (a == 0U) ? 1U : 0U);
                        dls += lo;
                        tokens_seen += (uint64_t)mb.N_tok;
                    }
                    dir_lo_last = dls / (uint64_t)dir_accum;
                    if (j == 0U) dir_q0 = dir_lo_last;
                    if (j == h_cur / 3U) dir_q1 = dir_lo_last;
                    if (j == (2U * h_cur) / 3U) dir_q2 = dir_lo_last;
                    opt_step += 1U;

                    launch_opt_dir(&ctx, &mb, opt_step, 0U);
                    apply_candidate_step(&ctx, &mb, mb.W, k_star);
                    uint32_t ef_in = read_err_flags(&ctx);
                    if (ef_in != 0U) {
                        os_write_err("FATAL: err_flags=" + os_u64_str(ef_in) + " in window " + os_u64_str(wi) + " sub " + os_u64_str(j) + "\n");
                        return 1U;
                    }
                }

                if (sel_pos16 == 0U) ctx.use_pos16 = 0U;
                uint64_t end_lo = 0ULL, end_hi = 0ULL;
                for (uint32_t a = 0U; a < sel_accum; ++a) {
                    load_batch_from_stream(&mb, train_stream, train_len, sel_cursor + (uint64_t)a * (uint64_t)B_seq);
                    uint64_t l0 = 0ULL, h0 = 0ULL;
                    run_forward(&ctx, &mb, mb.W, 0U, &l0, &h0);
                    end_lo += l0; end_hi += h0;
                }
                ctx.use_pos16 = saved_pos16;
                end_lo /= (uint64_t)sel_accum;
                end_hi = (end_hi + (uint64_t)sel_accum - 1ULL) / (uint64_t)sel_accum;

                step += h_cur;
                uint32_t k_used = k_star;
                if (end_hi < base_lo) {
                    accepts += 1U;
                    consec_acc += 1U;
                    if (fixed_k == 0U && k_widen_streak > 0U && consec_acc >= k_widen_streak && k_star > k_min) {
                        k_star -= 1U;
                        consec_acc = 0U;
                    }
                } else {
                    if (snap_on_dev) {
                        os_cuda_check(cudaMemcpy(mb.W, dW_snap, pbytes, cudaMemcpyDeviceToDevice), "rb W d2d");
                        os_cuda_check(cudaMemcpy(mb.M_opt, dM_snap, pbytes, cudaMemcpyDeviceToDevice), "rb M d2d");
                        os_cuda_check(cudaMemcpy(mb.S_opt, dS_snap, pbytes, cudaMemcpyDeviceToDevice), "rb S d2d");
                    } else {
                        os_cuda_check(cudaMemcpy(mb.W, hW_snap.data(), pbytes, cudaMemcpyHostToDevice), "rb W h2d");
                        os_cuda_check(cudaMemcpy(mb.M_opt, hM_snap.data(), pbytes, cudaMemcpyHostToDevice), "rb M h2d");
                        os_cuda_check(cudaMemcpy(mb.S_opt, hS_snap.data(), pbytes, cudaMemcpyHostToDevice), "rb S h2d");
                    }
                    opt_step = snap_opt_step;
                    holds += 1U;
                    consec_acc = 0U;
                    if (fixed_k == 0U && k_star < U2_B) k_star += 1U;
                }

                uint32_t ef = read_err_flags(&ctx);
                uint64_t dt_s = (os_now_ns() - t_start) / 1000000000ULL;
                uint64_t tps = (dt_s > 0ULL) ? (tokens_seen / dt_s) : 0ULL;
                os_write_out("win=" + os_u64_str(wi + 1U) + " step=" + os_u64_str(step) + " tok=" + os_u64_str(tokens_seen) +
                             " dir=[" + os_q40_decimal6(dir_q0) + "," + os_q40_decimal6(dir_q1) + "," +
                             os_q40_decimal6(dir_q2) + "," + os_q40_decimal6(dir_lo_last) + "]" +
                             " sel_base=[" + os_q40_decimal6(base_lo) + "," + os_q40_decimal6(base_hi) + "]" +
                             " sel_end=[" + os_q40_decimal6(end_lo) + "," + os_q40_decimal6(end_hi) + "]" +
                             " k_used=" + os_u64_str(k_used) + " k_next=" + os_u64_str(k_star) +
                             " acc=" + os_u64_str(accepts) + " hold=" + os_u64_str(holds) +
                             " tok/s=" + os_u64_str(tps) + " ef=" + os_u64_str(ef) + "\n");

                if (step % eval_every == 0U || step >= start_step + steps) {
                    uint64_t vlo = 0ULL, vhi = 0ULL;
                    for (uint32_t eb = 0U; eb < eval_batch; ++eb) {
                        load_batch_from_stream(&mb, val_stream, val_len, (uint64_t)eb * (uint64_t)B_seq);
                        uint64_t l0 = 0ULL, h0 = 0ULL;
                        run_forward(&ctx, &mb, mb.W, 0U, &l0, &h0);
                        vlo += l0; vhi += h0;
                    }
                    vlo /= (uint64_t)eval_batch;
                    vhi = (vhi + (uint64_t)eval_batch - 1ULL) / (uint64_t)eval_batch;
                    os_write_out("EVAL step=" + os_u64_str(step) +
                                 " val_surp=[" + os_q40_decimal6(vlo) + "," + os_q40_decimal6(vhi) + "]" +
                                 " best_val_hi=" + ((best_val_hi == 0xFFFFFFFFFFFFFFFFULL) ? std::string("inf") : os_q40_decimal6(best_val_hi)) + "\n");
                    if (vhi < best_val_hi) {
                        best_val_hi = vhi;
                        if (step % save_every != 0U && step < start_step + steps) {
                            save_checkpoint(ckptOut + ".best", &mb, step, k_star);
                        }
                    }
                }
                if (step % save_every == 0U || step >= start_step + steps) {
                    save_checkpoint(ckptOut, &mb, step, k_star);
                }
            }
            uint32_t ef_fin = read_err_flags(&ctx);
            os_write_out("TRAIN_DONE final_step=" + os_u64_str(step) + " k*=" + os_u64_str(k_star) +
                         " accepts=" + os_u64_str(accepts) + " holds=" + os_u64_str(holds) +
                         " restarts=" + os_u64_str(restarts) +
                         " best_val_hi=" + ((best_val_hi == 0xFFFFFFFFFFFFFFFFULL) ? std::string("inf") : os_q40_decimal6(best_val_hi)) +
                         " ef=" + os_u64_str(ef_fin) + "\n");
            return (ef_fin == 0U) ? 0U : 1U;
        }

        /* Single-step 3-point dyadic line search mode (win_steps < 2) */
        for (uint32_t step = start_step + 1U; step <= start_step + steps; ++step) {
            uint64_t dir_cursor = seq_offset + (uint64_t)(step - 1U) * (uint64_t)(dir_accum + (disjoint ? sel_accum : 0U)) * (uint64_t)B_seq;
            uint64_t sel_cursor = disjoint ? (dir_cursor + (uint64_t)dir_accum * (uint64_t)B_seq) : dir_cursor;
            uint64_t dir_lo_sum = 0ULL, dir_hi_sum = 0ULL;
            for (uint32_t a = 0U; a < dir_accum; ++a) {
                load_batch_from_stream(&mb, train_stream, train_len, dir_cursor + (uint64_t)a * (uint64_t)B_seq);
                uint64_t lo = 0ULL, hi = 0ULL;
                run_forward(&ctx, &mb, mb.W, 1U, &lo, &hi);
                run_backward(&ctx, &mb, (a == 0U) ? 1U : 0U);
                dir_lo_sum += lo; dir_hi_sum += hi;
                tokens_seen += (uint64_t)mb.N_tok;
            }
            uint64_t dir_lo = dir_lo_sum / (uint64_t)dir_accum;
            uint64_t dir_hi = (dir_hi_sum + (uint64_t)dir_accum - 1ULL) / (uint64_t)dir_accum;
            restarts += compute_optimizer_direction(&ctx, &mb, step);

            auto eval_sel = [&](const uint64_t *Wb, uint64_t *hi_out) -> uint64_t {
                uint64_t slo = 0ULL, shi = 0ULL;
                for (uint32_t a = 0U; a < sel_accum; ++a) {
                    load_batch_from_stream(&mb, train_stream, train_len, sel_cursor + (uint64_t)a * (uint64_t)B_seq);
                    uint64_t l0 = 0ULL, h0 = 0ULL;
                    run_forward(&ctx, &mb, Wb, 0U, &l0, &h0);
                    slo += l0; shi += h0;
                }
                *hi_out = (shi + (uint64_t)sel_accum - 1ULL) / (uint64_t)sel_accum;
                return slo / (uint64_t)sel_accum;
            };

            uint64_t cur_hi = 0ULL;
            uint64_t cur_lo = disjoint ? eval_sel(mb.W, &cur_hi) : (cur_hi = dir_hi, dir_lo);
            uint32_t k_up = (k_star > 0U) ? (k_star - 1U) : 0U;
            uint32_t k_cur = k_star;
            uint32_t k_down = (k_star < U2_B) ? (k_star + 1U) : U2_B;
            uint64_t up_hi = 0xFFFFFFFFFFFFFFFFULL, up_lo = 0xFFFFFFFFFFFFFFFFULL;
            if (k_up < k_cur) { apply_candidate_step(&ctx, &mb, mb.W_cand, k_up); up_lo = eval_sel(mb.W_cand, &up_hi); }
            apply_candidate_step(&ctx, &mb, mb.W_cand, k_cur);
            uint64_t c_hi = 0ULL; uint64_t c_lo = eval_sel(mb.W_cand, &c_hi);
            apply_candidate_step(&ctx, &mb, mb.W_cand, k_down);
            uint64_t dn_hi = 0ULL; uint64_t dn_lo = eval_sel(mb.W_cand, &dn_hi);

            bool up_beats = (k_up < k_cur) && (up_hi < cur_lo);
            bool c_beats  = (c_hi < cur_lo);
            bool dn_beats = (dn_hi < cur_lo);
            bool accepted = false;
            uint32_t win_k = k_star;
            uint64_t win_lo = cur_lo, win_hi = cur_hi;
            if (up_beats || c_beats || dn_beats) {
                accepted = true;
                uint64_t best_hi_c = 0xFFFFFFFFFFFFFFFFULL;
                if (c_beats && c_hi < best_hi_c) { best_hi_c = c_hi; win_k = k_cur; win_lo = c_lo; win_hi = c_hi; }
                if (dn_beats && dn_hi < best_hi_c) { best_hi_c = dn_hi; win_k = k_down; win_lo = dn_lo; win_hi = dn_hi; }
                if (up_beats && up_hi < best_hi_c) { best_hi_c = up_hi; win_k = k_up; win_lo = up_lo; win_hi = up_hi; }
            }
            if (accepted) { apply_candidate_step(&ctx, &mb, mb.W, win_k); k_star = win_k; accepts += 1U; }
            else { holds += 1U; }
            uint32_t ef = read_err_flags(&ctx);
            if (ef != 0U) { os_write_err("FATAL: err_flags=" + os_u64_str(ef) + "\n"); return 1U; }
            if (step % log_every == 0U || step == start_step + 1U || step == start_step + steps) {
                uint64_t dt_s = (os_now_ns() - t_start) / 1000000000ULL;
                uint64_t tps = (dt_s > 0ULL) ? (tokens_seen / dt_s) : 0ULL;
                os_write_out("step=" + os_u64_str(step) + " tok=" + os_u64_str(tokens_seen) +
                             " dir=[" + os_q40_decimal6(dir_lo) + "," + os_q40_decimal6(dir_hi) + "]" +
                             " sel_cur=[" + os_q40_decimal6(cur_lo) + "," + os_q40_decimal6(cur_hi) + "]" +
                             " sel_after=[" + os_q40_decimal6(win_lo) + "," + os_q40_decimal6(win_hi) + "]" +
                             " k*=" + os_u64_str(k_star) + " acc=" + os_u64_str(accepts) + " hold=" + os_u64_str(holds) +
                             " rst=" + os_u64_str(restarts) + " tok/s=" + os_u64_str(tps) + " ef=" + os_u64_str(ef) + "\n");
            }
            if (step % save_every == 0U || step >= start_step + steps) save_checkpoint(ckptOut, &mb, step, k_star);
        }
        uint32_t ef_fin = read_err_flags(&ctx);
        os_write_out("TRAIN_DONE final_step=" + os_u64_str(start_step + steps) + " k*=" + os_u64_str(k_star) +
                     " accepts=" + os_u64_str(accepts) + " holds=" + os_u64_str(holds) +
                     " restarts=" + os_u64_str(restarts) +
                     " best_val_hi=" + ((best_val_hi == 0xFFFFFFFFFFFFFFFFULL) ? std::string("inf") : os_q40_decimal6(best_val_hi)) +
                     " ef=" + os_u64_str(ef_fin) + "\n");
        return (ef_fin == 0U) ? 0U : 1U;
    }

    os_write_err("ERR: unknown command\n");
    return 1U;
}

int main(int argc, char **argv) { /* OS_ABI_ENTRY */
    CliArgs args; /* OS_ABI_ENTRY */
    for (int i = 0; i < argc; ++i) args.items.push_back(std::string(argv[i])); /* OS_ABI_ENTRY */
    uint32_t rc = run_app(args); /* OS_ABI_ENTRY */
    os_clean_exit(rc); /* OS_ABI_ENTRY */
    return (int)rc; /* OS_ABI_ENTRY */
}
