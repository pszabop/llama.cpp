#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous F16 buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams] F16
    device half4 * k_dst = (device half4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(half));
    device half4 * v_dst = (device half4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(half));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 half4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i = 4*tiitg; i < args.ne_12_2*per_head; i += 4*ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t i0 = i%per_head;
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i = 4*tiitg; i < args.ne_12_2*per_head; i += 4*ntg.x) {
            const int64_t i2 = i/per_head;
            const int64_t i0 = i%per_head;
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }
}

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
// the row is scanned in chunks of ntg.x*E entries: each thread reads E consecutive entries (the threadgroup reads the
// chunk contiguously), and a threadgroup prefix scan of the per-thread counts places the positions; a single
// threadgroup scanning a long row (decode at long context) is bound by these reads, so they must be coalesced
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr int   E  = 32; // mask entries per thread per chunk

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n   = args.ne30;
    const int nth = ntg.x;
    const int nsg = nth/NW;

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    // half4 loads when the row is 8-byte aligned
    const bool vec4 = (((ulong) pm) & 7) == 0;

    threadgroup int tcount[32];

    int run = 0; // finite entries found so far (uniform across the threadgroup)

    for (int c0 = 0; c0 < n && run < args.n_kv_max; c0 += nth*E) {
        const int e0 = c0 + tiitg*E;

        uint bits = 0;
        if (vec4 && e0 + E <= n) {
            device const half4 * pm4 = (device const half4 *) (pm + e0);
            half4 v[E/4];
            for (int k = 0; k < E/4; ++k) {
                v[k] = pm4[k];
            }
            for (int k = 0; k < E/4; ++k) {
                for (int l = 0; l < 4; ++l) {
                    bits |= isfinite((float) v[k][l]) ? (1u << (4*k + l)) : 0u;
                }
            }
        } else {
            for (int k = 0; k < E; ++k) {
                const int i = e0 + k;
                if (i < n && isfinite((float) pm[i])) {
                    bits |= 1u << k;
                }
            }
        }

        const int cnt = popcount(bits);

        // simd collectives: all lanes evaluate them
        const int sg_excl = simd_prefix_exclusive_sum(cnt);
        const int sg_tot  = simd_sum(cnt);
        if (tiisg == 0) {
            tcount[sgitg] = sg_tot;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sg_base = 0;
        int tot     = 0;
        for (int s = 0; s < nsg; ++s) {
            const int v = tcount[s];
            sg_base += s < sgitg ? v : 0;
            tot     += v;
        }

        // tcount is overwritten in the next chunk
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
        int b = run + sg_base + sg_excl;
        while (bits != 0 && b < args.n_kv_max) {
            pidx[b++] = e0 + ctz(bits);
            bits &= bits - 1;
        }

        run += tot;
    }

    // pad the tail of the list with -1
    const int count = min(run, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += nth) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh   [[function_constant(FC_LIGHTNING_INDEXER + 0)]];
// rows: key i is row rows[i] of k (a fused GET_ROWS), read in place instead of from a gathered copy
constant bool  FC_lightning_indexer_rows [[function_constant(FC_LIGHTNING_INDEXER + 1)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            const int64_t ir = FC_lightning_indexer_rows ? (int64_t) ((device const int32_t *) rows)[i_kv_0 + ik] : (int64_t) (i_kv_0 + ik);

            device const kd4x4_t * kr = (device const kd4x4_t *) (k + ir*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

// v2: the rows of the Q*K^T tiles are (token, head) pairs of NB tokens, so a few heads (e.g. 4) still fill the 8x8
// tiles, and Q is staged once per NB tokens instead of once per token. Same per-element arithmetic and the same order
// of the head accumulation as kernel_lightning_indexer (bit-identical scores)
template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer_v2(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NB    = OP_LIGHTNING_INDEXER_V2_NB; // tokens per threadgroup
    constexpr short RP    = 64;                         // (token, head) rows staged per pass

    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    static_assert(NKPSG == 8, "one 8-key tile per simdgroup");
    static_assert(RP*DK <= NK*DK, "Q staging reuses the K staging buffer");

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup

    threadgroup half  sbuf[NK*DK];   // K staging, then Q staging [RP][DK]
    threadgroup float sacc[NB*NK];   // scores [NB][NK]
    threadgroup float stile[NSG*64]; // per-simdgroup 8x8 Q*K^T tile
    threadgroup float sw[RP];        // head weights of the staged rows

    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sbuf;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            const int64_t ir = FC_lightning_indexer_rows ? (int64_t) ((device const int32_t *) rows)[i_kv_0 + ik] : (int64_t) (i_kv_0 + ik);

            device const kd4x4_t * kr = (device const kd4x4_t *) (k + ir*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    for (short i = tiitg; i < NB*NK; i += NTG) {
        sacc[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sbuf + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    const int i_batch_0 = tgpig.y*NB;
    const int n_batch   = min((int) NB, args.n_batch - i_batch_0);
    const int n_rows    = n_batch*NH;

    threadgroup float * ptile = stile + sgitg*64;

    for (int r0 = 0; r0 < n_rows; r0 += RP) {
        // all simdgroups are done with the K staging / the previous pass
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // stage the rows r0 .. r0 + RP: row r is head r%NH of token r/NH
        for (short i = tiitg; i < RP*(DK/4); i += NTG) {
            const short rr = i/(DK/4);
            const short i4 = i%(DK/4);
            const int   r  = r0 + rr;

            if (r < n_rows) {
                device const float4 * q4 = (device const float4 *) (q + (i_batch_0 + r/NH)*args.nbq2 + (r%NH)*args.nbq1 + i_stream*args.nbq3);
                ((threadgroup half4 *) sbuf)[i] = half4(q4[i4]);
            } else {
                ((threadgroup half4 *) sbuf)[i] = half4(0.0h);
            }
        }

        if (tiitg < RP) {
            const int r = r0 + tiitg;
            sw[tiitg] = r < n_rows ? ((device const float *) (w + (i_batch_0 + r/NH)*args.nbw1 + i_stream*args.nbw3))[r%NH] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short rt = 0; rt < RP/8 && r0 + 8*rt < n_rows; ++rt) {
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sbuf + 8*rt*DK + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            simdgroup_store(mqk, ptile, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // ReLU, apply the head weight, accumulate the heads of each token in order
            if (8 % NH == 0) {
                // the tile holds 8/NH whole tokens: one lane per (token, key)
                const short t = tiisg/NKPSG;
                if (t < 8/NH) {
                    for (short h = 0; h < NH; ++h) {
                        const short rr = t*NH + h;
                        const int   r  = r0 + 8*rt + rr;
                        if (r < n_rows) {
                            sacc[(r/NH)*NK + sgitg*NKPSG + tiisg%NKPSG] += max(ptile[rr*NKPSG + tiisg%NKPSG], 0.0f)*sw[8*rt + rr];
                        }
                    }
                }
            } else if (tiisg < NKPSG) {
                // one lane per key
                for (short rr = 0; rr < 8; ++rr) {
                    const int r = r0 + 8*rt + rr;
                    if (r < n_rows) {
                        sacc[(r/NH)*NK + sgitg*NKPSG + tiisg] += max(ptile[rr*NKPSG + tiisg], 0.0f)*sw[8*rt + rr];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short i = tiitg; i < n_batch*NK; i += NTG) {
        const int ib = i/NK;
        const int ik = i_kv_0 + i%NK;
        if (ik < args.n_kv) {
            const int i_batch = i_batch_0 + ib;

            device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
            device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

            pd[ik] = sacc[i] + (float) pm[ik];
        }
    }
}

typedef decltype(kernel_lightning_indexer_v2<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_v2_t;

template [[host_name("kernel_lightning_indexer_v2_f32")]]  kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_v2_f16")]]  kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<half4x4,  1, dequantize_f16>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_v2_bf16")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<bfloat4x4, 1, dequantize_bf16>;
#endif
template [[host_name("kernel_lightning_indexer_v2_q4_0")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_v2_q4_1")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_v2_q5_0")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_v2_q5_1")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_v2_q8_0")]] kernel kernel_lightning_indexer_v2_t kernel_lightning_indexer_v2<block_q8_0, 2, dequantize_q8_0>;

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;

// sparse flash attention over per-row KV index lists (built by kernel_flash_attn_ext_vec_idx), for batches of
// queries whose mask is shared by all heads (mask ne32 == 1): all G = 8 query heads of one KV head attend to the same
// KV rows, so one threadgroup handles one (query row, KV head) pair, gathers each selected K/V row once into threadgroup
// memory (dequantized to half) and computes Q*K^T and P*V with 8x8 simdgroup matrices (the 8 rows are the 8 heads)
// - C = 32 KV rows per step, NSG = 4 simdgroups: simdgroup s computes the score columns [8s, 8s+8), runs the online
//   softmax of the rows [2s, 2s+2) and owns the output columns [s*DV/4, (s+1)*DV/4)
// - K and V share one buffer: V is gathered after all simdgroups are done with K
// - the kernel is occupancy bound: keep the threadgroup memory small
template<
    typename kd4x4_t, short nl_k, void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &),
    typename vd4x4_t, short nl_v, void (*deq_v)(device const vd4x4_t *, short, thread half4x4 &),
    short DK, short DV, short C, short NSG>
kernel void kernel_flash_attn_ext_sparse_mma(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * idx,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short G   = 8;   // query heads per KV head (rows of the matrices)
    constexpr short NCT = C/8;      // score column tiles
    constexpr short NDS = NSG/NCT;  // the simdgroups of one column tile split DK in NDS parts
    constexpr short DKS = DK/8/NDS; // Q*K^T 8x8 steps per simdgroup
    constexpr short NT  = NSG*N_SIMDWIDTH;
    constexpr short RPS = G/NSG;  // softmax rows per simdgroup
    constexpr short DKV = DK > DV ? DK : DV;
    constexpr short DV4 = DV/NSG; // output columns per simdgroup
    constexpr short NO  = DV4/8;  // output 8x8 tiles per simdgroup

    static_assert(DK % 16 == 0 && DV % (8*NSG) == 0, "unsupported head size");
    static_assert(C <= N_SIMDWIDTH && NSG % NCT == 0 && (DK/8) % NDS == 0, "unsupported C");

    const short ict = sgitg%NCT;
    const short ids = sgitg/NCT;

    const int iq1 = tgpig[0];
    const int ikv = tgpig[1];
    const int iq3 = tgpig[2];

    // shared memory: KV rows [C][DKV] half | partial scores [NDS][G][C] float, then P [G][C] | diag(ms) [64] float | idx [C] int | bias [C] float
    threadgroup half  * skv   = shmem;
    threadgroup float * sS    = (threadgroup float *) (shmem + C*DKV);
    threadgroup float * sD    = sS + NDS*G*C;
    threadgroup int   * sidx  = (threadgroup int *) (sD + 64);
    threadgroup float * sbias = (threadgroup float *) (sidx + C);

    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    k += ikv*args.nb12 + ikv3*args.nb13;
    v += ikv*args.nb22 + ikv3*args.nb23;

    device const half * pm   = (device const half *) (mask + (int64_t) iq1*args.nb31 + (iq3%args.ne33)*args.nb33);
    device const int  * pidx = (device const int *) idx + ((int64_t)(iq3%args.ne33)*args.ne32*args.ne31 + iq1)*args.n_kv_max_padded;

    // load the G query rows (heads ikv*G .. ikv*G + G-1) as half into skv, then into registers
    {
        device const char * q0 = q + (int64_t) iq1*args.nb01 + (int64_t) ikv*G*args.nb02 + (int64_t) iq3*args.nb03;
        for (int i = tiitg; i < G*DK/4; i += NT) {
            const int r = i/(DK/4);
            const int c = i%(DK/4);
            ((threadgroup half4 *) skv)[i] = (half4) ((device const float4 *) (q0 + r*args.nb02))[c];
        }
    }
    for (int i = tiitg; i < 64; i += NT) {
        sD[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the Q tiles of the DK part of this simdgroup
    simdgroup_half8x8 mq[DKS];
    FOR_UNROLL (short i = 0; i < DKS; ++i) {
        simdgroup_load(mq[i], skv + 8*(ids*DKS + i), DK);
    }

    simdgroup_float8x8 mo[NO];
    FOR_UNROLL (short i = 0; i < NO; ++i) {
        mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // online softmax state of the rows RPS*sgitg + rr
    float M[RPS];
    float S[RPS];
    FOR_UNROLL (short rr = 0; rr < RPS; ++rr) {
        M[rr] = -FLT_MAX/2;
        S[rr] = 0.0f;
    }

    for (int ic = 0; ic < args.ne11; ic += C) {
        // all simdgroups are done with the previous step (and with the Q staging) from here on
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < C) {
            const int i11 = pidx[ic + tiitg];
            sidx [tiitg] = i11;
            sbias[tiitg] = i11 >= 0 ? (float) pm[i11] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sidx[0] < 0) {
            break; // the rest of the list is padding
        }

        // gather K: C rows of DK/16 groups of 16 values; padding rows are zero (their scores are -inf)
        for (int i = tiitg; i < C*(DK/16); i += NT) {
            const int  c   = i/(DK/16);
            const int  g   = i%(DK/16);
            const int  i11 = sidx[c];
            half4x4 t = half4x4(0.0h);
            if (i11 >= 0) {
                deq_k((device const kd4x4_t *) (k + (int64_t) i11*args.nb11) + g/nl_k, g%nl_k, t);
            }
            *((threadgroup half4x4 *) (skv + c*DKV + 16*g)) = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (partial) scores of the columns [8*ict, 8*ict + 8) over the DK part ids
        {
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short i = 0; i < DKS; ++i) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, skv + 8*ict*DKV + 8*(ids*DKS + i), DKV, 0, true);
                simdgroup_multiply_accumulate(mqk, mq[i], mk, mqk);
            }
            simdgroup_store(mqk, sS + ids*G*C + 8*ict, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // gather V into the same buffer (K is no longer needed)
        for (int i = tiitg; i < C*(DV/16); i += NT) {
            const int  c   = i/(DV/16);
            const int  g   = i%(DV/16);
            const int  i11 = sidx[c];
            half4x4 t = half4x4(0.0h);
            if (i11 >= 0) {
                deq_v((device const vd4x4_t *) (v + (int64_t) i11*args.nb21) + g/nl_v, g%nl_v, t);
            }
            *((threadgroup half4x4 *) (skv + c*DKV + 16*g)) = t;
        }

        // online softmax of the rows of this simdgroup (lane = column); P overwrites the scores in place
        {
            const float b = tiisg < C ? sbias[tiisg] : -INFINITY;
            FOR_UNROLL (short rr = 0; rr < RPS; ++rr) {
                const short r = RPS*sgitg + rr;
                float qk = 0.0f;
                if (tiisg < C) {
                    FOR_UNROLL (short d = 0; d < NDS; ++d) {
                        qk += sS[d*G*C + r*C + tiisg];
                    }
                }
                const float s  = fma(qk, args.scale, b);
                // lazy rescaling: the running max only moves when the new scores exceed it by more than 8
                // (P <= e^8 in f32 is harmless); the final 1/S uses the same max, so the result is unchanged
                const float cm = simd_max(s);
                float ms = 1.0f;
                if (cm > M[rr] + 8.0f) {
                    ms    = exp(M[rr] - cm);
                    M[rr] = cm;
                }
                const float vs = exp(s - M[rr]);
                S[rr] = S[rr]*ms + simd_sum(vs);
                if (tiisg < C) {
                    sS[r*C + tiisg] = vs;
                }
                if (tiisg == 0) {
                    sD[r*9] = ms;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V over the output columns of this simdgroup
        {
            // rescale only when a row moved its max in this step
            if (simd_any(tiisg < G && sD[tiisg*9] != 1.0f)) {
                simdgroup_float8x8 md;
                simdgroup_load(md, sD, 8);
                FOR_UNROLL (short j = 0; j < NO; ++j) {
                    simdgroup_float8x8 t;
                    simdgroup_multiply(t, md, mo[j]);
                    mo[j] = t;
                }
            }

            FOR_UNROLL (short cc = 0; cc < C/8; ++cc) {
                simdgroup_float8x8 mp;
                simdgroup_load(mp, sS + 8*cc, C);
                FOR_UNROLL (short j = 0; j < NO; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + 8*cc*DKV + sgitg*DV4 + 8*j, DKV);
                    simdgroup_multiply_accumulate(mo[j], mp, mv, mo[j]);
                }
            }
        }
    }

    // final 1/S scale and store: rows are the heads ikv*G + r of query row iq1
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup float * so = (threadgroup float *) skv; // [G][DV] float fits in the C*DKV halfs
        FOR_UNROLL (short j = 0; j < NO; ++j) {
            simdgroup_store(mo[j], so + sgitg*DV4 + 8*j, DV);
        }
        if (tiisg == 0) {
            FOR_UNROLL (short rr = 0; rr < RPS; ++rr) {
                sD[RPS*sgitg + rr] = S[rr] == 0.0f ? 0.0f : 1.0f/S[rr];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup float * so = (threadgroup float *) skv;
        // dst rows: rid = iq3*ne2*ne1 + head + iq1*ne1 (ne1 = number of heads)
        device float * d0 = (device float *) dst + ((int64_t) iq3*args.ne2*args.ne1 + (int64_t) ikv*G + (int64_t) iq1*args.ne1)*DV;
        for (int i = tiitg; i < G*DV; i += NT) {
            d0[i] = so[i]*sD[i/DV];
        }
    }
}

typedef decltype(kernel_flash_attn_ext_sparse_mma<half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 256, 256, 32, 4>) kernel_flash_attn_ext_sparse_mma_t;

#define SMMA_INST1(tn, bt, nl, deq, D, C, NSG) \
template [[host_name("kernel_flash_attn_ext_sparse_mma_" tn "_dk" #D "_dv" #D "_c" #C "_nsg" #NSG)]] kernel kernel_flash_attn_ext_sparse_mma_t kernel_flash_attn_ext_sparse_mma<bt, nl, deq, bt, nl, deq, D, D, C, NSG>;
#define SMMA_INST(tn, bt, nl, deq, D) \
    SMMA_INST1(tn, bt, nl, deq, D, 32, 4) \
    SMMA_INST1(tn, bt, nl, deq, D, 32, 8) \
    SMMA_INST1(tn, bt, nl, deq, D, 16, 4)

SMMA_INST("f16",  half4x4,    1, dequantize_f16,  256)
SMMA_INST("q8_0", block_q8_0, 2, dequantize_q8_0, 256)
SMMA_INST("f16",  half4x4,    1, dequantize_f16,  128)
SMMA_INST("q8_0", block_q8_0, 2, dequantize_q8_0, 128)
