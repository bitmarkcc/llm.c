/*
Bitmark v2 miner: LoRA structured-delta proof-of-useful-work (see
doc/btm-proof-of-useful-work.md and llmc/btmrecord.h for the record format).

Per mining attempt:
- build the base model: fixed-seed full GPT-2 init (BTM2_BASE_SEED) + apply all
  chain records from btm-cp2.bin
- train rank-r LoRA factors (A ~ N(0,0.02) from the attempt seed, B = 0) on the
  4*L weight matrices, base frozen: 30 AdamW steps on the factors only
- commit: quantize factors to int8 + fp16 scales, materialize the QUANTIZED
  delta (so the scored model is exactly what a verifier reconstructs), build the
  typed record, double-SHA256 it, use the hash to select the val batch
  (commit-then-evaluate), score, and hand back the record with head <- hash
- best of n_attempts is appended to btm-cp2.bin

The model/layer code below (through gpt2_free) is shared verbatim with the v1
miner; the v2 logic starts at "v2 LoRA miner" near the end of the file.
*/

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <assert.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
// defines: sha256_hash (self-contained SHA-256; no OpenSSL)
#include "llmc/sha256.h"
// defines: the v2 typed record format, fp16, int8 quant, LoRA expansion, base init
#include "llmc/btmrecord.h"
// defines: MoE geometry, top-k gating, expert-aware records, trunk extensions
#include "llmc/btmmoe.h"
// defines: btmk_dot / matmul_forward_k -- the canonical 4-accumulator kernel
#include "llmc/btmkernel.h"
// defines: node-side weight-state cache (NOT consensus)
#include "llmc/btmcache.h"

// defines: corpus-commitment proof construction (miner half; hosted, uses stdio/malloc)
#include "llmc/btmcorpus_build.h"
#include "llmc/btmcorpus_params.h"

// defines: the trunk geometry (E, K, H, L, C, V) -- CONSENSUS, single source of truth
#include "llmc/btmtrunk_params.h"
#include <float.h>
#ifdef OMP
#include <omp.h>
#endif
// our own utilities
// defines: fopenCheck, freadCheck, fcloseCheck, fseekCheck, mallocCheck
#include "llmc/utils.h"
// defines: tokenizer_init, tokenizer_decode, tokenizer_free
#include "llmc/tokenizer.h"
// defines: dataloader_init, dataloader_reset, dataloader_next_batch, dataloader_free
#include "llmc/dataloader.h"

typedef unsigned char uchar;

// ----------------------------------------------------------------------------
// all the individual layers' forward and backward passes
// B = batch_size, T = sequence_length, C = channels, V = vocab_size

void encoder_forward(float* out,
                   int* inp, float* wte, float* wpe,
                   int B, int T, int C) {
    // out is (B,T,C). At each position (b,t), a C-dimensional vector summarizing token & position
    // inp is (B,T) of integers, holding the token ids at each (b,t) position
    // wte is (V,C) of token embeddings, short for "weight token embeddings"
    // wpe is (maxT,C) of position embeddings, short for "weight positional embedding"
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the output position in out[b,t,:]
            float* out_bt = out + b * T * C + t * C;
            // get the index of the token at inp[b, t]
            int ix = inp[b * T + t];
            // seek to the position in wte corresponding to the token
            float* wte_ix = wte + ix * C;
            // seek to the position in wpe corresponding to the position
            float* wpe_t = wpe + t * C;
            // add the two vectors and store the result in out[b,t,:]
            for (int i = 0; i < C; i++) {
                out_bt[i] = wte_ix[i] + wpe_t[i];
            }
        }
    }
}

void encoder_backward(float* dwte, float* dwpe,
                      float* dout, int* inp,
                      int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float* dout_bt = dout + b * T * C + t * C;
            int ix = inp[b * T + t];
            float* dwte_ix = dwte + ix * C;
            float* dwpe_t = dwpe + t * C;
            for (int i = 0; i < C; i++) {
                float d = dout_bt[i];
                dwte_ix[i] += d;
                dwpe_t[i] += d;
            }
        }
    }
}

void layernorm_forward(float* out, float* mean, float* rstd,
                       float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float eps = 1e-5f;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the input position inp[b,t,:]
            float* x = inp + b * T * C + t * C;
            // calculate the mean
            float m = 0.0f;
            for (int i = 0; i < C; i++) {
                m += x[i];
            }
            m = m/C;
            // calculate the variance (without any bias correction)
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v = v/C;
            // calculate the rstd (reciprocal standard deviation)
            float s = 1.0f / sqrtf(v + eps);
            // seek to the output position in out[b,t,:]
            float* out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                float n = (s * (x[i] - m)); // normalize
                float o = n * weight[i] + bias[i]; // scale and shift
                out_bt[i] = o; // write
            }
            // cache the mean and rstd for the backward pass later
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}

void layernorm_backward(float* dinp, float* dweight, float* dbias,
                        float* dout, float* inp, float* weight, float* mean, float* rstd,
                        int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float* dout_bt = dout + b * T * C + t * C;
            float* inp_bt = inp + b * T * C + t * C;
            float* dinp_bt = dinp + b * T * C + t * C;
            float mean_bt = mean[b * T + t];
            float rstd_bt = rstd[b * T + t];

            // first: two reduce operations
            float dnorm_mean = 0.0f;
            float dnorm_norm_mean = 0.0f;
            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                dnorm_mean += dnorm_i;
                dnorm_norm_mean += dnorm_i * norm_bti;
            }
            dnorm_mean = dnorm_mean / C;
            dnorm_norm_mean = dnorm_norm_mean / C;

            // now iterate again and accumulate all the gradients
            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                // gradient contribution to bias
                dbias[i] += dout_bt[i];
                // gradient contribution to weight
                dweight[i] += norm_bti * dout_bt[i];
                // gradient contribution to input
                float dval = 0.0f;
                dval += dnorm_i; // term 1
                dval -= dnorm_mean; // term 2
                dval -= norm_bti * dnorm_norm_mean; // term 3
                dval *= rstd_bt; // final scale
                dinp_bt[i] += dval;
            }
        }
    }
}

void matmul_forward_naive(float* out,
                         const float* inp, const float* weight, const float* bias,
                         int B, int T, int C, int OC) {
    // the most naive implementation of matrix multiplication
    // this serves as an algorithmic reference, and as a fallback for
    // unfriendly input shapes inside matmul_forward(), below.
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int bt = b * T + t;
            for (int o = 0; o < OC; o++) {
                float val = (bias != NULL) ? bias[o] : 0.0f;
                for (int i = 0; i < C; i++) {
                    val += inp[bt * C + i] * weight[o*C + i];
                }
                out[bt * OC + o] = val;
            }
        }
    }
}

void matmul_forward(float* out,
                    const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    // most of the running time is spent here and in matmul_backward
    // therefore, the implementation below is very mildly optimized
    // this function is otherwise identical to that of matmul_forward_naive()
    // OC is short for "output channels"
    // inp is (B,T,C), weight is (OC, C), bias is (OC)
    // out will be (B,T,OC)

    // make sure the tiled loop will be correct or fallback to naive version
    const int LOOP_UNROLL = 8;
    if (B*T % LOOP_UNROLL != 0) {
        matmul_forward_naive(out, inp, weight, bias, B, T, C, OC);
        return;
    }

    // collapse the B and T loops into one and turn it into a strided loop.
    // then we can tile the inner loop, and reuse the loaded weight LOOP_UNROLL many times
    #pragma omp parallel for
    for (int obt = 0; obt < B * T; obt += LOOP_UNROLL) {
        for (int o = 0; o < OC; o++) {
            // we'll keep LOOP_UNROLL many results in registers
            float result[LOOP_UNROLL];
            // initialize the bias, if it exists
            for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                result[ibt] = (bias != NULL) ? bias[o] : 0.0f;
            }
            // inner loops. Because we do LOOP_UNROLL steps of inner bt, we can cache
            // the value of weight[i + o * C] and reuse it.
            // we compile with -Ofast, so the compiler will turn the inner loop into FMAs
            for (int i = 0; i < C; i++) {
                float w = weight[i + o * C];
                for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                    int bt = obt + ibt;
                    result[ibt] += inp[bt * C + i] * w;
                }
            }
            // write back results to main memory
            for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                int bt = obt + ibt;
                out[bt * OC + o] = result[ibt];
            }
        }
    }
}

void matmul_backward(float* dinp, float* dweight, float* dbias,
                     const float* dout, const float* inp, const float* weight,
                     int B, int T, int C, int OC) {
    // most of the running time is spent here and in matmul_forward
    // this backward could be done in a single "round" of loops
    // but that doesn't afford an efficient parallelization strategy

    // backward into inp first, parallelize over B,T
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float* dout_bt = dout + b * T * OC + t * OC;
            float* dinp_bt = dinp + b * T * C + t * C;
            for (int o = 0; o < OC; o++) {
                const float* wrow = weight + o*C;
                float d = dout_bt[o];
                for (int i = 0; i < C; i++) {
                    dinp_bt[i] += wrow[i] * d;
                }
            }
        }
    }
    // backward into weight/bias, parallelize over output channels OC
    #pragma omp parallel for
    for (int o = 0; o < OC; o++) {
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                const float* dout_bt = dout + b * T * OC + t * OC;
                const float* inp_bt = inp + b * T * C + t * C;
                float* dwrow = dweight + o*C;
                float d = dout_bt[o];
                if (dbias != NULL) { dbias[o] += d; }
                for (int i = 0; i < C; i++) {
                    dwrow[i] += inp_bt[i] * d;
                }
            }
        }
    }
}

void attention_forward(float* out, float* preatt, float* att,
                       float* inp,
                       int B, int T, int C, int NH) {
    // input is (B, T, 3C) holding the query, key, value (Q, K, V) vectors
    // preatt, att are (B, NH, T, T). NH = number of heads, T = sequence length
    // that holds the pre-attention and post-attention scores (used in backward)
    // output is (B, T, C)
    // attention is the only layer that mixes information across time
    // every other operation is applied at every (b,t) position independently
    // (and of course, no layer mixes information across batch)
    int C3 = C*3;
    int hs = C / NH; // head size
    float scale = 1.0 / sqrtf(hs);

    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                float* query_t = inp + b * T * C3 + t * C3 + h * hs;
                float* preatt_bth = preatt + b*NH*T*T + h*T*T + t*T;
                float* att_bth = att + b*NH*T*T + h*T*T + t*T;

                // pass 1: calculate query dot key and maxval
                float maxval = -10000.0f; // TODO something better
                for (int t2 = 0; t2 <= t; t2++) {
                    float* key_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key

                    // (query_t) dot (key_t2)
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        val += query_t[i] * key_t2[i];
                    }
                    val *= scale;
                    if (val > maxval) {
                        maxval = val;
                    }

                    preatt_bth[t2] = val;
                }

                // pass 2: calculate the exp and keep track of sum
                // maxval is being calculated and subtracted only for numerical stability
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float expv = expf(preatt_bth[t2] - maxval);
                    expsum += expv;
                    att_bth[t2] = expv;
                }
                float expsum_inv = expsum == 0.0f ? 0.0f : 1.0f / expsum;

                // pass 3: normalize to get the softmax
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 <= t) {
                        att_bth[t2] *= expsum_inv;
                    } else {
                        // causal attention mask. not strictly necessary to set to zero here
                        // only doing this explicitly for debugging and checking to PyTorch
                        att_bth[t2] = 0.0f;
                    }
                }

                // pass 4: accumulate weighted values into the output of attention
                float* out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) { out_bth[i] = 0.0f; }
                for (int t2 = 0; t2 <= t; t2++) {
                    float* value_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C*2; // +C*2 because it's value
                    float att_btht2 = att_bth[t2];
                    for (int i = 0; i < hs; i++) {
                        out_bth[i] += att_btht2 * value_t2[i];
                    }
                }
            }
        }
    }
}

void attention_backward(float* dinp, float* dpreatt, float* datt,
                        float* dout, float* inp, float* att,
                        int B, int T, int C, int NH) {
    // inp/dinp are (B, T, 3C) Q,K,V
    // att/datt/dpreatt are (B, NH, T, T)
    // dout is (B, T, C)
    int C3 = C*3;
    int hs = C / NH; // head size
    float scale = 1.0 / sqrtf(hs);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                float* att_bth = att + b*NH*T*T + h*T*T + t*T;
                float* datt_bth = datt + b*NH*T*T + h*T*T + t*T;
                float* dpreatt_bth = dpreatt + b*NH*T*T + h*T*T + t*T;
                float* dquery_t = dinp + b * T * C3 + t * C3 + h * hs;
                float* query_t = inp + b * T * C3 + t * C3 + h * hs;

                // backward pass 4, through the value accumulation
                float* dout_bth = dout + b * T * C + t * C + h * hs;
                for (int t2 = 0; t2 <= t; t2++) {
                    float* value_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C*2; // +C*2 because it's value
                    float* dvalue_t2 = dinp + b * T * C3 + t2 * C3 + h * hs + C*2;
                    for (int i = 0; i < hs; i++) {
                        // in the forward pass this was:
                        // out_bth[i] += att_bth[t2] * value_t2[i];
                        // so now we have:
                        datt_bth[t2] += value_t2[i] * dout_bth[i];
                        dvalue_t2[i] += att_bth[t2] * dout_bth[i];
                    }
                }

                // backward pass 2 & 3, the softmax
                // note that softmax (like e.g. tanh) doesn't need the input (preatt) to backward
                for (int t2 = 0; t2 <= t; t2++) {
                    for (int t3 = 0; t3 <= t; t3++) {
                        float indicator = t2 == t3 ? 1.0f : 0.0f;
                        float local_derivative = att_bth[t2] * (indicator - att_bth[t3]);
                        dpreatt_bth[t3] += local_derivative * datt_bth[t2];
                    }
                }

                // backward pass 1, the query @ key matmul
                for (int t2 = 0; t2 <= t; t2++) {
                    float* key_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key
                    float* dkey_t2 = dinp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key
                    for (int i = 0; i < hs; i++) {
                        // in the forward pass this was:
                        // preatt_bth[t2] += (query_t[i] * key_t2[i]) * scale;
                        // so now we have:
                        dquery_t[i] += key_t2[i] * dpreatt_bth[t2] * scale;
                        dkey_t2[i] += query_t[i] * dpreatt_bth[t2] * scale;
                    }
                }
            }
        }
    }
}

#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)
void gelu_forward(float* out, float* inp, int N) {
    // (approximate) GeLU elementwise non-linearity in the MLP block of Transformer
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
    }
}

// we want to use -Ofast optimization, but sadly GeLU breaks, so disable this flag just for it (#168)
#pragma float_control(precise, on, push)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-finite-math-only")))
#endif
void gelu_backward(float* dinp, float* inp, float* dout, int N) {
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        float tanh_arg = GELU_SCALING_FACTOR * (x + cube);
        float tanh_out = tanhf(tanh_arg);
        float coshf_out = coshf(tanh_arg);
        float sech_out = 1.0f / (coshf_out * coshf_out);
        float local_grad = 0.5f * (1.0f + tanh_out) + x * 0.5f * sech_out * GELU_SCALING_FACTOR * (1.0f + 3.0f * 0.044715f * x * x);
        dinp[i] += local_grad * dout[i];
    }
}
#pragma float_control(pop)

void residual_forward(float* out, float* inp1, float* inp2, int N) {
    for (int i = 0; i < N; i++) {
        out[i] = inp1[i] + inp2[i];
    }
}

void residual_backward(float* dinp1, float* dinp2, float* dout, int N) {
    for (int i = 0; i < N; i++) {
        dinp1[i] += dout[i];
        dinp2[i] += dout[i];
    }
}

void softmax_forward(float* probs, float* logits, int B, int T, int V, int Vp) {
    // output: probs are (B,T,Vp) of the probabilities (sums to 1.0 in each b,t position)
    // input: logits is (B,T,Vp) of the unnormalized log probabilities
    // Vp is the padded vocab size (for efficiency), V is the "real" vocab size
    // example: Vp is 50304 and V is 50257
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // probs <- softmax(logits)
            float* logits_bt = logits + b * T * Vp + t * Vp;
            float* probs_bt = probs + b * T * Vp + t * Vp;

            // maxval is only calculated and subtracted for numerical stability
            float maxval = -10000.0f; // TODO something better
            for (int i = 0; i < V; i++) {
                if (logits_bt[i] > maxval) {
                    maxval = logits_bt[i];
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < V; i++) {
                probs_bt[i] = expf(logits_bt[i] - maxval);
                sum += probs_bt[i];
            }
            // note we only loop to V, leaving the padded dimensions
            for (int i = 0; i < V; i++) {
                probs_bt[i] /= sum;
            }
            // for extra super safety we may wish to include this too,
            // forcing the probabilities here to be zero, but it shouldn't matter
            for (int i = V; i < Vp; i++) {
                probs_bt[i] = 0.0f;
            }
        }
    }
}

void crossentropy_forward(float* losses,
                          float* probs, int* targets,
                          int B, int T, int Vp) {
    // output: losses is (B,T) of the individual losses at each position
    // input: probs are (B,T,Vp) of the probabilities
    // input: targets is (B,T) of integers giving the correct index in logits
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // loss = -log(probs[target])
            float* probs_bt = probs + b * T * Vp + t * Vp;
            int ix = targets[b * T + t];
            losses[b * T + t] = -logf(probs_bt[ix]);
        }
    }
}

void crossentropy_softmax_backward(float* dlogits,
                           float* dlosses, float* probs, int* targets,
                           int B, int T, int V, int Vp) {
    // backwards through both softmax and crossentropy
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float* dlogits_bt = dlogits + b * T * Vp + t * Vp;
            float* probs_bt = probs + b * T * Vp + t * Vp;
            float dloss = dlosses[b * T + t];
            int ix = targets[b * T + t];
            // note we only loop to V, leaving the padded dimensions
            // of dlogits untouched, so gradient there stays at zero
            for (int i = 0; i < V; i++) {
                float p = probs_bt[i];
                float indicator = i == ix ? 1.0f : 0.0f;
                dlogits_bt[i] += (p - indicator) * dloss;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPT-2 model definition

typedef struct {
    int max_seq_len; // max sequence length, e.g. 1024
    int vocab_size; // vocab size, e.g. 50257
    int padded_vocab_size; // padded to e.g. %128==0, 50304
    int num_layers; // number of layers, e.g. 12
    int num_heads; // number of heads in attention, e.g. 12
    int channels; // number of channels, e.g. 768
} GPT2Config;

// the parameters of the model (MoE: 18 tensors, see llmc/btmmoe.h)
#define NUM_PARAMETER_TENSORS 18
typedef struct {
    float* wte; // (V, C)
    float* wpe; // (maxT, C)
    float* ln1w; // (L, C)
    float* ln1b; // (L, C)
    float* qkvw; // (L, 3*C, C)
    float* qkvb; // (L, 3*C)
    float* attprojw; // (L, C, C)
    float* attprojb; // (L, C)
    float* ln2w; // (L, C)
    float* ln2b; // (L, C)
    float* fcw; // (L, E, 4*C, C) expert fc weights
    float* fcb; // (L, E, 4*C)
    float* fcprojw; // (L, E, C, 4*C) expert fcproj weights
    float* fcprojb; // (L, E, C)
    float* lnfw; // (C)
    float* lnfb; // (C)
    float* routerw; // (L, E, C)
    float* routerb; // (L, E)
} ParameterTensors;

void fill_in_parameter_sizes(size_t* param_sizes, GPT2Config config) {
    btmmoe_fill_param_sizes_h(param_sizes, config.padded_vocab_size, config.max_seq_len,
                              config.num_layers, config.channels, MOE_E, MOE_H);
}

// allocate memory for the parameters and point the individual tensors to the right places
float* malloc_and_point_parameters(ParameterTensors* params, size_t* param_sizes) {
    size_t num_parameters = 0;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        num_parameters += param_sizes[i];
    }
    // malloc all parameters all at once
    float* params_memory = (float*)mallocCheck(num_parameters * sizeof(float));
    // assign all the tensors
    float** ptrs[] = {
        &params->wte, &params->wpe, &params->ln1w, &params->ln1b, &params->qkvw, &params->qkvb,
        &params->attprojw, &params->attprojb, &params->ln2w, &params->ln2b, &params->fcw, &params->fcb,
        &params->fcprojw, &params->fcprojb, &params->lnfw, &params->lnfb, &params->routerw, &params->routerb
    };
    float* params_memory_iterator = params_memory;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        *(ptrs[i]) = params_memory_iterator;
        params_memory_iterator += param_sizes[i];
    }
    return params_memory;
}

#define NUM_ACTIVATION_TENSORS 27
typedef struct {
    float* encoded; // (B, T, C)
    float* ln1; // (L, B, T, C)
    float* ln1_mean; // (L, B, T)
    float* ln1_rstd; // (L, B, T)
    float* qkv; // (L, B, T, 3*C)
    float* atty; // (L, B, T, C)
    float* preatt; // (L, B, NH, T, T)
    float* att; // (L, B, NH, T, T)
    float* attproj; // (L, B, T, C)
    float* residual2; // (L, B, T, C)
    float* ln2; // (L, B, T, C)
    float* ln2_mean; // (L, B, T)
    float* ln2_rstd; // (L, B, T)
    float* fch; // (L, B, T, K, 4*C) per selected expert
    float* fch_gelu; // (L, B, T, K, 4*C)
    float* fcproj; // (L, B, T, C)
    float* residual3; // (L, B, T, C)
    float* lnf; // (B, T, C)
    float* lnf_mean; // (B, T)
    float* lnf_rstd; // (B, T)
    float* logits; // (B, T, V)
    float* probs; // (B, T, V)
    float* losses; // (B, T)
    float* router_logits; // (L, B, T, E)
    float* gates; // (L, B, T, K) renormalized softmax over the selected experts
    float* expert_sel; // (L, B, T, K) selected expert indices, float-encoded
    float* expert_out; // (L, B, T, K, C) pre-gate output of each selected expert
} ActivationTensors;

float* malloc_and_point_activations(ActivationTensors* acts, size_t* act_sizes) {
    size_t num_activations = 0;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        num_activations += act_sizes[i];
    }
    float* acts_memory = (float*)mallocCheck(num_activations * sizeof(float));
    float** ptrs[] = {
        &acts->encoded, &acts->ln1, &acts->ln1_mean, &acts->ln1_rstd, &acts->qkv, &acts->atty,
        &acts->preatt, &acts->att, &acts->attproj, &acts->residual2, &acts->ln2, &acts->ln2_mean,
        &acts->ln2_rstd, &acts->fch, &acts->fch_gelu, &acts->fcproj, &acts->residual3, &acts->lnf,
        &acts->lnf_mean, &acts->lnf_rstd, &acts->logits, &acts->probs, &acts->losses,
        &acts->router_logits, &acts->gates, &acts->expert_sel, &acts->expert_out
    };
    float* acts_memory_iterator = acts_memory;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        *(ptrs[i]) = acts_memory_iterator;
        acts_memory_iterator += act_sizes[i];
    }
    return acts_memory;
}

typedef struct {
    GPT2Config config;
    // the weights (parameters) of the model, and their sizes
    ParameterTensors params;
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    float* params_memory;
    size_t num_parameters;
    // gradients of the weights
    ParameterTensors grads;
    float* grads_memory;
    // buffers for the AdamW optimizer
    float* m_memory;
    float* v_memory;
    // the activations of the model, and their sizes
    ActivationTensors acts;
    size_t act_sizes[NUM_ACTIVATION_TENSORS];
    float* acts_memory;
    size_t num_activations;
    // gradients of the activations
    ActivationTensors grads_acts;
    float* grads_acts_memory;
    // other run state configuration
    int batch_size; // the batch size (B) of current forward pass
    int seq_len; // the sequence length (T) of current forward pass
    int* inputs; // the input tokens for the current forward pass
    int* targets; // the target tokens for the current forward pass
    float mean_loss; // after a forward pass with targets, will be populated with the mean loss
    // the currently active weights/parameters
    uint32_t* active_weights;
    size_t n_active_weights;
    bool* params_memory_active;
} GPT2;

void gpt2_build_from_checkpoint(GPT2 *model, const char* checkpoint_path) {

    // read in model from a checkpoint file
    FILE *model_file = fopenCheck(checkpoint_path, "rb");
    if (model_file == NULL) { printf("Error opening model file\n"); exit(1); }
    int model_header[256];
    freadCheck(model_header, sizeof(int), 256, model_file);
    if (model_header[0] != 20240326) { printf("Bad magic model file\n"); exit(1); }
    if (model_header[1] != 3) {
        printf("Bad version in model file\n");
        printf("---> HINT: try to re-run `python train_gpt2.py`\n");
        exit(1);
    }

    // read in hyperparameters
    size_t maxT, V, Vp, L, NH, C; // size_t to prevent int overflow
    model->config.max_seq_len = maxT = model_header[2];
    model->config.vocab_size = V = model_header[3];
    model->config.num_layers = L = model_header[4];
    model->config.num_heads = NH = model_header[5];
    model->config.channels = C = model_header[6];
    model->config.padded_vocab_size = Vp = model_header[7];
    printf("[GPT-2]\n");
    printf("max_seq_len: %zu\n", maxT);
    printf("vocab_size: %zu\n", V);
    printf("padded_vocab_size: %zu\n", Vp);
    printf("num_layers: %zu\n", L);
    printf("num_heads: %zu\n", NH);
    printf("channels: %zu\n", C);

    // allocate space for all the parameters and read them in
    fill_in_parameter_sizes(model->param_sizes,  model->config);

    // count the number of parameters
    size_t num_parameters = 0;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        num_parameters += model->param_sizes[i];
    }
    printf("num_parameters: %zu\n", num_parameters);
    model->num_parameters = num_parameters;

    // read in all the parameters from file
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);
    freadCheck(model->params_memory, sizeof(float), num_parameters, model_file);
    fcloseCheck(model_file);

    // other inits
    model->acts_memory = NULL;
    model->grads_memory = NULL;
    model->m_memory = NULL;
    model->v_memory = NULL;
    model->grads_acts_memory = NULL;
    model->inputs = NULL;
    model->targets = NULL;
    model->batch_size = 0;
    model->seq_len = 0;
    model->mean_loss = -1.0f; // -1.0f will designate no loss
}

// Build the miner's starting model. Two independent seeds with distinct roles:
//   rng_seed_1 picks WHICH n_active_weights parameter indices this attempt will train;
//   rng_seed_2 draws their random initial values (GPT-2 style normal init).
// All other weights start at 0 (layernorm params at 1), then the chain records in cp are
// applied on top -- each attempt trains on top of the network accumulated so far.
// The seeds are the miner's free choice and are NOT consensus-relevant: the published
// record stores explicit (index,value) pairs, so verifiers never replay this init.
void gpt2_build_from_random(GPT2 *model, int depth, size_t n_active_weights, unsigned int rng_seed_1, unsigned int rng_seed_2, uchar* cp, size_t cp_bytes) {
    // init random (training from scratch)

    // parameterize the size of gpt2 based only on the depth of the model (num_layers)
    model->config.num_layers = depth;
    // follows GPT-2 sizes
    int channels, num_heads;
    if      (depth == 6)  { channels = 384; num_heads = 6; } // gpt2-tiny (30M)
    else if (depth == 12) { channels = 768; num_heads = 12; } // gpt2 (124M)
    else if (depth == 24) { channels = 1024; num_heads = 16; } // gpt2-medium (350M)
    else if (depth == 36) { channels = 1280; num_heads = 20; } // gpt2-large (774M)
    else if (depth == 48) { channels = 1600; num_heads = 25; } // gpt2-xl (1558M)
    else { fprintf(stderr, "Unsupported depth for now\n"); exit(EXIT_FAILURE); }
    model->config.channels = channels;
    model->config.num_heads = num_heads;
    model->config.max_seq_len = 1024;
    model->config.vocab_size = 50257;
    model->config.padded_vocab_size = 50304; // padded to 128

    // fill in all the parameter tensor dimensions and types
    fill_in_parameter_sizes(model->param_sizes, model->config);
    model->num_parameters = 0;
    size_t num_parameters_bytes = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        model->num_parameters += model->param_sizes[i];
        num_parameters_bytes += model->param_sizes[i] * sizeof(float);
    }
    // create memory for model parameters on the device
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);

    model->acts_memory = NULL;
    model->grads_memory = NULL;
    model->m_memory = NULL;
    model->v_memory = NULL;
    model->grads_acts_memory = NULL;
    model->inputs = NULL;
    model->targets = NULL;
    model->batch_size = 0;
    model->seq_len = 0;
    model->mean_loss = -1.0f; // -1.0f will designate no loss

    //size_t n_active_weights = 4000; // number of weights that will be adjusted (change to 4000)
    printf("n_active_weights = %lu\n",n_active_weights);
    mt19937_state init_rng_1;
    manual_seed(&init_rng_1, rng_seed_1);

    // get a random subset of weights
    uint32_t* active_weights = malloc(n_active_weights*sizeof(uint32_t));
    size_t n_weights = model->num_parameters;
    printf("n_weights = %lu\n",n_weights);
    for (size_t i=0; i<n_active_weights; i++)
	active_weights[i] = n_weights; // dummy value
    bool* params_memory_active = malloc(sizeof(bool)*n_weights);
    for (size_t i=0; i<n_weights; i++)
	params_memory_active[i] = false;
    int i_active = 0;
    printf("rng_seed_1 = %u\n",rng_seed_1);
    for (size_t i=0; i<n_active_weights; i++) {
	// get random number from 0 to n_weights-1, not chosen before
	while (true) {
	    uint32_t rand_weight = (uint32_t)(randfloat32(&init_rng_1)*n_weights);
	    if (!params_memory_active[rand_weight]) { // bitmap check, same result as scanning active_weights but O(1)
		active_weights[i] = rand_weight;
		params_memory_active[rand_weight] = true;
		if (i%10000==0) printf("active_weights[%lu] = %u\n",i,active_weights[i]);
		break;
	    }
	}
    }
    
    model->active_weights = active_weights;
    model->n_active_weights = n_active_weights;
    model->params_memory_active = params_memory_active;

    mt19937_state init_rng_2;
    manual_seed(&init_rng_2, rng_seed_2);
    // allocate and random init the memory for all the parameters with GPT-2 schema
    // weights ~N(0, 0.02), biases 0, c_proj weights ~N(0, 0.02/(2*L)**0.5)
    // NOTE: assuming all parameters are of the type floatX, could be relaxed later
    float* params_memory_cpu = (float*)mallocCheck(num_parameters_bytes);
    memset(params_memory_cpu, 0, num_parameters_bytes);
    // fill in all the weights with random values
    float residual_scale = 1.0f / sqrtf(2.0f * model->config.num_layers);
    // we have to init all these tensors exactly in the order that PyTorch initializes them
    // so that we can match them up and get correctness and exactly the same initial conditions
    size_t L = model->config.num_layers;
    size_t offset = 0;
    for (int l = 0; l < L; l++) {
        offset = 0;
        for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
            // the layernorm parameters are all initialized to 1
            if (l == 0 && (i == 2 || i == 8 || i == 14)) { // only at l = 0 to init these just once
                for (size_t j = 0; j < model->param_sizes[i]; j++) {
                    params_memory_cpu[offset + j] = 1.0f;
                }
            }
            // weights tensors are handled here
            if ((l == 0 && (i == 0 || i == 1)) // only at l = 0, init the wte and wpe tensors
              || i == 4 || i == 6 || i == 10 || i == 12) {
                int n = model->param_sizes[i];
                size_t layer_offset = 0;
                if (i == 0) {
                    // for wte tensor (padded vocab) override to init V instead of Vp rows
                    n = model->config.vocab_size * model->config.channels;
                }
                if (i == 4 || i == 6 || i == 10 || i == 12) {
                    // weight tensors, we are only initializing layer l
                    assert(n % L == 0);
                    n = n / L;
                    layer_offset = l * n;
                }
                // in GPT-2, the projections back into the residual stream are additionally
                // scaled by 1/sqrt(2*L) for training stability
                float scale = (i == 6 || i == 12) ? 0.02f * residual_scale : 0.02f;
                // okay let's draw the random numbers and write them
                float *fp32_buffer = (float*)mallocCheck(n * sizeof(float));
                normal_(fp32_buffer, n, 0.0f, scale, &init_rng_2);
                for (size_t j = 0; j < n; j++) {
		    size_t i_pmc = offset+layer_offset+j;
		    if (params_memory_active[i_pmc]) {
			params_memory_cpu[i_pmc] = fp32_buffer[j];
		    }
		    /*else { // set inactive weights to 0
			params_memory_cpu[i_pmc] = 0.0f;
			}*/
                }
                free(fp32_buffer);
            }
            offset += model->param_sizes[i];
        }
    }

    // apply checkpoint data
    if (cp_bytes % 8 != 0) {
	printf("Warning: The size of the checkpoint data is not a multiple of 8. Ignoring it.\n");
    }
    else {
	size_t bytes_scanned = 0;
	while (bytes_scanned<cp_bytes) {
	    size_t n_cp_weights = *((size_t*)(cp+bytes_scanned+32));
	    for (int i=0; i<n_cp_weights; i++) {
		uint32_t weight_index = ((uint32_t*)(cp+bytes_scanned+40))[2*i];
		float weight_value = ((float*)(cp+bytes_scanned+40))[2*i+1];
		params_memory_cpu[weight_index] = weight_value;
	    }
	    bytes_scanned += 40+n_cp_weights*8;
	}
    }
    
    // copy them to the model
    memcpy(model->params_memory, params_memory_cpu, num_parameters_bytes);
    free(params_memory_cpu);
    //model->params_memory = params_memory_cpu;
}

// MoE FFN forward for one layer. Per token: router logits over E experts,
// consensus top-k selection (btmmoe_topk_gates: ties keep the lower index),
// renormalized softmax gates, out = sum_s gate_s * expert_s(x). Caches logits,
// selection, gates, per-slot hidden activations, and per-slot pre-gate outputs
// for the backward pass. Parallel over tokens (disjoint writes; deterministic).
void moe_ffn_forward(float* out, float* fch, float* fch_gelu,
                     float* router_logits, float* gates, float* expert_sel, float* expert_out,
                     const float* inp,
                     const float* fcw, const float* fcb,
                     const float* fcprojw, const float* fcprojb,
                     const float* routerw, const float* routerb,
                     int B, int T, int C, int E, int K) {
    int H = MOE_H; // expert hidden width (fine-grained)
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            size_t bt = (size_t)b * T + t;
            const float* x = inp + bt * C;
            float* logits = router_logits + bt * E;
            for (int e = 0; e < E; e++) {
                logits[e] = routerb[e] + btmk_dot(routerw + (size_t)e * C, x, C);
            }
            int sel[8]; // K <= 8
            float g[8];
            btmmoe_topk_gates(logits, E, K, sel, g);
            float* out_bt = out + bt * C;
            for (int c = 0; c < C; c++) out_bt[c] = 0.0f;
            for (int s = 0; s < K; s++) {
                int e = sel[s];
                expert_sel[bt * K + s] = (float)e;
                gates[bt * K + s] = g[s];
                float* h = fch + (bt * K + s) * H;
                const float* efcw = fcw + (size_t)e * H * C;
                const float* efcb = fcb + (size_t)e * H;
                for (int i = 0; i < H; i++) {
                    h[i] = efcb[i] + btmk_dot(efcw + (size_t)i * C, x, C);
                }
                float* hg = fch_gelu + (bt * K + s) * H;
                gelu_forward(hg, h, H);
                float* o = expert_out + (bt * K + s) * C;
                const float* epw = fcprojw + (size_t)e * C * H;
                const float* epb = fcprojb + (size_t)e * C;
                for (int c = 0; c < C; c++) {
                    o[c] = epb[c] + btmk_dot(epw + (size_t)c * H, hg, H);
                }
                for (int c = 0; c < C; c++) out_bt[c] += g[s] * o[c];
            }
        }
    }
}

// MoE FFN backward for one layer. Serial over tokens: different tokens may
// select the same expert, so weight-gradient accumulation would race under OMP.
// dinp accumulates (+=); weight grads accumulate into the zeroed grads buffers.
void moe_ffn_backward(float* dinp,
                      float* dfcw, float* dfcb, float* dfcprojw, float* dfcprojb,
                      float* drouterw, float* drouterb,
                      float* dfch, float* dfch_gelu,
                      const float* dout,
                      const float* fch, const float* fch_gelu,
                      const float* gates, const float* expert_sel, const float* expert_out,
                      const float* inp,
                      const float* fcw, const float* fcprojw, const float* routerw,
                      int B, int T, int C, int E, int K) {
    int H = MOE_H;
    for (size_t bt = 0; bt < (size_t)B * T; bt++) {
        const float* x = inp + bt * C;
        const float* dout_bt = dout + bt * C;
        float* dx = dinp + bt * C;
        // gate gradients: dgate_s = <dout, expert_out_s>
        float dgate[8], gsum = 0.0f;
        for (int s = 0; s < K; s++) {
            const float* o = expert_out + (bt * K + s) * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc += dout_bt[c] * o[c];
            dgate[s] = acc;
            gsum += gates[bt * K + s] * acc;
        }
        for (int s = 0; s < K; s++) {
            int e = (int)expert_sel[bt * K + s];
            float g = gates[bt * K + s];
            // softmax-over-selected backward -> selected logits, then router
            float dlogit = g * (dgate[s] - gsum);
            drouterb[e] += dlogit;
            float* drw = drouterw + (size_t)e * C;
            const float* rw = routerw + (size_t)e * C;
            for (int c = 0; c < C; c++) {
                drw[c] += dlogit * x[c];
                dx[c] += dlogit * rw[c];
            }
            // expert path, scaled by the gate
            const float* hg = fch_gelu + (bt * K + s) * H;
            float* dhg = dfch_gelu + (bt * K + s) * H;
            const float* epw = fcprojw + (size_t)e * C * H;
            float* depw = dfcprojw + (size_t)e * C * H;
            float* depb = dfcprojb + (size_t)e * C;
            for (int i = 0; i < H; i++) dhg[i] = 0.0f;
            for (int c = 0; c < C; c++) {
                float d = g * dout_bt[c];
                const float* wrow = epw + (size_t)c * H;
                float* dwrow = depw + (size_t)c * H;
                for (int i = 0; i < H; i++) {
                    dhg[i] += wrow[i] * d;
                    dwrow[i] += hg[i] * d;
                }
                depb[c] += d;
            }
            const float* h = fch + (bt * K + s) * H;
            float* dh = dfch + (bt * K + s) * H;
            for (int i = 0; i < H; i++) dh[i] = 0.0f;
            gelu_backward(dh, (float*)h, dhg, H);
            const float* efcw = fcw + (size_t)e * H * C;
            float* defcw = dfcw + (size_t)e * H * C;
            float* defcb = dfcb + (size_t)e * H;
            for (int i = 0; i < H; i++) {
                float d = dh[i];
                if (d == 0.0f) continue;
                const float* wrow = efcw + (size_t)i * C;
                float* dwrow = defcw + (size_t)i * C;
                for (int c = 0; c < C; c++) {
                    dx[c] += wrow[c] * d;
                    dwrow[c] += x[c] * d;
                }
                defcb[i] += d;
            }
        }
    }
}

void gpt2_forward(GPT2 *model, int* inputs, int* targets, size_t B, size_t T) {
    // targets are optional and could be NULL

    // ensure the model was initialized or error out
    if (model->params_memory == NULL) {
        printf("Error: model was not initialized properly.\n");
        exit(1);
    }

    // convenience parameters (size_t to help prevent int overflow)
    size_t V = model->config.vocab_size;
    size_t Vp = model->config.padded_vocab_size;
    size_t L = model->config.num_layers;
    size_t NH = model->config.num_heads;
    size_t C = model->config.channels;

    // validate inputs, all indices must be in the range [0, V)
    for(int i = 0; i < B * T; i++) {
        assert(0 <= inputs[i] && inputs[i] < V);
        if (targets != NULL) {
            assert(0 <= targets[i] && targets[i] < V);
        }
    }

    // allocate space for all the activations if needed (done here, lazily)
    if(model->acts_memory == NULL) {
        // record the current B,T as well
        model->batch_size = B;
        model->seq_len = T;
        // and now allocate the space
        model->act_sizes[0] = B * T * C; // encoded
        model->act_sizes[1] = L * B * T * C; // ln1
        model->act_sizes[2] = L * B * T;  // ln1_mean
        model->act_sizes[3] = L * B * T;  // ln1_rstd
        model->act_sizes[4] = L * B * T * 3*C; // qkv
        model->act_sizes[5] = L * B * T * C;  // atty
        model->act_sizes[6] = L * B * NH * T * T;  // preatt
        model->act_sizes[7] = L * B * NH * T * T;  // att
        model->act_sizes[8] = L * B * T * C; // attproj
        model->act_sizes[9] = L * B * T * C; // residual2
        model->act_sizes[10] = L * B * T * C; // ln2
        model->act_sizes[11] = L * B * T; // ln2_mean
        model->act_sizes[12] = L * B * T; // ln2_rstd
        model->act_sizes[13] = L * B * T * MOE_K * MOE_H; // fch (per selected expert)
        model->act_sizes[14] = L * B * T * MOE_K * MOE_H; // fch_gelu
        model->act_sizes[15] = L * B * T * C; // fcproj
        model->act_sizes[16] = L * B * T * C; // residual3
        model->act_sizes[17] = B * T * C; // lnf
        model->act_sizes[18] = B * T; // lnf_mean
        model->act_sizes[19] = B * T; // lnf_rstd
        model->act_sizes[20] = B * T * Vp; // logits
        model->act_sizes[21] = B * T * Vp; // probs
        model->act_sizes[22] = B * T; // losses
        model->act_sizes[23] = L * B * T * MOE_E; // router_logits
        model->act_sizes[24] = L * B * T * MOE_K; // gates
        model->act_sizes[25] = L * B * T * MOE_K; // expert_sel
        model->act_sizes[26] = L * B * T * MOE_K * C; // expert_out
        size_t num_activations = 0;
        for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
            num_activations += model->act_sizes[i];
        }
        printf("num_activations: %zu\n", num_activations);
        model->num_activations = num_activations;
        model->acts_memory = malloc_and_point_activations(&model->acts, model->act_sizes);
        // also create memory for caching inputs and targets
        model->inputs = (int*)mallocCheck(B * T * sizeof(int));
        model->targets = (int*)mallocCheck(B * T * sizeof(int)); // might be unused if we never have targets but it's small
    } else {
        // validate B,T is consistent with how we've allocated the memory before
        // in principle we could get more clever here in the future, for now this is safest
        if (B != model->batch_size || T != model->seq_len) {
            printf("Model: B=%d T=%d, Desired: B=%d T=%d\n", model->batch_size, model->seq_len, (int)B, (int)T);
            exit(EXIT_FAILURE);
        }
    }

    // cache the inputs/targets
    memcpy(model->inputs, inputs, B * T * sizeof(int));
    if (targets != NULL) {
        memcpy(model->targets, targets, B * T * sizeof(int));
    }

    // forward pass
    ParameterTensors params = model->params; // for brevity
    ActivationTensors acts = model->acts;
    float* residual;
    encoder_forward(acts.encoded, inputs, params.wte, params.wpe, B, T, C); // encoding goes into residual[0]
    for (int l = 0; l < L; l++) {

        residual = l == 0 ? acts.encoded : acts.residual3 + (l-1) * B * T * C;

        // get the pointers of the weights for this layer
        float* l_ln1w = params.ln1w + l * C;
        float* l_ln1b = params.ln1b + l * C;
        float* l_qkvw = params.qkvw + l * 3*C * C;
        float* l_qkvb = params.qkvb + l * 3*C;
        float* l_attprojw = params.attprojw + l * C * C;
        float* l_attprojb = params.attprojb + l * C;
        float* l_ln2w = params.ln2w + l * C;
        float* l_ln2b = params.ln2b + l * C;
        float* l_fcw = params.fcw + (size_t)l * MOE_E * MOE_H * C;     // (E, H, C)
        float* l_fcb = params.fcb + (size_t)l * MOE_E * MOE_H;         // (E, H)
        float* l_fcprojw = params.fcprojw + (size_t)l * MOE_E * C * MOE_H; // (E, C, H)
        float* l_fcprojb = params.fcprojb + (size_t)l * MOE_E * C;     // (E, C)
        float* l_routerw = params.routerw + (size_t)l * MOE_E * C;     // (E, C)
        float* l_routerb = params.routerb + (size_t)l * MOE_E;         // (E)

        // get the pointers of the activations for this layer
        float* l_ln1 = acts.ln1 + l * B * T * C;
        float* l_ln1_mean = acts.ln1_mean + l * B * T;
        float* l_ln1_rstd = acts.ln1_rstd + l * B * T;
        float* l_qkv = acts.qkv + l * B * T * 3*C;
        float* l_atty = acts.atty + l * B * T * C;
        float* l_preatt = acts.preatt + l * B * NH * T * T;
        float* l_att = acts.att + l * B * NH * T * T;
        float* l_attproj = acts.attproj + l * B * T * C;
        float* l_residual2 = acts.residual2 + l * B * T * C;
        float* l_ln2 = acts.ln2 + l * B * T * C;
        float* l_ln2_mean = acts.ln2_mean + l * B * T;
        float* l_ln2_rstd = acts.ln2_rstd + l * B * T;
        float* l_fch = acts.fch + (size_t)l * B * T * MOE_K * MOE_H;
        float* l_fch_gelu = acts.fch_gelu + (size_t)l * B * T * MOE_K * MOE_H;
        float* l_fcproj = acts.fcproj + l * B * T * C;
        float* l_residual3 = acts.residual3 + l * B * T * C;
        float* l_router_logits = acts.router_logits + (size_t)l * B * T * MOE_E;
        float* l_gates = acts.gates + (size_t)l * B * T * MOE_K;
        float* l_expert_sel = acts.expert_sel + (size_t)l * B * T * MOE_K;
        float* l_expert_out = acts.expert_out + (size_t)l * B * T * MOE_K * C;

        // now do the forward pass
        layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, B, T, C);
        matmul_forward_k(l_qkv, l_ln1, l_qkvw, l_qkvb, B, T, C, 3*C);
        attention_forward(l_atty, l_preatt, l_att, l_qkv, B, T, C, NH);
        matmul_forward_k(l_attproj, l_atty, l_attprojw, l_attprojb, B, T, C, C);
        residual_forward(l_residual2, residual, l_attproj, B*T*C);
        layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, B, T, C);
        moe_ffn_forward(l_fcproj, l_fch, l_fch_gelu, l_router_logits, l_gates, l_expert_sel,
                        l_expert_out, l_ln2, l_fcw, l_fcb, l_fcprojw, l_fcprojb,
                        l_routerw, l_routerb, B, T, C, MOE_E, MOE_K);
        residual_forward(l_residual3, l_residual2, l_fcproj, B*T*C);
    }
    residual = acts.residual3 + (L-1) * B * T * C; // last residual is in residual3
    layernorm_forward(acts.lnf, acts.lnf_mean, acts.lnf_rstd, residual, params.lnfw, params.lnfb, B, T, C);
    matmul_forward_k(acts.logits, acts.lnf, params.wte, NULL, B, T, C, Vp);
    softmax_forward(acts.probs, acts.logits, B, T, V, Vp);

    // also forward the cross-entropy loss function if we have the targets
    if (targets != NULL) {
        crossentropy_forward(model->acts.losses, model->acts.probs, targets, B, T, Vp);
        // for convenience also evaluate the mean loss
        float mean_loss = 0.0f;
        for (int i=0; i<B*T; i++) {
	    mean_loss += model->acts.losses[i];
	}
        mean_loss /= B*T;
        model->mean_loss = mean_loss;
    } else {
        // if we don't have targets, we don't have a loss
        model->mean_loss = -1.0f;
    }
}

void gpt2_zero_grad(GPT2 *model) {
    if(model->grads_memory != NULL) { memset(model->grads_memory, 0, model->num_parameters * sizeof(float)); }
    if(model->grads_acts_memory != NULL) { memset(model->grads_acts_memory, 0, model->num_activations * sizeof(float)); }
}

void gpt2_backward(GPT2 *model) {

    // double check we forwarded previously, with targets
    if (model->mean_loss == -1.0f) {
        printf("Error: must forward with targets before backward\n");
        exit(1);
    }

    // lazily allocate the memory for gradients of the weights and activations, if needed
    if (model->grads_memory == NULL) {
        model->grads_memory = malloc_and_point_parameters(&model->grads, model->param_sizes);
        model->grads_acts_memory = malloc_and_point_activations(&model->grads_acts, model->act_sizes);
        gpt2_zero_grad(model);
    }

    // convenience shortcuts (and size_t to help prevent int overflow)
    size_t B = model->batch_size;
    size_t T = model->seq_len;
    size_t V = model->config.vocab_size;
    size_t Vp = model->config.padded_vocab_size;
    size_t L = model->config.num_layers;
    size_t NH = model->config.num_heads;
    size_t C = model->config.channels;

    // backward pass: go in the reverse order of the forward pass, and call backward() functions
    ParameterTensors params = model->params; // for brevity
    ParameterTensors grads = model->grads;
    ActivationTensors acts = model->acts;
    ActivationTensors grads_acts = model->grads_acts;

    // we kick off the chain rule by filling in dlosses with 1.0f/(B*T)
    // technically this is a small, inline backward() pass of calculating
    // total, final loss as the mean over all losses over all (B,T) positions in the batch
    float dloss_mean = 1.0f / (B*T);
    for (int i = 0; i < B*T; i++) { grads_acts.losses[i] = dloss_mean; }

    crossentropy_softmax_backward(grads_acts.logits, grads_acts.losses, acts.probs, model->targets, B, T, V, Vp);
    matmul_backward(grads_acts.lnf, grads.wte, NULL, grads_acts.logits, acts.lnf, params.wte, B, T, C, Vp);
    float* residual = acts.residual3 + (L-1) * B * T * C; // last layer's residual
    float* dresidual = grads_acts.residual3 + (L-1) * B * T * C; // write to last layer's residual
    layernorm_backward(dresidual, grads.lnfw, grads.lnfb, grads_acts.lnf, residual, params.lnfw, acts.lnf_mean, acts.lnf_rstd, B, T, C);

    for (int l = L-1; l >= 0; l--) {

        residual = l == 0 ? acts.encoded : acts.residual3 + (l-1) * B * T * C;
        dresidual = l == 0 ? grads_acts.encoded : grads_acts.residual3 + (l-1) * B * T * C;

        // get the pointers of the weights for this layer
        float* l_ln1w = params.ln1w + l * C;
        float* l_qkvw = params.qkvw + l * 3*C * C;
        float* l_attprojw = params.attprojw + l * C * C;
        float* l_ln2w = params.ln2w + l * C;
        float* l_fcw = params.fcw + (size_t)l * MOE_E * MOE_H * C;
        float* l_fcprojw = params.fcprojw + (size_t)l * MOE_E * C * MOE_H;
        float* l_routerw = params.routerw + (size_t)l * MOE_E * C;
        // get the pointers of the gradients of the weights for this layer
        float* dl_ln1w = grads.ln1w + l * C;
        float* dl_ln1b = grads.ln1b + l * C;
        float* dl_qkvw = grads.qkvw + l * 3*C * C;
        float* dl_qkvb = grads.qkvb + l * 3*C;
        float* dl_attprojw = grads.attprojw + l * C * C;
        float* dl_attprojb = grads.attprojb + l * C;
        float* dl_ln2w = grads.ln2w + l * C;
        float* dl_ln2b = grads.ln2b + l * C;
        float* dl_fcw = grads.fcw + (size_t)l * MOE_E * MOE_H * C;
        float* dl_fcb = grads.fcb + (size_t)l * MOE_E * MOE_H;
        float* dl_fcprojw = grads.fcprojw + (size_t)l * MOE_E * C * MOE_H;
        float* dl_fcprojb = grads.fcprojb + (size_t)l * MOE_E * C;
        float* dl_routerw = grads.routerw + (size_t)l * MOE_E * C;
        float* dl_routerb = grads.routerb + (size_t)l * MOE_E;
        // get the pointers of the activations for this layer
        float* l_ln1 = acts.ln1 + l * B * T * C;
        float* l_ln1_mean = acts.ln1_mean + l * B * T;
        float* l_ln1_rstd = acts.ln1_rstd + l * B * T;
        float* l_qkv = acts.qkv + l * B * T * 3*C;
        float* l_atty = acts.atty + l * B * T * C;
        float* l_att = acts.att + l * B * NH * T * T;
        float* l_residual2 = acts.residual2 + l * B * T * C;
        float* l_ln2 = acts.ln2 + l * B * T * C;
        float* l_ln2_mean = acts.ln2_mean + l * B * T;
        float* l_ln2_rstd = acts.ln2_rstd + l * B * T;
        float* l_fch = acts.fch + (size_t)l * B * T * MOE_K * MOE_H;
        float* l_fch_gelu = acts.fch_gelu + (size_t)l * B * T * MOE_K * MOE_H;
        float* l_gates = acts.gates + (size_t)l * B * T * MOE_K;
        float* l_expert_sel = acts.expert_sel + (size_t)l * B * T * MOE_K;
        float* l_expert_out = acts.expert_out + (size_t)l * B * T * MOE_K * C;
        // get the pointers of the gradients of the activations for this layer
        float* dl_ln1 = grads_acts.ln1 + l * B * T * C;
        float* dl_qkv = grads_acts.qkv + l * B * T * 3*C;
        float* dl_atty = grads_acts.atty + l * B * T * C;
        float* dl_preatt = grads_acts.preatt + l * B * NH * T * T;
        float* dl_att = grads_acts.att + l * B * NH * T * T;
        float* dl_attproj = grads_acts.attproj + l * B * T * C;
        float* dl_residual2 = grads_acts.residual2 + l * B * T * C;
        float* dl_ln2 = grads_acts.ln2 + l * B * T * C;
        float* dl_fch = grads_acts.fch + (size_t)l * B * T * MOE_K * MOE_H;
        float* dl_fch_gelu = grads_acts.fch_gelu + (size_t)l * B * T * MOE_K * MOE_H;
        float* dl_fcproj = grads_acts.fcproj + l * B * T * C;
        float* dl_residual3 = grads_acts.residual3 + l * B * T * C;

        // backprop this layer
        residual_backward(dl_residual2, dl_fcproj, dl_residual3, B*T*C);
        moe_ffn_backward(dl_ln2, dl_fcw, dl_fcb, dl_fcprojw, dl_fcprojb,
                         dl_routerw, dl_routerb, dl_fch, dl_fch_gelu,
                         dl_fcproj, l_fch, l_fch_gelu, l_gates, l_expert_sel, l_expert_out,
                         l_ln2, l_fcw, l_fcprojw, l_routerw, B, T, C, MOE_E, MOE_K);
        layernorm_backward(dl_residual2, dl_ln2w, dl_ln2b, dl_ln2, l_residual2, l_ln2w, l_ln2_mean, l_ln2_rstd, B, T, C);
        residual_backward(dresidual, dl_attproj, dl_residual2, B*T*C);
        matmul_backward(dl_atty, dl_attprojw, dl_attprojb, dl_attproj, l_atty, l_attprojw, B, T, C, C);
        attention_backward(dl_qkv, dl_preatt, dl_att, dl_atty, l_qkv, l_att, B, T, C, NH);
        matmul_backward(dl_ln1, dl_qkvw, dl_qkvb, dl_qkv, l_ln1, l_qkvw, B, T, C, 3*C);
        layernorm_backward(dresidual, dl_ln1w, dl_ln1b, dl_ln1, residual, l_ln1w, l_ln1_mean, l_ln1_rstd, B, T, C);
    }
    encoder_backward(grads.wte, grads.wpe, grads_acts.encoded, model->inputs, B, T, C);
}

void gpt2_update(GPT2 *model, float learning_rate, float beta1, float beta2, float eps, float weight_decay, int t) {
    // reference: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html

    //printf("gpt2_update(): beta1=%.2e, beta2=%.2e, weight_decay=%.2e\n",beta1,beta2,weight_decay);
    
    // lazily allocate the memory for m_memory and v_memory
    if (model->m_memory == NULL) {
        model->m_memory = (float*)calloc(model->num_parameters, sizeof(float));
        model->v_memory = (float*)calloc(model->num_parameters, sizeof(float));
    }

    for (size_t i = 0; i < model->num_parameters; i++) {
	if (!model->params_memory_active[i])
	    continue;
        float param = model->params_memory[i];
        float grad = model->grads_memory[i];

        // update the first moment (momentum)
        float m = beta1 * model->m_memory[i] + (1.0f - beta1) * grad;
        // update the second moment (RMSprop)
        float v = beta2 * model->v_memory[i] + (1.0f - beta2) * grad * grad;
        // bias-correct both moments
        float m_hat = m / (1.0f - powf(beta1, t));
        float v_hat = v / (1.0f - powf(beta2, t));

	//printf("update param %lu (%.2e) with m_hat = %.2e (grad %.2e)\n",i,param,m_hat,grad);

        // update
        model->m_memory[i] = m;
        model->v_memory[i] = v;
        model->params_memory[i] -= learning_rate * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * param);
    }
}

void gpt2_free(GPT2 *model) {
    free(model->params_memory);
    free(model->grads_memory);
    free(model->m_memory);
    free(model->v_memory);
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);
    free(model->active_weights);
    free(model->params_memory_active);
}




// ----------------------------------------------------------------------------
// Trunk miner

// Build the model every attempt starts from: fixed-seed random MoE init
// (consensus; distinct random experts, small random router) + chain records.
void gpt2_build_base_trunk(GPT2 *model, int depth, uchar* cp, size_t cp_bytes) {
    if (depth != TRUNK_LAYERS) {
        fprintf(stderr, "error: asked for depth %d but the trunk is depth %d (C=%d). "
                        "A caller is carrying its own layer count instead of TRUNK_LAYERS "
                        "-- see llmc/btmtrunk_params.h.\n",
                depth, TRUNK_LAYERS, TRUNK_CHANNELS);
        exit(EXIT_FAILURE);
    }
    model->config.num_layers = TRUNK_LAYERS;
    model->config.channels = TRUNK_CHANNELS;
    model->config.num_heads = TRUNK_HEADS;
    model->config.max_seq_len = 1024;
    model->config.vocab_size = TRUNK_VOCAB;
    model->config.padded_vocab_size = TRUNK_VOCAB; // no padding slack; see btmtrunk_params.h

    fill_in_parameter_sizes(model->param_sizes, model->config);
    model->num_parameters = 0;
    size_t num_parameters_bytes = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        model->num_parameters += model->param_sizes[i];
        num_parameters_bytes += model->param_sizes[i] * sizeof(float);
    }
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);
    model->acts_memory = NULL;
    model->grads_memory = NULL;
    model->m_memory = NULL;
    model->v_memory = NULL;
    model->grads_acts_memory = NULL;
    model->inputs = NULL;
    model->targets = NULL;
    model->batch_size = 0;
    model->seq_len = 0;
    model->mean_loss = -1.0f;
    model->active_weights = NULL;
    model->n_active_weights = 0;
    model->params_memory_active = NULL;

    size_t moe_offsets[BTMMOE_NUM_TENSORS];
    btmmoe_tensor_offsets(model->param_sizes, moe_offsets);

    // node-side weight-state cache (llmc/btmcache.h; NOT consensus): if the
    // cached tip matches a record head in the chain, resume from there instead
    // of re-deriving init + full replay.
    const char* cache_path = "btm-trunk-state.bin";
    unsigned char cache_tip[32];
    size_t start_off = 0;
    int need_init = 1;
    if (btmcache_load(cache_path, cache_tip, model->params_memory, model->num_parameters) == 0) {
        unsigned char gen[32];
        btmcache_genesis_tip(gen);
        if (memcmp(cache_tip, gen, 32) == 0) {
            need_init = 0; // cached bare init; all records still to apply
        } else {
            size_t off = 0;
            while (off < cp_bytes) {
                size_t rsz = btmmoe_record_size_h(cp + off, cp_bytes - off, TRUNK_CHANNELS, MOE_H, MOE_E, TRUNK_VOCAB);
                if (rsz == 0) break;
                if (memcmp(cp + off, cache_tip, 32) == 0) { need_init = 0; start_off = off + rsz; break; }
                off += rsz;
            }
        }
    }
    if (need_init) {
        printf("state cache miss: full rebuild\n");
        memset(model->params_memory, 0, num_parameters_bytes);
        btmmoe_init_base_params_cb(model->params_memory, model->param_sizes, moe_offsets,
                                TRUNK_LAYERS, TRUNK_CHANNELS, model->config.vocab_size, MOE_E, MOE_H, BTM2_BASE_SEED);
        start_off = 0;
    } else {
        printf("state cache hit (resuming at chain offset %zu)\n", start_off);
    }

    int applied_any = 0;
    unsigned char newtip[32];
    btmcache_genesis_tip(newtip);
    size_t off = start_off;
    size_t last_head_off = (size_t)-1;
    {
        size_t o2 = 0; // tip must reflect the FULL chain end, walk for the last head
        while (o2 < cp_bytes) {
            size_t rsz = btmmoe_record_size_h(cp + o2, cp_bytes - o2, TRUNK_CHANNELS, MOE_H, MOE_E, TRUNK_VOCAB);
            if (rsz == 0) break;
            last_head_off = o2;
            o2 += rsz;
        }
    }
    while (off < cp_bytes) {
        size_t rsz = btmmoe_record_size_h(cp + off, cp_bytes - off, TRUNK_CHANNELS, MOE_H, MOE_E, TRUNK_VOCAB);
        if (rsz == 0) { fprintf(stderr, "malformed trunk chain record at offset %zu\n", off); exit(EXIT_FAILURE); }
        if (btmmoe_apply_record_h(model->params_memory, cp + off, rsz,
                                  TRUNK_LAYERS, TRUNK_CHANNELS, MOE_E, MOE_H, TRUNK_VOCAB,
                                  model->param_sizes, moe_offsets) != 0) {
            fprintf(stderr, "failed to apply trunk chain record at offset %zu\n", off); exit(EXIT_FAILURE);
        }
        applied_any = 1;
        off += rsz;
    }
    if (need_init || applied_any) {
        if (last_head_off != (size_t)-1) memcpy(newtip, cp + last_head_off, 32);
        if (btmcache_save(cache_path, newtip, model->params_memory, model->num_parameters) != 0) {
            printf("warning: could not write state cache\n");
        }
    }
}

#define TRUNK_EXPERTS_PER_BLOCK 3 // experts per layer whose factors a block commits

//! Load LoRA factors produced by an external trainer (dev/btm_train_torch.py).
//!
//! WHY THIS HOOK EXISTS. This file's training loop is plain C with OpenMP, and measured on
//! a 2013 Xeon a record needs ~14 hours of it to clear the gate -- against a 16-minute
//! slot. The same work is 1..7 minutes at 10 TFLOP/s, so the trainer has to be able to
//! live on a GPU. Porting the MoE forward/backward to CUDA or HIP is not necessary to get
//! there: a record carries int8 LoRA FACTORS, not a computation trace, so training
//! determinism is irrelevant -- the quantization washes it out and the verifier applies
//! fixed integers in f32. Any framework, any precision, any hardware.
//!
//! So the split is: the external trainer produces f32 factors, and everything that is
//! CONSENSUS FORMAT stays here -- quantization, entry framing, the corpus proof, the
//! chained head. There is exactly one implementation of each and this keeps it that way.
//!
//! The file carries the EXPERT SELECTION as well as the factors, because which experts a
//! record commits is the miner's free choice (the record commits values, not the
//! selection procedure), so the choice has to travel from whoever made it. The caller
//! derives `sub` from it, rebuilds its own canonical entry list, and then calls
//! btm_factors_check to assert the two agree on every dimension -- a disagreement between
//! the trainer and this file must be a loud error, never a silently mis-shaped record.
//!
//!   magic "BTMF" | version u32 | L u32 | n_mat u32 | r u32
//!   n_mat x { type u8, layer u8, expert i16, out u32, in u32, rank u32 }
//!   f32 A concatenated in entry order, then f32 B
//!
//! VERSION 2 ADDED THE PER-ENTRY RANK. Version 1 carried one rank for the whole file and
//! this miner required it to equal BTM2_RANK, which made a mixed-rank record impossible
//! to assemble even though the verifier has always permitted one -- every apply site
//! reads `int r = e[3]` from the entry itself and enforces no uniform rank.
//!
//! The reason to permit it: wte gets the LEAST relative freedom of any matrix in the
//! record (68,608 LoRA parameters against 12.58M weights, 0.545%, versus 1.042% for
//! attprojw and 2.60% per committed expert) while supplying about two thirds of a
//! record's gain. Measured on tip d789550e at 8000 steps, seed 1: +0.005162 held-out with
//! wte frozen, +0.015655 at the uniform rank 4, and +0.037762 with wte alone at rank 16.
//! That is 2.41x the gain for 1.48x the bytes, so a uniform rank was starving the one
//! entry that works.
//!
//! The header's r is now only the file's representative rank, kept for the printout and
//! no longer checked against BTM2_RANK. The per-entry rank is authoritative, and the
//! record writer ADOPTS it rather than imposing its own: the trainer owns the allocation.
#define BTM_FACTOR_MAGIC 0x464d5442u  /* "BTMF" little-endian */
#define BTM_FACTOR_VERSION 2u

typedef struct {
    uint32_t n_mat, r;
    int* type; int* layer; int* expert; uint32_t* out; uint32_t* in_;
    uint32_t* rank;        /* per entry; the record's e[3] is one byte, so 1..255 */
    size_t nA, nB;
    long a_off;            /* file offset where the A block begins */
} btm_factors;

static int btm_factors_open(const char* path, int L, btm_factors* fx) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("BTM_FACTORS: cannot open %s\n", path); return -1; }
    uint32_t magic = 0, ver = 0, fl = 0, nm = 0, r = 0;
    if (fread(&magic, 4, 1, f) != 1 || magic != BTM_FACTOR_MAGIC) {
        printf("BTM_FACTORS: %s is not a factor file\n", path); fclose(f); return -1;
    }
    if (fread(&ver, 4, 1, f) != 1 || ver != BTM_FACTOR_VERSION) {
        printf("BTM_FACTORS: version %u, expected %u\n", ver, BTM_FACTOR_VERSION);
        fclose(f); return -1;
    }
    if (fread(&fl, 4, 1, f) != 1 || fread(&nm, 4, 1, f) != 1 || fread(&r, 4, 1, f) != 1) {
        printf("BTM_FACTORS: truncated header\n"); fclose(f); return -1;
    }
    if ((int)fl != L) {
        printf("BTM_FACTORS: trained for %u layers, this build is %d\n", fl, L);
        fclose(f); return -1;
    }
    fx->n_mat = nm; fx->r = r;
    fx->type   = (int*)mallocCheck(nm * sizeof(int));
    fx->layer  = (int*)mallocCheck(nm * sizeof(int));
    fx->expert = (int*)mallocCheck(nm * sizeof(int));
    fx->out    = (uint32_t*)mallocCheck(nm * sizeof(uint32_t));
    fx->in_    = (uint32_t*)mallocCheck(nm * sizeof(uint32_t));
    fx->rank   = (uint32_t*)mallocCheck(nm * sizeof(uint32_t));
    fx->nA = fx->nB = 0;
    for (uint32_t i = 0; i < nm; i++) {
        uint8_t t = 0, l = 0; int16_t e = 0; uint32_t o = 0, in = 0, er = 0;
        if (fread(&t,1,1,f)!=1 || fread(&l,1,1,f)!=1 || fread(&e,2,1,f)!=1
            || fread(&o,4,1,f)!=1 || fread(&in,4,1,f)!=1 || fread(&er,4,1,f)!=1) {
            printf("BTM_FACTORS: truncated entry table at %u\n", i); fclose(f); return -1;
        }
        // The record stores an entry's rank in ONE byte (e[3]), so anything outside
        // 1..255 cannot be expressed however well it trained. Caught here rather than
        // silently truncated into a record that applies a different delta than the
        // trainer measured.
        if (er < 1 || er > 255) {
            printf("BTM_FACTORS: entry %u has rank %u, must be 1..255 (the record "
                   "carries it in one byte)\n", i, er);
            fclose(f); return -1;
        }
        fx->type[i]=t; fx->layer[i]=l; fx->expert[i]=e; fx->out[i]=o; fx->in_[i]=in;
        fx->rank[i]=er;
        fx->nA += (size_t)o * er; fx->nB += (size_t)er * in;
    }
    fx->a_off = ftell(f);
    fclose(f);
    return 0;
}

//! Assert the caller's canonical entry list is the one the factors were trained for.
static int btm_factors_check(const btm_factors* fx, int n_mat, const int* mtype,
                             const int* mlayer, const int* mexpert,
                             const int* mout, const int* min_) {
    if ((int)fx->n_mat != n_mat) {
        printf("BTM_FACTORS: %u entries, this geometry needs %d\n", fx->n_mat, n_mat);
        return -1;
    }
    for (int i = 0; i < n_mat; i++) {
        if (fx->type[i] != mtype[i] || fx->layer[i] != mlayer[i]
            || fx->expert[i] != mexpert[i]
            || (int)fx->out[i] != mout[i] || (int)fx->in_[i] != min_[i]) {
            printf("BTM_FACTORS: entry %d disagrees -- file (t=%d l=%d e=%d %ux%u) vs "
                   "this build (t=%d l=%d e=%d %dx%d)\n", i,
                   fx->type[i], fx->layer[i], fx->expert[i], fx->out[i], fx->in_[i],
                   mtype[i], mlayer[i], mexpert[i], mout[i], min_[i]);
            return -1;
        }
    }
    return 0;
}

static int btm_factors_read(const char* path, const btm_factors* fx,
                           float* fA, size_t nA, float* fB, size_t nB) {
    if (fx->nA != nA || fx->nB != nB) {
        printf("BTM_FACTORS: %zu A + %zu B floats, this build wants %zu + %zu\n",
               fx->nA, fx->nB, nA, nB);
        return -1;
    }
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    int ok = fseek(f, fx->a_off, SEEK_SET) == 0
             && fread(fA, sizeof(float), nA, f) == nA
             && fread(fB, sizeof(float), nB, f) == nB;
    if (ok) { /* nothing may follow the B block */
        char extra; ok = fread(&extra, 1, 1, f) == 0;
        if (!ok) printf("BTM_FACTORS: trailing bytes after the factor blocks\n");
    } else {
        printf("BTM_FACTORS: short read of the factor blocks\n");
    }
    fclose(f);
    return ok ? 0 : -1;
}

static void btm_factors_free(btm_factors* fx) {
    free(fx->type); free(fx->layer); free(fx->expert); free(fx->out); free(fx->in_);
    free(fx->rank);
}

// One trunk mining attempt. LoRA factors on: attention (qkvw, attprojw), the
// router matrix, and a rotating subset of TRUNK_EXPERTS_PER_BLOCK experts per
// layer chosen by the attempt seed (miner's free choice -- the record commits
// values, not the selection procedure). Val batch = 64 tokens (B=1, T=64).
//! Mean loss over the BTM_GATE_K scored windows, summed in ordinal order and
//! divided by k -- the same sequence of single-rounded f32 operations as the verifier's
//! btmv_score, so the miner's advisory numbers are comparable to the ones that decide it.
static float btmm_mean_loss(GPT2* model,
                            int vin[BTM_GATE_K][BTM_CORPUS_SCORE_T],
                            int vtar[BTM_GATE_K][BTM_CORPUS_SCORE_T]) {
    float acc = 0.0f;
    for (int w = 0; w < BTM_GATE_K; w++) {
        gpt2_forward(model, vin[w], vtar[w], 1, BTM_CORPUS_SCORE_T);
        acc += model->mean_loss;
    }
    return acc / (float)BTM_GATE_K;
}

int gpt2_train_trunk(float* ploss, uchar** p_record, size_t* p_record_bytes,
                     uchar* block_hash, uchar* cp, size_t cp_bytes,
                     int depth, unsigned int attempt_seed) {

    GPT2 model;
    gpt2_build_base_trunk(&model, depth, cp, cp_bytes);
    int L = model.config.num_layers;
    int C = model.config.channels;
    size_t moe_offsets[BTMMOE_NUM_TENSORS];
    btmmoe_tensor_offsets(model.param_sizes, moe_offsets);

    // An external trainer (dev/btm_train_torch.py) supplies both the factors and the
    // expert selection they were trained for; see btm_factors_open. Opened here because
    // `sub` has to come from the file before the entry list is built from it.
    const char* factors_path = getenv("BTM_FACTORS");
    btm_factors fx;
    memset(&fx, 0, sizeof(fx));
    int have_factors = 0;
    if (factors_path) {
        if (btm_factors_open(factors_path, L, &fx) != 0) exit(EXIT_FAILURE);
        have_factors = 1;
        printf("BTM_FACTORS=%s: %u entries, rank %u, %zu A + %zu B floats\n",
               factors_path, fx.n_mat, fx.r, fx.nA, fx.nB);
    }

    // rotating expert coverage: pick distinct experts per layer from the attempt seed
    int sub[12][TRUNK_EXPERTS_PER_BLOCK];
    if (have_factors) {
        // Read the selection out of the file: the type-10 entries name the committed
        // experts, in the canonical per-layer order. Validated against the rebuilt entry
        // list below, so a malformed table cannot slip past as a plausible selection.
        int seen[12];
        for (int l = 0; l < L; l++) seen[l] = 0;
        for (uint32_t i = 0; i < fx.n_mat; i++) {
            if (fx.type[i] != 10) continue;
            int l = fx.layer[i];
            if (l < 0 || l >= L || seen[l] >= TRUNK_EXPERTS_PER_BLOCK
                || fx.expert[i] < 0 || fx.expert[i] >= MOE_E) {
                printf("BTM_FACTORS: entry %u has an out-of-range layer/expert\n", i);
                exit(EXIT_FAILURE);
            }
            sub[l][seen[l]++] = fx.expert[i];
        }
        for (int l = 0; l < L; l++) {
            if (seen[l] != TRUNK_EXPERTS_PER_BLOCK) {
                printf("BTM_FACTORS: layer %d names %d experts, expected %d\n",
                       l, seen[l], TRUNK_EXPERTS_PER_BLOCK);
                exit(EXIT_FAILURE);
            }
        }
    } else {
    mt19937_state srng;
    manual_seed(&srng, attempt_seed ^ 0x9E3779B9u);
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < TRUNK_EXPERTS_PER_BLOCK; i++) {
            int again = 1;
            while (again) {
                int cand = (int)(randfloat32(&srng) * MOE_E);
                if (cand >= MOE_E) cand = MOE_E - 1;
                again = 0;
                for (int j = 0; j < i; j++) if (sub[l][j] == cand) { again = 1; break; }
                if (!again) sub[l][i] = cand;
            }
        }
    }
    }

    // CANONICAL ENTRY ORDER: wte(0) once, then per layer qkvw(4), attprojw(6),
    // routerw(16), then the chosen experts in ascending slot order: (10, 12) per expert.
    //
    // wte comes FIRST and is the only entry with no layer dimension. It is also the only
    // one that can change what a token looks like at the OUTPUT -- wte is weight-tied as
    // the lm_head -- and the chain ran without it long enough to measure what that costs:
    // the state asymptoted just above the corpus's unigram entropy (7.50 nats, state
    // 7.79) with improvement per record decaying as e^(-4.13 dL) toward that floor,
    // because no parameter anywhere encoded how often a token occurs. See
    // btmmoe_lora_dims_r for the full argument. Adding it is backward compatible: the
    // verifier applies whatever entries a record carries and enforces no canonical list,
    // so records written before this still parse and score unchanged.
    int n_mat = 1 + L * (3 + 2 * TRUNK_EXPERTS_PER_BLOCK);
    // Per-entry rank; see btm_factors_open for why it is not one number. The TRAINER owns
    // the allocation, so when factors come from a file this adopts the file's rank per
    // entry, and the built-in training loop below runs at the uniform BTM2_RANK.
    //
    // The entry list is rebuilt here in canonical order and the file's table is in the
    // same order, so index i lines up. That alignment is not assumed on trust:
    // btm_factors_check validates every type, layer, expert and dimension against this
    // list, and btm_factors_read validates the total A and B float counts, so a table in
    // a different order fails there rather than quietly mis-sizing a record.
    int* mrank = (int*)mallocCheck(n_mat * sizeof(int));
    for (int i = 0; i < n_mat; i++)
        mrank[i] = (have_factors && i < (int)fx.n_mat) ? (int)fx.rank[i] : BTM2_RANK;
    int* mtype = (int*)mallocCheck(n_mat * sizeof(int));
    int* mlayer = (int*)mallocCheck(n_mat * sizeof(int));
    int* mexpert = (int*)mallocCheck(n_mat * sizeof(int));
    int* mout = (int*)mallocCheck(n_mat * sizeof(int));
    int* min_ = (int*)mallocCheck(n_mat * sizeof(int));
    size_t* woff = (size_t*)mallocCheck(n_mat * sizeof(size_t));
    size_t* aoff = (size_t*)mallocCheck(n_mat * sizeof(size_t));
    size_t* boff = (size_t*)mallocCheck(n_mat * sizeof(size_t));
    size_t* foff = (size_t*)mallocCheck(n_mat * sizeof(size_t));
    size_t nA = 0, nB = 0, nW = 0;
    int im = 0;
    {   // wte (type 0): no layer, so no layer term in the offset. A is (V, r), which is
        // r features with a free coefficient per token -- the shape unigram structure
        // needs. 68,608 floats at r=4, i.e. ~19% on a 358 KB record.
        int out, in;
        btmmoe_lora_dims_r(0, C, MOE_E, TRUNK_VOCAB, &out, &in);
        mtype[im] = 0; mlayer[im] = 0; mexpert[im] = -1; mout[im] = out; min_[im] = in;
        woff[im] = moe_offsets[0];
        aoff[im] = nA; boff[im] = nB; foff[im] = nW;
        nA += (size_t)out * mrank[im]; nB += (size_t)mrank[im] * in; nW += (size_t)out * in;
        im++;
    }
    for (int l = 0; l < L; l++) {
        const int dense_types[3] = {4, 6, 16};
        for (int di = 0; di < 3; di++) {
            int type = dense_types[di];
            int out, in;
            btmmoe_lora_dims_r(type, C, MOE_E, TRUNK_VOCAB, &out, &in);
            mtype[im] = type; mlayer[im] = l; mexpert[im] = -1; mout[im] = out; min_[im] = in;
            woff[im] = moe_offsets[type] + (size_t)l * (model.param_sizes[type] / L);
            aoff[im] = nA; boff[im] = nB; foff[im] = nW;
            nA += (size_t)out * mrank[im]; nB += (size_t)mrank[im] * in; nW += (size_t)out * in;
            im++;
        }
        for (int i = 0; i < TRUNK_EXPERTS_PER_BLOCK; i++) {
            int e = sub[l][i];
            for (int ti = 0; ti < 2; ti++) {
                int type = ti == 0 ? 10 : 12;
                int out, in;
                btmmoe_expert_dims_h(type, C, MOE_H, &out, &in);
                mtype[im] = type; mlayer[im] = l; mexpert[im] = e; mout[im] = out; min_[im] = in;
                woff[im] = btmmoe_expert_matrix_offset_h(type, l, e, C, MOE_H, MOE_E, moe_offsets);
                aoff[im] = nA; boff[im] = nB; foff[im] = nW;
                nA += (size_t)out * mrank[im]; nB += (size_t)mrank[im] * in; nW += (size_t)out * in;
                im++;
            }
        }
    }

    float* fA = (float*)mallocCheck(nA * sizeof(float));
    float* fB = (float*)mallocCheck(nB * sizeof(float));
    if (have_factors) {
        // The check that makes this hook safe: the entry list rebuilt above from the
        // file's own selection must agree with the file's table on every type, layer,
        // expert and dimension. Anything else is a trainer that disagrees with this
        // build about the geometry, and a mis-shaped record is worse than no record.
        if (btm_factors_check(&fx, n_mat, mtype, mlayer, mexpert, mout, min_) != 0)
            exit(EXIT_FAILURE);
        if (btm_factors_read(factors_path, &fx, fA, nA, fB, nB) != 0) exit(EXIT_FAILURE);
        btm_factors_free(&fx);
        printf("BTM_FACTORS: loaded; skipping the built-in training loop\n");
    } else {
    mt19937_state arng;
    manual_seed(&arng, attempt_seed);
    normal_(fA, (unsigned int)nA, 0.0f, 0.02f, &arng);
    memset(fB, 0, nB * sizeof(float));
    }
    float* dA = (float*)mallocCheck(nA * sizeof(float));
    float* dB = (float*)mallocCheck(nB * sizeof(float));
    size_t nF = nA + nB;
    float* fm = (float*)calloc(nF, sizeof(float));
    float* fv = (float*)calloc(nF, sizeof(float));
    float* wfrozen = (float*)mallocCheck(nW * sizeof(float));
    for (int i = 0; i < n_mat; i++) {
        memcpy(wfrozen + foff[i], model.params_memory + woff[i],
               (size_t)mout[i] * min_[i] * sizeof(float));
    }

    // The committed corpus, as a glob over its shards in sorted order -- the same string
    // serves the DataLoader (which globs too) and btmcb_corpus_open. It must be the corpus
    // llmc/btmcorpus_params.h was generated from; btmcb_corpus_open checks the leaf count
    // against BTM_CORPUS_N_LEAVES and refuses to mine against anything else.
    const char* train_tokens = getenv("BTM_CORPUS");
    if (!train_tokens) train_tokens = "dev/data/edu_fineweb10B_16k/edu_fineweb16k_*.bin";
    // Training shape: MINER-SIDE ONLY, and overridable so it can be swept.
    //
    // Nothing in the record format depends on these. The entry list is
    // L*(3 + 2*TRUNK_EXPERTS_PER_BLOCK) deltas whose dimensions come from C, E and H, so
    // two miners using different B, T or n_steps emit byte-compatible records. What makes
    // that worth exploiting: a verifier's cost is FIXED at one model build plus two
    // forwards at B=1, T=BTM_CORPUS_SCORE_T, whatever the miner did. So scaling miner
    // work costs the network nothing, and the verifier's 1.984 GiB linear-memory cap
    // constrains only its own scoring pass -- never this, which is a native binary.
    //
    // That is the right shape for proof-of-work: the cost falls on the producer, and a
    // record is judged on the improvement it demonstrates rather than on effort claimed.
    int B = 4, T = 64, n_steps = 30;
    { const char* s = getenv("BTM_TRAIN_B");     if (s && atoi(s) > 0) B = atoi(s); }
    { const char* s = getenv("BTM_TRAIN_T");     if (s && atoi(s) > 0) T = atoi(s); }
    { const char* s = getenv("BTM_TRAIN_STEPS"); if (s && atoi(s) > 0) n_steps = atoi(s); }
    if (T > 1024) { printf("error: T=%d exceeds the model's max_seq_len of 1024\n", T); exit(1); }
    if (have_factors) {
        printf("train shape: not used (factors supplied externally)\n");
    } else {
        printf("train shape: B=%d T=%d steps=%d -> %lld tokens per record\n",
               B, T, n_steps, (long long)n_steps * B * T);
    }

    // Only the TRAIN loader. The scored window comes from the corpus proof, not a
    // dataloader batch, so the old val_loader was dead weight -- and dataloader_init
    // validates every shard by opening it, which is 108 opens to build something unused.
    DataLoader train_loader;
    dataloader_init(&train_loader, train_tokens, B, T, 0, 1, 1);

    // Seed the TRAIN loader from the chain, not from the attempt.
    //
    // dataloader_init seeds shuffle_rng with the constant `42 + process_rank`
    // (llmc/dataloader.h), so without this every record trains on the same permutation
    // and therefore the same first B*T*n_steps tokens -- the chain re-fits one fixed
    // slice forever and the corpus size is irrelevant, however large it is.
    //
    // Derived from block_hash rather than attempt_seed deliberately: every miner at a
    // given height then trains on the SAME tokens, so attempts compete on the quality of
    // the delta instead of on a lucky draw, and best-of-n stops selecting partly for
    // which slice an attempt happened to get. It also makes the slice a function of the
    // chain, which is the same property the val batch already has.
    {
        // Genesis only -- the very first record of a chain has no predecessor to key on.
        // BTM2_BASE_SEED is reused rather than inventing a constant: it is already this
        // chain's genesis seed (the fixed-seed base init), so the first record's data
        // slice and the weights it trains against come from the same place.
        unsigned int data_seed = BTM2_BASE_SEED;
        if (block_hash) memcpy(&data_seed, block_hash, 4);
        manual_seed(&(train_loader.shuffle_rng), data_seed);
        dataloader_reset(&train_loader); // re-permute with the seed just set
        printf("train data slice seeded from the chain (seed %u)\n", data_seed);
    }

    // Learning rate: miner-side like B/T/n_steps, and the one worth sweeping.
    //
    // Adam normalises gradient magnitude, so a step moves a parameter by roughly lr
    // whatever the batch size. fB starts at zero, so after n_steps updates
    // |B| ~ n_steps*lr and |dW| ~ |A|*|B|*sqrt(r) ~ 0.02 * n_steps*lr * 2. Measured at
    // matched token budget: n_steps*lr of 0.03 gave +0.019 and 0.48 gave +0.156, while a
    // 16x larger batch at fixed n_steps moved +0.009 to +0.019 -- inside the noise. So
    // the delta's MAGNITUDE is what buys improvement, n_steps and lr set it jointly, and
    // tokens barely enter. If that holds, lr buys in 3 minutes what n_steps buys in 45.
    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    { const char* s = getenv("BTM_TRAIN_LR"); if (s && atof(s) > 0.0) lr = (float)atof(s); }
    if (!have_factors) printf("train lr=%g (n_steps*lr = %g)\n",
                               (double)lr, (double)n_steps * lr);
    for (int step = 0; step < (have_factors ? 0 : n_steps); step++) {
        for (int i = 0; i < n_mat; i++) {
            int out = mout[i], in = min_[i], r = mrank[i];
            float* W = model.params_memory + woff[i];
            memcpy(W, wfrozen + foff[i], (size_t)out * in * sizeof(float));
            const float* A = fA + aoff[i];
            const float* Bm = fB + boff[i];
            for (int oc = 0; oc < out; oc++) {
                for (int j = 0; j < r; j++) {
                    float a = A[(size_t)oc * r + j];
                    if (a == 0.0f) continue;
                    const float* Brow = Bm + (size_t)j * in;
                    float* Wrow = W + (size_t)oc * in;
                    for (int ic = 0; ic < in; ic++) Wrow[ic] += a * Brow[ic];
                }
            }
        }
        dataloader_next_batch(&train_loader);
        gpt2_forward(&model, train_loader.inputs, train_loader.targets, B, T);
        gpt2_zero_grad(&model);
        gpt2_backward(&model);
        for (int i = 0; i < n_mat; i++) {
            int out = mout[i], in = min_[i], r = mrank[i];
            const float* dW = model.grads_memory + woff[i];
            const float* A = fA + aoff[i];
            const float* Bm = fB + boff[i];
            float* dAi = dA + aoff[i];
            float* dBi = dB + boff[i];
            for (int oc = 0; oc < out; oc++) {
                const float* dWrow = dW + (size_t)oc * in;
                for (int j = 0; j < r; j++) {
                    const float* Brow = Bm + (size_t)j * in;
                    float acc = 0.0f;
                    for (int ic = 0; ic < in; ic++) acc += dWrow[ic] * Brow[ic];
                    dAi[(size_t)oc * r + j] = acc;
                }
            }
            for (int j = 0; j < r; j++) {
                float* dBrow = dBi + (size_t)j * in;
                for (int ic = 0; ic < in; ic++) dBrow[ic] = 0.0f;
                for (int oc = 0; oc < out; oc++) {
                    float a = A[(size_t)oc * r + j];
                    if (a == 0.0f) continue;
                    const float* dWrow = dW + (size_t)oc * in;
                    for (int ic = 0; ic < in; ic++) dBrow[ic] += a * dWrow[ic];
                }
            }
        }
        float t_ = (float)(step + 1);
        float bc1 = 1.0f - powf(beta1, t_);
        float bc2 = 1.0f - powf(beta2, t_);
        for (size_t i = 0; i < nF; i++) {
            float g = (i < nA) ? dA[i] : dB[i - nA];
            float* p = (i < nA) ? (fA + i) : (fB + (i - nA));
            fm[i] = beta1 * fm[i] + (1.0f - beta1) * g;
            fv[i] = beta2 * fv[i] + (1.0f - beta2) * g * g;
            *p -= lr * (fm[i] / bc1) / (sqrtf(fv[i] / bc2) + eps);
        }
        printf("attempt seed %u step %d: train loss %f\n", attempt_seed, step, model.mean_loss);
    }

    // commit: quantize factors, rematerialize the quantized deltas, build record
    size_t delta_bytes = 0;
    for (int i = 0; i < n_mat; i++) {
        size_t hdr = mexpert[i] < 0 ? 8 : 12;
        delta_bytes += hdr + (size_t)mout[i] * mrank[i] + (size_t)mrank[i] * min_[i];
    }
    // The corpus proof rides LAST, after every delta entry: the window index is derived
    // from a prefix of this very buffer that ends where the proof begins, which is what
    // keeps the index from depending on itself (llmc/btmcorpus.h).
    //
    // The buffer is sized for the DEEPEST possible path, but a record's actual proof can
    // be shorter: a leaf whose ancestor is the promoted last node of an odd level skips
    // that level's sibling. That is not an edge case -- for 167,205,693 leaves the width
    // is odd at level 25, whose promoted node covers leaves [134217728, n), i.e. 19.7% of
    // the corpus. So rec_bytes is PROVISIONAL here and is trimmed to the real length once
    // the proof is written; the chained hash must cover exactly the published bytes and
    // not a tail of uninitialised heap, which a verifier would never read back because it
    // derives the entry size from the declared depth byte.
    const int proof_depth_max = btmc_depth(BTM_CORPUS_N_LEAVES);
    const size_t proof_bytes_max = (size_t)BTM2_PROOF_FIXED_BYTES + (size_t)proof_depth_max * 32;
    // BTM_GATE_K proofs now, not one: the gate averages k windows, so the record
    // carries a proof per window. ~1 KB each against a ~427 KB record.
    size_t rec_bytes = BTM2_HEADER_BYTES + delta_bytes
                     + (size_t)BTM_GATE_K * proof_bytes_max;
    uchar* rec = (uchar*)mallocCheck(rec_bytes);
    // prev_head. An explicit block_hash wins (the dev path, for reproducing a specific
    // record); otherwise the chain's FIRST record chains from BTM_GENESIS_STATE_ID.
    //
    // It used to be a 0xff sentinel, which is now wrong rather than merely arbitrary. On
    // chain the first record's prev_head is whatever btmv_prev_head reads out of the
    // newest slot block carrying a solution -- and that block is the genesis state
    // commitment, whose solution IS the 32-byte state id. A record built over the old
    // sentinel hashes to a different chaining preimage, so btmc_leaf_index picks a
    // different scoring window and the verifier rejects it outright. Silent and total:
    // the record looks well-formed and simply never validates.
    if (block_hash) memcpy(rec, block_hash, 32);
    else memcpy(rec, BTM_GENESIS_STATE_ID, 32);
    uint16_t n_entries = (uint16_t)(n_mat + BTM_GATE_K);  // + one proof per window
    memcpy(rec + 32, &n_entries, 2);
    uchar* e = rec + BTM2_HEADER_BYTES;
    // Where each entry landed, so the diagnostic below can re-apply the quantized delta
    // from the record's own bytes rather than re-deriving it.
    uchar** rec_entry = (uchar**)mallocCheck((size_t)n_mat * sizeof(uchar*));
    for (int i = 0; i < n_mat; i++) {
        rec_entry[i] = e;
        int out = mout[i], in = min_[i], r = mrank[i];
        uint16_t tensor_id = (uint16_t)((mlayer[i] << 8) | mtype[i]);
        memcpy(e, &tensor_id, 2);
        e[3] = (uchar)r;
        uint16_t sA, sB;
        int8_t* qA;
        if (mexpert[i] < 0) {
            e[2] = BTM2_DELTA_LORA_INT8;
            qA = (int8_t*)(e + 8);
        } else {
            e[2] = BTM2_DELTA_LORA_EXPERT;
            uint16_t eid = (uint16_t)mexpert[i], zero = 0;
            memcpy(e + 4, &eid, 2);
            memcpy(e + 6, &zero, 2);
            qA = (int8_t*)(e + 12);
        }
        int8_t* qB = qA + (size_t)out * r;
        btm2_quantize(fA + aoff[i], (size_t)out * r, qA, &sA);
        btm2_quantize(fB + boff[i], (size_t)r * in, qB, &sB);
        if (mexpert[i] < 0) {
            memcpy(e + 4, &sA, 2);
            memcpy(e + 6, &sB, 2);
        } else {
            memcpy(e + 8, &sA, 2);
            memcpy(e + 10, &sB, 2);
        }
        float* W = model.params_memory + woff[i];
        memcpy(W, wfrozen + foff[i], (size_t)out * in * sizeof(float));
        btm2_apply_lora_int8(W, out, in, r, qA, qB, sA, sB);
        e += (mexpert[i] < 0 ? 8 : 12) + (size_t)out * r + (size_t)r * in;
    }

    // --- corpus proofs, one per scored window -------------------------------------
    //
    // THE WINDOWS COME FROM THE BEACON, not from the record's own bytes. The superseded
    // rule hashed the chaining preimage up to here, which the miner controls: perturb one
    // quantized factor, recompute, re-score, keep whatever window flatters the record.
    // Now the index is SHA256d(delta_hash || beacon || ordinal), where delta_hash is what
    // was committed on chain BEFORE the beacon existed, so there is nothing to re-roll
    // (llmc/btmcorpus.h, llmc/btmchain.h).
    const size_t prefix_len = BTM2_HEADER_BYTES + delta_bytes;
    uchar delta_hash[32], beacon[32];
    btmc_delta_hash(rec + BTM2_HEADER_BYTES, delta_bytes, delta_hash);
    btmc_dev_beacon(beacon);
    printf("commitment: delta hash ");
    for (int i = 0; i < 32; i++) printf("%02x", delta_hash[i]);
    printf("\n            beacon     ");
    for (int i = 0; i < 32; i++) printf("%02x", beacon[i]);
    printf("\n");
    printf("  on chain this is the 32-byte push of OP_SOLUTIONCOMMIT, and the beacon is\n"
           "  the hash of the block that confirms it -- NOT a value a miner picks. Here it\n"
           "  comes from BTM_BEACON (or a sentinel) so the native harness can agree.\n");

    btmcb_corpus corpus;
    if (btmcb_corpus_open(&corpus, train_tokens) != 0) exit(1);
    if (corpus.n_leaves != BTM_CORPUS_N_LEAVES) {
        printf("error: corpus has %llu leaves, BTM_CORPUS_N_LEAVES is %llu -- "
               "re-run dev/btm_corpus_root.py --emit-header\n",
               (unsigned long long)corpus.n_leaves, (unsigned long long)BTM_CORPUS_N_LEAVES);
        exit(1);
    }

    uchar root_want[32];
    {
        const char* hx = BTM_CORPUS_ROOT_HEX;
        for (int i = 0; i < 32; i++) {
            unsigned v; sscanf(hx + 2 * i, "%2x", &v); root_want[i] = (uchar)v;
        }
    }

    // Kept as the proofs are built: the miner scores the SAME windows a verifier will,
    // obtained the same way, so its advisory improvement is the gate's quantity.
    int vin[BTM_GATE_K][BTM_CORPUS_SCORE_T];
    int vtar[BTM_GATE_K][BTM_CORPUS_SCORE_T];
    size_t proof_off = prefix_len;
    for (int w = 0; w < BTM_GATE_K; w++) {
        uint64_t leaf_index = btmc_leaf_index(delta_hash, beacon, (uint32_t)w,
                                              BTM_CORPUS_N_LEAVES);
        uchar leaf[BTMC_LEAF_BYTES];
        if (btmcb_corpus_read_leaf(&corpus, leaf_index, leaf) != 0) {
            printf("error: cannot read corpus leaf %llu\n", (unsigned long long)leaf_index);
            exit(1);
        }
        // The sibling path. Two routes, and the fast one is strongly preferred:
        //
        //   corpus_tree.bin (btm_corpus_root.py --save-tree) holds every level, so a path
        //   is one 32-byte read per level: 0.04 ms, no residency, flat in corpus size.
        //
        //   Without it, the level-0 array has to be loaded (or rehashed) and folded, which
        //   is O(n_leaves): measured at 5.7 ms for 4279 leaves and 17 s for 12.5M, i.e.
        //   ~240 s and ~6 GB resident at 177M -- and now PER WINDOW, since the fold is
        //   destructive and cannot be shared. Generate the tree.
        uchar sibs[BTMC_MAX_DEPTH * 32];
        int n_sibs = 0;
        const char* treef = getenv("BTM_CORPUS_TREE");
        if (!treef) treef = "corpus_tree.bin";
        int prc = btmcb_path_from_tree(treef, BTM_CORPUS_N_LEAVES, leaf_index, sibs, &n_sibs);
        if (prc != 0) {
            printf("%s unusable (rc=%d); falling back to folding the level-0 array for "
                   "window %d of %d. Generate it with dev/btm_corpus_root.py --save-tree "
                   "to avoid this.\n", treef, prc, w, BTM_GATE_K);
            uint64_t nl = 0;
            uchar* leaves = btmcb_load_leaves("corpus_leaves.bin", &nl);
            if (!leaves || nl != BTM_CORPUS_N_LEAVES) {
                free(leaves);
                printf("corpus_leaves.bin missing or stale; rehashing %llu leaves\n",
                       (unsigned long long)corpus.n_leaves);
                leaves = btmcb_build_leaves(&corpus, &nl);
            }
            if (!leaves || nl != BTM_CORPUS_N_LEAVES) {
                printf("error: have %llu level-0 hashes, BTM_CORPUS_N_LEAVES is %llu\n",
                       (unsigned long long)nl, (unsigned long long)BTM_CORPUS_N_LEAVES);
                exit(1);
            }
            // Consumes `leaves` (folds in place) rather than copying it: at 177M leaves a
            // copy would add 6 GB to the miner's peak for no benefit.
            if (btmcb_path_destructive(leaves, nl, leaf_index, sibs, &n_sibs) != 0) {
                printf("error: cannot build a path for leaf %llu\n",
                       (unsigned long long)leaf_index);
                exit(1);
            }
            free(leaves);
        }

        // Self-check before publishing: fold our own proof with the VERIFIER's code and
        // compare against the committed root. A miner that skips this publishes records
        // every verifier rejects, and learns about it only from an empty wallet.
        {
            uchar got[32];
            int rc = btmc_fold(leaf_index, BTM_CORPUS_N_LEAVES, leaf, sibs, n_sibs, got);
            if (rc != 0 || memcmp(got, root_want, 32) != 0) {
                printf("error: own corpus proof %d does not fold to BTM_CORPUS_ROOT "
                       "(rc=%d)\n", w, rc);
                exit(1);
            }
        }
        size_t wrote = btmcb_write_proof_entry(rec + proof_off, leaf_index, leaf,
                                               sibs, n_sibs);
        if (wrote > proof_bytes_max) {
            printf("error: proof entry %d is %zu bytes, buffer holds %zu\n",
                   w, wrote, proof_bytes_max);
            exit(1);
        }
        for (int j = 0; j < BTM_CORPUS_SCORE_T; j++) {
            uint16_t a, b;
            memcpy(&a, leaf + 2 * j, 2);
            memcpy(&b, leaf + 2 * (j + 1), 2);
            vin[w][j] = (int)a;
            vtar[w][j] = (int)b;  // next-token targets: a 64-token leaf scores 63
        }
        printf("  window %d: leaf %llu, depth %d, %zu bytes\n",
               w, (unsigned long long)leaf_index, n_sibs, wrote);
        proof_off += wrote;
    }
    btmcb_corpus_close(&corpus);

    // Trim to what was actually written. A promoted-level path is shorter than the
    // deepest one, and the record must end where its last entry ends -- a verifier sizes
    // each entry from its declared depth, so any slack would desynchronise the chain walk
    // and would also put uninitialised bytes under the chained hash.
    rec_bytes = proof_off;
    printf("%d corpus proofs over %llu leaves; record %zu bytes\n",
           BTM_GATE_K, (unsigned long long)BTM_CORPUS_N_LEAVES, rec_bytes);

    uchar hash[32], hash2[32];
    sha256_hash(rec, rec_bytes, hash);
    sha256_hash(hash, 32, hash2);
    printf("hash2 =");
    for (int i = 0; i < 4; i++) printf(" %u", hash2[i]);
    printf("\n");
    memcpy(rec, hash2, 32);

    // val on 64 tokens: acts were sized for the training B,T -- free for lazy realloc
    free(model.acts_memory);
    model.acts_memory = NULL;
    // The windows were captured as the proofs were built, above -- no dataloader, since
    // the verifier has no corpus to load one from.
    for (int w = 0; w < BTM_GATE_K; w++) {
        printf("window %d inputs:", w);
        for (int j = 0; j < BTM_CORPUS_SCORE_T; j++) printf(" %d", vin[w][j]);
        printf("\n");
    }

    // --- DIAGNOSTIC: where does the record's improvement go? -------------------------
    //
    // Measured over records 2..10 of the 10.7B chain, the per-record improvement is
    // -0.0059 +/- 0.0076 -- indistinguishable from zero, and negative from record 7 on.
    // Two causes would produce that and they call for opposite fixes:
    //
    //   (a) 30 steps over 7,680 tokens learns nothing generalizable, so the lever is
    //       more work per record (steps, batch, rank);
    //   (b) it DOES learn something, and quantizing the factors to int8 + two fp16
    //       scales injects more error than the step gained, so the lever is the delta
    //       format (higher rank, or per-row scales instead of one scale per factor).
    //
    // Scoring the float delta and the quantized delta on the SAME window separates
    // them. Three forwards over 1x63 tokens, ~3 s against ~165 s of training.
    //
    // Not consensus: only the quantized figure is what a verifier reconstructs, and the
    // model is left holding the quantized delta exactly as before.
    float base_loss_local = 0.0f, unquant_loss = 0.0f;
    {
        // 1. base alone: restore every frozen matrix, no delta at all.
        for (int i = 0; i < n_mat; i++) {
            memcpy(model.params_memory + woff[i], wfrozen + foff[i],
                   (size_t)mout[i] * min_[i] * sizeof(float));
        }
        base_loss_local = btmm_mean_loss(&model, vin, vtar);

        // 2. the FLOAT delta, applied exactly as the training loop does.
        for (int i = 0; i < n_mat; i++) {
            int out = mout[i], in = min_[i], r = mrank[i];
            float* W = model.params_memory + woff[i];
            memcpy(W, wfrozen + foff[i], (size_t)out * in * sizeof(float));
            const float* A = fA + aoff[i];
            const float* Bm = fB + boff[i];
            for (int oc = 0; oc < out; oc++) {
                for (int j = 0; j < r; j++) {
                    float a = A[(size_t)oc * r + j];
                    if (a == 0.0f) continue;
                    const float* Brow = Bm + (size_t)j * in;
                    float* Wrow = W + (size_t)oc * in;
                    for (int ic = 0; ic < in; ic++) Wrow[ic] += a * Brow[ic];
                }
            }
        }
        unquant_loss = btmm_mean_loss(&model, vin, vtar);

        // 3. back to the QUANTIZED delta -- the state the record encodes, and the one
        //    the advisory val loss below must report.
        for (int i = 0; i < n_mat; i++) {
            int out = mout[i], in = min_[i], r = mrank[i];
            uchar* ei = rec_entry[i];
            uint16_t sA, sB;
            int8_t* qA;
            if (mexpert[i] < 0) {
                memcpy(&sA, ei + 4, 2); memcpy(&sB, ei + 6, 2);
                qA = (int8_t*)(ei + 8);
            } else {
                memcpy(&sA, ei + 8, 2); memcpy(&sB, ei + 10, 2);
                qA = (int8_t*)(ei + 12);
            }
            int8_t* qB = qA + (size_t)out * r;
            float* W = model.params_memory + woff[i];
            memcpy(W, wfrozen + foff[i], (size_t)out * in * sizeof(float));
            btm2_apply_lora_int8(W, out, in, r, qA, qB, sA, sB);
        }
    }

    float val_loss = btmm_mean_loss(&model, vin, vtar);
    printf("attempt seed %u: val loss %f (mean of %d windows)\n",
           attempt_seed, val_loss, BTM_GATE_K);
    printf("attempt seed %u: DIAG base %f  float-delta %f  quantized %f\n",
           attempt_seed, base_loss_local, unquant_loss, val_loss);
    printf("attempt seed %u: DIAG improvement float %+.8f  quantized %+.8f  "
           "quantization cost %+.8f\n",
           attempt_seed, base_loss_local - unquant_loss, base_loss_local - val_loss,
           val_loss - unquant_loss);

    *ploss = val_loss;
    *p_record = rec;
    *p_record_bytes = rec_bytes;
    dataloader_free(&train_loader);

    gpt2_free(&model);
    free(mtype); free(mlayer); free(mexpert); free(mout); free(min_);
    free(woff); free(aoff); free(boff); free(foff); free(rec_entry);
    free(fA); free(fB); free(dA); free(dB); free(fm); free(fv); free(wfrozen);
    return 0;
}


//! Score a candidate record by running the verifier binary on (chain || candidate).
//!
//! WHY NOT SCORE IT HERE. The miner is built with $(CFLAGS) = -Ofast -march=native, the
//! verifier with -O2 for strict IEEE semantics (see the Makefile). -Ofast licenses
//! reassociation and FMA contraction, so the two disagree on the val loss by ~1e-6 --
//! measured, not theoretical. Consensus only needs verifier-vs-verifier agreement, which
//! holds, but a miner that cannot reproduce the verifier's number cannot tell whether its
//! record clears a loss threshold near the margin. -march=native makes the miner's
//! arithmetic machine-dependent too, so even two miners would disagree.
//!
//! So there is ONE implementation of scoring and the miner calls it. The cost is a
//! subprocess and a fold per attempt; the verifier's state cache absorbs the base, and it
//! deliberately does not write the cache under BTM_CHAIN, so candidates cannot poison it.
//!
//! Returns 0 and sets *pimprov (the score), *ploss and *pbase on success. `*pimprov` is
//! base_loss - val_loss on the record's own window: see gpt2_eval_trunk in the verifier
//! for why the absolute loss is not the figure to select on.
static int btm_score_with_verifier(const uchar* cp, size_t cp_bytes,
                                   const uchar* rec, size_t rec_bytes,
                                   const uchar* block_hash,
                                   float* pimprov, float* ploss, float* pbase) {
    const char* evalbin = getenv("BTM_EVAL");
    if (!evalbin) evalbin = "./eval_gpt2_btm_trunk_f32";
    const char* tmp = "btm-candidate-chain.bin";

    FILE* f = fopen(tmp, "wb");
    if (!f) { printf("score: cannot write %s\n", tmp); return -1; }
    if (cp_bytes && fwrite(cp, 1, cp_bytes, f) != cp_bytes) { fclose(f); return -2; }
    if (fwrite(rec, 1, rec_bytes, f) != rec_bytes) { fclose(f); return -3; }
    fclose(f);

    // The anchor hash MUST reach the verifier. For the genesis record it is the record's
    // prev_head, and btmc_leaf_index hashes that preimage -- so a verifier that fell back
    // to the 0xff sentinel would derive a different scoring leaf and reject the record as
    // having no valid solution. For later records it is ignored (the verifier takes
    // prev_head from the chain), so passing it is always right and never harmful.
    char cmd[1024], anchor[80];
    anchor[0] = '\0';
    if (block_hash) {
        anchor[0] = ' ';
        for (int i = 0; i < 32; i++) snprintf(anchor + 1 + 2 * i, 3, "%02x", block_hash[i]);
    }
    snprintf(cmd, sizeof(cmd), "BTM_CHAIN=%s %s%s 2>&1", tmp, evalbin, anchor);
    FILE* pp = popen(cmd, "r");
    if (!pp) { printf("score: cannot run %s\n", evalbin); return -4; }
    char line[4096];
    int got_loss = 0, got_base = 0;
    float loss = 0.0f, base = 0.0f;
    char reject[4096];
    reject[0] = '\0';
    while (fgets(line, sizeof(line), pp)) {
        // Take the LAST of each in case a future version prints more than one. Match
        // "base loss" before "val loss": the latter is not a substring of the former, but
        // keeping the order explicit stops a reordering from silently crossing them.
        const char* b = strstr(line, "base loss ");
        if (b && sscanf(b + 10, "%f", &base) == 1) { got_base = 1; continue; }
        const char* m = strstr(line, "val loss ");
        if (m && sscanf(m + 9, "%f", &loss) == 1) got_loss = 1;
        // Remembered, NOT returned on. Keep draining the pipe: returning here used to
        // abandon it mid-stream, skip remove(tmp) and -- the actual damage -- discard the
        // two losses already parsed above.
        if (strstr(line, "no valid solution")) snprintf(reject, sizeof(reject), "%s", line);
    }
    pclose(pp);
    remove(tmp);

    // A FAILED GATE IS NOT AN UNSCORABLE RECORD, and conflating them hid the entire
    // result of a calibration run: the verifier prints base loss, applies the delta,
    // prints val loss, and only THEN gates -- so by the time it says "no valid solution:
    // improvement ... is below the required ...", both numbers the caller wants are
    // already in hand. Reporting that as "could not be scored" threw away the one
    // measurement the run existed to produce, and made a gate miss indistinguishable
    // from a malformed record.
    //
    // The discriminator is whether BOTH losses were parsed, not the wording of the
    // message. That is deliberate: it keys on how far the verifier actually got rather
    // than on text that could be reworded, and in the native harness the gate is the only
    // rejection reachable after both losses are printed.
    //
    // So: both losses present -> return them and let the caller apply the gate and print
    // PASS/FAIL, exactly as for a passing record. Anything else is structural (bad proof,
    // head does not chain, delta will not apply) and stays an error.
    if (!got_loss || !got_base) {
        if (reject[0] != '\0') {
            printf("score: verifier rejects the candidate: %s", reject);
            return -5;
        }
        if (!got_loss) { printf("score: no val loss in the verifier's output\n"); return -6; }
        printf("score: no base loss in the verifier's output\n");
        return -7;
    }
    // Recomputed here rather than parsed: the printed improvement is decimal text, and
    // the difference of the two parsed f32 losses is the exact value the verifier
    // computed. Nothing depends on the verifier's formatting.
    *pimprov = base - loss;
    *ploss = loss;
    *pbase = base;
    return 0;
}

int main(int argc, char** argv) {

    assert(CHAR_BIT == 8);
    assert(sizeof(float) == 4);
    const int one = 1;
    assert( (*(const char*)&one) != 0 ); // little endian

    struct timespec ts;
    timespec_get(&ts, TIME_UTC);

    uchar* block_hash = 0;
    if (argc > 1) {
        size_t len = hex_to_uchar(&block_hash, argv[1]);
        if (len > 0 && len != 32) { printf("block hash must be 32 bytes (64 hex chars)\n"); exit(1); }
        if (len == 32) {
            printf("have block_hash =");
            for (int i = 0; i < 32; i++) printf(" %02x", block_hash[i]);
            printf("\n");
        }
    }
    int n_attempts = 2;
    if (argc > 2) n_attempts = atoi(argv[2]);
    unsigned int seed_offset = (unsigned int)ts.tv_sec;
    if (argc > 3) seed_offset = (unsigned int)atoi(argv[3]);

    const char* cpfname = "btm-cp-trunk.bin";
    uchar* cp = 0;
    size_t cp_bytes = 0;
    FILE* cpf = fopen(cpfname, "rb");
    if (cpf) {
        printf("continuing chain from %s\n", cpfname);
        fseekCheck(cpf, 0L, SEEK_END);
        cp_bytes = (size_t)ftell(cpf);
        fseekCheck(cpf, 0L, SEEK_SET);
        cp = (uchar*)mallocCheck(cp_bytes);
        freadCheck(cp, 1, cp_bytes, cpf);
        fcloseCheck(cpf);
        size_t off = 0;
        while (off < cp_bytes) {
            size_t rsz = btmmoe_record_size_h(cp + off, cp_bytes - off, TRUNK_CHANNELS, MOE_H, MOE_E, TRUNK_VOCAB);
            if (rsz == 0) { printf("malformed chain file\n"); exit(1); }
            if (off + rsz == cp_bytes) {
                if (!block_hash) block_hash = (uchar*)mallocCheck(32);
                memcpy(block_hash, cp + off, 32);
                break;
            }
            off += rsz;
        }
    }

    // Select on IMPROVEMENT, not on loss.
    //
    // Each attempt's window is chosen by its own deltas, and window difficulty varies by
    // far more than 30 LoRA steps can move the loss, so picking the lowest absolute loss
    // picks whichever attempt drew the easiest 63 tokens. The improvement differences
    // that away: base and candidate are scored on the same window inside the verifier, so
    // the window's cost cancels and what remains is the delta's own contribution.
    // NO nBits HERE ANY MORE. The gate stopped scaling by difficulty, so there is nothing
    // for the miner and the verifier to agree on beyond the gate fraction itself -- which
    // they already do, since the verifier derives it from the same verdict history
    // (llmc/btmmoe.h).

    float best_improv = -FLT_MAX;
    float best_loss = 0.0f, best_base = 0.0f;
    uchar* best_rec = 0;
    size_t best_rec_bytes = 0;
    for (int i = 0; i < n_attempts; i++) {
        float loss = -1.0f;
        uchar* rec = 0;
        size_t rec_bytes = 0;
        gpt2_train_trunk(&loss, &rec, &rec_bytes, block_hash, cp, cp_bytes, TRUNK_LAYERS,
                                 seed_offset + (unsigned int)i);
        // The numbers that decide anything are the VERIFIER's, so selection uses them.
        // The miner's own forward pass above is kept only as an advisory figure; the gap
        // between them is the -Ofast/-O2 float-semantics difference and is worth seeing.
        float advisory = loss, vloss = 0.0f, vbase = 0.0f, improv = 0.0f;
        if (btm_score_with_verifier(cp, cp_bytes, rec, rec_bytes, block_hash,
                                    &improv, &vloss, &vbase) != 0) {
            printf("main() attempt seed %u: could not be scored by the verifier; skipped\n",
                   seed_offset + (unsigned int)i);
            free(rec);
            continue;
        }
        int passes = btmmoe_gate_passes(vbase, vloss);
        printf("main() attempt seed %u: improvement %+.8f (base %f -> %f; "
               "miner said %f, delta %+.3e) -- gate needs %+.8f: %s\n",
               seed_offset + (unsigned int)i, improv, vbase, vloss,
               advisory, (double)(advisory - vloss),
               btmmoe_gate_required(vbase), passes ? "PASS" : "FAIL");
        if (improv > best_improv) {
            best_improv = improv;
            best_loss = vloss;
            best_base = vbase;
            free(best_rec);
            best_rec = rec;
            best_rec_bytes = rec_bytes;
        } else {
            free(rec);
        }
    }
    if (!best_rec) {
        printf("no attempt could be scored; nothing to append\n");
        free(cp);
        if (block_hash) free(block_hash);
        return 1;
    }
    printf("best improvement = %+.8f (base %f -> %f)\n", best_improv, best_base, best_loss);

    // A REJECTED RECORD IS NOT APPENDED. This used to append anyway, on the reasoning that
    // a local experiment chain should not hide the failures its measurements are made of
    // -- and that was true of the measurements, but not of the FILE. A chain grown that
    // way is internally consistent, since each record still chains over its predecessor,
    // yet it chains over records a real slot would have SKIPPED: btmv_prev_head probes the
    // verdict and walks past a rejected block, so on chain the head sequence and the state
    // never include one. Every depth-dependent figure read off such a file is therefore a
    // figure from a chain that cannot exist, and the file itself cannot be verified
    // end to end -- which is how btm-cp-trunk.bin ended up unverifiable.
    //
    // On a real chain nothing is lost by refusing: the record is simply not a solution, a
    // verifier rejects it and the miner retries, exactly as with a nonce that misses its
    // target. At the current gate roughly a quarter of honest full-effort attempts land
    // here, which is difficulty rather than a defect.
    //
    // BTM_APPEND_REJECTED is the escape hatch, because deliberately building a chain of
    // failures is a legitimate thing to want -- it just must not be the default, and it
    // must say so loudly enough that nobody later wonders why their figures do not
    // reproduce.
    const int gate_passed = btmmoe_gate_passes(best_base, best_loss);
    if (!gate_passed) {
        // Wording is conditional on purpose: this fires BEFORE the BTM_NO_APPEND check
        // below, and claiming anything about appending when the run is deliberately not
        // appending is the kind of log line that sends someone hunting a nonexistent bug.
        printf("WARNING: the best attempt FAILS the gate (needed %+.8f, got %+.8f). "
               "A real verifier would score it as having no valid solution.%s\n",
               btmmoe_gate_required(best_base), best_improv,
               getenv("BTM_NO_APPEND") ? ""
                   : (getenv("BTM_APPEND_REJECTED")
                          ? " BTM_APPEND_REJECTED is set: appending it anyway, so this"
                            " chain file no longer matches any chain a slot could have"
                            " produced."
                          : " Not appending it."));
    }

    // Measurement runs need the numbers without the side effect. Appending the best of n
    // attempts also appends the most selection-biased record there is -- the max of n
    // draws from an estimator whose noise exceeds its mean -- so a run done purely to
    // measure the improvement distribution would degrade the very chain it measures.
    if (!gate_passed && !getenv("BTM_APPEND_REJECTED")) {
        free(best_rec);
        free(cp);
        if (block_hash) free(block_hash);
        return 1;
    }
    if (getenv("BTM_NO_APPEND")) {
        printf("BTM_NO_APPEND set: not appending to %s (record was %zu bytes)\n",
               cpfname, best_rec_bytes);
    } else {
        cpf = fopen(cpfname, "ab");
        if (!cpf) { printf("error opening %s for append\n", cpfname); exit(1); }
        size_t written = fwrite(best_rec, 1, best_rec_bytes, cpf);
        printf("wrote %zu bytes (record) to %s\n", written, cpfname);
        fcloseCheck(cpf);

        // ADVANCE THE STATE CACHE OVER THE RECORD JUST APPENDED, and this is not an
        // optimisation. The cache is written during the BASE build, which by construction
        // excludes the record being mined, so after an append the file on disk describes
        // the chain MINUS its newest record.
        //
        // The C verifier does not care: it reads the chain file too and folds whatever the
        // cache is missing. dev/btm_train_torch.py cannot. It loads this file as its base
        // and has no record parser at all, so a stale cache makes it fit the SAME base
        // twice -- two records that improve one base rather than a chain of them, and
        // independently trained deltas do not compose (measured: stacking four of them
        // took the loss from 6.09 to 7.79). It showed up as two GPU runs reporting an
        // identical held-out loss before training, 9.874732, and the same state tip.
        //
        // Failing safe is not enough of a defence. The miner scores against the real
        // chain state, so a delta fitted to a stale base is simply rejected by the gate --
        // but that costs a full training run to discover.
        //
        // Costs one fold and one 281 MB write per record, against ~9 minutes of training.
        {
            uchar* full = (uchar*)mallocCheck(cp_bytes + best_rec_bytes);
            memcpy(full, cp, cp_bytes);
            memcpy(full + cp_bytes, best_rec, best_rec_bytes);
            GPT2 cache_model;
            // The miner's OWN base build, over the lengthened chain: its save carries the
            // new record's head as the tip, and a cache hit covering everything but that
            // record folds exactly one.
            gpt2_build_base_trunk(&cache_model, TRUNK_LAYERS, full,
                                  cp_bytes + best_rec_bytes);
            gpt2_free(&cache_model);
            free(full);
            printf("state cache advanced over the appended record\n");
        }
    }

    free(best_rec);
    free(cp);
    if (block_hash) free(block_hash);
    return 0;
}
