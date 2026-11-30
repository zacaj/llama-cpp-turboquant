#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // K=1: output carries the final state only. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*K=*/1);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    const bool keep = cparams.n_rs_seq > 0;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        return output;
    }

    // LLAMA_GDN_REPLAY (ported from tandem.cpp, here in the graph): the S state has one plane, the state before the last
    // ubatch of at most K tokens, plus that ubatch's op inputs (x). First replay the kept tokens that survived the rollback
    // (K x rows; the ones past them read the zero row: beta = 0, g = 0 leave the state as it is), then run the ubatch from
    // there with no snapshots. A ubatch of at most K tokens stores the replayed state and its own inputs, a longer one
    // its final state and none.
    if (mctx_cur->get_replay()) {
        GGML_ASSERT(n_seqs == 1 && g->ne[0] == 1);
        const int64_t Kr  = mctx_cur->get_replay_k();
        const int64_t S_k = k->ne[0];
        const int64_t H_k = k->ne[1];

        ggml_tensor * x  = mctx_cur->get_x_l(il);
        ggml_tensor * xg = mctx_cur->get_xg_l(il);
        ggml_tensor * xb = mctx_cur->get_xb_l(il);

        // LLAMA_GDN_REPLAY=1: all of it in the op (CUDA/HIP); =2: in the graph with the plain op
        if (!llama_gdn_replay_graph()) {
            ggml_tensor * gdn_out = ggml_gated_delta_net_replay(ctx0, q, k, v, g, b, ssm_states_all, inp->s_rep_i,
                    x, xg, xb, (int) Kr, (int) kv_head);
            ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
                0);
            cb(output, "attn_output", il);
            ggml_build_forward_expand(gf, gdn_out);
            return output;
        }

        ggml_tensor * xr  = ggml_get_rows(ctx0, x,  inp->s_rep_r); // [S_k*H_k + S_v*H_v, Kr]
        ggml_tensor * xgr = ggml_get_rows(ctx0, xg, inp->s_rep_r); // [H_v, Kr]
        ggml_tensor * xbr = ggml_get_rows(ctx0, xb, inp->s_rep_r);

        ggml_tensor * k_r = ggml_view_4d(ctx0, xr, S_k, H_k, Kr, 1,
                ggml_row_size(xr->type, S_k), xr->nb[1], xr->nb[1]*Kr, 0);
        ggml_tensor * v_r = ggml_view_4d(ctx0, xr, S_v, H_v, Kr, 1,
                ggml_row_size(xr->type, S_v), xr->nb[1], xr->nb[1]*Kr, ggml_row_size(xr->type, S_k*H_k));
        ggml_tensor * g_r = ggml_reshape_4d(ctx0, xgr, 1, H_v, Kr, 1);
        ggml_tensor * b_r = ggml_reshape_4d(ctx0, xbr, 1, H_v, Kr, 1);

        // the outputs of the replayed tokens are not needed: k stands in for q
        ggml_tensor * rep = ggml_gated_delta_net(ctx0, k_r, k_r, v_r, g_r, b_r, s, 1);
        ggml_tensor * s_mid = ggml_view_4d(ctx0, rep, S_v, S_v, H_v, 1,
                ggml_row_size(rep->type, S_v), ggml_row_size(rep->type, S_v*S_v), ggml_row_size(rep->type, S_v*S_v*H_v),
                ggml_row_size(rep->type, S_v*H_v*Kr));
        cb(s_mid, "state_replayed", il);

        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s_mid, 1);
        ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
            S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
            0);
        cb(output, "attn_output", il);

        const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
        ggml_tensor * s_dst = ggml_view_1d(ctx0, ssm_states_all, hparams.n_embd_s(), kv_head * row_size);

        if (n_seq_tokens <= Kr) {
            GGML_ASSERT(inp->s_rep_w != nullptr);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_1d(ctx0, s_mid, hparams.n_embd_s()), s_dst));

            // keep the ubatch's inputs: per token a row of x (k, then v), xg and xb
            GGML_ASSERT(k->nb[1] == (size_t) ggml_row_size(k->type, S_k) && v->nb[1] == (size_t) ggml_row_size(v->type, S_v));
            GGML_ASSERT(ggml_is_contiguous(g) && ggml_is_contiguous(b));
            ggml_tensor * k_2d = ggml_view_2d(ctx0, k, S_k*H_k, n_seq_tokens, k->nb[2], 0);
            ggml_tensor * v_2d = ggml_view_2d(ctx0, v, S_v*H_v, n_seq_tokens, v->nb[2], 0);
            ggml_tensor * x_k  = ggml_view_2d(ctx0, x, S_k*H_k, x->ne[1], x->nb[1], 0);
            ggml_tensor * x_v  = ggml_view_2d(ctx0, x, S_v*H_v, x->ne[1], x->nb[1], ggml_row_size(x->type, S_k*H_k));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, x_k, k_2d, inp->s_rep_w));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, x_v, v_2d, inp->s_rep_w));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, xg, ggml_reshape_2d(ctx0, g, H_v, n_seq_tokens), inp->s_rep_w));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, xb, ggml_reshape_2d(ctx0, b, H_v, n_seq_tokens), inp->s_rep_w));
        } else {
            ggml_tensor * s_fin = ggml_view_1d(ctx0, gdn_out, hparams.n_embd_s(),
                    ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_fin, s_dst));
        }

        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K);
    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        ggml_row_size(gdn_out->type, D),
        ggml_row_size(gdn_out->type, state_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    return output;
}
