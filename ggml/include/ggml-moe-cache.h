#pragma once

// device state of a MoE expert cache, read and written by GGML_OP_MOE_CACHE_LOOKUP (see ggml_moe_cache_lookup)
//
// the state is one int32 tensor in device memory, all offsets below are in int32 words from its start
// the experts of a layer group share n_slots slots in one bank per expert tensor (gate, up, down, ...)
// a key is il*n_expert + e, it indexes the slot map table and names the expert held by a slot
//
// slot maps:   int32 [n_layer*n_expert], the slot of each key, n_slots if not cached
// group, published by the host before each graph:
//              [GGML_MOE_CACHE_P_HEAD]      next victim to take, 0
//              [GGML_MOE_CACHE_P_N_VICTIMS] number of victims
//              [GGML_MOE_CACHE_P_GEN]       stamp of this graph, a slot stamped with it is not evicted
//              [GGML_MOE_CACHE_P_BUDGET]    misses each layer may cache, the others are computed on the CPU
//                                           (layers with a doorbell only)
//              [GGML_MOE_CACHE_P_ADMIT]     0, or the offset from P_HEAD of a bitmap of the keys a miss may cache (bit
//                                           key%32 of word key/32), the other misses are computed on the CPU (layers
//                                           with a doorbell only)
//              [GGML_MOE_CACHE_P_VICTIMS..] the slots in eviction order
// group, kept on the device:
//              [GGML_MOE_CACHE_D_N_TENSORS] expert tensors
//              [GGML_MOE_CACHE_D_BYTES..]   uint64 bytes of one expert of each tensor (a multiple of 16)
//              [GGML_MOE_CACHE_D_BANKS..]   uint64 device address of each bank (16-byte aligned)
//              [GGML_MOE_CACHE_D_KEY_OF..]  int32 [n_slots] key held by each slot, -1 if empty
//              then int32 [n_slots] stamp of each slot
// layer:       uint64 [GGML_MOE_CACHE_MAX_TENSORS] device-readable address of the host experts of each tensor,
//              then uint64 device-readable address of the doorbell of the layer, 0 if its misses are not computed on the CPU
// layer log, written by each lookup for the host to replay:
//              [GGML_MOE_CACHE_L_N_IDS] n_ids, [GGML_MOE_CACHE_L_N_FILLS] n_fills, [GGML_MOE_CACHE_L_GEN] the stamp of
//              the graph that wrote it, then max_ids ids, then max_ids (expert, slot) fills, then max_ids flags,
//              1 at the positions in ids of the misses computed on the CPU
//
// doorbell of a layer, in host memory that the device reads and writes (int32 words, see GGML_MOE_CACHE_DB_*):
//              the lookup writes the misses left to the CPU (their positions in ids and their experts, the slots of
//              their positions hold another expert of the token, the merge replaces these rows), the expert
//              input rows of the ubatch, then [GGML_MOE_CACHE_DB_SEQ] = the stamp of the graph
//              the CPU writes the down projection of each of these misses at its position in the result rows, then
//              [GGML_MOE_CACHE_DB_DONE] = the stamp; the merge waits for it (see ggml_moe_cache_merge)

#define GGML_MOE_CACHE_MAX_TENSORS 4

#define GGML_MOE_CACHE_P_HEAD      0
#define GGML_MOE_CACHE_P_N_VICTIMS 1
#define GGML_MOE_CACHE_P_GEN       2
#define GGML_MOE_CACHE_P_BUDGET    3
#define GGML_MOE_CACHE_P_ADMIT     4
#define GGML_MOE_CACHE_P_VICTIMS   5

#define GGML_MOE_CACHE_D_N_TENSORS 0
#define GGML_MOE_CACHE_D_BYTES     4
#define GGML_MOE_CACHE_D_BANKS     (GGML_MOE_CACHE_D_BYTES + 2*GGML_MOE_CACHE_MAX_TENSORS)
#define GGML_MOE_CACHE_D_KEY_OF    (GGML_MOE_CACHE_D_BANKS + 2*GGML_MOE_CACHE_MAX_TENSORS)

#define GGML_MOE_CACHE_L_N_IDS   0
#define GGML_MOE_CACHE_L_N_FILLS 1
#define GGML_MOE_CACHE_L_GEN     2
#define GGML_MOE_CACHE_L_IDS     4
#define GGML_MOE_CACHE_L_CPU(max_ids)    (GGML_MOE_CACHE_L_IDS + 3*(max_ids))
#define GGML_MOE_CACHE_LOG_SIZE(max_ids) (GGML_MOE_CACHE_L_IDS + 4*(max_ids))

#define GGML_MOE_CACHE_H_DB        (2*GGML_MOE_CACHE_MAX_TENSORS)
#define GGML_MOE_CACHE_HOST_SIZE   (2*GGML_MOE_CACHE_MAX_TENSORS + 2)

// doorbell layout, max_ids slots of n_embd floats (n_embd % 4 == 0), max_ids/n_used tokens
#define GGML_MOE_CACHE_DB_SEQ      0
#define GGML_MOE_CACHE_DB_N_CPU    1
#define GGML_MOE_CACHE_DB_N_TOKENS 2
#define GGML_MOE_CACHE_DB_DONE     32 // its own cache line
#define GGML_MOE_CACHE_DB_WAIT_NS  48 // its own cache line: ns the device waited for DONE in the last graph (written by the merge, read and zeroed by the leader)
#define GGML_MOE_CACHE_DB_POS      64
#define GGML_MOE_CACHE_DB_EXPERT(max_ids)        (GGML_MOE_CACHE_DB_POS + (max_ids))
#define GGML_MOE_CACHE_DB_X(max_ids)             (((GGML_MOE_CACHE_DB_POS + 2*(max_ids)) + 63) & ~63)
#define GGML_MOE_CACHE_DB_RES(max_ids, n_embd)   (GGML_MOE_CACHE_DB_X(max_ids) + (max_ids)*(n_embd))
#define GGML_MOE_CACHE_DB_SIZE(max_ids, n_embd)  (GGML_MOE_CACHE_DB_RES(max_ids, n_embd) + (max_ids)*(n_embd))

// op params of GGML_OP_MOE_CACHE_LOOKUP
enum ggml_moe_cache_param {
    GGML_MOE_CACHE_IL,            // layer
    GGML_MOE_CACHE_N_EXPERT,      // experts per layer
    GGML_MOE_CACHE_N_SLOTS,       // slots of the group
    GGML_MOE_CACHE_OFF_SLOT_MAPS, // the slot map table
    GGML_MOE_CACHE_OFF_PUB,       // the published part of the group
    GGML_MOE_CACHE_OFF_DEV,       // the device part of the group
    GGML_MOE_CACHE_OFF_HOST,      // the host expert addresses of the layer
    GGML_MOE_CACHE_OFF_LOG,       // the log of the layer
    GGML_MOE_CACHE_MAX_IDS,       // capacity of the log
    GGML_MOE_CACHE_N_PARAMS,
};
