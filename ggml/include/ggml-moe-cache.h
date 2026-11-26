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
//              [GGML_MOE_CACHE_P_VICTIMS..] the slots in eviction order
// group, kept on the device:
//              [GGML_MOE_CACHE_D_N_TENSORS] expert tensors
//              [GGML_MOE_CACHE_D_BYTES..]   uint64 bytes of one expert of each tensor (a multiple of 16)
//              [GGML_MOE_CACHE_D_BANKS..]   uint64 device address of each bank (16-byte aligned)
//              [GGML_MOE_CACHE_D_KEY_OF..]  int32 [n_slots] key held by each slot, -1 if empty
//              then int32 [n_slots] stamp of each slot
// layer:       uint64 [GGML_MOE_CACHE_MAX_TENSORS] device-readable address of the host experts of each tensor
// layer log, written by each lookup for the host to replay:
//              [GGML_MOE_CACHE_L_N_IDS] n_ids, [GGML_MOE_CACHE_L_N_FILLS] n_fills, [GGML_MOE_CACHE_L_GEN] the stamp of
//              the graph that wrote it, then max_ids ids, then max_ids (expert, slot) fills

#define GGML_MOE_CACHE_MAX_TENSORS 4

#define GGML_MOE_CACHE_P_HEAD      0
#define GGML_MOE_CACHE_P_N_VICTIMS 1
#define GGML_MOE_CACHE_P_GEN       2
#define GGML_MOE_CACHE_P_VICTIMS   4

#define GGML_MOE_CACHE_D_N_TENSORS 0
#define GGML_MOE_CACHE_D_BYTES     4
#define GGML_MOE_CACHE_D_BANKS     (GGML_MOE_CACHE_D_BYTES + 2*GGML_MOE_CACHE_MAX_TENSORS)
#define GGML_MOE_CACHE_D_KEY_OF    (GGML_MOE_CACHE_D_BANKS + 2*GGML_MOE_CACHE_MAX_TENSORS)

#define GGML_MOE_CACHE_L_N_IDS   0
#define GGML_MOE_CACHE_L_N_FILLS 1
#define GGML_MOE_CACHE_L_GEN     2
#define GGML_MOE_CACHE_L_IDS     4
#define GGML_MOE_CACHE_LOG_SIZE(max_ids) (GGML_MOE_CACHE_L_IDS + 3*(max_ids))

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
