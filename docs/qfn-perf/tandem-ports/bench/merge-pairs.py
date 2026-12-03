#!/usr/bin/env python3
"""merge-pairs.py: rewrite a qwen4exp GGUF with the row-concatenated weight pairs llama's
`create_merged` (src/models/qwen4exp.cpp) looks for, so two matvecs that read the same
activation become one. Upstream's converter writes these as of 2280f0fd1; GGUFs made before
that have the split weights only, and create_merged silently falls back to them (doc 11).

Only pairs whose two halves share a quant type can be merged here: concatenation along rows is
a byte concat, no requantization. In the Swift IQ3_XXS pack the three BF16 pairs qualify and
attn_qkv|attn_gate does not (its halves got different types per layer).

  python3 merge-pairs.py <shard-1.gguf> <out.gguf> [pair-substring|none]

The third argument bisects: "none" writes a pure copy (does the rewriter itself preserve the
model?), "ssm" or "hc_attn" merges only the pairs whose merged name contains it.

The merge is exact: each output row's dot product is unchanged, so greedy output must be
bit-identical to the unmerged model.
"""
import sys, os
sys.path.insert(0, os.path.expanduser('~/bin/llama.cpp-gsched/gguf-py'))
import numpy as np
import gguf

# (a, b, merged): llama reads rows [0, n_a) as a and [n_a, n_a+n_b) as b
PAIRS = [
    ('hc_attn_down', 'hc_attn_inject', 'hc_attn_down_inject'),
    ('hc_ffn_down',  'hc_ffn_inject',  'hc_ffn_down_inject'),
    ('ssm_beta',     'ssm_alpha',      'ssm_beta_alpha'),
    ('attn_qkv',     'attn_gate',      'attn_qkv_gate'),
]
DROP_KEYS = {'split.no', 'split.count', 'split.tensors.count'}


def shards(first):
    """Every shard of the set, in order, from shard 1's name."""
    d, name = os.path.dirname(first), os.path.basename(first)
    if '-of-' not in name:
        return [first]
    stem, _, tail = name.rpartition('-00001-of-')
    n = int(tail.split('.')[0])
    return [os.path.join(d, f'{stem}-{i:05d}-of-{tail}') for i in range(1, n + 1)]


def main():
    src, out = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else ''
    readers = [gguf.GGUFReader(p) for p in shards(src)]
    print(f'{len(readers)} shard(s), {sum(len(r.tensors) for r in readers)} tensors')

    by_name = {}
    order = []
    for r in readers:
        for t in r.tensors:
            by_name[t.name] = (t, r)
            order.append(t.name)

    # decide the merges
    merged_of = {}   # name of half a -> (merged name, name of half b)
    skip = set()     # name of half b, folded into a
    for name in order:
        for a, b, m in PAIRS:
            if not name.endswith('.' + a + '.weight'):
                continue
            if only == 'none' or (only and only not in m):
                continue
            prefix = name[:-len(a + '.weight')]
            nb = prefix + b + '.weight'
            if nb not in by_name:
                continue
            ta, tb = by_name[name][0], by_name[nb][0]
            if ta.tensor_type != tb.tensor_type:
                print(f'  skip {prefix}{a}|{b}: {ta.tensor_type.name} vs {tb.tensor_type.name}')
                continue
            if list(ta.shape)[0] != list(tb.shape)[0]:
                print(f'  skip {prefix}{a}|{b}: inputs {list(ta.shape)[0]} vs {list(tb.shape)[0]}')
                continue
            merged_of[name] = (prefix + m + '.weight', nb)
            skip.add(nb)
    print(f'merging {len(merged_of)} pairs')
    if out == '-':   # dry run: print the plan, write nothing
        for a, (m, b) in list(merged_of.items())[:4]:
            print(f'  {a} + {b} -> {m} {list(by_name[a][0].shape)}+{list(by_name[b][0].shape)}')
        return

    arch = readers[0].get_field(gguf.Keys.General.ARCHITECTURE).contents()
    w = gguf.GGUFWriter(out, arch)

    seen = set()
    for r in readers:
        for field in r.fields.values():
            if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
                continue
            if field.name in DROP_KEYS or field.name in seen:
                continue
            seen.add(field.name)
            val_type = field.types[0]
            sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
            w.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    def pieces(name):
        """The tensor name written for `name`, its type, and the data parts to concatenate."""
        t, _ = by_name[name]
        if name in merged_of:
            mname, nb = merged_of[name]
            tb = by_name[nb][0]
            return mname, t.tensor_type, [t.data, tb.data]
        return name, t.tensor_type, [t.data]

    total = 0
    for name in order:
        if name in skip:
            continue
        wname, ttype, parts = pieces(name)
        nbytes = sum(p.nbytes for p in parts)
        rows = sum(p.shape[0] for p in parts)
        shape = (rows,) + parts[0].shape[1:]
        w.add_tensor_info(wname, shape, parts[0].dtype, nbytes, ttype)
        total += nbytes

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    done = 0
    for name in order:
        if name in skip:
            continue
        _, _, parts = pieces(name)
        # one call per tensor_info: the writer pads between tensors, so the halves must be joined first
        data = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        w.write_tensor_data(data, tensor_endianess=readers[0].endianess)
        done += data.nbytes
        if done % (1 << 30) < (1 << 24):
            print(f'  {done / 1e9:.1f} / {total / 1e9:.1f} GB', flush=True)
    w.close()
    print(f'wrote {out}, {total / 1e9:.1f} GB')


if __name__ == '__main__':
    main()
