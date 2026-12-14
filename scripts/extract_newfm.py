"""Frozen embeddings for the matched downstream transfer study. Input: stage_counts.py."""
import argparse
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
import torch


def load(path):
    with np.load(path, allow_pickle=False) as f:
        ids = f["cell_index"]
        genes = f["genes"]
        x = sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), (len(ids), len(genes)))
        return ids, x, genes, f["names"]


def geneformer(root):
    from transformers import BertModel

    def dictionary(name):
        with (root / (name + "_gc104M.pkl")).open("rb") as f:
            return pickle.load(f)

    token, med, mapping = map(dictionary, ["token_dictionary", "gene_median_dictionary", "ensembl_mapping_dict"])
    net, info = BertModel.from_pretrained(root, add_pooling_layer=False, output_loading_info=True,
                                         attn_implementation="sdpa", local_files_only=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    assert net.config.num_hidden_layers == 18 and token["<pad>"] == 0
    # EmbExtractor defaults: CLS from quant_layers(model) - 1. The 18th
    # transformer layer does not contribute to this penultimate hidden state.
    net.encoder.layer = net.encoder.layer[:-1]
    net = net.eval().to("cuda", dtype=torch.bfloat16)

    def encode(x, genes, names, batch):
        mapped = [mapping.get(g.upper()) for g in genes]
        valid = [i for i, g in enumerate(mapped) if g in token]
        mult = Counter(mapped[i] for i in valid)
        vocab = [g for g in mult if mult[g] == 1] + [g for g in mult if mult[g] > 1]
        lookup = {g: j for j, g in enumerate(vocab)}
        ix = [lookup[mapped[i]] for i in valid]
        mat = sparse.csr_matrix((np.ones(len(ix), dtype="f"), (valid, ix)), shape=(len(genes), len(vocab)))
        sub = (x @ mat).tocsr()
        sub.sort_indices()
        tok = np.array([token[g] for g in vocab])
        scale = np.array([med[g] for g in vocab])
        depth = np.asarray(x.sum(axis=1)).reshape(-1)
        lengths = np.minimum(np.diff(sub.indptr), 4094)
        print("V2 overlap", len(tok), "token lengths", np.percentile(lengths, [0, 50, 95, 100]))
        assert len(tok) > 15000 and lengths.min() > 0
        order = np.argsort(lengths)
        output = np.empty((len(order), net.config.hidden_size), dtype="f")
        start = time.time()
        for offset in range(0, len(x.indptr)-1, batch):
            idx = order[offset:offset+batch]
            pad = int(lengths[idx].max()) + 2
            z = np.zeros((len(idx), pad), dtype=np.int64)
            z[:, 0] = token["<cls>"]
            for row, i in enumerate(idx):
                low, high = sub.indptr[i:i+2]
                loc = sub.indices[low:high]
                val = (sub.data[low:high] / depth[i] * 10000.) / scale[loc]
                z[row, 1:lengths[i]+1] = tok[loc[np.argsort(-val)[:4094]]]
                z[row, lengths[i]+1] = token["<eos>"]
            ids = torch.as_tensor(z, device="cuda")
            mask = (ids != 0).long()
            result = net(input_ids=ids, attention_mask=mask).last_hidden_state
            output[idx] = result[:, 0].float().cpu().numpy()
            if offset == 0 or offset // batch % 100 == 0:
                print(offset, len(output), pad, round(time.time()-start, 2))
        return output

    return encode


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    assert args.model in ("gfv2", "tf", "sp2")
    if args.model == "gfv2":
        factory = geneformer
    elif args.model == "tf":
        from tf_encode import tf_encoder as factory
    else:
        from sp2_encode import sp_encoder as factory
    torch.set_num_threads(3)
    encode = factory(args.weights)
    for name in args.datasets:
        torch.manual_seed(20261212)
        np.random.seed(20261212)
        dst = args.out / args.model / name
        dst.mkdir(exist_ok=True, parents=True)
        path = dst / ("smoke.npz" if args.limit else "features.npz")
        assert not path.exists(), path
        ids, x, genes, names = load(args.cache / (name + ".npz"))
        if args.limit:
            ids, x = ids[:args.limit], x[:args.limit]
        start = time.time()
        print(name, x.shape)
        emb = encode(x, genes, names, args.batch)
        assert len(emb) == len(ids) and np.isfinite(emb).all() and emb.std(axis=0).mean() > 0
        np.savez(path.with_suffix(".tmp.npz"), cell_index=ids, embeddings=emb)
        path.with_suffix(".tmp.npz").replace(path)
        print(name, emb.shape, float(emb.std()), round(time.time()-start, 3))


if __name__ == "__main__":
    main()
