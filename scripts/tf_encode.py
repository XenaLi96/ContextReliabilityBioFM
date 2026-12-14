"""TranscriptFormer TF-Sapiens: count-only frozen inference, masked assay."""
import json

import h5py
import numpy as np
import torch
from torch.nn.attention.flex_attention import create_block_mask


def tf_encoder(root):
    from transcriptformer.model.layers import PretrainedEmbeddings, TranscriptEncoder

    cfg = json.loads((root / "config.json").read_text())["model"]
    spec = cfg["data_config"]["special_tokens"]
    with h5py.File(root / "vocabs/homo_sapiens_gene.h5", "r") as f:
        keys = list(dict.fromkeys(f["keys"].asstr()[:]))
    token = {k: i for i, k in enumerate(spec + keys)}
    s = torch.load(root / "model_weights.pt", map_location="cpu", weights_only=True)
    assert len(token) == len(s["gene_embeddings.embedding.weight"])
    embed = PretrainedEmbeddings(s["gene_embeddings.embedding.weight"], 2048)
    net = TranscriptEncoder(2048, 16, 12)
    for prefix, module in [("gene_embeddings.", embed), ("transformer_encoder.", net)]:
        module.load_state_dict({k[len(prefix):]: v for k, v in s.items() if k.startswith(prefix)})
        module.eval().cuda()
    # All genes are embedded separately by the MLP; cache the lookup for inference.
    table = torch.cat([embed(idx) for idx in torch.arange(len(token), device="cuda").split(2048)])
    table = table.to(torch.bfloat16)
    net.to(dtype=torch.bfloat16)
    del embed, s
    assert cfg["model_config"]["seq_len"] == 2047
    assert cfg["model_config"]["softcap"] == 10

    def encode(x, genes, names, batch):
        cols = [i for i, g in enumerate(genes) if g in token]
        ix = np.asarray([token[genes[i]] for i in cols])
        mat = x[:, cols].tocsr()
        mat.sort_indices()
        lengths = np.minimum(np.diff(mat.indptr), 2046)
        print("TF overlap", len(cols), "lengths", np.percentile(lengths, [0, 50, 95, 100]))
        assert len(cols) > 15000 and lengths.min() > 0
        chunks = []
        # A masked assay prefix and a start token. Nonzero genes in input
        # order, fixed-length padding and counts clipped as in the CLI.
        for pos in range(0, mat.shape[0], batch):
            n = min(batch, mat.shape[0]-pos)
            ids = np.full((batch, 2048), token["[PAD]"], dtype=np.int64)
            ids[:, 1] = token["[START]"]
            val = np.zeros_like(ids, dtype=np.float32)
            val[:, :2] = 1
            for row in range(n):
                i = pos+row
                a, l = mat.indptr[i], lengths[i]
                ids[row, 2:l+2] = ix[mat.indices[a:a+l]]
                val[row, 2:l+2] = np.minimum(mat.data[a:a+l], 30)
            ids = torch.tensor(ids, device="cuda")
            keep = ids != token["[PAD]"]
            counts = torch.log1p(torch.tensor(val, device="cuda")+1e-6)

            def valid(b, h, q, k):
                return (q >= k) & keep[b, k]

            def score_mod(score, b, h, q, k):
                return 10 * torch.tanh((score + counts[b, k]) / 10)

            mask = create_block_mask(valid, batch, None, 2048, 2048, device="cuda")
            hidden = net(table[ids], score_mod=score_mod, block_mask=mask)
            out = hidden[:n, 1:].masked_fill(~keep[:n, 1:, None], 0).float().mean(1)
            chunks.append(out.cpu().numpy())
            if pos // batch % 100 == 0:
                print(pos, mat.shape[0])
        return np.concatenate(chunks)

    return encode
