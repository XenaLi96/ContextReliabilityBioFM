"""scPRINT-2 small-v2 frozen inference, no KNN, 'all' compressed state."""
import numpy as np
import torch
import torch.nn.functional as F


def sp_encoder(root):
    from simpler_flash import FlashTransformer

    ck = torch.load(root, weights_only=True, map_location="cpu")
    s, h = ck["state_dict"], ck["hyper_parameters"]
    assert h["normalization"] == "log" and h["expr_emb_style"] == "metacell"
    assert not h["use_metacell_token"] and h.get("attn_bias") in (None, "none")
    modules = []
    for prefix, suffix in (("transformer.", ""), ("cell_transformer.", "_cell")):
        net = FlashTransformer(d_model=256, nhead=4, nlayers=h["nlayers"+suffix],
                               num_heads_kv=4, dropout=0.02, cross_attn=True,
                               cross_dim=256, attn_type="normal")
        net.load_state_dict({k[len(prefix):]: v for k, v in s.items() if k.startswith(prefix)})
        modules.append(net.eval().cuda())
    trans, ct = modules
    w = {k: v.cuda() for k, v in s.items() if k.startswith((
        "gene_encoder.", "pos_encoder.", "expr_encoder.", "class_encoder.", "compressor."))}
    species = "NCBITaxon:9606"
    vocab = h["genes"][species]
    shift = sum(len(h["genes"][k]) for k in h["organisms"][:h["organisms"].index(species)])
    assert sum(map(len, h["genes"].values())) == len(w["pos_encoder.pe"])

    def linear(x, p):
        return F.linear(x, w[p+".weight"], w[p+".bias"])

    def norm(x, p):
        return F.layer_norm(x, x.shape[-1:], w[p+".weight"], w[p+".bias"])

    def forward(pos, val):
        g = w["gene_encoder.0.embeddings.weight"][pos]
        g = linear(linear(g, "gene_encoder.1").relu(), "gene_encoder.3")
        e = linear(torch.log2(1+val).unsqueeze(-1), "expr_encoder.self_layers.0")
        e = linear(norm(e, "expr_encoder.self_layers.1").relu(), "expr_encoder.self_layers.4")
        e = linear(torch.cat((e, torch.zeros_like(e)), -1), "expr_encoder.shared_layers.0")
        kv = trans(g + e + w["pos_encoder.pe"][pos].squeeze(-2))
        cls = w["class_encoder.embedding.weight"].expand(len(pos), -1, -1).contiguous()
        emb = ct(cls, x_kv=kv)
        parts = [emb[:, 0]]
        for j, label in enumerate(h["classes"], 1):
            z = emb[:, j]
            prefix = "compressor."+label+"."
            if h["compress_class_dim"][label] < 8:
                parts.append(linear(z, prefix+"project_in"))
            else:
                for i in (0, 4):
                    z = linear(z, prefix+"encoder."+str(i))
                    z = norm(z, prefix+"encoder."+str(i+1)).relu()
                parts.append(linear(z, prefix+"fc_mu"))
        return torch.cat(parts, 1).float().cpu().numpy()

    def encode(x, genes, names, batch):
        lookup = {key: j for j, key in enumerate(genes)}
        cols = np.array([lookup.get(key, len(genes)) for key in vocab])
        from scipy.sparse import hstack, csr_matrix
        mat = hstack([x, csr_matrix((x.shape[0], 1))], format="csr")[:, cols]
        mat.sort_indices()
        print("Human gene overlap", (cols < len(genes)).sum(), len(cols), "shift", shift)
        assert (cols < len(genes)).sum() > 15000 and np.diff(mat.indptr).min() > 0
        n = 2000
        chunks = []
        for i in range(0, mat.shape[0], batch):
            block = mat[i:i+batch].toarray().astype("f")
            loc = np.empty((len(block), n), dtype=np.int64)
            for j, row in enumerate(block):
                nz = np.flatnonzero(row)
                if len(nz) >= n:
                    loc[j] = np.random.choice(nz, n, replace=False)
                else:
                    loc[j, :len(nz)] = nz
                    loc[j, len(nz):] = np.random.choice(np.flatnonzero(row == 0), n-len(nz), replace=False)
            val = np.take_along_axis(block, loc, axis=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                chunks.append(forward(torch.tensor(loc+shift, device="cuda"), torch.tensor(val, device="cuda")))
            if i // batch % 100 == 0:
                print(i, mat.shape[0])
        return np.concatenate(chunks)

    return encode
