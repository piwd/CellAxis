"""Extract named protein or molecule vectors before fitting Flow."""

import numpy as np


def esm2_embeddings(
    sequences, model_name="esm2_t33_650M_UR50D", batch_size=8, device=None
):
    """Return {perturbation: vector} from {perturbation: protein_sequence}."""
    import esm
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model = model.to(device).eval()
    converter = alphabet.get_batch_converter()
    items, result = list(sequences.items()), {}
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            _, _, tokens = converter(batch)
            representation = model(tokens.to(device), repr_layers=[model.num_layers])[
                "representations"
            ][model.num_layers]
            for i, (name, sequence) in enumerate(batch):
                result[str(name)] = (
                    representation[i, 1 : len(sequence) + 1]
                    .float()
                    .mean(0)
                    .cpu()
                    .numpy()
                )
    return result


def molformer_embeddings(
    smiles,
    model_name="ibm-research/MoLFormer-XL-both-10pct",
    batch_size=32,
    device=None,
):
    """Return {perturbation: vector} from {perturbation: SMILES}."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name, deterministic_eval=True, trust_remote_code=True
    )
    model = model.to(device).eval()
    items, result = list(smiles.items()), {}
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            inputs = tokenizer(
                [value for _, value in batch], padding=True, return_tensors="pt"
            ).to(device)
            vectors = model(**inputs).pooler_output.float().cpu().numpy()
            for (name, _), vector in zip(batch, vectors):
                result[str(name)] = np.asarray(vector, dtype=np.float32)
    return result
