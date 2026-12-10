"""Spectral diagnostics of the retained tokens."""
import torch
import statistics

def spectral_metrics(matrix, tail_start=32):
    eigenvalues = torch.linalg.eigvalsh(matrix.double().T @ matrix.double()).clamp_min(0.)
    eigenvalues = eigenvalues.flip(0)
    total = eigenvalues.sum()
    if total <= 0.:
        raise RuntimeError("Zero spectral energy")
    p = eigenvalues / total
    entropy = -(p * p.clamp_min(1e-300).log()).sum()
    tail = p[tail_start:]
    mass = tail.sum()
    conditional = tail / mass.clamp_min(1e-300)
    return {"effective_rank": float(entropy.exp()),
            "participation_rank": float(1. / p.square().sum()),
            "tail_mass_after32": float(mass),
            "tail_entropy_contribution": float(-(tail * tail.clamp_min(1e-300).log()).sum()),
            "tail_conditional_entropy": float(-(conditional * conditional.clamp_min(1e-300).log()).sum())}


def retained_spectra(base, visual, selection):
    values = base[-1][1][0].index_select(-2, visual).double()
    rms = values.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    descriptor = (values / rms[:, None, None]).permute(1, 0, 2).reshape(visual.numel(), -1)
    lookup = {int(position): i for i, position in enumerate(visual.tolist())}
    results = {}
    for method, positions in selection.items():
        local = torch.tensor([lookup[p] for p in positions if p in lookup], dtype=torch.long)
        scopes = {"V_descriptor_512": spectral_metrics(descriptor.index_select(0, local))}
        selected_visual = visual.index_select(0, local)
        for name, kv_index in (("K_head_mean", 0), ("V_head_mean", 1)):
            per_layer = []
            for layer in base:
                states = layer[kv_index][0].index_select(-2, selected_visual).double()
                eigenvalues = torch.linalg.eigvalsh(states.transpose(-1, -2) @ states).clamp_min(0.).flip(-1)
                total = eigenvalues.sum(-1, keepdim=True)
                if (total <= 0.).any():
                    raise RuntimeError("Zero K/V head spectral energy")
                p = eigenvalues / total
                entropy = -(p * p.clamp_min(1e-300).log()).sum(-1)
                tail = p[:, 32:]
                mass = tail.sum(-1)
                conditional = tail / mass.clamp_min(1e-300)[:, None]
                per_layer.append({
                    "effective_rank": float(entropy.exp().mean()),
                    "participation_rank": float((1. / p.square().sum(-1)).mean()),
                    "tail_mass_after32": float(mass.mean()),
                    "tail_entropy_contribution": float(-(tail * tail.clamp_min(1e-300).log()).sum(-1).mean()),
                    "tail_conditional_entropy": float(-(conditional * conditional.clamp_min(1e-300).log()).sum(-1).mean()),
                })
            scopes[name] = {key: statistics.mean(layer[key] for layer in per_layer) for key in per_layer[0]}
        results[method] = scopes
    return results


