"""
Fine-tuning can degrade performance—causing overfitting, lost generality, format regression, or hallucinated shortcuts—when training data is noisy, contradictory, too small/repetitive, or trained for too many epochs or too high a learning rate. Always compare post-FT validation metrics and out-of-distribution (OOD) tests against the un-tuned baseline.

Attributes / Fields: baseline_score, ft_score, ood_score, overfit_gap, label_noise_rate.

Methods: compute_degradation(), check_ood_drop(), audit_contradictions(), select_best_checkpoint().

Parameters: n_epochs, learning_rate_multiplier, val_split, max_allowed_drop.
"""
# Approach 6: Diagnostic check detecting regression after fine-tuning
def diagnose_ft_outcome(baseline_acc, ft_id_acc, ft_ood_acc, max_ood_drop=0.05):
    id_gain = ft_id_acc - baseline_acc
    ood_delta = ft_ood_acc - baseline_acc
    regressed = (id_gain < 0) or (ood_delta < -max_ood_drop)
    return {
        "id_gain": round(id_gain, 4),
        "ood_delta": round(ood_delta, 4),
        "regressed": regressed,
        "action": "rollback_or_lower_lr_and_epochs" if regressed else "keep_model",
    }

print(diagnose_ft_outcome(baseline_acc=0.84, ft_id_acc=0.91, ft_ood_acc=0.71))