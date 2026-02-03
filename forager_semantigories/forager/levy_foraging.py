import numpy as np

def compute_prob(beta, freql_k, freqh_k, siml_k=None, simh_k=None, phonl_k=None, phonh_k=None, use_sem=True, use_phon=False):
    """
    Generic probability computation for one step.
    Controlled by switches: use_sem, use_phon.
    Uses log-sum-exp and consistent clipping.
    """
    # clip
    freql_k = np.clip(freql_k, 1e-3, None)
    freqh_k = np.clip(np.array(freqh_k), 1e-3, None)

    if use_sem and siml_k is not None:
        siml_k = np.clip(siml_k, 1e-3, None)
        simh_k = np.clip(np.array(simh_k), 1e-3, None)
    if use_phon and phonl_k is not None:
        phonl_k = np.clip(phonl_k, 1e-3, None)
        phonh_k = np.clip(np.array(phonh_k), 1e-3, None)

    # numerator
    log_num = beta[0] * np.log(freql_k)
    if use_sem:  log_num += beta[1] * np.log(siml_k)
    if use_phon: log_num += beta[2] * np.log(phonl_k)

    # denominator (log-sum-exp)
    log_values = beta[0]*np.log(freqh_k)
    if use_sem:  log_values += beta[1]*np.log(simh_k)
    if use_phon: log_values += beta[2]*np.log(phonh_k)

    max_val = np.max(log_values)
    log_den = max_val + np.log(np.sum(np.exp(log_values - max_val)))

    p = np.exp(log_num - log_den)
    return np.clip(p, 1e-12, 1.0)


def forage_model(model_type, beta, freql, freqh, siml=None, simh=None,
                phonl=None, phonh=None, switchvals=None, p_jump=None,
                alpha=None, labels=None, fluency_list=None, phoncue=None):
    """
    Unified wrapper for different foraging models.

    Args:
        model_type (str): Which model to run.
            Options: 'static', 'static_phon', 'dynamic', 'dynamic_phon',
                    'levy', 'levy_phon'.
        beta (tuple): Saliency parameters.
        freql, freqh (list): Frequencies of items and histories.
        siml, simh (list, optional): Semantic similarities.
        phonl, phonh (list, optional): Phonological similarities.
        switchvals (list, optional): Switch indicators for dynamic models.
        p_jump (float, optional): Jump probability for levy models.
        alpha (float, optional): Lévy exponent for levy models.
        labels, fluency_list (list, optional): Used for jumps in levy models.
        phoncue (str, optional): 'local', 'global', 'switch' for dynamic_phon.

    Returns:
        ct (float): Negative log-likelihood.
    """
    if model_type == "static":
        ct = 0.0
        for k in range(len(freql)):
            p = compute_prob(beta, freql[k], freqh[k],
                            siml_k=siml[k] if k>0 else None,
                            simh_k=simh[k] if k>0 else None,
                            use_sem=(k>0),
                            use_phon=False)
            ct += -np.log(p)
        return ct

    elif model_type == "static_phon":
        ct = 0.0
        for k in range(len(freql)):
            p = compute_prob(beta, freql[k], freqh[k],
                            siml_k=siml[k] if k>0 else None,
                            simh_k=simh[k] if k>0 else None,
                            phonl_k=phonl[k] if k>0 else None,
                            phonh_k=phonh[k] if k>0 else None,
                            use_sem=(k>0),
                            use_phon=(k>0))
            ct += -np.log(p)
        return ct

    elif model_type == "dynamic":
        ct = 0.0
        for k in range(len(freql)):
            use_sem = switchvals[k]==0 and k>0
            p = compute_prob(beta, freql[k], freqh[k],
                            siml_k=siml[k] if use_sem else None,
                            simh_k=simh[k] if use_sem else None,
                            use_sem=use_sem,
                            use_phon=False)
            ct += -np.log(p)
        return ct

    elif model_type == "dynamic_phon":
        if phoncue not in ["local","global","switch"]:
            raise Exception("Invalid phoncue for dynamic_phon")
        ct = 0.0
        for k in range(len(freql)):
            use_sem = (switchvals[k]==0 and k>0) or phoncue in ["local","global"]
            use_phon = (switchvals[k]==0 and phoncue in ["local","global"]) or (switchvals[k]==1 and phoncue in ["switch","global"])
            p = compute_prob(beta, freql[k], freqh[k],
                            siml_k=siml[k] if use_sem else None,
                            simh_k=simh[k] if use_sem else None,
                            phonl_k=phonl[k] if use_phon else None,
                            phonh_k=phonh[k] if use_phon else None,
                            use_sem=use_sem,
                            use_phon=use_phon)
            ct += -np.log(p)
        return ct

    elif model_type == "levy":
        ct = 0.0
        L = len(freql)
        for k in range(L):
            p_static = compute_prob(beta, freql[k], freqh[k],
                                    siml_k=siml[k] if k>0 else None,
                                    simh_k=simh[k] if k>0 else None,
                                    use_sem=(k>0), use_phon=False)
            # Jump
            if k == 0:
                p_jump_rule = 1.0 / len(freqh[k])
            else:
                distances = 1.0 - np.clip(np.array(simh[k]), 1e-6, None)
                pareto_weights = distances ** (alpha - 1)
                pareto_weights /= pareto_weights.sum()
                observed_item_idx = labels.index(fluency_list[k])
                p_jump_rule = np.clip(pareto_weights[observed_item_idx], 1e-12, 1.0)
            # Mixture
            p_mix = (1-p_jump)*p_static + p_jump*p_jump_rule
            ct += -np.log(np.clip(p_mix,1e-12,1.0))
        return ct

    elif model_type == "levy_phon":
        ct = 0.0
        L = len(freql)
        for k in range(L):
            p_static = compute_prob(beta, freql[k], freqh[k],
                                    siml_k=siml[k] if k>0 else None,
                                    simh_k=simh[k] if k>0 else None,
                                    phonl_k=phonl[k] if k>0 else None,
                                    phonh_k=phonh[k] if k>0 else None,
                                    use_sem=(k>0), use_phon=(k>0))
            # Jump using sem*phon
            if k == 0:
                p_jump_rule = 1.0 / len(freqh[k])
            else:
                sem_dist = 1.0 - np.clip(np.array(simh[k]),1e-6,None)
                phon_dist = 1.0 - np.clip(np.array(phonh[k]),1e-6,None)
                combined_dist = sem_dist * phon_dist
                pareto_weights = combined_dist ** (alpha - 1)
                pareto_weights /= pareto_weights.sum()
                observed_item_idx = labels.index(fluency_list[k])
                p_jump_rule = np.clip(pareto_weights[observed_item_idx], 1e-12, 1.0)
            # Mixture
            p_mix = (1-p_jump)*p_static + p_jump*p_jump_rule
            ct += -np.log(np.clip(p_mix,1e-12,1.0))
        return ct

    else:
        raise Exception(f"Unknown model_type: {model_type}")
