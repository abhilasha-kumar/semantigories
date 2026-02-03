import numpy as np

# -------------------------
# Local probability function
# -------------------------
import numpy as np
from scipy.special import logsumexp

def compute_plocal(k, freql, freqh, siml=None, simh=None, phonl=None, phonh=None, params=None):
    """
    Local (within-cluster) sampling probability using log-space computation.
    Incorporates frequency, semantic, and phonological cues depending on flags.
    Each active cue has its own beta parameter.
    Handles negative betas and avoids numerical instability.
    """
    if params is None:
        params = {}

    # --- Cue usage flags ---
    use_sem  = params.get("use_sem_local", False) and (siml is not None) and (k > 0)
    use_phon = params.get("use_phon_local", False) and (phonl is not None)
    use_freq = params.get("use_freq_local", False) and (freql is not None)

    # --- Local beta weights (default 1.0 if not used) ---
    beta_sem  = params.get("beta_sem_local", 1.0)
    beta_phon = params.get("beta_phon_local", 1.0)
    beta_freq = params.get("beta_freq_local", 1.0)

    # --- Compute log-values for numerator ---
    log_num = 0.0
    if use_freq:
        log_num += beta_freq * np.log(np.clip(freql[k], 1e-12, None))
    if use_sem:
        log_num += beta_sem * np.log(np.clip(siml[k], 1e-12, None))
    if use_phon:
        log_num += beta_phon * np.log(np.clip(phonl[k], 1e-12, None))

    # --- Compute log-values for denominator using all candidate items ---
    n_candidates = len(freqh[k])
    log_den = np.zeros(n_candidates, dtype=float)

    if use_freq:
        log_den += beta_freq * np.log(np.clip(np.array(freqh[k], dtype=float), 1e-12, None))
    if use_sem:
        log_den += beta_sem * np.log(np.clip(np.array(simh[k], dtype=float), 1e-12, None))
    if use_phon:
        log_den += beta_phon * np.log(np.clip(np.array(phonh[k], dtype=float), 1e-12, None))

    # --- Normalize using log-sum-exp for numerical stability ---
    log_p_local = log_num - logsumexp(log_den)
    p_local = np.clip(np.exp(log_p_local), 1e-12, 1.0)

    return p_local

# -------------------------
# Global probability function
# -------------------------
def compute_pglobal(k, freql, freqh, siml=None, simh=None, phonl=None, phonh=None,
                    labels=None, fluency_list=None, params=None):
    """
    Global (after switch) sampling probability using num/den structure.
    Separate beta weights for frequency, semantic, and phonology.
    """
    if params is None:
        params = {}

    # --- Cue usage flags ---
    use_sem  = params.get("use_sem_global", False) and simh is not None
    use_phon = params.get("use_phon_global", False) and phonh is not None
    use_freq = params.get("use_freq_global", False) and freqh is not None

    # --- Beta weights ---
    beta_freq = params.get("beta_freq_global", 1.0)
    beta_sem  = params.get("beta_sem_global", 1.0)
    beta_phon = params.get("beta_phon_global", 1.0)

    # --- Clip values to prevent log(0) or overflow ---
    sem_vals  = np.clip(np.array(simh[k], dtype=float), 1e-6, 1 - 1e-6) if use_sem else np.ones_like(np.array(freqh[k], dtype=float))
    phon_vals = np.clip(np.array(phonh[k], dtype=float), 1e-6, 1 - 1e-6) if use_phon else np.ones_like(sem_vals)
    freq_vals = np.clip(np.array(freqh[k], dtype=float), 1e-6, None) if use_freq else np.ones_like(sem_vals)

    # --- Compute log contributions for denominator ---
    log_freq = beta_freq * np.log(freq_vals) if use_freq else np.zeros_like(freq_vals)
    log_sem  = beta_sem  * np.log(sem_vals)  if use_sem  else np.zeros_like(freq_vals)
    log_phon = beta_phon * np.log(phon_vals) if use_phon else np.zeros_like(freq_vals)

    # Combine in log-space to avoid numerical instability
    log_weights = log_freq + log_sem + log_phon

    # Normalize using log-sum-exp for denominator
    log_weights -= logsumexp(log_weights)

    # Convert back to linear space
    weights = np.exp(log_weights)

    # --- Probability of observed item ---
    label_to_idx = {word: i for i, word in enumerate(labels)}
    observed_idx = label_to_idx[fluency_list[k]]

    return np.clip(weights[observed_idx], 1e-12, 1.0)


def compute_p(k, freql, freqh, siml=None, simh=None, phonl=None, phonh=None,
              labels=None, fluency_list=None, params=None, mode="local"):
    """
    Compute sampling probability in either 'local' or 'global' mode using log-space computation.
    Avoids overflow and underflow while allowing flexible cue weighting (frequency, semantic, phonology).
    
    Parameters
    ----------
    k : int
        Index of current item in fluency_list
    freql, freqh : lists/arrays
        Frequency values for the local and candidate sets.
    siml, simh, phonl, phonh : lists/arrays or None
        Semantic and phonological similarities (local and candidate sets).
    labels, fluency_list : lists
        Vocabulary list and produced sequence for indexing the observed response.
    params : dict
        Dictionary containing beta weights and flags for cue inclusion.
        Expected keys: 'use_sem_<mode>', 'use_phon_<mode>', 'use_freq_<mode>', and 'beta_*_<mode>'
    mode : str
        Either "local" or "global" — determines which parameter set and cues to use.
    """

    if params is None:
        params = {}

    assert mode in ["local", "global"], "mode must be 'local' or 'global'"

    # --- Cue usage flags ---
    use_sem  = params.get(f"use_sem_{mode}", False)  
    use_phon = params.get(f"use_phon_{mode}", False) 
    use_freq = params.get(f"use_freq_{mode}", False) 

    # --- Select appropriate beta weights ---
    beta_sem  = params.get(f"beta_sem_{mode}", 1.0)
    beta_phon = params.get(f"beta_phon_{mode}", 1.0)
    beta_freq = params.get(f"beta_freq_{mode}", 1.0)

    # --- Compute log-values for numerator ---
    log_num = 0.0
    if use_freq:
        log_num += beta_freq * np.log(np.clip(freql[k], 1e-12, None))
    if use_sem:
        log_num += beta_sem * np.log(np.clip(siml[k], 1e-12, 1 - 1e-6))
    if use_phon:
        log_num += beta_phon * np.log(np.clip(phonl[k], 1e-12, 1 - 1e-6))

    # --- Compute log-values for denominator using all candidate items ---
    n_candidates = len(freqh[k])
    log_den = np.zeros(n_candidates, dtype=float)

    if use_freq:
        log_den += beta_freq * np.log(np.clip(np.array(freqh[k], dtype=float), 1e-12, None))
    if use_sem:
        log_den += beta_sem * np.log(np.clip(np.array(simh[k], dtype=float), 1e-12, 1 - 1e-6))
    if use_phon:
        log_den += beta_phon * np.log(np.clip(np.array(phonh[k], dtype=float), 1e-12, 1 - 1e-6))

    # --- Normalize using log-sum-exp for numerical stability ---
    log_p = log_num - logsumexp(log_den)
    p = np.clip(np.exp(log_p), 1e-12, 1.0)

    return p

# -------------------------
# Levy-specific global probability
# -------------------------

def compute_pglobal_levy(k, simh, phonh=None, freqh=None, labels=None, fluency_list=None, params=None):
    if params is None:
        params = {}

    alpha = params.get("alpha", 1.5)

    # --- Cue usage flags ---
    use_sem  = params.get("use_sem_global", False) and simh is not None
    use_phon = params.get("use_phon_global", False) and phonh is not None
    use_freq = params.get("use_freq_global", False) and freqh is not None

    # --- Global beta weights ---
    beta_sem  = params.get("beta_sem_global", 1.0)
    beta_phon = params.get("beta_phon_global", 1.0)
    beta_freq = params.get("beta_freq_global", 1.0)

    # --- Extract and clip cue values ---
    sem_vals  = np.clip(np.array(simh[k], dtype=float), 1e-6, 1 - 1e-6) if use_sem else np.ones_like(np.array(simh[k], dtype=float))
    phon_vals = np.clip(np.array(phonh[k], dtype=float), 1e-6, 1 - 1e-6) if use_phon else np.ones_like(sem_vals)
    freq_vals = np.clip(np.array(freqh[k], dtype=float), 1e-6, None) if use_freq else np.ones_like(sem_vals)

    # --- Convert cues to log distances (avoid overflow in power) ---
    log_sem_dist  = beta_sem  * np.log1p(-sem_vals) if use_sem else np.zeros_like(sem_vals)
    log_phon_dist = beta_phon * np.log1p(-phon_vals) if use_phon else np.zeros_like(sem_vals)
    log_freq_dist = -beta_freq * np.log(freq_vals)   if use_freq else np.zeros_like(sem_vals)

    # --- Combine in log-space ---
    log_combined = log_sem_dist + log_phon_dist + log_freq_dist

    # --- Lévy weighting in log-space ---
    log_weights = -(1.0 + alpha) * log_combined
    log_weights -= logsumexp(log_weights)
    weights = np.exp(log_weights)

    # --- Probability of observed item ---
    label_to_idx = {word: i for i, word in enumerate(labels)}
    observed_idx = label_to_idx[fluency_list[k]]
    return np.clip(weights[observed_idx], 1e-12, 1.0)



# -------------------------
# Switch probability
# -------------------------
def compute_pswitch(model_type,switchvals, k, simh=None, params=None):
    """
    Probability of switching (jumping) at step k.
    """
    if params is None:
        params = {}

    if k == 0:
        return 0.0  # first item cannot switch

    if model_type.startswith("levy"):
        return params.get("p", 0.3)
    
    elif model_type.startswith("dynamic"):
        return float(switchvals[k])

    elif model_type.startswith("static") or switchvals is None:
        return 0.0

    elif model_type.startswith("scent"):
        lam = params.get("lambda", 0.5)
        N   = params.get("N", 10)
        T   = params.get("T", None)

        sims = np.array(simh[k])
        mean_sim = np.mean(np.sort(sims)[-N:]) if N else np.mean(sims)
        
        # Continuous graded switch value
        if T is None:
            # Scale similarity 0–1 so low similarity → higher scent_val
            scent_val = 1.0 - mean_sim
        else:
            # Scale relative to threshold, clipped to [0,1]
            scent_val = np.clip((T - mean_sim) / T, 0.0, 1.0)

        P_switch = np.exp(-lam * (1 - scent_val))  # exponentiated decay
        return np.clip(P_switch, 0.0, 1.0)

    else:
        raise Exception(f"Unknown model_type: {model_type}")

# -------------------------
# Unified forage model
# -------------------------
def forage_model(model_type, switchvals, freql, freqh, siml=None, simh=None,
                 phonl=None, phonh=None, labels=None,
                 fluency_list=None, params=None):
    """
    Unified wrapper for all foraging models.
    Domain-agnostic version with auto-scaling and stability for all inputs.
    """

    if params is None:
        params = {}

    ct = 0.0
    L = len(freql)

    # --- Pre-normalize and clip all cues ---


    def safe_scale(x, name):
        """
        Scales or clips input arrays safely depending on cue type.
        - Semantic/phonological cues (0–1): clipped to [1e-6, 1.0]
        - Frequency cues (log 1–4, with some .0001 defaults): replace tiny values with floor (1.0)
        """
        if x is None:
            return None

        x = np.array(x, dtype=float)

        if "sim" in name or "phon" in name:
            return np.clip(x, 1e-6, 1.0)

        if "freq" in name:
            # Replace missing defaults with minimum plausible value (e.g., 1.0)
            x[x < 0.5] = 1.0
            return np.clip(x, 1e-6, None)

        return np.clip(x, 1e-6, 1.0)



    freql = safe_scale(freql, "freql")
    freqh = [safe_scale(f, "freqh") for f in freqh]
    siml  = safe_scale(siml, "siml") if siml is not None else None
    simh  = [safe_scale(s, "simh") for s in simh] if simh is not None else None
    phonl = safe_scale(phonl, "phonl") if phonl is not None else None
    phonh = [safe_scale(p, "phonh") for p in phonh] if phonh is not None else None

    for k in range(L):
        # --- probability of switching ---
        P_switch = compute_pswitch(model_type, switchvals, k, simh, params)

        # --- local probability ---
        #P_local = compute_plocal(k, freql, freqh, siml, simh, phonl, phonh, params)
        P_local = compute_p(k, freql, freqh, siml, simh, phonl, phonh, labels, fluency_list, params, mode="local")

        # --- global probability ---
        if model_type.startswith("levy"):
            P_global = compute_pglobal_levy(
                k, simh, phonh, freqh, labels, fluency_list, params
            )
        else:
            #P_global = compute_pglobal(k, freql, freqh, siml, simh, phonl, phonh, labels, fluency_list, params)
            P_global = compute_p(k, freql, freqh, siml, simh, phonl, phonh, labels, fluency_list, params, mode="global")

        # --- mixture probability ---
        p_mix = (1 - P_switch) * P_local + P_switch * P_global

        # --- numerical safety ---
        if not np.isfinite(p_mix) or p_mix <= 0:
            p_mix = 1e-12

        ct += -np.log(p_mix)

    return ct

