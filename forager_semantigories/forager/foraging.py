import numpy as np


class forage:
    ''' 
    Class Description: 
        Forage class model to execute static and dynamic models of Semantic Foraging, including based models 
        proposed in Hills TT, Jones MN, Todd PM(2012) and  Hills TT, Todd PM, Jones MN (2015). Includes 
        phonological extensions proposed by (Insert Abhilasha's paper)

    Current Supported Methods: 
        model_static: The static model follows the implementation mentioned in "Modeling the search process" 
            section of  Hills TT, Jones MN, Todd PM(2012). As explained, the static model uses the same set of
            cues over the entire retrieval interval, effectively ignoring patchy structure of the environment.
        
        model_dynamic: The dynamic model follows the implementation mentioned in "Modeling the search process" 
            section of  Hills TT, Jones MN, Todd PM(2012). As explained, the dynamic model exploits the patchy 
            structure of memory, switching from patch to patch by changing contents of the memory probe where
            local-to-global transitions occur

        model_static_phon: The phonological static model is an extension of the static model, where the phonological
            similarity cue is included in the memory probe

        model_dynamic_phon: The phonological dynamic model is an extension of the dynamic model, where the phonological 
            similarity cue is included in the memory probe, in either solely local, global, or in both local and global
            transitions
    '''

    def model_static(beta, freql, freqh, siml, simh):
        '''
        Static Foraging Model following proposed approach in Hills, T. T., Jones, M. N., & Todd, P. M. (2012).
            Optimal Foraging in Semantic Memory.

             
            Args: 
                beta (tuple, size: 2): saliency parameter(s) encoding (beta_frequency, beta_semantic).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L): frequency history list of containing frequency value list up 
                    to current point.
                siml (list, size: L): similarity list containing similarity value of corresponding items
                simh (list, size: L): similarity history list of containing similarity value list up 
                    to current point.

            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0

        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            else:    
                # if not first item then its probability is based on its similarity to prev item AND frequency
                # P of item based on frequency and similarity
                numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)

        return ct
    
    def model_levy(beta, freql, freqh, siml, simh, p_jump, alpha, labels, fluency_list):
        '''
        Lévy Foraging Model: mixture of static cue-based rule and Lévy jump rule.
        Static probabilities are computed on a log scale for numerical stability.

        Args: 
            beta (tuple, size: 2): saliency parameter(s) encoding (beta_frequency, beta_semantic).
            freql (list, size: L): frequency list containing frequency value of corresponding items.
            freqh (list, size: L): frequency history list up to current point.
            siml (list, size: L): similarity list containing similarity value of corresponding items.
            simh (list, size: L): similarity history list up to current point.
            p_jump (float): probability of jump (0–1).
            alpha (float): Pareto/Lévy exponent (heavier tails when closer to 1).

        Returns: 
            ct (np.float): negative log-likelihood to be minimized in parameter fit.
        '''
        ct = 0
        L = len(freql)

        # Clip inputs
        freql = np.clip(freql, 1e-3, None)
        siml  = np.clip(siml, 1e-3, None)
        
        for k in range(L):
            # --- static cue-based rule ---
            if k == 0:
                log_numrat = beta[0] * np.log(freql[k])
                freqh_k = np.clip(np.array(freqh[k]), 1e-3, None)
                log_denrat = np.log(np.sum(freqh_k ** beta[0]))
            else:
                log_numrat = beta[0] * np.log(freql[k]) + beta[1] * np.log(siml[k])
                freqh_k = np.clip(np.array(freqh[k]), 1e-3, None)
                simh_k  = np.clip(np.array(simh[k]), 1e-3, None)
                
                # log-sum-exp for denominator
                log_values = beta[0]*np.log(freqh_k) + beta[1]*np.log(simh_k)
                max_val = np.max(log_values)
                log_denrat = max_val + np.log(np.sum(np.exp(log_values - max_val)))
                
            p_static = np.exp(log_numrat - log_denrat)
            p_static = np.clip(p_static, 1e-12, 1.0)  # ensure no zero probability

            # --- semantic Lévy jump ---
            if k == 0:
                p_jump_rule = 1.0 / len(freqh[k])
            else:
                distances = 1.0 - np.clip(np.array(simh[k]), 1e-6, None)
                pareto_weights = distances ** (alpha - 1)
                pareto_weights /= pareto_weights.sum()
                observed_item_idx = labels.index(fluency_list[k])
                p_jump_rule = pareto_weights[observed_item_idx]
                p_jump_rule = np.clip(p_jump_rule, 1e-12, 1.0)

            # --- Mixture ---
            p_mix = (1 - p_jump) * p_static + p_jump * p_jump_rule
            p_mix = np.clip(p_mix, 1e-12, 1.0)

            ct += -np.log(p_mix)

        return ct


    def diagnose_levy_stepwise(beta, freql, freqh, siml, simh, p_jump, alpha):
        """
        Compute stepwise contributions of static and jump probabilities for a semantic Lévy model.
        
        Returns:
            p_static_list: static probability for observed item at each step
            p_jump_list: jump probability for observed item at each step
            p_mix_list: mixture probability for observed item at each step
        """
        L = len(freql)
        p_static_list = []
        p_jump_list = []
        p_mix_list = []

        for k in range(L):
            # --- static component ---
            if k == 0:
                numrat = pow(freql[k], beta[0])
                denrat = sum(pow(freqh[k], beta[0]))
            else:
                numrat = pow(freql[k], beta[0]) * pow(siml[k], beta[1])
                denrat = sum(pow(freqh[k], beta[0]) * pow(simh[k], beta[1]))
            p_static = numrat / denrat
            p_static_list.append(p_static)

            # --- semantic jump ---
            if k == 0:
                p_jump_rule = 1.0 / len(freqh[k])
            else:
                distances = 1.0 - np.array(simh[k])
                distances = np.clip(distances, 1e-6, None)
                pareto_weights = distances ** (-(1 + alpha))
                pareto_weights /= pareto_weights.sum()
                p_jump_rule = pareto_weights[k]
            p_jump_list.append(p_jump_rule)

            # --- mixture ---
            p_mix = (1 - p_jump) * p_static + p_jump * p_jump_rule
            p_mix_list.append(p_mix)

        return p_static_list, p_jump_list, p_mix_list

        
    def model_dynamic(beta, freql, freqh, siml, simh, switchvals):
        ''' 
        Dynamic Foraging Model based on Hills, T. T., Jones, M. N., & Todd, P. M. (2012).
            Optimal Foraging in Semantic Memory.

            Description: This model computes the likelihood of each given item in the fluency list based 
            on two cues: semantic similarity (local)  and frequency (global). The likelihood is computed
            based on the product of semantic similarity and frequency until a switch is detected, at which 
            point the likelihood is computed based on frequency (with the exception of the first item, whose 
            likelihood is computed based on frequency).

            Args: 
                beta (tuple, size: 2): saliency parameter(s) encoding (beta_frequency, beta_semantic).
                freql (list, size: L): frequency list obtained via create_history_variables
                freqh (list, size: L arrays of size N): frequency history list obtained via create_history_variables
                siml (list, size: L ): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N ): similarity history list obtained via create_history_variables
                switchvals (list, size: L ): list of switch values for each item in the fluency list.
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0

        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            elif switchvals[k]==1: ## "dip" based on sim-drop
                # If similarity dips, P of item is based on frequency 
                numrat = pow(freql[k],beta[0]) 
                denrat = sum(pow(freqh[k],beta[0]))

            else:    
                # if not first item then its probability is based on its similarity to prev item AND frequency
                # P of item based on frequency and similarity
                numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)

        return ct

    def model_static_phon(beta, freql, freqh, siml, simh, phonl, phonh):
        '''
            Description: 
                This model is an adapted version of static foraging model proposed by Hills, T. T., Jones, M. N., & Todd, P. M. (2012)
                that incorporates phonological similarity. This model computes the likelihood of each given item 
                in the fluency list based on three cues: semantic similarity, phonological similarity, and frequency.             
            Args: 
                beta (tuple, size: 3): saliency parameter(s) encoding (beta_frequency, beta_semantic, beta_phon).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L arrays of size N): frequency history list of containing frequency value list up to current point.
                siml (list, size: L): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N): similarity history list obtained via create_history_variables
                phonl (list, size: L): phonological similarity list obtained via create_history_variables
                phonh (list, size: ): phonological cue history list obtained via create_history_variables
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0

        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))            
            else:    
                numrat = pow(freql[k],beta[0]) * pow(phonl[k],beta[2]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(phonh[k],beta[2])* pow(simh[k],beta[1]))

            ct += - np.log(numrat/denrat)

        return ct

    def model_dynamic_phon(beta, freql, freqh, siml, simh, phonl, phonh, switchvals, phoncue):
        '''
            Description: 
                This model is an adapted version of dynamic foraging model proposed by Hills, T. T., Jones, M. N., & Todd, P. M. (2012)
                that incorporates phonological similarity in three different ways. This model computes the likelihood of each given item 
                in the fluency list based  on three cues: semantic similarity (local), phonological similarity (local/global/switch), and frequency (global). 
                Depending on the value of phoncue, the likelihood is computed based on a combination of semantic similarity,
                phonological similarity, and frequency. 
                - If phoncue is "local", then the likelihood is computed based on semantic similarity, phonological similarity, and frequency 
                    until a switch is detected at which point the likelihood is computed based on only frequency
                - If phoncue is "global", then the likelihood is computed based on all three cues during both non-switch transitions, and based on frequency
                    and phonological similarity for switch transitions.
                - If phoncue is "switch", then the likelihood is computed based on phonological similarity and frequency during switch transitions
                    and only based on semantic similarity and frequency during non-switch transitions
            
            Args: 
                beta (tuple, size: 3): saliency parameter(s) encoding (beta_frequency, beta_semantic, beta_phon).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L arrays of size N): frequency history list of containing frequency value list up to current point.
                siml (list, size: L): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N): similarity history list obtained via create_history_variables
                switchvals (list, size: L): list of switch values at given item in fluency list
                phonl (list, size: L): phonological similarity list obtained via create_history_variables
                phonh (list, size: ): phonological cue history list obtained via create_history_variables
                phoncue (str): Determines how to use phonological cue: "global", "local", or "switch"
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
            Raises:
                Exception: if phoncue is not one of the three options ("global", "local", or "switch")
        '''
        if phoncue not in ["global","local","switch"]:
            raise Exception("To use dynamic phonological cue, you must pass a valid parameter value from possible list of values: ['global','local','switch']")

        ct = 0

        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            elif switchvals[k]==1: # a switch has been detected
                if phoncue in ["global","switch"]:
                    numrat = pow(freql[k],beta[0]) * pow(phonl[k],beta[2]) 
                    denrat = sum(pow(freqh[k],beta[0]) * pow(phonh[k],beta[2]) )
                else:
                    numrat = pow(freql[k],beta[0]) 
                    denrat = sum(pow(freqh[k],beta[0]))

            else:    
                if phoncue in ["local","global"]:
                    numrat = pow(freql[k],beta[0])*pow(phonl[k],beta[2])*pow(siml[k],beta[1])
                    denrat = sum(pow(freqh[k],beta[0])*pow(phonh[k],beta[2])*pow(simh[k],beta[1]))
                else:
                    numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                    denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)

        return ct



    def model_static_report(beta, freql, freqh, siml, simh):
        '''
        Static Foraging Model following proposed approach in Hills, T. T., Jones, M. N., & Todd, P. M. (2012).
            Optimal Foraging in Semantic Memory.

             
            Args: 
                beta (tuple, size: 2): saliency parameter(s) encoding (beta_frequency, beta_semantic).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L): frequency history list of containing frequency value list up 
                    to current point.
                siml (list, size: L): similarity list containing frequency value of corresponding items
                simh (list, size: L): similarity history list of containing similarity value list up 
                    to current point.

            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0
        nll_vec = []
        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            else:    
                # if not first item then its probability is based on its similarity to prev item AND frequency
                # P of item based on frequency and similarity
                numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)
            nll_vec.append(- np.log(numrat/denrat))

        return ct, nll_vec
    
    def model_levy_report(beta, freql, freqh, siml, simh, p_jump, alpha, labels, fluency_list):
        '''
        Levy Model report function with log-scaled static probabilities.
        
        Args: 
            beta (tuple, size: 2): saliency parameters (beta_frequency, beta_semantic)
            freql (list of floats): frequency list for current items
            freqh (list of arrays): frequency history for each item
            siml (list of floats): similarity list for current items
            simh (list of arrays): similarity history for each item
            p_jump (float): jump probability
            alpha (float): Pareto/Lévy exponent

        Returns: 
            ct (float): negative log-likelihood
            nll_vec (list): negative log-likelihood per step (static component only)
        '''
        ct = 0
        L = len(freql)
        nll_vec = []

        for k in range(L):
            # --- log-scaled static cue-based rule ---
            if k == 0:
                log_numrat = beta[0] * np.log(freql[k] + 1e-8)
                log_denrat = np.log(np.sum((np.array(freqh[k]) + 1e-8) ** beta[0]))
            else:
                log_numrat = beta[0] * np.log(freql[k] + 1e-8) + beta[1] * np.log(siml[k] + 1e-8)
                log_denrat = np.log(np.sum((np.array(freqh[k]) + 1e-8) ** beta[0] *
                                        (np.array(simh[k]) + 1e-8) ** beta[1]))

            p_static = np.exp(log_numrat - log_denrat)

            # --- semantic Lévy jump ---
            if k == 0:
                p_jump_rule = 1.0 / len(freqh[k])
            else:
                distances = 1.0 - np.array(simh[k])
                distances = np.clip(distances, 1e-6, None)
                pareto_weights = distances ** (alpha-1)
                pareto_weights /= pareto_weights.sum()
                # find index of the actual observed item in simh[k]
                # assuming freql[k] corresponds to the observed item
                observed_item_idx = labels.index(fluency_list[k])
                p_jump_rule = pareto_weights[observed_item_idx]

            # --- Mixture ---
            p_mix = (1 - p_jump) * p_static + p_jump * p_jump_rule

            # Accumulate negative log-likelihood
            ct += -np.log(p_mix + 1e-12)
            # Stepwise nll for static component (log-scaled)
            nll_vec.append(- (log_numrat - log_denrat))

        return ct, nll_vec


        
    def model_dynamic_report(beta, freql, freqh, siml, simh, switchvals):
        ''' 
        Dynamic Foraging Model based on Hills, T. T., Jones, M. N., & Todd, P. M. (2012).
            Optimal Foraging in Semantic Memory.

            Description: This model computes the likelihood of each given item in the fluency list based 
            on two cues: semantic similarity (local)  and frequency (global). The likelihood is computed
            based on the product of semantic similarity and frequency until a switch is detected, at which 
            point the likelihood is computed based on frequency (with the exception of the first item, whose 
            likelihood is computed based on frequency).

            Args: 
                beta (tuple, size: 2): saliency parameter(s) encoding (beta_frequency, beta_semantic).
                freql (list, size: L): frequency list obtained via create_history_variables
                freqh (list, size: L arrays of size N): frequency history list obtained via create_history_variables
                siml (list, size: L ): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N ): similarity history list obtained via create_history_variables
                switchvals (list, size: L ): list of switch values for each item in the fluency list.
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0
        nll_vec = []
        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            elif switchvals[k]==1: ## "dip" based on sim-drop
                # If similarity dips, P of item is based on frequency 
                numrat = pow(freql[k],beta[0]) 
                denrat = sum(pow(freqh[k],beta[0]))

            else:    
                # if not first item then its probability is based on its similarity to prev item AND frequency
                # P of item based on frequency and similarity
                numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)
            nll_vec.append(- np.log(numrat/denrat))

        return ct, nll_vec

    def model_static_phon_report(beta, freql, freqh, siml, simh, phonl, phonh):
        '''
            Description: 
                This model is an adapted version of static foraging model proposed by Hills, T. T., Jones, M. N., & Todd, P. M. (2012)
                that incorporates phonological similarity. This model computes the likelihood of each given item 
                in the fluency list based on three cues: semantic similarity, phonological similarity, and frequency.             
            Args: 
                beta (tuple, size: 3): saliency parameter(s) encoding (beta_frequency, beta_semantic, beta_phon).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L arrays of size N): frequency history list of containing frequency value list up to current point.
                siml (list, size: L): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N): similarity history list obtained via create_history_variables
                phonl (list, size: L): phonological similarity list obtained via create_history_variables
                phonh (list, size: ): phonological cue history list obtained via create_history_variables
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
        '''
        ct = 0
        nll_vec = []
        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))            
            else:    
                numrat = pow(freql[k],beta[0]) * pow(phonl[k],beta[2]) * pow(siml[k],beta[1])
                denrat = sum(pow(freqh[k],beta[0]) * pow(phonh[k],beta[2])* pow(simh[k],beta[1]))

            ct += - np.log(numrat/denrat)
            nll_vec.append(- np.log(numrat/denrat))

        return ct, nll_vec

    def model_dynamic_phon_report(beta, freql, freqh, siml, simh, phonl, phonh, switchvals, phoncue):
        '''
            Description: 
                This model is an adapted version of dynamic foraging model proposed by Hills, T. T., Jones, M. N., & Todd, P. M. (2012)
                that incorporates phonological similarity in three different ways. This model computes the likelihood of each given item 
                in the fluency list based  on three cues: semantic similarity (local), phonological similarity (local/global/switch), and frequency (global). 
                Depending on the value of phoncue, the likelihood is computed based on a combination of semantic similarity,
                phonological similarity, and frequency. 
                - If phoncue is "local", then the likelihood is computed based on semantic similarity, phonological similarity, and frequency 
                    until a switch is detected at which point the likelihood is computed based on only frequency
                - If phoncue is "global", then the likelihood is computed based on all three cues during both switch and non-switch transitions
                - If phoncue is "switch", then the likelihood is computed based on phonological similarity and frequency during switch transitions
                    and only based on semantic similarity and frequency during non-switch transitions
            
            Args: 
                beta (tuple, size: 3): saliency parameter(s) encoding (beta_frequency, beta_semantic, beta_phon).
                freql (list, size: L): frequency list containing frequency value of corresponding items.
                freqh (list, size: L arrays of size N): frequency history list of containing frequency value list up to current point.
                siml (list, size: L): semantic similarity list obtained via create_history_variables
                simh (list, size: L arrays of size N): similarity history list obtained via create_history_variables
                switchvals (list, size: L): list of switch values at given item in fluency list
                phonl (list, size: L): phonological similarity list obtained via create_history_variables
                phonh (list, size: ): phonological cue history list obtained via create_history_variables
                phoncue (str): Determines how to use phonological cue: "global", "local", or "switch"
            Returns: 
                ct (np.float): negative log-likelihood to be minimized in parameter fit 
            Raises:
                Exception: if phoncue is not one of the three options ("global", "local", or "switch")
        '''
        if phoncue not in ["global","local","switch"]:
            raise Exception("To use dynamic phonological cue, you must pass a valid parameter value from possible list of values: ['global','local','switch']")

        ct = 0
        nll_vec = []

        for k in range(0, len(freql)):
            if k == 0:
                # P of item based on frequency alone (freq of this item / freq of all items)
                numrat = pow(freql[k],beta[0])
                denrat = sum(pow(freqh[k],beta[0]))
            
            elif switchvals[k]==1: # a switch has been detected
                if phoncue in ["global","switch"]:
                    numrat = pow(freql[k],beta[0]) * pow(phonl[k],beta[2]) 
                    denrat = sum(pow(freqh[k],beta[0]) * pow(phonh[k],beta[2]) )
                else:
                    numrat = pow(freql[k],beta[0]) 
                    denrat = sum(pow(freqh[k],beta[0]))

            else:    
                if phoncue in ["local","global"]:
                    numrat = pow(freql[k],beta[0])*pow(phonl[k],beta[2])*pow(siml[k],beta[1])
                    denrat = sum(pow(freqh[k],beta[0])*pow(phonh[k],beta[2])*pow(simh[k],beta[1]))
                else:
                    numrat = pow(freql[k],beta[0]) * pow(siml[k],beta[1])
                    denrat = sum(pow(freqh[k],beta[0]) * pow(simh[k],beta[1]))
                
            ct += - np.log(numrat/denrat)
            nll_vec.append(- np.log(numrat/denrat))

        return ct, nll_vec
