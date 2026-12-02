import argparse
from scipy.optimize import fmin
from forager.foraging import forage
from forager.switch import *
from forager.cues import create_history_variables
from forager.utils import prepareData
#from forager.levy_foraging import *
from forager.all_foraging import *
import pandas as pd
import numpy as np
from scipy.optimize import fmin, minimize
import os, sys
from tqdm import tqdm
import warnings 
import zipfile
from joblib import Parallel, delayed
from itertools import product

warnings.simplefilter('ignore')

"""
Workflow: 
1. Evaluate data
    a. "Prepare Data" 
        - takes path of fluency list ; 

2. Select use case (lexical, switches, models) via --pipeline
    a. Lexical: returns similarity & frequency values for each word in fluency list
    b. Switches: returns switch values for each word in fluency list + lexical values
    c. Models: returns model outputs for each word in fluency list + lexical values + switch values
"""
# Global Variables

models = ['static','static_phon','dynamic','dynamic_phon','levy','levy_phon', 'all']
switch_methods = ['simdrop','multimodal','norms_associative','norms_categorical', 'delta', 'multimodaldelta', 'all']

#Methods
def retrieve_data(path, domain):
    """
    1. Verify that data path exists

    """
    if os.path.exists(path) == False:
        ex_str = "Provided path to data \"{path}\" does not exist. Please specify a proper path".format(path=path)
        raise Exception(ex_str)
    data = prepareData(path, domain)
    return data

def get_lexical_data(domain):

    animalnormspath =  'data/norms/animals_snafu_scheme_vocab.csv'
    foodnormspath =  'data/norms/foods_snafu_scheme_vocab.csv'
    similaritypath =  'data/lexical_data/' + domain + '/USE_semantic_matrix.csv'
    frequencypath =  'data/lexical_data/' + domain + '/USE_frequencies.csv'
    phonpath = 'data/lexical_data/' + domain + '/USE_phonological_matrix.csv'

    animalnorms = pd.read_csv(animalnormspath, encoding="unicode-escape")
    foodnorms = pd.read_csv(foodnormspath, encoding="unicode-escape")
    norms = [animalnorms, foodnorms]
    similarity_matrix = np.loadtxt(similaritypath,delimiter=',')
    frequency_list = np.array(pd.read_csv(frequencypath,header=None,encoding="unicode-escape")[1])
    phon_matrix = np.loadtxt(phonpath,delimiter=',')
    labels = pd.read_csv(frequencypath,header=None)[0].values.tolist()
    
    
    return norms, similarity_matrix, phon_matrix, frequency_list,labels


def calculate_switch(switch, fluency_list, semantic_similarity, phon_similarity, norms,domain, alpha = np.arange(0, 1.1, 0.1), rise = np.arange(0, 1.25, 0.25), fall = np.arange(0, 1.25, 0.25)):
    '''
    1. Check if specified switch model is valid
    2. Return set of switches, including parameter value, if required

    switch_methods = ['simdrop','multimodal','norms_associative', 'norms_categorical', 'delta','multimodaldelta','all']
    '''
    switch_names = []
    switch_vecs = []

    if switch not in switch_methods:
        ex_str = "Specified switch method is invalid. Switch method must be one of the following: {switch}".format(switch=switch_methods)
        raise Exception(ex_str)

    if switch == switch_methods[0] or switch == switch_methods[6]:
        switch_names.append(switch_methods[0])
        switch_vecs.append(switch_simdrop(fluency_list, semantic_similarity))

    if switch == switch_methods[1] or switch == switch_methods[6]:
        for i, a in enumerate(alpha):
            a = round(a, 1)
            switch_names.append('multimodal_alpha={alpha}'.format(alpha=a))
            switch_vecs.append(switch_multimodal(fluency_list, semantic_similarity, phon_similarity, a))

    if (switch == switch_methods[2] or switch == switch_methods[6]) and domain in ['animals','foods']:
        
        if domain == 'animals':
            switch_names.append("norms_associative")
            switch_vecs.append(switch_norms_associative(fluency_list,norms[0]))
        else:
            switch_names.append("norms_associative")
            switch_vecs.append(switch_norms_associative(fluency_list,norms[1]))
    
    if switch == switch_methods[3] or switch == switch_methods[6] and domain in ['animals','foods']:
        
        if domain == 'animals':
            switch_names.append("norms_categorical")
            switch_vecs.append(switch_norms_categorical(fluency_list,norms[0]))
        else:
            switch_names.append("norms_categorical")
            switch_vecs.append(switch_norms_categorical(fluency_list,norms[1]))

    if switch == switch_methods[4] or switch == switch_methods[6]:
        for i, r in enumerate(rise):
            for j, f in enumerate(fall):
                r = round(r, 1)
                f = round(f, 1)
                switch_names.append("delta_rise={rise}_fall={fall}".format(rise=r,fall=f))
                switch_vecs.append(switch_delta(fluency_list, semantic_similarity, r, f))
    
    if switch == switch_methods[5] or switch == switch_methods[6]:
        for i, a in enumerate(alpha):
            for i, r in enumerate(rise):
                for j, f in enumerate(fall):
                    # round a, r, f to 1 decimal places
                    a = round(a, 1)
                    r = round(r, 1)
                    f = round(f, 1)
                    switch_names.append("multimodaldelta_alpha={alpha}_rise={rise}_fall={fall}".format(alpha=a,rise=r,fall=f))
                    switch_vecs.append(switch_multimodaldelta(fluency_list, semantic_similarity, phon_similarity, r, f, a))

    return switch_names, switch_vecs
    
def run_lexical(data, domain):
    # Get Lexical Data needed for executing methods
    norms, similarity_matrix, phon_matrix, frequency_list, labels = get_lexical_data(domain)
    lexical_results = []
    for i, (subj, fl_list) in enumerate(tqdm(data)):
        history_vars = create_history_variables(fl_list, labels, similarity_matrix, frequency_list, phon_matrix)
        lexical_df = pd.DataFrame()
        lexical_df['Subject'] = len(fl_list) * [subj]
        lexical_df['Fluency_Item'] = fl_list
        lexical_df['Semantic_Similarity'] = history_vars[0]
        lexical_df['Frequency_Value'] = history_vars[2]
        lexical_df['Phonological_Similarity'] = history_vars[4]
        lexical_results.append(lexical_df)
    lexical_results = pd.concat(lexical_results,ignore_index=True)
    return lexical_results

def run_switches(data,switch_type, domain):
    norms, similarity_matrix, phon_matrix, frequency_list, labels = get_lexical_data(domain)
    switch_results = []
    for i, (subj, fl_list) in enumerate(tqdm(data)):
        history_vars = create_history_variables(fl_list, labels, similarity_matrix, frequency_list, phon_matrix)
        switch_names, switch_vecs = calculate_switch(switch_type, fl_list, history_vars[0], history_vars[4], norms, domain)
    
        switch_df = []
        for j, switch in enumerate(switch_vecs):
            df = pd.DataFrame()
            df['Subject'] = len(switch) * [subj]
            df['Fluency_Item'] = fl_list
            df['Switch_Value'] = switch
            df['Switch_Method'] = switch_names[j]
            switch_df.append(df)
    
        switch_df = pd.concat(switch_df, ignore_index=True)
        switch_results.append(switch_df)
    switch_results = pd.concat(switch_results, ignore_index=True)
    return switch_results


def fit_one_variant(subj, fl_list, freql, freqh, siml, simh, phonl, phonh, labels, variant_row, switchvecs=None):
    """
    Optimize all free parameters for a single Levy model variant (one row from CSV).
    Returns NLL, AIC, and BIC for this subject and model.
    """

    # --- 1. Identify which parameters to optimize based on the CSV row ---
    free_params = {}

    if variant_row["use_sem_local"]:   free_params["beta_sem_local"] = 1.0
    if variant_row["use_phon_local"]:  free_params["beta_phon_local"] = 1.0
    if variant_row["use_freq_local"]:  free_params["beta_freq_local"] = 1.0
    if variant_row["use_sem_global"]:  free_params["beta_sem_global"] = 1.0
    if variant_row["use_phon_global"]: free_params["beta_phon_global"] = 1.0
    if variant_row["use_freq_global"]: free_params["beta_freq_global"] = 1.0

    # Always include switching probability p and Levy alpha if model is Levy
    if variant_row["model_type"].startswith("levy"):
        free_params["p"] = 0.3
        free_params["alpha"] = 1.5

    # --- 2. Define objective function (negative log likelihood) ---
    def objective(x):
        # Update parameter dict dynamically
        pnames = list(free_params.keys())
        params = dict(zip(pnames, x))

        # --- Add boolean flags for all local/global cue types ---
        params["use_sem_local"]  = bool(variant_row["use_sem_local"])
        params["use_phon_local"] = bool(variant_row["use_phon_local"])
        params["use_freq_local"] = bool(variant_row["use_freq_local"])

        params["use_sem_global"]  = bool(variant_row["use_sem_global"])
        params["use_phon_global"] = bool(variant_row["use_phon_global"])
        params["use_freq_global"] = bool(variant_row["use_freq_global"])

        # --- Evaluate model ---
        nll = forage_model(
            model_type=variant_row["model_type"],
            switchvals=switchvecs,
            freql=freql,
            freqh=freqh,
            siml=siml,
            simh=simh,
            phonl=phonl,
            phonh=phonh,
            labels=labels,
            fluency_list=fl_list,
            params=params
        )
        # --- L2 regularization on beta parameters ---
        lambda_beta = 0.01
        for k, v in params.items():
            if "beta" in k:
                nll += lambda_beta * v**2

        return nll

    # --- 3. Optimize ---
    x0 = np.array(list(free_params.values()))
    bounds = [
        (-100, 100) if "beta" in k else       # allow modest negative betas
        (0.01, 0.99) if k == "p" else           # switching probability still between 0 and 1
        (1.01, 5.0)                              # Levy alpha
        for k in free_params
    ]

    res = minimize(objective, x0, bounds=bounds, method="L-BFGS-B")
    nll = res.fun
    k_params = len(free_params)
    n_obs = len(fl_list)

    # --- 4. Compute AIC, BIC ---
    AIC = 2 * k_params + 2 * nll
    BIC = k_params * np.log(n_obs) + 2 * nll

    optimized_values = res.x
    param_names = list(free_params.keys())
    optimized_params = dict(zip(param_names, optimized_values))

    return {
        "Subject": subj,
        "model_type": variant_row["model_type"],
        "n_params": k_params,
        "nll": nll,
        "AIC": AIC,
        "BIC": BIC,
        "success": res.success,
        **optimized_params  # include all optimized parameters
    }


def run_one_subject(subj, fl_list, variant_params_list, switch_type, domain, checkpoint_dir=None):
    # --- 1. Load lexical data ---
    norms, similarity_matrix, phon_matrix, frequency_list, labels = get_lexical_data(domain)

    # --- 2. Create history variables ---
    siml, simh, freql, freqh, phonl, phonh = create_history_variables(
        fl_list, labels, similarity_matrix, frequency_list, phon_matrix
    )

    # --- 3. Fit all model variants ---
    subj_results = []

    for variant_row in variant_params_list:
        # if model is levy or static then dont run loop over switchvecs
        if variant_row["model_type"].startswith("levy") or variant_row["model_type"].startswith("static"):
            switch_vecs = None    
            result = fit_one_variant(
                subj, fl_list, freql, freqh, siml, simh, phonl, phonh, labels, variant_row, switchvecs=switch_vecs
            )
            subj_results.append(result)
        else: # dynamic models
            switch_names, switch_vecs = calculate_switch(switch_type, fl_list, siml, phonl, norms, domain)
            for i, switchvec in enumerate(switch_vecs):
                #print("Fitting subject {subj}, model {model}, switch method {switch}".format(subj=subj, model=variant_row["model_type"], switch=switch_names[i]))
                result = fit_one_variant(
                    subj, fl_list, freql, freqh, siml, simh, phonl, phonh, labels, variant_row, switchvecs=switchvec
                )
                # add switch method name to result
                result["Switch_Method"] = switch_names[i]
                subj_results.append(result)

    # --- 3b. Fit null model (all betas = 0) ---

    # Provide fixed p and alpha values
    null_params = {
        "beta_sem_local": 0.0,
        "beta_phon_local": 0.0,
        "beta_freq_local": 0.0,
        "beta_sem_global": 0.0,
        "beta_phon_global": 0.0,
        "beta_freq_global": 0.0,
        "p": 0.5,
        "alpha": 2.0
    }

    # Run null model
    null_nll = forage_model(
        model_type="static",
        switchvals=None,
        freql=freql,
        freqh=freqh,
        siml=siml,
        simh=simh,
        phonl=phonl,
        phonh=phonh,
        labels=labels,
        fluency_list=fl_list,
        params=null_params
    )

    # Compute null model AIC/BIC
    n_params_null = 0  # betas are fixed at 0, p/alpha fixed → 0 free params
    n_obs = len(fl_list)
    null_AIC = 2 * n_params_null + 2 * null_nll
    null_BIC = n_params_null * np.log(n_obs) + 2 * null_nll

    subj_results.append({
        "Subject": subj,
        "model_type": "null",
        "n_params": n_params_null,
        "nll": null_nll,
        "AIC": null_AIC,
        "BIC": null_BIC,
        "success": True,
        **null_params
    })

    # --- 4. Convert results to DataFrame ---
    subj_df = pd.DataFrame(subj_results)

    # --- 5. Save checkpoint if requested ---
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_file = os.path.join(checkpoint_dir, f"subject_{subj}.csv")
        subj_df.to_csv(ckpt_file, index=False)

    return subj_df


def run_models(data, variant_params_list, switch_type, domain, n_jobs=-1, checkpoint_dir=None):
    """
    Run multiple subjects in parallel, fitting all model variants for each subject.

    Parameters
    ----------
    data : iterable of (subject_id, fluency_list) tuples
    variant_params_list : list of dicts, each dict = one model variant
    domain : str, lexical domain
    n_jobs : int, number of CPUs to use (-1 = all)
    checkpoint_dir : str, optional folder to save per-subject CSVs

    Returns
    -------
    df_final : pandas DataFrame, concatenated results for all subjects
    """

    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)

    # --- Worker function for a single subject ---
    def process_subject(subj, fl_list):
        ckpt_file = os.path.join(checkpoint_dir, f"subject_{subj}_{domain}.csv") if checkpoint_dir else None
        if ckpt_file and os.path.exists(ckpt_file):
            # Load checkpoint
            return pd.read_csv(ckpt_file)
        else:
            # Run all variants for this subject
            return run_one_subject(subj, fl_list, variant_params_list, switch_type, domain, checkpoint_dir)

    # --- Parallel processing ---
    results = Parallel(n_jobs=n_jobs)(
        delayed(process_subject)(subj, fl_list)
        for subj, fl_list in tqdm(data, desc="Processing Subjects")
    )

    # --- Concatenate results ---
    df_final = pd.concat(results, ignore_index=True)

    # --- Optional final save ---
    if checkpoint_dir:
        df_final.to_csv(os.path.join(checkpoint_dir, "final_results.csv"), index=False)

    return df_final


def indiv_desc_stats(lexical_results, switch_results = None):
    metrics = lexical_results[['Subject', 'Semantic_Similarity', 'Frequency_Value', 'Phonological_Similarity']]
    # replace first row of each subject with NaN for Semantic_Similarity and Phonological_Similarity
    metrics.loc[metrics.groupby('Subject').head(1).index, ['Semantic_Similarity', 'Phonological_Similarity']] = np.nan
    # ungroup the DataFrame
    metrics = metrics.reset_index(drop=True)
    # group the DataFrame by Subject and calculate the mean and standard deviation of each column
    grouped = metrics.groupby('Subject').agg(['mean', 'std'])
    grouped.columns = ['{}_{}'.format(col[0], col[1]) for col in grouped.columns]
    grouped.reset_index(inplace=True)
    num_items = lexical_results.groupby('Subject')['Fluency_Item'].size()
    grouped['#_of_Items'] = num_items[grouped['Subject']].values
    # create column for each switch method per subject and get number of switches, mean cluster size, and sd of cluster size for each switch method
    if switch_results is not None:
        # count the number of unique values in the Switch_Method column of the switch_results DataFrame
        n_rows = len(switch_results['Switch_Method'].unique())
        new_df = pd.DataFrame(np.nan, index=np.arange(len(grouped) * (n_rows)), columns=grouped.columns)

        # Insert the original DataFrame into the new DataFrame but repeat the value in 'Subject' column n_rows-1 times

        new_df.iloc[(slice(None, None, n_rows)), :] = grouped
        new_df['Subject'] = new_df['Subject'].ffill()

        switch_methods = []
        num_switches_arr = []
        cluster_size_mean = []
        cluster_size_sd = []
        for sub, fl_list in switch_results.groupby(["Subject", "Switch_Method"]):
            switch_method = sub[1]
            cluster_lengths = []
            num_switches = 0
            ct = 0
            for x in fl_list['Switch_Value'].values:
                ct += 1
                if x == 1:
                    num_switches += 1
                    ct = ct-1
                    cluster_lengths.append(ct)
                    ct = 1
            if ct != 0:
                cluster_lengths.append(ct)
            avg = sum(cluster_lengths) / len(cluster_lengths)
            sd = np.std(cluster_lengths)
            switch_methods.append(switch_method)
            num_switches_arr.append(num_switches)
            cluster_size_mean.append(avg)
            cluster_size_sd.append(sd)

        new_df['Switch_Method'] = switch_methods
        new_df['Number_of_Switches'] = num_switches_arr
        new_df['Cluster_Size_mean'] = cluster_size_mean
        new_df['Cluster_Size_std'] = cluster_size_sd
        grouped = new_df
        
    return grouped

def agg_desc_stats(switch_results, model_results=None):
    agg_df = pd.DataFrame()
    # get number of switches per subject for each switch method
    switches_per_method = {}
    for sub, fl_list in switch_results.groupby(["Subject", "Switch_Method"]):
        method = sub[1]
        if method not in switches_per_method:
            switches_per_method[method] = []
        if 1 in fl_list['Switch_Value'].values:
            switches_per_method[method].append(fl_list['Switch_Value'].value_counts()[1])
        else: 
            switches_per_method[method].append(0)
    agg_df['Switch_Method'] = switches_per_method.keys()
    agg_df['Switches_per_Subj_mean'] = [np.average(switches_per_method[k]) for k in switches_per_method.keys()]
    agg_df['Switches_per_Subj_SD'] = [np.std(switches_per_method[k]) for k in switches_per_method.keys()]
    
    if model_results is not None:
        betas = model_results.drop(columns=['Subject', 'Negative_Log_Likelihood_Optimized'])
        betas.drop(betas[betas['Model'] == 'forage_random_baseline'].index, inplace=True)
        grouped = betas.groupby('Model').agg(['mean', 'std'])
        grouped.columns = ['{}_{}'.format(col[0], col[1]) for col in grouped.columns]
        grouped.reset_index(inplace=True)

        # add a column to the grouped dataframe that contains the switch method used for each model
        grouped.loc[grouped['Model'].str.contains('static'), 'Model'] += ' none'
        # if the model name starts with 'forage_dynamic_', ''forage_phonologicaldynamicglobal_', 'forage_phonologicaldynamiclocal_', or 'forage_phonologicaldynamicswitch_', replace the second underscore with a space
        switch_models = ['forage_dynamic_', 'forage_phonologicaldynamicglobal_', 'forage_phonologicaldynamiclocal_', 'forage_phonologicaldynamicswitch_']
        for model in switch_models:
            # replace only the second underscore with a space
            grouped.loc[grouped['Model'].str.contains(model), 'Model'] = grouped.loc[grouped['Model'].str.contains(model), 'Model'].str.replace('_', ' ', 2)
            grouped.loc[grouped['Model'].str.contains("forage "), 'Model'] = grouped.loc[grouped['Model'].str.contains("forage "), 'Model'].str.replace(' ', '_', 1)
        
        # split the Model column on the space
        grouped[['Model', 'Switch_Method']] = grouped['Model'].str.rsplit(' ', n=1, expand=True)

        # merge the two dataframes on the Switch_Method column 
        agg_df = pd.merge(agg_df, grouped, how='outer', on='Switch_Method')


    return agg_df
 

parser = argparse.ArgumentParser(description='Execute Semantic Foraging Code.')
parser.add_argument('--data', type=str,  help='specifies path to fluency lists')
parser.add_argument('--pipeline',type=str, help='specifies which part of pipeline (lexical, switches, models) to execute')
parser.add_argument('--model', type=str, help='specifies foraging model to use')
parser.add_argument('--switch', type=str, help='specifies switch model to use')
parser.add_argument('--domain', type=str, help='specifies domain to use')

args = parser.parse_args()

if os.path.exists('output') == False:
    os.mkdir('output')

if args.data == None:
    parser.error("Please specify a data file for which you would like to run the forager pipeline for")

if args.pipeline == None:
    parser.error("Please specify which part of the forager pipeline you would like to execute for your data (e.g. \'lexical\', \'switches\',\'model\')")

args.data = os.path.join(os.getcwd(),args.data)
#oname = 'output/' + args.data.split('/')[-1].split('.')[0] + '_forager_results.zip'

output_dir = 'output'
file_name = args.domain + '_forager_results.zip'
oname = os.path.join(output_dir, file_name)


if args.pipeline == 'evaluate_data':
    data, replacement_df, processed_df = retrieve_data(args.data, args.domain)
    with zipfile.ZipFile(oname, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Save the first DataFrame as a CSV file inside the zip
        with zipf.open('evaluation_results.csv', 'w') as csvf:
            replacement_df.to_csv(csvf, index=False)

        # Save the second DataFrame as a CSV file inside the zip
        with zipf.open('processed_data.csv', 'w') as csvf:
            processed_df.to_csv(csvf, index=False)
        
        # Save vocab as a CSV file inside the zip
        with zipf.open('forager_vocab.csv', 'w') as csvf:
            vocabpath = 'data/lexical_data/' + args.domain + '/vocab.csv'
            vocab = pd.read_csv(vocabpath, encoding="unicode-escape")
            vocab.to_csv(csvf, index=False)

        print(f"File 'evaluation_results.csv' detailing the changes made to the dataset has been saved in '{oname}'")
        print(f"File 'processed_data.csv' containing the processed dataset used in the forager pipeline saved in '{oname}'")
        print(f"File 'forager_vocab.csv' containing the full vocabulary used by forager saved in '{oname}'")

elif args.pipeline == 'lexical':
    # Retrieve the Data for Getting Lexical Info
    data, replacement_df, processed_df = retrieve_data(args.data, args.domain)
    # Run subroutine for getting strictly the similarity & frequency values 
    lexical_results = run_lexical(data, args.domain)
    ind_stats = indiv_desc_stats(lexical_results)
    with zipfile.ZipFile(oname, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Save the first DataFrame as a CSV file inside the zip
        with zipf.open('evaluation_results.csv', 'w') as csvf:
            replacement_df.to_csv(csvf, index=False)

        # Save the second DataFrame as a CSV file inside the zip
        with zipf.open('processed_data.csv', 'w') as csvf:
            processed_df.to_csv(csvf, index=False)
        # Save vocab as a CSV file inside the zip
        with zipf.open('forager_vocab.csv', 'w') as csvf:
            vocabpath = 'data/lexical_data/' + args.domain + '/vocab.csv'
            vocab = pd.read_csv(vocabpath, encoding="unicode-escape")
            vocab.to_csv(csvf, index=False)
        # save lexical results
        with zipf.open('lexical_results.csv','w') as csvf:
            lexical_results.to_csv(csvf, index=False) 
        # save individual descriptive statistics
        with zipf.open('individual_descriptive_stats.csv', 'w') as csvf:
            ind_stats.to_csv(csvf, index=False)

        print(f"File 'evaluation_results.csv' detailing the changes made to the dataset has been saved in '{oname}'")
        print(f"File 'processed_data.csv' containing the processed dataset used in the forager pipeline saved in '{oname}'")
        print(f"File 'forager_vocab.csv' containing the full vocabulary used by forager saved in '{oname}'")
        print(f"File 'lexical_results.csv' containing similarity and frequency values of fluency list data saved in '{oname}'")
        print(f"File 'individual_descriptive_stats.csv' containing individual-level statistics saved in '{oname}'")

        
elif args.pipeline == 'switches':
    # Check if switches, then there is a switch method specified
    if args.switch == None:
        parser.error(f"Please specify a switch method (e.g. {switch_methods})")
    if args.switch not in switch_methods:
        parser.error(f"Please specify a proper switch method (e.g. {switch_methods})")
    # Run subroutine for getting strictly switch outputs 
    # Run subroutine for getting model outputs
    print("Checking Data ...")
    data, replacement_df, processed_df = retrieve_data(args.data, args.domain)
    print("Retrieving Lexical Data ...")
    lexical_results = run_lexical(data, args.domain)
    print("Obtaining Switch Designations ...")
    switch_results = run_switches(data,args.switch, args.domain)
    ind_stats = indiv_desc_stats(lexical_results, switch_results)
    agg_stats = agg_desc_stats(switch_results)
    with zipfile.ZipFile(oname, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Save the first DataFrame as a CSV file inside the zip
        with zipf.open('evaluation_results.csv', 'w') as csvf:
            replacement_df.to_csv(csvf, index=False)

        # Save the second DataFrame as a CSV file inside the zip
        with zipf.open('processed_data.csv', 'w') as csvf:
            processed_df.to_csv(csvf, index=False)
        
        # Save vocab as a CSV file inside the zip
        with zipf.open('forager_vocab.csv', 'w') as csvf:
            vocabpath = 'data/lexical_data/' + args.domain + '/vocab.csv'
            vocab = pd.read_csv(vocabpath, encoding="unicode-escape")
            vocab.to_csv(csvf, index=False)

        # save lexical results

        with zipf.open('lexical_results.csv','w') as csvf:
            lexical_results.to_csv(csvf, index=False) 
        
        # save switch results
        with zipf.open('switch_results.csv','w') as csvf:
            switch_results.to_csv(csvf, index=False) 

        # save individual descriptive statistics
        with zipf.open('individual_descriptive_stats.csv', 'w') as csvf:
            ind_stats.to_csv(csvf, index=False)
        
        # save aggregate descriptive statistics
        with zipf.open('aggregate_descriptive_stats.csv', 'w') as csvf:
            agg_stats.to_csv(csvf, index=False)

        print(f"File 'evaluation_results.csv' detailing the changes made to the dataset has been saved in '{oname}'")
        print(f"File 'processed_data.csv' containing the processed dataset used in the forager pipeline saved in '{oname}'")
        print(f"File 'forager_vocab.csv' containing the full vocabulary used by forager saved in '{oname}'")
        print(f"File 'lexical_results.csv' containing similarity and frequency values of fluency list data saved in '{oname}'")        
        print(f"File 'switch_results.csv' containing designated switch methods and switch values of fluency list data saved in '{oname}'")
        print(f"File 'individual_descriptive_stats.csv' containing individual-level statistics saved in '{oname}'")
        print(f"File 'aggregate_descriptive_stats.csv' containing the overall group-level statistics saved in '{oname}'")

elif args.pipeline == 'models':
    # Check for model and switch parameters
    if args.model == None:
        parser.error(f"Please specify a forager model (e.g. {models})")
    if args.model not in models:
        parser.error(f"Please specify a proper forager model (e.g. {models})")
    if args.switch == None:
        parser.error(f"Please specify a switch method (e.g. {switch_methods})")
    if args.switch not in switch_methods:
        parser.error(f"Please specify a proper switch method (e.g. {switch_methods})")
    # Run subroutine for getting model outputs
    print("Checking Data ...")
    data, replacement_df, processed_df = retrieve_data(args.data, args.domain)
    print("Retrieving Lexical Data ...")
    lexical_results = run_lexical(data, args.domain)
    # print("Obtaining Switch Designations ...")
    switch_results = run_switches(data,args.switch, args.domain)
    print("Running Forager Models...")
    # Read the CSV containing your model variants
    #variant_csv = pd.read_csv("levy_model_grid.csv")
    variant_csv = pd.read_csv("all_model_grid.csv")

    # Convert to a list of dicts (one per variant)
    variant_params_list = variant_csv.to_dict(orient="records")
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    forager_results = run_models(
        data=data,
        variant_params_list=variant_params_list,
        switch_type=args.switch,
        domain=args.domain,
        n_jobs=n_jobs,
        checkpoint_dir="checkpoints"
    )


    # ind_stats = indiv_desc_stats(lexical_results, switch_results)
    # agg_stats = agg_desc_stats(switch_results, forager_results)
    with zipfile.ZipFile(oname, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Save the first DataFrame as a CSV file inside the zip
        with zipf.open('evaluation_results.csv', 'w') as csvf:
            replacement_df.to_csv(csvf, index=False)

        # Save the second DataFrame as a CSV file inside the zip
        with zipf.open('processed_data.csv', 'w') as csvf:
            processed_df.to_csv(csvf, index=False)
        
        # Save vocab as a CSV file inside the zip
        with zipf.open('forager_vocab.csv', 'w') as csvf:
            vocabpath = 'data/lexical_data/' + args.domain + '/vocab.csv'
            vocab = pd.read_csv(vocabpath, encoding="unicode-escape")
            vocab.to_csv(csvf, index=False)
        # save lexical results
        with zipf.open('lexical_results.csv','w') as csvf:
            lexical_results.to_csv(csvf, index=False) 
        # save switch results
        with zipf.open('switch_results.csv','w') as csvf:
            switch_results.to_csv(csvf, index=False) 
        # save model results
        with zipf.open('model_results.csv','w') as csvf:
            forager_results.to_csv(csvf, index=False) 
        # # save individual descriptive statistics
        # with zipf.open('individual_descriptive_stats.csv', 'w') as csvf:
        #     ind_stats.to_csv(csvf, index=False)
        # # save aggregate descriptive statistics
        # with zipf.open('aggregate_descriptive_stats.csv', 'w') as csvf:
        #     agg_stats.to_csv(csvf, index=False)

        print(f"File 'evaluation_results.csv' detailing the changes made to the dataset has been saved in '{oname}'")
        print(f"File 'processed_data.csv' containing the processed dataset used in the forager pipeline saved in '{oname}'")
        print(f"File 'forager_vocab.csv' containing the full vocabulary used by forager saved in '{oname}'")
        print(f"File 'lexical_results.csv' containing similarity and frequency values of fluency list data saved in '{oname}'")
        print(f"File 'switch_results.csv' containing designated switch methods and switch values of fluency list data saved in '{oname}'")
        print(f"File 'model_results.csv' containing model level NLL results of provided fluency data saved in '{oname}'")
        print(f"File 'individual_descriptive_stats.csv' containing individual-level statistics saved in '{oname}'")
        print(f"File 'aggregate_descriptive_stats.csv' containing the overall group-level statistics saved in '{oname}'")

else:
    parser.error("Please specify a proper pipeline option (e.g. \'evaluate_data\', \'lexical\', \'switches\',\'models\')")


 
#### SAMPLE RUN CODE ####
## Sample execution to evaluate data file ##
# python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline evaluate_data

## Sample execution to obtain lexical metrics (semantic similarity, phonological similarity, frequency) ##
# python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline lexical

## Sample execution to obtain switch designations + lexical metrics (semantic similarity, phonological similarity, frequency) ##
## 'all' switch method will run all switch methods ##
## other possible arguments for --switch include: 'simdrop', 'multimodal', 'norms_associative','norms_categorical', 'delta' ##

# python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline switches --switch all

## Sample execution to obtain model results ##
## 'all' model will run all models ##
## other possible arguments for --model include: 'static', 'dynamic', 'pstatic', 'pdynamic' ##

# python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model all
