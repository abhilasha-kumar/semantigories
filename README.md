# Semantigories

## Repository Navigation
Within the main (*forager-semantigories*) folder, raw fluency lists can be found in */data/fluency_lists*. Lexical data for each category (including word frequencies, word embeddings, semantic matrices, and phonological matrices) used for model calculations can be found in */data/lexical_data*. Model outputs can be found in the */output/domain/* subfolders. Analysis scripts (R notebooks) can be found in */analysis*. Code for network generation can be found in */semantic_networks*.

## Running Scripts

To replicate the analysis scripts:

- Clone repository
- Download the complete *forager-semantigories* folder. Due to the size of the matrices and outputs, the complete folder is stored [here](https://drive.google.com/drive/folders/1KBLG0iRNf-pA6ET00JFuxxu7erDqnz_E?usp=sharing) on Google Drive.
- Replace the *forager-semantigories* folder in the repository with the complete folder.
- Run semantigories_main_analysis.Rmd
