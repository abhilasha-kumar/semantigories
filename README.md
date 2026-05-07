# Semantigories

## Overview
This repository contains the data and code for the paper "Semantigories: A large-scale investigation of form-meaning interactions and category-level differences in semantic memory search" by [Abhilasha Kumar](https://abhilashak.weebly.com/), [Channing Hambric](https://channinghambric.github.io/), [Larry Zhang](https://www.larryzhang.io/), and [Michael Jones](https://psych.indiana.edu/directory/faculty/jones-michael.html). 

The paper investigates how form-meaning interactions (i.e., the relationship between a word's sound and its meaning) influence semantic memory search across different categories. The repository includes raw fluency lists, lexical data, model outputs, analysis scripts, and code for network generation.

## Data Access

Due to the size of the matrices and outputs, the complete folder is stored [here](https://drive.google.com/drive/folders/1eEgxCRkJmV55uEoInpvmPHY4mcboXBHa?usp=sharing) on Google Drive.

- Download the `forager-semantigories` folder from the Google Drive link above.
- Add the `forager-semantigories` folder to the main directory.

## Repository Navigation

- Within the main (`forager-semantigories`) folder:
    - Raw fluency lists can be found in `/data/fluency_lists`. 
    - Lexical data for each category (including word frequencies, word embeddings, semantic matrices, and phonological matrices) used for model calculations can be found in `/data/lexical_data`. 
    - Model outputs can be found in the `/output/domain/` subfolders. 
- Analysis scripts (R notebooks) can be found in `analysis/`.
- Code for network generation can be found in `semantic_networks/`.
