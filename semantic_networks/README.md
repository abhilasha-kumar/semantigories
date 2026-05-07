# Instructions for Generating U-INVITE Semantic Networks, Calculating Network Metrics, and Producing Visualizations

The following steps will guide you through processing raw fluency lists, estimating semantic networks with U-INVITE, and calculating and visualizing network properties for each category.

---

### 1. Prepare Fluency List Data

First, convert the original fluency lists to a format compatible with network estimation:

```bash
python snafuize_fluency.py
```

This script processes the raw fluency lists and outputs structured files needed for subsequent analysis.

---

### 2. Threshold Lists by Length

For each semantic category (e.g., "animals", "beach", etc.), you need to apply a minimum list-length threshold. Run:

```bash
python apply_threshold.py <category>
```

_Example:_
```bash
python apply_threshold.py animals
```

This step filters out all fluency lists with fewer than 8 responses, retaining only longer lists for analysis. The resulting thresholded file is saved in a directory named `fluency_lists_snafu_thresholded/` in the semantic_networks folder.

---

### 3. Correct List Formatting

For each category, run:

```bash
python correct_fluency_lists.py <category>
```

_Example:_
```bash
python correct_fluency_lists.py animals
```

This step further processes and formats the thresholded data so it is ready for network estimation, using the same correction logic of the `forager` package. This saves the corrected data to the folder `fluency_lists_snafu_corrected/`

---

### 4. Estimate U-INVITE Networks

Once the above steps are complete for a category, estimate its semantic network by running:

```bash
python estimate_networks_final.py <category>
```

_Example:_
```bash
python estimate_networks_final.py animals
```

This procedure generates a weighted adjacency matrix for the estimated semantic network using the U-INVITE algorithm, and saves it (it is currently set to save into a directory called  `estimated_networks_final/` in the semantic_networks folder).

**Repeat steps 2–4 for all subject categories you wish to analyze.**

---

### 5. Calculate Network Statistics and Visualize Networks

After all the above scripts have been executed for each category, run:

```bash
python calculate_stats.py
```

This script computes various network metrics (e.g., modularity, clustering coefficient, average path length) for each estimated network.

To visualize the resulting networks, run:

```bash
python plot_networks.py
```

This script generates and saves visual representations of each network.

---

### Summary Table

| Step | Script                                | Purpose                                       |
|------|---------------------------------------|-----------------------------------------------|
| 1    | snafuize_fluency.py                   | Convert raw fluency lists                     |
| 2    | apply_threshold.py <category>         | Filter lists based on length                  |
| 3    | correct_fluency_lists.py <category>   | Further format thresholded lists              |
| 4    | estimate_networks_final.py <category> | Estimate networks with U-INVITE               |
| 5    | calculate_stats.py                    | Compute metrics for all networks              |
|      | plot_networks.py                      | Visualize all networks                        |

Make sure to run Steps 2–4 for **each category**, and Steps 1 (snafuize data), 5 (metrics and visualization) only once.

If you have additional questions about categories or script options, refer to the script headers or documentation therein.