# HiCLOGO
HiCLOGO is a self-supervised, graph-based method for scHi-C imputation. 
It models each cell’s intra-chromosomal contacts as a graph and learns to impute missing interactions using a denoising “mask-and-recover” objective. 
HiCLOGO integrates a cell-shared static genomic blueprint with a cell-specific dynamic cellular state, 
producing imputed contact matrices and cell embeddings for downstream analysis.Applications include:

- scHi-C imputation with preserved cell-to-cell differences
- cell embeddings for clustering and classification
- TAD boundary and insulation score quantification
- structure–function analysis with paired scRNA-seq data

<img src="figs/HiCLOGO.png">
<p align="center">Framework of HiCLOGO.</p>

requirements
- python==3.9.23
- torch==2.1.2
- torch-geometric==2.6.1
- numpy==1.23.0
- pandas==2.3.2

## Tutorials

### Configs
Config files are stored within each dataset directory under data/<dataset_name>/. For example:
- data/LiMCA/config.JSON
- data/Ramani/config.JSON

### Data Process

For datasets such as 4DN and Ramani et al., the raw input is a scHi-C interaction table (data.txt) containing the following fields: cell_id, chrom1, pos1, chrom2, pos2, count. For other datasets including Nagano et al., LiMCA, sn-m3C-seq, and HiRES, we use interaction files in an allValidPairs-like format, constructed by converting the processed data released by the original studies into the same standardized representation.

We provide a set of preprocessing scripts (01_data_process_*.py) to convert raw scHi-C interaction files into the unified input format required by HiCLOGO. Running these scripts generates intra-chromosomal interaction files at a fixed resolution, including data.npy (with columns cell_id, chrom, bin1, bin2) and the corresponding weight.npy (contact counts/weights). In addition, the scripts output per-cell, per-chromosome graphs before and after random down-sampling, together with the associated cell-level global features.

```
python 01_data_process_Ramnai.py
```

### Train
```
python 02_train.py --dataset Ramnai --cuda 0 --start 0 --end 1
```
Arguments:
- `--dataset` dataset name used for training (must match a folder under data/, e.g., Ramani)
- `--cuda` GPU device id
- `--start` starting chromosome index to train (0-based, inclusive)
- `--end` ending chromosome index to train (0-based, inclusive)

Trained model checkpoints and log files are saved to the temp_dir specified in the corresponding dataset config file.

### Inference
This script loads the trained HiCLOGO model and performs imputation on the specified chromosomes, producing enhanced intra-chromosomal contact matrices as well as the corresponding bin-level latent representations.
```
python 03_impute.py --dataset Ramnai --cuda 0 --start 0 --end 1
```
Outputs, including the imputed contact matrices and bin-level latent embeddings, are saved under:
temp_dir/imputed_result/ (where temp_dir is defined in the dataset config file).





