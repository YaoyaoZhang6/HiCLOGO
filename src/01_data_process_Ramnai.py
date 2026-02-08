from torch_geometric.data import Data
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
import os
import pandas as pd
import math
from scipy.sparse import coo_matrix
from sklearn.decomposition import PCA, TruncatedSVD
import argparse
import json
import numpy as np
import torch as th
from tqdm import tqdm
from functools import partial
from multiprocessing import Pool

def generate_chrom_start_end(config, processed_data_dir):
    genome_reference_path = config['genome_reference_path']
    chrom_list = config['chrom_list']
    res = config['resolution']

    chrom_size = pd.read_table(genome_reference_path, sep="\t", header=None)
    chrom_size.columns = ['chrom', 'size']
    chrom_start_end = np.zeros((len(chrom_list), 2), dtype='int')
    for i, chrom in enumerate(chrom_list):
        size = chrom_size[chrom_size['chrom'] == chrom]
        size = size['size'][size.index[0]]
        n_bin = int(math.ceil(size / res))
        chrom_start_end[i, 1] = chrom_start_end[i, 0] + n_bin
        if i + 1 < len(chrom_list):
            chrom_start_end[i + 1, 0] = chrom_start_end[i, 1]

    np.save(os.path.join(processed_data_dir, "chrom_start_end.npy"), chrom_start_end)


def data2triplets(config, data, chrom_start_end):
    # fetch info from config
    res = config['resolution']
    chrom_list = config['chrom_list']

    pos1 = np.array(data['pos1'])
    pos2 = np.array(data['pos2'])
    bin1 = np.floor(pos1 / res).astype('int')
    bin2 = np.floor(pos2 / res).astype('int')

    chrom1, chrom2 = np.array(data['chrom1'].values), np.array(data['chrom2'].values)
    cell_id = np.array(data['cell_id'].values).astype('int')
    count = np.array(data['count'].values)

    del data

    new_chrom1 = np.ones_like(bin1, dtype='int') * -1
    new_chrom2 = np.ones_like(bin1, dtype='int') * -1
    for i, chrom in enumerate(tqdm(chrom_list)):
        mask = (chrom1 == chrom)
        new_chrom1[mask] = i
        # Make the bin id for chromosome 2 starts at the end of the chromosome 1, etc...
        bin1[mask] += chrom_start_end[i, 0]
        mask = (chrom2 == chrom)
        new_chrom2[mask] = i
        bin2[mask] += chrom_start_end[i, 0]

    # Exclude the chromosomes that showed in the data but are not selected.
    data = np.stack([cell_id, new_chrom1, new_chrom2, bin1, bin2], axis=-1)
    mask = (data[:, 1] >= 0) & (data[:, 2] >= 0)
    count = count[mask]
    data = data[mask]
    bin1, bin2 = data[:, 3], data[:, 4]
    new_bin1 = np.minimum(bin1, bin2)
    new_bin2 = np.maximum(bin1, bin2)
    data[:, 3] = new_bin1
    data[:, 4] = new_bin2

    unique, inv, unique_counts = np.unique(data, axis=0, return_inverse=True, return_counts=True)
    new_count = np.zeros_like(unique_counts, dtype='float32')
    for i, iv in enumerate(inv):
        new_count[iv] += count[i]

    return unique, new_count


def process_raw(config, processed_data_dir):
    print("Generating chrom_start_end...")
    generate_chrom_start_end(config, processed_data_dir)

    raw_dir = config['raw_dir']

    chrom_start_end = np.load(os.path.join(processed_data_dir, "chrom_start_end.npy"))
    data = pd.read_table(os.path.join(raw_dir, "data.txt"), sep="\t")
    unique, new_count = data2triplets(config, data, chrom_start_end)

    intra_contacts = unique[:, 1] == unique[:, 2]

    intra_data = unique[intra_contacts]
    intra_count = new_count[intra_contacts]
    intra_data = intra_data[:, [0, 1, 3, 4]]

    np.save(os.path.join(processed_data_dir, "data.npy"), intra_data, allow_pickle=True)
    np.save(os.path.join(processed_data_dir, "weight.npy"), intra_count.astype('float32'), allow_pickle=True)


def negsample(n, size, pos):
    if size == 0:
        return th.tensor([[], []])

    pos = set([tuple(x) for x in pos.numpy().T])
    neg = []
    while len(neg) < size:
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        if i > j:
            i, j = j, i
        if (i, j) not in pos and i != j:
            neg.append((i, j))
    return th.tensor(neg).T

def prepare_data(config, processed_data_dir, c=0, neg_num=5):
    raw_dir = config['raw_dir']
    drop_ratio = config['drop_ratio'] / 100.

    data = np.load(os.path.join(processed_data_dir, 'data.npy'))
    chr_start_end = np.load(os.path.join(processed_data_dir, 'chrom_start_end.npy'))
    weight_all = np.load(os.path.join(processed_data_dir, 'weight.npy'))

    label_path = os.path.join(raw_dir, 'label_info.pickle')
    if os.path.exists(label_path):
        label = pd.read_pickle(label_path)['cell type']
    else:
        label = np.zeros(max(data[:, 0]) + 1)

    start = chr_start_end[c][0]
    end = chr_start_end[c][1]
    bin_num = end - start
    mask = (data[:, 2] != data[:, 3])
    x = th.from_numpy(data[mask])
    weight = th.from_numpy(weight_all[mask])
    t, sp = th.unique(x[:, 0], return_counts=True)
    sp = sp.tolist()
    weight = th.split(weight, sp)
    cells = th.split(x, sp)

    # symmetrical
    x_diag = th.from_numpy(data[~mask])
    weight_diag = th.from_numpy(weight_all[~mask])
    t_diag, sp_diag = th.unique(x_diag[:, 0], return_counts=True)
    sp_diag = sp_diag.tolist()
    weight_diag = th.split(weight_diag, sp_diag)  # 长度为620  表示每个细胞的互作
    cells_diag = th.split(x_diag, sp_diag)

    target_path = os.path.join(processed_data_dir, str(config['drop_ratio']))

    # 筛选有空值的
    cidx_my_i = []
    for i in range(len(cells)):
        flag = True
        for j in range(len(config['chrom_list'])):
            if cells[i][cells[i][:, 1] == j].shape[0] == 0:
                flag = False
                break
        if flag == True:
            cidx_my_i.append(i)
    cells = [cells[i] for i in cidx_my_i]
    weight = [weight[i] for i in cidx_my_i]
    label = [label[i] for i in cidx_my_i]

    # symmetrical
    cells_diag = [cells_diag[i] for i in cidx_my_i]
    weight_diag = [weight_diag[i] for i in cidx_my_i]

    for i in range(len(cells)):
        mask = cells[i][:, 1] == c
        cells[i] = cells[i][mask]
        weight[i] = weight[i][mask]

    # symmetrical
    for i in range(len(cells_diag)):
        mask = cells_diag[i][:, 1] == c
        cells_diag[i] = cells_diag[i][mask]
        weight_diag[i] = weight_diag[i][mask]

    class cellset(Dataset):
        def __init__(self, x, w, l, cells_diag, weight_diag):
            super(Dataset, self).__init__()
            self.x = x
            self.w = w
            self.l = l
            self.cells_diag = cells_diag
            self.weight_diag = weight_diag

        def __len__(self):
            return len(self.x)

        def __getitem__(self, idx):
            x = self.x[idx]
            w = self.w[idx]
            l = self.l[idx]
            cells_diag = self.cells_diag[idx]
            weight_diag = self.weight_diag[idx]

            tmp = Data()
            if x.shape[0] == 0:
                tmp.edge_index = th.tensor([[], []])
            else:
                tmp.edge_index = th.stack((x[:, 2] - start, x[:, 3] - start))

            tmp.edge_index_neg = negsample(bin_num, neg_num * tmp.edge_index.shape[1], tmp.edge_index)  # test_neg 边为0.5

            # symmetrical
            if x.shape[0] == 0 & cells_diag.shape[0] == 0:
                tmp.edge_index_diag = th.tensor([[], []])
            else:
                edge_index = th.stack((x[:, 2] - start, x[:, 3] - start))
                edge_index_diag = th.stack((cells_diag[:, 2] - start, cells_diag[:, 3] - start))
                tmp.edge_index_diag = th.cat((edge_index, edge_index_diag), dim=1)

            tmp.num_nodes = bin_num
            tmp.edge_attr = w
            tmp.label = l

            # symmetrical
            tmp.edge_attr_diag = th.cat((w, weight_diag), dim=0)

            tmp.emask = th.rand(tmp.edge_index.shape[1])

            tmp.drop_ratio = drop_ratio

            train_pos = tmp.edge_index[:, tmp.emask > drop_ratio]
            tmp.train_pos = train_pos
            tmp.train_pos_attr = w[tmp.emask > drop_ratio]

            val_pos = tmp.edge_index[:, (tmp.emask <= drop_ratio)]
            tmp.val_pos = val_pos
            tmp.val_pos_attr = w[tmp.emask <= drop_ratio]

            edge_index_diag = th.stack((cells_diag[:, 2] - start, cells_diag[:, 3] - start))
            tmp.train_pos_diag = th.cat((train_pos, edge_index_diag), dim=1)
            # 对称的
            tmp.edge_attr_pos_diag = th.cat((w[tmp.emask > tmp.drop_ratio], weight_diag), dim=0)

            return tmp

    dataset = cellset(cells, weight, label, cells_diag, weight_diag)
    loader = DataLoader(dataset, 32, shuffle=False, collate_fn=lambda d: d)
    cells = []
    f = tqdm
    for batch in f(loader):
        for g in batch:
            cells.append(g.clone())

    graphpath = os.path.join(target_path, 'cellgraph')
    if not os.path.exists(graphpath):
        os.mkdir(graphpath)
    th.save(cells, os.path.join(graphpath, str(c)))
    return cells


def gen_cellatr(cells, config, processed_data_dir, c=0):
    target_path = os.path.join(processed_data_dir, str(config['drop_ratio']))
    cell_dim = config['cell_dim']

    cellatr_hic_path = os.path.join(target_path, 'cellatr_hic')
    if not os.path.exists(cellatr_hic_path):
        os.makedirs(cellatr_hic_path)

    x = []
    for g in cells:
        adj = coo_matrix((g.edge_attr_pos_diag, (g.train_pos_diag[0], g.train_pos_diag[1])), shape=(g.num_nodes, g.num_nodes)).toarray()
        x.append(adj.reshape(-1))

    x = np.stack(x)
    cell_feat = TruncatedSVD(n_components=cell_dim).fit_transform(x)
    cell_feat = th.from_numpy(cell_feat).float()
    th.save(cell_feat, os.path.join(cellatr_hic_path, str(c)))
    return cell_feat


def make_dirs(config):
    processed_data_dir = os.path.join(config['processed_dir'], str(config['resolution']), str(config['drop_ratio']))
    if not os.path.exists(processed_data_dir):
        os.makedirs(processed_data_dir)

    temp_data_dir = os.path.join(config['temp_dir'], str(config['resolution']), str(config['drop_ratio']))
    if not os.path.exists(temp_data_dir):
        os.makedirs(temp_data_dir)

# 定义每个任务的处理函数
def process_data(c, config, processed_data_dir):
    cells = prepare_data(config, processed_data_dir, c, neg_num=5)
    print('len(cells):', len(cells))
    gen_cellatr(cells, config, processed_data_dir, c)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='str')
    parser.add_argument('--config', type=str, default='../data/Ramani')  # 4DN_subset Ramani
    args = parser.parse_args()
    config_dir = args.config

    with open(os.path.join(config_dir, 'config.JSON')) as f:
        config = json.load(f)

    make_dirs(config)
    processed_data_dir = os.path.join(config['processed_dir'], str(config['resolution']))
    print('Process raw data...')
    if not os.path.exists(os.path.join(processed_data_dir, 'data.npy')):
        process_raw(config, processed_data_dir)
    else:
        print('Detected that data has been processed. Skip this step.')

    print('Translate triplet table to Graph and generate cell feature...')

    # multi
    with Pool(processes=30) as pool:
        process_func = partial(process_data, config=config, processed_data_dir=processed_data_dir)
        pool.map(process_func, range(0, 23))