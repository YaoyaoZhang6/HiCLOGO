import argparse
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from multiprocessing import Pool, cpu_count
from functools import partial
from utils import generate_positinoal_encoding
import time
import os
import Model
from utils import *
import torch.nn as nn
from torch_geometric.utils import degree

warnings.filterwarnings("ignore")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='str')
    parser.add_argument('--dataset', type=str, default='Ramani')
    parser.add_argument('--cuda', type=str, default='0')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=1)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = args.dataset
    with open(os.path.join('../data/', dataset, 'config.JSON')) as f:
        config = json.load(f)
    print('Train on dataset', dataset, 'CUDA', args.cuda)

    drop_ratio = config['drop_ratio']
    batch_size = config['batch_size']

    # model
    node_dim = config['node_dim']
    cell_dim = config['cell_dim']
    hidden1 = config['hidden1']
    hidden2 = config['hidden2']
    dropout = config['dropout']


    print("config['resolution']:", config['resolution'])
    print("config['drop_ratio']:", config['drop_ratio'])

    result_dir = os.path.join(config['temp_dir'], str(config['resolution']), str(config['drop_ratio']))

    weight_path = os.path.join(result_dir, f'weight_all')
    imputed_path = os.path.join(result_dir, f'imputed_result')
    if not os.path.exists(imputed_path):
        os.makedirs(imputed_path)

    result = pd.DataFrame(columns=['loss', 'AUC', 'AUPR', 'ACC'])
    result_val = pd.DataFrame(columns=['loss', 'AUC', 'AUPR', 'ACC'])

    for c in range(args.start, args.end):
        imputed_result_path = os.path.join(imputed_path, str(c))
        if not os.path.exists(imputed_result_path):
            os.makedirs(imputed_result_path)
        imputed_result_path_val = os.path.join(imputed_path, str(c) + '_val')
        if not os.path.exists(imputed_result_path_val):
            os.makedirs(imputed_result_path_val)

        start_time = time.time()
        cells, cell_feat_hic = get_cells_features_neg(config, c)

        assert cells[0].drop_ratio == drop_ratio / 100., f"cells[k].drop_ratio ({cells[0].drop_ratio}) 与全局 drop_ratio ({drop_ratio}) 不一致"

        n_nodes = cells[0].num_nodes

        adj_label_list = []
        adj_train_list = []
        pos_weight_list = []
        norm_list = []

        edge_index_list = []
        edge_index_neg_list = []

        for cell in cells:
            adj_label = get_labels(cell, n_nodes)
            adj_label = torch.FloatTensor(adj_label)
            adj_label_list.append(adj_label)

            adj_train = prepare_adj_train(cell, n_nodes)
            adj_train_norm = preprocess_graph(adj_train)
            adj_train_list.append(adj_train_norm)

            edge_num = cell.edge_index.shape[1] * 2
            pos_weight = float(n_nodes * n_nodes - edge_num) / edge_num
            norm = n_nodes * n_nodes / float((n_nodes * n_nodes - edge_num) * 2)
            pos_weight_list.append(pos_weight)
            norm_list.append(norm)

            edge_index_list.append(cell.edge_index)
            edge_index_neg_list.append(cell.edge_index_neg)

        cell_num = len(cells)

        np.random.seed(42)
        indices = np.random.permutation(cell_num)
        train_size = int(0.8 * cell_num)
        val_size = int(0.2 * cell_num)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        val_cell_feat_hic = [cell_feat_hic[i] for i in val_idx]
        val_adj_label_list = [adj_label_list[i] for i in val_idx]
        val_adj_train_list = [adj_train_list[i] for i in val_idx]
        val_pos_weight_list = [pos_weight_list[i] for i in val_idx]
        val_norm_list = [norm_list[i] for i in val_idx]
        val_edge_index_list = [edge_index_list[i] for i in val_idx]
        val_edge_index_neg_list = [edge_index_neg_list[i] for i in val_idx]


        dataset = MyDataset_hic(cell_feat_hic, adj_label_list, adj_train_list, pos_weight_list, norm_list, edge_index_list, edge_index_neg_list)
        val_dataset = MyDataset_hic(val_cell_feat_hic, val_adj_label_list, val_adj_train_list, val_pos_weight_list, val_norm_list, val_edge_index_list, val_edge_index_neg_list)

        data_loader = DataLoader(dataset, 1, shuffle=False, num_workers=0, collate_fn=lambda d: d)
        val_loader = DataLoader(val_dataset, 1, shuffle=False, num_workers=0, collate_fn=lambda d: d)

        model = Model.BioGraphFusionVAE(node_dim, cell_dim, hidden1, hidden2, dropout, n_nodes)
        model.to(device)
        model.load_state_dict(th.load(os.path.join(weight_path, f'chr{c}', "model.pth"), map_location='cuda:0'))


        pos = generate_positinoal_encoding(n_nodes, node_dim)
        kmer = generate_4mer_encoding(config, c)

        test_loss, test_auc, test_aupr, test_acc = imputed(n_nodes, model, data_loader, device, pos, kmer,
                                                                 imputed_result_path)
        result.loc[len(result)] = [test_loss, test_auc, test_aupr, test_acc]

        test_loss, test_auc, test_aupr, test_acc = imputed(n_nodes, model, val_loader, device, pos, kmer,
                                                                 imputed_result_path_val)

        print('test_loss:', test_loss,
              'test_auc:', test_auc,
              'test_aupr', test_aupr,
              'test_acc', test_acc)
        result_val.loc[len(result)] = [test_loss, test_auc, test_aupr, test_acc]

    result.to_csv(os.path.join(imputed_path, 'result_all.txt'), index=False, sep='\t')
    result_val.to_csv(os.path.join(imputed_path, 'result_val.txt'), index=False, sep='\t')

