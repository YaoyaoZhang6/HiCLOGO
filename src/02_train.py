import argparse
import os
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
from utils import generate_positinoal_encoding
import time
import Model
from utils import *

warnings.filterwarnings("ignore")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='str')
    parser.add_argument('--dataset', type=str, default='LiMCA')  # Ramani   4DN    HiRES   #  4DN-higashi  image-dis LiMCA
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

    train_patience = config['train_patience']
    train_epoch = config['train_epoch']
    drop_ratio = config['drop_ratio']
    batch_size = config['batch_size']

    # model
    node_dim = config['node_dim']
    cell_dim = config['cell_dim']
    hidden1 = config['hidden1']
    hidden2 = config['hidden2']
    dropout = config['dropout']

    result_dir = os.path.join(config['temp_dir'], str(config['resolution']), str(config['drop_ratio']))
    weight_path = os.path.join(result_dir, f'weight_all')
    if not os.path.exists(weight_path):
        os.makedirs(weight_path)
    log_path = os.path.join(result_dir, f'log_all')
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    for c in range(args.start, args.end):
        start_time = time.time()
        result = pd.DataFrame()
        cells, cell_feat_hic = get_cells_features_neg(config, c)

        n_nodes = cells[0].num_nodes

        adj_label_list = []
        adj_train_list = []
        pos_weight_list = []
        norm_list = []

        edge_index_list = []
        edge_index_neg_list = []

        for cell in tqdm(cells, desc="数据预处理"):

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

        train_cell_feat_hic = [cell_feat_hic[i] for i in train_idx]
        val_cell_feat_hic = [cell_feat_hic[i] for i in val_idx]

        train_adj_label_list = [adj_label_list[i] for i in train_idx]
        val_adj_label_list = [adj_label_list[i] for i in val_idx]

        train_adj_train_list = [adj_train_list[i] for i in train_idx]
        val_adj_train_list = [adj_train_list[i] for i in val_idx]

        train_pos_weight_list = [pos_weight_list[i] for i in train_idx]
        val_pos_weight_list = [pos_weight_list[i] for i in val_idx]

        train_norm_list = [norm_list[i] for i in train_idx]
        val_norm_list = [norm_list[i] for i in val_idx]

        train_edge_index_list = [edge_index_list[i] for i in train_idx]
        val_edge_index_list = [edge_index_list[i] for i in val_idx]

        train_edge_index_neg_list = [edge_index_neg_list[i] for i in train_idx]
        val_edge_index_neg_list = [edge_index_neg_list[i] for i in val_idx]

        train_dataset = MyDataset_hic(train_cell_feat_hic, train_adj_label_list, train_adj_train_list, train_pos_weight_list, train_norm_list, train_edge_index_list, train_edge_index_neg_list)
        val_dataset = MyDataset_hic(val_cell_feat_hic, val_adj_label_list, val_adj_train_list, val_pos_weight_list, val_norm_list, val_edge_index_list, val_edge_index_neg_list)


        train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=0, collate_fn=lambda d: d)
        val_loader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=0, collate_fn=lambda d: d)

        model = Model.BioGraphFusionVAE(node_dim, cell_dim, hidden1, hidden2, dropout, n_nodes)
        model.to(device)
        opt = th.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

        weight_path_c = os.path.join(weight_path, f'chr{c}')
        if not os.path.exists(weight_path_c):
            os.makedirs(weight_path_c)

        train_loss_total = []
        train_cost1_total = []
        train_cost2_total = []
        train_cost3_total = []
        train_auc_total = []
        train_aupr_total = []
        train_acc_total = []

        val_loss_total = []
        val_cost1_total = []
        val_cost2_total = []
        val_cost3_total = []
        val_auc_total = []
        val_aupr_total = []
        val_acc_total = []

        val_auc_best = 0
        patience_count = 0

        pos = generate_positinoal_encoding(n_nodes, node_dim)
        kmer = generate_4mer_encoding(config, c)
        for epoch in range(train_epoch):
            t = time.time()
            train_loss, train_auc, train_aupr, train_acc = train(n_nodes, model, opt, train_loader, device, pos, kmer=kmer)
            val_loss, val_auc, val_aupr, val_acc = val(n_nodes, model, val_loader, device, pos, kmer=kmer)

            print('epoch', epoch + 1,
                  'train_loss:', train_loss,
                  'train_auc:', train_auc,
                  'train_aupr', train_aupr,
                  'train_acc', train_acc,
                  '| val_loss', val_loss,
                  'val_auc', val_auc,
                  'val_aupr', val_aupr,
                  'val_acc', val_acc,
                  'time=', "{:.5f} s".format(time.time() - t))

            if val_auc_best < val_auc:
                val_auc_best = val_auc
                th.save(model.state_dict(), os.path.join(weight_path_c, 'model.pth'))
                patience_count = 0
            else:
                patience_count += 1


            train_loss_total.append(train_loss)
            train_auc_total.append(train_auc)
            train_aupr_total.append(train_aupr)
            train_acc_total.append(train_acc)
            val_loss_total.append(val_loss)
            val_auc_total.append(val_auc)
            val_aupr_total.append(val_aupr)
            val_acc_total.append(val_acc)

            if patience_count >= train_patience:
                print('Early Stopping.')
                break

        result['train_loss'] = train_loss_total
        result['train_auc'] = train_auc_total
        result['train_aupr'] = train_aupr_total
        result['train_acc'] = train_acc_total

        result['val_loss'] = val_loss_total
        result['val_auc'] = val_auc_total
        result['val_aupr'] = val_aupr_total
        result['val_acc'] = val_acc_total

        log_all_path = os.path.join(log_path, 'chr' + str(c))
        if not os.path.exists(log_all_path):
            os.makedirs(log_all_path)
        result.to_csv(os.path.join(log_all_path, 'log.csv'), index=False, sep='\t')
        print("训练 ", str(c),  " 总用时 : ", (time.time() - start_time) / 60, " mins.")