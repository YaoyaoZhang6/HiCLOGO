import math
import pickle

import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.utils import degree
# from GCL.models import DualBranchContrast
# import GCL.losses as L
# import GCL.augmentors as A
import torch
import os
import json
from scipy.special import expit
import Model
from sklearn.decomposition import PCA
import pickle as pkl
import os
import networkx as nx
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from scipy.sparse import csr_matrix
import time
import sys
from torch_geometric.transforms import ToUndirected
import torch as th
import torch_geometric
from torch_geometric.data import Data
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
import random
from torch_geometric.utils import subgraph
import networkx
import torch.nn.functional as F
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt



def loss_VGAE(preds, labels, mu, logvar, n_nodes, norm, pos_weight):
	pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32)
	cost = norm * F.binary_cross_entropy_with_logits(preds, labels, pos_weight=pos_weight_tensor)
	KLD = -0.5 / n_nodes * torch.mean(torch.sum(
		1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1))

	total_loss = 0.7 * cost + 0.3 * KLD
	return total_loss


class MyDataset_hic(Dataset):
	def __init__(self, cell_feat_hic, adj_label_list, adj_train_list, pos_weight_list, norm_list, edge_index_list, edge_index_neg_list):
		self.cell_feat_hic = cell_feat_hic
		self.adj_label_list = adj_label_list
		self.adj_train_list = adj_train_list
		self.pos_weight_list = pos_weight_list
		self.norm_list = norm_list
		self.edge_index_list = edge_index_list
		self.edge_index_neg_list = edge_index_neg_list

	def __len__(self):
		return len(self.adj_label_list)

	def __getitem__(self, idx):
		return (self.cell_feat_hic[idx],
				self.adj_label_list[idx], self.adj_train_list[idx],
				self.pos_weight_list[idx], self.norm_list[idx],
				self.edge_index_list[idx], self.edge_index_neg_list[idx])


def get_cells_features_neg(config, c):
	data_dir = os.path.join(config['processed_dir'], str(config['resolution']), str(config['drop_ratio']))
	cells = th.load(os.path.join(data_dir, 'cellgraph', str(c)))
	cell_feat_hic = [th.load(os.path.join(data_dir, 'cellatr_hic', str(c)))]
	cell_feat_hic = th.stack(cell_feat_hic, dim=1)
	return cells, cell_feat_hic


def get_cells_features_neg_image_dis(config, c):
	data_dir = os.path.join(config['processed_dir'], str(config['start']) + '-' + str(config['end']), str(config['resolution']), str(config['drop_ratio']))
	cells = th.load(os.path.join(data_dir, 'cellgraph', str(c)))
	cell_feat_hic = [th.load(os.path.join(data_dir, 'cellatr_hic', str(c)))]
	cell_feat_hic = th.stack(cell_feat_hic, dim=1)
	return cells, cell_feat_hic



def get_labels(cells, num_bin):
	adj_matrix = csr_matrix(
		(torch.ones(len(cells['edge_attr_diag'])), (cells['edge_index_diag'][0], cells['edge_index_diag'][1])),
		shape=(num_bin, num_bin))
	diag_elements = adj_matrix.diagonal()
	symmetric_matrix = adj_matrix + adj_matrix.T
	dense_matrix = symmetric_matrix.toarray()
	diag_indices = np.diag_indices(num_bin)
	dense_matrix[diag_indices] = diag_elements
	return dense_matrix

def prepare_adj_train(cells, num_bin):
	edge_index = cells.train_pos
	edge_attr = torch.ones(edge_index.shape[1])
	adj_matrix = csr_matrix((edge_attr, (edge_index[0], edge_index[1])),
							shape=(num_bin, num_bin))
	symmetric_matrix = adj_matrix + adj_matrix.T
	return symmetric_matrix

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
	"""Convert a scipy sparse matrix to a torch sparse tensor."""
	sparse_mx = sparse_mx.tocoo().astype(np.float32)
	indices = torch.from_numpy(
		np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
	values = torch.from_numpy(sparse_mx.data)
	shape = torch.Size(sparse_mx.shape)
	return torch.sparse_coo_tensor(indices, values, shape)

def preprocess_graph(adj):
	adj = sp.coo_matrix(adj)
	adj_ = adj + sp.eye(adj.shape[0])
	rowsum = np.array(adj_.sum(1))
	degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
	adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
	return sparse_mx_to_torch_sparse_tensor(adj_normalized)

def generate_positinoal_encoding(N, d=128):
	PE = torch.zeros(N, d)
	position = torch.arange(0, N, dtype=torch.float).unsqueeze(1)
	div_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
	PE[:, 0::2] = torch.sin(position * div_term)
	PE[:, 1::2] = torch.cos(position * div_term)
	return PE

def generate_4mer_encoding(config, c=0):
	res = config["resolution"]
	kmer = config["kmer"]
	path = os.path.join('k-mer', kmer + '_4mer_' + str(res) + '.pickle')
	with open(path, 'rb') as f:
		loaded_data = pickle.load(f)
	data = loaded_data[c]
	data = torch.FloatTensor(data)
	return data


def get_acc(hidden_emb, edges_pos, edges_neg):

	def sigmoid(x):
		return expit(x)

	adj_rec = np.dot(hidden_emb, hidden_emb.T)

	preds_pos = sigmoid(adj_rec[edges_pos[0, :], edges_pos[1, :]])
	preds_neg = sigmoid(adj_rec[edges_neg[0, :], edges_neg[1, :]])

	preds_all = np.concatenate([preds_pos, preds_neg])

	labels_all2 = np.concatenate([np.ones(len(preds_pos)), np.zeros(len(preds_neg))])
	auc_score = roc_auc_score(labels_all2, preds_all)
	aupr_score = average_precision_score(labels_all2, preds_all)

	preds_class = (preds_all >= 0.5).astype(int)
	acc_score = accuracy_score(labels_all2, preds_class)

	return auc_score, aupr_score, acc_score


def train(n_nodes, model, opt, dataloader, device, pos, kmer=None):
	model.train()
	loss_total = []
	auc_total = []
	aupr_total = []
	acc_total = []
	for data_set in dataloader:
		loss_total_b = []
		auc_total_b = []
		aupr_total_b = []
		acc_total_b = []
		loss_batch = 0
		opt.zero_grad()
		batch_size = len(data_set)
		for i in range(batch_size):
			cell_feat_hic, adj_label, adj_train, pos_weight, norm, edge_index_list, edge_index_neg_list = data_set[i]

			cell_feat_hic = cell_feat_hic.to(device)
			adj_label = adj_label.to(device)
			adj_train = adj_train.to(device)

			pos_feature = pos.to(device)
			kmer = kmer.to(device)

			recovered, mu, logvar, _ = model(adj_train, pos_feature, cell_feat_hic, kmer)

			loss = loss_VGAE(preds=recovered, labels=adj_label, mu=mu, logvar=logvar, n_nodes=n_nodes, norm=norm, pos_weight=pos_weight)
			loss_total_b.append(loss.item())

			hidden_emb = mu.data.cpu().numpy()

			auc_curr, aupr_curr, acc_curr = get_acc(hidden_emb, np.array(edge_index_list), np.array(edge_index_neg_list))
			auc_total_b.append(auc_curr)
			aupr_total_b.append(aupr_curr)
			acc_total_b.append(acc_curr)

			loss_batch += loss

		loss_batch = (loss_batch / batch_size)
		loss_batch.backward()
		opt.step()

		loss_total.append(sum(loss_total_b) / len(loss_total_b))
		auc_total.append(sum(auc_total_b) / len(auc_total_b))
		aupr_total.append(sum(aupr_total_b) / len(aupr_total_b))
		acc_total.append(sum(acc_total_b) / len(acc_total_b))

	train_loss = round(sum(loss_total) / len(loss_total), 4)
	train_auc = round(sum(auc_total) / len(auc_total), 4)
	train_aupr = round(sum(aupr_total) / len(aupr_total), 4)
	train_acc = round(sum(acc_total) / len(acc_total), 4)

	return train_loss, train_auc, train_aupr, train_acc


def val(n_nodes, model, dataloader, device, pos, kmer=None):
	model.eval()

	loss_total = []
	auc_total = []
	aupr_total = []
	acc_total = []

	with torch.no_grad():
		for data_set in dataloader:
			loss_total_b = []
			auc_total_b = []
			aupr_total_b = []
			acc_total_b = []

			batch_size = len(data_set)
			for i in range(batch_size):
				cell_feat_hic,  adj_label, adj_train, pos_weight, norm, edge_index_list, edge_index_neg_list = data_set[i]

				cell_feat_hic = cell_feat_hic.to(device)
				adj_label = adj_label.to(device)
				adj_train = adj_train.to(device)

				pos_feature = pos.to(device)
				kmer = kmer.to(device)

				recovered, mu, logvar, _ = model(adj_train, pos_feature, cell_feat_hic, kmer)

				loss = loss_VGAE(preds=recovered, labels=adj_label, mu=mu, logvar=logvar, n_nodes=n_nodes, norm=norm, pos_weight=pos_weight)

				loss_total_b.append(loss.item())


				hidden_emb = mu.data.cpu().numpy()

				auc_curr, aupr_curr, acc_curr = get_acc(hidden_emb,
																  np.array(edge_index_list),
																  np.array(edge_index_neg_list))

				auc_total_b.append(auc_curr)
				aupr_total_b.append(aupr_curr)
				acc_total_b.append(acc_curr)


			loss_total.append(sum(loss_total_b) / len(loss_total_b))
			auc_total.append(sum(auc_total_b) / len(auc_total_b))
			aupr_total.append(sum(aupr_total_b) / len(aupr_total_b))
			acc_total.append(sum(acc_total_b) / len(acc_total_b))


	train_loss = round(sum(loss_total) / len(loss_total), 4)
	train_auc = round(sum(auc_total) / len(auc_total), 4)
	train_aupr = round(sum(aupr_total) / len(aupr_total), 4)
	train_acc = round(sum(acc_total) / len(acc_total), 4)

	return train_loss, train_auc, train_aupr, train_acc

def imputed(n_nodes, model, dataloader, device, pos, kmer, imputed_result_path):
	model.eval()
	loss_total = []
	auc_total = []
	aupr_total = []
	acc_total = []

	hidden_emb_list = []
	adj_rec_list = []
	global_emb_list = []

	with torch.no_grad():
		for data_set in dataloader:
			cell_feat_hic, adj_label, adj_train, pos_weight, norm, edge_index_list, edge_index_neg_list = data_set[0]

			cell_feat_hic = cell_feat_hic.to(device)
			adj_label = adj_label.to(device)
			adj_train = adj_train.to(device)

			pos_feature = pos.to(device)
			kmer = kmer.to(device)

			recovered, mu, logvar, global_embed = model(adj_train, pos_feature,
											 cell_feat_hic , kmer)
			loss = loss_VGAE(preds=recovered, labels=adj_label, mu=mu, logvar=logvar, n_nodes=n_nodes, norm=norm,
							 pos_weight=pos_weight)
			hidden_emb = mu.data.cpu().numpy()

			auc_curr, aupr_curr, acc_curr = get_acc(hidden_emb,
													np.array(edge_index_list),
													np.array(edge_index_neg_list))
			loss_total.append(loss.item())

			auc_total.append(auc_curr)
			aupr_total.append(aupr_curr)
			acc_total.append(acc_curr)

			hidden_emb_list.append(hidden_emb)
			adj_rec_list.append(recovered.data.cpu().numpy())
			global_emb_list.append(global_embed.data.cpu().numpy())


	train_loss = round(sum(loss_total) / len(loss_total), 4)
	train_auc = round(sum(auc_total) / len(auc_total), 4)
	train_aupr = round(sum(aupr_total) / len(aupr_total), 4)
	train_acc = round(sum(acc_total) / len(acc_total), 4)
	with open(os.path.join(imputed_result_path, 'hidden_emb.pickle'), 'wb') as f:
		pickle.dump(hidden_emb_list, f)

	with open(os.path.join(imputed_result_path, 'adj_rec.pickle'), 'wb') as f:
		pickle.dump(adj_rec_list, f)

	with open(os.path.join(imputed_result_path, 'global_emb.pickle'), 'wb') as f:
		pickle.dump(global_emb_list, f)

	return train_loss, train_auc, train_aupr, train_acc






