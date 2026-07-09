import argparse
import os.path as osp
import random
from time import perf_counter as t
import yaml
from yaml import SafeLoader
import numpy as np
import torch
import torch_geometric.transforms as T
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.datasets import Planetoid, CitationFull
from torch_geometric.utils import dropout_edge
from torch_geometric.utils import dropout_adj
from torch_geometric.nn import GCNConv
from tqdm import tqdm
from model import Encoder, Model, drop_feature
from eval import label_classification


def train(model: Model, x, edge_index):
    model.train()
    optimizer.zero_grad()
    edge_index_1 = dropout_edge(edge_index, p=drop_edge_rate_1)[0]
    edge_index_2 = dropout_edge(edge_index, p=drop_edge_rate_2)[0]
    x_1 = drop_feature(x, drop_feature_rate_1)
    x_2 = drop_feature(x, drop_feature_rate_2)
    z1 = model(x_1, edge_index_1)
    z2 = model(x_2, edge_index_2)
    loss = model.loss(z1, z2, class_matrix, diff_class_matrix, batch_size=0)
    # loss = model.loss(z1, z2, batch_size=0)
    loss.backward()
    optimizer.step()

    return loss.item()


def test(model: Model, x, edge_index, y, final=False):
    model.eval()
    z = model(x, edge_index)

    label_classification(z, y, ratio=0.1)


if __name__ == '__main__':
    # 这行代码创建了一个 ArgumentParser 对象，它会从命令行接收参数。
    parser = argparse.ArgumentParser()
    #这行代码向 parser 添加了一个命令行参数 --dataset，它指定了数据集的名称。如果在命令行中未给出此参数，则默认值为 'DBLP'。
    parser.add_argument('--dataset', type=str, default='DBLP')
    #这行代码添加了一个 --gpu_id 参数，它指定了要使用的 GPU 的编号。此参数的类型是整数，默认值是 0。
    parser.add_argument('--gpu_id', type=int, default=0)
    #这行代码添加了一个 --config 参数，用于指定配置文件的名称，默认值为 'config.yaml'。
    parser.add_argument('--config', type=str, default='config.yaml')
    # 这行代码解析命令行输入的参数，并将解析后的参数赋值给 args 变量。
    args = parser.parse_args()

    assert args.gpu_id in range(0, 8)
    #这行代码设置了 PyTorch 的 CUDA 设备，用于确定哪个 GPU 将被用于训练。args.gpu_id 是从命令行参数中获取的 GPU 编号。
    torch.cuda.set_device(args.gpu_id)
    #这行代码加载了一个 YAML 配置文件，其中可能包含了模型训练、验证和测试所需的参数。这些参数可能包括学习率、批处理大小、训练轮数等。
    # args.config 是配置文件的路径，Loader=SafeLoader
    # 确保以安全的方式加载文件内容。加载后，它使用 args.dataset 作为键来访问特定于数据集的配置。
    config = yaml.load(open(args.config), Loader=SafeLoader)[args.dataset]

    torch.manual_seed(config['seed'])
    random.seed(12345)
    # 设置学习率，这是优化算法中的一个重要参数，用于在每次迭代时调整模型权重的幅度。0.001
    learning_rate = config['learning_rate']
    # 设定隐藏层的神经元数量。256
    num_hidden = config['num_hidden']
    #设置投影层的隐藏单元数
    num_proj_hidden = config['num_proj_hidden']
    # 根据配置文件中的 activation 键选择激活函数，例如 relu 或 prelu。
    activation = ({'relu': F.relu, 'prelu': nn.PReLU()})[config['activation']]
    # 选择基础模型，这里指定为 GCNConv，它是图卷积网络（GCN）中的一种层。
    base_model = ({'GCNConv': GCNConv})[config['base_model']]
    # 设定模型中层的数量。
    num_layers = config['num_layers']
    # 设置图中边缘丢弃的比率1。
    drop_edge_rate_1 = config['drop_edge_rate_1']
    # 设置图中边缘丢弃的比率2。
    drop_edge_rate_2 = config['drop_edge_rate_2']
    # 设置特征丢弃的比率1.
    drop_feature_rate_1 = config['drop_feature_rate_1']
    # 设置特征丢弃的比率2.
    drop_feature_rate_2 = config['drop_feature_rate_2']
    # 设置温度参数 tau
    tau = config['tau']
    # 确定训练时代数，即模型在训练集上完整的遍历次数
    num_epochs = config['num_epochs']
    # 设定权重衰减（L2 正则化），这有助于防止模型过拟合。
    weight_decay = config['weight_decay']

    # def get_dataset(path, name):
    #     assert name in ['Cora', 'CiteSeer', 'PubMed', 'DBLP']
    #     name = 'dblp' if name == 'DBLP' else name
    #
    #     return (CitationFull if name == 'dblp' else Planetoid)(
    #         path,
    #         name,
    #         T.NormalizeFeatures())


    def get_dataset(path, name):
        # 确保转换操作在正确的参数位置
        transform = T.NormalizeFeatures()
        if name.lower() == 'dblp':
            datas = CitationFull(root=path, name=name, transform=transform)
        else:
            datas = Planetoid(root=path, name=name, transform=transform)
        return datas

    path = osp.join(osp.expanduser('~'), 'datasets', args.dataset)
    dataset = get_dataset(path, args.dataset)
    data = dataset[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    encoder = Encoder(dataset.num_features, num_hidden, activation,
                      base_model=base_model, k=num_layers).to(device)
    model = Model(encoder, num_hidden, num_proj_hidden, tau).to(device)
    # 使用模型的参数初始化Adam优化器。
    # `lr`指定学习率，`weight_decay`用于正则化，以避免过拟合。
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    start = t()
    prev = start
    labels = data.y
    # n_nodes = len(labels)
    # class_matrix = np.zeros((n_nodes, n_nodes))

    # 填充类矩阵
    # for i in tqdm(range(n_nodes), desc="Processing"):
    #     for j in range(n_nodes):
    #         if labels[i] == labels[j]:
    #             class_matrix[i, j] = 1
    class_matrix = (labels[:, None] == labels).float()
    diff_class_matrix = (labels[:, None] != labels).float()
    identity_matrix = torch.eye(len(labels), dtype=torch.float32)
    for epoch in range(1, num_epochs + 1):
        loss = train(model, data.x, data.edge_index)

        now = t()
        print(f'(T) | Epoch={epoch:03d}, loss={loss:.4f}, '
              f'this epoch {now - prev:.4f}, total {now - start:.4f}')
        prev = now

    print("=== Final ===")
    test(model, data.x, data.edge_index, data.y, final=True)
