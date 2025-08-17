import sys
import copy
import time

import pandas as pd
import torch
import random
import numpy as np
import math
from tqdm import tqdm
from collections import defaultdict
from multiprocessing import Process, Queue

# sampler for batch generation
def random_neq(l, r, s):
    t = np.random.randint(l, r)
    while t in s:
        t = np.random.randint(l, r)
    return t

def record_batches_to_file(save_path):
    seen_samples = set()

    def record(seq, pos):
        seq = seq.cpu().numpy()
        pos = pos.cpu().numpy()
        if pos.ndim == 1:
            pos = pos[:, None]  # 确保和 seq 同维度

        for s, p in zip(seq, pos):
            key = '-'.join(map(str, s)) + "|" + '-'.join(map(str, p))
            seen_samples.add(key)

    def save():
        with open(save_path, 'w') as f:
            for item in sorted(seen_samples):
                f.write(item + '\n')

    return record, save



    np.random.seed(SEED)
    uids = np.arange(1, usernum+1, dtype=np.int32)
    counter = 0
    while True:
        one_batch = []
        for i in range(batch_size):
            one_batch.append(sample(uids[counter % usernum]))
            counter += 1
            if counter == usernum:
                break
        result_queue.put(zip(*one_batch))

def sample_function(user_train,user_valid,user_test, usernum, itemnum, batch_size, maxlen, result_queue, SEED):
    def sample(user):
        assert len(user_train[user]) >= 3
        user_id = np.int32(user)
        seq = np.zeros([maxlen], dtype=np.int32)
        pos = np.zeros([maxlen], dtype=np.int32)
        nxt = user_train[user_id][-1]
        idx = maxlen - 1

        for i in reversed(user_train[user_id][:-1]):
            seq[idx] = i
            pos[idx] = nxt
            nxt = i
            idx -= 1
            if idx == -1: break

        return (user_id, seq, pos)

    np.random.seed(SEED)
    uids = np.arange(1, usernum+1, dtype=np.int32)
    counter = 0
    while True:
        one_batch = []
        for i in range(batch_size):
            one_batch.append(sample(uids[counter % usernum]))
            counter += 1
            if counter == usernum:
                break
        result_queue.put(zip(*one_batch))


class WarpSampler(object):
    def __init__(self,User_train,User_valid,User_test, usernum, itemnum, batch_size=64, maxlen=10, n_workers=1):
        self.result_queue = Queue(maxsize=n_workers * 10)
        self.processors = []
        for i in range(n_workers):
            self.processors.append(
                Process(target=sample_function, args=(User_train,
                                                      User_valid,
                                                      User_test,
                                                      usernum,
                                                      itemnum,
                                                      batch_size,
                                                      maxlen,
                                                      self.result_queue,
                                                      np.random.randint(2e9)
                                                      )))
            self.processors[-1].daemon = True
            self.processors[-1].start()

    def next_batch(self):
        return self.result_queue.get()

    def close(self):
        for p in self.processors:
            p.terminate()
            p.join()

# train/val/test data generation
def data_partition(fname,attr_length=5,hete=False):
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    # assume user/item index starting from 1
    f = open('data/%s.txt' % fname, 'r')
    for line in f:
        u, i = line.rstrip().split(' ')
        u = int(u)
        i = int(eval(i))
        usernum = max(u, usernum)
        itemnum = max(i, itemnum)
        User[u].append(i)
    '''
    item attr start
    '''
    items = pd.read_csv(f"./data/{fname}_contrastive.csv")


    items_column = ["i"]
    items_column += [f"dynamic_attr{i+1}" for i in range(attr_length)]
    items_column += [f"dynamic_attr{i+1}_hist" for i in range(attr_length)]
    items_column += [f"dynamic_attr{i+1}_hist_test" for i in range(attr_length)]
    #items_column += [f"dynamic_attr{i + 1}_seq{i + 1}" for i in range(attr_length)]


    may_exist_column = [f"dynamic_attr{i+1}_time_hist" for i in range(attr_length)]
    may_exist_column += [f"dynamic_attr{i + 1}_time_diff" for i in range(attr_length)]
    may_exist_column += [f"dynamic_attr{i+1}_time_hist_test" for i in range(attr_length)]
    may_exist_column += [f"dynamic_attr{i + 1}_time_diff_test" for i in range(attr_length)]


    columns_to_read = [col for col in may_exist_column if col in items.columns]
    items_column += columns_to_read

    items_attr = items[items_column]
    '''
    item attr end
    '''

    for user in User:
        nfeedback = len(User[user])
        if nfeedback < 5:
            raise RuntimeError("len(user) <=5")
        else:
            user_train[user] = User[user][:-2]

            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])

    '''
    heterogeneous calc
    '''
    if hete:
        def split_hist(value):
            if type(value) == str:
                return value.split('/')
            elif math.isnan(value):
                return []


        hist_columns = [f"dynamic_attr{index}_hist_test"for index in range(1, attr_length + 1)]
        for col in hist_columns:
            items[col] = items[col].apply(split_hist)
        length_avg_dict={}
        with open(f"./hete结果/{fname}.txt","w") as f:
            for key, indices in User.items():
                total_length = 0
                count = 0
                # 遍历 indices，查找对应的行
                for i in indices:
                    item_attr_hist_length = 0
                    row = items[items['i'] == i].iloc[0]  # 获取匹配的第一行
                    for col in hist_columns:  # 只遍历 dynamic_attrN_hist 列
                        total_length += min(10,len(row[col]))  # 累加长度
                        item_attr_hist_length += min(10,len(row[col]))
                        count += 1  # 计数

                length_avg_dict[key] = total_length / count if count > 0 else 0
                group = min(int(total_length / count if count > 0 else 0),10)
                f.write(f"{key} {group}\n")

        group_dict = {f'{i}-{i + 1}': [] for i in range(10)}
        group_dict['10+'] = []  # 添加最后一组
        def get_group_key(avg):
            if avg >= 10:
                return '10+'
            else:
                return f'{int(avg)}-{int(avg) + 1}'
        # 使用函数进行分组
        for key, avg in length_avg_dict.items():
            group_key = get_group_key(avg)
            group_dict[group_key].append(key)
        for key in group_dict.keys():
            group_dict[key] = set(group_dict[key])
        reversed_dict = {}
        for group, items in group_dict.items():
            for item in items:
                reversed_dict[item] = group

    else:
        reversed_dict= None


    print('Preparing done...')
    return [user_train, user_valid, user_test, usernum, itemnum,items_attr,User,reversed_dict]

def set_exclude_last_two(fname):
    f = open('data/%s.txt' % fname, 'r')
    user_interactions = {}
    for line in f:
        line = line.strip()
        if not line:
            continue
        user, item = line.split()
        user = int(user)
        item = int(item)
        if user not in user_interactions:
            user_interactions[user] = []
        user_interactions[user].append(item)
    final_set = set()
    for user, items in user_interactions.items():
        # 如果用户的交互项少于等于2个，那么该用户的列表中不加入任何元素到final_set中
        if len(items) > 2:
            # 将除去最后两个交互的item加入final_set
            final_set.update(items[:-2])

    return final_set

def batch_evaluate(model, dataset, args,batch_size):
    [train, valid, test, usernum, itemnum, _,_,user_group] = copy.deepcopy(dataset)

    NDCG = torch.zeros(6, device=model.dev)  # 将其初始化在 GPU 上
    HT = torch.zeros(6, device=model.dev)

    users = range(1, usernum + 1)

    # 构造所有用户的序列数据
    sequences = []
    item_idxs = []

    count=0

    for u in users:
        count+=1
        seq = np.zeros([args.maxlen], dtype=np.int32)
        seq[-1] = valid[u][0]

        # 填充 train[u] 的数据到 seq
        train_items = train[u][-args.maxlen + 1:]  # 取 train[u] 最后的 maxlen - 1 项
        seq[-len(train_items) - 1: -1] = train_items

        rated = set(train[u])
        rated.add(0)

        item_idx = test[u][0]

        sequences.append(seq)
        item_idxs.append(item_idx)

    # 转换为 tensor
    sequences = np.array(sequences)
    item_idxs = np.array(item_idxs)
    item_idxs = torch.tensor(item_idxs, device=model.dev)

    # 批量计算
    batch_size = batch_size
    valid_user = len(users)
    count=0
    full_range = torch.arange(1,itemnum+1,device=model.dev)

    # top_k 值
    top_k_list = [1, 5, 10, 20, 50, 100]
    with open(f"./{args.dataset}_default/hete/test/detail_{args.lr}_{args.l2_emb}_{args.dropout_rate}_{args.attr_maxlen}_{args.attr_length}_{args.beta_1}_{args.beta_2}_{args.this_combine}_{args.file_suffix}.txt","w") as f:
        for i in range(0, len(users)-batch_size, batch_size):
            count+=1
            batch_seqs = sequences[i:min(i + batch_size,len(users)-1)]  # 用户历史交互序列

            temp_batch_item_idxs = item_idxs[i:min(i + batch_size,len(users)-1)].unsqueeze(1)  # 候选物品集合
            range_tensor = full_range.unsqueeze(0).repeat(temp_batch_item_idxs.size(0), 1)
            mask = range_tensor != temp_batch_item_idxs
            filtered = range_tensor[mask].view(temp_batch_item_idxs.size(0), itemnum - 1)
            batch_item_idxs = torch.cat((temp_batch_item_idxs, filtered), dim=1)

            predictions = -model.batch_predict(None, batch_seqs, batch_item_idxs)  # (batch_size, num_items)


            # 计算掩码：排除填充值（0）
            valid_mask = batch_item_idxs != 0  # 标记非填充值的位置

            # 提取 ground truth 的排名
            ground_truth_indices = [0] * len(batch_seqs)  # ground truth 在候选物品的索引
            ground_truth_scores = predictions[torch.arange(len(batch_seqs), device=model.dev), ground_truth_indices]  # 取出 ground truth 的分数

            # 只计算有效项的排名
            predictions[~valid_mask] = float("inf")  #
            ranks = (predictions < ground_truth_scores[:, None]).sum(dim=1)  # 计算排名 (batch_size,)
            if args.hete == True:
                ranks_list = ranks.tolist()
                for element in ranks_list:
                    f.write(f"{element}\n")

            for idx, top_k in enumerate(top_k_list):
                # 只计算有效项的 hits 和 NDCG
                hits = (ranks < top_k) # ground truth 必须是有效项
                ndcg_scores = 1 / torch.log2(ranks[hits] + 2)  # 计算 NDCG
                NDCG[idx] += ndcg_scores.sum()  # 累加 NDCG
                HT[idx] += hits.sum()  # 累加命中数

    # 归一化
    NDCG = (NDCG / valid_user).tolist()
    HT = (HT / valid_user).tolist()
    return NDCG, HT



def batch_evaluate_valid(model, dataset, args,batch_size):

    [train, valid, test, usernum, itemnum, items_attr, User,user_group] = copy.deepcopy(dataset)

    NDCG = torch.zeros(6, device=model.dev)  # 将其初始化在 GPU 上
    HT = torch.zeros(6, device=model.dev)

    users = range(1, usernum + 1)

    # 构造所有用户的序列数据
    sequences = []
    item_idxs = []

    count=0
    for u in users:
        count+=1
        seq = np.zeros([args.maxlen], dtype=np.int32)
        train_items = train[u][-args.maxlen + 1:]  # 取 train[u] 最后的 maxlen - 1 项
        seq[-len(train_items):] = train_items

        rated = set(train[u])
        rated.add(0)
        item_idx = valid[u][0]

        sequences.append(seq)
        item_idxs.append(item_idx)

    # 转换为 tensor
    sequences = np.array(sequences)
    item_idxs = np.array(item_idxs)
    item_idxs = torch.tensor(item_idxs, device=model.dev)

    # 批量计算
    batch_size = batch_size
    valid_user = len(users)
    count=0
    full_range = torch.arange(1,itemnum+1,device=model.dev)


    with open(f"./{args.dataset}_default/hete/valid/detail_{args.lr}_{args.l2_emb}_{args.dropout_rate}_{args.attr_maxlen}_{args.attr_length}_{args.beta_1}_{args.beta_2}_{args.this_combine}_{args.file_suffix}.txt","w") as f:
        for i in range(0, len(users)-batch_size, batch_size):
            count+=1
            batch_seqs = sequences[i:min(i + batch_size,len(users)-1)]  # 用户历史交互序列
            temp_batch_item_idxs = item_idxs[i:min(i + batch_size,len(users)-1)].unsqueeze(1)  # 候选物品集合

            range_tensor = full_range.unsqueeze(0).repeat(temp_batch_item_idxs.size(0), 1)
            mask = range_tensor != temp_batch_item_idxs
            filtered = range_tensor[mask].view(temp_batch_item_idxs.size(0), itemnum - 1)
            batch_item_idxs = torch.cat((temp_batch_item_idxs, filtered), dim=1)

            # 调用批量预测
            predictions = -model.batch_predict(None, batch_seqs, batch_item_idxs)  # (batch_size, num_items)

            # 计算掩码：排除填充值（0）
            valid_mask = batch_item_idxs != 0  # 标记非填充值的位置

            # 提取 ground truth 的排名
            ground_truth_indices = [0] * len(batch_seqs)  # ground truth 在候选物品的索引
            ground_truth_scores = predictions[torch.arange(len(batch_seqs), device=model.dev), ground_truth_indices]  # 取出 ground truth 的分数

            # 只计算有效项的排名
            predictions[~valid_mask] = float("inf")  #
            ranks = (predictions < ground_truth_scores[:, None]).sum(dim=1)   # 计算排名 (batch_size,)

            if args.hete == True:
                ranks_list = ranks.tolist()
                for element in ranks_list:
                    f.write(f"{element}\n")

            for idx, top_k in enumerate([1, 5, 10, 20, 50, 100]):
                # 只计算有效项的 hits 和 NDCG
                hits = (ranks < top_k) # ground truth 必须是有效项
                ndcg_scores = 1 / torch.log2(ranks[hits] + 2)  # 计算 NDCG
                NDCG[idx] += ndcg_scores.sum()  # 累加 NDCG
                HT[idx] += hits.sum()  # 累加命中数


    # 归一化
    NDCG = (NDCG / valid_user).tolist()
    HT = (HT / valid_user).tolist()

    return NDCG, HT



def predict_full(model,seq_out):
    # [item_num hidden_size]
    test_item_emb = model.item_emb.weight
    # [batch hidden_size ]
    rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
    return rating_pred

def get_full_sort_score(epoch, answers, pred_list):
    recall, ndcg = [], []
    for k in [1, 10, 20,50,100]:
        recall.append(recall_at_k(answers, pred_list, k))
        ndcg.append(ndcg_k(answers, pred_list, k))
    post_fix = {
        "Epoch": epoch,
        "HIT@1": '{:.4f}'.format(recall[0]), "NDCG@1": '{:.4f}'.format(ndcg[0]),
        "HIT@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
        "HIT@20": '{:.4f}'.format(recall[2]), "NDCG@20": '{:.4f}'.format(ndcg[2]),
        "HIT@50": '{:.4f}'.format(recall[3]), "NDCG@50": '{:.4f}'.format(ndcg[3]),
        "HIT@100": '{:.4f}'.format(recall[4]), "NDCG@100": '{:.4f}'.format(ndcg[4])
    }
    print(post_fix)
    return [recall[0], ndcg[0], recall[1], ndcg[1], recall[2], ndcg[2], recall[3], ndcg[3], recall[4], ndcg[4]], str(post_fix)
def recall_at_k(actual, predicted, topk):
    sum_recall = 0.0
    num_users = len(predicted)
    true_users = 0
    for i in range(num_users):
        act_set = set([actual[i]])
        pred_set = set(predicted[i][:topk])
        if len(act_set) != 0:
            sum_recall += len(act_set & pred_set) / float(len(act_set))
            true_users += 1
    return sum_recall / true_users

def ndcg_k(actual, predicted, topk):
    res = 0
    for user_id in range(len(actual)):
        k = min(topk, len([actual[user_id]]))
        idcg = idcg_k(k)
        dcg_k = sum([int(predicted[user_id][j] in
                         set([actual[user_id]])) / math.log(j+2, 2) for j in range(topk)])
        res += dcg_k / idcg
    return res / float(len(actual))

def idcg_k(k):
    res = sum([1.0/math.log(i+2, 2) for i in range(k)])
    if not res:
        return 1.0
    else:
        return res