import os
import time
import torch
import argparse
import torchviz
from model import SASRec
from utils import *
from tqdm import tqdm
import json
torch.autograd.set_detect_anomaly(True)

def str2bool(s):
    if s not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s == 'true'

def ssl_loss(model_augment_1,model_augment_2,temperature=0.5,normalize=1):
    """
    计算对比学习损失函数（使用余弦相似度作为相似度度量）。

    参数：
    - model_augment_1: Tensor，大小为 (batch_size, node_dim)，增强方式 1 的 embeddings
    - model_augment_2: Tensor，大小为 (batch_size, node_dim)，增强方式 2 的 embeddings
    - temperature: 温度参数 τ

    返回：
    - loss: 对比学习损失值（标量）
    """
    # 确保输入大小一致
    assert model_augment_1.shape == model_augment_2.shape, "model_augment_1 and model_augment_2 must have the same shape"
    batch_size, _ = model_augment_1.shape
    # if normalize:
        #model_augment_1 = F.normalize(model_augment_1, dim=1)  # 将 model_augment_1 的每一行归一化
        #model_augment_2 = F.normalize(model_augment_2, dim=1)  # 将 model_augment_2 的每一行归一化

    # 计算相似度矩阵 (余弦相似度)
    similarity_matrix = torch.mm(model_augment_1, model_augment_2.T)  # (batch_size, batch_size)

    # 提取正样本相似度 (对角线上的值)
    positive_similarity = torch.diag(similarity_matrix)  # (batch_size,)

    # 计算每个样本的对比学习损失
    logits = similarity_matrix / temperature  # 应用温度缩放

    # 1. 中心化 logits，减去每一行的最大值，避免指数溢出
    logits_max = torch.max(logits, dim=1, keepdim=True)[0]
    logits_shifted = logits - logits_max
    # 2. 计算分母（数值稳定的 logsumexp）
    denominator = torch.exp(logits_shifted.double()).sum(dim=1)  # 分母：所有样本相似度的和
    # 3. 计算分子，同时对 numerator 也进行数值稳定化
    numerator = torch.exp((positive_similarity.double() / temperature) - logits_max.squeeze(1))
    # 4. 计算对比损失
    loss = -torch.log((numerator/ denominator)+1e-8 )
    loss = loss.mean()  # 对 batch 取平均
    return loss

def set_seed(seed):
    torch.manual_seed(seed)               # 设置CPU上的随机种子
    torch.cuda.manual_seed(seed)          # 设置当前GPU的随机种子
    torch.cuda.manual_seed_all(seed)      # 如果有多个GPU，设置所有GPU的随机种子
    np.random.seed(seed)                  # 设置NumPy的随机种子
    random.seed(seed)                     # 设置Python的随机种子
    torch.backends.cudnn.deterministic = True  # 保证卷积等操作的确定性
    torch.backends.cudnn.benchmark = False     # 禁止CUDNN自动优化，以确保每次结果一致

# # 调用设置种子函数
# set_seed(2028)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True,help="dataset name (must in the 'dataset' directory)")
parser.add_argument('--train_dir', required=True,help="directory to store train result")
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=0.0001, type=float)
parser.add_argument('--maxlen', default=20, type=int,help="max length of user")
parser.add_argument('--attr_maxlen', default=20, type=int,help="max length of attributes")
parser.add_argument('--attr_length', default=2, type=int,help="first N attributes to be used")
parser.add_argument('--hidden_units', default=128, type=int,help="embedding size of item")
parser.add_argument('--attr_hidden_units', default=128, type=int,help="embedding size of each attribute")
parser.add_argument('--num_blocks', default=1, type=int,help="number of blocks in SASREC")
parser.add_argument('--num_epochs', default=100,  type=int)
parser.add_argument('--num_heads', default=1, type=int,help="number of heads in the SASREC's MH module")
parser.add_argument('--attr_num_heads', default=4, type=int,help="number of heads in the Attribute's MH module")
parser.add_argument('--dropout_rate', default=0.3, type=float)
parser.add_argument('--l2_emb', default=0.005, type=float)
parser.add_argument('--device', default='cuda:0', type=str)
parser.add_argument('--inference_only', default=False, type=str2bool)
parser.add_argument('--if_test', default=0, type=str,help="if 1, will not produce txt result")
parser.add_argument('--eval_step', default=10, type=str,help="test every N epochs")
parser.add_argument('--file_suffix', default="", type=str,help="file suffix of main result")
parser.add_argument('--time_span', default=256, type=int,help="max time range of attribute history")
parser.add_argument('--use_func', default="sasrec", type=str,help="sasrec--No self supervised learning ; sasrec_ssl--With self supervised learning")
parser.add_argument('--t2v', default=2, type=int,help="function type of time2vector(1 or 2)")
parser.add_argument('--beta_1', default=0.9, type=float,help="param of adam optimizer")
parser.add_argument('--beta_2', default=0.98, type=float,help="param of adam optimizer")
#parser.add_argument('--aug_dr', default=0.5, type=float)

parser.add_argument('--time_use', default="concat", type=str,help="None--No time vector; concat--concat time vector with attribute vector; sum--sum time vector with attribute vector")
parser.add_argument('--attr_res', default="history_and_self", type=str,help="history_and_self--use both attributes and items; history--only use attributes; self--only use items")
parser.add_argument('--attr_res_concat', default=1, type=int,help="if 1,concat items final vector with attributes vector; else,sum")

parser.add_argument('--base_model', default='SASREC', type=str,help="GRU4REC or SASREC")
parser.add_argument('--GRU_layers', default=1, type=int)
parser.add_argument('--eval_batch', default=2, type=int,help="batch size during the eval phase")
parser.add_argument('--patience', default=10, type=int)
parser.add_argument('--time_vec_divide', default=5, type=int,help="Divisor of time vector")
parser.add_argument('--time_max', default=192, type=int,help="Upper limit of time range")
parser.add_argument('--hist_merge', default="concat", type=str,help="The fusion method between attributes")
parser.add_argument('--seed', default=2025, type=int)
parser.add_argument('--ssl_alpha', default=0.2, type=float,help="alpha in self supervised learning")
parser.add_argument('--temperature', default=0.01, type=float,help="temperature in self supervised learning")
parser.add_argument('--hete', default=False, type=bool,help="if output heterogeneity result")
parser.add_argument('--aug_dr', default=0.3, type=float,help="mask ratio in self supervised learning phrase")
args = parser.parse_args()


import numpy as np
import random


if __name__ == '__main__':
    args.loss = "CE"
    if not os.path.isdir(args.dataset + '_' + args.train_dir):
        os.makedirs(args.dataset + '_' + args.train_dir)
        time.sleep(1)
        run_dir = f"{args.dataset}_{args.train_dir}"
        subdirs = [
            "hete",
            "ssl_loss"
        ]
        for d in subdirs:
            os.makedirs(os.path.join(run_dir, d), exist_ok=True)
        hete_subdirs = [
            "test",
            "valid"
        ]
        run_dir = os.path.join(run_dir, "hete")
        for d in hete_subdirs:
            os.makedirs(os.path.join(run_dir, d), exist_ok=True)

    combine = [args.use_func, args.time_use, args.attr_res, args.attr_res_concat, args.time_vec_divide, args.time_max, args.hist_merge, args.attr_length,
               args.attr_hidden_units, args.seed, args.ssl_alpha, args.temperature, args.aug_dr, args.t2v, args.attr_maxlen]
    this_combine = [str(element) for element in combine]#use_func time_use attr_res attr_res_concat gcn_depth propalpha gc_layer time_vec_divide time_max hist_merge
    this_combine = '-'.join(this_combine)
    args.this_combine = this_combine
    if args.if_test != "1":
        with open(os.path.join(args.dataset + '_' + args.train_dir,
                               f'args_{args.lr}_{args.l2_emb}_{args.dropout_rate}_{args.attr_maxlen}_{args.attr_length}_{args.beta_1}_{args.beta_2}_{this_combine}_{args.file_suffix}.txt'),
                  'w') as f:
            f.write('\n'.join([str(k) + ',' + str(v) for k, v in sorted(vars(args).items(), key=lambda x: x[0])]))
        print("file maked")
        f.close()

    print("Hyperparameters:")
    print(json.dumps(vars(args), separators=(',', ':')))

    # global dataset
    dataset = data_partition(args.dataset,  args.attr_length,args.hete)
    train_item_set = list(set_exclude_last_two(args.dataset))
    [user_train, user_valid, user_test, usernum, itemnum, items_attr,User,user_group] = dataset

    num_batch = len(user_train) // args.batch_size  # tail? + ((len(user_train) % args.batch_size) != 0)
    if len(user_train) - args.batch_size * num_batch >= 0:
        num_batch += 1
    cc = 0.0
    for u in user_train:
        cc += len(user_train[u])
    print('average sequence length: %.2f' % (cc / len(user_train)))
    if args.if_test != "1":
        f    = open(os.path.join(f"{args.dataset}_{args.train_dir}",
                              f'logs_{args.lr}_{args.l2_emb}_{args.dropout_rate}_{args.attr_maxlen}_{args.attr_length}_{args.beta_1}_{args.beta_2}_{this_combine}_{args.file_suffix}.txt'),
                 'w')
        f_2 = open(os.path.join(f"{args.dataset}_{args.train_dir}/ssl_loss",
                              f'ssl_loss_{args.lr}_{args.l2_emb}_{args.dropout_rate}_{args.attr_maxlen}_{args.attr_length}_{args.beta_1}_{args.beta_2}_{this_combine}_{args.file_suffix}.txt'),
                 'w')
    sampler = WarpSampler(user_train, user_valid, user_test, usernum, itemnum, batch_size=args.batch_size,
                          maxlen=args.maxlen, n_workers=1)

    model = SASRec(usernum, itemnum, items_attr, args)  # no ReLU activation in original SASRec implementation?
    for name, param in model.named_parameters():
        set_seed(args.seed)
        try:
            if args.base_model == "GRU4REC":
                if 'weight_ih_l0' in name:
                    torch.nn.init.xavier_uniform_(param.data)
                elif 'weight_hh_l0' in name:
                    torch.nn.init.xavier_uniform_(param.data)
                elif 'embedding' in name:
                    torch.nn.init.xavier_normal_(param.data)
            else:
                torch.nn.init.xavier_normal_(param.data)
        except:
            pass
    model.to(args.device)
    model.train()  # enable model training
    epoch_start_idx = 1
    ce_loss = torch.nn.CrossEntropyLoss()
    adam_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(args.beta_1,args.beta_2),weight_decay=args.l2_emb)
    T = 0.0
    t0 = time.time()
    best_valid_ndcg_100=0
    patience = 0
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.args.if_train=True

        ce_loss_lis = []
        ssl_loss_lis = [[] for _ in range(args.attr_length)]
        if args.inference_only: break  # just to decrease identition
        count = 0
        start = time.perf_counter()
        for step in tqdm(range(num_batch), total=num_batch, ncols=70, leave=False, unit='b'):
            count+=1
            loss = 0

            if args.attr_res != "None":
                model.attrEmb_total_update()
            model.ItemEmb_total_update()

            u, seq, pos = sampler.next_batch()  # tuples to ndarray
            u, seq, pos = np.array(u), np.array(seq), np.array(pos)  # u是从1开始的

            pos_logits, neg_logits = model(u, seq, pos)  # [batch_size,seq_length],[batch_size,seq_length,item_num]
            adam_optimizer.zero_grad()
            logits = torch.cat((pos_logits.unsqueeze(-1), neg_logits[:,:,1:]), dim=-1)
            logits = logits.view(pos_logits.shape[0] * args.maxlen, -1)
            labels = torch.zeros(pos_logits.shape[0]*args.maxlen,dtype=torch.long).to(args.device)
            indices = np.where(pos != 0)
            flattened_indices = indices[0] * args.maxlen + indices[1]
            temp_ce_loss = ce_loss(logits[flattened_indices], labels[flattened_indices])
            loss = temp_ce_loss
            ce_loss_lis.append(temp_ce_loss.item())

            if args.use_func == "sasrec_ssl":
                chosen_items = random.sample(train_item_set, 512)
                ssl_range = torch.tensor(chosen_items, device=args.device)
                for index in range(args.attr_length):
                    temp_ssl_loss = ssl_loss(model.all_augmented_hist_tensor[index][ssl_range],
                                                                             model.all_augmented_hist_tensor_2[index][ssl_range], args.temperature)
                    ssl_loss_lis[index].append(args.ssl_alpha * temp_ssl_loss.item())
                    loss += args.ssl_alpha * temp_ssl_loss

            loss.backward()

            adam_optimizer.step()

        set_epoch = 0
        if epoch % int(args.eval_step) == 0 and epoch>=set_epoch:
            model.eval()
            eval_start = time.perf_counter()
            with torch.no_grad():
                model.ItemEmb_total_update()
                t1 = time.time() - t0
                T += t1
                t_test = batch_evaluate(model, dataset, args,args.eval_batch)
                if args.attr_res != "None":
                    model.attrEmb_total_update("valid")
                t_valid = batch_evaluate_valid(model, dataset, args,args.eval_batch)
                if t_valid[0][5]>best_valid_ndcg_100:
                    best_valid_ndcg_100 = t_valid[0][5]
                    patience=0
                else:
                    patience+=1


                if args.if_test != "1":
                    f.write(str(t_valid) + ' ' + str(t_test) + '\n')
                    f.flush()
                print(
                    'epoch:%d, time: %f(s)  patience:%d  best_valid_ndcg:%.4f\nvalid (NDCG@1/5/10/20/50/100: %.4f,%.4f,%.4f,%.4f,%.4f,%.4f, HR@1/5/10/20/50/100: %.4f,%.4f,%.4f,%.4f,%.4f,%.4f)\ntest (NDCG@1/5/10/20/50/100: %.4f,%.4f,%.4f,%.4f,%.4f,%.4f, HR@1/5/10/20/50/100: %.4f,%.4f,%.4f,%.4f,%.4f,%.4f)'
                    % (
                    epoch, T, patience,best_valid_ndcg_100,t_valid[0][0], t_valid[0][1], t_valid[0][2], t_valid[0][3], t_valid[0][4], t_valid[0][5],
                    t_valid[1][0], t_valid[1][1], t_valid[1][2], t_valid[1][3], t_valid[1][4], t_valid[1][5],
                    t_test[0][0], t_test[0][1], t_test[0][2], t_test[0][3], t_test[0][4], t_test[0][5],
                    t_test[1][0], t_test[1][1], t_test[1][2], t_test[1][3], t_test[1][4], t_test[1][5]))
                if patience>=args.patience:
                    print(f"patience>={args.patience},model exit.\n\n\n")
                    next_sign = 1
                else:
                    next_sign = 0




                t0 = time.time()
            eval_end=time.perf_counter()
            print("eval time consuming:",round(eval_end-eval_start,2))
            model.train()
            if args.attr_res != "None":
                model.release_mem()

        if next_sign == 1:
            break


        if epoch == args.num_epochs:
            folder = args.dataset + '_' + args.train_dir
            fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
            fname = fname.format(args.num_epochs, args.lr, args.num_blocks, args.num_heads, args.hidden_units,
                                 args.maxlen)
            torch.save(model.state_dict(), os.path.join(folder, fname))
    if args.if_test != "1":
        f.close()
    sampler.close()
    print("Done")


'''
python main.py --train_dir=default --maxlen=20 --dropout_rate=0.6 --device=cuda:0 --if_test=1 --batch_size=64 --attr_maxlen=10 --lr=0.0005 --l2_emb=0.0001 --eval_step=1 --beta_1=0.9 --beta_2=0.98 --file_suffix=TEST 
'''


