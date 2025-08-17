import time
import pandas
from itertools import accumulate
from torch import nn
import math
import torch
import numpy as np
from periodic_activations import SineActivation
from TGAT_time import TimeEmbedding
import subprocess
import torch.nn.functional as F
torch.set_printoptions(precision=7)
from recbole.model.layers import TransformerEncoder


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, args):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        # 仅 Query 和 Key 使用线性层
        self.query_linear = nn.Linear(d_model, d_model)
        self.key_linear = nn.Linear(d_model, d_model)

        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.d_k)

    def MH(self, input, key_padding_mask=None, mask_lis=None, padding_tensor=None):
        """
                input: [batch_size, seq_len, d_model]
                attr_input: 未使用，可以忽略
                key_padding_mask: [batch_size, seq_len]，1 表示需要屏蔽的位置
                """
        batch_size, seq_len, d_model = input.size()

        # 2. 计算所有时间步的 Key
        key = self.key_linear(input)  # [batch_size, seq_len, d_model]
        key = key.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,
                                                                                2)  # [batch_size, num_heads, seq_len, d_k]
        key = key.contiguous().view(batch_size * self.num_heads, seq_len,
                                    self.d_k)  # [batch_size*num_heads, seq_len, d_k]

        # 1. 计算最后一个时间步的 Query
        query = self.query_linear(input[:, -1, :])  # [batch_size, d_model]
        query = query.view(batch_size, self.num_heads, self.d_k)  # [batch_size, num_heads, d_k]
        # 将 batch_size 和 num_heads 维度合并以便使用 bmm
        query = query.contiguous().view(batch_size * self.num_heads, 1, self.d_k)  # [batch_size*num_heads, d_k]

        # 3. Value 保持原始输入
        value = input.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,
                                                                                    2)  # [batch_size, num_heads, seq_len, d_k]
        value = value.contiguous().view(batch_size * self.num_heads, seq_len,
                                        self.d_k)  # [batch_size*num_heads, seq_len, d_k]

        # 4. 计算注意力分数
        # [batch_size*num_heads, d_k] @ [batch_size*num_heads, d_k, seq_len] -> [batch_size*num_heads, seq_len]
        scores = torch.bmm(query, key.transpose(1, 2)) * self.scale  # [batch_size*num_heads,1, seq_len]

        # 5. 应用掩码（如果有）
        if key_padding_mask is not None:
            # key_padding_mask 的形状为 [batch_size, seq_len]
            # 扩展为 [batch_size*num_heads, seq_len]
            key_padding_mask = key_padding_mask.unsqueeze(1).repeat(1, self.num_heads, 1).view(
                batch_size * self.num_heads, 1, seq_len)
            scores = scores.masked_fill(key_padding_mask == 1, -1e8)

        scores = scores.squeeze(1)
        # 6. 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)  # [batch_size*num_heads, seq_len]

        # 7. 计算注意力输出
        # [batch_size*num_heads, seq_len] x [batch_size*num_heads, seq_len, d_k] -> [batch_size*num_heads, d_k]
        attention_weights = attention_weights.unsqueeze(1)  # [batch_size*num_heads, 1, seq_len]
        attention_output = torch.bmm(attention_weights, value)  # [batch_size*num_heads, 1, d_k]
        attention_output = attention_output.squeeze(1)  # [batch_size*num_heads, d_k]

        # 8. 合并多头
        attention_output = attention_output.view(batch_size, self.num_heads * self.d_k)  # [batch_size, d_model]

        return attention_output, attention_weights.view(batch_size, self.num_heads, seq_len)

    def forward(self, input, key_padding_mask=None, mask=None, padding_tensor=None):
        if mask == None and padding_tensor == None:
            attention_output, attention_weights = self.MH(input, key_padding_mask)
            return attention_output, attention_weights
        else:
            mask = mask.unsqueeze(-1)  # [batch_size, seq_len, 1]
            mod_input = input * (1 - mask) + padding_tensor * mask
            attention_output, attention_weights = self.MH(mod_input, key_padding_mask)
            return attention_output, attention_weights


def handle_dynamic_attr_hist(hist, dataset):
    hist = list(map(int, str(hist).split('/')))
    if "douban" in dataset:
        hist = list(map(lambda x: x + 1, hist))
    return hist


def handle_dynamic_attr_timestamp_hist(hist, dataset, key_word=None):
    hist = list(map(lambda x: int(float(x)), str(hist).split('/')))
    # hist = list(map(int, str(hist).split('/')))
    if key_word == "pub_year":
        hist = [max(1, x) for x in hist]
        hist = [min(2019, x) for x in hist]
    return hist


def generate_new_list(lst):
    return list(accumulate(lst[::-1]))[::-1]

def handle_dynamic_attr_timestamp_diff(hist, dataset, key_word=None):
    hist = list(map(int, str(hist).split('/')))
    if key_word == "total span":
        hist = generate_new_list(hist)
    hist = list(map(lambda x: x + 1, hist))
    return hist

class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = inputs.transpose(-1, -2)
        outputs = self.conv1(outputs)
        outputs = self.dropout1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.dropout2(outputs)
        outputs = outputs.transpose(-1, -2)  # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

class SASRec(torch.nn.Module):
    def __init__(self, user_num, item_num, items_attr, args):

        super(SASRec, self).__init__()
        self.args = args
        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device


        self.plus_param = 0
        if "history" in args.attr_res:
            if "concat" in args.time_use and ("sasrec" in args.use_func or args.use_func == "GNN"):
                if args.hist_merge == "mean" or args.hist_merge == "weightedsum":
                    self.plus_param += 2
                else:
                    self.plus_param += args.attr_length * 2
            else:
                if args.hist_merge == "mean" or args.hist_merge == "weightedsum":
                    self.plus_param += 1
                else:
                    self.plus_param += args.attr_length
        if "self" in args.attr_res:
            self.plus_param += 1
        self.final_emb_size = args.hidden_units + args.attr_hidden_units * (self.plus_param)
        self.item_emb = nn.Embedding(self.item_num+2, self.args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.maxlen + 1, self.final_emb_size, padding_idx=0)  # TO IMPROVE
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)
        self.attention_layernorms = torch.nn.ModuleList()  # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()
        self.last_layernorm = torch.nn.LayerNorm(self.final_emb_size, eps=1e-8)
        #
        for _ in range(args.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(self.final_emb_size, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)
            new_attn_layer = torch.nn.MultiheadAttention(self.final_emb_size,
                                                         args.num_heads,
                                                         args.dropout_rate)
            self.attention_layers.append(new_attn_layer)
            new_fwd_layernorm = torch.nn.LayerNorm(self.final_emb_size, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)
            new_fwd_layer = PointWiseFeedForward(self.final_emb_size, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

        '''
        attr embedding
        '''
        self.dataset_prepare(items_attr,args)

        self.attention_mask = [0 for _ in range(self.args.attr_length)]
        self.item_emb4attr = torch.nn.Embedding(self.item_num + 4, args.attr_hidden_units, padding_idx=self.item_num + 2)
        if self.args.hist_merge == "weightedsum":
            self.attr_hist_total_merge = torch.nn.Linear(args.attr_hidden_units * (1 + int("sasrec" in self.args.use_func and "concat" in self.args.time_use)), 1)
        self.attr_self_total_merge = torch.nn.Linear(args.attr_hidden_units, 1)


        self.standared_MH = torch.nn.ModuleList(
            [MultiHeadAttention(args.attr_hidden_units * (1 + int("concat" in args.time_use)), 4, self.args) for _ in range(self.args.attr_length * 2)])
        '''
        TIME2VEC
        '''
        if self.args.t2v == 1:
            self.t2v = SineActivation(1, self.args.attr_hidden_units)
        elif self.args.t2v == 2:
            self.t2v = TimeEmbedding(self.args.attr_hidden_units)

        '''GRU4REC'''
        self.gru_layers = nn.GRU(
            input_size=self.final_emb_size,
            hidden_size=self.final_emb_size,
            num_layers=self.args.GRU_layers,
            bias=False,
            batch_first=True,
        )
        self.dense = nn.Linear(self.final_emb_size, self.final_emb_size)

        self.LayerNorm = nn.LayerNorm(self.final_emb_size, eps=1e-12)
        self.dropout = torch.nn.Dropout(p=self.args.dropout_rate)
        self.output_ffn = nn.Linear(self.final_emb_size, self.final_emb_size)
        self.output_gelu = nn.GELU()
        self.output_ln = nn.LayerNorm(self.final_emb_size, eps=1e-12)
        self.output_bias = nn.Parameter(torch.zeros(self.item_num+1))
        self.position_embeddings = nn.Embedding(args.maxlen, self.final_emb_size)
        self.attr_pad_emb = nn.Embedding(self.item_num+2, args.attr_hidden_units * (self.plus_param), padding_idx=0)


    def dataset_prepare(self,items_attr,args):
        self.items_attr = items_attr

        self.attr_max_value = [0 for _ in range(args.attr_length)]
        for k in range(args.attr_length):
            self.attr_max_value[k] = self.items_attr[f'dynamic_attr{k + 1}'].max()
        self.attr_embedding_lis = torch.nn.ModuleList([torch.nn.Embedding(self.attr_max_value[k] + 2, args.attr_hidden_units, padding_idx=0) for k in range(args.attr_length)])

        self.item_to_attrs = {}
        self.item_to_attrs[0] = {'i': 0}
        for i in range(self.args.attr_length):
            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}': 0})

            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_hist': [int(self.item_num + 2)] * self.args.attr_maxlen})
            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_time_hist': [0] * self.args.attr_maxlen})
            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_time_diff': [0] * self.args.attr_maxlen})

            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_hist_test': [int(self.item_num + 2)] * self.args.attr_maxlen})
            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_time_hist_test': [0] * self.args.attr_maxlen})
            self.item_to_attrs[0].update({f'dynamic_attr{i + 1}_time_diff_test': [0] * self.args.attr_maxlen})

        diff_keyword = "not total span"
        for idx, row in self.items_attr.iterrows():
            if "douban" in args.dataset:
                self.item_to_attrs[idx + 1] = {'i': int(row['i']) + 1}
            else:
                self.item_to_attrs[idx + 1] = {'i': int(row['i'])}
            for i in range(self.args.attr_length):
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}': row[f"dynamic_attr{i + 1}"]})
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_hist': handle_dynamic_attr_hist(row[f'dynamic_attr{i + 1}_hist'], self.args.dataset) if isinstance(
                    row[f'dynamic_attr{i + 1}_hist'], str) else []})
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_time_hist': handle_dynamic_attr_timestamp_hist(row[f'dynamic_attr{i + 1}_time_hist'],
                                                                                                                         self.args.dataset) if isinstance(
                    row[f'dynamic_attr{i + 1}_time_hist'], str) else []})
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_time_diff': handle_dynamic_attr_timestamp_diff(row[f'dynamic_attr{i + 1}_time_diff'], self.args.dataset,
                                                                                                                         diff_keyword) if isinstance(
                    row[f'dynamic_attr{i + 1}_time_diff'], str) else []})

                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_hist_test': handle_dynamic_attr_hist(row[f'dynamic_attr{i + 1}_hist_test'],
                                                                                                               self.args.dataset) if isinstance(
                    row[f'dynamic_attr{i + 1}_hist_test'], str) else []})
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_time_hist_test': handle_dynamic_attr_timestamp_hist(row[f'dynamic_attr{i + 1}_time_hist_test'],
                                                                                                                              self.args.dataset) if isinstance(
                    row[f'dynamic_attr{i + 1}_time_hist_test'], str) else []})
                self.item_to_attrs[idx + 1].update({f'dynamic_attr{i + 1}_time_diff_test': handle_dynamic_attr_timestamp_diff(row[f'dynamic_attr{i + 1}_time_diff_test'],
                                                                                                                              self.args.dataset, diff_keyword) if isinstance(
                    row[f'dynamic_attr{i + 1}_time_diff_test'], str) else []})



            for tail in ["","_test"]:
                for attr_hist_key in [f'dynamic_attr{length + 1}_hist{tail}' for length in range(self.args.attr_length)]:
                    hist_items = self.item_to_attrs[idx + 1][attr_hist_key]
                    hist_length = len(hist_items)
                    if hist_length < args.attr_maxlen:
                        padding = [int(self.item_num + 2)] * (args.attr_maxlen - hist_length)
                        self.item_to_attrs[idx + 1][attr_hist_key] = padding + hist_items
                    else:
                        self.item_to_attrs[idx + 1][attr_hist_key] = hist_items[-args.attr_maxlen:]


            for tail in ["","_test"]:
                for attr_hist_key in [f'dynamic_attr{length + 1}_time_diff{tail}' for length in range(self.args.attr_length)]:
                    hist_items = self.item_to_attrs[idx + 1][attr_hist_key]
                    hist_length = len(hist_items)
                    if hist_length < args.attr_maxlen:
                        padding = [0] * (args.attr_maxlen - hist_length)
                        self.item_to_attrs[idx + 1][attr_hist_key] = padding + hist_items
                    else:
                        self.item_to_attrs[idx + 1][attr_hist_key] = hist_items[-args.attr_maxlen:]
        self.item_to_attrs = pandas.DataFrame(self.item_to_attrs).transpose()


    def gather_indexes(self, output, gather_index):
        """Gathers the vectors at the specific positions over a minibatch"""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def get_attention_mask(self, item_seq, bidirectional=False):
        """Generate left-to-right uni-directional or bidirectional attention mask for multi-head attention."""
        attention_mask = item_seq != 0
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # torch.bool
        if not bidirectional:
            extended_attention_mask = torch.tril(
                extended_attention_mask.expand((-1, -1, item_seq.size(-1), -1))
            )
        extended_attention_mask = torch.where(extended_attention_mask, 0.0, -10000.0)
        return extended_attention_mask

    def log2feats(self, log_seqs):
        seqs = self.item_emb(torch.tensor(log_seqs, dtype=torch.long, device=self.dev))
        '''
        attr_embedding,ConLoss = self.attr_emb(torch.LongTensor(log_seqs).to(self.dev))

        or

        below
        '''
        log_seqs = np.array(log_seqs)

        log_seqs_tensor = torch.from_numpy(log_seqs).long().to(self.dev)

        if self.args.attr_res != "None":
            attr_embedding = self.total_attr_emb[log_seqs_tensor]
            if attr_embedding.dim() != seqs.dim():
                attr_embedding = attr_embedding.unsqueeze(0)
            seqs = torch.cat((seqs, attr_embedding), dim=-1)

        if self.args.base_model == 'SASREC':
            seqs *= self.item_emb.embedding_dim ** 0.5
            poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])
            poss *= (log_seqs != 0)
            seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))
            seqs = self.emb_dropout(seqs)

            tl = seqs.shape[1]  # time dim len for enforce causality
            attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

            for i in range(len(self.attention_layers)):
                seqs = torch.transpose(seqs, 0, 1)
                Q = self.attention_layernorms[i](seqs)
                mha_outputs, _ = self.attention_layers[i](Q, seqs, seqs,
                                                          attn_mask=attention_mask)
                seqs = Q + mha_outputs
                seqs = torch.transpose(seqs, 0, 1)
                seqs = self.forward_layernorms[i](seqs)
                seqs = self.forward_layers[i](seqs)

            log_feats = self.last_layernorm(seqs)  # (U, T, C) -> (U, -1, C)


            return log_feats
        elif self.args.base_model == 'GRU4REC':
            seqs = self.emb_dropout(seqs)
            gru_output, _ = self.gru_layers(seqs)
            gru_output = self.dense(gru_output)

            return gru_output


    def forward(self, user_ids, log_seqs, pos_seqs):  # for training

        log_feats = self.log2feats(log_seqs)

        pos_seqs_tensor = torch.from_numpy(pos_seqs).long().to(self.dev)
        pos_embs = self.item_emb(pos_seqs_tensor)
        if self.args.attr_res != "None":
            pos_attr_embedding = self.total_attr_emb[pos_seqs_tensor]
            pos_embs = torch.cat((pos_embs, pos_attr_embedding), dim=-1)
        # pos_embs = pos_attr_embedding

        pos_logits = (log_feats * pos_embs).sum(dim=-1)  # [batch_size,seq_length]
        if self.args.loss == "CE":
            if self.args.attr_res != "None":
                total_item_emb = torch.cat((self.total_item_emb, self.total_attr_emb), dim=-1)
            else:
                # total_item_emb = self.total_item_emb
                total_item_emb = self.item_emb.weight
            neg_logits = torch.einsum('bsi,ni->bsn', log_feats, total_item_emb)
            neg_logits = neg_logits.scatter_(2, pos_seqs_tensor.unsqueeze(-1), -1e9)
        return pos_logits, neg_logits  # pos_pred, neg_pred

    def predict(self, user_ids, log_seqs, item_indices):  # for inference
        log_feats = self.log2feats(log_seqs)  # user_ids hasn't been used yet
        final_feat = log_feats[:, -1, :]  # only use last QKV classifier, a waste
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))  # (U, I, C)
        if self.args.attr_res != "None":
            item_attr_embedding = self.total_attr_emb[item_indices, :].to(self.dev)
            item_embs = torch.cat((item_embs, item_attr_embedding), dim=-1)
        # item_embs = item_attr_embedding
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits  # preds # (U, I)

    def batch_predict(self, user_ids, log_seqs, item_indices):  # for inference
        """
        批量计算多个用户对多个候选物品的得分。

        参数:
        - user_ids: (batch_size,) 用户的 ID
        - log_seqs: (batch_size, maxlen) 用户的历史交互序列
        - item_indices: (batch_size, num_items) 每个用户对应的候选物品

        返回:
        - logits: (batch_size, num_items) 每个用户对每个候选物品的得分
        """
        # 将 log_seqs 转化为用户特征
        log_feats = self.log2feats(log_seqs)  # log_feats: (batch_size, maxlen, hidden_dim)



        # 提取每个用户最后一个时间步的特征
        final_feat = log_feats[:, -1, :]  # (batch_size, hidden_dim)

        # 将 item_indices 转化为二维的 item 索引
        item_indices_flat = item_indices.reshape(-1).to(self.dev)  # (batch_size * num_items,)

        # 计算物品的 embedding
        item_embs = self.item_emb(item_indices_flat)  # (batch_size * num_items, item_dim)
        item_embs = item_embs.view(item_indices.size(0), item_indices.size(1), -1)  # (batch_size, num_items, item_dim)
        if self.args.attr_res != "None":
            # 计算物品属性的 embedding
            item_attr_embs = self.total_attr_emb[item_indices_flat].to(self.dev)  # (batch_size * num_items, attr_dim)
            item_attr_embs = item_attr_embs.view(item_indices.size(0), item_indices.size(1), -1)  # (batch_size, num_items, attr_dim)

            # 拼接物品的主 embedding 和属性 embedding
            # item_embs = item_attr_embs
            item_embs = torch.cat((item_embs, item_attr_embs), dim=-1)  # (batch_size, num_items, combined_dim)

        # 计算用户特征与物品 embedding 的得分
        # 将用户特征扩展为 (batch_size, 1, hidden_dim)，然后与物品特征进行矩阵乘法
        logits = torch.bmm(item_embs, final_feat.unsqueeze(-1)).squeeze(-1)  # (batch_size, num_items)

        return logits

    def attr_emb(self, item_ids, stage="train", case_study=False):
        item_ids = item_ids.cpu()
        temp_item_ids = item_ids.flatten().tolist()
        result_df = self.item_to_attrs.loc[temp_item_ids]

        '''
        item_hist_length:用户和item的交互记录长度
        attr_length:选择前N个属性（用于控制是否只选最重要的属性，比如只选演员和导演）
        attr_hist_length：单个属性追溯的历史交互记录长度
        attr_hidden_units：单个属性的embedding size
        '''
        all_hist_embeddings = []
        all_augmented_hist_tensor = []
        all_augmented_hist_tensor_2 = []
        length = 0

        use_func = self.args.use_func
        self.use_func = use_func

        valid_attr_hist = [0 for _ in range(self.args.attr_length)]
        self.emb_for_aug = [0 for _ in range(self.args.attr_length)]
        self.time_for_aug = [0 for _ in range(self.args.attr_length)]
        self.all_augmented_hist_tensor = []
        self.all_augmented_hist_tensor_2 = []
        suffix = "_test" if stage == "test" else ""
        for attr_hist_key in [f'dynamic_attr{leng + 1}_hist{suffix}' for leng in range(self.args.attr_length)]:  # 一共attr_length个属性

            hist_items_tensor = result_df[attr_hist_key].tolist()  # 从预先处理好的csv中提取出对应属性的历史记录，大小为 [batch_size*item_hist_length,attr_hist_length]
            hist_items_tensor = torch.tensor(hist_items_tensor).to(self.dev)  # [batch_size*item_hist_length,attr_hist_length]

            timestamp_diff_tensor = result_df[f"dynamic_attr{length + 1}_time_diff{suffix}"].tolist()
            timestamp_diff_tensor = torch.tensor(timestamp_diff_tensor).to(self.dev)

            embeddings = self.item_emb4attr(hist_items_tensor)  # [batch_size*item_hist_length,attr_hist_length,attr_hidden_units]   已设置对应的padding_idx
            attention_mask = (hist_items_tensor == self.item_num + 2).bool()

            if self.use_func == "sasrec_ssl":
                random_num = torch.rand((hist_items_tensor.size(0), hist_items_tensor.size(1)))
                random_num_2 = torch.rand((hist_items_tensor.size(0), hist_items_tensor.size(1)))

                probability = self.args.aug_dr  # 修改的概率

                mask = (random_num < probability).to(self.dev)
                mask_2 = (random_num_2 < probability).to(self.dev)

                hist_temp_tensor = torch.full_like(hist_items_tensor, self.item_num + 2).to(self.dev)
                time_temp_tensor = torch.full_like(timestamp_diff_tensor, 0).to(self.dev)

                augmented_hist_tensor = torch.where(mask, hist_temp_tensor, hist_items_tensor)
                augmented_hist_tensor_2 = torch.where(mask_2, hist_temp_tensor, hist_items_tensor)

                augmented_time_tensor = torch.where(mask, time_temp_tensor, timestamp_diff_tensor)
                augmented_time_tensor_2 = torch.where(mask_2, time_temp_tensor, timestamp_diff_tensor)
                augmented_attention_mask = torch.where(mask, 1, attention_mask).bool()
                augmented_attention_mask_2 = torch.where(mask_2, 1, attention_mask).bool()

            valid_attr_hist[length] = (~attention_mask).sum(dim=-1)
            self.attention_mask[length] = attention_mask
            timestamp_diff_tensor = timestamp_diff_tensor.unsqueeze(-1)

            if use_func == "sasrec" or use_func == "sasrec_ssl":
                timestamp_diff_tensor = torch.clamp(timestamp_diff_tensor, max=self.args.time_max)
                if self.args.t2v == 2:
                    timestamp_diff_tensor = timestamp_diff_tensor.to(torch.float)
                    timestamp_diff_tensor = timestamp_diff_tensor / (self.args.time_max)
                    self.time_diff_vec = self.t2v(timestamp_diff_tensor).to(self.dev)
                    self.time_diff_vec = self.time_diff_vec / self.args.time_vec_divide
                elif self.args.t2v == 3:
                    timestamp_diff_tensor = timestamp_diff_tensor.to(torch.int)
                    self.time_diff_vec = self.t2v(timestamp_diff_tensor).to(self.dev)
                    self.time_diff_vec = self.time_diff_vec.squeeze(2)
                if self.args.time_use == "sum":
                    embeddings = embeddings + self.time_diff_vec
                elif self.args.time_use == "concat":
                    embeddings = torch.cat((embeddings, self.time_diff_vec), dim=-1)
                elif self.args.time_use == "None":
                    embeddings = embeddings
                else:
                    raise RuntimeError("self.args.time_use没有对应的选项")

                embeddings, scores = self.standared_MH[length](embeddings, attention_mask)
            if use_func == "mean":
                masked_embeddings = embeddings * (~attention_mask.unsqueeze(-1)).float()
                # 计算有效的部分的均值
                valid_count = (~attention_mask).sum(dim=1, keepdim=True).float()  # [batch_size*item_hist_length, 1]
                embeddings = masked_embeddings.sum(dim=1) / (valid_count + 1e-9)  # [batch_size*item_hist_length, attr_hidden_units]

            if use_func == "sasrec_ssl":
                augmented_time_tensor = torch.clamp(augmented_time_tensor, max=self.args.time_max)
                augmented_time_tensor_2 = torch.clamp(augmented_time_tensor_2, max=self.args.time_max)
                if self.args.t2v == 2:
                    augmented_time_tensor = augmented_time_tensor / (self.args.time_max)
                    augmented_time_tensor_2 = augmented_time_tensor_2 / (self.args.time_max)
                    self.augmented_time_diff_vec = self.t2v(augmented_time_tensor).to(self.dev)
                    self.augmented_time_diff_vec_2 = self.t2v(augmented_time_tensor_2).to(self.dev)
                    self.augmented_time_diff_vec = self.augmented_time_diff_vec / self.args.time_vec_divide
                    self.augmented_time_diff_vec_2 = self.augmented_time_diff_vec_2 / self.args.time_vec_divide


                augmented_hist_tensor = self.item_emb4attr(augmented_hist_tensor)
                augmented_hist_tensor_2 = self.item_emb4attr(augmented_hist_tensor_2)

                if self.args.time_use == "sum":
                    augmented_hist_tensor = augmented_hist_tensor + self.augmented_time_diff_vec
                    augmented_hist_tensor_2 = augmented_hist_tensor_2 + self.augmented_time_diff_vec_2
                elif self.args.time_use == "concat":
                    augmented_hist_tensor = torch.cat((augmented_hist_tensor, self.augmented_time_diff_vec), dim=-1)
                    augmented_hist_tensor_2 = torch.cat((augmented_hist_tensor_2, self.augmented_time_diff_vec_2), dim=-1)
                elif self.args.time_use == "None":
                    augmented_hist_tensor = augmented_hist_tensor
                    augmented_hist_tensor_2 = augmented_hist_tensor_2
                else:
                    raise RuntimeError("self.args.time_use没有对应的选项")

                augmented_hist_tensor, _ = self.standared_MH[length](augmented_hist_tensor, augmented_attention_mask)
                augmented_hist_tensor_2, _ = self.standared_MH[length](augmented_hist_tensor_2, augmented_attention_mask_2)

            if self.args.hist_merge != "concat":
                embeddings = embeddings.unsqueeze(1)
            all_hist_embeddings.append(embeddings)

            length += 1

            if self.use_func == "sasrec_ssl":
                self.all_augmented_hist_tensor.append(augmented_hist_tensor)
                self.all_augmented_hist_tensor_2.append(augmented_hist_tensor_2)

        if case_study:
            for k in range(2):
                attr_key = f'dynamic_attr{k + 1}'
                attr_tensor = result_df[attr_key].tolist()
                A = torch.tensor(attr_tensor).to(self.dev)
                for value in self.case_study_filter_lis[k]:
                    bool_mask = (A == value)
                    corresponding_B = all_hist_embeddings[k][bool_mask]
                    self.case_study_result[k][value] = corresponding_B.squeeze(1)

        hist_result = torch.cat(all_hist_embeddings, dim=1)  # [batch_size*item_hist_length,attr_length*attr_hidden_units]
        if self.args.hist_merge == "weightedsum":
            hist_weight = self.attr_hist_total_merge(hist_result).squeeze(-1)
            hist_weight = torch.softmax(hist_weight.squeeze(-1), dim=-1)
            self.hist_weight = hist_weight
            hist_result = (hist_result * hist_weight.unsqueeze(-1)).sum(dim=-2)
        elif self.args.hist_merge == "mean":
            hist_result = torch.mean(hist_result, dim=1)
        elif self.args.hist_merge == "concat":
            pass
        else:
            raise RuntimeError("不存在对应的hist merge方法")

        all_attr_embedding = []
        for loop in range(self.args.attr_length):
            attr_key = f'dynamic_attr{loop + 1}'
            attr_tensor = result_df[attr_key].tolist()  # 从预先处理好的csv中提取出对应属性的历史记录，大小为 [batch_size*item_hist_length]
            attr_tensor = torch.tensor(attr_tensor).to(self.dev)  # [batch_size*item_hist_length]
            embeddings = self.attr_embedding_lis[loop](attr_tensor)  # [batch_size*item_hist_length,attr_hidden_units]   已设置对应的padding_idx
            all_attr_embedding.append(embeddings.unsqueeze(1))

        all_attr_embedding = torch.cat(all_attr_embedding, dim=1)  # [batch_size*item_hist_length,attr_length*attr_hidden_units]
        # all_attr_embedding = torch.mean(all_attr_embedding,dim=1)

        self_weight = self.attr_self_total_merge(all_attr_embedding).squeeze(-1)
        self_weight = torch.softmax(self_weight.squeeze(-1), dim=-1)
        self.self_weight = self_weight
        all_attr_embedding = (all_attr_embedding * self_weight.unsqueeze(-1)).sum(dim=-2)

        if self.args.attr_res == "history_and_self":
            if self.args.attr_res_concat:
                result = torch.cat((hist_result, all_attr_embedding), dim=-1)
            else:
                result = hist_result + all_attr_embedding
        elif self.args.attr_res == "history":
            result = hist_result
        elif self.args.attr_res == "self":
            result = all_attr_embedding
        else:
            raise RuntimeError("attr_res没有对应的选项")

        return result

    def attrEmb_total_update(self, stage="train", case_study=False):
        total_item = torch.tensor([i for i in range(self.item_num + 1)]).unsqueeze(1).to(self.dev)
        self.total_attr_emb = self.attr_emb(total_item, stage, case_study=case_study)
        self.total_attr_emb = self.total_attr_emb.squeeze(1).to(self.dev)


        del total_item

    def ItemEmb_total_update(self):
        total_item = torch.tensor([i for i in range(self.item_num + 1)]).unsqueeze(1).to(self.args.device)
        self.total_item_emb = self.item_emb(total_item).squeeze(1)
        del total_item

    def release_mem(self):
        del self.total_attr_emb

