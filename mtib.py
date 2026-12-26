import numpy as np
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.optimization import AdamW, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from datetime import datetime

from roberta_utils import *
from dataloader import *
from dataset import get_dataset
from config import *
from utils import *
from tqdm import tqdm
import json
import os

#
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# torch.autograd.set_detect_anomaly(True)


def fix_random_seed_as(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def evaluation_transductive(args, model, eval_dataloader):
    eval_preds, eval_labels, eval_losses = [], [], []
    tqdm_dataloader = tqdm(eval_dataloader)
    model.eval()
    fast_weights = OrderedDict(model.named_parameters())  
    with torch.no_grad():
        for _, batch in enumerate(tqdm_dataloader):
            batch = tuple(t.to(args.device) for t in batch)
            input_ids, attention_mask, labels = batch

            outputs = functional_roberta_for_classification_evaluation_transductive(fast_weights=fast_weights, config=model.config, support=None, query=batch, labels=labels, is_train=False)


            # outputs = model(input_ids=input_ids,
            #         attention_mask=attention_mask,
            #         labels=labels
            #         )

            loss = outputs[0]
            logits = outputs[1]
            eval_preds += torch.argmax(logits, dim=1).cpu().numpy().tolist()
            eval_labels += labels.cpu().numpy().tolist()
            eval_losses.append(loss.item())

            tqdm_dataloader.set_description('Eval bacc: {:.4f}, acc: {:.4f}, f1: {:.4f}, loss: {:.4f}'.format(
                balanced_accuracy_score(eval_labels, eval_preds),
                np.mean(np.array(eval_labels)==np.array(eval_preds)), 
                f1_score(eval_labels, eval_preds),
                np.mean(eval_losses)
            ))

    final_bacc = balanced_accuracy_score(eval_labels, eval_preds)
    final_acc = np.mean(np.array(eval_preds)==np.array(eval_labels))
    final_f1 = f1_score(eval_labels, eval_preds)
    final_precision = precision_score(eval_labels, eval_preds)
    final_recall = recall_score(eval_labels, eval_preds)
    
    return final_bacc, final_acc, final_f1, final_precision, final_recall



def evaluation(args, model, eval_dataloader):
    eval_preds, eval_labels, eval_losses = [], [], []
    tqdm_dataloader = tqdm(eval_dataloader)
    model.eval()
    with torch.no_grad():
        for _, batch in enumerate(tqdm_dataloader):
            batch = tuple(t.to(args.device) for t in batch)
            # input_ids, attention_mask, labels = batch    
            input_ids, attention_mask,entities_input_ids, entities_attention_mask,  labels = batch     

            outputs = model(input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                    )

            loss = outputs[0]
            logits = outputs[1]
            eval_preds += torch.argmax(logits, dim=1).cpu().numpy().tolist()
            eval_labels += labels.cpu().numpy().tolist()
            eval_losses.append(loss.item())

            tqdm_dataloader.set_description('Eval bacc: {:.4f}, acc: {:.4f}, f1: {:.4f}, loss: {:.4f}'.format(
                balanced_accuracy_score(eval_labels, eval_preds),
                np.mean(np.array(eval_labels)==np.array(eval_preds)), 
                f1_score(eval_labels, eval_preds),
                np.mean(eval_losses)
            ))

    final_bacc = balanced_accuracy_score(eval_labels, eval_preds)
    final_acc = np.mean(np.array(eval_preds)==np.array(eval_labels))
    final_f1 = f1_score(eval_labels, eval_preds)
    final_precision = precision_score(eval_labels, eval_preds)
    final_recall = recall_score(eval_labels, eval_preds)
    
    return final_bacc, final_acc, final_f1, final_precision, final_recall


def get_target_loader(args, mode, tokenizer=None):
    assert mode in ('source_train', 'source_val', 'source_test', 'target_train', 'target_val', 'target_test')
    if mode == 'source_train':
        data, labels = get_dataset(args, 'train', args.source_data_type, args.source_data_path).load_dataset()
    if mode == 'source_val':
        data, labels = get_dataset(args, 'val', args.source_data_type, args.source_data_path).load_dataset()
    if mode == 'source_test':
        data, labels = get_dataset(args, 'test', args.source_data_type, args.source_data_path).load_dataset()
    if mode == 'target_train':
        data, labels = get_dataset(args, 'train', args.target_data_type, args.target_data_path).load_dataset()
    elif mode == 'target_val':
        data, labels = get_dataset(args, 'val', args.target_data_type, args.target_data_path).load_dataset()
    elif mode == 'target_test':
        data, labels, entities = get_dataset(args, 'test', args.target_data_type, args.target_data_path).load_dataset()
    
    inputs = preprocess(args, data)
    all_input_ids, all_attention_mask = tokenize(args, inputs, tokenizer)

    # tokenizer_endef = BertTokenizer.from_pretrained(r'/app/hzj/zjh/da-mstf/models/bert-base-uncased')

    entities_inputs = preprocess(args, entities)
    entities_all_input_ids, entities_all_attention_mask = tokenize(args, entities_inputs, tokenizer)
    
    dataset = TensorDataset(
                all_input_ids,
                all_attention_mask,
                entities_all_input_ids,
                entities_all_attention_mask,
                torch.tensor(labels)
                )
    
    if 'train' in mode:
        sampler = RandomSampler(dataset)
        batch_size = args.train_batchsize
    else:
        sampler = SequentialSampler(dataset)
        batch_size = args.eval_batchsize
    
    loader = DataLoader(
                dataset,  
                sampler=sampler,
                batch_size=batch_size
                )

    return loader



def functional_roberta_for_classification_evaluation_transductive(fast_weights=None, config=None, support=None, query=None, token_type_ids=None,
                                          position_ids=None, head_mask=None, inputs_embeds=None, encoder_hidden_states=None,
                                          encoder_attention_mask=None, labels=None, is_train=True):
    
    query_input_ids, query_attention_mask, q_labels = query
    
    input_ids = query_input_ids
    attention_mask =  query_attention_mask
    
    q_labels_zero = torch.zeros(len(q_labels)).cuda(0)
    
    # Step1: Embedding
    eps = np.finfo(float).eps
    
    
    outputs = functional_roberta(fast_weights, config, input_ids=input_ids, attention_mask=attention_mask,
                                 token_type_ids=token_type_ids,
                                 position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds,
                                 encoder_hidden_states=encoder_hidden_states,
                                 encoder_attention_mask=encoder_attention_mask, is_train=is_train)
    sequence_output = outputs[0]

    dropout_rate = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
    x = sequence_output[:, 0, :]
    x = F.dropout(x, dropout_rate, training=is_train)
    x = F.linear(x,
                 fast_weights['classifier.dense.weight'],
                 fast_weights['classifier.dense.bias'])
    x = torch.tanh(x)
    x = F.dropout(x, dropout_rate, training=is_train)
    

    logits = F.linear(x,
                      fast_weights['classifier.out_proj.weight'],
                      fast_weights['classifier.out_proj.bias'])
    
    # x = x.detach()
    # with torch.no_grad():
    
    N, d = x.shape[0], x.shape[1]
    
    
    pred_cls = torch.argmax(logits, 1)
    
    # all_labels = torch.cat((s_labels, q_labels_zero), 0).clone()
    all_labels = pred_cls.clone()
    
    # Step2: Graph Construction


    emb1 = torch.unsqueeze(x, 1)  # N*1*d
    emb2 = torch.unsqueeze(x, 0)  # 1*N*d
    W = (torch.sub(emb1,emb2) ** 2).mean(2)  # N*N*d -> N*N
    W = torch.exp(-W / 2)
    
        ## keep top-k values
    k=2

    if k>0:
        topk, indices = torch.topk(W, k)
        mask = torch.zeros_like(W)
        mask = mask.scatter(1, indices, 1)
        mask = ((mask+torch.t(mask))>0).type(torch.float32)      # union, kNN graph
        #mask = ((mask>0)&(torch.t(mask)>0)).type(torch.float32)  # intersection, kNN graph
        W    = W*mask
    
    W_new  = W.clone()  # 创建副本
        
    
    for i in range(0,len(pred_cls)): 
        for j in range(0,len(pred_cls)):
            if all_labels[i].item()!=all_labels[j].item():
                W_new[i][j] = torch.neg(torch.abs(W[i][j]))
            else:
                W_new[i][j] = torch.abs(W[i][j])
                
    
    W=W_new
    
    ## normalize
    D       = torch.abs(W).sum(0)
    D_sqrt_inv = torch.sqrt(1.0/(D+eps))
    D1      = torch.unsqueeze(D_sqrt_inv,1).repeat(1,N)
    D2      = torch.unsqueeze(D_sqrt_inv,0).repeat(N,1)
    S       = torch.matmul(torch.matmul(D1,W),D2)
    
    # Step3: Label Propagation, F = (I-\alpha S)^{-1}Y
    
        # Step3: Label Propagation, F = (I-\alpha S)^{-1}Y

    # ys = torch.stack((1 - s_labels, s_labels), dim=1)
    
    # import pdb
    # pdb.set_trace()

    # yu = torch.zeros(len(q_labels),2).cuda(0)
    # yu = logits[len(s_labels):].cuda(0)
    yu = logits.cuda(0)

    # y = torch.cat((ys, yu), 0)
    y = yu
    

    
    
    
    # alpha = nn.Parameter(torch.tensor([0.99]).cuda(0), requires_grad=True)
    alpha = torch.tensor([0.99]).cuda(0)
    
    
    # Final compute
    
    # n_iter = 400

    # F_preds = torch.add(torch.matmul(S, y)*alpha , (1-alpha)*y)
    # for t in range(n_iter):
    #     # with torch.no_grad():
    #     # F_preds = torch.matmul(S, F_preds)*alpha + (1-alpha)*y
    #     # F_preds = torch.add(torch.matmul(torch.matmul(S, F_preds),alpha) , torch.matmul((1-alpha),y))
    #     F_preds = torch.add(torch.matmul(S, F_preds)*alpha, (1-alpha)*y)
    
    # F_preds = torch.matmul(torch.inverse(torch.eye(N).cuda(0) - alpha * S + eps), y)
    # F_preds = torch.matmul(torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0),(alpha * S)) , eps)), y)
    inv_matrix = torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0), (alpha * S)) ,eps))
    
    # inv_matrix = torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0), (alpha * S), eps))
    F_preds = torch.matmul(inv_matrix, y)
    
    # F_preds = F
    # logits = F_preds.softmax(dim=1)
    # logits = F_preds
    
    logits = F_preds
    


    loss = None
    if labels is not None:
        if config.num_labels == 1:
            # We are doing regression
            loss = F.mse_loss(logits.view(-1), labels.view(-1))
        else:
            labels= labels.view(-1).to(torch.long)
            
            loss = F.cross_entropy(logits.view(-1, config.num_labels), labels)

    output = (logits,) + outputs[2:]
    # import pdb
    # pdb.set_trace()
    return ((loss,) + output) if loss is not None else output


def functional_roberta_for_classification_transductive(fast_weights=None, config=None, support=None, query=None, token_type_ids=None,
                                          position_ids=None, head_mask=None, inputs_embeds=None, encoder_hidden_states=None,
                                          encoder_attention_mask=None, labels=None, is_train=True,alpha_used=0.99):
    
    # support_input_ids, support_attention_mask, s_labels = support
    # query_input_ids, query_attention_mask, q_labels = query
    support_input_ids, support_attention_mask,entities_support_input_ids, entities_support_attention_mask, s_labels = support

    query_input_ids, query_attention_mask, entities_query_input_ids, entities_query_attention_mask, q_labels = query
    
    input_ids = torch.cat((support_input_ids, query_input_ids), dim=0)
    attention_mask = torch.cat((support_attention_mask, query_attention_mask), dim=0)

    entities_input_ids = torch.cat((entities_support_input_ids, entities_query_input_ids), dim=0)
    entities_attention_mask = torch.cat((entities_support_attention_mask, entities_query_attention_mask), dim=0)
    
    q_labels_zero = torch.zeros(len(q_labels)).cuda(0)
    
    # Step1: Embedding
    eps = np.finfo(float).eps
    # import pdb
    # pdb.set_trace()
    
    
    outputs = functional_roberta(fast_weights, config, input_ids=input_ids, attention_mask=attention_mask,
                                 token_type_ids=token_type_ids,
                                 position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds,
                                 encoder_hidden_states=encoder_hidden_states,
                                 encoder_attention_mask=encoder_attention_mask, is_train=is_train)

    entities_outputs = functional_roberta(fast_weights, config, input_ids=entities_input_ids, attention_mask=entities_attention_mask,
                            token_type_ids=token_type_ids,
                            position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds,
                            encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask, is_train=is_train)


    sequence_output = outputs[0]

    entities_sequence_output = entities_outputs[0]


    dropout_rate = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
    x = sequence_output[:, 0, :]
    x = F.dropout(x, dropout_rate, training=is_train)
    x = F.linear(x,
                 fast_weights['classifier.dense.weight'],
                 fast_weights['classifier.dense.bias'])
    x = torch.tanh(x)
    x = F.dropout(x, dropout_rate, training=is_train)
    

    logits = F.linear(x,
                      fast_weights['classifier.out_proj.weight'],
                      fast_weights['classifier.out_proj.bias'])

    
    en_x = entities_sequence_output[:, 0, :] # torch.Size([8, 768])
    en_x = F.dropout(en_x, dropout_rate, training=is_train) #torch.Size([8, 768])
    en_x = F.linear(en_x,
                fast_weights['classifier.dense.weight'],
                fast_weights['classifier.dense.bias'])  #torch.Size([8, 768])

    en_x = torch.tanh(en_x)  # torch.Size([8, 768])
    en_x = F.dropout(en_x, dropout_rate, training=is_train) # torch.Size([8, 768])

    entities_logits = F.linear(en_x,
                fast_weights['classifier.out_proj.weight'],
                fast_weights['classifier.out_proj.bias'])   # torch.Size([8, 2])

    
    # x = x.detach()
    # with torch.no_grad():
    
    N, d = x.shape[0], x.shape[1]
    
    
    pred_cls = torch.argmax(logits, 1)
    entities_pred_cls = torch.argmax(entities_logits, 1)

    
    all_labels = torch.cat((s_labels, pred_cls[len(s_labels):]), 0).clone()

    entities_all_labels = torch.cat((s_labels, entities_pred_cls[len(s_labels):]), 0).clone()

    
    # Step2: Graph Construction


    emb1 = torch.unsqueeze(x, 1)  # N*1*d
    emb2 = torch.unsqueeze(x, 0)  # 1*N*d
    W = (torch.sub(emb1,emb2) ** 2).mean(2)  # N*N*d -> N*N
    W = torch.exp(-W / 2)

    entities_emb1 = torch.unsqueeze(en_x, 1)  # N*1*d
    entities_emb2 = torch.unsqueeze(en_x, 0)  # 1*N*d
    entities_W = (torch.sub(entities_emb1,entities_emb2) ** 2).mean(2)  # N*N*d -> N*N
    entities_W = torch.exp(-entities_W / 2)
    
        ## keep top-k values
    k=0

    if k>0:
        topk, indices = torch.topk(W, k)
        mask = torch.zeros_like(W)
        mask = mask.scatter(1, indices, 1)
        mask = ((mask+torch.t(mask))>0).type(torch.float32)      # union, kNN graph
        #mask = ((mask>0)&(torch.t(mask)>0)).type(torch.float32)  # intersection, kNN graph
        W    = W*mask

    W_new  = W.clone()  # 创建副本 
    W_old = W.clone() 
    for i in range(0,len(pred_cls)): 
        for j in range(0,len(pred_cls)):
            if all_labels[i].item()!=all_labels[j].item():
                W_new[i][j] = torch.neg(torch.abs(W[i][j]))
            else:
                W_new[i][j] = torch.abs(W[i][j])
                
    
    W=W_new

    #构建实体链接矩阵
    

    if k>0:
        topk, indices = torch.topk(entities_W, k)
        mask = torch.zeros_like(entities_W)
        mask = mask.scatter(1, indices, 1)
        mask = ((mask+torch.t(mask))>0).type(torch.float32)      # union, kNN graph
        #mask = ((mask>0)&(torch.t(mask)>0)).type(torch.float32)  # intersection, kNN graph
        entities_W    = entities_W*mask
    
    entities_W_new  = entities_W.clone()  # 创建副本
        



    # for i in range(0,len(entities_pred_cls)): 
    #     for j in range(0,len(entities_pred_cls)):
    #         if all_labels[i].item()!=all_labels[j].item():
    #             entities_W_new[i][j] = torch.neg(torch.abs(entities_W[i][j]))
    #         else:
    #             entities_W_new[i][j] = torch.abs(entities_W[i][j])
    # entities_W=entities_W_new

    # kl_loss = kl_divergence(W_old, entities_W)
    kl_loss = kl_divergence(entities_W, W_old)


    # import pdb
    # pdb.set_trace()
    
    ## normalize
    D       = torch.abs(W).sum(0)
    D_sqrt_inv = torch.sqrt(1.0/(D+eps))
    D1      = torch.unsqueeze(D_sqrt_inv,1).repeat(1,N)
    D2      = torch.unsqueeze(D_sqrt_inv,0).repeat(N,1)
    S       = torch.matmul(torch.matmul(D1,W),D2)
    
    # Step3: Label Propagation, F = (I-\alpha S)^{-1}Y
    
        # Step3: Label Propagation, F = (I-\alpha S)^{-1}Y

    ys = torch.stack((1 - s_labels, s_labels), dim=1)
    
    # import pdb
    # pdb.set_trace()

    # yu = torch.zeros(len(q_labels),2).cuda(0)
    yu = logits[len(s_labels):].cuda(0)

    y = torch.cat((ys, yu), 0)
    

    
    
    
    # alpha = nn.Parameter(torch.tensor([0.99]).cuda(0), requires_grad=True)
    # alpha = torch.tensor([0.99]).cuda(0)
    alpha = alpha_used.cuda(0)

    
    
    # Final compute
    
    # n_iter = 400

    # F_preds = torch.add(torch.matmul(S, y)*alpha , (1-alpha)*y)
    # for t in range(n_iter):
    #     # with torch.no_grad():
    #     # F_preds = torch.matmul(S, F_preds)*alpha + (1-alpha)*y
    #     # F_preds = torch.add(torch.matmul(torch.matmul(S, F_preds),alpha) , torch.matmul((1-alpha),y))
    #     F_preds = torch.add(torch.matmul(S, F_preds)*alpha, (1-alpha)*y)
    
    # F_preds = torch.matmul(torch.inverse(torch.eye(N).cuda(0) - alpha * S + eps), y)
    # F_preds = torch.matmul(torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0),(alpha * S)) , eps)), y)
    inv_matrix = torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0), (alpha * S)) ,eps))
    
    # inv_matrix = torch.inverse(torch.add(torch.sub(torch.eye(N).cuda(0), (alpha * S), eps))
    F_preds = torch.matmul(inv_matrix, y)
    
    # F_preds = F
    # logits = F_preds.softmax(dim=1)
    # logits = F_preds
    
    logits = F_preds[len(s_labels):]

    # all_labels_ground = torch.cat((s_labels, q_labels), 0)#.clone()
    # entities_logits = entities_logits[len(s_labels):]

    


    loss = None
    if labels is not None:
        if config.num_labels == 1:
            # We are doing regression
            loss = F.mse_loss(logits.view(-1), labels.view(-1)) + 0.2 *kl_loss #+ 0.2 * F.mse_loss(entities_logits[len(s_labels):].view(-1), labels.view(-1))
        else:
            labels= labels.view(-1).to(torch.long)
            # import pdb
            # pdb.set_trace()
            
            loss = F.cross_entropy(logits.view(-1, config.num_labels), labels) + 0.2 *kl_loss #+ 0.2 * F.cross_entropy(entities_logits[len(s_labels):].view(-1, config.num_labels), labels)

    output = (logits,) + outputs[2:]
    # import pdb
    # pdb.set_trace()
    return ((loss,) + output) if loss is not None else output

def kl_divergence(p_phi, q):
    """
    计算两个伯努利分布之间的KL散度。
    
    参数:
    p_phi -- 条件概率分布 P_Φ(G_s|G_h)
    q -- 变分分布 Q(G_s)
    
    返回:
    KL散度的值
    """
    # 避免计算log(0)的情况，给p_phi和q添加一个小的正数epsilon
    # epsilon = 1e-9
    # p_phi = torch.clamp(p_phi, epsilon, 1 - epsilon)
    # q = torch.clamp(q, epsilon, 1 - epsilon)
    
    # 计算KL散度
    # kl_div = torch.sum(p_phi * torch.log(p_phi / q))
    # kl_div = torch.sum(p_phi * (torch.log(p_phi) - torch.log(q)))
    kl_div = F.kl_div(p_phi.log(), q, reduction='batchmean')
    return kl_div


def adapt(args):
    fix_random_seed_as(args.seed)
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not args.output_dir:
        args.output_dir = datetime.now().strftime("%Y%m%d%H%M%S")
    export_root = os.path.join(EXPERIMENT_ROOT_FOLDER, args.output_dir)
    if not os.path.exists(export_root):
        os.makedirs(export_root)
    
    tokenizer = AutoTokenizer.from_pretrained(args.lm_model)
    # training data
    data, labels, entities = get_dataset(args, 'train', args.source_data_type, args.source_data_path).load_dataset()
    inputs = preprocess(args, data)
    all_input_ids, all_attention_mask = tokenize(args, inputs, tokenizer)

    entities_inputs = preprocess(args, entities)
    entities_all_input_ids, entities_all_attention_mask = tokenize(args, entities_inputs, tokenizer)  #tokenize_endef(args, entities_inputs, tokenizer_endef)

    train_dataset = TensorDataset(
                all_input_ids,
                all_attention_mask,
                entities_all_input_ids,
                entities_all_attention_mask,
                torch.tensor(labels)
                )
    # train_dataset = TensorDataset(
    #             all_input_ids,
    #             all_attention_mask,
    #             torch.tensor(labels)
    #             )
    train_dataloader = DataLoader(
                train_dataset,  
                sampler=InfiniteSampler(train_dataset),
                batch_size=args.train_batchsize
                )
    train_iter = iter(train_dataloader)
    # query data
    target_data, target_labels, target_entities = get_dataset(args, 'val', args.target_data_type, args.target_data_path).load_dataset()
    pos_ids = (target_labels == 1).nonzero()[0]
    neg_ids = (target_labels == 0).nonzero()[0]
    # pos_ids = np.random.permutation(pos_ids)
    # neg_ids = np.random.permutation(neg_ids)
    
    query_data, query_labels, val_data, val_labels = [], [], [], []
    query_entities, val_entities = [],[]

    for i, j in zip(pos_ids[:args.num_shots], neg_ids[:args.num_shots]):
        query_data.append(target_data[i])
        query_entities.append(target_entities[i])
        query_labels.append(1)

        query_data.append(target_data[j])
        query_entities.append(target_entities[j])
        query_labels.append(0)
    
    inputs = preprocess(args, query_data)
    all_input_ids, all_attention_mask = tokenize(args, inputs, tokenizer)

    query_entities_inputs = preprocess(args, query_entities)
    query_entities_all_input_ids, query_entities_all_attention_mask =  tokenize(args, query_entities_inputs, tokenizer)  #tokenize_endef(args, query_entities_inputs, tokenizer_endef)

    query_dataset = TensorDataset(
            all_input_ids,
            all_attention_mask,
            query_entities_all_input_ids,
            query_entities_all_attention_mask,
            torch.tensor(query_labels)
            )
    # query_dataset = TensorDataset(
    #             all_input_ids,
    #             all_attention_mask,
    #             torch.tensor(query_labels)
    #             )
    query_loader = DataLoader(
                query_dataset,  
                sampler=RandomSampler(query_dataset),
                batch_size=args.train_batchsize
                )
    # val data
    for i in pos_ids[args.num_shots:]:
        val_data.append(target_data[i])
        val_entities.append(target_entities[i])
        val_labels.append(1)
    for j in neg_ids[args.num_shots:]:
        val_data.append(target_data[j])
        val_entities.append(target_entities[j])
        val_labels.append(0)
    inputs = preprocess(args, val_data)
    all_input_ids, all_attention_mask = tokenize(args, inputs, tokenizer)

    val_entities_inputs = preprocess(args, val_entities)
    val_entities_all_input_ids, val_entities_all_attention_mask = tokenize(args, val_entities_inputs, tokenizer) #tokenize_endef(args, val_entities_inputs, tokenizer_endef)

    # val_dataset = TensorDataset(
    #             all_input_ids,
    #             all_attention_mask,
    #             torch.tensor(val_labels)
    #             )
    val_dataset = TensorDataset(
                all_input_ids,
                all_attention_mask,
                val_entities_all_input_ids,
                val_entities_all_attention_mask,
                torch.tensor(val_labels)
                )
    val_dataloader = DataLoader(
                val_dataset,  
                sampler=RandomSampler(val_dataset),
                batch_size=args.eval_batchsize
                )

    # test data
    test_dataloader = get_target_loader(args, mode='target_test', tokenizer=tokenizer)
    
    model = AutoModelForSequenceClassification.from_pretrained(args.lm_model,
                                                               num_labels=2, 
                                                               output_attentions=False, 
                                                               output_hidden_states=False
                                                               )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate_meta)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer,
                                                           T_max=args.num_iterations,
                                                           eta_min=args.learning_rate_meta*args.lr_decay_meta)
    inner_loop_optimizer = LSLRGradientDescentLearningRule(device=args.device,
                                                           total_num_inner_loop_steps=args.num_updates,
                                                           init_learning_rate=args.learning_rate_learner,
                                                           use_learnable_lr=True,
                                                           lr_of_lr=args.learning_rate_lr,
                                                           lr_of_alpha = args.lr_of_alpha)
    inner_loop_optimizer.initialize(names_weights_dict=model.named_parameters())
    
    print('***** Running adaptation *****')
    
    losses = []
    scaler = torch.cuda.amp.GradScaler()
    trange = tqdm(range(args.num_iterations))
    best_bacc, best_acc, best_f1, _, _ = evaluation(args, model, val_dataloader)
    # best_bacc, best_acc, best_f1, _, _ = evaluation_transductive(args, model, val_dataloader)
    
    for i in trange:
        model.train()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            mean_outer_loss = 0.
            meta_gradients = []
            task_similarity = []
            for j in range(args.num_pi):
                support = tuple(t.to(args.device) for t in next(train_iter))
                fast_weights = OrderedDict(model.named_parameters())  # start from original params
                for k in range(args.num_updates):
                    # input_ids, attention_mask, labels = support
                    input_ids, attention_mask, entities_input_ids, entities_attention_mask, labels = support

                    outputs = functional_roberta_for_classification(fast_weights, model.config, 
                                                                    input_ids=input_ids, 
                                                                    attention_mask=attention_mask,
                                                                    labels=labels,
                                                                    is_train=True)
                    loss = outputs[0]
                    model.zero_grad()
                    scaled_grads = torch.autograd.grad(scaler.scale(loss), fast_weights.values(),
                                                       create_graph=True, retain_graph=True)
                    inv_scale = 1. / scaler.get_scale()
                    grads = [p * inv_scale for p in scaled_grads]  # manually unscale task gradients
                    if any([False in torch.isfinite(g) for g in grads]):
                        print('Invalid task gradients, adjust scale and zero out gradients')
                        if scaler.get_scale() * scaler.get_backoff_factor() >= 1.:
                            scaler.update(scaler.get_scale() * scaler.get_backoff_factor())
                        for g in grads: g.zero_()
                    fast_weights = inner_loop_optimizer.update_params(fast_weights, grads, k)
                
                # use phi - theta as task gradients
                task_gradients = tuple()
                weight_before = OrderedDict(model.named_parameters())
                for _, (params_before, params_after) in enumerate(zip(weight_before, fast_weights)):
                    task_gradients += (fast_weights[params_before].detach() - weight_before[params_before].detach(),)

                query_loss = 0.
                for k, query in enumerate(query_loader):
                    query = tuple(t.to(args.device) for t in query)
                    # input_ids, attention_mask, labels = query
                    input_ids, attention_mask, entities_input_ids, entities_attention_mask, labels = query
                    # import pdb
                    # pdb.set_trace()

                    # outputs = functional_roberta_for_classification(fast_weights, model.config, 
                    #                                                 input_ids=input_ids, 
                    #                                                 attention_mask=attention_mask,
                    #                                                 labels=labels,
                    #                                                 is_train=True)
                    alpha = inner_loop_optimizer.get_alpha()
                    outputs = functional_roberta_for_classification_transductive(fast_weights, model.config, support, query, labels=labels, is_train=True,alpha_used=alpha)
                    query_loss += outputs[0]
                
                query_loss /= len(query_loader)
                scaled_meta_grads = torch.autograd.grad(scaler.scale(query_loss),
                                                        model.parameters(), retain_graph=True)
                meta_gradients.append(scaled_meta_grads)  # use scaled gradients as meta gradients
                
                # normalize task and meta gradients before computing task similarity
                cur_similarity = [F.cosine_similarity(x.view(-1), y.view(-1), dim=-1) for x, y in zip(task_gradients, scaled_meta_grads)]
                cur_similarity = torch.mean(torch.tensor(cur_similarity))
                task_similarity.append(cur_similarity)
                
                # use meta loss to update learnable lr
                inner_loop_optimizer.update_lrs(query_loss, scaler)
                inner_loop_optimizer.update_alpha(query_loss, scaler)

                mean_outer_loss += query_loss
            
            task_similarity = F.softmax(torch.tensor(task_similarity) / args.softmax_temp, -1)
            # for weights in zip(model.parameters(), *meta_gradients):
            #     for k in range(len(meta_gradients)):
            #         if k == 0: weights[0].grad = task_similarity[k] * weights[k+1]
            #         else: weights[0].grad += task_similarity[k] * weights[k+1]
            

            for weights in zip(model.parameters(), *meta_gradients):
                for k in range(len(meta_gradients)):
                    if k == 0: weights[0].grad =  weights[k+1]
                    else: weights[0].grad +=  weights[k+1]
            
            # notice the above meta gradients are scaled
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            
            optimizer.zero_grad()
            scheduler.step()
            
            # sometimes scale becomes too small
            if scaler.get_scale() < 1.:
                scaler.update(1.)

            mean_outer_loss /= args.num_pi
            losses.append(mean_outer_loss.item())
            trange.set_description('Meta loss, lr and scale: {:.4f}, {:.8f}, {:.0f}'.format(np.array(losses).mean(), scheduler.get_last_lr()[-1], scaler.get_scale()))
        
        if (i+1) % args.eval_interval == 0:
            bacc, acc, f1, _, _ = evaluation(args, model, test_dataloader)
            
            # bacc, acc, f1, _, _ = evaluation_transductive(args, model, val_dataloader)
            if bacc + acc + f1 > best_bacc + best_acc + best_f1:
                best_bacc = bacc
                best_acc = acc
                best_f1 = f1
                print()
                print('***** Saving best model *****')
                model.save_pretrained(export_root)
                tokenizer.save_pretrained(export_root)
                output_args_file = os.path.join(export_root, 'training_args.bin')
                torch.save(args, output_args_file)
    
    print('***** Running evaluation *****')
    model = AutoModelForSequenceClassification.from_pretrained(
        export_root,
        num_labels=2, 
        output_attentions=False, 
        output_hidden_states=False
        ).to(args.device)
    test_bacc, test_acc, test_f1, test_precision, test_recall = evaluation(args, model, test_dataloader)
    # test_bacc, test_acc, test_f1, test_precision, test_recall = evaluation_transductive(args, model, test_dataloader)
    
    result = {
            'bacc': test_bacc,
            'acc': test_acc,
            'f1': test_f1,
            'precision': test_precision,
            'recall': test_recall
            }
    
    # remove model files to save space
    if args.del_model:
        for filename in os.listdir(export_root):
            os.remove(os.path.join(export_root, filename))
    
    # only save result file
    print('Result', result)
    with open(os.path.join(export_root, 'test_metrics.json'), 'w') as f:
        json.dump(result, f) 


if __name__ == '__main__':
    print(args)
    adapt(args)