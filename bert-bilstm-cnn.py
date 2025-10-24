import pickle
import torch
from datasets import load_dataset  # hugging-face dataset
from torch.nn.functional import one_hot
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.nn as nn
from transformers import BertTokenizer, BertModel
# from transformers import LongformerTokenizer, LongformerForSequenceClassification

import torch.optim as optim
from torchmetrics.functional import accuracy, recall, precision, f1_score
from torchmetrics import ConfusionMatrix
import numpy as np
# from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


class BertBiLSTMCNN(nn.Module):
    def __init__(self, bert_model_path, hidden_dim, num_classes,num_layers, num_filters, filter_sizes):
        super(BertBiLSTMCNN, self).__init__()
        self.dropout = nn.Dropout(0.1)
        self.hidden_dim = hidden_dim

        # todo: 定义模型，上游使用bert预训练，下游任务选择双向LSTM模型，最后加一个全连接层
        # 加载bert中文模型,生成embedding层
        self.bert = BertModel.from_pretrained(bert_model_path,output_hidden_states=True)
        # 冻结上游模型参数(不进行预训练模型参数学习)
        for param in self.bert.parameters():
            param.requires_grad_(False)

        # 生成下游RNN层以及全连接层
        self.bilstm = nn.LSTM(input_size=self.bert.config.hidden_size, hidden_size=self.hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True)
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden_dim * 2, num_filters, kernel_size, padding=(kernel_size - 1) // 2)
            for kernel_size in filter_sizes
        ])

        # self.self_attention = SelfAttention(hidden_dim, num_heads)

        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
        # 使用CrossEntropyLoss作为损失函数时，不需要激活。因为实际上CrossEntropyLoss将softmax-log-NLLLoss一并实现的。但是使用其他损失函数时还是需要加入softmax层的。

    def forward(self, input_ids, attention_mask,token_type_ids):
        embedded = self.bert(input_ids=input_ids, attention_mask=attention_mask,token_type_ids=token_type_ids)
        # 如果需要最后的隐藏状态
        embedded = embedded.last_hidden_state # 第0维才是我们需要的embedding,embedding.last_hidden_state = embedding[0]
        # 获取最后的隐藏状态
        # embedded = embedded[-1]
        bert_output = self.dropout(embedded)
        lstm_output, _ = self.bilstm(bert_output)
        lstm_output = lstm_output.permute(0, 2, 1)  # Conv1d要求通道维在第二维
        conv_outputs = [torch.relu(conv(lstm_output)) for conv in self.convs]
        pooled_outputs = [torch.max(conv_output, dim=2)[0] for conv_output in conv_outputs]
        cat_output = torch.cat(pooled_outputs, dim=1)

        # self_attn_output, _ = self.self_attention(cat_output, cat_output, cat_output)

        output = self.fc(cat_output) # Using only the last hidden state for classification
        return output

# 自定义数据集
class MydataSet(Dataset):
    def __init__(self, path, split):
        """
        split参数允许你指定数据集划分的方式，常见的取值包括：
        'train'： 返回训练集。
        'test'： 返回测试集。
        'validation'或'val'： 返回验证集。
        """
        self.dataset = load_dataset('csv', data_files=path, split=split)

    def __getitem__(self, item):
        text = self.dataset[item]['text']
        label = self.dataset[item]['label']
        return text, label

    def __len__(self):
        return len(self.dataset)

# todo: 定义批处理函数
def collate_fn(data):

    sents = [i[0] for i in data]
    labels = [i[1] for i in data]

    # 分词并编码
    data = token.batch_encode_plus(
        batch_text_or_text_pairs=sents,  # 单个或一对句子参与编码
        truncation=True,  # 当句子长度大于max_length时,截断
        padding='max_length',  # 一律补pad到max_length长度
        max_length=300,
        return_tensors='pt',  # 以pytorch的形式返回，可取值tf,pt,np,默认为返回list
        return_length=True,
    )

    # input_ids:编码之后的数字
    # attention_mask:是补零的位置是0,其他位置是1
    input_ids = data['input_ids']  # input_ids 就是编码后的词
    attention_mask = data['attention_mask']  # pad的位置是0,其他位置是1
    token_type_ids = data['token_type_ids']  # (如果是一对句子)第一个句子和特殊符号的位置是0,第二个句子的位置是1
    labels = torch.LongTensor(labels)  # 该批次的labels

    # print(data['length'], data['length'].max())
    return input_ids, attention_mask,token_type_ids, labels


def train():
    batch_size = 128
    epochs = 15
    hidden_dim = 768
    num_classes = 5
    num_filters = 128
    filter_sizes = [5,6,7]
    lr = 0.001
    num_layers = 2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # todo: 加载字典和分词工具

    # 装载训练集
    train_dataset = MydataSet("../dataset/train.csv", "train")
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True,
                              drop_last=True)
    # 创建模型
    model = BertBiLSTMCNN(bert_model_path, hidden_dim, num_classes,num_layers, num_filters, filter_sizes)
    # 模型转移至gpu
    model.to(device)
    # 选择优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 选择损失函数
    criterion = nn.CrossEntropyLoss()

    # writer = SummaryWriter(log_dir="../logs/bert-word2vec-bilstm-word2vec-cnn")

    iterations = 0


    acc_list = []
    loss_list = []

    for i in range(epochs):
        print(f"第{i}轮开始")
        total_accuracy=0
        total_loss = []
        total_rec = []
        total_F1 = []
        total_pre = []

        for  input_ids, attention_mask,token_type_ids, labels in tqdm(train_loader):
            # 需要将所有数据转移到gpu
            input_ids = input_ids.long().to(device)
            attention_mask = attention_mask.long().to(device)
            token_type_ids = token_type_ids.long().to(device)
            labels = labels.long().to(device)

            # 把class_nums=3，labels=[1,0,-1,0,-1,0,1] 转化为 class_nums=3，labels=[[1,0,0],[1,0,0],[0,1,0],[0,1,0],[0,0,1]...]
            # one_hot的input中不能包含负数。数据集类别为-1，0，1，只需要对每项加一，就可以变成我们需要的非复数
            one_hot_labels = one_hot(labels, num_classes=num_classes)
            # 将one_hot_labels类型转换成float
            one_hot_labels = one_hot_labels.to(dtype=torch.float)

            # 清空梯度
            optimizer.zero_grad()

            output = model.forward(input_ids, attention_mask,token_type_ids)  # forward
            # print(output.size())
            output = output.squeeze()  # 将[128, 1, 3]挤压为[128,3]

            pred = torch.argmax(output, dim=1)

            re = recall(pred, labels, task="multiclass", num_classes=num_classes, average="macro")
            total_rec.append(re.item())

            f1 = f1_score(pred, labels, task="multiclass", num_classes=num_classes, average="macro")
            total_F1.append(f1.item())

            pre = precision(pred, labels, task="multiclass", num_classes=num_classes)
            total_pre.append(pre.item())

            # acc = accuracy(pred, labels, task="multiclass", num_classes=num_classes)
            # total_acc.append(acc.item())
            # print(f"每个批次的准确率为：{acc.item()}")

            Accuracy = (pred == labels).sum()
            total_accuracy += Accuracy



            loss = criterion(output, one_hot_labels)  # 计算损失
            # if iterations % 50 == 0:
            #     writer.add_scalar("bert_bilstm_cnn_train_loss", loss.item(), iterations)
            print(f"损失值：{loss.item()}")
            total_loss.append(loss.item())

            loss.backward()  # backward,计算grad
            optimizer.step()  # 更新参数

            if iterations % 20 == 0:
                torch.save(model.state_dict(), '../models/bert-bilstm-cnn/bert-bilstm-cnn_2.pth')
            iterations += 1
        acc = total_accuracy/len(train_dataset)
        print(f"整体准确率为：{acc}")
        # print(f"整体准确率为：{np.mean(total_acc)}")
        print(f"整体精确率为：{np.mean(total_pre)}")
        print(f"整体召回率为：{np.mean(total_rec)}")
        print(f"整体F1为：{np.mean(total_F1)}")

        acc_list.append(acc)
        loss_list.append(np.mean(total_loss))
    print(f"损失值列表{loss_list}")
    print(f"精确率列表{acc_list}")

    # writer.close()


def conf_matrix_drawf(conf_matrix):
    # 设置类别标签
    labels = ['0', '1', '2', '3']

    # 创建热图
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d', xticklabels=labels, yticklabels=labels)

    # 添加标题和标签
    plt.title('Bert-BiLStM-CNN Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 显示图像
    plt.show()


def test():
    batch_size = 128
    epochs = 2
    hidden_dim = 768
    class_num = 5
    num_filters = 128
    filter_sizes = [5,6,7]
    num_layers= 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_dataset = MydataSet("../dataset/test.csv", "train")
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True,
                              drop_last=True)
    # 加载预训练好的模型
    model = BertBiLSTMCNN(bert_model_path, hidden_dim, class_num, num_layers,num_filters, filter_sizes)
    model.to(device)
    model.load_state_dict(torch.load('../models/bert-bilstm-cnn/bert-bilstm-cnn_2.pth'))

    model.eval()

    criterion = nn.CrossEntropyLoss()

    # writer = SummaryWriter(log_dir="../logs/6_class/bert-word2vec-bilstm-word2vec-cnn/test")

    iterations = 0
    loss_list = []
    acc_list = []
    for i in range(epochs):
        print(f"第{i}轮开始")
        total_acc = []
        total_loss = []
        total_rec = []
        total_F1 = []
        total_pre = []
        conf_matrix = None
        # model.eval()
        total = 0
        correct = 0
        cumulative_report = {'precision': [], 'recall': [], 'f1-score': [], 'support': []}
        with torch.no_grad():
            for input_ids, attention_mask,token_type_ids,labels in tqdm(test_loader):
                # 需要将所有数据转移到gpu
                input_ids = input_ids.long().to(device)
                attention_mask = attention_mask.long().to(device)
                token_type_ids = token_type_ids.long().to(device)
                labels = labels.long().to(device)

                # one_hot的input中不能包含负数。数据集类别为-1，0，1，只需要对每项加一，就可以变成我们需要的非复数
                one_hot_labels = one_hot(labels, num_classes=class_num)
                # 将one_hot_labels类型转换成float
                one_hot_labels = one_hot_labels.to(dtype=torch.float)

                output = model(input_ids, attention_mask,token_type_ids)

                # output = output.squeeze()  # 将[128, 1, 3]挤压为[128,3]

                pred = torch.argmax(output, dim=1)

                re = recall(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_rec.append(re.item())
                # print(total_rec)

                f1 = f1_score(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_F1.append(f1.item())

                # 计算混淆矩阵
                batch_conf_matrix = confusion_matrix(pred.cpu().numpy(), labels.cpu().numpy(), labels=range(class_num))

                # batch_report = classification_report(labels.cpu().numpy(), pred.cpu().numpy(), output_dict=True)
                # for key in cumulative_report.keys():
                #     cumulative_report[key].append(batch_report['weighted avg'][key])

                if conf_matrix is None:
                    conf_matrix = batch_conf_matrix
                else:
                    conf_matrix += batch_conf_matrix

                total += labels.size(0)
                acc = (pred == labels).sum().item()
                correct += acc

                pre = precision(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_pre.append(pre.item())
                print(f"每个批次的准确率为：{pre.item()}")

                # acc = accuracy(pred,labels,task="multiclass", num_classes=class_num, average="macro")
                # total_acc.append(acc.item())
                # print(f"每个批次的准确率为：{acc.item()}")

                loss = criterion(output, one_hot_labels)  # 计算损失
                # if iterations % 50 == 0:
                #     writer.add_scalar("bert_bilstm_cnn_train_loss", loss.item(), iterations)
                # print(f"损失值：{loss.item()}")
                total_loss.append(loss.item())


            Accuracy = correct / total
            print(f"整体准确率为：{Accuracy:.4f}")
            print(f"整体精确率为：{np.mean(total_pre)}")
            print(f"整体召回率为：{np.mean(total_rec)}")
            print(f"整体F1为：{np.mean(total_F1)}")
            acc_list.append(Accuracy)
            loss_list.append(np.mean(total_loss))

        # conf_matrix_drawf(conf_matrix)
        print(f"损失值列表{loss_list}")
        print(f"精确率列表{acc_list}")

        # writer.close()

if __name__ == '__main__':
    # 定义超参数
    bert_model_path = "../bert-base-uncased"

    token = BertTokenizer.from_pretrained(bert_model_path)

    test()
    # train()
