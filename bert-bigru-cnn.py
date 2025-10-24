import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertModel
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.nn.functional import one_hot
from torchmetrics.functional import accuracy, recall, precision , f1_score # lightning中的评估
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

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
    return input_ids, attention_mask, token_type_ids,labels

class BERT_BiGRU_CNN(nn.Module):
    def __init__(self, bert_model_name, num_classes, hidden_size, num_layers, kernel_sizes,drop):
        super(BERT_BiGRU_CNN, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        # 冻结上游模型参数(不进行预训练模型参数学习)
        for param in self.bert.parameters():
            param.requires_grad_(False)
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.gru = nn.GRU(input_size=self.bert.config.hidden_size,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True,
                          bidirectional=True,dropout=drop)
        self.conv_layers = nn.ModuleList([nn.Conv1d(in_channels=2 * hidden_size,
                                                    out_channels= hidden_size,
                                                    kernel_size=kernel_size)
                                          for kernel_size in kernel_sizes])
        self.fc = nn.Linear(hidden_size* len(kernel_sizes), num_classes)

    def forward(self, input_ids, attention_mask,token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask,token_type_ids=token_type_ids)
        sequence_output = outputs.last_hidden_state
        gru_output, _ = self.gru(sequence_output)

        conv_outputs = [torch.relu(conv(gru_output.transpose(1, 2))) for conv in self.conv_layers]

        pooled_outputs = [torch.max(conv_output, dim=2)[0] for conv_output in conv_outputs]

        concatenated = torch.cat(pooled_outputs, dim=1)

        logits = self.fc(concatenated)
        return logits

def conf_matrix_drawf(conf_matrix):
    # 设置类别标签
    labels = ['0', '1', '2', '3']

    # 创建热图
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d', xticklabels=labels, yticklabels=labels)

    # 添加标题和标签
    plt.title('Bert-CNN Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 显示图像
    plt.show()

def train():
    # 定义超参数
    batch_size = 128
    epochs = 15
    hidden_size = 768
    class_num = 5
    kernel_sizes = [7,8,9]
    lr = 0.001
    drop = 0.1
    num_layers = 2

    # 设置GPU环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 装载训练集
    train_dataset = MydataSet("../dataset/train.csv", "train")
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True,
                              drop_last=True)
    # 创建模型
    model = BERT_BiGRU_CNN(bert_model_path, class_num, hidden_size, num_layers, kernel_sizes,drop)
    # 模型转移至gpu
    model.to(device)
    # 选择优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 选择损失函数
    criterion = nn.CrossEntropyLoss()

    # writer = SummaryWriter(log_dir="../logs/bert-word2vec-bilstm")

    iterations = 0
    loss_list = []
    acc_list = []
    pre_list = []

    for i in range(epochs):
        print(f"第{i}轮开始")
        total_accuracy = 0
        total_test_loss = 0
        total_rec = []
        total_F1 = []
        total_pre = []
        for input_ids, attention_mask, token_type_ids,labels in tqdm(train_loader):
            # 需要将所有数据转移到gpu
            input_ids = input_ids.long().to(device)
            attention_mask = attention_mask.long().to(device)
            token_type_ids = token_type_ids.long().to(device)
            labels = labels.long().to(device)

            # one_hot的input中不能包含负数。数据集类别为-1，0，1，只需要对每项加一，就可以变成我们需要的非复数
            one_hot_labels = one_hot(labels, num_classes=class_num)
            # 将one_hot_labels类型转换成float
            one_hot_labels = one_hot_labels.to(dtype=torch.float)

            # 清空梯度
            optimizer.zero_grad()

            output = model.forward(input_ids, attention_mask, token_type_ids)  # forward
            # print(output.size())
            output = output.squeeze()  # 将[128, 1, 3]挤压为[128,3]

            pred = torch.argmax(output, dim=1)

            re = recall(pred, labels, task="multiclass", num_classes=class_num, average="macro")
            total_rec.append(re.item())

            f1 = f1_score(pred, labels, task="multiclass", num_classes=class_num, average="macro")
            total_F1.append(f1.item())

            pre = precision(pred, labels, task="multiclass", num_classes=class_num)
            total_pre.append(pre.item())

            accuracy = (output.argmax(1) == labels).sum()
            total_accuracy += accuracy

            loss = criterion(output, one_hot_labels)  # 计算损失
            # if iterations % 100 == 0:
            #     writer.add_scalar("bert_bilstm_train_loss", loss.item(), iterations)
            print(f"损失值：{loss.item()}")
            loss.backward()  # backward,计算grad
            optimizer.step()  # 更新参数

            if iterations % 20 == 0:
                torch.save(model.state_dict(), '../models/bert-bigru-cnn/bert-bigru-cnn_6.pth')
            iterations += 1
        print(f"整体准确率为：{total_accuracy / len(train_dataset)}")
        print(f"整体精度为：{np.mean(total_pre)}")
        print(f"整体召回率为：{np.mean(total_rec)}")
        print(f"整体F1为：{np.mean(total_F1)}")

    # writer.close()

def test():
    batch_size = 128
    epochs = 2
    hidden_size = 768
    class_num = 5
    drop = 0.1
    kernel_sizes = [7,8,9]
    num_layers = 2

    test_dataset = MydataSet("../dataset/test.csv", "train")
    test_dataset = DataLoader(dataset=test_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True,
                             drop_last=True)
    # 加载预训练好的模型
    model = BERT_BiGRU_CNN(bert_model_path, class_num, hidden_size, num_layers, kernel_sizes,drop)
    model.to(device)
    model.load_state_dict(torch.load('../models/bert-bigru-cnn/bert-bigru-cnn_6.pth'))

    model.eval()

    # writer = SummaryWriter(log_dir="../logs/bert-word2vec-bilstm")

    iterations = 0

    acc_list = []
    pre_list = []

    for i in range(epochs):
        print(f"第{i}轮开始")
        total_accuracy=0
        total_acc = []
        total_rec = []
        total_F1 = []
        total_pre = []
        conf_matrix = None
        # model.eval()
        total = 0
        correct = 0
        with torch.no_grad():
            for input_ids, attention_mask, token_type_ids, labels in tqdm(test_dataset):
                # 需要将所有数据转移到gpu
                input_ids = input_ids.long().to(device)
                attention_mask = attention_mask.long().to(device)
                token_type_ids = token_type_ids.long().to(device)
                labels = labels.long().to(device)

                # one_hot的input中不能包含负数。数据集类别为-1，0，1，只需要对每项加一，就可以变成我们需要的非复数
                one_hot_labels = one_hot(labels, num_classes=class_num)
                # 将one_hot_labels类型转换成float
                one_hot_labels = one_hot_labels.to(dtype=torch.float)

                output = model(input_ids, attention_mask, token_type_ids)

                output = output.squeeze()  # 将[128, 1, 3]挤压为[128,3]

                pred = torch.argmax(output, dim=1)

                re = recall(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_rec.append(re.item())
                # print(total_rec)

                f1 = f1_score(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_F1.append(f1.item())

                # 计算混淆矩阵
                batch_conf_matrix = confusion_matrix(pred.cpu().numpy(), labels.cpu().numpy(), labels=range(class_num))

                if conf_matrix is None:
                    conf_matrix = batch_conf_matrix
                else:
                    conf_matrix += batch_conf_matrix

                total += labels.size(0)
                correct += (pred == labels).sum().item()

                pre = precision(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                total_pre.append(pre.item())

                # acc = accuracy(pred, labels, task="multiclass", num_classes=class_num, average="macro")
                # total_acc.append(acc.item())
                print(f"每个批次的准确率为：{pre}")

            Accuracy = correct / total
            print(f"整体准确率为：{Accuracy:.4f}")
            print(f"整体精确率为：{np.mean(total_pre)}")
            print(f"整体召回率为：{np.mean(total_rec)}")
            print(f"整体F1为：{np.mean(total_F1)}")

            pre_list.append(np.mean(total_pre))
            acc_list.append(np.mean(total_acc))

        # writer.close()
        # conf_matrix_drawf(conf_matrix)

if __name__ == '__main__':
    bert_model_path = "../bert-base-uncased"

    # 设置GPU环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # todo: 加载字典和分词工具
    token = BertTokenizer.from_pretrained(bert_model_path)

    # train()
    test()