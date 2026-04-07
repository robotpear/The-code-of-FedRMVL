import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models

try:
    from torchvision.models import ResNet18_Weights
except ImportError:
    ResNet18_Weights = None

#lose function
def KL(alpha, c):
    beta = torch.ones((1, c)).cuda()
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    S_beta = torch.sum(beta, dim=1, keepdim=True)
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl


def ce_loss(p, alpha, c, global_step, annealing_step):
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    label = F.one_hot(p, num_classes=c)
    A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    annealing_coef = min(1, global_step / annealing_step)

    alp = E * (1 - label) + 1
    B = annealing_coef * KL(alp, c)

    return (A + B)

def mse_loss(p, alpha, c, global_step, annealing_step=1):
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    m = alpha / S
    label = F.one_hot(p, num_classes=c)
    A = torch.sum((label - m) ** 2, dim=1, keepdim=True)
    B = torch.sum(alpha * (S - alpha) / (S * S * (S + 1)), dim=1, keepdim=True)
    annealing_coef = min(1, global_step / annealing_step)
    alp = E * (1 - label) + 1
    C = annealing_coef * KL(alp, c)
    return (A + B) + C




class Client(nn.Module):

    def __init__(self, classes,  classifier_dims,  lambda_epochs,
                 backbone="mlp", resnet_in_channels=3, resnet_spatial_size=8,
                 resnet_pretrained=False):
        """
        :param classes: Number of classification categories
        :param views: Number of views
        :param classifier_dims: Dimension of the classifier
        :param annealing_epoch: KL divergence annealing epoch during training
        """
        super(Client, self).__init__()
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.backbone_type = backbone

        if backbone == "resnet18":
            self.resnet_in_channels = resnet_in_channels
            self.resnet_spatial_size = resnet_spatial_size
            flattened = resnet_in_channels * resnet_spatial_size * resnet_spatial_size
            self.feature_projector = nn.Linear(classifier_dims, flattened)
            self.Classifiers = ResNet18Classifier(
                num_classes=self.classes,
                in_channels=self.resnet_in_channels,
                pretrained=resnet_pretrained
            )
        else:
            self.Classifiers = Classifier(classifier_dims, self.classes)
    
    def infer(self, input):
        """
        :param input: single-view data own by each client
        :return: evidence of each client
        """
        if self.backbone_type == "resnet18":
            x = self.feature_projector(input)
            x = x.view(-1, self.resnet_in_channels, self.resnet_spatial_size, self.resnet_spatial_size)
        else:
            x = input
        evidence = self.Classifiers(x)
        return evidence
    
    def forward(self, X, y, global_step):
        evidence = self.infer(X)
        alpha = evidence + 1
        #print(alpha.shape)
        loss = ce_loss(y, alpha, self.classes, global_step, self.lambda_epochs)
        
        
        return alpha,evidence, loss
    
    
class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes, in_channels=3, pretrained=False):
        super().__init__()

        if pretrained:
            if ResNet18_Weights is None:
                self.backbone = models.resnet18(pretrained=True)
            else:
                self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        else:
            if ResNet18_Weights is None:
                self.backbone = models.resnet18(pretrained=False)
            else:
                self.backbone = models.resnet18(weights=None)

        if in_channels != 3:
            conv1 = self.backbone.conv1
            self.backbone.conv1 = nn.Conv2d(
                in_channels,
                conv1.out_channels,
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=conv1.bias,
            )

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
        self.softplus = nn.Softplus()

    def forward(self, x):
        logits = self.backbone(x)
        return self.softplus(logits)


class Classifier(nn.Module):
    def __init__(self, classifier_dims, classes):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(classifier_dims, 50)
        self.fc2 = nn.Linear(50,50)
        self.fc3 = nn.Linear(50,classes)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.softplus(x)
        return x
    
   
class LogisticRegressionClassifier(nn.Module):
    def __init__(self, feature_dims, num_classes):
        """
        :param feature_dims: 输入特征的维度 (如 HOG 或 CH 提取的特征维度)
        :param num_classes: 分类类别的数量
        """
        super(LogisticRegressionClassifier, self).__init__()
        self.fc1 = nn.Linear(feature_dims, 50)  # Logistic回归的全连接层
        self.fc2 = nn.Linear(50, num_classes)
        self.softplus = nn.Softplus()  # Softplus激活函数

    def forward(self, x):
        """
        前向传播函数，适用于处理输入特征并输出类别
        :param x: 输入特征 (如 HOG 或 CH 提取的特征)
        :return: 分类器的输出
        """
        x = self.fc1(x)# 线性变换：Wx + b
        x = self.fc2(x)
        x = self.softplus(x)  # 应用 Softplus 激活函数
        return x  # 输出经过 Softplus 激活


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Client model factory")
    parser.add_argument("--classes", type=int, default=10, help="number of classes")
    parser.add_argument("--input-dim", type=int, default=240, help="feature dimension for MLP classifier")
    parser.add_argument("--lambda-epochs", type=int, default=100, help="lambda annealing epochs")
    parser.add_argument(
        "--backbone",
        choices=["mlp", "resnet18"],
        default="mlp",
        help="classifier backbone type",
    )
    parser.add_argument("--resnet-in-channels", type=int, default=3, help="input channels for ResNet18")
    parser.add_argument("--resnet-spatial-size", type=int, default=8, help="spatial size (H=W) after projection for ResNet18")
    parser.add_argument(
        "--resnet-pretrained",
        action="store_true",
        help="use pretrained ImageNet weights for ResNet18",
    )

    args = parser.parse_args()
    model = Client(
        classes=args.classes,
        classifier_dims=args.input_dim,
        lambda_epochs=args.lambda_epochs,
        backbone=args.backbone,
        resnet_in_channels=args.resnet_in_channels,
        resnet_spatial_size=args.resnet_spatial_size,
        resnet_pretrained=args.resnet_pretrained,
    )
    print(model)