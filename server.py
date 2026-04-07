import torch
import copy
import torch.nn as nn
import torch.nn.functional as F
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

def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        if 'num_batches_tracked' in key:
            w_avg[key] = w_avg[key].true_divide(len(w))
        else:
            w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg

class Server(object):

    def __init__(self, classes, views, alpha, lambda_epochs=1):
        """
        :param classes: Number of classification categories
        :param views: Number of views
        :param classifier_dims: Dimension of the classifier
        :param annealing_epoch: KL divergence annealing epoch during training
        """
        super(Server, self).__init__()
        self.views = views
        self.classes = classes
        self.alpha = alpha
        self.lambda_epochs = lambda_epochs
        

    def DS_Combin(self, alpha):
        """
        :param alpha: All Dirichlet distribution parameters.
        :return: Combined Dirichlet distribution parameters.
        """
        def DS_Combin_two(alpha1, alpha2):
            """
            :param alpha1: Dirichlet distribution parameters of view 1
            :param alpha2: Dirichlet distribution parameters of view 2
            :return: Combined Dirichlet distribution parameters
            """
            alpha = dict()
            alpha[0], alpha[1] = alpha1, alpha2
            b, S, E, u = dict(), dict(), dict(), dict()
            for v in range(2):
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
                E[v] = alpha[v]-1
                b[v] = E[v]/(S[v].expand(E[v].shape))
                u[v] = self.classes/S[v]

            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)
            bu = torch.mul(b[0], uv1_expand)
            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)
            ub = torch.mul(b[1], uv_expand)
            # calculate C
            bb_sum = torch.sum(bb, dim=(1, 2), out=None)
            bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
            C = bb_sum - bb_diag

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub)/((1-C).view(-1, 1).expand(b[0].shape))
            # calculate u^a
            u_a = torch.mul(u[0], u[1])/((1-C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = self.classes / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a,u_a

        for v in range(len(alpha)-1):
            if v==0:
                alpha_a, u_a = DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a, u_a = DS_Combin_two(alpha_a, alpha[v+1])
        return alpha_a, u_a

    def combination(self, y, global_step):
        alpha_a,u_a = self.DS_Combin(self.alpha)
        evidence_a = alpha_a - 1
        #theta_g = average_weights(theta)
        loss = ce_loss(y, alpha_a, self.classes, global_step, self.lambda_epochs)
        #loss = torch.mean(loss)
        return alpha_a, evidence_a, loss ,u_a
    
class gobal_model(nn.Module):
    def __init__(self, classes, backbone="mlp", resnet_in_channels=3, resnet_pretrained=False):
        super(gobal_model, self).__init__()
        self.backbone_type = backbone

        if backbone == "resnet18":
            if resnet_pretrained:
                if ResNet18_Weights is None:
                    backbone = models.resnet18(pretrained=True)
                else:
                    backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
            else:
                if ResNet18_Weights is None:
                    backbone = models.resnet18(pretrained=False)
                else:
                    backbone = models.resnet18(weights=None)

            if resnet_in_channels != 3:
                conv1 = backbone.conv1
                backbone.conv1 = nn.Conv2d(
                    resnet_in_channels,
                    conv1.out_channels,
                    kernel_size=conv1.kernel_size,
                    stride=conv1.stride,
                    padding=conv1.padding,
                    bias=conv1.bias,
                )

            in_features = backbone.fc.in_features
            backbone.fc = nn.Linear(in_features, classes)
            self.backbone = backbone
            self.softplus = nn.Softplus()
        else:
            self.fc2 = nn.Linear(50,50)
            self.fc3 = nn.Linear(50,classes)
            self.softplus = nn.Softplus()

    def forward(self, x):
        if self.backbone_type == "resnet18":
            x = self.backbone(x)
            x = self.softplus(x)
            return x

        x = self.fc2(x)
        x = self.fc3(x)
        x = self.softplus(x)
        return x
    
            # Load the pre-trained ResNet18 model
    #     self.resnet = models.resnet18(pretrained=True)
        
    #     # Replace the first conv layer to handle custom input dimensions (e.g., for 1D input)
    #     # self.fc1 = nn.Linear(input_dim, 64)  # Custom input mapping to 64
        
    #     # Modify the first layer to match the input (e.g., for single-channel input)
    #     self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
    #     # Replace the fully connected layer to output 10 classes
    #     self.resnet.fc = nn.Linear(self.resnet.fc.in_features, classes)
        
    #     # Add Softmax layer for the output
    #     self.softplus = nn.Softplus()  # Apply softmax along the class dimension

    # def forward(self, x):
    #     # Pass the input through the custom input layer
    #     # x = self.fc1(x)
        
    #     # Reshape to 2D for ResNet processing (assuming input is batch_size x input_dim)
    #     x = x.view(-1, 1, 8, 8)  # Adjust shape based on feature reshaping logic
        
    #     # Use the ResNet backbone
    #     x = self.resnet(x)
        
    #     # Apply Softmax on the final output
    #     x = self.softplus(x)
        
    #     return x

# class gobal_model(nn.Module):
#     def __init__(self, classes):
#         super(gobal_model, self).__init__()
#         self.fc2 = nn.Linear(50, classes)  # Logistic回归的全连接层
#         self.softplus = nn.Softplus()  # Softplus激活函数

#     def forward(self, x):
#         """
#         前向传播函数，适用于处理输入特征并输出类别
#         :param x: 输入特征 (如 HOG 或 CH 提取的特征)
#         :return: 分类器的输出
#         """
#         x = self.fc2(x)  # 线性变换：Wx + b
#         x = self.softplus(x)  # 应用 Softplus 激活函数
#         return x  # 输出经过 Softplus 激活