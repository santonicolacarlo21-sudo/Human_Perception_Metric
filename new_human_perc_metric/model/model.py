import torch
import torch.nn as nn
import torch.nn.functional as F
from base import BaseModel
from torchvision import models
import open_clip  

class SiameseNetwork(BaseModel):
    def __init__(self, backbone="resnet50", embedding_dim=128, pretrained=True, freeze=True):
        super().__init__()
        self.backbone_name = backbone.lower()

        # Backbone setup (come già hai fatto)
        if self.backbone_name == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            modules = list(model.children())[:-1]
            self.feature_extractor = nn.Sequential(*modules)
            in_features = model.fc.in_features

        elif self.backbone_name == "vgg19":
            model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None)
            modules = list(model.features)
            modules += [nn.AdaptiveAvgPool2d((7, 7))]
            self.feature_extractor = nn.Sequential(*modules)
            in_features = model.classifier[0].in_features

        elif self.backbone_name == "vit_h":
            model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
            model.heads = nn.Identity()  # rimuove la testa classificatrice
            self.feature_extractor = model
            in_features = model.hidden_dim

        elif self.backbone_name == "efficientnet_v2_l":
            model = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.IMAGENET1K_V1 if pretrained else None)
            modules = list(model.features)
            modules += [nn.AdaptiveAvgPool2d((1, 1))]
            self.feature_extractor = nn.Sequential(*modules)
            in_features = model.classifier[1].in_features

        elif self.backbone_name in ["openclip", "Open Clip"]:
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k" if pretrained else None)
            self.feature_extractor = model.visual
            in_features = model.visual.output_dim
            self.preprocess = preprocess

        else:
            raise ValueError(f"Backbone {backbone} non supportato.")

        self.fc = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)  # Aggiunto dropout per regolarizzazione
        )

        if freeze:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

    def forward_once(self, x):
        if self.backbone_name in ["openclip", "Open Clip"]:
            feat = self.feature_extractor(x)
            feat = feat.float()
        else:
            feat = self.feature_extractor(x)
            if isinstance(feat, (list, tuple)):
                feat = feat[0]
            feat = torch.flatten(feat, 1)

        feat = self.fc(feat)
        return feat


    def forward(self, *inputs):
        x1, x2 = inputs
        return self.forward_once(x1), self.forward_once(x2)
