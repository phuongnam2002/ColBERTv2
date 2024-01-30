import torch
import numpy as np
import torch.nn as nn


class ColBERTPooling(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.dense = nn.Linear(in_features=in_features, out_features=out_features)

    def forward(self, x):
        x = self.dense(x)

        return x


def colbert_similarity(compr: torch.Tensor, refer: torch.Tensor, attention_mask_refer: torch.Tensor):
    scores = (refer.unsqueeze(0) @ compr.permute(0, 2, 1).unsqueeze(1)).flatten(0, 1)  # bs*bs, len_query, len_doc

    attention_mask_refer = attention_mask_refer.repeat(compr.size(0), 1, 1)  # bs, bs, len_doc
    attention_mask_refer = ~attention_mask_refer.view(
        scores.size(0),
        scores.size(1)
    ).bool()  # bs*bs, len_query, len_doc

    scores[attention_mask_refer] = -9999
    scores = scores.max(1).values
    scores = scores.sum(-1)

    scores = scores.view(compr.size(0), -1)  # bs, bs

    return scores


def colbert_similarity_numpy(compr: np.array, refer: np.array, attention_mask_refer: np.array):
    compr = np.transpose(compr, (0, 2, 1))

    scores = np.matmul(refer, compr)

    attention_mask_refer = ~attention_mask_refer.reshape(scores.shape[0], scores.shape[1]).astype(bool)

    scores[attention_mask_refer] = -9999
    scores = np.max(scores, axis=1)
    scores = np.sum(scores, axis=-1)

    return scores
