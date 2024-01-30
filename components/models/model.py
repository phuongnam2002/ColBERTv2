import torch
import torch.nn as nn
from typing import Optional
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.models.roberta.modeling_roberta import (
    RobertaModel,
    RobertaPreTrainedModel,
)

from components.models.module import ColBERTPooling, colbert_similarity


class ColBERT(RobertaPreTrainedModel):
    _keys_to_ignore_on_save = [r"lm_head.decoder.weight", r"lm_head.decoder.bias"]
    _keys_to_ignore_on_load_missing = [
        r"position_ids",
        r"lm_head.decoder.weight",
        r"lm_head.decoder.bias",
    ]

    def __init__(self, config: PretrainedConfig, args):
        super().__init__(config)
        self.args = args
        self.config = config

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.loss = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        self.pooling = ColBERTPooling(in_features=config.hidden_size, out_features=args.out_features)

        # The LM head weights require special treatment only when they are tied with the word embeddings
        self.update_keys_to_ignore(config, ["lm_head.decoder.weight"])

        # Initialize weights and apply final processing
        self.post_init()

    def get_output(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            **kwargs
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        outputs = F.normalize(outputs, p=2, dim=2)

        pooled_output = self.pooling(outputs)

        return pooled_output

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            input_ids_positive: Optional[torch.LongTensor] = None,
            attention_mask_positive: Optional[torch.FloatTensor] = None,
            **kwargs
    ):
        anchor = self.get_output(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if not kwargs.get("is_train", ""):
            return anchor

        positive = self.get_output(
            input_ids=input_ids_positive,
            attention_mask=attention_mask_positive
        )

        scores = colbert_similarity(anchor, positive, attention_mask_positive)

        labels = torch.arange(0, anchor.size(0)).long().to(self.args.device)

        loss = self.loss(scores, labels)

        return loss
