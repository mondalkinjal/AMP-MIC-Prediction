import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

import transformers
from transformers import AutoTokenizer, AutoModelForMaskedLM
import numpy as np
from transformers.activations import gelu
from transformers.file_utils import (add_code_sample_docstrings, add_start_docstrings, add_start_docstrings_to_model_forward, replace_return_docstrings,)
from transformers.modeling_outputs import SequenceClassifierOutput, BaseModelOutputWithPoolingAndCrossAttentions
from transformers import PreTrainedModel, AutoModel, AutoConfig, TrainingArguments

class LabelDifference(nn.Module):
    def __init__(self, distance_type='l1'):
        super(LabelDifference, self).__init__()
        self.distance_type = distance_type

    def forward(self, labels):
        if self.distance_type == 'l1':
            return torch.abs(
                labels[:, None, :] - labels[None, :, :]
            ).sum(dim=-1)
        else:
            raise ValueError(self.distance_type)

class FeatureSimilarity(nn.Module):
    def __init__(self, similarity_type='l2'):
        super(FeatureSimilarity, self).__init__()
        self.similarity_type = similarity_type

    def forward(self, features):
        # labels: [bs, feat_dim]
        # output: [bs, bs]
        if self.similarity_type == 'l2':
            return - (features[:, None, :] - features[None, :, :]).norm(2, dim=-1)
        else:
            raise ValueError(self.similarity_type)

class RnCLoss(nn.Module):
    def __init__(self, temperature=2, label_diff='l1', feature_sim='l2'):
        super(RnCLoss, self).__init__()
        self.t = temperature
        self.label_diff_fn = LabelDifference(label_diff)
        self.feature_sim_fn = FeatureSimilarity(feature_sim)

    def forward(self, features, labels):
        # features: [bs, 2, feat_dim]
        # labels: [bs, label_dim]

        features = torch.cat([features[:, 0], features[:, 1]], dim=0)  # [2bs, feat_dim]
        labels = labels.repeat(2, 1)  # [2bs, label_dim]

        label_diffs = self.label_diff_fn(labels)
        logits = self.feature_sim_fn(features).div(self.t)
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits -= logits_max.detach()
        exp_logits = logits.exp()

        n = logits.shape[0]  # n = 2bs

        # remove diagonal
        logits = logits.masked_select((1 - torch.eye(n).to(logits.device)).bool()).view(n, n - 1)
        exp_logits = exp_logits.masked_select((1 - torch.eye(n).to(logits.device)).bool()).view(n, n - 1)
        label_diffs = label_diffs.masked_select((1 - torch.eye(n).to(logits.device)).bool()).view(n, n - 1)

        loss = 0.
        for k in range(n - 1):
            pos_logits = logits[:, k]  # 2bs
            pos_label_diffs = label_diffs[:, k]  # 2bs
            neg_mask = (label_diffs >= pos_label_diffs.view(-1, 1)).float()  # [2bs, 2bs - 1]
            pos_log_probs = pos_logits - torch.log((neg_mask * exp_logits).sum(dim=-1))  # 2bs
            loss += - (pos_log_probs / (n * (n - 1))).sum()

        return loss


class Pooler(nn.Module):
    def __init__(self, pooler_type):
        super().__init__()
        self.pooler_type = pooler_type
        assert self.pooler_type == "avg", f"Only 'avg' pooling is supported, got {self.pooler_type}"
#        assert self.pooler_type in ["cls"], "unrecognized pooling type %s" % self.pooler_type
    def forward(self, attention_mask, outputs, special_tokens_mask):
        last_hidden = outputs.last_hidden_state
        valid_mask = ((attention_mask == 1) & (special_tokens_mask == 0)).float()
        mask_expanded = valid_mask.unsqueeze(-1)
        sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask
 #       if self.pooler_type in ['cls_before_pooler', 'cls']:
 #           return last_hidden[:, 0]
 #       else:
 #           raise NotImplementedError
def cl_init(cls, config):
    cls.pooler_type = cls.model_args.pooler_type
    cls.pooler      = Pooler(cls.model_args.pooler_type)
    cls.rnc_loss    = RnCLoss(temperature=2, label_diff='l1', feature_sim='l2')




def cl_forward(cls,
    encoder,
    input_ids=None,
    attention_mask=None,
    special_tokens_mask=None,
    mlm_input_ids=None,
    mlm_labels=None,
    mic_label=None):

    outputs_1 = encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    z1 = F.normalize(cls.pooler(attention_mask, outputs_1, special_tokens_mask), dim=-1, p=2)
    outputs_2 = encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    z2 = F.normalize(cls.pooler(attention_mask, outputs_2, special_tokens_mask), dim=-1, p=2)
    y_mic   = mic_label.unsqueeze(-1)
    z_2view = torch.stack([z1, z2], dim=1)
    cl_loss = cls.rnc_loss(z_2view, y_mic)
    print(f"  RnC loss: {cl_loss.item():.4f}", flush=True)

    mlm_output = cls.mlm_ESM(input_ids=mlm_input_ids, attention_mask=attention_mask, labels=mlm_labels)
    mlm_loss   = mlm_output.loss

    total_loss = cl_loss + (cls.model_args.mlm_weight * mlm_loss)

    print(f"  MLM loss: {mlm_loss.item():.4f} | " f"Total loss: {total_loss.item():.4f}",flush=True)

    return SequenceClassifierOutput(loss=total_loss, logits=None, hidden_states=None, attentions=None)


class CL(PreTrainedModel):
#    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def __init__(self, config, *model_args, **model_kargs):
        super().__init__(config)
        self.model_args = model_kargs["model_args"]
        self.model_name="/home/kinjal14/scratch.energybio/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_finetuned/ESMC_finetuned"
        self.mlm_ESM = AutoModelForMaskedLM.from_pretrained(self.model_name, config=config, trust_remote_code=True)

#        print(f"post_mlm_: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
#        if self.model_args.do_mlm:
#            self.mlm_ESM = AutoModelForMaskedLM.from_pretrained(self.model_name, config=config, trust_remote_code=True)
        cl_init(self, config)
    def forward(self, input_ids=None, attention_mask=None, special_tokens_mask=None, mlm_input_ids=None, mlm_labels=None, mic_label=None):
#        print (input_ids, attention_mask, mlm_input_ids, mlm_labels, flush=True)
        return cl_forward(self, self.mlm_ESM, input_ids=input_ids, attention_mask=attention_mask, special_tokens_mask=special_tokens_mask, mlm_input_ids=mlm_input_ids, mlm_labels=mlm_labels, mic_label=mic_label)
