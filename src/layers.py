import torch, math, copy
import torch.nn as nn
import torch.nn.functional as F 
from torch.nn.parameter import Parameter
from typing import Tuple, Optional
import numpy as np

from icd_utils import build_icd_soft_target_matrix


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class FilterLinear(nn.Module):
    def __init__(self, in_features, out_features, identity_matric_size, bias=True):
        super(FilterLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        assert in_features > 1 and out_features > 1, "Passing in nonsense sizes"

        filter_square_matrix = torch.eye(identity_matric_size, requires_grad=False)
        self.register_buffer("filter_square_matrix", filter_square_matrix)

        self.weight = Parameter(torch.Tensor(out_features, in_features))
        if bias: self.bias = Parameter(torch.Tensor(out_features))
        else:    self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None: self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x):
        return F.linear(
            x,
            self.filter_square_matrix.mul(self.weight),
            self.bias
        )

    def __repr__(self):
        return self.__class__.__name__ + '(' \
            + 'in_features=' + str(self.in_features) \
            + ', out_features=' + str(self.out_features) \
            + ', bias=' + str(self.bias is not None) + ')'


class GRUD(nn.Module):
    def __init__(self, input_size, hidden_size, dropout, **kwargs):
        super(GRUD, self).__init__()


        self.hidden_size = hidden_size
        self.delta_size = input_size
        self.mask_size = input_size

        self.zl = nn.Linear(input_size + hidden_size + self.mask_size, hidden_size) # Wz, Uz are part of the same network. the bias is bz
        self.rl = nn.Linear(input_size + hidden_size + self.mask_size, hidden_size) # Wr, Ur are part of the same network. the bias is br
        self.hl = nn.Linear(input_size + hidden_size + self.mask_size, hidden_size) # W, U are part of the same network. the bias is b
        
        self.gamma_x_l = FilterLinear(self.delta_size, self.delta_size, input_size)
        self.gamma_h_l = nn.Linear(self.delta_size, self.hidden_size) 

        self.recurrent_dropout1 = nn.Dropout(dropout)
        self.recurrent_dropout2 = nn.Dropout(dropout)
        self.recurrent_dropout3 = nn.Dropout(dropout)

    def step(self, x, x_last_obsv, x_mean, h, mask, delta):

        batch_size = x.size()[0]
        dim_size = x.size()[1]

        self.zeros = torch.zeros(batch_size, self.delta_size).type_as(h)
        self.zeros_h=torch.zeros(batch_size, self.hidden_size).type_as(h)

        # x
        # gamma_x_l_delta = self.gamma_x_l(delta)
        delta_x = torch.exp(-torch.max(self.zeros, self.gamma_x_l(delta))) #exponentiated negative rectifier

        x_mean = x_mean.repeat(batch_size, 1)
        x = mask * x + (1 - mask) * (delta_x * x_last_obsv + (1 - delta_x) * x_mean)

        # h
        # gamma_h_l_delta = self.gamma_h_l(delta)
        delta_h = torch.exp(-torch.max(self.zeros_h, self.gamma_h_l(delta))) #self.zeros became self.zeros_h to accomodate hidden size != input size
        
        h = delta_h * h

        # Basically trying to follow the recurrent dp patterns in https://github.com/PeterChe1990/GRU-D/blob/9e1274a1ad67135137f53159eafc92c7278a931a/nn_utils/grud_layers.py#L270-L293

        comb1 = torch.cat((x, self.recurrent_dropout1(h), mask), 1)
        comb2 = torch.cat((x, self.recurrent_dropout2(h), mask), 1)

        z = torch.sigmoid(self.zl(comb1))
        r = torch.sigmoid(self.rl(comb2))

        comb3 = torch.cat((x, r * self.recurrent_dropout3(h), mask), 1)
        h_tilde = torch.tanh(self.hl(comb3))

        # previous implem w/o dp
        # # comb
        # combined = torch.cat((x, h, mask), 1)
        # z = torch.sigmoid(self.zl(combined)) #sigmoid(W_z*x_t + U_z*h_{t-1} + V_z*m_t + bz)
        # r = torch.sigmoid(self.rl(combined)) #sigmoid(W_r*x_t + U_r*h_{t-1} + V_r*m_t + br)
        # # comb reset
        # combined_r = torch.cat((x, r * h, mask), 1)
        # h_tilde = torch.tanh(self.hl(combined_r)) #tanh(W*x_t +U(r_t*h_{t-1}) + V*m_t) + b

        # gated
        h = (1 - z) * h + z * h_tilde
        
        return h

    def forward(self, X, X_last_obsv, Mask, Delta):
        batch_size, step_size, spatial_size = X.size()

        Hidden_State = torch.zeros(batch_size, self.hidden_size).type_as(X)

        assert self.X_mean.sum != 0, 'init X mean required'

        outputs = None
        for i in range(step_size):
            Hidden_State = self.step(
                    torch.squeeze(X[:,i:i+1,:], 1),
                    torch.squeeze(X_last_obsv[:,i:i+1,:], 1),
                    torch.squeeze(self.X_mean[:,i:i+1,:], 1),
                    Hidden_State,
                    torch.squeeze(Mask[:,i:i+1,:], 1),
                    torch.squeeze(Delta[:,i:i+1,:], 1),
                )

            if outputs is None:
                outputs = Hidden_State.unsqueeze(1)
            else:
                outputs = torch.cat((outputs, Hidden_State.unsqueeze(1)), 1)
                
        return outputs, outputs[:,-1,:]

    def _init_x_mean(self, X_mean):
        X_mean = torch.from_numpy(X_mean.copy()).float()
        self.register_buffer('X_mean', X_mean)



# MHA; based on HF implementation
class BertAttention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob, ctx_dim=None):
        super().__init__()

        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({hidden_size}) is not a multiple of the number of attention "
                f"heads ({num_attention_heads})"
            )

        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        if ctx_dim is None:
            ctx_dim = hidden_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(ctx_dim, self.all_head_size)
        self.value = nn.Linear(ctx_dim, self.all_head_size)

        self.dropout = nn.Dropout(attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, context, attention_mask=None):

        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(context))
        value_layer = self.transpose_for_scores(self.value(context))

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        if attention_mask is not None:
            # mask: 1, 0; same setup as HF
            assert attention_mask.unique().sum() == 1
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * -10000.0

            attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        attention_probs = self.dropout(attention_probs)


        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        return context_layer


class BertAttOutput(nn.Module):
    def __init__(self, hidden_size, hidden_dropout_prob) -> None:
        super().__init__()

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.LayerNorm(hidden_states)
        hidden_states = self.dropout(self.dense(hidden_states))
        return hidden_states + input_tensor



class BertSelfAttnLayer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob):
        super().__init__()

        self.attn = BertAttention(hidden_size, num_attention_heads, attention_probs_dropout_prob)
        self.output = BertAttOutput(hidden_size, attention_probs_dropout_prob)

    def forward(self, input_tensor, attention_mask=None):
        output = self.attn(input_tensor, input_tensor, attention_mask)
        attention_output = self.output(output, input_tensor)
        return attention_output

class BertCrossAttnLayer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob, ctx_dim=None):
        super().__init__()

        self.attn = BertAttention(hidden_size, num_attention_heads, attention_probs_dropout_prob, ctx_dim)
        self.output = BertAttOutput(hidden_size, attention_probs_dropout_prob)

    def forward(self, input_tensor, ctx_tensor, attention_mask=None):
        output = self.attn(input_tensor, ctx_tensor, attention_mask)
        attention_output = self.output(output, input_tensor)
        return attention_output



class BertMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_dropout_prob):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
            nn.Dropout(hidden_dropout_prob)
        )
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, input_tensor):
        hidden_states = self.mlp(self.LayerNorm(input_tensor))
        return hidden_states + input_tensor


class BertEncoderLayer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, intermediate_size, dropout):
        super().__init__()

        self.mha = BertSelfAttnLayer(hidden_size, num_attention_heads, dropout)
        self.mlp = BertMLP(hidden_size, intermediate_size, dropout)

    def forward(self, hidden_states, attention_mask=None):
        attention_output = self.mha(hidden_states, attention_mask)
        layer_output = self.mlp(attention_output)
        return layer_output


class CrossEncoderLayer(nn.Module):
    def __init__(self, ts_size, txt_size, num_attention_heads, dropout):
        super().__init__()

        self.ts2txt_cross_attention = BertAttention(ts_size, num_attention_heads, dropout, txt_size)
        self.txt2ts_cross_attention = BertAttention(txt_size, num_attention_heads, dropout, ts_size)

        self.ts_self_encoder = BertEncoderLayer(ts_size, num_attention_heads, ts_size, dropout)
        self.txt_self_encoder = BertEncoderLayer(txt_size, num_attention_heads, txt_size, dropout)

    def forward(self, hidden_states_ts, hidden_states_txt, attention_mask_ts=None, attention_mask_txt=None):
        
        # not attending to cls token
        # if attention_mask_ts is not None:
        #     attention_mask_ts[:, 0] = 0
        # if attention_mask_txt is not None:
        #     attention_mask_txt[:, 0] = 0

        new_ts = self.ts2txt_cross_attention(hidden_states_ts, hidden_states_txt, attention_mask_txt)
        new_ts = self.ts_self_encoder(new_ts, attention_mask_ts)
        
        new_txt = self.txt2ts_cross_attention(hidden_states_txt, hidden_states_ts, attention_mask_ts)
        new_txt = self.txt_self_encoder(new_txt, attention_mask_txt)

        return new_ts, new_txt 


class BertEncoder(nn.Module):
    def __init__(self, config, hidden_size, num_layer):
        super().__init__()

        layer = BertEncoderLayer(
            hidden_size=hidden_size,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=int(hidden_size * config.intermediate_multiplier),
            dropout=config.dropout,
        )
        self.hidden_size = hidden_size
        self.layers = _get_clones(layer, num_layer)

        self.max_position_embeddings = getattr(config, "max_position_embeddings", 512)
        self.pos_type = "sinusoid"
        self._init_pos_embed(self.pos_type)

    def _init_pos_embed(self, pos_type="sinusoid"):
        max_position_embeddings = self.max_position_embeddings

        d_model = self.hidden_size
        pe = torch.zeros(max_position_embeddings, d_model)
        position = torch.arange(0, max_position_embeddings, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, hidden_states, attention_mask=None):
        length = hidden_states.size(1)

        if length > self.pe.size(1):
            raise ValueError(
                f"Sequence length {length} exceeds max_position_embeddings "
                f"{self.pe.size(1)}. Increase --max_position_embeddings."
            )

        hidden_states = hidden_states + self.pe[:, :length].to(hidden_states.device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)

        return hidden_states


class CrossEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        layer = CrossEncoderLayer(
            ts_size=config.ts_size,
            txt_size=config.txt_size,
            num_attention_heads=config.num_attention_heads,
            dropout=config.dropout
        )

        self.ts_size = config.ts_size
        self.txt_size = config.txt_size

        self.layers = _get_clones(layer, config.num_layer_cross)

    def forward(self, hidden_ts, hidden_txt, mask_ts=None, mask_txt=None):
        
        for layer in self.layers:
            hidden_ts, hidden_txt = layer(hidden_ts, hidden_txt, mask_ts, mask_txt)

        return hidden_ts, hidden_txt 


## Model 

class FusionModel(nn.Module):
    def __init__(self, config, Y) -> None:
        super().__init__()

        self._init_cls(config)
        self._init_layers(config, Y)


    def _init_layers(self, config, Y):

        ts_size = config.ts_size
        txt_size = config.txt_size

        ts_num_layer = config.num_layer_ts
        txt_num_layer = config.num_layer_txt

        # encoders 
        self.ts_encoder = BertEncoder(config, ts_size, ts_num_layer)
        self.txt_encoder= BertEncoder(config, txt_size, txt_num_layer)

        self.cross_encoder = CrossEncoder(config)

        self.multitask = bool(getattr(config, 'multitask', False))
        self.icd_only = bool(getattr(config, 'icd_only', False))
        self.icd_loss_weight = float(getattr(config, 'icd_loss_weight', 1.0))
        self.hier_icd_beta = float(getattr(config, 'hier_icd_beta', 0.0))
        self.icd_label_embed_alpha = float(getattr(config, 'icd_label_embed_alpha', 0.5))
        self.icd_label_embed_temp = float(getattr(config, 'icd_label_embed_temp', 0.2))
        self.icd_label_attention = bool(getattr(config, 'icd_label_attention', False))
        self.icd_label_attention_alpha = float(getattr(config, 'icd_label_attention_alpha', 1.0))

        if self.multitask:
            group_classes = int(getattr(config, 'group_num_classes', Y))
            icd_classes = int(getattr(config, 'icd_num_classes', 0))
            if group_classes <= 0 or icd_classes <= 0:
                raise ValueError("multitask requires group_num_classes and icd_num_classes > 0")

            self.output_layer_group = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(ts_size + txt_size, ts_size + txt_size),
                nn.Tanh(),
                nn.Linear(ts_size + txt_size, group_classes),
            )
            self.output_layer_icd = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(ts_size + txt_size, ts_size + txt_size),
                nn.Tanh(),
                nn.Linear(ts_size + txt_size, icd_classes),
            )

            label_embeddings = getattr(config, 'icd_label_embeddings', None)
            self.use_icd_label_embeddings = label_embeddings is not None and self.icd_label_embed_alpha != 0.0
            self.use_icd_label_attention = label_embeddings is not None and self.icd_label_attention
            if self.use_icd_label_embeddings or self.use_icd_label_attention:
                label_embeddings = torch.as_tensor(label_embeddings, dtype=torch.float32)
                if label_embeddings.ndim != 2 or label_embeddings.size(0) != icd_classes:
                    raise ValueError(
                        f"icd_label_embeddings must have shape [{icd_classes}, D], got {tuple(label_embeddings.shape)}"
                    )
                final_dim = ts_size + txt_size
                self.register_buffer('icd_label_embeddings', label_embeddings, persistent=True)
                if self.use_icd_label_embeddings:
                    self.icd_label_proj = nn.Sequential(
                        nn.Linear(label_embeddings.size(1), final_dim),
                        nn.LayerNorm(final_dim),
                    )
                    self.icd_patient_proj = nn.Sequential(
                        nn.Linear(final_dim, final_dim),
                        nn.LayerNorm(final_dim),
                    )
                if self.use_icd_label_attention:
                    if ts_size != txt_size:
                        raise ValueError("--icd_label_attention requires --ts_size and --txt_size to be equal.")
                    self.icd_query_proj = nn.Sequential(
                        nn.Linear(label_embeddings.size(1), ts_size),
                        nn.LayerNorm(ts_size),
                    )
                    self.icd_label_attn = BertAttention(
                        hidden_size=ts_size,
                        num_attention_heads=config.num_attention_heads,
                        attention_probs_dropout_prob=config.dropout,
                        ctx_dim=ts_size,
                    )
                    self.icd_label_attn_mlp = BertMLP(
                        ts_size, int(ts_size * config.intermediate_multiplier), config.dropout
                    )
                    self.icd_label_token_scorer = nn.Sequential(
                        nn.Dropout(config.dropout),
                        nn.Linear(ts_size, 1),
                    )
            else:
                self.icd_label_embeddings = None

            icd_to_group = getattr(config, 'icd_to_group', None)
            if self.hier_icd_beta > 0:
                if icd_to_group is None or len(icd_to_group) != icd_classes:
                    raise ValueError(
                        f"hier_icd_beta requires icd_to_group length {icd_classes}, got {icd_to_group}"
                    )
                self.register_buffer(
                    'icd_to_group', torch.tensor(icd_to_group, dtype=torch.long), persistent=False
                )
            else:
                self.icd_to_group = None

            self.use_icd_hier_soft_loss = bool(getattr(config, 'use_icd_hier_soft_loss', False))
            self.icd_hier_loss_weight = float(getattr(config, 'icd_hier_loss_weight', 0.2))
            if self.use_icd_hier_soft_loss:
                id_to_code = getattr(config, 'icd_id_to_label', None)
                if id_to_code is None or len(id_to_code) != icd_classes:
                    raise ValueError(
                        f"--use_icd_hier_soft_loss requires icd_id_to_label length {icd_classes}, got {id_to_code}"
                    )
                soft_targets = build_icd_soft_target_matrix(
                    id_to_code,
                    icd_to_group=icd_to_group,
                    exact_mass=getattr(config, 'icd_soft_exact', 0.75),
                    family_mass=getattr(config, 'icd_soft_family', 0.15),
                    chapter_mass=getattr(config, 'icd_soft_chapter', 0.05),
                    group_mass=getattr(config, 'icd_soft_group', 0.05),
                )
                self.register_buffer(
                    'icd_soft_targets', torch.tensor(soft_targets, dtype=torch.float32), persistent=False
                )
            else:
                self.icd_soft_targets = None

            self.criterion_group = nn.CrossEntropyLoss()
            if hasattr(config, 'icd_class_weights') and config.icd_class_weights is not None:
                icd_weights = torch.tensor(config.icd_class_weights, dtype=torch.float32)
                self.criterion_icd = nn.CrossEntropyLoss(weight=icd_weights, ignore_index=-100)
            else:
                self.criterion_icd = nn.CrossEntropyLoss(ignore_index=-100)
        else:
            self.output_layer = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(ts_size + txt_size, ts_size + txt_size),
                nn.Tanh(),
                nn.Linear(ts_size + txt_size, Y),
            )

            if hasattr(config, 'class_weights') and config.class_weights is not None:
                weights_tensor = torch.tensor(config.class_weights, dtype=torch.float32)
                self.criterion = nn.CrossEntropyLoss(weight=weights_tensor)
            else:
                self.criterion = nn.CrossEntropyLoss()


    def _init_cls(self, config):
        # cls tokens 
        cls_ts = Parameter(torch.randn(1, 1, config.ts_size))
        cls_txt= Parameter(torch.randn(1, 1, config.txt_size))
        torch.nn.init.xavier_uniform_(cls_ts.data)
        torch.nn.init.xavier_uniform_(cls_txt.data)
        self.register_parameter('cls_ts', cls_ts)
        self.register_parameter('cls_txt', cls_txt)

    def _append_cls(self, ts_input, txt_input, ts_attn_mask, txt_attn_mask):

        bsize = ts_input.size(0)
        cls_ts = self.cls_ts.expand(bsize, -1, -1)
        cls_txt= self.cls_txt.expand(bsize, -1, -1)
        ts_input = torch.cat([cls_ts, ts_input], 1)
        txt_input= torch.cat([cls_txt, txt_input], 1)

        mask_one = torch.ones(bsize, 1)
        if ts_attn_mask is not None:
            ts_attn_mask = torch.cat([mask_one.type_as(ts_attn_mask), ts_attn_mask], 1)
        if txt_attn_mask is not None:
            txt_attn_mask = torch.cat([mask_one.type_as(txt_attn_mask), txt_attn_mask], 1)

        return ts_input, txt_input, ts_attn_mask, txt_attn_mask


    def forward(self, ts_input, txt_input, target, ts_attn_mask=None, txt_attn_mask=None, *args, **kwargs):

        # print(ts_input.size())
        # print(txt_input.size())

        # print(ts_attn_mask)
        # print(txt_attn_mask)
        
        # cls 
        ts_input, txt_input, ts_attn_mask, txt_attn_mask = self._append_cls(ts_input, txt_input, ts_attn_mask, txt_attn_mask)

        # encode
        hidden_ts = self.ts_encoder(ts_input, ts_attn_mask)
        hidden_txt= self.txt_encoder(txt_input, txt_attn_mask)

        hidden_ts, hidden_txt = self.cross_encoder(hidden_ts, hidden_txt, ts_attn_mask, txt_attn_mask)

        # output
        cls_ts = hidden_ts[:, 0]
        cls_txt= hidden_txt[:, 0]

        final_hidden = torch.cat([cls_ts, cls_txt], -1)

        if self.multitask:
            logits_group = self.output_layer_group(final_hidden)
            logits_icd_raw = self.output_layer_icd(final_hidden)

            if self.use_icd_label_embeddings:
                patient_for_label = F.normalize(self.icd_patient_proj(final_hidden), dim=-1)
                labels_for_label = F.normalize(self.icd_label_proj(self.icd_label_embeddings), dim=-1)
                label_similarity_logits = patient_for_label @ labels_for_label.t()
                label_similarity_logits = label_similarity_logits / max(self.icd_label_embed_temp, 1e-6)
                logits_icd_raw = logits_icd_raw + self.icd_label_embed_alpha * label_similarity_logits

            if self.use_icd_label_attention:
                patient_tokens = torch.cat([hidden_ts, hidden_txt], dim=1)
                patient_mask = None
                if ts_attn_mask is not None and txt_attn_mask is not None:
                    patient_mask = torch.cat([ts_attn_mask, txt_attn_mask], dim=1)
                label_queries = self.icd_query_proj(self.icd_label_embeddings)
                label_queries = label_queries.unsqueeze(0).expand(final_hidden.size(0), -1, -1)
                label_context = self.icd_label_attn(label_queries, patient_tokens, patient_mask)
                label_context = self.icd_label_attn_mlp(label_context)
                label_attention_logits = self.icd_label_token_scorer(label_context).squeeze(-1)
                logits_icd_raw = logits_icd_raw + self.icd_label_attention_alpha * label_attention_logits

            if self.hier_icd_beta > 0:
                group_log_probs = F.log_softmax(logits_group, dim=-1)
                hierarchy_adjustment = group_log_probs[:, self.icd_to_group.to(logits_group.device)]
                logits_icd = logits_icd_raw + self.hier_icd_beta * hierarchy_adjustment
            else:
                logits_icd = logits_icd_raw

            target_group = target[:, 0].long()
            target_icd = target[:, 1].long()
            loss_group = self.criterion_group(logits_group, target_group)
            icd_mask = target_icd >= 0
            if icd_mask.any():
                loss_icd = self.criterion_icd(logits_icd, target_icd)
                if self.use_icd_hier_soft_loss and self.icd_hier_loss_weight > 0:
                    valid_logits = logits_icd[icd_mask]
                    valid_targets = target_icd[icd_mask]
                    soft_targets = self.icd_soft_targets.to(valid_logits.device)[valid_targets]
                    soft_loss = -(soft_targets * F.log_softmax(valid_logits, dim=-1)).sum(dim=-1).mean()
                    loss_icd = loss_icd + self.icd_hier_loss_weight * soft_loss
            else:
                loss_icd = logits_icd.sum() * 0.0
            loss = loss_icd if self.icd_only else loss_group + self.icd_loss_weight * loss_icd
            return {"group": logits_group, "icd": logits_icd}, loss

        logits = self.output_layer(final_hidden)
        loss = self.criterion(logits, target)

        return logits, loss


class ContrastFusionModel(FusionModel):
    def __init__(self, config, Y) -> None:
        super().__init__(config, Y)

        self._init_cls(config)
        self._init_layers(config, Y)

        self._init_contrast(config)
        self._init_momentum_layers(config)


    def _init_momentum_layers(self, config):

        ts_size = config.ts_size
        txt_size = config.txt_size

        ts_num_layer = config.num_layer_ts
        txt_num_layer = config.num_layer_txt

        self.ts_encoder_m = BertEncoder(config, ts_size, ts_num_layer)
        self.txt_encoder_m= BertEncoder(config, txt_size, txt_num_layer)

        self.ts_proj_m = nn.Linear(ts_size, config.contrast_embed_dim)
        self.txt_proj_m= nn.Linear(txt_size, config.contrast_embed_dim)


        self.model_pairs = [
            [self.ts_encoder, self.ts_encoder_m],
            [self.txt_encoder, self.txt_encoder_m],
            [self.ts_proj, self.ts_proj_m],
            [self.txt_proj, self.txt_proj_m],
        ]

        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data.copy_(param.data)  # initialize
                param_m.requires_grad = False  # not update by gradient


    def _init_contrast(self, config):

        embed_dim = config.contrast_embed_dim

        self.ts_proj = nn.Linear(config.ts_size, embed_dim)
        self.txt_proj = nn.Linear(config.txt_size, embed_dim)

        self.temp = Parameter(torch.ones([]) * config.temp)

        self.queue_size = config.queue_size
        self.momentum = config.momentum
        self.alpha = config.alpha

        self.train_stage = True

        # create the queue
        self.register_buffer("ts_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("txt_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))  
                             
        self.ts_queue = nn.functional.normalize(self.ts_queue, dim=0)
        self.txt_queue = nn.functional.normalize(self.txt_queue, dim=0)

    def forward(self, ts_input, txt_input, target, ts_attn_mask=None, txt_attn_mask=None):
        
        with torch.no_grad():
            self.temp.clamp_(0.001,0.5)

        # cls 
        ts_input, txt_input, ts_attn_mask, txt_attn_mask = self._append_cls(ts_input, txt_input, ts_attn_mask, txt_attn_mask)

        # encode
        hidden_ts = self.ts_encoder(ts_input, ts_attn_mask)
        hidden_txt= self.txt_encoder(txt_input, txt_attn_mask)

        ts_feat = F.normalize(self.ts_proj(hidden_ts[:, 0]), dim=-1)
        txt_feat = F.normalize(self.txt_proj(hidden_txt[:, 0]), dim=-1)

        # get momentum fts 
        with torch.no_grad():
            self._momentum_update()
            
            hidden_ts_m = self.ts_encoder_m(ts_input, ts_attn_mask)
            hidden_txt_m = self.txt_encoder_m(txt_input, txt_attn_mask)

            ts_feat_m = F.normalize(self.ts_proj_m(hidden_ts_m[:, 0]), dim=-1)
            txt_feat_m = F.normalize(self.txt_proj_m(hidden_txt_m[:, 0]), dim=-1)

            ts_feat_all = torch.cat([ts_feat_m.T, self.ts_queue.clone().detach()], dim=1)
            txt_feat_all = torch.cat([txt_feat_m.T, self.txt_queue.clone().detach()], dim=1)

            sim_targets = torch.zeros(ts_feat_m.size(0), ts_feat_all.size(1)).to(ts_feat_m.device)
            sim_targets.fill_diagonal_(1) 

        sim_ts2txt = ts_feat @ txt_feat_all / self.temp
        sim_txt2ts = txt_feat @ ts_feat_all / self.temp

        loss_ts2txt = -torch.sum(F.log_softmax(sim_ts2txt, dim=1)*sim_targets,dim=1).mean()
        loss_txt2ts = -torch.sum(F.log_softmax(sim_txt2ts, dim=1)*sim_targets,dim=1).mean()

        loss_contrastive = (loss_ts2txt+loss_txt2ts)/2
        
        if self.train_stage:
            # no update when forward on val and test
            self._dequeue_and_enqueue(ts_feat_m, txt_feat_m)
        # else:
        #     print('skip')


        # cross attn fusion and final output
        hidden_ts, hidden_txt = self.cross_encoder(hidden_ts, hidden_txt, ts_attn_mask, txt_attn_mask)

        # output
        cls_ts = hidden_ts[:, 0]
        cls_txt= hidden_txt[:, 0]

        final_hidden = torch.cat([cls_ts, cls_txt], -1)

        logits = self.output_layer(final_hidden)

        # loss_sup = nn.CrossEntropyLoss()(logits, target)
        loss_sup = self.criterion(logits, target)

        # final loss
        loss = self.alpha * loss_contrastive + (1 - self.alpha) * loss_sup

        return logits, loss



    @torch.no_grad()
    def _momentum_update(self):
        for model_pair in self.model_pairs:           
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)
                
    @torch.no_grad()
    def _dequeue_and_enqueue(self, ts_feat, txt_feat):
        # # gather keys before updating queue
        # ts_feats = concat_all_gather(ts_feat)
        # txt_feats = concat_all_gather(txt_feat)

        ts_feats = ts_feat
        txt_feats = txt_feat

        batch_size = ts_feats.shape[0]

        ptr = int(self.queue_ptr)
        # print(self.queue_size, batch_size, self.queue_size % batch_size)
        assert self.queue_size % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        # print(ptr, ptr+batch_size, batch_size)
        self.ts_queue[:, ptr:ptr + batch_size] = ts_feats.T
        self.txt_queue[:, ptr:ptr + batch_size] = txt_feats.T
        ptr = (ptr + batch_size) % self.queue_size  # move pointer

        self.queue_ptr[0] = ptr 





class ExpModel(nn.Module):
    def __init__(self, config, Y):
        super().__init__()

        config.txt_size = config.ts_size
        self.hidden_size = config.txt_size

        if config.add_contrast:
            self.fusion = ContrastFusionModel(config, Y)
        else:
            self.fusion = FusionModel(config, Y)

        self.task = getattr(config, 'task', 'mort_hosp')
        if self.task == 'bone_class':
            img_feat_dim = getattr(config, 'img_feat_dim', 3584) 
            txt_feat_dim = getattr(config, 'txt_feat_dim', 3584)
            # self.img_proj = nn.Linear(img_feat_dim, config.ts_size)
            # self.txt_proj = nn.Linear(txt_feat_dim, config.txt_size)
            # print("DEBUG: Using img_feat_dim =", img_feat_dim)
            self.img_proj = nn.Sequential(
                nn.Linear(img_feat_dim, config.ts_size),
                nn.LayerNorm(config.ts_size),
                nn.Dropout(config.dropout)
            )
            self.txt_proj = nn.Sequential(
                nn.Linear(txt_feat_dim, config.txt_size),
                nn.LayerNorm(config.txt_size),
                nn.Dropout(config.dropout)
            )
        else:
            self.grud = GRUD(104, config.ts_size, config.dropout_grud)
            self.lstm = nn.LSTM(768, config.txt_size, batch_first=True)

    def forward(self, x_ts, x_txt, labels, ts_attn_mask=None, txt_attn_mask=None):
        if self.task == 'bone_class':
            # x_ts is the image embedding, shape [batch_size, 1, img_feat_dim]
            # x_txt is the text embedding, shape [batch_size, 1, txt_feat_dim]
            # print(f"DEBUG: Input x_ts shape: {x_ts.shape}")
            if x_ts.dim() == 2:
                x_ts = x_ts.unsqueeze(1)
            if x_txt.dim() == 2:
                x_txt = x_txt.unsqueeze(1)

            ts_input = self.img_proj(x_ts.float())
            txt_input = self.txt_proj(x_txt.float())
        else:
            # encode measurements
            x = x_ts.float()

            mask = x[:, :, torch.arange(0, x.size(2), 3)]
            measurement = x[:, :, torch.arange(1, x.size(2), 3)]
            time = x[:, :, torch.arange(2, x.size(2), 3)]

            measurement_last_obsv = measurement # followed mimic extract repo; masking will take care of imputed values
            x_input = (measurement, measurement_last_obsv, mask, time)

            ts_input, _ = self.grud(*x_input)
            # if x_txt.size(1) == 0:
            #     # skip lstm 
            #     txt_input = torch.zeros(x_txt.size(0), 0, self.hidden_size).type_as(x_txt)
            # else:
            txt_input, _ = self.lstm(x_txt)

        # run through fusion
        logits, loss = self.fusion(ts_input, txt_input, labels, ts_attn_mask, txt_attn_mask)

        return logits, loss


def init_model(config):

    task = config.task
    modality = config.modality

    if task == 'ms_drg':
        Y = 570
    elif task == 'apr_drg':
        Y = 849 
    elif task == 'bone_class':
        if getattr(config, 'multitask', False):
            Y = int(getattr(config, 'group_num_classes', 0) or getattr(config, 'num_classes', 0) or 0)
            if Y <= 0 or int(getattr(config, 'icd_num_classes', 0) or 0) <= 0:
                raise ValueError("multitask bone_class requires group_num_classes and icd_num_classes")
        else:
            Y = int(getattr(config, 'num_classes', 0) or 0)
            if Y <= 0:
                raise ValueError(
                    "bone_class requires --num_classes > 0 or metadata-based inference "
                    "in ExpDataModule before model initialization."
                )
    else:
        Y = 2 

    model = ExpModel(config, Y)

    return model 











