# Copyright (c) 2022, Zikang Zhou. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import LaplaceNLLLoss
from losses import SoftTargetCrossEntropyLoss
from metrics import ADE
from metrics import FDE
from metrics import MR
from models import GlobalInteractor
from models import LocalEncoder
from models import MLPDecoder
from utils import TemporalData
import copy
import random


class HiVT(pl.LightningModule):

    def __init__(self,
                 historical_steps: int,
                 future_steps: int,
                 num_modes: int,
                 rotate: bool,
                 node_dim: int,
                 edge_dim: int,
                 embed_dim: int,
                 num_heads: int,
                 dropout: float,
                 num_temporal_layers: int,
                 num_global_layers: int,
                 local_radius: float,
                 parallel: bool,
                 lr: float,
                 weight_decay: float,
                 T_max: int,
                 distill: bool = False,
                 **kwargs) -> None:
        super(HiVT, self).__init__()
        self.save_hyperparameters()
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.rotate = rotate
        self.parallel = parallel
        self.lr = lr
        self.weight_decay = weight_decay
        self.T_max = T_max
        self.num_layers = num_global_layers
        self.embed_dim = embed_dim
        self.distill = distill

        self.local_encoder = LocalEncoder(historical_steps=historical_steps,
                                          node_dim=node_dim,
                                          edge_dim=edge_dim,
                                          embed_dim=embed_dim,
                                          num_heads=num_heads,
                                          dropout=dropout,
                                          num_temporal_layers=num_temporal_layers,
                                          local_radius=local_radius,
                                          parallel=parallel)
        self.global_interactor = GlobalInteractor(historical_steps=historical_steps,
                                                  embed_dim=embed_dim,
                                                  edge_dim=edge_dim,
                                                  num_modes=num_modes,
                                                  num_heads=num_heads,
                                                  num_layers=num_global_layers,
                                                  dropout=dropout,
                                                  rotate=rotate)
        self.decoder = MLPDecoder(local_channels=embed_dim,
                                  global_channels=embed_dim,
                                  future_steps=future_steps,
                                  num_modes=num_modes,
                                  uncertain=True)
        self.reg_loss = LaplaceNLLLoss(reduction='mean')
        self.cls_loss = SoftTargetCrossEntropyLoss(reduction='mean')

        self.minADE = ADE()
        self.minFDE = FDE()
        self.minMR = MR()

    def forward(self, data: TemporalData, output_feat: bool = False):
        if self.rotate:
            rotate_mat = torch.empty(data.num_nodes, 2, 2, device=self.device)
            sin_vals = torch.sin(data['rotate_angles'])
            cos_vals = torch.cos(data['rotate_angles'])
            rotate_mat[:, 0, 0] = cos_vals
            rotate_mat[:, 0, 1] = -sin_vals
            rotate_mat[:, 1, 0] = sin_vals
            rotate_mat[:, 1, 1] = cos_vals
            if data.y is not None:
                data.y = torch.bmm(data.y, rotate_mat)
            data['rotate_mat'] = rotate_mat
        else:
            data['rotate_mat'] = None

        local_embed = self.local_encoder(data=data)
        global_embed, target_embed = self.global_interactor(data=data, local_embed=local_embed)
        y_hat, pi, t_hat = self.decoder(local_embed=local_embed, global_embed=global_embed, target_embed=target_embed)
        if output_feat:
            return y_hat, pi, t_hat, local_embed, global_embed, target_embed
        else:
            return y_hat, pi, t_hat

    @staticmethod
    def _flatten_mmd_features(feat: torch.Tensor) -> torch.Tensor:
        return feat.reshape(-1, feat.size(-1))

    def _multi_scale_gaussian_mmd(self,
                                  source: torch.Tensor,
                                  target: torch.Tensor,
                                  scales=(0.25, 0.5, 1.0, 2.0, 4.0),
                                  eps: float = 1e-6) -> torch.Tensor:
        source = self._flatten_mmd_features(source)
        target = self._flatten_mmd_features(target)
        if source.size(0) == 0 or target.size(0) == 0:
            return source.new_zeros(())

        with torch.no_grad():
            combined = torch.cat([source, target], dim=0)
            pairwise_dist = torch.cdist(combined, combined, p=2).pow(2)
            positive_dist = pairwise_dist[pairwise_dist > 0]
            if positive_dist.numel() == 0:
                base_bandwidth = pairwise_dist.new_tensor(1.0)
            else:
                base_bandwidth = positive_dist.median()
            base_bandwidth = base_bandwidth.clamp_min(eps)

        xx_dist = torch.cdist(source, source, p=2).pow(2)
        yy_dist = torch.cdist(target, target, p=2).pow(2)
        xy_dist = torch.cdist(source, target, p=2).pow(2)

        mmd = source.new_zeros(())
        for scale in scales:
            bandwidth = (base_bandwidth * scale).clamp_min(eps)
            gamma = 1.0 / (2.0 * bandwidth)
            mmd = mmd + torch.exp(-gamma * xx_dist).mean()
            mmd = mmd + torch.exp(-gamma * yy_dist).mean()
            mmd = mmd - 2.0 * torch.exp(-gamma * xy_dist).mean()
        return mmd

    def training_step(self, data, batch_idx):
        
        if self.distill:
            y_hat, pi, t_hat, local_embed, global_embed, target_embed = self(data, output_feat=True)
            aug_data = self.random_mask(data, mask_all=True)
            aug_y_hat, aug_pi, aug_t_hat, aug_local_embed, aug_global_embed, aug_target_embed = self(aug_data, output_feat=True)
        else:
            y_hat, pi, t_hat = self(data)
        
        steps = (torch.arange(self.num_layers) + 1) * (int(self.future_steps / self.num_layers))
        reg_mask = ~data['padding_mask'][:, self.historical_steps:]
        valid_steps = reg_mask.sum(dim=-1)
        cls_mask = valid_steps > 0
        target_mask = reg_mask[:, steps-1]
        l2_norm = (torch.norm(t_hat[..., :2] - data.y[:, steps - 1, :], p=2, dim=-1) * target_mask).sum(dim=-1)
        # l2_norm = (torch.norm(y_hat[:, :, :, : 2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)  # [F, N]
        best_mode = l2_norm.argmin(dim=0)
        y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
        t_hat_best = t_hat[best_mode, torch.arange(data.num_nodes)]
        reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
        target_loss = self.reg_loss(t_hat_best[target_mask], data.y[:, steps - 1, :][target_mask])
        soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
        cls_loss = self.cls_loss(pi[cls_mask], soft_target)
        
        if self.distill:
            # aug_reg_mask = ~aug_data['padding_mask'][:, self.historical_steps:]
            # aug_valid_steps = aug_reg_mask.sum(dim=-1)
            # aug_cls_mask = aug_valid_steps > 0
            # aug_target_mask = aug_reg_mask[:, steps-1]
            # aug_l2_norm = (torch.norm(aug_t_hat[..., :2] - aug_data.y[:, steps - 1, :], p=2, dim=-1) * aug_target_mask).sum(dim=-1)
            # aug_best_mode = aug_l2_norm.argmin(dim=0)
            aug_y_hat_best = aug_y_hat[best_mode, torch.arange(data.num_nodes)]
            aug_t_hat_best = aug_t_hat[best_mode, torch.arange(data.num_nodes)]
            aug_reg_loss = self.reg_loss(aug_y_hat_best[reg_mask], data.y[reg_mask])
            aug_target_loss = self.reg_loss(aug_t_hat_best[target_mask], data.y[:, steps - 1, :][target_mask])
            aug_soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
            aug_cls_loss = self.cls_loss(aug_pi[cls_mask], aug_soft_target)
            mmd_loss = self._multi_scale_gaussian_mmd(local_embed, aug_local_embed) \
                + self._multi_scale_gaussian_mmd(global_embed, aug_global_embed) \
                + self._multi_scale_gaussian_mmd(target_embed, aug_target_embed)
            # kl_loss = F.kl_div(F.log_softmax(pi[cls_mask], dim=0), F.softmax(aug_pi[aug_cls_mask], dim=0), reduction='batchmean') + \
                # F.kl_div(F.log_softmax(aug_pi[aug_cls_mask], dim=0), F.softmax(pi[cls_mask], dim=0), reduction='batchmean')
            aug_loss = aug_reg_loss + aug_cls_loss + aug_target_loss
        
            loss = reg_loss + cls_loss + target_loss + aug_loss + 0.0005 * mmd_loss
        else:
            loss = reg_loss + cls_loss + target_loss
    
        self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
        self.log('train_cls_loss', cls_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
        self.log('train_target_loss', target_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, data, batch_idx):
        data = self.random_mask(data)
        
        y_hat, pi, t_hat = self(data)
        steps = (torch.arange(self.num_layers) + 1) * (int(self.future_steps / self.num_layers))
        reg_mask = ~data['padding_mask'][:, self.historical_steps:]
        target_mask = reg_mask[:, steps-1]
        l2_norm = (torch.norm(t_hat[..., :2] - data.y[:, steps - 1, :], p=2, dim=-1) * target_mask).sum(dim=-1)
        # l2_norm = (torch.norm(y_hat[:, :, :, : 2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)  # [F, N]
        best_mode = l2_norm.argmin(dim=0)
        y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
        t_hat_best = t_hat[best_mode, torch.arange(data.num_nodes)]
        reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
        target_loss = F.mse_loss(t_hat_best[..., :2], data.y[:, steps - 1, :], reduction='none').sum(dim=-1) * target_mask
        target_loss = target_loss.sum(dim=0) / target_mask.sum(dim=0).clamp_(min=1)
        target_loss = target_loss.mean()
        self.log('val_reg_loss', reg_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)
        self.log('val_target_loss', target_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)

        y_hat_agent = y_hat[:, data['agent_index'], :, : 2]
        y_agent = data.y[data['agent_index']]
        fde_agent = torch.norm(y_hat_agent[:, :, -1] - y_agent[:, -1], p=2, dim=-1)
        best_mode_agent = fde_agent.argmin(dim=0)
        y_hat_best_agent = y_hat_agent[best_mode_agent, torch.arange(data.num_graphs)]
        self.minADE.update(y_hat_best_agent, y_agent)
        self.minFDE.update(y_hat_best_agent, y_agent)
        self.minMR.update(y_hat_best_agent, y_agent)
        self.log('val_minADE', self.minADE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
        self.log('val_minFDE', self.minFDE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
        self.log('val_minMR', self.minMR, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
    
    def random_mask(self, data, historical_steps=20, random_length=False, random_interpolate=False, mask_all=False):
        m = 1
        n = historical_steps
        new_data=copy.deepcopy(data)
        if mask_all:
            random_mask = torch.rand(new_data['x'].size(0), new_data['x'].size(1)) < 0.5
            random_mask = random_mask.to(new_data['x'].device)
            new_data['x'][random_mask] = 0.0
            new_data['padding_mask'][:, :historical_steps] = new_data['padding_mask'][:, :historical_steps] | random_mask
        else:
            batch_size = len(new_data['agent_index'])
            for bz_idx in range(batch_size):
                idx = new_data['agent_index'][bz_idx]
                if random_length:
                    valid_observation_length=random.randint(m, n)
                else:
                    valid_observation_length=20
                if random_interpolate:
                    indices = torch.arange(0, historical_steps - 1)
                    shuffle = torch.randperm(historical_steps - 1)
                    set_zeros = indices[shuffle][:historical_steps - valid_observation_length]
                else:
                    indices = torch.arange(0, historical_steps - 1)
                    set_zeros = indices[:historical_steps - valid_observation_length]
                new_data['x'][idx][set_zeros] = new_data['x'][idx][set_zeros].fill_(0)
                new_data['padding_mask'][idx][set_zeros] = new_data['padding_mask'][idx][set_zeros].fill_(True)
        # new_data['bos_mask'][:, 0] = ~new_data['padding_mask'][:, 0]
        # new_data['bos_mask'][:, 1: historical_steps] = new_data['padding_mask'][:, : historical_steps-1] & ~new_data['padding_mask'][:, 1: historical_steps]
        return new_data

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM, nn.GRU)
        blacklist_weight_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
                if 'bias' in param_name:
                    no_decay.add(full_param_name)
                elif 'weight' in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ('weight' in param_name or 'bias' in param_name):
                    no_decay.add(full_param_name)
        param_dict = {param_name: param for param_name, param in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
             "weight_decay": self.weight_decay},
            {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.T_max, eta_min=0.0)
        return [optimizer], [scheduler]

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group('HiVT')
        parser.add_argument('--historical_steps', type=int, default=20)
        parser.add_argument('--future_steps', type=int, default=30)
        parser.add_argument('--num_modes', type=int, default=6)
        parser.add_argument('--rotate', type=bool, default=True)
        parser.add_argument('--node_dim', type=int, default=2)
        parser.add_argument('--edge_dim', type=int, default=2)
        parser.add_argument('--embed_dim', type=int, required=True)
        parser.add_argument('--num_heads', type=int, default=8)
        parser.add_argument('--dropout', type=float, default=0.1)
        parser.add_argument('--num_temporal_layers', type=int, default=4)
        parser.add_argument('--num_global_layers', type=int, default=3)
        parser.add_argument('--local_radius', type=float, default=50)
        parser.add_argument('--parallel', type=bool, default=False)
        parser.add_argument('--lr', type=float, default=5e-4)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--T_max', type=int, default=64)
        return parent_parser
