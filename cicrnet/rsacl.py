import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):   
    def __init__(self, dim_in, projection_size=128):   
        super(ProjectionHead, self).__init__()   
        self.net = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_in, projection_size, kernel_size=1, bias=False)   
        )
    def forward(self, x):
        return self.net(x)

class MemoryBank:
    def __init__(self, device, D, num_classes, n_mem=200):
        self.device = device
        self.n_mem = n_mem
        self.cls_queues = {c: [] for c in range(1, num_classes)}

    def push_batch(self, cls_items):
        """ 严格基于先进先出(FIFO)进行无梯度特征入库 """
        for c, feats in cls_items.items():
            if c == 0: continue
            q = self.cls_queues.setdefault(c, [])
            for f in feats:
                q.append(f.detach().to(self.device))
                if len(q) > self.n_mem:
                    q.pop(0)
            self.cls_queues[c] = q

    def get_pos_neg_for_class(self, c):
        P_list = self.cls_queues.get(c, [])
        if len(P_list) == 0:
            return None, None
        P = torch.stack(P_list, dim=0).to(self.device)
        negs = []
        for j, q in self.cls_queues.items():
            if j == c: continue
            if len(q) > 0:
                negs.append(torch.stack(q, dim=0))
        N = torch.cat(negs, dim=0).to(self.device) if len(negs) > 0 else None
        return P, N

class RSACL(nn.Module):
    """
    Region-aware Semantics Augmented Contrastive Learning (RSACL)
    """
    def __init__(self, in_channels, num_classes, proj_dim=64, K1=50, K2=20, 
                 N_mem=200, tau_sim=0.07, pseudo_tau=0.9, alpha=0.5, warmup_epochs=5):
        super(RSACL, self).__init__()
        print("=================================>RSACL<==================================")
        self.num_classes = num_classes
        self.K1 = int(K1)
        self.K2 = int(K2)
        self.tau_sim = float(tau_sim)
        self.pseudo_tau = float(pseudo_tau)
        self.alpha = float(alpha)
        self.warmup_epochs = int(warmup_epochs)
        
        self.proj_head = ProjectionHead(dim_in=in_channels, projection_size=proj_dim)
        
        self.device = None
        self.memory = None
        self.proj_dim = proj_dim
        self.N_mem = N_mem

    def _init_memory(self, device):
        if self.memory is None or self.device != device:
            self.device = device
            self.memory = MemoryBank(device=device, D=self.proj_dim, num_classes=self.num_classes, n_mem=self.N_mem)

    def _downsample_label(self, label, target_size):
        return F.interpolate(label.unsqueeze(1).float(), size=target_size, mode='nearest').squeeze(1).long()

    def _build_pseudo_masks(self, logits1, logits2, L_T1, L_T2, target_size):
        # 1. 修复 Bug 2: 切片剔除 0 类，严格仅在 1~K 的语义类中寻找最大置信度
        p1 = F.softmax(logits1, dim=1)
        p2 = F.softmax(logits2, dim=1)
        
        semantic_p1 = p1[:, 1:, :, :]
        semantic_p2 = p2[:, 1:, :, :]
        
        conf1, semantic_arg1 = semantic_p1.max(dim=1)
        conf2, semantic_arg2 = semantic_p2.max(dim=1)
        
        # 将索引 + 1 映射回全局类别 ID (1~K)
        arg1 = semantic_arg1 + 1
        arg2 = semantic_arg2 + 1

        # 2. 分区挖掘 (GT 强监督区域 与 伪标签高置信度区域)
        L1_ds = self._downsample_label(L_T1, target_size)
        L2_ds = self._downsample_label(L_T2, target_size)
        
        M_GT_ds = (L1_ds > 0) | (L2_ds > 0)
        cond1 = (~M_GT_ds)
        cond2 = (conf1 >= self.pseudo_tau) & (conf2 >= self.pseudo_tau)
        cond3 = (arg1 == arg2)
        Omega_stable = cond1 & cond2 & cond3
        
        return Omega_stable, M_GT_ds, arg1, L1_ds, L2_ds, conf1, conf2

    def _collect_anchors_and_candidates(self, z1, z2, logits1, logits2, L_T1, L_T2):
        B, D, H, W = z1.shape
        target_size = (H, W)
        
        Omega_stable, M_GT_ds, y_pseudo, L1_ds, L2_ds, conf1, conf2 = \
            self._build_pseudo_masks(logits1, logits2, L_T1, L_T2, target_size)

        z1_flat = z1.permute(0, 2, 3, 1).contiguous().view(-1, D)
        z2_flat = z2.permute(0, 2, 3, 1).contiguous().view(-1, D)
        avg_conf_flat = (0.5 * (conf1 + conf2)).view(-1).contiguous()

        Omega_stable_f = Omega_stable.view(-1)
        M_GT_f = M_GT_ds.view(-1)
        y_pseudo_f = y_pseudo.view(-1)
        L1_f = L1_ds.view(-1)
        L2_f = L2_ds.view(-1)

        anchors = {}
        mem_candidates = {c: [] for c in range(1, self.num_classes)}

        for c in range(1, self.num_classes):
            mask_pseudo = (y_pseudo_f == c) & Omega_stable_f
            f_p1, f_p2, s_p = (z1_flat[mask_pseudo], z2_flat[mask_pseudo], avg_conf_flat[mask_pseudo]) if mask_pseudo.any() else (None, None, None)

            mask_gt1 = (L1_f == c) & M_GT_f
            f_g1, s_g1 = (z1_flat[mask_gt1], avg_conf_flat[mask_gt1] + 1.0) if mask_gt1.any() else (None, None)

            mask_gt2 = (L2_f == c) & M_GT_f
            f_g2, s_g2 = (z2_flat[mask_gt2], avg_conf_flat[mask_gt2] + 1.0) if mask_gt2.any() else (None, None)

            feats_list = [f for f in [f_p1, f_p2, f_g1, f_g2] if f is not None]
            scores_list = [s for s in [s_p, s_p, s_g1, s_g2] if s is not None]

            if len(feats_list) == 0:
                continue

            all_feats = torch.cat(feats_list, dim=0)
            all_scores = torch.cat(scores_list, dim=0)

            k1 = min(self.K1, all_scores.size(0))
            if k1 <= 0: continue
            
            _, top_indices = torch.topk(all_scores, k1, largest=True)
            top_feats = all_feats[top_indices]

            # 类别均值作为 Anchor，保留梯度流
            anchors[c] = top_feats.mean(dim=0)

            k2 = min(self.K2, k1)
            if k2 > 0:
                mem_feats = top_feats[:k2]
                for i in range(k2):
                    mem_candidates[c].append(mem_feats[i]) 

        return anchors, mem_candidates

    def forward(self, feat1, feat2, logits1, logits2, L_T1, L_T2, current_epoch):
        self._init_memory(feat1.device)
        
        if current_epoch < self.warmup_epochs:
            return torch.tensor(0.0, device=feat1.device), {'cl_loss': 0.0, 'n_cls': 0}

        # 修复 Bug 1: Z1, Z2 在此处计算，并直接复用于入库，保证权重一致
        z1 = self.proj_head(feat1)
        z2 = self.proj_head(feat2)

        anchors, batch_candidates = self._collect_anchors_and_candidates(z1, z2, logits1, logits2, L_T1, L_T2)

        loss_sum = torch.tensor(0.0, device=feat1.device)
        n_cls = 0
        memory_push_dict = {c: [] for c in range(1, self.num_classes)}

        for c, anchor in anchors.items():
            P_hist, N_hist = self.memory.get_pos_neg_for_class(c)
            
            if len(batch_candidates[c]) > 0:
                P_batch = torch.stack(batch_candidates[c], dim=0)
                memory_push_dict[c] = [p.detach() for p in batch_candidates[c]]
            else:
                P_batch = None

            if P_batch is not None and P_hist is not None:
                P_all = torch.cat([P_batch, P_hist], dim=0)
            elif P_batch is not None:
                P_all = P_batch
            elif P_hist is not None:
                P_all = P_hist
            else:
                continue 
                
            N_all = N_hist 

            anchor_vec = F.normalize(anchor.unsqueeze(0), p=2, dim=1)
            P_norm = F.normalize(P_all, p=2, dim=1)
            sim_pos = torch.mm(anchor_vec, P_norm.t()) / (self.tau_sim + 1e-12)

            if N_all is not None:
                N_norm = F.normalize(N_all, p=2, dim=1)
                sim_neg = torch.mm(anchor_vec, N_norm.t()) / (self.tau_sim + 1e-12)
                sim_all = torch.cat([sim_pos, sim_neg], dim=1)
            else:
                sim_all = sim_pos

            lse_pos = torch.logsumexp(sim_pos, dim=1)
            lse_all = torch.logsumexp(sim_all, dim=1)
            log_prob = -(lse_pos - lse_all)
            
            loss_sum = loss_sum + log_prob.squeeze()
            n_cls += 1

        avg_loss = loss_sum / (n_cls + 1e-8) if n_cls > 0 else torch.tensor(0.0, device=feat1.device)
        cl_loss = self.alpha * avg_loss

        # 必须使用本次 forward 产生的纯正特征入库
        with torch.no_grad():
            self.memory.push_batch(memory_push_dict)

        return cl_loss, {'cl_loss': avg_loss.item(), 'n_cls': n_cls}