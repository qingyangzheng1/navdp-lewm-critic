"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        factor_interface=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        # OPF: Optional Orthogonal Factor Analysis Basis (JEPA-Anything style). Saved as a submodule,
        # Save together with ckpt; during inference, it can be used to read the decoupled factors from the latent state.
        self.factor_interface = factor_interface

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        # 1. Extract the high-dimensional observation space O (o_t)
        pixels = info['pixels'].float()
        b = pixels.size(0)
        
        # Flatten the Batch and Time dimensions, since the visual encoder independently processes the mapping of a single image.
        pixels = rearrange(pixels, "b t ... -> (b t) ...") 
        
        # 2. Core Mapping 1: ViT Backbone Network
        # This is equivalent to extracting basis vectors in the pixel space and outputting feature maps.
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        
        # 3. Extract global geometric semantics
        # In ViT, index 0 is typically the [CLS] token.
        # Physical Intuition: This is akin to integrating the entire two-dimensional image field into a zero-dimensional centroid vector.
        pixels_emb = output.last_hidden_state[:, 0]  
        
        # 4. Core Mapping 2: Manifold Projection Operator (Projector)
        # Project features onto the compact latent space Z that we actually use for dynamics prediction.
        # The resulting emb is our z_t.
        emb = self.projector(pixels_emb)
        
        # Restore Batch and Time dimensions.
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        # 5. Additional Term: Action a_t must also be mapped into the same latent space to facilitate subsequent vector addition or concatenation.
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """

        """
        Inputs:
        emb: (B, T, D) -> sequence of historical observation latent variables [z_{t-T+1}, ..., z_t]
        act_emb: (B, T, A_emb) -> sequence of historical actions [a_{t-T+1}, ..., a_t]
        """
        
        # 1. Core Operator P_phi: Autoregressive Transformer Prediction
        # In the latent space, combine the past T steps of trajectory and action to infer future geometric manifold evolution.
        # The returned preds contain the prediction for the next step, \hat{z}.
        preds = self.predictor(emb, act_emb)
        
        # 2. Spatial Alignment and Denoising (Prediction Projector)
        # Flatten the Batch and Time dimensions and pass them into an MLP projector.
        # The mathematical meaning of this step is: to ensure that the predicted vector lies in the same metric space as the true target encoder E_{\bar{\theta}}(o_{t+1}).
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        
        # 3. Restore the tensor shape and return.
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        
        # At this point, preds is \hat{z}_{t+1} (or a set of multi-step predictions).
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """
        
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B, S, T-1, dim), where S is the number of candidate trajectories.
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        # Take the prediction result from the last step, \hat{z}_{t+T}, and compute the MSE (square of Euclidean distance) with the target state z_{goal}.
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # Sum over feature dimensions for (B, S), retaining the value for each candidate trajectory S.

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]

        # 1. Trajectory Rollout
        # Given multiple sets of candidate actions action_candidates, predict the hidden states of multiple future trajectories autoregressively.
        info_dict = self.rollout(info_dict, action_candidates)

        # 2. Cost Computation
        cost = self.criterion(info_dict)
        
        return cost
