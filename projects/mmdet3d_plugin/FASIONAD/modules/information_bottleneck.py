"""Information bottleneck between instance tokens and the planning state."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dims, hidden_dims, out_dims):
    """3-layer MLP with LeakyReLU, as described in the paper's appendix."""
    return nn.Sequential(
        nn.Linear(in_dims, hidden_dims), nn.LeakyReLU(),
        nn.Linear(hidden_dims, hidden_dims), nn.LeakyReLU(),
        nn.Linear(hidden_dims, out_dims))


class InformationBottleneck(nn.Module):
    """Compress instance tokens into ``z`` and align it with the VLM output.

    ``z`` is trained to predict the binary planning state given by the VLM,
    while a KL term keeps it close to a standard normal prior. ``z`` is then
    projected back and added to the tokens. The projection starts at zero, so
    an untrained bottleneck leaves the fast system unchanged.
    """

    def __init__(self,
                 embed_dims,
                 out_dims,
                 num_states=9,
                 latent_dims=64,
                 hidden_dims=512):
        super().__init__()
        self.encoder = _mlp(embed_dims, hidden_dims, latent_dims * 2)
        self.decoder = _mlp(latent_dims, hidden_dims, num_states)
        self.to_tokens = nn.Linear(latent_dims, out_dims)
        nn.init.zeros_(self.to_tokens.weight)
        nn.init.zeros_(self.to_tokens.bias)

    def forward(self, tokens):
        """
        Args:
            tokens (Tensor): [B, N, C]
        Returns:
            dict: ``update`` [B, 1, out_dims], ``logits`` [B, S], ``mu`` and
                ``log_var`` [B, Z]
        """
        mu, log_var = self.encoder(tokens.mean(dim=1)).chunk(2, dim=-1)
        log_var = log_var.clamp(-10, 10)
        z = mu
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        return dict(
            update=self.to_tokens(z).unsqueeze(1),
            logits=self.decoder(z),
            mu=mu,
            log_var=log_var)

    @staticmethod
    def loss(outputs, planning_state, valid):
        """
        Args:
            outputs (dict): result of :meth:`forward`
            planning_state (Tensor): [B, S] binary targets
            valid (Tensor): [B] whether a sample has a VLM annotation
        Returns:
            tuple[Tensor, Tensor]: planning-state loss and KL loss
        """
        valid = valid.to(outputs['logits'].dtype)
        num_valid = valid.sum().clamp(min=1)
        state = F.binary_cross_entropy_with_logits(
            outputs['logits'], planning_state.to(valid.dtype),
            reduction='none').mean(dim=-1)
        mu, log_var = outputs['mu'], outputs['log_var']
        kl = -0.5 * (1 + log_var - mu**2 - log_var.exp()).sum(dim=-1)
        return (state * valid).sum() / num_valid, \
            (kl * valid).sum() / num_valid
