import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['Actor', 'Critic']

class Actor(nn.Module):
    """SAC Actor: Outputs Bernoulli logits for frame selection"""
    def __init__(self, in_dim=1024, hid_dim=256, num_layers=1, cell='gru'):
        super(Actor, self).__init__()
        
        if cell == 'lstm':
            self.rnn = nn.LSTM(in_dim, hid_dim, num_layers=num_layers, bidirectional=True, batch_first=True)
        else:
            self.rnn = nn.GRU(in_dim, hid_dim, num_layers=num_layers, bidirectional=True, batch_first=True)
            
        self.fc = nn.Linear(hid_dim * 2, 1)

    def forward(self, x):
        """
        Returns logits to allow for stable log-softmax/entropy calculations in SAC.
        """
        h, _ = self.rnn(x)
        logits = self.fc(h)
        return logits

    def get_action_probs(self, x):
        """Helper for evaluation/testing mode"""
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return torch.clamp(probs, 1e-8, 1.0 - 1e-8)


class Critic(nn.Module):
    """Twin Q-Network for SAC"""
    def __init__(self, in_dim=1024, hid_dim=256, num_layers=1, cell='gru'):
        super(Critic, self).__init__()
        
        # Backbone (Identical to Actor for feature processing)
        if cell == 'lstm':
            self.rnn = nn.LSTM(in_dim, hid_dim, num_layers=num_layers, bidirectional=True, batch_first=True)
        else:
            self.rnn = nn.GRU(in_dim, hid_dim, num_layers=num_layers, bidirectional=True, batch_first=True)

        # Twin Q-networks to handle overestimation bias
        self.q1_head = nn.Linear(hid_dim * 2, 1)
        self.q2_head = nn.Linear(hid_dim * 2, 1)

    def forward(self, x):
        """
        Returns two Q-values for the current state (all actions simultaneously)
        """
        h, _ = self.rnn(x)
        
        q1 = self.q1_head(h)
        q2 = self.q2_head(h)
        
        return q1, q2