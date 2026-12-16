"""x0/epsilon DiffRec, following paper equations 3, 8, 10-14 and author's code.

Differences from author code: registered checkpoint/device buffers, input
validation, explicit zero-noise branch, and safe all-zero importance history.
The author implementation fixes beta[0]=1e-5 and omits the common 1/2 in
SNR weights; those conventions are retained here.
"""
import torch
from torch import nn


class Diffusion(nn.Module):
    def __init__(self, steps=10, scale=.01, low=.0005, high=.005, mean_type='x0'):
        super().__init__()
        if steps < 2 or not 0 <= scale <= 1 or not 0 < low < high < 1:
            raise ValueError('Require steps>=2, scale in [0,1], 0<low<high<1')
        self.steps, self.scale = steps, scale
        if mean_type not in ('x0','eps') or (mean_type == 'eps' and scale == 0):
            raise ValueError('mean_type must be x0 or eps; eps requires nonzero noise')
        self.mean_type = mean_type
        variance = scale * torch.linspace(low, high, steps, dtype=torch.float64)
        alpha_bar = 1 - variance
        beta = torch.cat([1-alpha_bar[:1], 1-alpha_bar[1:]/alpha_bar[:-1]])
        if scale:
            beta[0] = 1e-5
        alpha = torch.cumprod(1-beta, dim=0)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha[:-1]])
        self.register_buffer('alpha', alpha)
        if scale:
            self.register_buffer('coef_x0', beta * prev.sqrt() / (1-alpha))
            self.register_buffer('coef_xt', (1-prev)*(1-beta).sqrt() / (1-alpha))
            snr = alpha / (1-alpha)
            self.register_buffer('weight', torch.cat([torch.ones(1), snr[:-1]-snr[1:]]))
            denominator = (1-prev).square()*(1-beta)
            denominator[0] = 1  # first step uses reconstruction likelihood instead
            eps_weight = (1-alpha)/denominator
            eps_weight[0] = 1
            self.register_buffer('eps_weight',eps_weight,persistent=False)
        else:
            self.register_buffer('weight', torch.ones(steps))
        self.register_buffer('history', torch.zeros(steps, 10, dtype=torch.float64))
        self.register_buffer('counts', torch.zeros(steps, dtype=torch.long))

    def q_sample(self, x, t, noise=None):
        noise = torch.randn_like(x) if noise is None else noise
        a = self.alpha[t].unsqueeze(1)
        return a.sqrt().float()*x + (1-a).sqrt().float()*noise

    def timestep_probabilities(self, sampling='importance'):
        if sampling not in ('importance', 'uniform'):
            raise ValueError('sampling must be importance or uniform')
        probabilities = torch.full((self.steps,), 1/self.steps, device=self.alpha.device)
        if sampling == 'importance' and (self.counts == 10).all():
            rms = self.history.square().mean(1).sqrt()
            if rms.sum() > 0:
                probabilities = .999*rms/rms.sum() + .001/self.steps
        return probabilities

    def training_loss(self, network, x, sampling='importance', reweight=True):
        probabilities = self.timestep_probabilities(sampling)
        t = torch.multinomial(probabilities, len(x), replacement=True)
        noise = torch.randn_like(x) if self.scale else torch.zeros_like(x)
        noisy = self.q_sample(x, t,noise) if self.scale else x
        prediction = network(noisy,t)
        target = x if self.mean_type == 'x0' else noise
        loss = (prediction-target).square().mean(1)
        if reweight:
            if self.mean_type == 'eps':
                recovered = self.x0_from_eps(noisy,t,prediction)
                likelihood = ((x-recovered).square()/2).mean(1)
                loss = torch.where(t==0,likelihood,loss)*self.eps_weight[t]
            else:
                loss = loss * self.weight[t]
        with torch.no_grad():
            for step, value in zip(t.tolist(), loss.detach()):
                count = int(self.counts[step])
                if count == 10:
                    self.history[step, :-1] = self.history[step, 1:].clone()
                    self.history[step, -1] = value
                else:
                    self.history[step, count] = value
                    self.counts[step] += 1
        return (loss / (probabilities[t]*self.steps)).mean()

    def x0_from_eps(self, x, t, eps):
        a = self.alpha[t].unsqueeze(1)
        return a.rsqrt().float()*x - (1/a-1).sqrt().float()*eps

    def predict(self, network, x, sampling_steps=0):
        if not 0 <= sampling_steps <= self.steps:
            raise ValueError('sampling_steps must lie between 0 and steps')
        if sampling_steps and self.scale:
            x = self.q_sample(x, torch.full((len(x),), sampling_steps-1, device=x.device))
        for i in reversed(range(self.steps)):
            t = torch.full((len(x),), i, device=x.device, dtype=torch.long)
            predicted_x0 = network(x, t)
            if self.mean_type == 'eps':
                predicted_x0 = self.x0_from_eps(x,t,predicted_x0)
            x = self.coef_x0[i].float()*predicted_x0 + self.coef_xt[i].float()*x if self.scale else predicted_x0
        return x
