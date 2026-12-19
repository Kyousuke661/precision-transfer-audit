"""Functional HybridLoopedTransformer for the frozen S3 architecture."""
import torch
import torch.nn.functional as F

SITES = ('none', 'qk_scores', 'softmax_weights', 'attn_agg_output',
         'mlp_output', 'irrelevant_channels_only')


class RoundTrip:
    def __init__(self, site):
        assert site in SITES
        self.site = site
        self.calls = self.total = 0
        self.maximum = self.changed = self.square = self.state = 0

    def __call__(self, name, x):
        control = self.site == 'irrelevant_channels_only'
        if name != ('attn_agg_output' if control else self.site):
            return x
        assert x.dtype == torch.float64
        src = x[..., 6:] if control else x
        dst = src.float().double()
        diff = dst - src
        self.calls += 1
        self.total += src.numel()
        self.changed = self.changed + diff.count_nonzero()
        self.square = self.square + diff.square().sum()
        self.maximum = torch.maximum(diff.abs().amax(), torch.as_tensor(
            self.maximum, device=x.device, dtype=x.dtype))
        if control:
            dst = torch.cat((x[..., :6], dst), -1)
            self.state = torch.maximum((dst[..., :6]-x[..., :6]).abs().amax(),
                                       torch.as_tensor(self.state, device=x.device, dtype=x.dtype))
        return dst

    def record(self):
        assert float(self.state) == 0
        return dict(site=self.site, calls=self.calls, elements=self.total,
                    changed=int(self.changed), fraction=int(self.changed)/self.total if self.total else None,
                    max_abs_diff=float(self.maximum), l2=float(self.square)**0.5,
                    protected_state_max_abs_diff=float(self.state) if self.site == SITES[-1] else None)


def forward(ids, weights, freq, intervention, sdpa=None, trace=None):
    x = F.embedding(ids, weights['W_E.weight'])
    batch, length, width = x.shape
    angles = torch.arange(length, device=x.device)[None, :, None] * freq[:, None, :]
    cos, sin = angles.cos(), angles.sin()
    mask = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)

    def rotate(t):
        a, b = t[..., ::2], t[..., 1::2]
        return torch.stack((a*cos-b*sin, a*sin+b*cos), -1).flatten(-2)

    for step in range(length-1):  # even L, two blocks per recurrent step
        prefix = 'blocks.%d.' % (step % 2)
        def linear(name, z):
            return F.linear(z, weights[prefix+name+'.weight'], weights.get(prefix+name+'.bias'))

        def heads(name):
            return linear(name, x).reshape(batch, length, 4, 16).transpose(1, 2)

        q, k, v = rotate(heads('q')), rotate(heads('k')), heads('v')
        if sdpa is None:
            scores = intervention('qk_scores', (q @ k.transpose(-2, -1)) / 4)
            a = torch.softmax(scores.masked_fill(mask, -torch.inf), -1, dtype=x.dtype)
            assert scores.dtype == a.dtype == v.dtype == x.dtype
            agg = intervention('softmax_weights', a) @ v
        else:
            agg = sdpa(q, k, v)
        assert agg.dtype == x.dtype
        flat = agg.transpose(1, 2).reshape(batch, length, width)
        h = x + linear('o', intervention('attn_agg_output', flat))
        x = h + intervention('mlp_output', linear('fc2', torch.relu(linear('fc1', h))))
        if trace is not None:
            trace.append(x)
    return F.linear(x, weights['head.weight'], weights['head.bias'])
