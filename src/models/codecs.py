"""
Frozen audio codecs the pitch adapter can work in, behind one interface.

    codec = load_codec('dac' | 'same-l' | 'same-s', device)
    z     = codec.encode(audio)      # audio [B, 1, N] mono 44.1 kHz  ->  [B, latent_dim, T]
    audio = codec.decode(z)          # [B, latent_dim, T]  ->  [B, 1, T * hop] mono

Attributes: name, sample_rate, hop (audio samples per latent frame), latent_dim.
Both are nn.Modules with every parameter frozen; gradients still flow through
decode() (the STFT loss needs that).

    dac      Descript Audio Codec 44 kHz: 1024-d at 86 Hz (hop 512), RVQ-9 quantised.
    same-l   Stability SAME-L: 256-d at 10.8 Hz (hop 4096), stereo, continuous.
             Mono input is fed to both channels and the output averaged back.
             Needs the stable-audio-3 package (torch 2.7). ~850 M params, GPU only.
    same-s   the small SAME (110 M params); worse, but runs anywhere.

SAME's decoder adds latent noise of 1e-3 x std in eval mode, so two decodes of
the same latent differ by ~0.25 % (inaudible).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DACCodec(nn.Module):
    name, sample_rate, hop, latent_dim = 'dac', 44100, 512, 1024

    def __init__(self, dac_model):
        super().__init__()
        self.model = dac_model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, audio):
        audio = F.pad(audio, (0, (-audio.shape[-1]) % self.hop))
        z, *_ = self.model.encode(audio)
        return z

    def decode(self, z):
        return self.model.decode(z)


class SAMECodec(nn.Module):
    sample_rate, hop, latent_dim = 44100, 4096, 256

    def __init__(self, variant='same-l', device=None):
        super().__init__()
        from stable_audio_3 import AutoencoderModel
        self.name = variant
        ae = AutoencoderModel.from_pretrained(variant, device=device).autoencoder
        ae = ae.float().eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        # the final patch reshape runs under no_grad unless this is set, which
        # would cut the STFT loss's gradient off at the decoder output
        if getattr(ae, 'pretransform', None) is not None:
            ae.pretransform.enable_grad = True
        self.ae = ae

    def train(self, mode=True):     # the codec stays in eval mode (decode noise 1e-3, not 5e-2)
        return super().train(False)

    def encode(self, audio):
        audio = F.pad(audio, (0, (-audio.shape[-1]) % self.hop))
        if audio.shape[1] == 1:
            audio = audio.expand(-1, 2, -1)
        return self.ae.encode(audio.float())

    def decode(self, z):
        return self.ae.decode(z).mean(dim=1, keepdim=True)


def load_codec(name='dac', device='cpu', dac_model_type='44khz'):
    name = (name or 'dac').lower()
    if name == 'dac':
        from .conditioned_dac import load_pretrained_dac
        return DACCodec(load_pretrained_dac(model_type=dac_model_type, device=device)).to(device)
    if name in ('same-l', 'same-s'):
        return SAMECodec(name, device=device).to(device)
    raise ValueError(f'unknown codec {name!r} (dac, same-l, same-s)')


def codec_name(config):
    """Codec named by a training config / checkpoint config (old ones: DAC)."""
    return (config.get('model', {}).get('codec') or 'dac').lower()
