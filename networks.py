"""The nine classifiers of the letter, one file each in nets/.

Input: power-normalised I/Q frames [B, 2, 128]. Output: 11 RadioML2016.10a logits.
These are our implementations from the papers; ASSUMPTION marks a detail the paper leaves open.
No trained weights are included.

  cnn2      O'Shea, Corgan and Clancy, 2016
  resnet    O'Shea, Roy and Clancy, 2018
  lstm      Rajendran et al., 2018
  feat      FEA-T, Chen et al., 2023
  adamr     AD-AMR Net, Zhu et al., 2024
  ffrcnet   FFRCNet, Ma et al., 2026
  gtmhtcm   GTM-HTCM, Zeng et al., 2026
  kef       KEF-Transformer, Shin and Kam, 2026
  dstcn     DSTCN-MHA, Zahid et al., 2026
"""
from nets.cnn2 import CNN2
from nets.resnet import ResNetOShea
from nets.lstm import LSTMAP
from nets.feat import FEAT
from nets.adamr import ADAMR
from nets.ffrcnet import FFRCNet
from nets.gtmhtcm import GTMHTCM
from nets.kef import KEF
from nets.dstcn import DSTCN

__all__ = ['CNN2', 'ResNetOShea', 'LSTMAP', 'FEAT', 'ADAMR', 'FFRCNet', 'GTMHTCM', 'KEF', 'DSTCN', 'NETWORKS', 'make']

NETWORKS = {'cnn2': CNN2, 'resnet': ResNetOShea, 'lstm': LSTMAP, 'feat': FEAT, 'adamr': ADAMR,
            'ffrcnet': FFRCNet, 'gtmhtcm': GTMHTCM, 'kef': KEF, 'dstcn': DSTCN}


def make(name):
    """New, untrained network with the settings of the letter."""
    return NETWORKS[name]()

