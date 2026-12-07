# CHANGELOG: v1 06/12 criação
import sys, os, gc, collections
sys.path.insert(0, '/content/AsyncBEV'); os.chdir('/content/AsyncBEV')
import torch
from mmcv import Config
from mmcv.runner import wrap_fp16_model, load_checkpoint
from mmdet.utils import compat_cfg
from mmdet3d.models import build_model
from tools._common import import_plugins

CFG = 'projects/CMT/configs/inference/cmt_asyncbev_lidar_10.py'
CK = 'checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth'
OFF = ['pts_voxel_encoder', 'pts_middle_encoder', 'pts_bbox_head']

def construir(modo):
    cfg = Config.fromfile(CFG)
    import_plugins(cfg, CFG)
    cfg = compat_cfg(cfg)
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if modo in ('fp16A', 'fp16B'):
        wrap_fp16_model(model)
        if modo == 'fp16B':
            for n in OFF:
                getattr(model, n).fp16_enabled = False
    load_checkpoint(model, CK, map_location='cpu')
    return model

for modo in ['padrao', 'fp16A', 'fp16B']:
    model = construir(modo)
    print('\n==', modo)
    for name, child in model.named_children():
        c = collections.Counter(str(p.dtype).replace('torch.', '') for p in child.parameters())
        flags = collections.Counter(bool(m.fp16_enabled) for m in child.modules() if hasattr(m, 'fp16_enabled'))
        print(f'{name:20s} pesos={dict(c)} | fp16_enabled(True/False)={dict(flags)}')
    del model; gc.collect()
