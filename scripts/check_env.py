# CHANGELOG: v1 06/12 criação
import os, hashlib
os.chdir('/content/AsyncBEV')
NUS = '/content/nuscenes'
falhas = []
def check(nome, ok, detalhe=''):
    print('OK   ' if ok else 'FALHA', nome, detalhe)
    if not ok: falhas.append(nome)

try:
    import torch, mmcv, mmdet3d, spconv.pytorch, flash_attn
    check('imports', True, f'torch {torch.__version__} | mmcv {mmcv.__version__} | mmdet3d {mmdet3d.__version__}')
    check('GPU CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
except Exception as e:
    check('imports', False, repr(e))

import pickle
d = pickle.load(open(f'{NUS}/mmdet3d_cmt/nuscenes_infos_val.pkl', 'rb'))
infos = d['infos']
m = pickle.load(open(f'{NUS}/async_supplement/lidar_sample_sweeps_map_w_extrin_ego_sample_ref_coord.pkl', 'rb'))
check("info file: metadata.version = v1.0-mini", d['metadata'].get('version') == 'v1.0-mini', str(d['metadata']))
check('info file: 81 amostras', len(infos) == 81, str(len(infos)))
check('mapa: 81 chaves', len(m) == 81, str(len(m)))
check('caminhos relativos (./data/nuscenes/)', all(i['lidar_path'].startswith('./data/nuscenes/') for i in infos), infos[0]['lidar_path'])
check('amostras presentes no mapa', all(i['lidar_path'] in m for i in infos))
ausentes = (sum(not os.path.exists(i['lidar_path']) for i in infos)
          + sum(not os.path.exists(c['data_path']) for i in infos for c in i['cams'].values())
          + sum(not os.path.exists(s['data_path']) for i in infos for s in i['sweeps'])
          + sum(not os.path.exists(e['lidar_path']) for i in infos for e in m.get(i['lidar_path'], [])))
check('arquivos de sensores', ausentes == 0, f'{ausentes} ausentes')
flow = f'{NUS}/async_supplement/async_lidar_flow'
sem = sum(not os.path.isdir(f"{flow}/{i['token']}") for i in infos)
check('pastas de fluxo (1 por amostra)', sem == 0, f'{sem} sem fluxo')

ck = 'checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth'
ok = os.path.exists(ck) and os.path.getsize(ck) == 440052953
check('checkpoint: tamanho (440052953 bytes)', ok)
if ok:
    h = hashlib.sha256()
    with open(ck, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    check('checkpoint: SHA-256', h.hexdigest() == '324986141a3628c5c7c38209da186dd9dbed49847a29d2c043bf145e2d142bfd')

print('\nTUDO OK' if not falhas else f'\nFALHAS ({len(falhas)}): ' + '; '.join(falhas))
