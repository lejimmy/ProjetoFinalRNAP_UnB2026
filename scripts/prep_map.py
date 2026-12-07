import os, pickle
NUS = '/content/nuscenes'
MAP = f'{NUS}/async_supplement/lidar_sample_sweeps_map_w_extrin_ego_sample_ref_coord.pkl'
RED = '/content/drive/MyDrive/RNAP_proj/lidar_map_mini81.pkl'
d = pickle.load(open(f'{NUS}/mmdet3d_cmt/nuscenes_infos_val.pkl', 'rb'))
infos = d['infos']
m = pickle.load(open(MAP, 'rb'))
if len(m) > 1000:
    m = {i['lidar_path']: m[i['lidar_path']] for i in infos}
    pickle.dump(m, open(RED, 'wb')); pickle.dump(m, open(MAP, 'wb'))
    print('mapa reduzido e salvo no Drive')
print('metadata:', d['metadata'], '| amostras:', len(infos), '| chaves do mapa:', len(m))
print('exemplo:', infos[0]['lidar_path'], '| existe:', os.path.exists(os.path.join('/content/AsyncBEV', infos[0]['lidar_path'])))
print('pastas de fluxo:', len(os.listdir(f'{NUS}/async_supplement/async_lidar_flow')))
