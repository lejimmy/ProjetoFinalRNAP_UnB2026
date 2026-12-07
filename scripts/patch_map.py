import os, pickle, shutil
MAP  = '/content/nuscenes/async_supplement/lidar_sample_sweeps_map_w_extrin_ego_sample_ref_coord.pkl'
FULL = '/content/lidar_map_full.pkl'
INFO = '/content/nuscenes/mmdet3d_cmt/nuscenes_infos_val.pkl'
print('tamanho do mapa (MB):', os.path.getsize(MAP) // 2**20)
m = pickle.load(open(MAP, 'rb'))
if len(m) > 1000:
    keys = [i['lidar_path'] for i in pickle.load(open(INFO, 'rb'))['infos']]
    red = {k: m[k] for k in keys}
    shutil.move(MAP, FULL)
    pickle.dump(red, open(MAP, 'wb'))
    print('mapa reduzido:', len(red), 'chaves,', os.path.getsize(MAP) // 2**20, 'MB')
else:
    print('mapa já reduzido:', len(m), 'chaves')
