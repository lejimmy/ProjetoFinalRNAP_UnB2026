import pickle, shutil
p = '/content/nuscenes/mmdet3d_cmt/nuscenes_infos_val.pkl'
d = pickle.load(open(p, 'rb'))
print('metadata antes:', d.get('metadata'))
d['metadata']['version'] = 'v1.0-mini'
pickle.dump(d, open(p, 'wb'))
print('metadata depois:', d['metadata'], '| amostras:', len(d['infos']))
shutil.copy(p, '/content/drive/MyDrive/RNAP_proj/nuscenes_infos_val_mini.pkl')
