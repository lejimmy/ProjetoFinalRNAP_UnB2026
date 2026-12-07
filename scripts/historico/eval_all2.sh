#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/eval_log2.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  echo "    -> código $?" | tee -a $LOG
  cp $LOG "$SAVE/eval_log2.txt" 2>/dev/null
}

NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH

cat > /content/patch_paths.py <<'EOF'
import os, pickle, shutil
p = '/content/nuscenes/mmdet3d_cmt/nuscenes_infos_val.pkl'
mp = '/content/nuscenes/async_supplement/lidar_sample_sweeps_map_w_extrin_ego_sample_ref_coord.pkl'
OLD, NEW = '/data/datasets/nuScenes/', './data/nuscenes/'
d = pickle.load(open(p, 'rb'))
def fix(s):
    return NEW + s[len(OLD):] if isinstance(s, str) and s.startswith(OLD) else s
for i in d['infos']:
    i['lidar_path'] = fix(i['lidar_path'])
    for c in i['cams'].values():
        c['data_path'] = fix(c['data_path'])
    for s in i['sweeps']:
        s['data_path'] = fix(s['data_path'])
pickle.dump(d, open(p, 'wb'))
print('metadata:', d['metadata'], '| amostras:', len(d['infos']))
print('exemplo lidar_path:', d['infos'][0]['lidar_path'])

m = pickle.load(open(mp, 'rb'))
miss = [i['lidar_path'] for i in d['infos'] if i['lidar_path'] not in m]
print('chaves ausentes no mapa:', len(miss), miss[:2])
f_lidar = sum(not os.path.exists(i['lidar_path']) for i in d['infos'])
f_cam = sum(not os.path.exists(c['data_path']) for i in d['infos'] for c in i['cams'].values())
f_sw = sum(not os.path.exists(s['data_path']) for i in d['infos'] for s in i['sweeps'])
f_hist = sum(not os.path.exists(e['lidar_path']) for i in d['infos'] for e in m.get(i['lidar_path'], []))
print('arquivos ausentes (relativos a', os.getcwd(), ') -> lidar:', f_lidar, '| cam:', f_cam, '| sweeps:', f_sw, '| historico:', f_hist)
shutil.copy(p, '/content/drive/MyDrive/RNAP_proj/nuscenes_infos_val_mini.pkl')
EOF

step "corrigir caminhos do info file" "$PY /content/patch_paths.py"

for D in 5 10 0; do
  step "avaliacao lidar_$D" "cd $REPO && PYTHONPATH=$REPO timeout 2400 $PY tools/test.py projects/CMT/configs/inference/cmt_asyncbev_lidar_$D.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=2 --work-dir outputs/eval/lidar_${D}_mini"
done

step "metricas" "for f in \$(find $REPO/outputs -name 'metrics_summary_*.json'); do echo \$f; head -c 700 \$f; echo; done"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs $SAVE/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
