#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/eval_log3.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  RC=$?
  echo "    -> código $RC" | tee -a $LOG
  cp $LOG "$SAVE/eval_log3.txt" 2>/dev/null
  return $RC
}

NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH

cat > /content/patch_map.py <<'EOF'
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
EOF

step "memoria do sistema" "free -h; nproc"
step "reduzir o mapa" "$PY /content/patch_map.py"

run () {
  step "avaliacao lidar_$1" "cd $REPO && PYTHONPATH=$REPO timeout 2400 $PY tools/test.py projects/CMT/configs/inference/cmt_asyncbev_lidar_$1.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=0 --work-dir outputs/eval/lidar_$1_mini"
}

if run 5; then
  run 10
  run 0
fi

step "metricas" "for f in \$(find $REPO/outputs -name 'metrics_summary_*.json'); do echo \$f; head -c 700 \$f; echo; done"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs $SAVE/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
