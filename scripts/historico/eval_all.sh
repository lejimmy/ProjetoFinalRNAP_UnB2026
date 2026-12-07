#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/eval_log.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  echo "    -> código $?" | tee -a $LOG
  cp $LOG "$SAVE/eval_log.txt" 2>/dev/null
}

NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH

cat > /content/patch_meta.py <<'EOF'
import pickle, shutil
p = '/content/nuscenes/mmdet3d_cmt/nuscenes_infos_val.pkl'
d = pickle.load(open(p, 'rb'))
print('metadata antes:', d.get('metadata'))
d['metadata']['version'] = 'v1.0-mini'
pickle.dump(d, open(p, 'wb'))
print('metadata depois:', d['metadata'], '| amostras:', len(d['infos']))
shutil.copy(p, '/content/drive/MyDrive/RNAP_proj/nuscenes_infos_val_mini.pkl')
EOF

step "onde 'version' aparece no codigo" "grep -n 'version' projects/CMT/mmdet3d_plugin/datasets/custom_nuscenes_dataset.py mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py | head -50"
step "corrigir metadata.version" "$PY /content/patch_meta.py"

for D in 5 10 0; do
  step "avaliacao lidar_$D" "cd $REPO && PYTHONPATH=$REPO timeout 2400 $PY tools/test.py projects/CMT/configs/inference/cmt_asyncbev_lidar_$D.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=2 --work-dir outputs/eval/lidar_${D}_mini"
done

step "metricas" "for f in \$(find $REPO/outputs -name 'metrics_summary_*.json'); do echo \$f; head -c 700 \$f; echo; done"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs $SAVE/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
