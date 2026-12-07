#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/fix_log.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  echo "    -> código $?" | tee -a $LOG
  cp $LOG "$SAVE/fix_log.txt" 2>/dev/null
}

NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH

step "versoes atuais" "$PY -m pip list 2>/dev/null | grep -i -E 'cumm|spconv|pccm|ccimport'"

for combo in "cumm-cu113==0.2.9" "cumm-cu113==0.2.9 pccm==0.3.4" "cumm-cu113==0.2.8 pccm==0.3.4"; do
  step "tentar: $combo" "$PY -m pip install --no-deps $combo"
  if $PY -c "import spconv.pytorch" >> $LOG 2>&1; then
    echo "spconv OK com: $combo" | tee -a $LOG
    break
  else
    echo "spconv ainda falha com: $combo" | tee -a $LOG
  fi
done

step "flash_attn interface" "$PY -c 'from flash_attn.flash_attn_interface import flash_attn_unpadded_kvpacked_func as f; print(f)'"
step "mmdet3d ops e .so" "find $REPO/mmdetection3d -name '*.so' | head -20; $PY -c 'import mmdet3d.ops; print(1)'"

step "avaliacao 0,25 s (mini val)" "cd $REPO && PYTHONPATH=$REPO timeout 2400 $PY tools/test.py projects/CMT/configs/inference/cmt_asyncbev_lidar_5.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=2 data.val.version=v1.0-mini data.test.version=v1.0-mini --work-dir outputs/eval/lidar_025_mini"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs $SAVE/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
