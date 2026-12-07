#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/fp16_log.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  RC=$?
  echo "    -> código $RC" | tee -a $LOG
  cp $LOG "$SAVE/fp16_log.txt" 2>/dev/null
  return $RC
}

NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH

cat > /content/make_test_fp16.py <<'PYEOF1'
src = open('/content/AsyncBEV/tools/test.py').read()
a_old = """    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
"""
a_new = """    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
        for _n in [x for x in os.environ.get('FP16_FLAG_OFF', '').split(',') if x]:
            getattr(model, _n).fp16_enabled = False
"""
b_old = """        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
"""
b_new = """        import time as _time
        import numpy as _np
        _t = []
        def _pre(m, i):
            torch.cuda.synchronize(); m._t0 = _time.perf_counter()
        def _post(m, i, o):
            torch.cuda.synchronize(); _t.append(_time.perf_counter() - m._t0)
        model.module.register_forward_pre_hook(_pre)
        model.module.register_forward_hook(_post)
        torch.cuda.reset_peak_memory_stats()
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
        _a = _np.array(_t[5:]) * 1000.0
        mmcv.dump(dict(n=int(len(_a)), mean_ms=float(_a.mean()), median_ms=float(_np.median(_a)),
                       p95_ms=float(_np.percentile(_a, 95)),
                       peak_mem_mb=float(torch.cuda.max_memory_allocated() / 2**20)),
                  str(work_dir / 'latency.json'))
"""
assert a_old in src and b_old in src, 'trechos nao encontrados em test.py'
open('/content/AsyncBEV/tools/test_fp16.py', 'w').write(src.replace(a_old, a_new).replace(b_old, b_new))
print('test_fp16.py criado')
PYEOF1

step "criar test_fp16.py" "$PY /content/make_test_fp16.py"

for MODE in fp32 fp16A fp16B; do
  case $MODE in
    fp32)  EXTRA=""; FLAGOFF="";;
    fp16A) EXTRA="fp16.loss_scale=512."; FLAGOFF="";;
    fp16B) EXTRA="fp16.loss_scale=512."; FLAGOFF="pts_voxel_encoder,pts_middle_encoder,pts_bbox_head";;
  esac
  for D in 10 0 5; do
    if ! step "$MODE lidar_$D" "cd $REPO && FP16_FLAG_OFF=$FLAGOFF PYTHONPATH=$REPO timeout 2400 $PY tools/test_fp16.py projects/CMT/configs/inference/cmt_asyncbev_lidar_$D.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=0 $EXTRA --work-dir outputs/eval_fp/${MODE}_$D"; then
      echo "    (modo $MODE interrompido)" | tee -a $LOG
      break
    fi
  done
done

cat > /content/resumo.py <<'PYEOF2'
import json, os, csv
base = '/content/AsyncBEV/outputs/eval_fp'
rows = [['modo', 'offset', 'NDS_all', 'mAP_all', 'NDS_static', 'NDS_dynamic', 'lat_media_ms', 'lat_mediana_ms', 'lat_p95_ms', 'pico_mem_MB']]
for mode in ['fp32', 'fp16A', 'fp16B']:
    for tag, off in [('0', '0 s'), ('5', '0,25 s'), ('10', '0,5 s')]:
        d = f'{base}/{mode}_{tag}'
        try:
            m = {s: json.load(open(f'{d}/results/pts_bbox/metrics_summary_{s}.json')) for s in ['all', 'static', 'dynamic']}
            l = json.load(open(f'{d}/latency.json'))
        except Exception:
            continue
        rows.append([mode, off, m['all']['nd_score'], m['all']['mean_ap'], m['static']['nd_score'],
                     m['dynamic']['nd_score'], l['mean_ms'], l['median_ms'], l['p95_ms'], l['peak_mem_mb']])
for r in rows:
    print(' | '.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in r))
os.makedirs('/content/drive/MyDrive/RNAP_proj/outputs', exist_ok=True)
csv.writer(open('/content/drive/MyDrive/RNAP_proj/outputs/resultados_fp16_mini.csv', 'w', newline='')).writerows(rows)
PYEOF2

step "resumo" "$PY /content/resumo.py"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs $SAVE/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
