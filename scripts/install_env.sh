#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/install_log.txt
CONS=$REPO/requirements/model-constraints.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  RC=$?
  echo "    -> código $RC" | tee -a $LOG
  cp $LOG "$SAVE/install_log.txt" 2>/dev/null
  return $RC
}

# CHANGELOG (acrescente uma linha a cada mudança):
# v1 06/12: torch 1.11+cu113, mmcv 1.6.0, spconv 2.1.21 + cumm 0.2.9, flash-attn do wheel do repo, mmdet3d rc5

if $PY -c "import torch, mmcv, mmdet3d, spconv.pytorch, flash_attn" >/dev/null 2>&1; then
  echo "ambiente já instalado, pulando a instalação" | tee -a $LOG
else
  [ -d $ENV ] || step "criar ambiente" "mamba create -y -n asyncbev python=3.8"
  step "gcc-10 e ninja" "apt-get install -y gcc-10 g++-10 ninja-build"
  export CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10 CUDAHOSTCXX=/usr/bin/g++-10
  step "torch 1.11 cu113" "$PY -m pip install -c $CONS torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html"
  step "mmcv-full 1.6.0" "$PY -m pip install -c $CONS mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html"
  step "mmdet e mmseg" "$PY -m pip install -c $CONS mmdet==2.24.0 mmsegmentation==0.29.1"
  step "spconv" "$PY -m pip install -c $CONS spconv-cu113==2.1.21"
  step "pacotes gerais" "$PY -m pip install -c $CONS packaging ninja einops prettytable tensorboard wandb nuscenes-devkit pyquaternion"
  step "nvcc 11.x (conda)" "if nvcc --version | grep -q 'release 11'; then echo ja_tem; else mamba install -y -n asyncbev -c conda-forge cudatoolkit-dev=11.3.1; fi"
  NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
  if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
  export PATH=$CUDA_HOME/bin:$PATH FORCE_CUDA=1
  export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
  step "flash-attn (wheel do repo)" "$PY -m pip install --no-deps wheels/flash_attn-0.2.2+cu113torch1.11.0-cp38-cp38-linux_x86_64.whl"
  step "clone mmdet3d" "[ -d mmdetection3d ] || git clone --branch v1.0.0rc5 --depth 1 https://github.com/open-mmlab/mmdetection3d.git mmdetection3d"
  step "mmdet3d (compila)" "$PY -m pip install -c $CONS -v -e ./mmdetection3d"
  step "cumm 0.2.9 (corrige o spconv)" "$PY -m pip install --no-deps cumm-cu113==0.2.9"
  step "verificar imports" "$PY -c 'import torch, mmcv, mmdet3d, spconv.pytorch, flash_attn; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__, mmdet3d.__version__)'"
fi

cat > /content/prep_map.py <<'EOF'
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
EOF
step "reduzir o mapa e verificar os dados" "$PY /content/prep_map.py"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
