#!/bin/bash
ENV=/usr/local/envs/asyncbev
PY=$ENV/bin/python
REPO=/content/AsyncBEV
SAVE=/content/drive/MyDrive/RNAP_proj
LOG=/content/setup_log.txt
CONS=$REPO/requirements/model-constraints.txt
: > $LOG
cd $REPO

step () {
  echo "=== [$(date +%H:%M:%S)] $1" | tee -a $LOG
  bash -c "$2" >> $LOG 2>&1
  echo "    -> código $?" | tee -a $LOG
  cp $LOG "$SAVE/setup_log.txt" 2>/dev/null
}

step "info do sistema" "nvidia-smi; nvcc --version; gcc --version | head -1; cat $CONS; ls -la $REPO/wheels; $PY --version"
step "apt: gcc-10 e ninja" "apt-get install -y gcc-10 g++-10 ninja-build"
export CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10 CUDAHOSTCXX=/usr/bin/g++-10

step "torch 1.11 cu113" "$PY -m pip install -c $CONS torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html"
step "mmcv-full 1.6.0" "$PY -m pip install -c $CONS mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html"
step "mmdet e mmseg" "$PY -m pip install -c $CONS mmdet==2.24.0 mmsegmentation==0.29.1"
step "spconv" "$PY -m pip install -c $CONS spconv-cu113==2.1.21"
step "pacotes gerais" "$PY -m pip install -c $CONS packaging ninja einops prettytable tensorboard wandb nuscenes-devkit pyquaternion"

step "nvcc 11.x (conda)" "if nvcc --version | grep -q 'release 11'; then echo ja_tem; else mamba install -y -n asyncbev -c conda-forge cudatoolkit-dev=11.3.1; fi"
NVCC=$(find $ENV -name nvcc -type f 2>/dev/null | head -1)
if [ -n "$NVCC" ]; then export CUDA_HOME=$(dirname $(dirname $NVCC)); else export CUDA_HOME=/usr/local/cuda; fi
export PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST="7.5" FORCE_CUDA=1
step "nvcc em uso" "echo CUDA_HOME=$CUDA_HOME; $CUDA_HOME/bin/nvcc --version"

step "flash-attn (wheel do repo)" "ls -la wheels/*.whl; $PY -m pip install --no-deps wheels/flash_attn-0.2.2+cu113torch1.11.0-cp38-cp38-linux_x86_64.whl"
step "clone mmdet3d" "[ -d mmdetection3d ] || git clone --branch v1.0.0rc5 --depth 1 https://github.com/open-mmlab/mmdetection3d.git mmdetection3d"
step "mmdet3d (compila)" "$PY -m pip install -c $CONS -v -e ./mmdetection3d"

step "versoes" "$PY -c 'import torch,mmcv,mmdet,mmdet3d,numpy;print(torch.__version__,torch.cuda.is_available(),mmcv.__version__,mmdet.__version__,mmdet3d.__version__,numpy.__version__)'"
step "import flash_attn" "$PY -c 'import flash_attn;print(flash_attn.__file__)'"

step "avaliacao teste (0,25 s, mini val)" "cd $REPO && PYTHONPATH=$REPO timeout 2400 $PY tools/test.py projects/CMT/configs/inference/cmt_asyncbev_lidar_5.py checkpoints/AsyncBEV/cmt_asyncbev_lidar_epoch12.pth --gpu-id 0 --eval-dynamic --cfg-options data.samples_per_gpu=1 data.workers_per_gpu=2 data.val.version=v1.0-mini data.test.version=v1.0-mini --work-dir outputs/eval/lidar_025_mini"
step "copiar resultados" "mkdir -p $SAVE/outputs && cp -r $REPO/outputs/eval $SAVE/outputs/"
echo "=== FIM [$(date +%H:%M:%S)]" | tee -a $LOG
