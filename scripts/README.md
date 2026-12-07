# scripts/

Ordem em que foram usados (Google Colab, GPU Tesla T4):

1. `install_env.sh` instala o ambiente conda (Python 3.8, PyTorch 1.11+cu113, mmcv 1.6.0, spconv + cumm 0.2.9, FlashAttention 0.2.2 do wheel do repositório AsyncBEV, mmdet3d 1.0.0rc5). Chama `prep_map.py`.
2. `patch_meta.py` e `patch_paths.py` ajustam o info file do nuScenes (versão `v1.0-mini` e caminhos relativos).
3. `patch_map.py` / `prep_map.py` reduzem o mapa do LiDAR às 81 amostras avaliadas (evita falta de RAM).
4. `check_env.py` confere ambiente, dados e checkpoint (SHA-256).
5. `eval_all3.sh` avalia o CMT+AsyncBEV (LiDAR atrasado) com offsets 0,25 s, 0,5 s e 0 s.
6. `fp16_all.sh` roda padrão, fp16A e fp16B com cronômetro de latência. Usa `make_test_fp16.py` (cria `tools/test_fp16.py` a partir do `tools/test.py` original) e `resumo.py` (gera o CSV).
7. `audit_dtypes.py` imprime dtype dos pesos e flags `fp16_enabled` de cada módulo.

`historico/` guarda versões anteriores, incluindo as que falharam (úteis como registro do processo).
Os scripts assumem a estrutura de pastas do Google Drive/Colab do autor e precisam de ajuste de caminhos para outros ambientes.
