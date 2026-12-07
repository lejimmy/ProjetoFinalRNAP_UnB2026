# ProjetoFinalRNAP_UnB2026
Projeto Individual 2 – Redes Neurais e Aprendizado Profundo (UnB, 2026/2)
Leandro de Sousa Monteiro

Avaliação do AsyncBEV (Wang et al., ICLR 2026), CMT com LiDAR atrasado, em precisão mista (FP16) numa Tesla T4 (Google Colab Pro), com 81 amostras de validação do nuScenes mini e atrasos de 0, 0,25 e 0,5 s.

- `scripts/`: instalação do ambiente, adaptação dos dados, avaliação e auditoria de precisão (detalhes em `scripts/README.md`)
- `notebooks/`: caderno do Colab
- `results/`: métricas (NDS, mAP, latência, memória)
- `logs/`: saídas das execuções
