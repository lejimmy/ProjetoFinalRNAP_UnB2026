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
