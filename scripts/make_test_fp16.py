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
