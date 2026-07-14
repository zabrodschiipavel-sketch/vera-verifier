# -*- coding: utf-8 -*-
"""Smoke-тест пакета: verify() на обоснованном + галлюцинированном атоме."""
import time
from vera import VERA

t0 = time.time()
v = VERA(model_path="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
print(f"VERA загружена за {time.time()-t0:.1f}s")

ctx = "Александр Флеминг открыл пенициллин в 1928 году."
answer = "Александр Флеминг открыл пенициллин. Александр Флеминг изобрёл телефон."
res = v.verify(answer, ctx)
print(f"\nКонтекст: {ctx}")
print(f"Ответ:    {answer}\n")
for a in res.atoms:
    mark = "OK  " if a.verdict else "FAIL"
    print(f"  [{mark}] p={a.features['p_supported']:.2f}  {a.text}")
print(f"\nвсе обоснованы: {res.all_supported}  "
      f"необоснованных: {len(res.unsupported)}/{len(res.atoms)}")
