import hashlib
import json
import re
from pathlib import Path

import generator as g


def read(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def review():
    data = Path(g.DATA_DIR)
    progress = data.parent / "_review.json"
    status = read(progress, {"completed": {}})
    courses = read(Path(g.SOURCES_PATH), [])
    headings = g.ders_basliklari(courses)
    api = g.ApiManager(g.get_api_keys())
    if status.get('quota_model') in api.models:
        api.model_idx = (api.models.index(status['quota_model']) + 1) % len(api.models)
    for course in courses:
        key = course["key"]
        path = data / f"{key}.json"
        pending = data.parent / "_pending" / path.name
        rows = read(path, []) + read(pending, [])
        if not rows or key in status["completed"]:
            continue
        sections = g.kaynak_bolumlerini_hazirla(course, headings)
        if not sections:
            raise RuntimeError(f"{key}: MEB kaynağı eksik")
        source = "\n\n--- KİTAPÇIK BÖLÜMÜ ---\n\n".join(dict.fromkeys(sections))
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if status.get("digest") != digest:
            status.update(digest=digest, decisions=[])
        decisions = status["decisions"]
        kept = []
        for row in rows:
            row["hint"] = "İpucu: " + re.sub(r"^(?:[İiIı]?pucu:\s*)+", "", row["hint"].strip())
            row["choices"] = [g.sik_temizle(c) for c in row["choices"]]
        for start in range(len(decisions), len(rows), 12):
            batch = rows[start:start + 12]
            candidates = [g.SoruAdayi.model_validate(row) for row in batch]
            valid = [q for q in candidates if g.yapisal_ve_uzunluk_uygun_mu(q)]
            try:
                passed = {id(q) for q in g.onayli_adaylar(api, valid, source, strict=True)}
            except RuntimeError as error:
                print(f"{key} denetimi durakladı: {error}")
                if api.rate_limited:
                    status['quota_model'] = api.current_model
                    save(progress, status)
                if not progress.exists():
                    raise
                return
            decisions.extend(id(q) in passed for q in candidates)
            save(progress, status)
            print(f"{key}: {len(decisions)}/{len(rows)}")
        for row, accepted in zip(rows, decisions, strict=True):
            if accepted and not g.kopya_mi(row["prompt"], kept):
                test, number = divmod(len(kept), g.TEST_SIZE)
                row["id"] = f"{key}-T{test+1:02d}-S{number+1:02d}"
                kept.append(row)
        if not kept:
            raise RuntimeError(f"{key}: tüm sorular reddedildi, mevcut veri korundu")
        split = len(kept) // g.TEST_SIZE * g.TEST_SIZE
        save(path, kept[:split])
        if kept[split:]:
            save(pending, kept[split:])
        else:
            pending.unlink(missing_ok=True)
        status["completed"][key] = dict(total=len(rows), rejected=len(rows)-len(kept),
                                         published=split, pending=len(kept)-split)
        print(key, status["completed"][key])
        status.pop("digest")
        status.pop("decisions")
        save(progress, status)
        g.katalog_guncelle(courses)
    status["done"] = True
    save(progress, status)


if __name__ == "__main__":
    review()

