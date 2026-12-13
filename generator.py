import hashlib
import io
import json
import os
import re
import time
import unicodedata
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import List
from urllib.parse import unquote, urljoin, urlsplit

import requests
import urllib3
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

MODEL_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]
AOL_ARCHIVE_URL = "https://aol.meb.gov.tr/www/cikmis-sinav-sorulari/icerik/15"
TEST_SIZE = 10
MAX_EMPTY_BATCHES = 8
DATA_DIR = "docs/data"
CATALOG_PATH = "docs/catalog.json"
SOURCES_PATH = "kaynaklar.json"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://aol.meb.gov.tr/",
}


class SoruAdayi(BaseModel):
    prompt: str = Field(description="Numarasız soru metni. Kitapçıktaki satır düzenini ve doğal yazımı koru.")
    choices: List[str] = Field(description="Tam 4 adet şık metni (başında A, B, C, D harfi olmadan).")
    correct: int = Field(description="Doğru şıkkın 0 tabanlı indeksi (0, 1, 2 veya 3).")
    explanation: str = Field(description="Doğru cevabın kısa ve net açıklaması.")
    hint: str = Field(description="'İpucu: ' ile başlayan, cevabı doğrudan vermeden yol gösteren kısa ipucu.")


class SoruPaketi(BaseModel):
    sorular: List[SoruAdayi]


class DenetimSonucu(BaseModel):
    soru_no: int
    bulunan_indeks: int = Field(description="Sorunun doğru cevabının 0 tabanlı indeksi (0, 1, 2 veya 3).")
    format_uygun: bool = Field(description='Kaynak dersin soru biçimiyle uyumlu, özgün ve eksiksiz mi?')
    gecerli_mi: bool = Field(description="Soru bilimsel/müfredat açısından tek ve net doğru cevaba sahip mi?")


class DenetimPaketi(BaseModel):
    sonuclar: List[DenetimSonucu]


def baslik_anahtari(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("ı", "i").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def ders_basliklari(sources):
    headings = {}
    for course in sources:
        for label in [course["name"], *course.get("aliases", [])]:
            normalized = baslik_anahtari(label)
            if normalized in headings and headings[normalized] != course["key"]:
                raise ValueError(f"Birden fazla derse ait baslik: {label}")
            headings[normalized] = course["key"]
    return headings


def kitapcik_bolumleri(text, headings):
    lines = text.splitlines()
    start = None
    active = None
    for i, line in enumerate(lines):
        code_prefix = re.match(r"^\s*\([0-9]{3}\)\s*", line)
        title = line[code_prefix.end():] if code_prefix else line
        heading = baslik_anahtari(title)
        owner = headings.get(heading)
        if code_prefix and not owner and i + 1 < len(lines):
            continuation = lines[i + 1]
            if not re.match(r"^\s*(?:\([0-9]{3}\)|[0-9]+[.)])", continuation):
                owner = headings.get(baslik_anahtari(f"{title} {continuation}"))
        if code_prefix and owner and owner.startswith("EDEBIYAT"):
            code = int(re.search(r"[0-9]{3}", code_prefix[0])[0])
            if 541 <= code <= 548 and owner != f"EDEBIYAT{code - 540}":
                owner = None
        if code_prefix or owner or heading in {"cevap anahtari", "test bitti", "test bitmistir", "pdf page unreadable"}:
            if start is not None:
                body = "\n".join(lines[start:i]).strip()
                if heading != "pdf page unreadable" and len(re.findall(r"(?m)^\s*1[.)]\s", body)) == 1 and re.search(r"(?m)^\s*[a-dA-D][.)]\s", body):
                    yield active, body
            active = owner
            start = i + 1 if owner else None


def get_api_keys() -> List[str]:
    raw = os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY") or ""
    keys = [k.strip() for k in re.split(r"[,;\s]+", raw) if k.strip()]
    if not keys:
        raise RuntimeError("GEMINI_API_KEYS veya GEMINI_API_KEY ortam değişkeni tanımlı değil.")
    return list(dict.fromkeys(keys))


class ApiManager:
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.key_idx = 0
        self.ready_at = [0.0] * len(keys)
        self.rate_limited = False
        self.models = list(MODEL_CANDIDATES)
        self.model_idx = 0
        self.client = genai.Client(api_key=self.keys[0])

    @property
    def current_model(self) -> str:
        return self.models[self.model_idx]

    def select_ready_key(self) -> None:
        count = len(self.keys)
        order = [(self.key_idx + offset) % count for offset in range(count)]
        now = time.monotonic()
        ready = next((idx for idx in order if self.ready_at[idx] <= now), None)
        if ready is None:
            ready = min(order, key=self.ready_at.__getitem__)
            delay = self.ready_at[ready] - now
            print(f"Tüm Gemini anahtarları beklemede. Yeniden deneme: {delay:.1f} saniye sonra.")
            time.sleep(delay)
        if ready != self.key_idx:
            self.key_idx = ready
            self.client = genai.Client(api_key=self.keys[ready])
            print(f"Gemini anahtarı değiştirildi (index: {ready})")

    def next_model(self) -> bool:
        if self.model_idx + 1 < len(self.models):
            self.model_idx += 1
            print(f"Yedek modele geçildi: {self.current_model}")
            return True
        # Listeden uygun aktif flash/pro model kesfet
        try:
            for m in self.client.models.list():
                name = (m.name or "").replace("models/", "")
                if "gemini" in name and "flash" in name and name not in self.models:
                    self.models.append(name)
                    self.model_idx = len(self.models) - 1
                    print(f"Otomatik keşfedilen modele geçildi: {self.current_model}")
                    return True
        except Exception:
            pass
        return False


def call_with_retry(api: ApiManager, fn):
    if api.rate_limited:
        return None
    quota_hits = 0
    for attempt in range(len(api.keys) * 2 + 4):
        try:
            api.select_ready_key()
            return fn(api.client, api.current_model)
        except Exception as e:
            err = str(e).lower()
            if str(getattr(e, "code", "")) in ("401", "402") or "api key not valid" in err or "api_key_invalid" in err:
                api.ready_at[api.key_idx] = float("inf")
                reason = "Ön ödeme gerekli" if str(getattr(e, "code", "")) == "402" else "Geçersiz anahtar"
                print(f"{reason}: {api.key_idx + 1}/{len(api.keys)} bu tur atlandı.")
                if all(t == float("inf") for t in api.ready_at):
                    raise RuntimeError("Kullanılabilir Gemini anahtarı kalmadı. Anahtar ve ödeme durumlarını kontrol edin.") from None
                continue
            if "404" in err or "not_found" in err:
                if not api.next_model():
                    raise RuntimeError(f"Uygun Gemini modeli bulunamadı: {e}")
            elif "429" in err or "quota" in err or "resource_exhausted" in err:
                limits = re.findall(r"(?:quotaid|quotametric|quota_value|quotavalue|limit|retrydelay)[^a-z0-9]{1,8}([a-z0-9_./-]{1,110})", err)
                reasons = [word for word in ("free_tier", "paid_tier", "billing", "prepay", "balance", "credits", "spending", "per_day", "per_minute", "resource_exhausted") if word in err]
                print(f"Gemini HTTP {getattr(e, 'code', None)} model={api.current_model} keys={len(api.keys)} reasons={reasons} limits={limits[:10]}", flush=True)
                quota_hits += 1
                api.ready_at[api.key_idx] = time.monotonic() + 60
                print(f"Gemini kota/hız sınırı (index: {api.key_idx}). Anahtar 60 saniye beklemede.")
                if quota_hits >= max(3, len(api.keys) * 2):
                    api.rate_limited = True
                    print("Gemini kota denemeleri tükendi. Onaylanan sorular kaydedilecek.")
                    return None
            else:
                print(f"API uyarısı (deneme {attempt + 1}): {e}")
                time.sleep(5)
    return None


def meb_pdf_linklerini_topla() -> List[str]:
    pdf_linkleri = set()
    alt_sayfalar = set()
    try:
        resp = requests.get(AOL_ARCHIVE_URL, headers=BROWSER_HEADERS, verify=False, timeout=20)
        if resp.status_code != 200:
            print(f"MEB arşiv sayfası yanıt kodu: {resp.status_code}")
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            tam_url = urljoin(AOL_ARCHIVE_URL, a["href"].strip())
            if tam_url.lower().endswith(".pdf"):
                pdf_linkleri.add(tam_url)
            elif "aol.meb.gov.tr" in tam_url and "/icerik/" in tam_url and not tam_url.endswith("/icerik/15"):
                alt_sayfalar.add(tam_url)

        for sub_url in sorted(alt_sayfalar):
            try:
                sub_resp = requests.get(sub_url, headers=BROWSER_HEADERS, verify=False, timeout=15)
                if sub_resp.status_code == 200:
                    sub_soup = BeautifulSoup(sub_resp.text, "html.parser")
                    for a in sub_soup.find_all("a", href=True):
                        u = urljoin(sub_url, a["href"].strip())
                        if u.lower().endswith(".pdf"):
                            pdf_linkleri.add(u)
            except Exception:
                continue
    except Exception as e:
        print(f"MEB arşiv taraması atlandı (fallback devrede): {e}")

    sonuc = list(pdf_linkleri)
    print(f"MEB arşivinden {len(sonuc)} adet sınav PDF bağlantısı bulundu.")
    return sonuc


SINAV_AYLARI = {
    name: number for number, name in enumerate(
        "ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik".split(), 1
    )
}
SINAV_TARIHI = re.compile(
    r"(?<![0-9])([0-3]?[0-9])\s*(nisan|nysan|" + "|".join(SINAV_AYLARI) +
    r")(?:\s*(20[0-9]{2}))?(?![0-9])"
)


def pdf_sinav_tarihi(url: str) -> date:
    path = unquote(urlsplit(url).path)
    filename = baslik_anahtari(path.rsplit("/", 1)[-1])
    upload = re.search(r"/(20[0-9]{2})_(0[1-9]|1[0-2])/", path)
    match = SINAV_TARIHI.search(filename)
    if match:
        day, month_name, year = match.groups()
        month = SINAV_AYLARI["nisan" if month_name == "nysan" else month_name]
        if year is None and upload:
            year = int(upload[1]) - (month > int(upload[2]))
        if year:
            try:
                return date(int(year), month, int(day))
            except ValueError:
                pass
    numeric = re.search(r"(?<![0-9])([0-3]?[0-9]) ([01]?[0-9]) (20[0-9]{2})(?![0-9])", filename)
    if numeric:
        day, month, year = map(int, numeric.groups())
        try:
            return date(year, month, day)
        except ValueError:
            pass
    return date.min


def pdf_bolumlerini_ayikla(url, headings):
    response = requests.get(url, headers=BROWSER_HEADERS, timeout=25)
    response.raise_for_status()
    reader = PdfReader(io.BytesIO(response.content))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "PDF PAGE UNREADABLE")
        except Exception as error:
            print(f"PDF sayfasi atlandi: {error}")
            pages.append("PDF PAGE UNREADABLE")
    sections = {}
    for course, text in kitapcik_bolumleri("\n".join(pages), headings):
        sections.setdefault(course, text)
    return sections


def sik_temizle(s: str) -> str:
    return re.sub(r"^[A-Da-d][\)\.\:\-]\s*", "", s.strip())


def yapisal_ve_uzunluk_uygun_mu(s: SoruAdayi) -> bool:
    if len(s.choices) != 4 or s.correct not in (0, 1, 2, 3):
        return False
    uzunluklar = [len(c.strip()) for c in s.choices]
    if not s.prompt.strip() or not all(uzunluklar):
        return False
    if len({" ".join(c.split()) for c in s.choices}) != 4:
        return False
    if re.search(r"(?im)^\s*(?:[A-D]\)|cevap\s*:|çözüm\s*:|ipucu\s*:)", s.prompt):
        return False
    dogru_uz = uzunluklar[s.correct]
    diger_ort = (sum(uzunluklar) - dogru_uz) / 3
    return dogru_uz <= max(diger_ort * 1.45, diger_ort + 18)


def kopya_mi(yeni_prompt: str, mevcut_sorular: List[dict], esik: float = 0.80) -> bool:
    yeni_norm = yeni_prompt.lower().strip()
    for m in mevcut_sorular:
        oran = SequenceMatcher(None, yeni_norm, m["prompt"].lower().strip()).ratio()
        if oran >= esik:
            return True
    return False


def onayli_adaylar(api, adaylar, kaynak_metin, strict=False):
    for bas in range(0, len(adaylar), 12):
        grup = adaylar[bas:bas + 12]
        sorular = [
            {"soru_no": i, "soru": aday.prompt, "secenekler": aday.choices}
            for i, aday in enumerate(grup, start=1)
        ]
        prompt = (
            "Her Açık Lise sorusunu bağımsız çöz ve kalite denetimi yap. Doğrudan bilgi ölçmesi veya kolay olması tek başına eleme gerekçesi değildir. "
            "Her soru_no için tek sonuç ver. Şık indeksleri 0 tabanlıdır.\n"
            "Her adayın kök yapısı, seçenek biçimi, metin uzunluğu ve işlem düzeyini aşağıdaki MEB örnekleriyle karşılaştır. "
            "Kaynak soruyu kopyalayan, eksik görsele veya başka soruya bağlı, yanıtı açıklayan ya da biçime uymayan adaya format_uygun=false ver. "
            "Yalnızca ADAYLAR bölümünü çöz.\n"
            f"MEB ÖRNEKLERİ:\n{kaynak_metin}\nADAYLAR:\n"
            + json.dumps(sorular, ensure_ascii=False)
        )
        for aday in grubu_denetle(api, grup, prompt, strict=strict):
            yield aday


def grubu_denetle(api, grup, prompt, strict=False):
    def _run(client, model):
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DenetimPaketi,
                temperature=0.1,
            ),
        )

    res = call_with_retry(api, _run)
    if strict:
        try:
            results = DenetimPaketi.model_validate_json(res.text if res and res.text else "{}", strict=True).sonuclar
        except ValueError as exc:
            raise RuntimeError("Eksik denetim yanıtı") from exc
        if (sorted(item.soru_no for item in results) != list(range(1, len(grup) + 1))
                or any(item.bulunan_indeks not in range(4) for item in results)):
            raise RuntimeError("Eksik veya geçersiz denetim sonucu")
    if not res or not res.text:
        return
    try:
        satirlar = json.loads(res.text)
    except ValueError:
        return
    satirlar = satirlar.get('sonuclar') if isinstance(satirlar, dict) else None
    if not isinstance(satirlar, list):
        return
    sonuclar = {}
    for satir in satirlar:
        if not isinstance(satir, dict) or type(satir.get("soru_no")) is not int:
            continue
        no = satir["soru_no"]
        if no in sonuclar:
            sonuclar[no] = None
            continue
        try:
            sonuclar[no] = DenetimSonucu.model_validate(satir, strict=True)
        except ValueError:
            sonuclar[no] = None
    for no, aday in enumerate(grup, start=1):
        sonuc = sonuclar.get(no)
        if sonuc and sonuc.gecerli_mi and sonuc.format_uygun and sonuc.bulunan_indeks == aday.correct:
            yield aday



def uret_adaylar(api: ApiManager, ders: dict, kaynak_metin: str, son_sorular: List[str], adet: int = 12) -> List[SoruAdayi]:
    yasakli_ornekler = "\n".join([f"- {p[:120]}" for p in son_sorular[-15:]]) or "Yok"
    kaynak_blogu = (
        f"HEDEF DERS: {ders['name']} (ders kodu: {ders['key']}). "
        "Bu dersin numarasini ve kapsamını koru. Baska ders veya ders numarasindan soru uretme. "
        "2025 ve 2026 yıllarından verilen tüm kitapçık bölümlerindeki her soruyu incele. Yalnızca bu dersin bu örneklerde ölçülen kazanımlarını kullan. Bu örneklerin soru kalıplarına ve güçlüğüne benzer özgün sorular üret.\n"
        f"{kaynak_metin}\n"
    )

    system_inst = (
        "Sen MEB Açık Öğretim Lisesi (AÖL) ölçme ve değerlendirme uzmanısın. "
        "Verilen çıkmış AÖL sınav sorularındaki kazanımları ve üslubu temel alarak, aynı konuları farklı açıdan yoklayan "
        "özgün ikiz/türev sorular üretirsin (soruyu kelimesi kelimesine kopyalama; olumsuzunu sor, doğru şıkkı köke taşı veya yeni örnek kurgula). "
        "Kurallar:\n"
        "1. Tam 4 şık üret; şıkların başına A), B) gibi harf koyma.\n"
        "2. Şık uzunluklarını dengeli tut; doğru cevabı bariz uzun yazma.\n"
        "3. Soru numarası ve şık etiketlerini uygulama ekler. Kökü kitapçıktaki yazımla ver. Parça, şiir, öncüller ve soru cümlesi arasındaki satır sonlarını koru. İpucu ve çözüm yalnızca kendi alanlarında olsun. Eksik görsele atıf yapma.\n"
        "4. Verilen MEB sorularındaki soru türlerinin sıklığını, kök uzunluklarını ve çözüm için gereken düşünme adımlarını örnek al. "
        "Yeni pakette bu dağılımı soru sayısı elverdiğince koru. Kaynakta doğrudan bilgi soruları varsa benzer oranda üret. "
        "Kaynakta görülmeyen soru türlerini zorla ekleme. Çeldiricileri kaynak örneklerindeki düzeyde ve aynı kavram alanından seç.\n"
        "5. 'hint' alanı mutlaka 'İpucu: ' ile başlamalı ve cevabı ele vermeden düşünme yönü göstermeli."
    )

    user_prompt = (
        f"Ders: {ders['name']}\n"
        f"{kaynak_blogu}\n"
        f"Daha önce üretilen şu sorularla aynı örneği veya aynı soruyu başka sözcüklerle tekrarlama. MEB soru kalıplarını yeniden kullanabilirsin:\n{yasakli_ornekler}\n\n"
        f"Bu kurallara göre {adet} adet özgün AÖL test sorusu üret."
    )

    def _run(client, model):
        return client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=SoruPaketi,
                temperature=0.75,
            ),
        )

    res = call_with_retry(api, _run)
    if not res or not res.text:
        return []
    try:
        return SoruPaketi.model_validate_json(res.text).sorular
    except Exception as e:
        print(f"JSON ayrıştırma hatası: {e}")
        return []


def katalog_guncelle(sources: List[dict]):
    katalog = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for s in sources:
        dosya_yolu = os.path.join(DATA_DIR, f"{s['key']}.json")
        if os.path.exists(dosya_yolu):
            with open(dosya_yolu, "r", encoding="utf-8") as f:
                sorular = json.load(f)
            if sorular:
                katalog.append({
                    "key": s["key"],
                    "name": s["name"],
                    "title": f"{s['name']} · Soru Havuzu",
                    "count": len(sorular),
                    "updated_at": now_iso,
                })
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(katalog, f, ensure_ascii=False, indent=2)


SOURCE_CACHE_DIR = Path(".source-cache")
SOURCE_MAX_AGE = 24 * 60 * 60


def read_source_cache(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_source_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def kaynak_bolumlerini_hazirla(ders, headings):
    now = time.time()
    links_path = SOURCE_CACHE_DIR / "links.json"
    links = read_source_cache(links_path)
    if now - links.get("checked_at", 0) >= SOURCE_MAX_AGE:
        started = time.monotonic()
        refreshed = meb_pdf_linklerini_topla()
        print(f"MEB kaynak taramasi: {time.monotonic() - started:.1f} saniye")
        if refreshed:
            links = {"checked_at": now, "urls": sorted(set(links.get("urls", [])) | set(refreshed))}
        else:
            links["checked_at"] = now - SOURCE_MAX_AGE + 20 * 60
        write_source_cache(links_path, links)

    dated = [(pdf_sinav_tarihi(url), url) for url in links.get("urls", [])]
    ordered = [url for exam_date, url in sorted(dated, reverse=True) if exam_date.year in (2025, 2026)]
    selected = []
    for url in ordered:
        doc_id = hashlib.sha256(url.encode("utf-8")).hexdigest()
        path = SOURCE_CACHE_DIR / f"pdf-{doc_id}.json"
        cached = read_source_cache(path)
        sections = cached.get("sections", {})
        if "sections" not in cached or (
            not cached.get("complete") and now - cached.get("checked_at", 0) >= SOURCE_MAX_AGE
        ):
            print(f"MEB PDF ayiklaniyor: {pdf_sinav_tarihi(url)} / {url.rsplit('/', 1)[-1]}")
            try:
                found = pdf_bolumlerini_ayikla(url, headings)
                sections.update(found)
                complete = bool(found)
            except Exception as error:
                print(f"PDF isleme atlandi: {error}")
                complete = False
            write_source_cache(path, {"url": url, "checked_at": now,
                                     "complete": complete, "sections": sections})
        else:
            print(f"MEB PDF onbellekten: {url.rsplit('/', 1)[-1]}")
        if ders["key"] in sections:
            selected.append(sections[ders["key"]].strip())
    print(f"{ders['key']} icin {len(selected)} dogrulanmis kitapcik bolumu hazir.")
    return selected


def uretilmeye_hazir_ders(sources):
    headings = ders_basliklari(sources)
    eksik_ders = False
    for ders in sources:
        path = Path(DATA_DIR) / f"{ders['key']}.json"
        questions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if len(questions) >= ders["target_count"]:
            continue
        eksik_ders = True
        sections = kaynak_bolumlerini_hazirla(ders, headings)
        if sections:
            return ders, questions, sections
        print(f"{ders['key']}: dogrulanmis MEB bolumu yok, sonraki ders deneniyor.")
    print("Kaynak bulunan eksik ders yok." if eksik_ders else "Tum ders hedefleri tamamlandi.")
    return None


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        sources = json.load(f)

    secim = uretilmeye_hazir_ders(sources)
    if secim is None:
        return
    aktif_ders, mevcut_sorular, kaynak_bolumleri = secim
    print(f"Aktif ders: {aktif_ders['name']} ({len(mevcut_sorular)}/{aktif_ders['target_count']})")
    api = ApiManager(get_api_keys())
    yayinlanan = len(mevcut_sorular)
    bekleyen = Path(DATA_DIR).parent / "_pending" / f"{aktif_ders['key']}.json"
    son_test = 0
    if mevcut_sorular:
        son_id = mevcut_sorular[-1]["id"]
        son_test = int(son_id.rsplit("-T", 1)[1].split("-S")[0])
    if bekleyen.exists():
        mevcut_sorular.extend(json.loads(bekleyen.read_text(encoding="utf-8")))
    kaynak_metin = "\n\n--- KİTAPÇIK BÖLÜMÜ ---\n\n".join(dict.fromkeys(kaynak_bolumleri))

    eklenen = 0
    bos_paket = 0
    hedef_kalan = aktif_ders["target_count"] - len(mevcut_sorular)

    while eklenen < hedef_kalan and bos_paket < MAX_EMPTY_BATCHES and not api.rate_limited:
        onceki_sayi = eklenen
        son_promptlar = [x["prompt"] for x in mevcut_sorular]
        dolu = (len(mevcut_sorular) - yayinlanan) % TEST_SIZE
        adaylar = uret_adaylar(api, aktif_ders, kaynak_metin, son_promptlar, adet=TEST_SIZE - dolu)
        time.sleep(2)

        uygun_adaylar = []
        for aday in adaylar:

            aday.choices = [sik_temizle(c) for c in aday.choices]
            if not aday.hint.startswith("İpucu:"):
                aday.hint = f"İpucu: {aday.hint.strip()}"

            if not yapisal_ve_uzunluk_uygun_mu(aday):
                print("ELEND (Uzunluk/Format):", aday.prompt[:45])
                continue

            if kopya_mi(aday.prompt, mevcut_sorular):
                print("ELEND (Tekrar):", aday.prompt[:45])
                continue

            uygun_adaylar.append(aday)

        for aday in onayli_adaylar(api, uygun_adaylar, kaynak_metin):
            if kopya_mi(aday.prompt, mevcut_sorular):
                continue
            yeni_indeks = len(mevcut_sorular) - yayinlanan
            test_no = son_test + (yeni_indeks // TEST_SIZE) + 1
            soru_no = (yeni_indeks % TEST_SIZE) + 1
            soru_id = f"{aktif_ders['key']}-T{test_no:02d}-S{soru_no:02d}"

            mevcut_sorular.append({
                "id": soru_id,
                "prompt": aday.prompt.strip(),
                "choices": aday.choices,
                "correct": aday.correct,
                "explanation": aday.explanation.strip(),
                "hint": aday.hint.strip(),
            })
            eklenen += 1
            print(f"ONAYLANDI [{soru_id}]: {aday.prompt[:45]}")

            if eklenen >= hedef_kalan or soru_no == TEST_SIZE:
                break

        bos_paket = bos_paket + 1 if eklenen == onceki_sayi else 0

    if eklenen == 0:
        if api.rate_limited:
            raise RuntimeError('Gemini kota/hız sınırı nedeniyle bu turda soru kaydedilemedi.')
        raise RuntimeError('Denetimden geçen yeni soru yok. Katalog güncellenmedi.')

    kalan = (len(mevcut_sorular) - yayinlanan) % TEST_SIZE
    if kalan:
        bekleyen.parent.mkdir(parents=True, exist_ok=True)
        bekleyen.write_text(json.dumps(mevcut_sorular[-kalan:], ensure_ascii=False, indent=2), encoding="utf-8")
        del mevcut_sorular[-kalan:]
    else:
        bekleyen.unlink(missing_ok=True)

    yeni_sayi = len(mevcut_sorular) - yayinlanan
    if yeni_sayi:
        hedef_dosya = Path(DATA_DIR) / f"{aktif_ders['key']}.json"
        hedef_dosya.write_text(json.dumps(mevcut_sorular, ensure_ascii=False, indent=2), encoding="utf-8")
        katalog_guncelle(sources)
    print(f"{aktif_ders['key']}: {yeni_sayi} soru yayımlandı, {kalan} soru sonraki tura ayrıldı.")


if __name__ == "__main__":
    state = Path(DATA_DIR).parent / "_review.json"
    if state.exists() and json.loads(state.read_text(encoding="utf-8")).get("done"):
        main()
    else:
        from review_bank import review
        review()
