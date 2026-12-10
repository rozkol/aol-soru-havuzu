import json
import os
import random
import re
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import List
from urllib.parse import urljoin

import requests
import urllib3
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

PRO_MODEL = "gemini-2.5-pro"
FLASH_MODEL = "gemini-2.5-flash"
AOL_ARCHIVE_URL = "https://aol.meb.gov.tr/www/cikmis-sinav-sorulari/icerik/15"
MAX_APPROVED_PER_RUN = 20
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
    prompt: str = Field(description="Soru metni. Olumsuz kökler BÜYÜK HARFLE yazılır.")
    choices: List[str] = Field(description="Tam 4 adet şık metni (başında A, B, C, D harfi olmadan).")
    correct: int = Field(description="Doğru şıkkın 0 tabanlı indeksi (0, 1, 2 veya 3).")
    explanation: str = Field(description="Doğru cevabın kısa ve net açıklaması.")
    hint: str = Field(description="'İpucu: ' ile başlayan, cevabı doğrudan vermeden yol gösteren kısa ipucu.")


class SoruPaketi(BaseModel):
    sorular: List[SoruAdayi]


class DenetimSonucu(BaseModel):
    bulunan_indeks: int = Field(description="Sorunun doğru cevabının 0 tabanlı indeksi (0, 1, 2 veya 3).")
    ezber_mi: bool = Field(description="Soru hiçbir akıl yürütme gerektirmeyen aşırı basit/yüzeysel bir ezber sorusu mu?")
    gecerli_mi: bool = Field(description="Soru bilimsel/müfredat açısından tek ve net doğru cevaba sahip mi?")


def tr_upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def get_api_keys() -> List[str]:
    raw = os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY") or ""
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise RuntimeError("GEMINI_API_KEYS veya GEMINI_API_KEY ortam değişkeni tanımlı değil.")
    return keys


class KeyRotator:
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.idx = 0
        self.client = genai.Client(api_key=self.keys[0])

    def rotate(self) -> bool:
        if len(self.keys) <= 1:
            return False
        self.idx = (self.idx + 1) % len(self.keys)
        self.client = genai.Client(api_key=self.keys[self.idx])
        print(f"API anahtarı değiştirildi (index: {self.idx})")
        return True


def call_with_retry(rotator: KeyRotator, fn):
    for attempt in range(len(rotator.keys) * 2 + 2):
        try:
            return fn(rotator.client)
        except Exception as e:
            err = str(e).lower()
            if "429" in err or "quota" in err or "resource_exhausted" in err:
                if not rotator.rotate():
                    time.sleep(30)
            else:
                print(f"API uyarısı (deneme {attempt + 1}): {e}")
                time.sleep(8)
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

        for sub_url in random.sample(list(alt_sayfalar), min(5, len(alt_sayfalar))):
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
    random.shuffle(sonuc)
    print(f"MEB arşivinden {len(sonuc)} adet sınav PDF bağlantısı bulundu.")
    return sonuc


def cikmis_soru_metni_ayikla(ders: dict, pdf_urls: List[str]) -> str:
    if not pdf_urls:
        return ""
    aranacaklar = [tr_upper(ders["name"])] + [tr_upper(a) for a in ders.get("aliases", [])]
    toplanan_parcalar = []

    for url in pdf_urls[:4]:
        if len(toplanan_parcalar) >= 2:
            break
        tmp_path = f"/tmp/aol_exam_{random.randint(1000, 9999)}.pdf"
        try:
            r = requests.get(url, headers=BROWSER_HEADERS, verify=False, timeout=25)
            if r.status_code != 200 or len(r.content) < 5000:
                continue
            with open(tmp_path, "wb") as f:
                f.write(r.content)

            reader = PdfReader(tmp_path)
            sayfalar = [page.extract_text() or "" for page in reader.pages]
            tum_metin = "\n".join(sayfalar)
            tum_metin_buyuk = tr_upper(tum_metin)

            bulunan_konum = -1
            for etiket in aranacaklar:
                idx = tum_metin_buyuk.find(etiket, 2000)
                if idx != -1:
                    bulunan_konum = idx
                    break

            if bulunan_konum != -1:
                ders_sorulari = tum_metin[bulunan_konum : bulunan_konum + 11000]
                cevap_anahtari = tum_metin[-4500:]
                toplanan_parcalar.append(
                    f"--- SINAV KİTAPÇIĞI BÖLÜMÜ ---\n{ders_sorulari}\n--- CEVAP ANAHTARI ---\n{cevap_anahtari}"
                )
                print(f"PDF içinden '{ders['name']}' soruları ayıklandı: {url.split('/')[-1]}")
        except Exception as e:
            print(f"PDF işleme atlandı: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return "\n\n".join(toplanan_parcalar)[:22000]


def sik_temizle(s: str) -> str:
    return re.sub(r"^[A-Da-d][\)\.\:\-]\s*", "", s.strip())


def yapisal_ve_uzunluk_uygun_mu(s: SoruAdayi) -> bool:
    if len(s.choices) != 4 or s.correct not in (0, 1, 2, 3):
        return False
    uzunluklar = [len(c.strip()) for c in s.choices]
    if any(u < 2 for u in uzunluklar):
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


def kor_cozucu_onayi(rotator: KeyRotator, s: SoruAdayi) -> bool:
    sik_metni = "\n".join([f"{i}: {c}" for i, c in enumerate(s.choices)])
    prompt = (
        "Aşağıdaki Açık Lise (MEB) sorusunu seçeneklere bakarak çöz ve kalite denetimi yap.\n"
        f"Soru: {s.prompt}\nSeçenekler:\n{sik_metni}"
    )

    def _run(client):
        return client.models.generate_content(
            model=FLASH_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DenetimSonucu,
                temperature=0.1,
            ),
        )

    res = call_with_retry(rotator, _run)
    if not res or not res.text:
        return False
    try:
        denetim = DenetimSonucu.model_validate_json(res.text)
        return denetim.gecerli_mi and not denetim.ezber_mi and denetim.bulunan_indeks == s.correct
    except Exception:
        return False


def uret_adaylar(rotator: KeyRotator, ders: dict, kaynak_metin: str, son_sorular: List[str], adet: int = 10) -> List[SoruAdayi]:
    yasakli_ornekler = "\n".join([f"- {p[:120]}" for p in son_sorular[-15:]]) or "Yok"
    kaynak_blogu = (
        f"MEB AÖL ÇIKMIŞ SINAV SORULARI VE CEVAP ANAHTARI (BU KAZANIMLARIN İKİZ/TÜREV SORULARINI ÜRET):\n{kaynak_metin}\n"
        if kaynak_metin
        else f"KAYNAK: MEB Açık Öğretim Lisesi '{ders['name']}' güncel müfredat kazanımları ve çıkmış sınav kalıpları.\n"
    )

    system_inst = (
        "Sen MEB Açık Öğretim Lisesi (AÖL) ölçme ve değerlendirme uzmanısın. "
        "Verilen çıkmış AÖL sınav sorularındaki kazanımları ve üslubu temel alarak, aynı konuları farklı açıdan yoklayan "
        "özgün ikiz/türev sorular üretirsin (soruyu kelimesi kelimesine kopyalama; olumsuzunu sor, doğru şıkkı köke taşı veya yeni örnek kurgula). "
        "Kurallar:\n"
        "1. Tam 4 şık üret; şıkların başına A), B) gibi harf koyma.\n"
        "2. Şık uzunluklarını dengeli tut; doğru cevabı bariz uzun yazma.\n"
        "3. Olumsuz soru köklerini (DEĞİLDİR, ULAŞILAMAZ, YANLIŞTIR vb.) BÜYÜK HARFLE yaz.\n"
        "4. Her pakette soru tiplerini dağıt: kavram yorumlama, öncüllü (I-II-III), kısa paragraf/alıntı analizi ve olumsuz kök.\n"
        "5. 'hint' alanı mutlaka 'İpucu: ' ile başlamalı ve cevabı ele vermeden düşünme yönü göstermeli."
    )

    user_prompt = (
        f"Ders: {ders['name']}\n"
        f"{kaynak_blogu}\n"
        f"Daha önce üretilen şu sorularla aynı senaryo veya kalıbı TEKRAR ETME:\n{yasakli_ornekler}\n\n"
        f"Bu kurallara göre {adet} adet özgün AÖL test sorusu üret."
    )

    def _run(client):
        return client.models.generate_content(
            model=PRO_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=SoruPaketi,
                temperature=0.75,
            ),
        )

    res = call_with_retry(rotator, _run)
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


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rotator = KeyRotator(get_api_keys())

    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        sources = json.load(f)

    aktif_ders = None
    mevcut_sorular = []
    for s in sources:
        yol = os.path.join(DATA_DIR, f"{s['key']}.json")
        if os.path.exists(yol):
            with open(yol, "r", encoding="utf-8") as f:
                mevcut_sorular = json.load(f)
        else:
            mevcut_sorular = []

        if len(mevcut_sorular) < s["target_count"]:
            aktif_ders = s
            break

    if not aktif_ders:
        print("Tüm ders hedefleri %100 tamamlandı.")
        return

    print(f"Aktif ders: {aktif_ders['name']} ({len(mevcut_sorular)}/{aktif_ders['target_count']})")
    pdf_linkleri = meb_pdf_linklerini_topla()
    kaynak_metin = cikmis_soru_metni_ayikla(aktif_ders, pdf_linkleri)

    eklenen = 0
    deneme_turu = 0
    hedef_kalan = min(MAX_APPROVED_PER_RUN, aktif_ders["target_count"] - len(mevcut_sorular))

    while eklenen < hedef_kalan and deneme_turu < 4:
        deneme_turu += 1
        son_promptlar = [x["prompt"] for x in mevcut_sorular]
        adaylar = uret_adaylar(rotator, aktif_ders, kaynak_metin, son_promptlar, adet=10)
        time.sleep(5)

        for aday in adaylar:
            if eklenen >= hedef_kalan:
                break

            aday.choices = [sik_temizle(c) for c in aday.choices]
            if not aday.hint.startswith("İpucu:"):
                aday.hint = f"İpucu: {aday.hint.strip()}"

            if not yapisal_ve_uzunluk_uygun_mu(aday):
                print("ELENDİ (Uzunluk/Format):", aday.prompt[:45])
                continue

            if kopya_mi(aday.prompt, mevcut_sorular):
                print("ELENDİ (Tekrar):", aday.prompt[:45])
                continue

            time.sleep(4)
            if not kor_cozucu_onayi(rotator, aday):
                print("ELENDİ (Kör Çözücü / Ezber):", aday.prompt[:45])
                continue

            yeni_indeks = len(mevcut_sorular)
            test_no = (yeni_indeks // 20) + 1
            soru_no = (yeni_indeks % 20) + 1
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

    if eklenen > 0:
        hedef_dosya = os.path.join(DATA_DIR, f"{aktif_ders['key']}.json")
        with open(hedef_dosya, "w", encoding="utf-8") as f:
            json.dump(mevcut_sorular, f, ensure_ascii=False, indent=2)
        katalog_guncelle(sources)
        print(f"Tamamlandı: {aktif_ders['key']} dosyasına {eklenen} yeni soru eklendi.")


if __name__ == "__main__":
    main()