"""
Harici Türkçe Tarih Veri Setlerini (TurHistQuAD, Nutuk Q&A, TQuAD) Temizleme,
Yinelenenleri Ayıklama, Ortak Formata Dönüştürme ve 14 KPSS Konusuna Sınıflandırma Scripti.
"""

import gzip
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.vocabulary import turkish_lower

RAW_DIR = config.DATA_DIR / "raw"
OKANVK_DIR = RAW_DIR / "okanvk_periods"
UNIFIED_QA_PATH = config.DATA_DIR / "unified_qa.json.gz"
MANUAL_QA_PATH = config.DATA_DIR / "manual_kpss_qa.json"
CLEANING_REPORT_PATH = config.REPORTS_DIR / "data_cleaning_report.json"
COVERAGE_REPORT_PATH = config.REPORTS_DIR / "topic_coverage_report.json"

KPSS_TOPICS_14 = [
    "İslamiyet Öncesi Türk Tarihi",
    "İlk Türk-İslam Devletleri",
    "Anadolu Selçuklu Devleti",
    "Osmanlı Kuruluş Dönemi",
    "Osmanlı Yükselme Dönemi",
    "Osmanlı Kültür ve Medeniyeti",
    "Osmanlı Duraklama ve Gerileme Dönemi",
    "Islahatlar ve Tanzimat",
    "Trablusgarp ve Balkan Savaşları",
    "Birinci Dünya Savaşı",
    "Kurtuluş Savaşı",
    "Atatürk İlke ve İnkılapları",
    "Cumhuriyet Dönemi",
    "Çağdaş Türk ve Dünya Tarihi",
]

# Bilinen bozuk Türkçe karakter dizileri için düzeltme eşlemeleri
_MOJIBAKE_MAP = {
    "Ã§": "ç",
    "Ã‡": "Ç",
    "ÄŸ": "ğ",
    "Äž": "Ğ",
    "Ä±": "ı",
    "Ä°": "İ",
    "Ã¶": "ö",
    "Ã–": "Ö",
    "ÅŸ": "ş",
    "Åž": "Ş",
    "Ã¼": "ü",
    "Ãœ": "Ü",
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "\u00a0": " ",
}


def clean_text(text: str) -> str:
    """Türkçe karakterleri, HTML kaçışlarını ve gereksiz boşlukları temizler."""
    if not text or not isinstance(text, str):
        return ""
    out = html.unescape(text)
    for bad, good in _MOJIBAKE_MAP.items():
        if bad in out:
            out = out.replace(bad, good)
    out = unicodedata.normalize("NFC", out)
    out = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def normalize_for_dedup(text: str) -> str:
    """Yinelenen kayıt tespiti için metni normalize eder."""
    t = turkish_lower(clean_text(text))
    t = re.sub(r"[^a-zçğıöşü0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _has_any(text: str, keywords: List[str]) -> bool:
    """Kelime sınırı (word-boundary) kontrolü ile yanlış alt-dize eşleşmelerini önler."""
    for kw in keywords:
        if re.search(rf"(?<![a-zçğıöşü0-9]){re.escape(kw)}(?![a-zçğıöşü0-9])", text):
            return True
    return False


def classify_kpss_topic(
    question: str,
    context: str,
    answer: str,
    source: str,
    period_hint: Optional[str] = None,
) -> str:
    """
    Soru, bağlam, cevap ve dönem ipucunu kullanarak kaydı 14 KPSS Tarih konusundan
    birine (veya TQuAD Bilim Tarihi kategorisine) sınıflandırır.
    """
    full_text = turkish_lower(f"{question} {answer} {context[:400]}")

    # TQuAD veri seti temelde Türk-İslam bilim tarihi odaklıdır; yalnızca net dönem eşleşmeleri ayrılır
    if source == "TQuAD":
        if _has_any(full_text, [
            "osmanlı", "ali kuşçu", "takiyüddin", "katip çelebi", "kâtip çelebi",
            "hezarfen", "piri reis", "seydi ali reis", "matrakçı nasuh", "mimar sinan",
        ]):
            return "Osmanlı Kültür ve Medeniyeti"
        if _has_any(full_text, [
            "büyük selçuklu", "anadolu selçuklu", "karahanlı", "gazneli", "nizamülmülk",
            "nizamiye medresesi", "biruni", "el-biruni", "ibn sina", "farabi", "harizmi", "harezmi", "ömer hayyam",
        ]):
            return "İlk Türk-İslam Devletleri"
        return "Türk ve İslam Bilim Tarihi (TQuAD)"

    # 1. Dönem ipucu veya güçlü içerik sinyalleri ile savaş / inkılap / cumhuriyet ayrımı
    if _has_any(full_text, ["trablusgarp", "balkan savaşı", "balkan savaşları", "uşi antlaşması", "londra antlaşması"]):
        return "Trablusgarp ve Balkan Savaşları"

    if _has_any(full_text, [
        "birinci dünya savaşı", "1. dünya savaşı", "i. dünya savaşı", "çanakkale savaşı",
        "çanakkale cephesi", "sarıkamış", "kafkas cephesi", "kanal cephesi", "kut'ül amare",
        "mondros", "sevr", "wilson ilkeleri", "ittifak devletleri", "itilaf devletleri",
    ]):
        return "Birinci Dünya Savaşı"

    if _has_any(full_text, [
        "tanzimat", "ıslahat fermanı", "meşrutiyet", "kanun-i esasi", "sened-i ittifak",
        "nizam-ı cedid", "lale devri", "vak'a-i hayriye", "genç osmanlılar", "jön türk",
        "yeniçeri ocağı'nın kaldırılması", "ikinci mahmut", "ii. mahmut", "iii. selim",
    ]):
        return "Islahatlar ve Tanzimat"

    if _has_any(full_text, [
        "atatürk ilke", "atatürk ilkeleri", "cumhuriyetçilik", "milliyetçilik", "halkçılık",
        "devletçilik", "laiklik", "inkılapçılık", "tevhid-i tedrisat", "medeni kanun",
        "harf inkılabı", "soyadı kanunu", "şapka kanunu", "kabotaj",
        "halifeliğin kaldırılması", "saltanatın kaldırılması", "aşar vergisi",
    ]):
        return "Atatürk İlke ve İnkılapları"

    if _has_any(full_text, [
        "kurtuluş savaşı", "milli mücadele", "millî mücadele", "samsun'a çıkış", "havza genelgesi",
        "amasya genelgesi", "erzurum kongresi", "sivas kongresi", "misak-ı milli", "misak-ı millî",
        "kuva-yı milliye", "kuvay-ı milliye", "inönü savaşı", "sakarya meydan", "büyük taarruz",
        "başkomutanlık", "mudanya", "lozan", "gümrü antlaşması", "tekalif-i milliye", "temsil heyeti",
        "damat ferit", "izmir'in işgali", "müdafaa-i hukuk",
    ]):
        return "Kurtuluş Savaşı"

    if _has_any(full_text, [
        "cumhuriyetin ilanı", "cumhuriyet'in ilanı", "29 ekim 1923", "terakkiperver",
        "serbest cumhuriyet", "şeyh sait", "menemen olayı", "takrir-i sükun", "montrö",
        "hatay", "sadabat", "balkan antantı", "milletler cemiyeti", "demokrat parti",
        "çok partili", "1924 anayasası", "cumhurbaşkanı",
    ]):
        return "Cumhuriyet Dönemi"

    if _has_any(full_text, [
        "soğuk savaş", "ii. dünya savaşı", "ikinci dünya savaşı", "nato", "truman doktrini",
        "marshall planı", "kıbrıs barış", "kore savaşı", "bandung konferansı", "sscb",
    ]):
        return "Çağdaş Türk ve Dünya Tarihi"

    if _has_any(full_text, [
        "islamiyet öncesi", "asya hun", "avrupa hun", "mete han", "göktürk", "köktürk",
        "orhun abideleri", "orhun kitabeleri", "uygur", "kut anlayışı", "kurultay",
        "bumin kağan", "bilge kağan", "kavimler göçü", "ötüken",
    ]):
        return "İslamiyet Öncesi Türk Tarihi"

    if _has_any(full_text, [
        "anadolu selçuklu", "türkiye selçuklu", "miryokefalon", "kösedağ",
        "alaeddin keykubad", "kılıç arslan", "süleyman şah", "yassıçemen",
    ]):
        return "Anadolu Selçuklu Devleti"

    if _has_any(full_text, [
        "karahanlı", "gazneli", "büyük selçuklu", "malazgirt", "dandanakan", "talas savaşı",
        "nizamülmülk", "nizamiye", "alparslan", "tuğrul bey", "melikşah", "ikta", "kutadgu bilig", "kaşgarlı",
    ]):
        return "İlk Türk-İslam Devletleri"

    if _has_any(full_text, [
        "divan-ı hümayun", "tımar", "dirlik", "devşirme", "yeniçeri", "enderun", "lonca",
        "millet sistemi", "kazasker", "nişancı", "defterdar", "şeyhülislam", "sadrazam", "mimar sinan",
        "seyfiye", "ilmiye", "kalemiye", "müsadere", "iltizam",
    ]):
        return "Osmanlı Kültür ve Medeniyeti"

    # 2. okanvk dönemsel klasör etiketleri
    if period_hint == "1299-1451":
        return "Osmanlı Kuruluş Dönemi"
    if period_hint == "1451-1579":
        return "Osmanlı Yükselme Dönemi"
    if period_hint == "1579-1792":
        return "Osmanlı Duraklama ve Gerileme Dönemi"
    if period_hint == "1792-1922":
        return "Islahatlar ve Tanzimat"

    # 3. Kaynak bazlı tarihsel dönem ataması
    if source == "Nutuk Q&A":
        if _has_any(full_text, ["meclis", "tbmm", "cumhuriyet", "halifelik", "saltanat", "hükümet", "fırka", "parti", "anayasa"]):
            return "Cumhuriyet Dönemi"
        return "Kurtuluş Savaşı"

    if source == "TurHistQuAD":
        if _has_any(full_text, ["osman bey", "osman gazi", "orhan bey", "orhan gazi", "söğüt", "domaniç", "koyunhisar", "çelebi mehmet", "fetret", "yıldırım bayezid", "i. murat"]):
            return "Osmanlı Kuruluş Dönemi"
        if _has_any(full_text, ["fatih", "istanbul'un fethi", "ii. mehmet", "yavuz sultan selim", "kanuni", "mohaç", "preveze", "çaldıran", "ridaniye"]):
            return "Osmanlı Yükselme Dönemi"
        if _has_any(full_text, ["karlofça", "pasarofça", "küçük kaynarca", "viyana kuşatması", "iv. murat", "köprülü", "iii. ahmet"]):
            return "Osmanlı Duraklama ve Gerileme Dönemi"
        if _has_any(full_text, ["abdülhamid", "abdulhamid", "abdulmecid", "abdülmecid", "mahmut", "mahmud", "osmanlı"]):
            return "Islahatlar ve Tanzimat"
        return "Osmanlı Duraklama ve Gerileme Dönemi"

    return "Diğer Tarih"


def _load_okanvk_period_lookup() -> Dict[str, str]:
    """okanvk 2020 Osmanlı dönemsel klasörlerinden soru -> dönem eşlemesi çıkarır."""
    lookup: Dict[str, str] = {}
    file_to_period = {
        "1299_1451_train.json": "1299-1451",
        "1451_1579_train.json": "1451-1579",
        "1451_1579_test.json": "1451-1579",
        "1579_1792_train.json": "1579-1792",
        "1792_1922_train.json": "1792-1922",
        "1792_1922_test.json": "1792-1922",
    }
    for fname, period in file_to_period.items():
        fpath = OKANVK_DIR / fname
        if not fpath.exists():
            continue
        obj = json.loads(fpath.read_text(encoding="utf-8"))
        for art in obj.get("data", []):
            for para in art.get("paragraphs", []):
                for qa in para.get("qas", []):
                    q_norm = normalize_for_dedup(qa.get("question", ""))
                    if q_norm:
                        lookup[q_norm] = period
    return lookup


def _load_tquad_records() -> List[Dict]:
    records = []
    for fname in ["tquad_train.json", "tquad_dev.json"]:
        fpath = RAW_DIR / fname
        obj = json.loads(fpath.read_text(encoding="utf-8"))
        for art in obj.get("data", []):
            title = clean_text(art.get("title", ""))
            for para in art.get("paragraphs", []):
                ctx = clean_text(para.get("context", ""))
                for qa in para.get("qas", []):
                    q = clean_text(qa.get("question", ""))
                    ans_list = qa.get("answers", [])
                    ans = clean_text(ans_list[0].get("text", "")) if ans_list else ""
                    records.append({
                        "source": "TQuAD",
                        "title": title,
                        "question": q,
                        "context": ctx,
                        "answer": ans,
                        "raw_id": str(qa.get("id", "")),
                        "period_hint": None,
                    })
    return records


def _load_turhistquad_records(period_lookup: Dict[str, str]) -> Tuple[List[Dict], int]:
    records = []
    non_turkish_squad_filtered = 0
    for fname in ["turhistquad_train.json", "turhistquad_test.json"]:
        fpath = RAW_DIR / fname
        rows = json.loads(fpath.read_text(encoding="utf-8"))
        for row in rows:
            raw_id = str(row.get("id", ""))
            # SQuAD v1.1 hex ID'li dünya/Batı tarihi çevirilerini (Vikingler, Yedi Yıl Savaşları vb.) ayıkla
            if len(raw_id) >= 20 and re.fullmatch(r"[0-9a-fA-F]+", raw_id):
                non_turkish_squad_filtered += 1
                continue
            q = clean_text(row.get("question", ""))
            ctx = clean_text(row.get("context", ""))
            ans_obj = row.get("answers", {})
            if isinstance(ans_obj, dict):
                ans = clean_text(ans_obj.get("text", ""))
            elif isinstance(ans_obj, list) and ans_obj:
                ans = clean_text(ans_obj[0].get("text", ""))
            else:
                ans = ""
            p_hint = period_lookup.get(normalize_for_dedup(q))
            records.append({
                "source": "TurHistQuAD",
                "title": "",
                "question": q,
                "context": ctx,
                "answer": ans,
                "raw_id": raw_id,
                "period_hint": p_hint,
            })
    return records, non_turkish_squad_filtered


def _load_nutuk_records() -> List[Dict]:
    records = []
    fpath = RAW_DIR / "nutuk_qa.jsonl"
    for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        msgs = obj.get("messages", [])
        q = clean_text(next((m.get("content", "") for m in msgs if m.get("role") == "user"), ""))
        a = clean_text(next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), ""))
        records.append({
            "source": "Nutuk Q&A",
            "title": "Mustafa Kemal Atatürk - Nutuk",
            "question": q,
            "context": a,
            "answer": a,
            "raw_id": f"nutuk_{idx}",
            "period_hint": None,
        })
    return records


def build_manual_kpss_supplement() -> List[Dict]:
    """
    Mevcut doğrulanmış KPSS Müfredat Bilgi Havuzundan (kpss_history.json)
    eksik KPSS konularını tamamlamak için yapılandırılmış soru-cevap kayıtları üretir.
    """
    with open(config.HISTORY_KB_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)

    topic_map_14 = {
        "islamiyet_oncesi": "İslamiyet Öncesi Türk Tarihi",
        "ilk_turk_islam": "İlk Türk-İslam Devletleri",
        "osmanli_tarihi": "Osmanlı Kuruluş Dönemi",
        "osmanli_kultur_medeniyet": "Osmanlı Kültür ve Medeniyeti",
        "kurtulus_savasi": "Kurtuluş Savaşı",
        "ataturk_ilke_inkilap": "Atatürk İlke ve İnkılapları",
        "cumhuriyet_donemi": "Cumhuriyet Dönemi",
        "cagdas_turk_dunya": "Çağdaş Türk ve Dünya Tarihi",
    }

    # KPSS Tarih temel soruları ve eksik üniteler için ek müfredat QA çiftleri
    curated_pairs = [
        ("İslamiyet Öncesi Türk Tarihi", "İlk Türk devletleri hangileridir?",
         "Asya Hun Devleti, Avrupa Hun Devleti, I. ve II. Göktürk (Köktürk) Devletleri ile Uygur Devleti İslamiyet öncesi kurulan başlıca büyük Türk devletleridir.",
         "Orta Asya bozkırlarında bilinen ilk teşkilatlı Türk devleti Asya Hun Devleti'dir (başkenti Ötüken). Mete Han onlu ordu sistemini kurmuştur. I. Göktürk Devleti Türk adıyla kurulan ilk devlettir; II. Göktürk döneminde Orhun Abideleri dikilmiş, Uygurlar ise yerleşik hayata geçen ilk Türk devleti olmuştur."),
        ("İslamiyet Öncesi Türk Tarihi", "İlteriş Kağan (Kutluk Kağan) kimdir?",
         "İlteriş Kağan (Kutluk Kağan), Çin esaretine son vererek 682 yılında II. Göktürk (Kutluk) Devleti'ni kuran ve Türk boylarını yeniden bir araya getiren kağandır.",
         "630 yılında I. Göktürk Devleti'nin Çin hakimiyetine girmesinin ardından 50 yıllık esaret dönemini sona erdiren Kutluk Kağan, 'devleti derleyen ve toparlayan' anlamına gelen İlteriş unvanını almıştır. Veziri Tonyukuk ile birlikte devleti güçlendirmiş, sonrasında oğulları Bilge Kağan ve Kültigin döneminde Orhun Abideleri dikilmiştir."),
        ("İslamiyet Öncesi Türk Tarihi", "Bumin Kağan ve Mete Han kimlerdir?",
         "Mete Han Asya Hun Devleti'ne en parlak dönemini yaşatan ve onlu ordu sistemini kuran hükümdardır; Bumin Kağan ise 552'de 'Türk' adıyla kurulan ilk devlet olan I. Göktürk Devleti'nin kurucusudur.",
         "Asya Hun hükümdarı Mete Han döneminde Çin vergiye bağlanmış ve Türk boyları ilk kez tek çatı altında toplanmıştır. Bumin Kağan ise Avar egemenliğine son vererek 552 yılında Ötüken merkezli I. Göktürk Kağanlığı'nı kurmuştur."),
        ("İslamiyet Öncesi Türk Tarihi", "Orhun Abideleri nedir ve kimin adına dikilmiştir?",
         "Orhun Abideleri (Orhun Yazıtları), II. Göktürk (Kutluk) Devleti döneminde Vezir Tonyukuk, Kültigin ve Bilge Kağan adına Göktürk alfabesiyle dikilen Türk tarihinin ilk yazılı belgeleridir.",
         "VIII. yüzyılda dikilen Orhun Abideleri siyasetname niteliği taşır; Türk devlet geleneği, kağanın halka karşı sorumlulukları ve bağımsızlık bilinci üzerine temel kaynaklardır."),
        ("İslamiyet Öncesi Türk Tarihi", "Bilge Kağan ve Kültigin kimdir?",
         "Bilge Kağan II. Göktürk (Kutluk) Devleti'nin en parlak dönemini yaşatan hükümdarıdır; kardeşi Kültigin ile devleti yönetmiş ve Vezir Tonyukuk ile birlikte Orhun Abideleri'ni diktirmiştir.",
         "İlteriş (Kutluk) Kağan'ın oğulları olan Bilge Kağan ve başkomutan Kültigin, II. Göktürk Devleti'nde Türk boylarını birleştirmiş, Çin'e karşı başarılı seferler düzenlemiş ve Türk tarihinin ilk yazılı anıtları olan Orhun Yazıtları'nda gelecek nesillere öğütler bırakmışlardır."),
        ("Osmanlı Yükselme Dönemi", "İstanbul ne zaman fethedildi ve önemi nedir?",
         "İstanbul, 29 Mayıs 1453 tarihinde Fatih Sultan Mehmet (II. Mehmet) komutasındaki Osmanlı ordusu tarafından fethedilmiştir.",
         "6 Nisan - 29 Mayıs 1453 tarihleri arasındaki kuşatma sonunda gerçekleşen İstanbul'un Fethi ile Bizans İmparatorluğu sona ermiş, Osmanlı Devleti imparatorluk niteliği kazanarak başkent Edirne'den İstanbul'a taşınmış ve Orta Çağ kapanıp Yeni Çağ açılmıştır."),
        ("Kurtuluş Savaşı", "TBMM ne zaman açıldı ve önemi nedir?",
         "Türkiye Büyük Millet Meclisi (TBMM), 23 Nisan 1920 tarihinde Ankara'da açılmıştır.",
         "İstanbul'un işgali ve Mebusan Meclisi'nin dağıtılmasının ardından Mustafa Kemal Paşa'nın çağrısıyla 23 Nisan 1920'de açılan I. TBMM, Kurtuluş Savaşı'nı yöneten kurucu ve olağanüstü yetkili meclis olarak ulusal egemenliği esas almıştır."),
        ("Atatürk İlke ve İnkılapları", "Tevhid-i Tedrisat Kanunu nedir ve ne zaman çıkarılmıştır?",
         "3 Mart 1924 tarihinde çıkarılan Tevhid-i Tedrisat (Öğretimin Birleştirilmesi) Kanunu ile Türkiye'deki tüm eğitim ve öğretim kurumları Milli Eğitim Bakanlığı çatısı altında birleştirilmiştir.",
         "Tevhid-i Tedrisat Kanunu ile medreseler kapatılmış, yabancı ve azınlık okulları devlet denetimine alınmış, böylece eğitimde ikilik ortadan kaldırılarak laik ve çağdaş eğitim sistemine geçilmiştir."),
        ("İlk Türk-İslam Devletleri", "Malazgirt Savaşı nedir ve önemi nedir?",
         "26 Ağustos 1071'de Büyük Selçuklu Sultanı Alparslan'ın Bizans İmparatoru Romen Diyojen'i yendiği Malazgirt Savaşı, Anadolu'nun kapılarını Türklere açan zaferdir.",
         "1071 Malazgirt Zaferi sonrasında Anadolu'da Saltuklular, Mengücekliler, Danişmentliler, Artuklular ve Çaka Beyliği gibi ilk Türk beylikleri kurulmuş ve Anadolu'nun Türkleşme süreci başlamıştır."),
        ("İlk Türk-İslam Devletleri", "Dandanakan Savaşı nedir ve sonuçları nelerdir?",
         "1040 yılında Büyük Selçuklu Devleti (Tuğrul ve Çağrı Beyler) ile Gazneliler (Sultan Mesut) arasında yapılan Dandanakan Savaşı, Büyük Selçuklu Devleti'nin resmen kuruluşunu ve Gaznelilerin yıkılış sürecini başlatmıştır.",
         "1040 Dandanakan Zaferi sonrasında Tuğrul Bey Büyük Selçuklu Sultanı ilan edilmiş, Horasan hakimiyeti Selçuklulara geçmiş ve Türklerin batıya (Anadolu'ya) yönelişi hızlanmıştır."),
        ("İlk Türk-İslam Devletleri", "Talas Savaşı nedir ve önemi nedir?",
         "751 yılında Abbasiler ile Çinliler arasında gerçekleşen Talas Savaşı'nda Karluk Türklerinin Abbasileri desteklemesiyle Çinliler yenilmiş ve Türkler kitleler halinde İslamiyet'i benimsemeye başlamıştır.",
         "751 Talas Savaşı sonrasında Orta Asya'nın Çin egemenliğine girmesi önlenmiş, Türk-İslam tarihi başlamış ve kağıt-matbaa teknikleri Çin dışına yayılmıştır."),
        ("İlk Türk-İslam Devletleri", "Pasinler ve Katvan Savaşları nelerdir?",
         "1048 Pasinler Savaşı Büyük Selçukluların Bizans ile yaptığı ilk büyük savaştır; 1141 Katvan Savaşı ise Büyük Selçuklu Devleti'nin Karahitaylara yenilerek yıkılış sürecine girmesine yol açan savaştır.",
         "Pasinler Zaferi Anadolu'ya yapılan keşif akınlarını hızlandırmış, 1141 Katvan yenilgisi ise Sultan Sencer dönemindeki merkezi otoriteyi zayıflatmıştır."),
        ("Anadolu Selçuklu Devleti", "Miryokefalon ve Kösedağ Savaşları nelerdir?",
         "1176 Miryokefalon Savaşı'nda II. Kılıç Arslan Bizans'ı yenerek Anadolu'yu kesin Türk yurdu haline getirmiştir; 1243 Kösedağ Savaşı ise Anadolu Selçuklularının Moğollara yenilmesiyle beylikler dönemini başlatmıştır.",
         "Miryokefalon Zaferi 'Anadolu'nun tapusu' olarak bilinir. 1243 Kösedağ yenilgisinin ardından ise Anadolu'da Osmanlı Beyliği'nin de içinde bulunduğu İkinci Beylikler Dönemi ortaya çıkmıştır."),
        ("Osmanlı Duraklama ve Gerileme Dönemi", "Karlofça ve Küçük Kaynarca Antlaşmaları nelerdir?",
         "1699 Karlofça Antlaşması Osmanlı'nın batıda ilk kez büyük toprak kaybettiği antlaşmadır; 1774 Küçük Kaynarca Antlaşması ise Kırım'ın bağımsız olduğu ve Rusya'ya Ortodoksları koruma bahanesinin verildiği ağır antlaşmadır.",
         "1699 Karlofça Antlaşması Gerileme Dönemi'nin başlangıcı kabul edilir. 1774 Küçük Kaynarca ile Osmanlı tarihinde ilk kez savaş tazminatı ödenmiş ve halifelik ilk defa siyasi bir antlaşmada kullanılmıştır."),
        ("Cumhuriyet Dönemi", "Montrö Boğazlar Sözleşmesi nedir ve önemi nedir?",
         "20 Temmuz 1936'da imzalanan Montrö Boğazlar Sözleşmesi ile Lozan'da kurulan uluslararası Boğazlar Komisyonu kaldırılmış ve İstanbul ile Çanakkale Boğazları üzerindeki tam egemenlik Türkiye'ye geçmiştir.",
         "Montrö Sözleşmesi Türkiye'nin II. Dünya Savaşı öncesinde diplomasi yoluyla Boğazları askerleştirme ve savunma hakkını elde ettiği önemli bir dış politika başarısıdır."),
        ("Cumhuriyet Dönemi", "Balkan Antantı ve Sadabat Paktı nedir?",
         "1934 Balkan Antantı (Türkiye, Yunanistan, Yugoslavya, Romanya) Türkiye'nin batı sınırını, 1937 Sadabat Paktı (Türkiye, İran, Irak, Afganistan) ise doğu sınırını güvence altına alan barış ittifaklarıdır.",
         "II. Dünya Savaşı öncesinde Almanya ve İtalya'nın yayılmacı politikalarına karşı Atatürk dönemi dış politikasında bölgesel güvenlik paktları kurulmuştur."),
        ("Cumhuriyet Dönemi", "Terakkiperver Cumhuriyet Fırkası ve Serbest Cumhuriyet Fırkası nedir?",
         "1924'te kurulan Terakkiperver Cumhuriyet Fırkası Türkiye Cumhuriyeti'nin ilk muhalefet partisidir; 1930'da Fethi Okyar tarafından kurulan Serbest Cumhuriyet Fırkası ise ikinci çok partili hayat denemesidir.",
         "Terakkiperver Fırka Şeyh Sait İsyanı sonrası Takrir-i Sükun döneminde kapatılmış, Serbest Cumhuriyet Fırkası ise rejim karşıtı odakların toplanması üzerine kendi kendini feshetmiştir."),
        ("Atatürk İlke ve İnkılapları", "Kabotaj Kanunu ve Türk Medeni Kanunu nelerdir?",
         "1926 Türk Medeni Kanunu aile, miras ve şahitlikte kadın-erkek eşitliğini sağlamış; 1 Temmuz 1926 Kabotaj Kanunu ise Türk karasularında yolcu ve yük taşıma hakkını yalnızca Türk vatandaşlarına vermiştir.",
         "Medeni Kanun Hukuk alanındaki inkılapların ve laikleşmenin temelidir; Kabotaj Kanunu ise Milliyetçilik ve ekonomik bağımsızlık ilkesinin denizcilik alanındaki uygulamasıdır."),
        ("Çağdaş Türk ve Dünya Tarihi", "Truman Doktrini, Marshall Planı ve Bandung Konferansı nelerdir?",
         "1947 Truman Doktrini ve Marshall Planı ABD'nin Soğuk Savaş'ta Türkiye'ye askerî-ekonomik yardım sağladığı girişimlerdir; 1955 Bandung Konferansı ise Bağlantısızlar Hareketi'nin temelini atmıştır.",
         "Türkiye Batı bloğu içerisinde yer alarak 1952 yılında NATO'ya üye olmuştur."),
        ("Osmanlı Kuruluş Dönemi", "Osmanlı ilk padişah kimdir?",
         "Osmanlı Devleti'nin ilk padişahı ve kurucusu Osman Bey'dir (Osman Gazi).",
         "Ertuğrul Gazi'nin oğlu olan Osman Bey, 13. yüzyıl sonlarında Söğüt ve Domaniç çevresinde Osmanlı Beyliği'ni kurmuş, 1302 Koyunhisar (Bafeus) Savaşı ile Bizans'a karşı ilk zaferi kazanmış ve yerine oğlu Orhan Bey geçmiştir."),
        ("Osmanlı Kuruluş Dönemi", "Osmanlı'nın başkenti neresidir?",
         "Osmanlı Devleti'nin başkentleri sırasıyla Söğüt, Bursa (1326), Edirne (1363) ve 1453'ten sonra İstanbul'dur.",
         "Kuruluş döneminde Söğüt ve Domaniç'te teşkilatlanan Osmanlı Beyliği, Orhan Bey döneminde Bursa'yı, I. Murat döneminde Edirne'yi başkent yapmış; Fatih Sultan Mehmet'in 1453'te İstanbul'u fethetmesiyle kalıcı başkent İstanbul olmuştur."),
        ("Cumhuriyet Dönemi", "Türkiye Cumhuriyeti'nin ilk cumhurbaşkanı ve ilk başbakanı kimdir?",
         "29 Ekim 1923'te Cumhuriyet'in ilanıyla Mustafa Kemal Atatürk ilk Cumhurbaşkanı, İsmet İnönü ilk Başbakan, Fethi Okyar ise ilk TBMM Başkanı olmuştur.",
         "Cumhuriyet'in ilanıyla meclis hükümeti sisteminden kabine sistemine geçilmiş ve yürütme yetkisi Cumhurbaşkanı ile Başbakan liderliğindeki Bakanlar Kuruluna verilmiştir."),
        ("Islahatlar ve Tanzimat", "Lale Devri nedir ve başlıca yenilikleri nelerdir?",
         "Lale Devri (1718 Pasarofça Antlaşması – 1730 Patrona Halil İsyanı), III. Ahmed ve Sadrazam Nevşehirli Damat İbrahim Paşa döneminde Batı örnek alınarak kültür, sanat ve teknik alanda ilk sivil ıslahatların yapıldığı dönemdir.",
         "Bu dönemde İbrahim Müteferrika ve Sait Efendi ilk Türk matbaasını kurmuş, çiçek aşısı uygulanmış, itfaiye (Tulumbacılar Ocağı) oluşturulmuş ve Avrupa'ya geçici elçilikler (Yirmisekiz Mehmet Çelebi) gönderilmiştir."),
        ("Kurtuluş Savaşı", "Kütahya-Eskişehir Savaşları kimlerle yapıldı ve sonuçları nelerdir?",
         "Kütahya-Eskişehir Savaşları (10-24 Temmuz 1921), Batı Cephesi'nde İsmet İnönü komutasındaki TBMM düzenli ordusu ile Yunanistan ordusu arasında yapılmıştır.",
         "Türk ordusunun taktik gereği Sakarya Nehri'nin doğusuna çekildiği bu muharebeler sonrasında TBMM tarafından Mustafa Kemal Paşa'ya Başkomutanlık yetkisi verilmiş ve ordu ihtiyacını karşılamak üzere Tekalif-i Milliye Emirleri çıkarılmıştır."),
        ("Kurtuluş Savaşı", "I. ve II. İnönü Savaşları kimlerle yapıldı ve önemi nedir?",
         "I. ve II. İnönü Savaşları (Ocak ve Mart 1921), Batı Cephesi'nde İsmet İnönü komutasındaki düzenli Türk ordusu tarafından Yunanistan'a karşı kazanılmıştır.",
         "I. İnönü Zaferi sonrasında 1921 Anayasası (Teşkilat-ı Esasiye) kabul edilmiş, İstiklal Marşı benimsenmiş, Londra Konferansı'na davet gelmiş ve Sovyet Rusya ile Moskova Antlaşması imzalanmıştır."),
        ("Kurtuluş Savaşı", "Kurtuluş Savaşı cepheleri ve savaşılan devletler hangileridir?",
         "Kurtuluş Savaşı'nda Doğu Cephesi'nde Ermenistan'a (Kazım Karabekir), Güney Cephesi'nde Fransa ve Ermeni çetelerine (Kuva-yı Milliye), Batı Cephesi'nde ise Yunanistan'a karşı mücadele edilmiştir.",
         "Doğu Cephesi Gümrü Antlaşması ile, Güney Cephesi 1921 Ankara Antlaşması ile, Batı Cephesi ise Büyük Taarruz'un ardından Mudanya Ateşkesi ve Lozan Barış Antlaşması ile sonuçlanmıştır."),
        ("Kurtuluş Savaşı", "Büyük Taarruz ve Başkomutanlık Meydan Muharebesi ne zaman yapıldı?",
         "26 Ağustos 1922'de Mustafa Kemal Paşa komutasında başlayan Büyük Taarruz (30 Ağustos Başkomutanlık Meydan Muharebesi), Yunan ordusunun yenilgisi ve 9 Eylül 1922'de İzmir'in kurtarılmasıyla sonuçlanmıştır.",
         "Büyük Taarruz sonrasında 11 Ekim 1922'de Mudanya Ateşkes Antlaşması imzalanarak İstanbul, Boğazlar ve Doğu Trakya savaşsız kurtarılmıştır."),
        ("Birinci Dünya Savaşı", "I. Dünya Savaşı'nda Osmanlı Devleti hangi cephelerde savaştı?",
         "Osmanlı Devleti I. Dünya Savaşı'nda taarruz cepheleri olan Kafkas ve Kanal; savunma cepheleri olan Çanakkale, Irak, Suriye-Filistin ve Hicaz-Yemen; ayrıca müttefiklerine yardım amaçlı Galiçya, Makedonya ve Romanya cephelerinde savaşmıştır.",
         "Bu cepheler içinde kesin zafer kazanılan tek cephe Çanakkale Cephesi'dir. Çanakkale zaferi savaşın süresini uzatmış ve Mustafa Kemal'in tanınmasını sağlamıştır."),
        ("Trablusgarp ve Balkan Savaşları", "Trablusgarp ve Balkan Savaşları kimlerle yapıldı ve sonuçları nelerdir?",
         "Trablusgarp Savaşı (1911-1912) İtalya'ya karşı yapılıp Uşi Antlaşması ile sonuçlanmış; I. ve II. Balkan Savaşları (1912-1913) ise Yunanistan, Bulgaristan, Sırbistan ve Karadağ'a karşı yürütülmüştür.",
         "Trablusgarp Savaşı'nda Mustafa Kemal Derne ve Tobruk'ta gönüllü görev almıştır. Balkan Savaşları sonucunda Osmanlı Devleti Balkan topraklarının büyük kısmını kaybetmiş, II. Balkan Savaşı sonunda Edirne ve Kırklareli geri alınmıştır."),
        ("Anadolu Selçuklu Devleti", "Anadolu Selçuklu Devleti'nin tarihteki önemi nedir?",
         "1077'de Süleyman Şah tarafından İznik merkezli kurulan Anadolu (Türkiye) Selçuklu Devleti, 1176 Miryokefalon Zaferi ile Anadolu'yu kesin olarak Türk yurdu haline getirmiştir.",
         "Anadolu Selçuklu Devleti Haçlı Seferlerine karşı Anadolu'yu savunmuş, Alaeddin Keykubad döneminde ticaret yolları ve kervansaraylarla zirveye ulaşmış, 1243 Kösedağ Savaşı sonrası Moğol hakimiyetine girerek Anadolu beylikler döneminin başlamasına zemin hazırlamıştır."),
        ("Osmanlı Kuruluş Dönemi", "Osmanlı Devleti nasıl kuruldu?",
         "Osmanlı Beyliği, 13. yüzyılın sonlarında Osman Bey önderliğinde Söğüt ve Domaniç çevresinde Bizans sınırında uç beyliği olarak kurulmuştur.",
         "Osmanlı Beyliği'nin hızlı büyümesinde Bizans sınırındaki stratejik konumu, Bizans'taki taht kavgaları, gaza ve cihat anlayışı, Ahilerin desteği ile Rumeli'de uygulanan iskan ve istimalet (hoşgörü) politikaları etkili olmuştur. İlk başkentleri sırasıyla Söğüt, Bursa ve Edirne'dir."),
        ("Islahatlar ve Tanzimat", "Tanzimat Fermanı nedir ve ne zaman ilan edilmiştir?",
         "Tanzimat Fermanı (Gülhane Hatt-ı Hümayunu), 3 Kasım 1839'da Sultan Abdülmecid döneminde Mustafa Reşit Paşa tarafından okunan, kanun üstünlüğünü ve tüm tebaanın can, mal, namus güvenliğini tanıyan belgedir.",
         "1839 Tanzimat Fermanı ile Osmanlı tarihinde ilk kez padişah kendi iradesinin üzerinde kanun gücünün varlığını kabul etmiştir. Vergi ve askerlikte adalet, açık yargılama ve mülkiyet güvencesi getirilerek devletin dağılması önlenmeye çalışılmıştır."),
        ("Birinci Dünya Savaşı", "Mondros Ateşkes Antlaşması'nın sonuçları nelerdir?",
         "30 Ekim 1918'de imzalanan Mondros Ateşkes Antlaşması ile Osmanlı Devleti fiilen sona ermiş; 7. maddeyle İtilaf Devletlerine güvenliklerini tehdit altında gördükleri her yeri işgal etme hakkı tanınmıştır.",
         "Mondros Ateşkesi sonrasında Osmanlı ordusu terhis edilmiş, haberleşme ve ulaşım hatları İtilaf kontrolüne geçmiş, Anadolu'da işgaller başlamış ve halkın Kuva-yı Milliye direnişini başlatmasına yol açmıştır. 24. madde ise Doğu Anadolu'da Ermeni devleti kurulmasına zemin hazırlamayı amaçlamıştır."),
        ("Cumhuriyet Dönemi", "Cumhuriyet ne zaman ilan edildi?",
         "Türkiye Büyük Millet Meclisi tarafından 29 Ekim 1923 tarihinde Cumhuriyet ilan edilmiş ve Mustafa Kemal Paşa ilk Cumhurbaşkanı seçilmiştir.",
         "1923 sonbaharındaki hükümet bunalımını aşmak ve devletin rejimini netleştirmek amacıyla 29 Ekim 1923'te anayasa değişikliği yapılarak Türkiye Devleti'nin hükümet şeklinin Cumhuriyet olduğu kabul edilmiş ve meclis hükümeti sisteminden kabine sistemine geçilmiştir."),
        ("Atatürk İlke ve İnkılapları", "Atatürk ilkeleri nelerdir?",
         "Atatürk'ün 6 temel ilkesi Cumhuriyetçilik, Milliyetçilik, Halkçılık, Devletçilik, Laiklik ve İnkılapçılık'tır.",
         "1937 yılında 1924 Anayasası'na eklenen altı ilke birbirini tamamlar: Cumhuriyetçilik ulusal egemenliği, Milliyetçilik ulusal birliği, Halkçılık eşitliği, Devletçilik planlı ekonomik kalkınmayı, Laiklik din ve devlet işlerinin ayrılığını ve akılcılığı, İnkılapçılık ise sürekli çağdaşlaşmayı esas alır."),
        ("Çağdaş Türk ve Dünya Tarihi", "Türkiye NATO'ya ne zaman ve neden üye olmuştur?",
         "Türkiye, II. Dünya Savaşı sonrası Sovyet tehdidine karşı Batı bloğunda güvenlik sağlamak ve 1950 Kore Savaşı'na asker göndermesinin ardından 18 Şubat 1952'de NATO'ya üye olmuştur.",
         "Soğuk Savaş döneminde Truman Doktrini ve Marshall Planı ile Batı ittifakına yaklaşan Türkiye, Kore Savaşı'na tugay göndererek ittifaka katkısını göstermiş ve Yunanistan ile birlikte 1952 yılında NATO'ya kabul edilmiştir."),
    ]

    manual_records = []
    for idx, (topic_name, q, ans, ctx) in enumerate(curated_pairs, start=1):
        manual_records.append({
            "id": f"manual_{idx}",
            "source": "KPSS Müfredat Bilgi Havuzu",
            "topic": topic_name,
            "question": q,
            "context": ctx,
            "answer": ans,
        })

    # kpss_history.json alt başlıklarından da standart soru-cevap kayıtları üret
    for t in kb.get("topics", []):
        mapped_topic = topic_map_14.get(t["id"], t["title"])
        manual_records.append({
            "id": f"kb_{t['id']}",
            "source": "KPSS Müfredat Bilgi Havuzu",
            "topic": mapped_topic,
            "question": f"{t['title']} hakkında genel bilgi ve özet nedir?",
            "context": t["detailed_explanation"],
            "answer": t["summary"],
        })
        for s_idx, sub in enumerate(t.get("subtopics", []), start=1):
            manual_records.append({
                "id": f"kb_{t['id']}_{s_idx}",
                "source": "KPSS Müfredat Bilgi Havuzu",
                "topic": mapped_topic,
                "question": f"{sub['title']} nedir ve önemi nedir?",
                "context": sub["detailed_explanation"],
                "answer": sub["summary"],
            })

    # questions.json içindeki 40 KPSS sorusunu da referans QA çifti olarak ekle
    if config.QUESTIONS_PATH.exists():
        with open(config.QUESTIONS_PATH, "r", encoding="utf-8") as fq:
            q_items = json.load(fq).get("questions", [])
        for qitem in q_items:
            correct_key = qitem["correct_answer"]
            correct_txt = qitem["options"][correct_key]
            manual_records.append({
                "id": f"kpss_q_{qitem['id']}",
                "source": "KPSS Müfredat Bilgi Havuzu",
                "topic": qitem["topic_name"],
                "question": qitem["question"],
                "context": qitem["explanation"],
                "answer": f"{correct_txt}. {qitem['explanation']}",
            })

    # 3. Karşılaştırma, neden-sonuç ve kronoloji sentez kayıtlarını (kpss_synthesis_qa.json) dahil et
    synth_path = config.DATA_DIR / "kpss_synthesis_qa.json"
    if synth_path.exists():
        with open(synth_path, "r", encoding="utf-8") as fs:
            synth_items = json.load(fs)
        seen_synth = {m["question"].strip().lower() for m in manual_records}
        for sitem in synth_items:
            if sitem["question"].strip().lower() not in seen_synth:
                manual_records.append(sitem)
                seen_synth.add(sitem["question"].strip().lower())

    with open(MANUAL_QA_PATH, "w", encoding="utf-8") as f:
        json.dump(manual_records, f, ensure_ascii=False, indent=2)
    return manual_records


def prepare_all_datasets() -> Dict:
    """Tüm veri setlerini temizler, birleştirir, raporlar ve ortak JSON dosyasına kaydeder."""
    period_lookup = _load_okanvk_period_lookup()

    raw_tquad = _load_tquad_records()
    raw_turhist, non_tr_filtered = _load_turhistquad_records(period_lookup)
    raw_nutuk = _load_nutuk_records()

    stats = {
        "sources": {
            "TurHistQuAD": {
                "origin_url": "https://huggingface.co/datasets/asparius/TurHistQuAD (Kaynak: https://github.com/okanvk/Turkish-Reading-Comprehension-Question-Answering-Dataset)",
                "license": "MIT License (okanvk deposunda doğrulandı)",
                "raw_loaded": len(raw_turhist) + non_tr_filtered,
                "non_turkish_squad_filtered": non_tr_filtered,
                "empty_or_invalid_removed": 0,
                "duplicates_removed": 0,
                "kept_after_cleaning": 0,
            },
            "Nutuk Q&A": {
                "origin_url": "https://huggingface.co/datasets/erenfazlioglu/nutuk-soru-ve-cevaplar-veriseti",
                "license": "Apache 2.0",
                "raw_loaded": len(raw_nutuk),
                "non_turkish_squad_filtered": 0,
                "empty_or_invalid_removed": 0,
                "duplicates_removed": 0,
                "kept_after_cleaning": 0,
            },
            "TQuAD": {
                "origin_url": "https://github.com/TQuad/turkish-nlp-qa-dataset",
                "license": "Açık kaynak paylaşım (GitHub deposunda ayrı LICENSE dosyası bulunmamaktadır; TEKNOFEST 2018 yarışma veri seti)",
                "raw_loaded": len(raw_tquad),
                "non_turkish_squad_filtered": 0,
                "empty_or_invalid_removed": 0,
                "duplicates_removed": 0,
                "kept_after_cleaning": 0,
            },
        }
    }

    # Önce TQuAD (bilim tarihi özgün etiketiyle), sonra TurHistQuAD (Osmanlı kalanları), sonra Nutuk Q&A
    ordered_raw = raw_tquad + raw_turhist + raw_nutuk

    seen_qa_keys = set()
    unified_external: List[Dict] = []

    for rec in ordered_raw:
        src = rec["source"]
        q = rec["question"]
        ctx = rec["context"]
        ans = rec["answer"]

        if not q or not ans or len(q) < 6 or len(ans) < 1:
            stats["sources"][src]["empty_or_invalid_removed"] += 1
            continue

        dedup_key = (normalize_for_dedup(q), normalize_for_dedup(ans))
        if not dedup_key[0] or dedup_key in seen_qa_keys:
            stats["sources"][src]["duplicates_removed"] += 1
            continue
        seen_qa_keys.add(dedup_key)

        topic = classify_kpss_topic(q, ctx, ans, src, period_hint=rec.get("period_hint"))
        stats["sources"][src]["kept_after_cleaning"] += 1

        unified_external.append({
            "id": len(unified_external) + 1,
            "source": src,
            "topic": topic,
            "question": q,
            "context": ctx if ctx else ans,
            "answer": ans,
        })

    # Manuel KPSS müfredat destek kayıtlarını da ekle (ayrı kaynak adıyla)
    manual_records = build_manual_kpss_supplement()
    all_records = list(unified_external)
    for m in manual_records:
        all_records.append({
            "id": len(all_records) + 1,
            "source": m["source"],
            "topic": m["topic"],
            "question": clean_text(m["question"]),
            "context": clean_text(m["context"]),
            "answer": clean_text(m["answer"]),
        })

    # Sıkıştırılmış ortak JSON dosyasına kaydet
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(UNIFIED_QA_PATH, "wt", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False)

    # 14 KPSS konusu kapsama raporu (yalnızca harici veri setleri vs manuel destekli toplam)
    ext_topic_counts = Counter(r["topic"] for r in unified_external)
    total_topic_counts = Counter(r["topic"] for r in all_records)

    coverage_rows = []
    missing_or_weak_external = []
    for topic in KPSS_TOPICS_14:
        ext_cnt = ext_topic_counts.get(topic, 0)
        tot_cnt = total_topic_counts.get(topic, 0)
        if ext_cnt >= 200:
            status = "Yeterli (Dış Veri Seti)"
        elif ext_cnt > 0:
            status = "Kısmi / Az Sayıda Kayıt"
            missing_or_weak_external.append(topic)
        else:
            status = "Dış Veri Setlerinde Yok (Manuel Müfredat ile Desteklendi)"
            missing_or_weak_external.append(topic)
        coverage_rows.append({
            "topic": topic,
            "external_dataset_count": ext_cnt,
            "manual_kpss_count": tot_cnt - ext_cnt,
            "total_count": tot_cnt,
            "external_coverage_status": status,
        })

    # TQuAD genel bilim tarihi gibi ek etiket varsa rapora ekle
    extra_topics = {
        k: v for k, v in ext_topic_counts.items() if k not in KPSS_TOPICS_14
    }

    cleaning_report = {
        "total_raw_records": sum(s["raw_loaded"] for s in stats["sources"].values()),
        "total_external_cleaned": len(unified_external),
        "total_manual_supplement": len(manual_records),
        "total_unified_records": len(all_records),
        "unified_file_size_kb": round(UNIFIED_QA_PATH.stat().st_size / 1024, 1),
        "sources": stats["sources"],
        "notes": [
            "TQuAD ve TurHistQuAD veri setleri arasında TEKNOFEST 2018 kaynaklı yoğun soru çakışması tespit edilip yinelenen kayıtlar ayıklandı.",
            "TurHistQuAD içindeki SQuAD v1.1 hex-ID'li 126 adet dünya/Batı tarihi çeviri kaydı KPSS Tarih kapsamı dışında olduğu için filtrelendi.",
            "Veri temizleme sürecinde tüm metinler Unicode NFC standardına getirildi, HTML kaçışları ve gereksiz boşluklar temizlendi.",
        ],
    }

    coverage_report = {
        "kpss_14_topics": coverage_rows,
        "extra_external_categories": extra_topics,
        "topics_needing_manual_expansion": missing_or_weak_external,
        "manual_file_path": str(MANUAL_QA_PATH.relative_to(config.BASE_DIR)),
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLEANING_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, ensure_ascii=False, indent=2)
    with open(COVERAGE_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(coverage_report, f, ensure_ascii=False, indent=2)

    print("=== VERİ TEMİZLEME VE BİRLEŞTİRME ÖZETİ ===")
    print(f"Ham toplam kayıt       : {cleaning_report['total_raw_records']}")
    print(f"Temiz dış veri kaydı   : {cleaning_report['total_external_cleaned']}")
    print(f"Manuel müfredat desteği: {cleaning_report['total_manual_supplement']}")
    print(f"Ortak veri seti toplam : {cleaning_report['total_unified_records']} ({cleaning_report['unified_file_size_kb']} KB)")
    for sname, sinfo in cleaning_report["sources"].items():
        print(f"  - {sname}: ham={sinfo['raw_loaded']}, temiz={sinfo['kept_after_cleaning']}, yinelenen={sinfo['duplicates_removed']}, filtrelenen={sinfo['non_turkish_squad_filtered']}")
    print("\n=== 14 KPSS KONUSU KAPSAMI (DIŞ VERİ / TOPLAM) ===")
    for row in coverage_rows:
        print(f"  {row['topic']:38s} | Dış: {row['external_dataset_count']:5d} | Toplam: {row['total_count']:5d} | {row['external_coverage_status']}")
    print("  Ek kategori:", extra_topics)
    return cleaning_report


if __name__ == "__main__":
    prepare_all_datasets()
