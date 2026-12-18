"""
KPSS Derin Öğrenme Tabanlı Chatbot Servisi (Niyet Sınıflandırma + Anlamsal QA Eşleştirme).

Çalışma Prensibi:
1. PyTorch BiGRU Niyet Sınıflandırıcı (IntentPredictor) ile kullanıcının sohbet niyetini belirler.
2. Tarih bilgi sorularında PyTorch BiGRU Çapraz-Dikkat QA Eşleştirici (QASemanticPredictor)
   üzerinden 22.200+ birleşik KPSS Tarih kaydı arasında sıralama yapar ve güven skoru üretir.
3. Cevabı yalnızca veri setindeki doğrulanmış bağlam ve cevap üzerinden oluşturur;
   KPSS konusunu, veri kaynağını, güven skorunu ve ilgili soruları döndürür.
4. Güven skoru düşükse kesin cevap uydurmaz; soruyu farklı şekilde sormasını önerir.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

import config
from backend.quiz_service import QuizService
from database.db_manager import DatabaseManager
from model.predict import IntentPredictor
from model.qa_predictor import QASemanticPredictor
from model.rag_retriever import HybridRAGRetriever, detect_query_type
from model.vocabulary import turkish_lower


class ChatbotService:
    """Niyet Sınıflandırıcı + BiGRU Semantic QA Eşleştirici orkestrasyon servisi."""

    INTENT_TO_TOPIC_IDS = {
        "osmanli_tarihi": ["osmanli_tarihi", "osmanli_kultur_medeniyet"],
        "inkilap_tarihi": ["kurtulus_savasi", "ataturk_ilke_inkilap"],
        "cumhuriyet_tarihi": ["cumhuriyet_donemi"],
        "tarih_konusu": ["islamiyet_oncesi", "ilk_turk_islam", "cagdas_turk_dunya"],
    }

    # 14 KPSS Tarih başlığından mevcut 8 quiz modülü ID'sine eşleme (test önerisi için)
    TOPIC_14_TO_QUIZ_ID = {
        "İslamiyet Öncesi Türk Tarihi": "islamiyet_oncesi",
        "İlk Türk-İslam Devletleri": "ilk_turk_islam",
        "Anadolu Selçuklu Devleti": "ilk_turk_islam",
        "Osmanlı Kuruluş Dönemi": "osmanli_tarihi",
        "Osmanlı Yükselme Dönemi": "osmanli_tarihi",
        "Osmanlı Duraklama ve Gerileme Dönemi": "osmanli_tarihi",
        "Islahatlar ve Tanzimat": "osmanli_tarihi",
        "Trablusgarp ve Balkan Savaşları": "osmanli_tarihi",
        "Birinci Dünya Savaşı": "kurtulus_savasi",
        "Osmanlı Kültür ve Medeniyeti": "osmanli_kultur_medeniyet",
        "Kurtuluş Savaşı": "kurtulus_savasi",
        "Atatürk İlke ve İnkılapları": "ataturk_ilke_inkilap",
        "Cumhuriyet Dönemi": "cumhuriyet_donemi",
        "Çağdaş Türk ve Dünya Tarihi": "cagdas_turk_dunya",
    }

    def __init__(
        self,
        db: DatabaseManager,
        quiz_service: QuizService,
        qa_predictor: Optional[QASemanticPredictor] = None,
        rag_retriever: Optional[HybridRAGRetriever] = None,
    ):
        self.db = db
        self.quiz_service = quiz_service
        self.predictor = IntentPredictor()
        self.rag_retriever = rag_retriever if rag_retriever is not None else HybridRAGRetriever()
        self.qa_predictor = qa_predictor

        with open(config.INTENTS_PATH, "r", encoding="utf-8") as f:
            intents_json = json.load(f)
        self.intent_responses: Dict[str, List[str]] = {
            item["intent"]: item["responses"] for item in intents_json["intents"]
        }
        self.topics = self.quiz_service.topics

    @staticmethod
    def _extract_mcq_choice(message: str) -> Optional[str]:
        """Mesaj yalnızca bir şık cevabıysa (ör. 'A', 'B şıkkı') şık harfini döndürür."""
        cleaned = turkish_lower(message).strip()
        cleaned = re.sub(r"[^\w\sçğıöşü]", " ", cleaned).strip()
        patterns = [
            r"^([abcde])$",
            r"^([abcde])\s*(?:şıkkı|sikki|secenegi|seçeneği)$",
            r"^(?:cevap|cevabım|cevabim|yanıt|yanıtım|seçimim)\s*([abcde])$",
        ]
        for pat in patterns:
            m = re.match(pat, cleaned)
            if m:
                return m.group(1).upper()
        return None

    def _match_kb_topic_and_subtopic(
        self,
        message: str,
        preferred_topic_ids: Optional[List[str]] = None,
    ) -> Tuple[Optional[Dict], Optional[Dict], int]:
        """Konu anlatımı taleplerinde kpss_history.json başlıklarını eşleştirir."""
        norm_msg = turkish_lower(message)
        best_topic = None
        best_subtopic = None
        best_score = 0

        candidate_topics = self.topics
        if preferred_topic_ids:
            filtered = [t for t in self.topics if t["id"] in preferred_topic_ids]
            if filtered:
                candidate_topics = filtered + [t for t in self.topics if t["id"] not in preferred_topic_ids]

        for topic in candidate_topics:
            topic_score = 0
            for kw in topic.get("keywords", []):
                if kw in norm_msg:
                    topic_score += 2 if " " in kw else 1

            sub_best = None
            sub_best_score = 0
            for sub in topic.get("subtopics", []):
                s_score = 0
                for skw in sub.get("keywords", []):
                    if skw in norm_msg:
                        s_score += 3 if " " in skw else 2
                if s_score > sub_best_score:
                    sub_best_score = s_score
                    sub_best = sub

            total_score = topic_score + sub_best_score
            if total_score > best_score:
                best_score = total_score
                best_topic = topic
                best_subtopic = sub_best

        return best_topic, best_subtopic, best_score

    def _grade_active_question(self, session_id: str, question_id: int, choice: str) -> Dict:
        result = self.quiz_service.submit_answer(
            question_id=question_id,
            selected_answer=choice,
            session_id=session_id,
        )
        self.db.update_session_context(
            session_id=session_id,
            active_question_id=None,
            last_question_id=question_id,
            last_topic_id=result["topic_id"],
        )

        if result["is_correct"]:
            reply = (
                f"Doğru cevap! ({choice}) {result['correct_option_text']}\n\n"
                f"Açıklama: {result['explanation']}\n\n"
                "İstersen 'Bir soru daha sor' yazarak devam edebilir veya bu konuyu daha detaylı inceleyebiliriz."
            )
        else:
            reply = (
                f"Maalesef yanlış cevap. Senin seçimin: {choice}, Doğru cevap: {result['correct_answer']} ({result['correct_option_text']}).\n\n"
                f"Açıklama: {result['explanation']}\n\n"
                "İstersen 'Bunu biraz daha açıklar mısın?' diyerek konuyu pekiştirebilir veya yeni bir soru isteyebilirsin."
            )

        return {
            "reply": reply,
            "intent": "cevap_kontrolu",
            "confidence": 1.0,
            "is_confident": True,
            "topic": result["topic_name"],
            "topic_id": result["topic_id"],
            "source": "KPSS Tarih Soru Bankası",
            "context": result["explanation"],
            "related_questions": [],
            "question_card": None,
        }

    def _handle_follow_up_explanation(self, session_id: str, session: Dict) -> Dict:
        """'Bunu biraz daha açıklar mısın?' taleplerini son mesaj veya aktif soru üzerinden yanıtlar."""
        last_q_id = session.get("active_question_id") or session.get("last_question_id")
        last_topic_id = session.get("last_topic_id")
        last_subtopic_title = session.get("last_subtopic_title")

        # Eğer önceki bot mesajında bir QA bağlamı varsa doğrudan o tarihsel bağlamı genişlet
        recent_msgs = self.db.get_chat_messages(session_id)
        for m in reversed(recent_msgs):
            if m["role"] == "bot" and m.get("metadata"):
                meta = m["metadata"]
                if meta.get("context") and not meta.get("question_card"):
                    return {
                        "reply": (
                            f"Elbette! Önceki yanıtın yer aldığı tarihsel bağlamı paylaşıyorum:\n\n"
                            f"{meta['context']}"
                        ),
                        "topic": meta.get("topic") or "KPSS Tarih",
                        "topic_id": last_topic_id,
                        "source": meta.get("source") or "Veri Seti Bağlamı",
                        "context": meta.get("context"),
                        "related_questions": meta.get("related_questions") or [],
                    }

        if last_q_id and not last_subtopic_title:
            q = self.quiz_service.get_question(int(last_q_id))
            if q:
                topic = self.quiz_service.get_topic(q["topic_id"])
                extra = f"\n\nİlgili Konu Özeti: {topic['summary']}" if topic else ""
                return {
                    "reply": (
                        f"Elbette! Son soru üzerinden ayrıntılı açıklama:\n\n"
                        f"Soru: {q['question']}\n"
                        f"Doğru Cevap: {q['correct_answer']} ({q['options'][q['correct_answer']]})\n"
                        f"Açıklama: {q['explanation']}{extra}"
                    ),
                    "topic": q["topic_name"],
                    "topic_id": q["topic_id"],
                    "source": "KPSS Müfredat Bilgi Havuzu",
                    "context": q["explanation"],
                    "related_questions": [],
                }

        if last_topic_id:
            topic = self.quiz_service.get_topic(last_topic_id)
            if topic:
                if last_subtopic_title:
                    for sub in topic.get("subtopics", []):
                        if sub["title"] == last_subtopic_title:
                            points = "\n".join(f"• {kp}" for kp in topic.get("key_points", [])[:3])
                            return {
                                "reply": (
                                    f"Elbette! {sub['title']} konusunu biraz daha açayım:\n\n"
                                    f"{sub['detailed_explanation']}\n\n"
                                    f"Hatırlanması Gerekenler:\n{points}"
                                ),
                                "topic": topic["title"],
                                "topic_id": topic["id"],
                                "source": "KPSS Müfredat Bilgi Havuzu",
                                "context": sub["detailed_explanation"],
                                "related_questions": [],
                            }

                points = "\n".join(f"• {kp}" for kp in topic.get("key_points", []))
                return {
                    "reply": (
                        f"Elbette! {topic['title']} konusunu daha ayrıntılı açıklayayım:\n\n"
                        f"{topic['detailed_explanation']}\n\n"
                        f"Önemli KPSS Notları:\n{points}"
                    ),
                    "topic": topic["title"],
                    "topic_id": topic["id"],
                    "source": "KPSS Müfredat Bilgi Havuzu",
                    "context": topic["detailed_explanation"],
                    "related_questions": [],
                }

        return {
            "reply": (
                "Elbette yardımcı olmak isterim, ancak şu an sohbet geçmişinde açıklayacağım bir konu veya soru görünmüyor. "
                "Hangi KPSS Tarih konusunu veya sorusunu açıklamamı istersin?"
            ),
            "topic": "Genel",
            "topic_id": None,
            "source": "Sistem",
            "context": None,
            "related_questions": [
                "Osmanlı Devleti nasıl kuruldu?",
                "Tanzimat Fermanı nedir?",
                "Cumhuriyet ne zaman ilan edildi?",
            ],
        }

    def _handle_quiz_request(self, session_id: str, session: Dict, message: str) -> Dict:
        matched_topic, _, score = self._match_kb_topic_and_subtopic(message)
        topic_id = matched_topic["id"] if (matched_topic and score > 0) else session.get("last_topic_id")

        exclude = [session["last_question_id"]] if session.get("last_question_id") else None
        question = self.quiz_service.get_random_question(topic_id=topic_id, exclude_ids=exclude)
        if not question:
            return {
                "reply": "Şu anda uygun soru bulunamadı.",
                "topic": "Genel",
                "topic_id": topic_id,
                "source": "KPSS Tarih Soru Bankası",
                "question_card": None,
            }

        q_id = int(question["id"])
        self.db.update_session_context(
            session_id=session_id,
            last_topic_id=question["topic_id"],
            last_subtopic_title=None,
            active_question_id=q_id,
            last_question_id=q_id,
        )

        options_text = "\n".join(f"{k}) {v}" for k, v in question["options"].items())
        reply = (
            f"[{question['topic_name']} - {question['difficulty']}]\n"
            f"{question['question']}\n\n"
            f"{options_text}\n\n"
            "Cevabını şık harfiyle (örneğin: A) yazabilir veya 'İpucu verir misin?' diyebilirsin."
        )

        question_card = {
            "id": q_id,
            "topic_id": question["topic_id"],
            "topic_name": question["topic_name"],
            "difficulty": question["difficulty"],
            "question": question["question"],
            "options": question["options"],
        }
        return {
            "reply": reply,
            "topic": question["topic_name"],
            "topic_id": question["topic_id"],
            "source": "KPSS Tarih Soru Bankası",
            "question_card": question_card,
        }

    def _try_dynamic_comparison(self, clean_msg: str) -> Optional[Dict]:
        """İki tarihî olayı/kavramı karşılaştıran sorgular için her iki tarafı ayrı ayrı getirip yapılandırır."""
        norm = turkish_lower(clean_msg)
        m = re.search(
            r"(.+?)\s+(?:ile|ve|vs\.?|karşısında)\s+(.+?)(?:\s+arasındaki|\s+fark|\s+karşılaştır|\s+kıyasla|\?|$)",
            norm,
        )
        if not m:
            return None
        left_term = re.sub(r"\b(arasındaki|farklar|farkları|farkı|nedir|nelerdir)\b", "", m.group(1)).strip(" ,?.-")
        right_term = re.sub(r"\b(arasındaki|farklar|farkları|farkı|nedir|nelerdir)\b", "", m.group(2)).strip(" ,?.-")
        if len(left_term) < 3 or len(right_term) < 3:
            return None

        r_left = self.rag_retriever.retrieve(f"{left_term} nedir", top_k=2)
        r_right = self.rag_retriever.retrieve(f"{right_term} nedir", top_k=2)
        if not (r_left.get("is_confident") and r_right.get("is_confident")):
            return None

        b_left = r_left["best_match"]
        b_right = r_right["best_match"]
        if b_left["chunk_id"] == b_right["chunk_id"]:
            return None

        def _short_body(bm: Dict) -> str:
            txt = bm["answer"] if bm["tier"] == 1 else bm["context"]
            return txt[:480] + ("..." if len(txt) > 480 else "")

        reply = (
            f"### {left_term.title()} ve {right_term.title()} Karşılaştırması\n\n"
            f"**1. {left_term.title()} ({b_left['topic']})**\n{_short_body(b_left)}\n\n"
            f"**2. {right_term.title()} ({b_right['topic']})**\n{_short_body(b_right)}"
        )
        conf = round(min(r_left["confidence"], r_right["confidence"]), 4)
        return {
            "reply": reply,
            "confidence": conf,
            "topic": b_left["topic"],
            "topic_id": b_left.get("topic_id") or self.TOPIC_14_TO_QUIZ_ID.get(b_left["topic"]),
            "source": f"{b_left['source']} + {b_right['source']}" if b_left["source"] != b_right["source"] else b_left["source"],
            "matched_question": f"{b_left['title']} | {b_right['title']}",
            "context": f"{b_left['context']}\n\n{b_right['context']}",
            "related_questions": r_left.get("related_questions", [])[:2] + r_right.get("related_questions", [])[:1],
        }

    def _answer_via_qa_matcher(self, session_id: str, clean_msg: str) -> Optional[Dict]:
        """Yerel Hibrit RAG (BM25 + multilingual-e5-small FAISS + RRF) üzerinden cevap üretir."""
        rag_res = self.rag_retriever.retrieve(clean_msg, top_k=4)
        query_type = rag_res.get("query_type", detect_query_type(clean_msg))

        # Doğrudan hazır karşılaştırma kaydı yoksa iki tarafı ayrı ayrı getirip karşılaştır
        if query_type == "karsilastirma":
            best = rag_res.get("best_match")
            if not best or best.get("chunk_type") != "comparison" or not rag_res.get("is_confident"):
                dyn = self._try_dynamic_comparison(clean_msg)
                if dyn:
                    self.db.update_session_context(
                        session_id=session_id,
                        last_topic_id=dyn["topic_id"],
                        last_subtopic_title=None,
                    )
                    return dyn

        if not rag_res["is_confident"] or not rag_res["best_match"]:
            return None

        match = rag_res["best_match"]
        topic_name = match["topic"]
        quiz_topic_id = match.get("topic_id") or self.TOPIC_14_TO_QUIZ_ID.get(topic_name)

        self.db.update_session_context(
            session_id=session_id,
            last_topic_id=quiz_topic_id,
            last_subtopic_title=None,
        )

        if match["tier"] == 1:
            reply = match["answer"]
            ctx = match["context"]
        else:
            # Harici pasajları (TurHistQuAD, Nutuk, TQuAD) okunaklı Markdown çalışma notu olarak sun
            ctx = match["context"]
            sample_qas = match.get("sample_qas") or []
            concise_ans = ""
            if sample_qas:
                # Kullanıcının sorusuna en yakın örnek QA cevabını öne çıkar
                q_words = set(turkish_lower(clean_msg).split())
                best_sq = max(
                    sample_qas,
                    key=lambda sq: len(q_words & set(turkish_lower(sq["q"]).split())),
                )
                if len(best_sq.get("a", "")) >= 4:
                    concise_ans = best_sq["a"]

            ctx_trimmed = ctx[:650] + ("..." if len(ctx) > 650 else "")
            if concise_ans and len(concise_ans) < 160 and concise_ans not in ctx_trimmed[:180]:
                reply = f"**Öne Çıkan Bilgi:** {concise_ans}\n\n**Tarihsel Bağlam ({topic_name}):**\n{ctx_trimmed}"
            else:
                reply = f"**{topic_name} — Doğrulanmış Tarih Kaynağı:**\n\n{ctx_trimmed}"

        return {
            "reply": reply,
            "confidence": rag_res["confidence"],
            "topic": topic_name,
            "topic_id": quiz_topic_id,
            "source": match["source"],
            "matched_question": match["title"],
            "context": ctx,
            "related_questions": rag_res["related_questions"],
        }

    def start_question_discussion(
        self,
        session_id: str,
        question_id: int,
        selected_answer: str,
    ) -> Dict:
        """
        Test modülünde yanlış yapılan soru için chatbot oturumunu o soruya göre şartlandırır
        (konu, şıklar, yanlış seçilen şık, doğru cevap ve açıklama bağlamını yükler).
        """
        q = self.quiz_service.get_question(int(question_id))
        if not q:
            raise ValueError(f"Soru bulunamadı (ID: {question_id}).")

        sel = selected_answer.strip().upper()
        cor = q["correct_answer"].strip().upper()
        discussion_ctx = {
            "question_id": int(q["id"]),
            "topic_id": q["topic_id"],
            "topic_name": q["topic_name"],
            "question": q["question"],
            "options": q["options"],
            "selected_answer": sel,
            "selected_option_text": q["options"].get(sel, ""),
            "correct_answer": cor,
            "correct_option_text": q["options"].get(cor, ""),
            "hint": q["hint"],
            "explanation": q["explanation"],
        }

        short_q = q["question"][:34] + ("..." if len(q["question"]) > 34 else "")
        self.db.ensure_chat_session(session_id, title=f"Soru #{q['id']}: {short_q}")
        self.db.update_session_context(
            session_id=session_id,
            title=f"Soru #{q['id']}: {short_q}",
            last_topic_id=q["topic_id"],
            last_question_id=int(q["id"]),
            active_question_id=None,
            discussion_context=discussion_ctx,
        )

        # Oturumda henüz açılış mesajı yoksa pedagojik karşılaştırmalı açılış mesajını ekle
        if not self.db.get_chat_messages(session_id):
            opening = (
                f"Bu soruda **{sel}) {discussion_ctx['selected_option_text']}** ile "
                f"**{cor}) {discussion_ctx['correct_option_text']}** arasındaki farkı karıştırmışsın. "
                "Gel, ikisinin arasındaki farkı ve sorunun çözüm mantığını birlikte inceleyelim.\n\n"
                f"**Doğru Cevap:** {cor}) {discussion_ctx['correct_option_text']}\n\n"
                f"**Kısa Açıklama:** {q['explanation']}\n\n"
                "Bu soruyla ilgili şu soruları sorabilirsin:\n"
                f"- *Neden {sel} şıkkı yanlış?*\n"
                f"- *{discussion_ctx['selected_option_text']} ile {discussion_ctx['correct_option_text']} arasındaki fark nedir?*\n"
                "- *KPSS'de bu konu nasıl sorulur?*\n"
                "- *Bu konuyla ilgili başka bir örnek verir misin?*"
            )
            self.db.save_chat_message(
                session_id,
                "bot",
                opening,
                intent="soru_aciklama",
                confidence=1.0,
                metadata={
                    "topic": q["topic_name"],
                    "source": "Soru Odaklı Tartışma Asistanı",
                    "context": q["explanation"],
                    "related_questions": [
                        f"Neden {sel} şıkkı yanlış?",
                        "Aralarındaki fark ne?",
                        "KPSS'de nasıl sorulur?",
                        "Bu konuyla ilgili başka örnek verir misin?",
                    ],
                },
            )
        return discussion_ctx

    def _lookup_option_context(self, option_text: str, topic_name: str) -> Optional[str]:
        """Şıktaki tarihî kavram için Hibrit RAG üzerinden doğrulanmış kısa açıklama getirir."""
        clean_opt = re.sub(r"[^\w\sçğıöşü\-]", " ", option_text).strip()
        if not clean_opt:
            return None
        res = self.rag_retriever.retrieve(f"{clean_opt} nedir {topic_name}", top_k=2)
        if res.get("is_confident") and res.get("best_match"):
            m = res["best_match"]
            txt = m["answer"] if m["tier"] == 1 else m["context"]
            excerpt = txt[:240] + ("..." if len(txt) > 240 else "")
            return f"{excerpt} *(Kaynak: {m['source']})*"
        return None

    def _handle_question_discussion(
        self,
        session_id: str,
        session: Dict,
        clean_msg: str,
        intent: str,
        intent_conf: float,
    ) -> Optional[Dict]:
        """Yanlış yapılan soru bağlamına şartlandırılmış tartışma yanıtı üretir."""
        dc = session.get("discussion_context")
        if not dc:
            return None

        norm = turkish_lower(clean_msg)
        sel = dc["selected_answer"]
        cor = dc["correct_answer"]
        options = dc["options"]
        topic_obj = self.quiz_service.get_topic(dc["topic_id"])

        # Benzer/yeni soru istenirse aynı konudan yeni soru getir ve tartışma modunu temizle
        if intent == "test_isteme" and intent_conf >= 0.50:
            return None

        # Teşekkür / veda ise normal sohbet akışına bırak
        if intent in {"tesekkur", "vedalasma"} and intent_conf >= 0.60:
            return None

        # 1. Tüm şıkları veya belirli şıkları (A-E) soruyorsa
        mentioned_letters = [
            m.upper() for m in re.findall(r"(?<![a-zçğıöşü])([abcde])(?:\s*şıkkı|\s*seçeneği|\))?(?![a-zçğıöşü])", norm)
        ]
        asks_all_options = any(k in norm for k in ["diğer şık", "tüm şık", "bütün şık", "şıklar", "seçenekler", "neden elendi"])
        asks_my_wrong = any(k in norm for k in ["benim", "seçtiğim", "yanlış", "neden a", "neden b", "neden c", "neden d", "neden e", "neden olmadı"])

        if asks_all_options:
            lines = [f"**Soru:** {dc['question']}\n"]
            for letter, opt_txt in options.items():
                if letter == cor:
                    lines.append(f"- **{letter}) {opt_txt}** *(Doğru Cevap)*: {dc['explanation']}")
                else:
                    extra = self._lookup_option_context(opt_txt, dc["topic_name"])
                    tag = " *(Senin seçimin)*" if letter == sel else ""
                    if extra:
                        lines.append(f"- **{letter}) {opt_txt}**{tag}: {extra}")
                    else:
                        lines.append(f"- **{letter}) {opt_txt}**{tag}: Bu sorunun gerektirdiği tarihsel olayı/kavramı karşılamayan çeldirici seçenektir.")
            return {
                "reply": "\n".join(lines),
                "confidence": 0.95,
                "topic": dc["topic_name"],
                "topic_id": dc["topic_id"],
                "source": "Soru Odaklı Tartışma Asistanı",
                "context": dc["explanation"],
                "related_questions": [
                    "Bu konunun kısa özetini ver",
                    "Bu konudan benzer bir soru sor",
                ],
            }

        if mentioned_letters or asks_my_wrong:
            target_letter = mentioned_letters[0] if mentioned_letters else sel
            if target_letter in options:
                target_txt = options[target_letter]
                if target_letter == cor:
                    reply = (
                        f"**{cor}) {target_txt}** bu sorunun **doğru cevabıdır**.\n\n"
                        f"**Gerekçe:** {dc['explanation']}\n\n"
                        f"**Hatırlatma İpucu:** {dc['hint']}"
                    )
                else:
                    extra = self._lookup_option_context(target_txt, dc["topic_name"])
                    extra_block = f"\n\n**Seçtiğin Kavram Hakkında:** {extra}" if extra else ""
                    reply = (
                        f"**{target_letter}) {target_txt}** şıkkının bu soru için yanlış olmasının sebebi:\n\n"
                        f"Soru senden **{dc['question']}** bilgisini istiyor. "
                        f"Doğru cevap olan **{cor}) {dc['correct_option_text']}** şu nedenle doğrudur:\n"
                        f"{dc['explanation']}{extra_block}"
                    )
                return {
                    "reply": reply,
                    "confidence": 0.94,
                    "topic": dc["topic_name"],
                    "topic_id": dc["topic_id"],
                    "source": "Soru Odaklı Tartışma Asistanı",
                    "context": dc["explanation"],
                    "related_questions": [
                        "Diğer şıklar ne anlama geliyor?",
                        "Bu konunun kısa özetini ver",
                        "Bu konudan benzer bir soru sor",
                    ],
                }

        # 1.5 Aralarındaki fark / KPSS'de nasıl sorulur / başka örnek talepleri
        if any(k in norm for k in ["fark", "karşılaştır", "ayıran"]):
            sel_info = self._lookup_option_context(dc["selected_option_text"], dc["topic_name"])
            cor_info = self._lookup_option_context(dc["correct_option_text"], dc["topic_name"])
            reply_lines = [
                f"### {dc['selected_option_text']} ile {dc['correct_option_text']} Arasındaki Fark\n",
                f"- **Senin Seçtiğin ({sel} - {dc['selected_option_text']}):** {sel_info or 'Bu soruda istenen tarihsel gelişmeyle örtüşmeyen çeldirici kavramdır.'}",
                f"- **Doğru Cevap ({cor} - {dc['correct_option_text']}):** {cor_info or dc['explanation']}",
                f"\n**Ayırt Edici KPSS İpucu:** {dc['hint']}",
            ]
            return {
                "reply": "\n".join(reply_lines),
                "confidence": 0.94,
                "topic": dc["topic_name"],
                "topic_id": dc["topic_id"],
                "source": "Soru Odaklı Tartışma Asistanı",
                "context": dc["explanation"],
                "related_questions": [
                    "KPSS'de nasıl sorulur?",
                    "Bu konuyla ilgili başka örnek verir misin?",
                ],
            }

        if any(k in norm for k in ["nasıl sorulur", "başka örnek", "örnek ver", "benzer soru"]):
            other_q = self.quiz_service.get_random_question(
                topic_id=dc["topic_id"],
                exclude_ids=[int(dc["question_id"])],
            )
            kp_block = "\n".join(f"- {kp}" for kp in (topic_obj.get("key_points", [])[:4] if topic_obj else []))
            ex_block = ""
            if other_q:
                ex_block = (
                    f"\n\n**Örnek KPSS Sorusu (#{other_q['id']}):** {other_q['question']}\n"
                    f"*Doğru Cevap:* **{other_q['correct_answer']}) {other_q['options'][other_q['correct_answer']]}** — {other_q['explanation']}"
                )
            return {
                "reply": (
                    f"### {dc['topic_name']} — KPSS Soru Kalıpları\n\n"
                    f"ÖSYM bu ünitede özellikle kronoloji, neden-sonuç ilişkisi ve kavram ayrımını yoklar:\n{kp_block}{ex_block}"
                ),
                "confidence": 0.92,
                "topic": dc["topic_name"],
                "topic_id": dc["topic_id"],
                "source": "KPSS Müfredat Bilgi Havuzu",
                "context": dc["explanation"],
                "related_questions": [
                    f"Neden {sel} şıkkı yanlış?",
                    "Diğer şıklar ne anlama geliyor?",
                ],
            }

        # 2. İpucu / ezber taktiği isteği
        if intent == "ipucu_isteme" or any(k in norm for k in ["ipucu", "tüyo", "ezber", "nasıl hatırla", "ayırt"]):
            kp_txt = ""
            if topic_obj and topic_obj.get("key_points"):
                kp_txt = "\n\n**Ünite Kritik Noktaları:**\n" + "\n".join(f"• {k}" for k in topic_obj["key_points"][:3])
            return {
                "reply": (
                    f"**Akılda Tutma İpucu ({dc['topic_name']}):**\n{dc['hint']}\n\n"
                    f"**Doğru Cevap Bağlantısı:** {cor}) {dc['correct_option_text']} — {dc['explanation']}{kp_txt}"
                ),
                "confidence": 0.92,
                "topic": dc["topic_name"],
                "topic_id": dc["topic_id"],
                "source": "KPSS Müfredat Bilgi Havuzu",
                "context": dc["explanation"],
                "related_questions": [
                    "Diğer şıklar ne anlama geliyor?",
                    "Bu konudan benzer bir soru sor",
                ],
            }

        # 3. Detaylı konu anlatımı / "anlamadım" / "açıklar mısın"
        if intent in {"soru_aciklama", "konu_anlatimi"} or any(
            k in norm for k in ["anlamadım", "açıkla", "özet", "mantığı", "detay", "neden"]
        ):
            topic_detail = topic_obj["detailed_explanation"] if topic_obj else ""
            points = "\n".join(f"• {k}" for k in (topic_obj.get("key_points", [])[:4] if topic_obj else []))
            reply = (
                f"**{dc['topic_name']} — Soru Üzerinden Detaylı Anlatım**\n\n"
                f"**1. Sorunun Çözüm Mantığı:** {dc['explanation']}\n\n"
                f"**2. Ünite Bağlamı:** {topic_detail}\n\n"
                f"**3. Sınavda Dikkat Edilecekler:**\n{points}"
            )
            return {
                "reply": reply,
                "confidence": 0.93,
                "topic": dc["topic_name"],
                "topic_id": dc["topic_id"],
                "source": "KPSS Müfredat Bilgi Havuzu",
                "context": topic_detail,
                "related_questions": [
                    f"Neden {sel} şıkkı yanlış?",
                    "Diğer şıklar ne anlama geliyor?",
                    "Bu konudan benzer bir soru sor",
                ],
            }

        # 4. Tartışma sırasında kullanıcının sorduğu spesifik tarih sorusu (QA Eşleştirici ile yanıtla)
        qa_match = self._answer_via_qa_matcher(session_id, clean_msg)
        if qa_match:
            # Eğer kullanıcı sorudaki şıklardan birini sorduysa doğru cevapla net karşılaştırma ekle
            matched_opt_letter = None
            for ltr, opt_txt in options.items():
                opt_words = [w for w in turkish_lower(opt_txt).split() if len(w) >= 4 and w not in {"savaşı", "antlaşması", "devleti", "dönemi", "kanunu"}]
                if opt_words and any(w in norm for w in opt_words):
                    matched_opt_letter = ltr
                    break
            if matched_opt_letter and matched_opt_letter != cor:
                qa_match["reply"] = (
                    f"{qa_match['reply']}\n\n"
                    f"**Soru #{dc['question_id']} ile Farkı:** Bu soru ise **{cor}) {dc['correct_option_text']}** hakkındadır ({dc['explanation']})."
                )
            return qa_match

        # 5. Kısa zamirli takip sorusuysa sorunun doğru kavramıyla birleştirip ara
        enriched_query = f"{clean_msg} {dc['correct_option_text']} {dc['topic_name']}"
        qa_enriched = self._answer_via_qa_matcher(session_id, enriched_query)
        if qa_enriched:
            return qa_enriched

        return {
            "reply": (
                f"Şu an **Soru #{dc['question_id']} ({dc['topic_name']})** üzerine konuşuyoruz. "
                f"Bu soruda senin seçimin **{sel}) {dc['selected_option_text']}**, doğru cevap ise **{cor}) {dc['correct_option_text']}**.\n\n"
                "Dilersen *'Neden seçtiğim şık yanlış?'*, *'Diğer şıklar ne anlama geliyor?'* veya doğrudan soruyla ilgili bir tarih kavramını sorabilirsin."
            ),
            "confidence": 0.75,
            "topic": dc["topic_name"],
            "topic_id": dc["topic_id"],
            "source": "Soru Odaklı Tartışma Asistanı",
            "context": dc["explanation"],
            "related_questions": [
                f"Neden {sel} şıkkı yanlış?",
                "Diğer şıklar ne anlama geliyor?",
                "Doğru cevabı detaylı açıklar mısın?",
            ],
        }

    def process_message(self, session_id: str, message: str) -> Dict:
        """Kullanıcı mesajını işler, niyeti ve uygun tarih cevabını döndürür."""
        clean_msg = (message or "").strip()
        if not clean_msg:
            raise ValueError("Mesaj boş olamaz.")

        session = self.db.ensure_chat_session(session_id)
        if session["title"] == "Yeni KPSS Sohbeti":
            short_title = clean_msg[:38] + ("..." if len(clean_msg) > 38 else "")
            self.db.update_session_context(session_id=session_id, title=short_title)

        # 1. Aktif soruya şık cevabı verilmişse doğrudan değerlendir
        active_q_id = session.get("active_question_id")
        mcq_choice = self._extract_mcq_choice(clean_msg)
        if active_q_id and mcq_choice:
            self.db.save_chat_message(session_id, "user", clean_msg, intent="cevap_verme", confidence=1.0)
            result = self._grade_active_question(session_id, int(active_q_id), mcq_choice)
            self.db.save_chat_message(
                session_id,
                "bot",
                result["reply"],
                intent=result["intent"],
                confidence=result["confidence"],
                metadata={
                    "topic": result["topic"],
                    "source": result["source"],
                    "context": result["context"],
                },
            )
            result["session_id"] = session_id
            return result

        # 2. PyTorch BiGRU Niyet Sınıflandırıcı tahmini
        pred = self.predictor.predict(clean_msg, top_k=3)
        intent = pred["intent"]
        intent_conf = pred["confidence"]
        is_intent_confident = pred["is_confident"]

        self.db.save_chat_message(
            session_id,
            "user",
            clean_msg,
            intent=intent,
            confidence=intent_conf,
        )

        reply = ""
        final_conf = intent_conf
        topic_label = "Genel KPSS Tarih"
        topic_id = session.get("last_topic_id")
        source_label = "KPSS Eğitim Asistanı"
        context_text = None
        matched_q = None
        related_questions: List[str] = []
        question_card = None

        # 2.5 Eğer oturum yanlış yapılan bir soruya şartlandırılmışsa tartışma motorunu çalıştır
        if session.get("discussion_context"):
            disc_res = self._handle_question_discussion(
                session_id=session_id,
                session=session,
                clean_msg=clean_msg,
                intent=intent,
                intent_conf=intent_conf,
            )
            if disc_res is not None:
                metadata = {
                    "topic": disc_res["topic"],
                    "source": disc_res["source"],
                    "context": disc_res.get("context"),
                    "matched_question": disc_res.get("matched_question"),
                    "related_questions": disc_res.get("related_questions", []),
                    "question_card": None,
                }
                self.db.save_chat_message(
                    session_id,
                    "bot",
                    disc_res["reply"],
                    intent=intent,
                    confidence=disc_res["confidence"],
                    metadata=metadata,
                )
                return {
                    "session_id": session_id,
                    "reply": disc_res["reply"],
                    "intent": intent,
                    "confidence": disc_res["confidence"],
                    "is_confident": True,
                    "topic": disc_res["topic"],
                    "topic_id": disc_res.get("topic_id"),
                    "source": disc_res["source"],
                    "matched_question": disc_res.get("matched_question"),
                    "context": disc_res.get("context"),
                    "related_questions": disc_res.get("related_questions", []),
                    "question_card": None,
                }

        # 3. Sohbet / Etkileşim Niyetleri
        if is_intent_confident and intent == "selamlama":
            reply = self.intent_responses["selamlama"][0]
            related_questions = [
                "Osmanlı Devleti nasıl kuruldu?",
                "Tanzimat Fermanı nedir?",
                "Cumhuriyet ne zaman ilan edildi?",
            ]
        elif is_intent_confident and intent == "tesekkur":
            reply = self.intent_responses["tesekkur"][0]
        elif is_intent_confident and intent == "vedalasma":
            reply = self.intent_responses["vedalasma"][0]
        elif is_intent_confident and intent == "soru_aciklama":
            exp = self._handle_follow_up_explanation(session_id, session)
            reply = exp["reply"]
            topic_label = exp["topic"]
            topic_id = exp["topic_id"]
            source_label = exp["source"]
            context_text = exp.get("context")
            related_questions = exp.get("related_questions", [])
        elif is_intent_confident and intent == "ipucu_isteme":
            if active_q_id:
                q = self.quiz_service.get_question(int(active_q_id))
                if q:
                    reply = f"İpucu ({q['topic_name']}): {q['hint']}"
                    topic_label = q["topic_name"]
                    topic_id = q["topic_id"]
                    source_label = "KPSS Tarih Soru Bankası"
                else:
                    reply = "Aktif soru bulunamadı. 'Bana bir soru sor' diyerek yeni bir soru başlatabilirsin."
            else:
                reply = (
                    "Şu anda açık bir test sorusu bulunmuyor. "
                    "'Bana bir soru sor' veya 'Bu konudan soru sor' yazarsan hemen ipucu alabileceğin bir KPSS sorusu paylaşabilirim."
                )
        elif is_intent_confident and intent == "test_isteme":
            q_res = self._handle_quiz_request(session_id, session, clean_msg)
            reply = q_res["reply"]
            topic_label = q_res["topic"]
            topic_id = q_res["topic_id"]
            source_label = q_res["source"]
            question_card = q_res["question_card"]
        elif is_intent_confident and intent == "konu_anlatimi":
            kb_topic, kb_sub, kb_score = self._match_kb_topic_and_subtopic(clean_msg)
            if kb_score > 0 and kb_topic:
                self.db.update_session_context(
                    session_id=session_id,
                    last_topic_id=kb_topic["id"],
                    last_subtopic_title=kb_sub["title"] if kb_sub else None,
                )
                points = "\n".join(f"• {kp}" for kp in kb_topic.get("key_points", []))
                if kb_sub:
                    reply = f"**{kb_sub['title']} ({kb_topic['title']})**\n\n{kb_sub['detailed_explanation']}\n\n**Kritik Noktalar:**\n{points}"
                    context_text = kb_sub["detailed_explanation"]
                else:
                    reply = f"**{kb_topic['title']} Konu Özeti**\n\n{kb_topic['summary']}\n\n**Kritik Noktalar:**\n{points}"
                    context_text = kb_topic["detailed_explanation"]
                topic_label = kb_topic["title"]
                topic_id = kb_topic["id"]
                source_label = "KPSS Müfredat Bilgi Havuzu"
                qa_extra = self.rag_retriever.retrieve(clean_msg, top_k=4)
                related_questions = qa_extra.get("related_questions", [])
            else:
                qa_match = self._answer_via_qa_matcher(session_id, clean_msg)
                if qa_match:
                    reply = qa_match["reply"]
                    final_conf = qa_match["confidence"]
                    topic_label = qa_match["topic"]
                    topic_id = qa_match["topic_id"]
                    source_label = qa_match["source"]
                    matched_q = qa_match["matched_question"]
                    context_text = qa_match["context"]
                    related_questions = qa_match["related_questions"]
                else:
                    topic_list = "\n".join(f"• {t['title']}" for t in self.topics)
                    reply = f"Hangi KPSS Tarih konusunu anlatmamı istersin? Başlıklardan birini yazabilirsin:\n\n{topic_list}"
        else:
            # 4. Tarih soruları ve diğer tüm sorgular -> Hibrit Yerel RAG
            qa_match = self._answer_via_qa_matcher(session_id, clean_msg)
            if qa_match and (intent != "bilinmeyen_soru" or qa_match["confidence"] >= 0.68):
                reply = qa_match["reply"]
                final_conf = qa_match["confidence"]
                topic_label = qa_match["topic"]
                topic_id = qa_match["topic_id"]
                source_label = qa_match["source"]
                matched_q = qa_match["matched_question"]
                context_text = qa_match["context"]
                related_questions = qa_match["related_questions"]
            elif intent == "bilinmeyen_soru" and is_intent_confident:
                reply = self.intent_responses["bilinmeyen_soru"][0]
                topic_label = "Kapsam Dışı"
                source_label = "Sistem Sınır Kontrolü"
            else:
                # Veri setinde birebir/yüksek güvenli RAG yoksa kpss_history.json alt başlığını kontrol et
                kb_topic, kb_sub, kb_score = self._match_kb_topic_and_subtopic(clean_msg)
                if kb_score >= 3 and kb_topic:
                    self.db.update_session_context(
                        session_id=session_id,
                        last_topic_id=kb_topic["id"],
                        last_subtopic_title=kb_sub["title"] if kb_sub else None,
                    )
                    if kb_sub:
                        reply = f"**{kb_sub['title']}**\n\n{kb_sub['summary']}\n\n{kb_sub['detailed_explanation']}"
                        context_text = kb_sub["detailed_explanation"]
                    else:
                        reply = f"**{kb_topic['title']}**\n\n{kb_topic['summary']}"
                        context_text = kb_topic["detailed_explanation"]
                    topic_label = kb_topic["title"]
                    topic_id = kb_topic["id"]
                    source_label = "KPSS Müfredat Bilgi Havuzu"
                    final_conf = max(intent_conf, 0.65)
                else:
                    # Düşük güven skoru: uydurma cevap yerine soruyu farklı sormasını öner
                    qa_probe = self.rag_retriever.retrieve(clean_msg, top_k=2)
                    qa_low_conf = qa_probe.get("confidence", 0.0)
                    final_conf = qa_low_conf
                    reply = (
                        "Bu soruda yerel KPSS bilgi havuzundaki kayıtlarla yüksek güvenli bir eşleşme bulunamadı "
                        f"(Eşleşme skoru: %{qa_low_conf * 100:.1f}).\n\n"
                        "Yanlış bilgi üretmemek için tahminde bulunmuyorum. Soruyu tarih terimleriyle biraz daha açık "
                        "şekilde tekrar sorabilir misin? Örnek: *'Osmanlı Devleti nasıl kuruldu?'*, "
                        "*'Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?'* veya *'Kurtuluş Savaşı kronolojisi nedir?'*."
                    )
                    topic_label = "Düşük Güven / Netleştirme"
                    source_label = "Güven Eşiği Kontrolü"
                    related_questions = [
                        "Osmanlı Devleti nasıl kuruldu?",
                        "Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?",
                        "Kurtuluş Savaşı kronolojisi nedir?",
                    ]

        metadata = {
            "topic": topic_label,
            "source": source_label,
            "context": context_text,
            "matched_question": matched_q,
            "related_questions": related_questions,
            "question_card": question_card,
        }
        self.db.save_chat_message(
            session_id,
            "bot",
            reply,
            intent=intent,
            confidence=final_conf,
            metadata=metadata,
        )

        return {
            "session_id": session_id,
            "reply": reply,
            "intent": intent,
            "confidence": final_conf,
            "is_confident": final_conf >= 0.45,
            "topic": topic_label,
            "topic_id": topic_id,
            "source": source_label,
            "matched_question": matched_q,
            "context": context_text,
            "related_questions": related_questions,
            "question_card": question_card,
        }
