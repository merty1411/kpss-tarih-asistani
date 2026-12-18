"""
KPSS Tarih Soru Çözme ve Konu İçeriği Servisi.
"""

import json
import random
from typing import Dict, List, Optional

import config
from database.db_manager import DatabaseManager


class QuizService:
    """KPSS Tarih konu anlatımları ve çoktan seçmeli soru bankası servisi."""

    def __init__(self, db: DatabaseManager):
        self.db = db
        with open(config.HISTORY_KB_PATH, "r", encoding="utf-8") as f:
            self.kb_data = json.load(f)
        with open(config.QUESTIONS_PATH, "r", encoding="utf-8") as f:
            self.questions_data = json.load(f)

        self.topics: List[Dict] = self.kb_data["topics"]
        self.topic_by_id: Dict[str, Dict] = {t["id"]: t for t in self.topics}
        self.questions: List[Dict] = self.questions_data["questions"]
        self.question_by_id: Dict[int, Dict] = {int(q["id"]): q for q in self.questions}

    def get_kb_metadata(self) -> Dict:
        """Bilgi havuzu kaynakları ve sınırlarını döndürür."""
        return self.kb_data.get("metadata", {})

    def get_topics(self) -> List[Dict]:
        """Tüm KPSS Tarih konularını soru sayılarıyla birlikte döndürür."""
        counts: Dict[str, int] = {}
        for q in self.questions:
            counts[q["topic_id"]] = counts.get(q["topic_id"], 0) + 1

        result = []
        for t in self.topics:
            item = dict(t)
            item["question_count"] = counts.get(t["id"], 0)
            result.append(item)
        return result

    def get_topic(self, topic_id: str) -> Optional[Dict]:
        """Tek bir konu detayını döndürür."""
        topic = self.topic_by_id.get(topic_id)
        if not topic:
            return None
        item = dict(topic)
        item["question_count"] = sum(1 for q in self.questions if q["topic_id"] == topic_id)
        return item

    def get_questions(
        self,
        topic_id: Optional[str] = None,
        wrong_only: bool = False,
        include_answers: bool = False,
    ) -> List[Dict]:
        """Konuya veya yanlış yapılan sorulara göre soruları filtreler."""
        wrong_ids = set(self.db.get_unresolved_wrong_question_ids()) if wrong_only else None

        filtered = []
        for q in self.questions:
            if topic_id and topic_id != "all" and q["topic_id"] != topic_id:
                continue
            if wrong_ids is not None and int(q["id"]) not in wrong_ids:
                continue

            item = {
                "id": q["id"],
                "topic_id": q["topic_id"],
                "topic_name": q["topic_name"],
                "difficulty": q["difficulty"],
                "question": q["question"],
                "options": q["options"],
                "hint": q["hint"],
            }
            if include_answers:
                item["correct_answer"] = q["correct_answer"]
                item["explanation"] = q["explanation"]
            filtered.append(item)
        return filtered

    def get_question(self, question_id: int) -> Optional[Dict]:
        """ID ile tek bir soruyu getirir."""
        return self.question_by_id.get(int(question_id))

    def get_random_question(
        self,
        topic_id: Optional[str] = None,
        exclude_ids: Optional[List[int]] = None,
    ) -> Optional[Dict]:
        """Chatbot veya pratik için belirtilen konudan bir soru seçer."""
        candidates = [
            q for q in self.questions
            if (not topic_id or q["topic_id"] == topic_id)
        ]
        if not candidates:
            candidates = list(self.questions)

        if exclude_ids:
            non_excluded = [q for q in candidates if int(q["id"]) not in set(exclude_ids)]
            if non_excluded:
                candidates = non_excluded

        return random.choice(candidates) if candidates else None

    def submit_answer(
        self,
        question_id: int,
        selected_answer: str,
        session_id: str = "quiz-web",
    ) -> Dict:
        """Kullanıcının cevabını kontrol eder, veritabanına işler ve açıklamayı döndürür."""
        question = self.get_question(question_id)
        if not question:
            raise ValueError(f"Soru bulunamadı (ID: {question_id}).")

        choice = selected_answer.strip().upper()
        if choice not in {"A", "B", "C", "D", "E"}:
            raise ValueError("Geçersiz şık seçimi. Lütfen A, B, C, D veya E seçin.")

        correct = question["correct_answer"].strip().upper()
        is_correct = choice == correct

        self.db.record_quiz_attempt(
            session_id=session_id,
            question_id=int(question["id"]),
            topic_id=question["topic_id"],
            topic_name=question["topic_name"],
            selected_answer=choice,
            correct_answer=correct,
            is_correct=is_correct,
        )

        stats = self.get_statistics()
        return {
            "question_id": int(question["id"]),
            "topic_id": question["topic_id"],
            "topic_name": question["topic_name"],
            "selected_answer": choice,
            "correct_answer": correct,
            "correct_option_text": question["options"][correct],
            "is_correct": is_correct,
            "explanation": question["explanation"],
            "stats": stats,
        }

    def get_statistics(self) -> Dict:
        """Veritabanından güncel ilerleme ve konu başarı istatistiklerini döndürür."""
        return self.db.get_statistics(self.topics)
