import json
import os
import re
import tkinter as tk
from tkinter import scrolledtext, ttk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CONTEXT_FILE = "memory_context.json"

MODEL_CONFIGS = {
    "google-t5/t5-small (EN -> FR)": {
        "model_id": "google-t5/t5-small",
        "prefix": "translate English to French: ",
        "lang_keywords": ["француз", "french", "fr"],
    },
    "google-t5/t5-small (EN -> DE)": {
        "model_id": "google-t5/t5-small",
        "prefix": "translate English to German: ",
        "lang_keywords": ["німец", "german", "de"],
    },
    "google-t5/t5-small (EN -> RO)": {
        "model_id": "google-t5/t5-small",
        "prefix": "translate English to Romanian: ",
        "lang_keywords": ["румун", "romanian", "ro"],
    },
}


class TranslatorChatApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("T5-Small Перекладач та Агент з пам'яттю (Context)")
        self.root.geometry("760x580")
        self.root.configure(bg="#14161f")

        self.loaded_models: dict[str, tuple[AutoTokenizer, AutoModelForSeq2SeqLM]] = {}
        self.context: dict[str, str] = self.load_context()
        self.last_user_query: str | None = None
        self.awaiting_correction: bool = False

        self._build_ui()
        self._append_system("Додаток готовий. Оберіть модель або увімкніть автовибір мови та введіть текст.")

    def load_context(self) -> dict[str, str]:
        if os.path.exists(CONTEXT_FILE):
            try:
                with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
            except (json.JSONDecodeError, OSError):
                pass
        return {}

    def save_context(self) -> None:
        with open(CONTEXT_FILE, "w", encoding="utf-8") as f:
            json.dump(self.context, f, ensure_ascii=False, indent=2)

    def get_model(self, model_id: str) -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
        if model_id not in self.loaded_models:
            self._append_system(f"Завантаження моделі {model_id}...")
            self.root.update_idletasks()
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            self.loaded_models[model_id] = (tokenizer, model)
        return self.loaded_models[model_id]

    def detect_preset_by_language(self, text: str) -> str | None:
        lowered = text.lower()
        for preset_name, cfg in MODEL_CONFIGS.items():
            if any(kw in lowered for kw in cfg["lang_keywords"]):
                return preset_name
        return None

    def clean_source_text(self, text: str) -> str:
        cleaned = re.sub(
            r"(переклади|переклад|translate)?\s*(на\s+)?(французьку|німецьку|румунську|french|german|romanian)\s*:?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        return cleaned if cleaned else text.strip()

    def translate_text(self, text: str, preset_name: str) -> str:
        cfg = MODEL_CONFIGS[preset_name]
        tokenizer, model = self.get_model(cfg["model_id"])
        source_text = self.clean_source_text(text)
        prompt = f"{cfg['prefix']}{source_text}"

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, max_new_tokens=128, num_beams=2)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _build_ui(self) -> None:
        top_frame = tk.Frame(self.root, bg="#1e2230", padx=12, pady=10)
        top_frame.pack(fill=tk.X)

        tk.Label(
            top_frame,
            text="Модель перекладу:",
            bg="#1e2230",
            fg="#e6e9f2",
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.model_var = tk.StringVar(value=list(MODEL_CONFIGS.keys())[0])
        self.model_combo = ttk.Combobox(
            top_frame,
            textvariable=self.model_var,
            values=list(MODEL_CONFIGS.keys()),
            state="readonly",
            width=30,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 12))

        self.auto_mode_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top_frame,
            text="Автовибір моделі за мовою",
            variable=self.auto_mode_var,
            bg="#1e2230",
            fg="#9ad1ff",
            selectcolor="#14161f",
            activebackground="#1e2230",
            activeforeground="#9ad1ff",
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT)

        tk.Button(
            top_frame,
            text="Context",
            command=self._show_context_popup,
            bg="#2c3347",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=3,
        ).pack(side=tk.RIGHT)

        self.chat_area = scrolledtext.ScrolledText(
            self.root,
            wrap=tk.WORD,
            state=tk.DISABLED,
            bg="#14161f",
            fg="#f2f4fa",
            font=("Segoe UI", 11),
            padx=14,
            pady=12,
        )
        self.chat_area.pack(fill=tk.BOTH, expand=True)

        self.chat_area.tag_config("user", foreground="#7cc4fa", font=("Segoe UI", 11, "bold"))
        self.chat_area.tag_config("bot", foreground="#8ef0b8")
        self.chat_area.tag_config("sys", foreground="#a0a8c0", font=("Segoe UI", 10, "italic"))
        self.chat_area.tag_config("warn", foreground="#ffd166", font=("Segoe UI", 10, "bold"))

        bottom_frame = tk.Frame(self.root, bg="#1e2230", padx=12, pady=10)
        bottom_frame.pack(fill=tk.X)

        self.entry = tk.Entry(
            bottom_frame,
            bg="#282d3f",
            fg="#ffffff",
            insertbackground="#ffffff",
            font=("Segoe UI", 11),
            relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self.on_send())

        tk.Button(
            bottom_frame,
            text="Надіслати",
            command=self.on_send,
            bg="#4f6ef7",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=18,
            pady=8,
        ).pack(side=tk.RIGHT)

    def _append_message(self, sender: str, message: str, tag: str) -> None:
        self.chat_area.configure(state=tk.NORMAL)
        self.chat_area.insert(tk.END, f"{sender}: {message}\n\n", tag)
        self.chat_area.configure(state=tk.DISABLED)
        self.chat_area.see(tk.END)

    def _append_system(self, message: str, tag: str = "sys") -> None:
        self.chat_area.configure(state=tk.NORMAL)
        self.chat_area.insert(tk.END, f"[Система] {message}\n\n", tag)
        self.chat_area.configure(state=tk.DISABLED)
        self.chat_area.see(tk.END)

    def _show_context_popup(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Збережений context")
        win.geometry("480x320")
        txt = scrolledtext.ScrolledText(win, wrap=tk.WORD, font=("Consolas", 10))
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(tk.END, json.dumps(self.context, ensure_ascii=False, indent=2))
        txt.configure(state=tk.DISABLED)

    def on_send(self) -> None:
        user_text = self.entry.get().strip()
        if not user_text:
            return
        self.entry.delete(0, tk.END)
        self._append_message("Ви", user_text, "user")

        if self.awaiting_correction:
            if self.last_user_query is not None:
                key = self.last_user_query.lower().strip()
                self.context[key] = user_text
                self.save_context()
                self._append_system(
                    f"Записано у context для запиту «{self.last_user_query}»: {user_text}"
                )
            self.awaiting_correction = False
            return

        if user_text.lower().strip() == "ця відповідь неправильна":
            if self.last_user_query is None:
                self._append_system("Немає попереднього запиту для виправлення.", "warn")
                return
            self.awaiting_correction = True
            self._append_system(
                f"Введіть правильну відповідь на запит «{self.last_user_query}» і натисніть Надіслати:",
                "warn",
            )
            return

        self.last_user_query = user_text
        context_key = user_text.lower().strip()
        if context_key in self.context:
            cached_answer = self.context[context_key]
            self._append_message("Агент (з context)", cached_answer, "bot")
            return

        selected_preset = self.model_var.get()
        if self.auto_mode_var.get():
            detected = self.detect_preset_by_language(user_text)
            if detected:
                selected_preset = detected
                self.model_var.set(selected_preset)

        try:
            result = self.translate_text(user_text, selected_preset)
            self._append_message(f"Агент [{selected_preset}]", result, "bot")
        except Exception as exc:
            self._append_system(f"Помилка генерації: {exc}", "warn")


if __name__ == "__main__":
    root = tk.Tk()
    app = TranslatorChatApp(root)
    root.mainloop()