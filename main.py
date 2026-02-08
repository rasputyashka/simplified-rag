from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, override

import numpy as np
from chonkie import SentenceChunker
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Query:
    prompt: str
    top_k: int


@dataclass
class Chunk:
    text: str
    embedding: np.ndarray
    source: str
    chunk_id: int


PROMPT_TEMPLATE = """<настройка>Ниже будут представлены чанки,
 для ответа на этот запрос используй ТОЛЬКО информацию из них.
 Ответ всегда давай ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
</настройка>
{chunks}

Вот запрос пользователя:
{prompt}
"""


class VectorLikeDbMock:
    def __init__(self) -> None:
        self.data: list[Chunk] = []

    def add_record(self, data: Chunk) -> None:
        self.data.append(data)

    def add_records(self, data: list[Chunk]) -> None:
        self.data.extend(data)

    def fetch_records(self) -> list[Chunk]:
        return self.data

    def search_similar(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[Chunk]:
        if not self.data:
            return []

        similarities = []
        for chunk_data in self.data:
            similarity = self._cosine_similarity(
                query_embedding, chunk_data.embedding
            )
            similarities.append((similarity, chunk_data))

        similarities.sort(reverse=True, key=lambda x: x[0])
        return [chunk for _, chunk in similarities[:top_k]]

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


class BaseModelWrapper(ABC):
    @abstractmethod
    def generate_response(self, *args, **kwargs) -> Any: ...  # type: ignore


class ModelWrapper(BaseModelWrapper):
    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    @override
    def generate_response(self, messages: Any, *args, **kwargs) -> str:  # type: ignore
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(
            self.model.device
        )
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=512)
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(
                model_inputs.input_ids, generated_ids, strict=True
            )
        ]
        result = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        if not result:
            return "Что-то пошло не так"

        return result


class DocumentAssistant:
    def __init__(
        self,
        chunker: Any,  # можно завести интерфейс на .chunk(...)
        storage: VectorLikeDbMock,
        embedder: SentenceTransformer,
        model: BaseModelWrapper,  # здесь тоже интерфейс проставить нужно,
    ):
        self.chunker = chunker
        self.storage = storage
        self.embedder = embedder
        self.model = model

    def index_documents(self, documents: list[str]) -> None:
        for filepath in documents:
            chunks_data = []
            content = self.parse_document(filepath)
            chunks = self.chunker.chunk(content)
            embeddings = self.embedder.encode(chunks, convert_to_numpy=True)
            for pos, (chunk, embedding) in enumerate(
                zip(chunks, embeddings, strict=True)
            ):
                chunk_data = Chunk(chunk.text, embedding, filepath, pos)
                chunks_data.append(chunk_data)
            self.storage.add_records(chunks_data)

    def _parse_pdf(self, filepath: str) -> str:
        text = []
        with open(filepath, "rb") as file:
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        return "\n".join(text)

    def _parse_docx(self, filepath: str) -> str:
        doc = Document(filepath)
        text = [
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        ]
        return "\n".join(text)

    def parse_document(self, filepath: str) -> str:
        # функцию лучше заменить на объект-диспатчер
        # который будет выбирать какой из парсеров будет
        # обрабатывать документ в зависимости от mime-type
        # а не расширения
        extension = filepath.rsplit(".", maxsplit=1)[-1]
        if extension == "pdf":
            return self._parse_pdf(filepath)
        if extension in ["docx", "doc"]:
            return self._parse_docx(filepath)
        raise ValueError("The document is not supported yet")

    def answer_query(self, query: Query) -> str:
        prompt = query.prompt
        embedded_prompt = self.embedder.encode(prompt, convert_to_numpy=True)
        similarities = self.storage.search_similar(
            embedded_prompt, top_k=query.top_k
        )

        chunks = "\n\n".join([sim.text for sim in similarities])
        messages = [
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(
                    prompt=prompt, chunks=chunks
                ),
            },
        ]
        return self.model.generate_response(messages)


def main() -> None:
    embedder = SentenceTransformer(
        "sentence-transformers/distiluse-base-multilingual-cased-v1"
    )

    model_name = "Qwen/Qwen3-0.6B"

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    default_chunk_size = 1024
    default_overlap = 200
    default_top_k = 3

    doclist = input("Введите пути к документам черз запятую: ").split(",")
    user_chunk_size = input(
        f"Размер чанка [по умолчанию -- {default_chunk_size}]: "
    )
    user_overlap = input(f"Overlap [по умолчанию -- {default_overlap}]: ")
    user_top_k = input(
        f"Сколько документов вкладывать [по умолчанию -- {default_top_k}]: "
    )

    # возможно стоит обрабатывать исключения, но для примера
    # можно это опустить
    chunk_size = (
        int(user_chunk_size) if user_chunk_size else default_chunk_size
    )
    top_k = int(user_top_k) if user_top_k else default_top_k  # type: ignore
    overlap = int(user_overlap) if user_overlap else default_overlap  # type: ignore
    chunker = SentenceChunker(chunk_size=chunk_size, chunk_overlap=overlap)

    prompt = input("Введите запрос: ")
    query = Query(prompt=prompt, top_k=top_k)
    storage = VectorLikeDbMock()

    assistant = DocumentAssistant(
        chunker, storage, embedder, ModelWrapper(model, tokenizer)
    )
    assistant.index_documents(doclist)

    print(assistant.answer_query(query))


if __name__ == "__main__":
    main()
