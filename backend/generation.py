import json
from threading import Lock
from time import perf_counter
from .config import MODEL_NAME, ADAPTER_DIR, configured_model_mode, configure_cache
from .core import format_context, REFUSAL
from .prompts import STRUCTURED_SYSTEM, STRUCTURED_USER

configure_cache()

MODES = ('base', 'finetuned')
GENERATION_SETTINGS = {'max_new_tokens': 192, 'do_sample': False}

class Generator:
    def __init__(self):
        self.tokenizer = self.model = self.chain = self.adapter = None
        self.mode = None
        self.lock = Lock()

    def load(self):
        import os
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnableLambda
        from langchain_core.output_parsers import PydanticOutputParser
        from pydantic import BaseModel, ConfigDict, StrictInt
        torch.set_num_threads(max(1, int(os.getenv('DEVMENTOR_CPU_THREADS', min(4, os.cpu_count() or 1)))))
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float32
        ).to('cpu').eval()

        class TutorAnswer(BaseModel):
            model_config = ConfigDict(extra='forbid')
            topic: str
            answer: str
            source_ids: list[StrictInt]

        self.schema = TutorAnswer
        self.output_parser = PydanticOutputParser(pydantic_object=TutorAnswer)
        prompt = PromptTemplate(input_variables=['context', 'question'], template=STRUCTURED_USER)
        llm = RunnableLambda(self._generate)
        self.chain = prompt | llm | RunnableLambda(self._parse)

    def _select_mode(self, mode):
        if mode not in MODES:
            raise ValueError('Unknown model mode.')
        if mode == 'finetuned' and self.adapter is None:
            from .lora import SwitchableLoRA
            self.adapter = SwitchableLoRA(self.model, ADAPTER_DIR, MODEL_NAME)
        if self.adapter is not None:
            self.adapter.enabled = mode == 'finetuned'
        self.mode = mode

    def _generate(self, prompt_value):
        import torch
        messages = [
            {'role': 'system', 'content': STRUCTURED_SYSTEM},
            {'role': 'user', 'content': prompt_value.to_string()}
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors='pt')
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs, **GENERATION_SETTINGS,
                pad_token_id=self.tokenizer.eos_token_id
            )
        return self.tokenizer.decode(tokens[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    def _parse(self, raw):
        from langchain_core.exceptions import OutputParserException
        try:
            json.loads(raw)
            valid_json = True
        except (ValueError, TypeError):
            valid_json = False
        try:
            parsed = self.output_parser.invoke(raw).model_dump()
        except OutputParserException:
            parsed = None
        return {'raw': raw, 'valid_json': valid_json, 'parsed': parsed}

    def inspect_answer(self, question, chunks, mode=None):
        with self.lock:
            if self.chain is None:
                self.load()
            self._select_mode(mode or configured_model_mode())
            started = perf_counter()
            result = self.chain.invoke({'question': question, 'context': format_context(chunks)})
            result['generation_seconds'] = perf_counter() - started
            return result

    def answer(self, question, chunks, mode=None):
        result = self.inspect_answer(question, chunks, mode)
        return result['parsed'] or {'topic': 'Out of scope', 'answer': REFUSAL, 'source_ids': []}
