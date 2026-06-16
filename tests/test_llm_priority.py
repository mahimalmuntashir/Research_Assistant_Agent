from src.llm import LLMConfig, ResearchAgentLLM


class DummyResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_nvidia_priority_response(monkeypatch):
    def fake_post(url, json, headers, timeout):
        assert url.endswith('/chat/completions')
        assert headers['Authorization'] == 'Bearer test-key'
        assert json['model'] == 'z-ai/glm-5.1'
        return DummyResponse({
            'choices': [
                {'message': {'content': 'NVIDIA answer'}}
            ]
        })

    monkeypatch.setattr('src.llm.requests.post', fake_post)
    llm = ResearchAgentLLM(LLMConfig(nvidia_api_key='test-key', local_enabled=False))
    out = llm.complete('system', 'user')
    assert out == 'NVIDIA answer'
    assert 'NVIDIA NIM' in llm.backend_name()


def test_local_fallback_runs_when_nvidia_missing(monkeypatch):
    llm = ResearchAgentLLM(LLMConfig(nvidia_api_key='', local_enabled=True))
    monkeypatch.setattr(llm.local, '_ensure_loaded', lambda: True)
    llm.local._tokenizer = type('Tok', (), {
        'eos_token_id': 0,
        'apply_chat_template': staticmethod(lambda messages, tokenize=False, add_generation_prompt=True: 'prompt'),
        '__call__': staticmethod(lambda prompt, return_tensors='pt', truncation=True, max_length=4096: {'input_ids': DummyIds(), 'attention_mask': DummyIds()}),
        'decode': staticmethod(lambda tokens, skip_special_tokens=True: 'Local answer'),
    })()
    llm.local._model = type('Model', (), {'device': None, 'generate': staticmethod(lambda **kwargs: [[0, 1, 2]])})()
    out = llm.complete('system', 'user')
    assert out == 'Local answer'
    assert 'Local Gemma' in llm.backend_name()


class DummyIds:
    shape = (1, 1)

    def __getitem__(self, item):
        return [0]

    def to(self, device):
        return self
