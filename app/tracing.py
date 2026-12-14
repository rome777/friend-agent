"""Langfuse 계측. 한 턴(chat-turn)과 먼저 말 걸기(greeting)를 트레이스로 남긴다.

근거 문서 (langfuse 파이썬 SDK 5.x):
- 관찰 단위 만들기: https://langfuse.com/docs/observability/sdk/instrumentation
- 보낼 기록 고르기(should_export_span, is_langfuse_span): https://langfuse.com/docs/observability/sdk/advanced-features
- 가리기(mask): https://langfuse.com/docs/observability/features/masking
- 환경(environment): https://langfuse.com/docs/observability/features/environments

- .env 의 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 없으면 Langfuse 를 아예 만들지 않고 계측 없이 동작한다.
- Langfuse 에는 이 앱이 만든 관찰 단위만 보낸다. Anthropic SDK, FastAPI 처럼 라이브러리가 스스로 만드는
  OpenTelemetry 기록은 보내지 않는다(같은 모델 호출이 두 번 잡혀 비용이 두 배로 보이는 것을 막는다).
- 입력과 출력 원문은 보내되, 보내기 전에 전화번호, 이메일, 카드 번호를 가린다.
- 서버 로그에는 아무것도 남기지 않는다. 계측이 실패해도 대화는 그대로 진행된다.
"""
import contextvars
import os
import re
from contextlib import contextmanager

_client = None

# 순서가 중요하다. 카드 번호를 먼저 가려야 그 안의 숫자가 전화번호로 잡히지 않는다.
MASKS = [
    (re.compile(r"(?<!\d)\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}(?!\d)"), "[카드번호]"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[이메일]"),
    (re.compile(r"(?<!\d)(?:\+82[- ]?|0)1[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)"), "[전화번호]"),
    (re.compile(r"(?<!\d)0(?:2|[3-6]\d)[- .]?\d{3,4}[- .]?\d{4}(?!\d)"), "[전화번호]"),
]


def mask_text(text):
    for pattern, label in MASKS:
        text = pattern.sub(label, text)
    return text


def _mask(*, data, **kwargs):
    """Langfuse 가 input, output, metadata 를 보내기 전에 부르는 가리기 함수."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {k: _mask(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_mask(data=v) for v in data]
    return data


def init(env):
    """앱이 시작할 때 한 번 부른다. 키가 없으면 아무것도 하지 않는다."""
    global _client
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (public and secret):
        return False
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span

    _client = Langfuse(
        public_key=public,
        secret_key=secret,
        base_url=os.environ.get("LANGFUSE_BASE_URL", "").strip() or None,
        environment=re.sub(r"[^a-z0-9_-]", "-", env.lower())[:40],
        mask=_mask,
        should_export_span=is_langfuse_span,
    )
    return True


def enabled():
    return _client is not None


class _Noop:
    """계측이 꺼져 있을 때 관찰 단위 대신 돌려주는 빈 객체."""

    def update(self, **kwargs):
        return self


@contextmanager
def observe(name, as_type="span", **fields):
    """관찰 단위 하나를 지금 진행 중인 관찰 단위의 자식으로 연다."""
    if _client is None:
        yield _Noop()
        return
    with _client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        yield obs


@contextmanager
def trace(name, user_id, as_type="span", **fields):
    """트레이스(가장 바깥 관찰 단위)를 연다. user_id 와 session_id 는 그 안의 모든 관찰 단위에 붙는다.

    이 앱은 로그인한 사용자 한 명의 대화가 하나로 이어지므로 session_id 도 user_id 로 둔다.
    """
    if _client is None:
        yield _Noop()
        return
    from langfuse import propagate_attributes

    with propagate_attributes(user_id=str(user_id), session_id=str(user_id), trace_name=name):
        with _client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
            yield obs


def record_llm(model, messages, output, input_tokens, output_tokens):
    """LLM 클래스가 모델을 부른 뒤 지금 열려 있는 generation 에 모델, 입출력, 토큰 수를 남긴다."""
    if _client is None:
        return
    usage = {k: v for k, v in (("input", input_tokens), ("output", output_tokens)) if isinstance(v, int)}
    _client.update_current_generation(model=model, input=messages, output=output, usage_details=usage or None)


def keep_context(events):
    """스트리밍 응답의 제너레이터를 한 컨텍스트 안에서 끝까지 돌린다.

    FastAPI 는 동기 제너레이터의 다음 값을 꺼낼 때마다 새 스레드 컨텍스트를 쓴다. 그러면 yield 앞뒤로
    '지금 열려 있는 관찰 단위'가 사라져 자식 관찰 단위가 트레이스 밖으로 떨어진다. 같은 컨텍스트로 돌려 이를 막는다.
    """
    ctx = contextvars.copy_context()
    try:
        while True:
            try:
                yield ctx.run(next, events)
            except StopIteration:
                return
    finally:
        ctx.run(events.close)


def flush():
    if _client is not None:
        _client.flush()
