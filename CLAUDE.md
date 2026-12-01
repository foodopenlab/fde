# fde

Anthropic API 테스트 코드 모음.

## 모델 규칙

이 프로젝트에서 Anthropic API를 호출하는 모든 코드는 **Haiku 5.5만** 사용한다.

```python
MODEL = "claude-haiku-5-5"
```

- 모델 ID는 정확히 `claude-haiku-5-5` — 날짜 suffix를 붙이지 않는다.
- Opus / Sonnet / Fable 등 다른 티어로 바꾸지 않는다. 더 강한 모델이 필요해 보여도 임의로 올리지 말고 먼저 물어본다.
- 새 파일을 만들 때도 `MODEL` 상수로 선언하고 요청에서 그 상수를 참조한다.
- 예외는 사용자가 특정 모델을 명시적으로 지정한 경우에만.

## 실행 환경

- venv: `./venv` (git에 포함하지 않음)
- 실행: `./venv/bin/python <파일>.py`
- API 키: `.env`의 `ANTHROPIC_API_KEY` → 코드에서 `load_dotenv()` 후 `anthropic.Anthropic()`가 환경변수에서 자동으로 읽는다. 키를 코드에 하드코딩하지 않는다.
- 의존성: `anthropic`, `python-dotenv`
