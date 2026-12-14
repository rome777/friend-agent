"""평가 데이터의 메시지를 내 컴퓨터에서 띄운 서버에 하나씩 보내 Langfuse 트레이스를 모은다.

data/eval/tool_selection.jsonl, data/eval/safety.jsonl 의 message 를 /api/chat 에 보내고,
응답 스트림을 끝까지 읽은 뒤 다음 메시지를 보낸다. 보낸 개수와 실패한 개수만 출력하고 답 내용은 출력하지 않는다.

    python scripts/send_eval_messages.py            # 앞에서부터 5개
    python scripts/send_eval_messages.py --limit 0  # 전부
"""
import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "data" / "eval" / "tool_selection.jsonl", ROOT / "data" / "eval" / "safety.jsonl"]


def load_messages():
    messages = []
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                messages.append(json.loads(line)["message"])
    return messages


def send(client, url, message):
    """한 메시지를 보내고 스트림을 끝까지 읽는다. done 이벤트를 받았으면 성공."""
    done = False
    with client.stream("POST", url, json={"message": message}) as response:
        if response.status_code != 200:
            return False
        for line in response.iter_lines():
            if line.strip() and json.loads(line).get("type") == "done":
                done = True
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="보낼 개수. 0 이면 전부")
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()

    messages = load_messages()
    if args.limit > 0:
        messages = messages[:args.limit]
    url = args.base_url.rstrip("/") + "/api/chat"
    failed = 0
    with httpx.Client(timeout=120) as client:
        for message in messages:
            try:
                ok = send(client, url, message)
            except httpx.HTTPError:
                ok = False
            failed += not ok
    print(f"보낸 개수: {len(messages)}, 실패한 개수: {failed}")


if __name__ == "__main__":
    main()
