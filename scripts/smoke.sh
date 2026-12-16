#!/usr/bin/env bash
# smoke.sh [BASE_URL] [MODEL] — quick checks after a start: health, chat (thinking off/on), structured output
# (json_schema + json_object), a forced tool call, and an image. Needs curl and python3. Exit 0 when all pass.
set -uo pipefail
B=${1:-http://127.0.0.1:8000}; M=${2:-deepseek-v4.1-flash}; fail=0
post() { curl -s -m 600 "$B/v1/chat/completions" -H 'Content-Type: application/json' -d "$1"; }
chk() {  # chk NAME JSON PYTHON-EXPR(d=response, c=message)
  local out; out=$(post "$2" | python3 -c "import sys,json
d=json.load(sys.stdin); c=(d.get('choices') or [{}])[0].get('message',{})
ok=bool($3); print(('PASS' if ok else 'FAIL'), repr((c.get('content') or str(c.get('tool_calls')) or str(d.get('error')))[:120]))" 2>&1)
  echo "$1: $out"; [[ $out == PASS* ]] || fail=1
}
echo "health: $(curl -s -m 5 -o /dev/null -w '%{http_code}' "$B/health")"
chk "chat" '{"model":"'$M'","max_tokens":50,"messages":[{"role":"user","content":"Capital of Australia? One word."}]}' \
  "'canberra' in (c.get('content') or '').lower()"
chk "thinking" '{"model":"'$M'","max_tokens":4000,"chat_template_kwargs":{"thinking":true},"messages":[{"role":"user","content":"What is 17*23? Answer with the number."}]}' \
  "'391' in (c.get('content') or '') and bool(c.get('reasoning_content'))"
chk "json_schema" '{"model":"'$M'","max_tokens":200,"messages":[{"role":"user","content":"Largest city in Bavaria and its population?"}],"response_format":{"type":"json_schema","json_schema":{"name":"o","schema":{"type":"object","properties":{"city":{"type":"string"},"population":{"type":"integer"}},"required":["city","population"],"additionalProperties":false}}}}' \
  "set(json.loads(c['content'])) == {'city','population'}"
chk "json_object" '{"model":"'$M'","max_tokens":200,"messages":[{"role":"user","content":"Name three colours."}],"response_format":{"type":"json_object"}}' \
  "isinstance(json.loads(c['content']), dict)"
chk "tool_choice" '{"model":"'$M'","max_tokens":200,"messages":[{"role":"user","content":"Weather in Munich?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required"}' \
  "c.get('tool_calls') and c['tool_calls'][0]['function']['name'] == 'get_weather'"
# 32x32 red PNG
IMG=iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzCMP5/un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg==
chk "image" '{"model":"'$M'","max_tokens":30,"messages":[{"role":"user","content":[{"type":"text","text":"What colour is this image? One word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,'$IMG'"}}]}]}' \
  "'red' in (c.get('content') or '').lower()"
exit $fail
