"""Quick connection check for the LLM provider. Run:  python scripts/check_llm.py

Checks, step by step: is the key set, can this computer reach the API,
does the key work, and how long does one small request take.
Uses LLM_PROVIDER (gemini or groq), or whichever key is set.
"""
import os
import socket
import sys
import time

PROVIDERS = {
    "groq": ("GROQ_API_KEY", "api.groq.com", "https://api.groq.com/openai/v1",
             "openai/gpt-oss-120b"),
    "gemini": ("GEMINI_API_KEY", "generativelanguage.googleapis.com",
               "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash"),
}

provider = os.getenv("LLM_PROVIDER") or next(
    (p for p, (k, *_) in PROVIDERS.items() if os.getenv(k)), None)
if provider not in PROVIDERS:
    sys.exit("Set GROQ_API_KEY or GEMINI_API_KEY (or LLM_PROVIDER=groq / gemini) first.")
key_env, host, base_url, default_model = PROVIDERS[provider]
model = os.getenv("LLM_MODEL", default_model)
print(f"Checking {provider} ({model})")

key = os.getenv(key_env)
print(f"\n1. Is {key_env} set in this terminal?")
if not key:
    sys.exit("   NO. Set it in this same terminal window, then run again.")
print(f"   yes (starts with {key[:4]}..., {len(key)} characters)")

print(f"\n2. Can this computer open a connection to {host}?")
t0 = time.time()
try:
    socket.create_connection((host, 443), timeout=10).close()
    print(f"   yes ({time.time() - t0:.1f}s)")
except OSError as e:
    sys.exit(f"   NO: {e}\n   Your network is blocking it. Try another network "
             "(e.g. a phone hotspot), or turn a VPN/proxy off.")

print("\n3. Does the key work, and how fast is one tiny request?")
from openai import OpenAI  # noqa: E402

client = OpenAI(api_key=key, base_url=base_url, timeout=30, max_retries=0)
t0 = time.time()
try:
    r = client.chat.completions.create(
        model=model, reasoning_effort="low",
        messages=[{"role": "user", "content": 'Reply with exactly: {"ok": true}'}])
    print(f"   yes: replied in {time.time() - t0:.1f}s: "
          f"{(r.choices[0].message.content or '').strip()[:60]}")
except Exception as e:
    print(f"   NO after {time.time() - t0:.1f}s: {type(e).__name__}: {e}")
    print("   401/403 = bad key or account blocked; 404 = model name wrong (set LLM_MODEL); "
          "429 = rate limit (wait a minute); 400 = a setting the model doesn't accept.")
    print("\n   Models your key can use:")
    try:
        print("   " + "\n   ".join(sorted(m.id for m in client.models.list())[:20]))
    except Exception as e2:
        print(f"   couldn't list models either: {type(e2).__name__}: {e2}")
