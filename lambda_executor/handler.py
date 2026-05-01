import subprocess
import tempfile
import os
import json
import time

# Supported runtimes (JS optional – may fail if node not installed)
SUPPORTED = {
    "python": ("python3", ".py"),
    "javascript": ("node", ".js")
}


# 🔍 Simple language detection
def detect_language(code: str) -> str:
    code_lower = code.lower()

    if "import " in code_lower or "print(" in code_lower:
        return "python"
    if "console.log" in code_lower or "function" in code_lower:
        return "javascript"

    return "python"  # default fallback


# 🔒 Basic safety checks (MVP level)
def is_code_safe(code: str) -> bool:
    blocked_patterns = [
        "os.system",
        "subprocess",
        "open(",
        "__import__",
        "eval(",
        "exec(",
    ]

    for pattern in blocked_patterns:
        if pattern in code:
            return False

    return True


def lambda_handler(event, context):
    start_time = time.time()

    # 🧠 Handle API Gateway input
    if "body" in event:
        try:
            event = json.loads(event["body"])
        except:
            return {"error": "Invalid JSON in body"}

    print("EVENT RECEIVED:", event)

    code = event.get("code")
    language = event.get("language")

    if not code:
        return {
            "status": "error",
            "message": "Missing 'code' field",
            "received_event": event
        }

    # 🔍 Auto-detect language if not provided
    if not language:
        language = detect_language(code)

    if language not in SUPPORTED:
        return {
            "status": "error",
            "message": f"Unsupported language: {language}",
            "supported": list(SUPPORTED.keys())
        }

    # 🔒 Safety check
    if not is_code_safe(code):
        return {
            "status": "rejected",
            "message": "Unsafe code detected",
        }

    runtime, ext = SUPPORTED[language]

    # 📄 Create temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext, mode="w") as f:
        f.write(code)
        fname = f.name

    try:
        # ▶️ Execute code
        result = subprocess.run(
            [runtime, fname],
            capture_output=True,
            text=True,
            timeout=5  # hard execution limit
        )

        execution_time = round(time.time() - start_time, 4)

        return {
            "status": "success" if result.returncode == 0 else "error",
            "language": language,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "timed_out": False,
            "execution_time": execution_time
        }

    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "language": language,
            "stdout": "",
            "stderr": "Execution timed out",
            "returncode": -1,
            "timed_out": True
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        if os.path.exists(fname):
            os.unlink(fname)