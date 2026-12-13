"""
Browser tests for the Streamlit demo, using Playwright with the installed
Google Chrome. They make no model calls, so they cost no tokens.

Run (with the database running):
    python demo/test_ui.py

The script starts its own copy of the app on port 8599, so it does not touch a
copy you already have open on 8501.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PORT = 8599
URL = f"http://localhost:{PORT}"
TIMEOUT = 20_000

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def start_app() -> subprocess.Popen:
    exe = Path(sys.executable).with_name("streamlit.exe" if os.name == "nt" else "streamlit")
    proc = subprocess.Popen(
        [str(exe), "run", str(ROOT / "demo" / "app.py"), "--server.headless", "true",
         "--server.port", str(PORT), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            socket.create_connection(("localhost", PORT), timeout=1).close()
            return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise SystemExit("the app did not start on port %d" % PORT)


def fresh(page: Page) -> None:
    page.goto(URL)
    page.wait_for_selector("[data-testid=stForm]", timeout=TIMEOUT)
    page.wait_for_selector(".st-key-acct_admin1 button", timeout=TIMEOUT)


def error_text(page: Page) -> str:
    page.wait_for_selector("[data-testid=stAlert]", timeout=TIMEOUT)
    return page.inner_text("[data-testid=stAlert]")


def submit(page: Page, username: str, password: str) -> None:
    page.fill("input[type=text]", username)
    page.fill("input[type=password]", password)
    page.click("[data-testid=stFormSubmitButton] button")


def signed_in(page: Page) -> bool:
    try:
        page.wait_for_selector(".page-h", timeout=TIMEOUT)
        return True
    except Exception:
        return False


def overflow(page: Page) -> int:
    return page.evaluate("document.documentElement.scrollWidth - window.innerWidth")


def main() -> None:
    proc = start_app()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 860})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            print("Sign-in screen")
            fresh(page)
            check("shows the title and the sign-in form",
                  page.is_visible("text=Academic Records Assistant") and page.is_visible("[data-testid=stForm]"))
            accts = page.locator(".st-key-accounts button").count()
            check("lists the four demo accounts", accts == 4, f"found {accts}")

            submit(page, "", "")
            check("empty submit asks for a username", "Enter a username" in error_text(page))

            fresh(page)
            submit(page, "student043", "wrong")
            msg = error_text(page)
            check("wrong password is refused and names the demo password",
                  "don't match" in msg and "demo123" in msg)

            fresh(page)
            submit(page, "nobody999", "demo123")
            check("unknown username is refused", "don't match" in error_text(page))

            fresh(page)
            submit(page, "' OR 1=1 --", "demo123")
            check("SQL-like username is refused, not run", "don't match" in error_text(page))

            fresh(page)
            submit(page, "x" * 2000, "demo123")
            check("very long username is refused without a crash", "don't match" in error_text(page))

            print("Keyboard only")
            fresh(page)
            page.focus("input[type=text]")
            page.keyboard.type("student043")
            page.keyboard.press("Tab")
            page.keyboard.type("demo123")
            page.keyboard.press("Enter")
            check("signs in with Tab and Enter only", signed_in(page))

            print("Each role")
            expected = {"student043": ("Carol Tucker", "Student", "Which courses am I taking"),
                        "student028": ("Crystal Robinson", "Student", "Which courses am I taking"),
                        "teacher003": ("Angie Henderson", "Teacher", "Which sections am I teaching"),
                        "admin1": ("Administrator", "Administrator", "How many teachers")}
            for uname, (name, role, example) in expected.items():
                fresh(page)
                page.click(f".st-key-acct_{uname} button")
                ok = signed_in(page)
                side = page.inner_text("[data-testid=stSidebar]") if ok else ""
                main_txt = page.inner_text("[data-testid=stMainBlockContainer]") if ok else ""
                check(f"{uname}: name, role badge and role-specific questions",
                      ok and name in side and role in side and uname in side and example in main_txt,
                      f"sidebar={side[:80]!r}")

            print("Version switch")
            fresh(page)
            page.click(".st-key-acct_student043 button")
            signed_in(page)
            v5_on = page.locator(".pipe .s.on").count()
            check("V5 shows all 7 pipeline steps", v5_on == 7, f"{v5_on} on")
            box = page.locator("[data-testid=stSidebar] [data-testid=stSelectbox] input")
            box.click()
            box.fill("V0")
            page.keyboard.press("Enter")
            page.wait_for_selector(".pipe[data-version=v0]", timeout=TIMEOUT)
            on = page.locator(".pipe .s.on").all_inner_texts()
            check("V0 shows only the SQL writer and the read-only query",
                  on == ["SQL writer", "Read-only query"], f"{on}")

            print("Sign out")
            page.click("[data-testid=stSidebar] button:has-text('Sign out')")
            try:
                page.wait_for_selector("[data-testid=stForm]", timeout=TIMEOUT)
                check("returns to the sign-in screen", True)
            except Exception:
                check("returns to the sign-in screen", False)

            print("Mobile, 375 px wide")
            mob = browser.new_page(viewport={"width": 375, "height": 812})
            mob.on("pageerror", lambda e: errors.append(str(e)))
            fresh(mob)
            check("sign-in screen has no sideways scrolling", overflow(mob) <= 1, f"{overflow(mob)} px")
            mob.click(".st-key-acct_student043 button")
            check("signs in on a phone", signed_in(mob))
            check("question screen has no sideways scrolling", overflow(mob) <= 1, f"{overflow(mob)} px")

            check("no JavaScript errors on any page", not errors, "; ".join(errors[:3]))
            browser.close()
    finally:
        proc.kill()

    passed = sum(ok for _, ok, _ in results)
    print("=" * 52)
    print(f"  {passed}/{len(results)} UI checks passed")
    print("=" * 52)
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
