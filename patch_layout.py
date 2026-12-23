import re

with open("app.py", "r", encoding="utf-8") as f:
    content = f.read()

# 1. CSS patch
css_old = r"""    div\[data-testid="stVerticalBlock"\]:has\(\.qrr-chat-anchor\) \.stTextArea label \{
        display: none !important;
    \}
    div\[data-testid="stVerticalBlock"\]:has\(\.qrr-chat-anchor\) \.stTextArea textare"""

css_new = r"""    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea label {
        display: none !important;
    }

    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput,
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stFileUploader {
        margin-bottom: 8px !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput > div > div {
        background-color: rgba(30, 34, 40, 0.6) !important;
        border: 1px solid #3d444d !important;
        border-radius: 8px !important;
    }
    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextInput input {
        color: #e0e0e0 !important;
    }

    div[data-testid="stVerticalBlock"]:has(.qrr-chat-anchor) .stTextArea textare"""

content = re.sub(css_old, css_new, content)

# 2. Add extra paddingBottom to JS mainContainer, and pad container itself.
js_old = r"""                            vertical_container\.setAttribute\('style', 'position: \nfixed; bottom: 30px; padding: 10px 14px; margin-top:0; background-color: #212529\n; background-image: linear-gradient\(#212529, #212529\), linear-gradient\(to right,\n #3b82f6, #8b5cf6\); background-origin: border-box; background-clip: padding-box,\n border-box; border: 2px solid transparent; border-radius: 20px; box-shadow: 0 4\npx 16px rgba\(0, 0, 0, 0\.4\); z-index: 10; overflow: hidden; box-sizing: border-bo\nx;'\);"""

js_old = """                            vertical_container.setAttribute('style', 'position: \\nfixed; bottom: 30px; padding: 10px 14px; margin-top:0; background-color: #212529\\n; background-image: linear-gradient(#212529, #212529), linear-gradient(to right,\\n #3b82f6, #8b5cf6); background-origin: border-box; background-clip: padding-box,\\n border-box; border: 2px solid transparent; border-radius: 20px; box-shadow: 0 4\\npx 16px rgba(0, 0, 0, 0.4); z-index: 10; overflow: hidden; box-sizing: border-bo\\nx;');"""

content = content.replace("mainContainer.style.paddingBottom = \"150px\";", "mainContainer.style.paddingBottom = \"350px\";")
content = content.replace("vertical_container.setAttribute('style', 'position: \nfixed; bottom: 30px; padding: 10px 14px; margin-top:0;", "vertical_container.setAttribute('style', 'position: \nfixed; bottom: 30px; padding: 14px 14px 20px 14px; margin-top:0;")


with open("app.py", "w", encoding="utf-8") as f:
    f.write(content)
