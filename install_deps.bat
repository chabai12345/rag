@echo off
cd /d "%~dp0"
echo Installing core dependencies (Aliyun mirror)...
.venv\Scripts\pip.exe install -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com pyyaml langchain-text-splitters chromadb mcp jieba markitdown pypdf streamlit ragas datasets openai
echo.
if %errorlevel% equ 0 (
    echo Done! Core dependencies installed.
) else (
    echo Some packages failed. Retry might help - just run this script again.
)
pause
