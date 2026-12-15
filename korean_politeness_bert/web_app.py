import os
import sys
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

# Allow running directly
if __name__ == '__main__' and __package__ is None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    from korean_politeness_bert.converter import PolitenessConverter
else:
    from .converter import PolitenessConverter

app = FastAPI(title="BERT Korean Politeness Converter")
converter = None
model_directory = None

@app.on_event("startup")
def load_model():
    global converter
    print("[Web App] Initializing PolitenessConverter...")
    converter = PolitenessConverter(model_dir=model_directory)
    print("[Web App] Converter ready!")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BERT 한국어 정중체 변환기</title>
    <style>
        :root {
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --bg: #f8fafc;
            --card: #ffffff;
            --text: #1e293b;
            --muted: #64748b;
            --border: #e2e8f0;
            --tag-keep: #e2e8f0;
            --tag-replace: #dbeafe;
            --tag-append: #dcfce7;
            --tag-delete: #fee2e2;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans KR", sans-serif;
            background-color: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 2rem 1rem;
            display: flex;
            justify-content: center;
        }
        .container {
            width: 100%;
            max-width: 820px;
        }
        .header {
            text-align: center;
            margin-bottom: 2rem;
        }
        .header h1 {
            font-size: 1.8rem;
            margin-bottom: 0.5rem;
            color: #0f172a;
        }
        .badge {
            display: inline-block;
            background-color: #eff6ff;
            color: var(--primary);
            font-size: 0.85rem;
            font-weight: 600;
            padding: 0.3rem 0.8rem;
            border-radius: 9999px;
            border: 1px solid #bfdbfe;
            margin-bottom: 0.5rem;
        }
        .header p {
            color: var(--muted);
            font-size: 0.95rem;
            margin: 0;
        }
        .card {
            background: var(--card);
            border-radius: 12px;
            padding: 1.75rem;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05), 0 2px 4px -2px rgb(0 0 0 / 0.05);
            border: 1px solid var(--border);
            margin-bottom: 1.5rem;
        }
        .sample-buttons {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 1rem;
        }
        .btn-sample {
            background: #f1f5f9;
            border: 1px solid var(--border);
            color: #334155;
            padding: 0.4rem 0.75rem;
            border-radius: 6px;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-sample:hover {
            background: #e2e8f0;
            border-color: #cbd5e1;
        }
        .form-group {
            margin-bottom: 1rem;
        }
        label {
            display: block;
            font-weight: 600;
            font-size: 0.9rem;
            margin-bottom: 0.4rem;
        }
        textarea {
            width: 100%;
            box-sizing: border-box;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem;
            font-size: 1rem;
            font-family: inherit;
            resize: vertical;
            min-height: 80px;
            outline: none;
            transition: border-color 0.2s;
        }
        textarea:focus {
            border-color: var(--primary);
        }
        .controls {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 0.75rem;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .options {
            display: flex;
            gap: 1rem;
            align-items: center;
            font-size: 0.9rem;
        }
        .btn-submit {
            background: var(--primary);
            color: white;
            border: none;
            padding: 0.6rem 1.5rem;
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.95rem;
            cursor: pointer;
            transition: background-color 0.2s;
        }
        .btn-submit:hover {
            background: var(--primary-hover);
        }
        .result-box {
            display: none;
            margin-top: 1.5rem;
            border-top: 1px solid var(--border);
            padding-top: 1.25rem;
        }
        .res-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--muted);
            margin-bottom: 0.25rem;
        }
        .res-text {
            font-size: 1.2rem;
            font-weight: 600;
            color: #0f172a;
            padding: 0.75rem 1rem;
            background: #f8fafc;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            margin-bottom: 1rem;
        }
        .res-expanded {
            font-size: 1rem;
            color: #334155;
            padding: 0.75rem 1rem;
            background: #f0fdf4;
            border-radius: 8px;
            border: 1px solid #bbf7d0;
            margin-bottom: 1rem;
        }
        .tag-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
            margin-top: 0.5rem;
        }
        .tag-table th, .tag-table td {
            border: 1px solid var(--border);
            padding: 0.4rem 0.6rem;
            text-align: left;
        }
        .tag-table th {
            background: #f8fafc;
        }
        .tag-pill {
            display: inline-block;
            padding: 0.15rem 0.45rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-family: monospace;
            font-weight: 600;
        }
        .pill-keep { background: var(--tag-keep); color: #475569; }
        .pill-replace { background: var(--tag-replace); color: #1e40af; }
        .pill-append { background: var(--tag-append); color: #166534; }
        .pill-delete { background: var(--tag-delete); color: #991b1b; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <span class="badge">BERT Encoder-Only • Non-Autoregressive Tag & Edit</span>
            <h1>한국어 정중체 변환기</h1>
            <p>학교·업무 메시지(사과, 요청, 거절, 일정 조율)를 실시간으로 정중하게 변환합니다.</p>
        </div>

        <div class="card">
            <div class="sample-buttons">
                <button class="btn-sample" onclick="setSample('미안해 ㅠㅠ')">사과: 미안해 ㅠㅠ</button>
                <button class="btn-sample" onclick="setSample('과제 제출 기한을 연장해줘')">요청: 과제 기한 연장</button>
                <button class="btn-sample" onclick="setSample('오늘 회의는 참석하기 어려울 것 같아')">거절: 회의 불참</button>
                <button class="btn-sample" onclick="setSample('내일 몇 시에 시간 돼?')">일정: 시간 조율</button>
                <button class="btn-sample" onclick="setSample('밥 먹었어?')">일상: 식사 안부</button>
            </div>

            <div class="form-group">
                <label for="input-text">변환할 문장 입력 (자유 입력):</label>
                <textarea id="input-text" placeholder="예: 과제 제출 늦어서 미안해"></textarea>
            </div>

            <div class="controls">
                <div class="options">
                    <label>
                        <input type="radio" name="style" value="hapsyo" checked> 합쇼체 (하십시오체)
                    </label>
                    <label>
                        <input type="radio" name="style" value="haeyo"> 해요체 (부드러운 존댓말)
                    </label>
                    <label style="margin-left: 0.5rem;">
                        <input type="checkbox" id="expand-box" checked> 학교·업무 완성문 확장
                    </label>
                </div>
                <button class="btn-submit" onclick="convert()">정중체 변환하기</button>
            </div>

            <div id="result-box" class="result-box">
                <div class="res-label">변환 결과 (기본 정중체)</div>
                <div id="res-direct" class="res-text"></div>

                <div id="expanded-container">
                    <div class="res-label">학교·업무 맞춤형 완성문 (상황 문맥 반영)</div>
                    <div id="res-expanded" class="res-expanded"></div>
                </div>

                <p id="context-decision" hidden></p>
                <div class="res-label" style="margin-top: 1rem;">BERT 토큰별 편집 태그 (LaserTagger/GECToR 메커니즘)</div>
                <div style="overflow-x: auto;">
                    <table class="tag-table" id="tag-table">
                        <thead>
                            <tr>
                                <th>토큰 (Subword)</th>
                                <th>예측된 편집 태그</th>
                            </tr>
                        </thead>
                        <tbody id="tag-tbody"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <script>
        function setSample(text) {
            document.getElementById('input-text').value = text;
            convert();
        }

        async function convert() {
            const text = document.getElementById('input-text').value.trim();
            if (!text) return;

            const style = document.querySelector('input[name="style"]:checked').value;
            const expand = document.getElementById('expand-box').checked;

            const res = await fetch('/api/convert', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text, style, expand})
            });

            const data = await res.json();
            
            document.getElementById('result-box').style.display = 'block';
            document.getElementById('res-direct').innerText = data.direct_converted;

            const expContainer = document.getElementById('expanded-container');
            if (expand && data.converted !== data.direct_converted) {
                expContainer.style.display = 'block';
                document.getElementById('res-expanded').innerText = data.converted;
            } else {
                expContainer.style.display = 'none';
            }

            const tbody = document.getElementById('tag-tbody');
            const context = document.getElementById('context-decision');
            const decision = data.context_decision;
            context.hidden = !decision;
            if (decision) {
                const labels = {plain: '정중체만 적용', apology: '사과 확장', refusal: '거절 확장', causal_refusal: '사유를 연결한 거절'};
                context.textContent = decision.source === 'bert'
                    ? `BERT 문장 판단 ${labels[decision.predicted_strategy]} (${(decision.confidence * 100).toFixed(1)}%) → ${labels[decision.strategy]}`
                    : '긴 입력 전체에 토큰 편집을 적용했습니다.';
            }
            tbody.innerHTML = '';
            for (let i = 0; i < data.tokens.length; i++) {
                const tr = document.createElement('tr');
                const tok = data.tokens[i];
                const tag = data.predicted_tags[i];
                let pillClass = 'pill-keep';
                if (tag.startsWith('REPLACE')) pillClass = 'pill-replace';
                else if (tag.startsWith('APPEND') || tag.startsWith('INSERT')) pillClass = 'pill-append';
                else if (tag === 'DELETE') pillClass = 'pill-delete';

                tr.innerHTML = `<td><strong>${tok}</strong></td><td><span class="tag-pill ${pillClass}">${tag}</span></td>`;
                tbody.appendChild(tr);
            }
        }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_TEMPLATE

@app.post("/api/convert")
async def api_convert(request: Request):
    global converter
    if converter is None:
        converter = PolitenessConverter(model_dir=model_directory)
    data = await request.json()
    text = data.get("text", "")
    style = data.get("style", "hapsyo")
    expand = data.get("expand", False)
    result = converter.convert(text, style=style, expand=expand, include_trace=data.get("include_trace", False))
    return JSONResponse(result)

def start_server(port=8000, model_dir=None):
    global model_directory
    model_directory = model_dir
    print(f"Starting Web GUI at http://localhost:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)

if __name__ == "__main__":
    start_server()
