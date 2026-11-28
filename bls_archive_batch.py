"""从用户保存的 BLS 历史网页生成 PDF 下载清单，并可尝试批量下载。

使用示例：
    ./.venv/bin/python bls_archive_batch.py --list-only
    ./.venv/bin/python bls_archive_batch.py

只处理 2015-01 至 2026-10 的 Employment Situation，不会修改已有的 FRED/ALFRED 数据。
"""

import argparse
import csv
import datetime as dt
import html
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
BLS_FOLDER = ROOT / "data" / "release_records" / "bls"
RELEASE_ROOT = BLS_FOLDER.parent
ARCHIVE_URL = "https://www.bls.gov/bls/news-release/empsit.htm"

MONTHS = {
    name: i
    for i, name in enumerate((
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ), 1)
}
MONTH_PATTERN = re.compile(
    r"\b(" + "|".join(MONTHS) + r")\s+(20\d{2})\s+Employment\s+Situation\b",
    re.IGNORECASE,
)
ARCHIVE_PDF_PATTERN = re.compile(r"/news\.release/archives/empsit_[^/?#]+\.pdf$", re.IGNORECASE)


def is_valid_pdf(file_path):
    """判断文件是否像有效 PDF；完整性仍需后续抽样检查。"""
    if not file_path.exists() or file_path.stat().st_size < 1000:
        return False
    with file_path.open("rb") as f:
        return f.read(5) == b"%PDF-"


def get_html_file():
    """兼容 Chrome 保存文件时产生的 .html.html 后缀。"""
    candidates = sorted(
        [p for p in BLS_FOLDER.glob("bls_employment_archive.html*") if p.is_file()],
        key=lambda p: (len(p.name), p.name),
    )
    if not candidates:
        raise FileNotFoundError(
            "找不到 data/release_records/bls/bls_employment_archive.html（也接受 .html.html）。\n"
            "请先从 BLS 历史档案网页用 Chrome 保存 HTML 到该文件夹。"
        )
    return candidates[0]


def get_release_date(pdf_url):
    """从官方 PDF 路径中的 MMDDYYYY 提取发布日期；不能识别时留空。"""
    match = re.search(r"empsit_(\d{2})(\d{2})(\d{4})\.pdf", pdf_url, re.IGNORECASE)
    if not match:
        return ""
    try:
        return dt.date(int(match.group(3)), int(match.group(1)), int(match.group(2))).isoformat()
    except ValueError:
        return ""


def parse_archive(archive_path):
    soup = BeautifulSoup(archive_path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    entries = {}
    for li in soup.find_all("li"):
        anchors = li.find_all("a", href=True)
        for a in anchors:
            match = MONTH_PATTERN.search(a.get_text(" ", strip=True))
            if not match:
                continue
            year = int(match.group(2))
            month = MONTHS[match.group(1).capitalize()]
            if year < 2015 or year > 2026 or (year == 2026 and month > 10):
                continue
            month_key = f"{year}-{month:02d}"

            # 找当前月份的官方 PDF 链接。不要依赖可能有误的 aria-label。
            html_url = urljoin(ARCHIVE_URL, a["href"])
            html_stem = Path(urlparse(html_url).path).stem.lower()
            pdf_candidates = []
            for other in anchors:
                url = urljoin(ARCHIVE_URL, other["href"])
                parsed = urlparse(url)
                if parsed.hostname and parsed.hostname.lower().endswith(".bls.gov") and ARCHIVE_PDF_PATTERN.search(parsed.path):
                    pdf_candidates.append(url)
            same_stem = [u for u in pdf_candidates if Path(urlparse(u).path).stem.lower() == html_stem]
            if same_stem:
                pdf_url = same_stem[0]
            elif len(pdf_candidates) == 1:
                pdf_url = pdf_candidates[0]
            elif html_stem.startswith("empsit_"):
                pdf_url = html_url.rsplit(".", 1)[0] + ".pdf"
            else:
                continue
            if not ARCHIVE_PDF_PATTERN.search(urlparse(pdf_url).path):
                continue
            entries[month_key] = {
                "employment_month": month_key,
                "release_date_from_url": get_release_date(pdf_url),
                "source_url": pdf_url,
                "local_filename": f"BLS_Employment_{month_key}.pdf",
                "status": "PENDING",
                "http_code": "",
                "note": "",
            }
    return [entries[k] for k in sorted(entries)]


def find_existing(row):
    for folder in (BLS_FOLDER, RELEASE_ROOT):
        path = folder / row["local_filename"]
        if is_valid_pdf(path):
            return path
    return None


def write_manifest(rows):
    BLS_FOLDER.mkdir(parents=True, exist_ok=True)
    target = BLS_FOLDER / "bls_pdf_manifest.csv"
    fields = ["employment_month", "release_date_from_url", "source_url", "local_filename", "status", "http_code", "note"]
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target


def write_links(rows):
    """即使网站阻止 requests，仍可得到可点击的官方 PDF 链接清单。"""
    links = []
    for row in rows:
        if row["status"] == "EXISTING" or row["status"] == "SAVED":
            continue
        url = html.escape(row["source_url"], quote=True)
        month = html.escape(row["employment_month"])
        links.append(f'<li><a href="{url}" target="_blank" rel="noopener">{month} — BLS 官方 PDF</a></li>')
    page = ("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
            "<title>BLS 待下载 PDF 链接</title><body>"
            "<h2>BLS 非农历史报告：未下载的官方链接</h2>"
            "<p>仅用于手动补漏，不代表这些报告已经下载。</p><ol>"
            + "\n".join(links) + "</ol></body></html>")
    target = BLS_FOLDER / "bls_pending_pdf_links.html"
    target.write_text(page, encoding="utf-8")
    return target


def download(rows):
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    })
    stopped = False
    for pos, row in enumerate(rows, 1):
        existing = find_existing(row)
        if existing:
            row["status"] = "EXISTING"
            row["note"] = f"Existing PDF: {existing.relative_to(ROOT)}"
            print(f"[{pos}/{len(rows)}] EXISTS {row['employment_month']}")
            continue
        if stopped:
            row["status"] = "NOT_TRIED_AFTER_BLOCK"
            continue
        out = BLS_FOLDER / row["local_filename"]
        print(f"[{pos}/{len(rows)}] Download {row['employment_month']} ...", flush=True)
        try:
            response = session.get(row["source_url"], timeout=(12, 50))
            row["http_code"] = str(response.status_code)
            if response.status_code in (403, 429):
                row["status"] = f"BLOCKED_{response.status_code}"
                row["note"] = "BLS blocked automated access; stop further requests. See clickable links HTML."
                print(f"BLS 返回 {response.status_code}，停止批量请求，避免继续触发限制。")
                stopped = True
                continue
            response.raise_for_status()
            content = response.content
            if len(content) < 1000 or not content.startswith(b"%PDF-"):
                row["status"] = "INVALID_RESPONSE"
                row["note"] = "Server response was not a valid PDF."
                continue
            temp = out.with_suffix(".pdf.part")
            temp.write_bytes(content)
            temp.replace(out)
            row["status"] = "SAVED"
            row["note"] = f"Downloaded {len(content)} bytes"
            print(f"SAVED {out.name}")
            time.sleep(2)  # 控制访问频率
        except requests.RequestException as error:
            row["status"] = "FAILED"
            row["note"] = str(error)[:350]
            print(f"FAILED: {error}")
            time.sleep(2)
        except OSError as error:
            row["status"] = "FILE_ERROR"
            row["note"] = str(error)[:350]
            print(f"FILE ERROR: {error}")


def main():
    parser = argparse.ArgumentParser(description="从已保存的 BLS HTML 生成清单并下载历史 PDF。")
    parser.add_argument("--list-only", action="store_true", help="仅生成清单；不访问网站")
    args = parser.parse_args()
    archive_path = get_html_file()
    rows = parse_archive(archive_path)
    print(f"已读取本地网页: {archive_path}")
    print(f"找到 {len(rows)} 个月份的 BLS 官方 PDF 链接。")
    if not rows:
        print("未找到报告链接。请检查 HTML 是否完整且为 Employment Situation 历史档案。"); return
    if len(rows) != 141:
        print("提醒：预期约 141 份，数量不同。请人工核对归档目录；不要补造不存在的月份。")
    if "2025-10" not in {r["employment_month"] for r in rows}:
        print("2025-10 未在报告链接中（BLS 官方说明该月未单独发布）。")
    if args.list_only:
        for row in rows:
            existing = find_existing(row)
            if existing:
                row["status"] = "EXISTING"
                row["note"] = str(existing.relative_to(ROOT))
    else:
        download(rows)
    manifest = write_manifest(rows)
    links = write_links(rows)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("\n状态统计:")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
    print(f"清单文件: {manifest.relative_to(ROOT)}")
    print(f"待下载链接: {links.relative_to(ROOT)}")
    print("普通 FRED 和 ALFRED 文件不会被改动。")


if __name__ == "__main__":
    main()
