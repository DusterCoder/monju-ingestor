"""Repeat OCR measurements on the same local PDF without modifying original bytes.

Example: MONJU_OCR_WORKERS=24 PYTHONPATH=src python benchmarks/ocr_benchmark.py \
  /path/to/source.pdf --output /tmp/ocr-benchmark.json --pages 13
The JSON contains hashes and metrics, not extracted source text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from monju_ingestor.application.pdf import extract_pdf


def measure(function: Callable[[], Any]) -> tuple[Any, dict[str, float]]:
    stopped = threading.Event()
    peak = 0
    parent = os.getpid()
    def sample() -> None:
        nonlocal peak
        while not stopped.is_set():
            total = 0
            for name in os.listdir('/proc'):
                if not name.isdigit(): continue
                try:
                    status = Path('/proc', name, 'status').read_text()
                    fields = dict(line.split(':', 1) for line in status.splitlines() if ':' in line)
                    if int(name) == parent or int(fields.get('PPid', '-1')) == parent:
                        total += int(fields.get('VmRSS', '0').strip().split()[0])
                except (OSError, ValueError, IndexError): continue
            peak = max(peak, total)
            stopped.wait(.1)
    thread = threading.Thread(target=sample, daemon=True); before = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter(); thread.start()
    try: result = function()
    finally: stopped.set(); thread.join()
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN); self_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime + self_after.ru_utime + self_after.ru_stime - self_before.ru_utime - self_before.ru_stime
    return result, {'wall_seconds': round(wall,4), 'cpu_seconds': round(cpu,4),
                    'average_cpu_percent_one_core': round(100 * cpu / wall, 2), 'sampled_peak_rss_kb': peak}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pages', type=int, default=13); parser.add_argument('--languages', default='ita+eng')
    parser.add_argument('--workers', default='1,4,8,12,16,24'); parser.add_argument('--dpis', default='150,200,300,400')
    args = parser.parse_args()
    info = subprocess.run(['pdfinfo', str(args.pdf)], capture_output=True, check=True, text=True).stdout
    count = int(next(line.split(':',1)[1] for line in info.splitlines() if line.startswith('Pages:')))
    count = min(args.pages, count)
    if count < 1: raise ValueError('At least one page is required')
    report: dict[str, Any] = {'source_sha256': hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                              'page_count': count, 'languages': args.languages, 'configurations': []}
    with tempfile.TemporaryDirectory(prefix='monju-benchmark-') as name:
        temp=Path(name)
        subprocess.run(['pdfseparate','-f','1','-l',str(count),str(args.pdf),str(temp/'page-%d.pdf')], check=True)
        subset = temp/'subset.pdf'
        subprocess.run(['pdfunite',*[str(temp/f'page-{i}.pdf') for i in range(1,count+1)],str(subset)],check=True)
        def baseline() -> list[dict[str, Any]]:
            pages=[]
            for i in range(1,count+1):
                start=time.perf_counter(); image=subprocess.run(['pdftoppm','-f',str(i),'-l',str(i),'-scale-to','2400','-png','-singlefile',str(subset)],capture_output=True,check=True,timeout=120).stdout; render=time.perf_counter()-start
                start=time.perf_counter(); text=subprocess.run(['tesseract','stdin','stdout','-l',args.languages,'--psm','3'],input=image,capture_output=True,check=True,timeout=120).stdout; recognize=time.perf_counter()-start
                pages.append({'page':i,'render_seconds':round(render,4),'ocr_seconds':round(recognize,4),'image_bytes':len(image),'text_sha256':hashlib.sha256(text).hexdigest()})
            return pages
        old, stats=measure(baseline); report['baseline']={**stats,'pages':old, 'omp_thread_limit':os.environ.get('OMP_THREAD_LIMIT', 'not explicitly set'),'tesseract_invocations':count}
        hashes=[p['text_sha256'] for p in old]
        def run(workers: int, dpi: int | None = None, cache: Path | None = None, maximum: int = 2400, mode: str = 'all') -> tuple[dict[str, Any],dict[str,float]]:
            return measure(lambda: extract_pdf(subset,temp/str(uuid4()),uuid4(),uuid4(),ocr_mode=mode,ocr_languages=args.languages,ocr_workers=workers,ocr_dpi=dpi,ocr_max_dimension=maximum,cache_dir=cache))
        for workers in [int(x) for x in args.workers.split(',') if x]:
            result,stats=run(workers)
            page_hashes=[]
            for i in range(1,count+1):
                raw=''.join(unit['raw_text'] for unit in result['units'] if unit['stream_id']=='pdf-ocr' and unit['locator']['page']==i)
                page_hashes.append(hashlib.sha256(raw.encode()).hexdigest())
            entry={**stats,'requested_workers':workers,'effective_workers':result['ocr']['effective_workers'],
                   'ocr_elapsed_seconds':result['ocr']['elapsed_seconds'],'identical_pages':sum(a==b for a,b in zip(hashes,page_hashes)),
                   'ocr_pages':result['ocr']['pages']}
            report['configurations'].append(entry); print('WORKERS',workers,'WALL',stats['wall_seconds'],'SAME',entry['identical_pages'],flush=True)
        for dpi in [int(x) for x in args.dpis.split(',') if x]:
            result,stats=run(4,dpi=dpi)
            hashes_dpi=[hashlib.sha256(''.join(u['raw_text'] for u in result['units'] if u['stream_id']=='pdf-ocr' and u['locator']['page']==i).encode()).hexdigest() for i in range(1,count+1)]
            report.setdefault('dpi',[]).append({**stats,'dpi':dpi,'identical_pages':sum(a==b for a,b in zip(hashes,hashes_dpi)), 'image_sizes':[[p.get('image_width_px'),p.get('image_height_px')] for p in result['ocr']['pages']]})
            print('DPI',dpi,'WALL',stats['wall_seconds'],flush=True)
        result,stats=run(4,dpi=300,maximum=3200)
        high_hashes=[hashlib.sha256(''.join(u['raw_text'] for u in result['units'] if u['stream_id']=='pdf-ocr' and u['locator']['page']==i).encode()).hexdigest() for i in range(1,count+1)]
        report['high_fidelity']={**stats,'identical_pages':sum(a==b for a,b in zip(hashes,high_hashes)),'image_sizes':[[p.get('image_width_px'),p.get('image_height_px')] for p in result['ocr']['pages']]}
        result,stats=run(8,mode='selective')
        report['selective']={**stats,'skipped_pages':sum(p['status']=='SKIPPED' for p in result['ocr']['pages']),'status':result['ocr']['status']}
        cache=temp/'cache'
        for label in ('cold','warm'):
            result,stats=run(4,cache=cache)
            report.setdefault('cache',[]).append({**stats,'state':label,'hits':sum(p.get('cache_hit') is True for p in result['ocr']['pages'])})
            print('CACHE',label,'WALL',stats['wall_seconds'],flush=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == '__main__': main()
