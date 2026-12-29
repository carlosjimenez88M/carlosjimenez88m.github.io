"""Remove accidental lyric quotations from public model paraphrases.

Unmodified provider receipts stay private. This is a presentation safeguard,
not a semantic repair: addresses, labels and numerical results do not change.
"""
from pathlib import Path
import argparse,hashlib,json,re,shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIVATE=ROOT/'.research-cache/qotsa-evolution'
FIELDS={'summary','state','claim_es','counterreading','counterreading_es','unsupported_inference',
        'unsupported_inference_es','event_status_es','paraphrase_es','reason','claim','not_supported_es'}
TOKEN=re.compile(r"[^\W_]+(?:['’][^\W_]+)*",re.UNICODE)
MARK='[formulación literal omitida; véanse las referencias]'


def main(apply=False):
    corpus=[json.loads(s) for s in (PRIVATE/'corpus.jsonl').read_text().splitlines() if s.strip()]
    five=set();three=set();titles={r['title'].casefold() for r in corpus}
    for row in corpus:
        words=[m.group().casefold().replace('’',"'") for m in TOKEN.finditer(row['lyrics'])]
        five.update(tuple(words[i:i+5]) for i in range(max(0,len(words)-4)))
        three.update(tuple(words[i:i+3]) for i in range(max(0,len(words)-2)))
    report=[]
    def redact(text):
        if text.casefold() in titles:return text,0
        matches=list(TOKEN.finditer(text));words=[m.group().casefold().replace('’',"'") for m in matches]
        spans=[]
        for i in range(max(0,len(words)-4)):
            if tuple(words[i:i+5]) in five:spans.append((matches[i].start(),matches[i+4].end()))
        for quote in re.finditer(r'["“]([^"”]+)["”]',text):
            value=quote.group(1)
            if value.casefold() in titles:continue
            w=[m.group().casefold().replace('’',"'") for m in TOKEN.finditer(value)]
            if any(tuple(w[i:i+3]) in three for i in range(max(0,len(w)-2))):spans.append(quote.span())
        if not spans:return text,0
        merged=[]
        for start,end in sorted(spans):
            if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
            else:merged.append((start,end))
        for start,end in reversed(merged):text=text[:start]+MARK+text[end:]
        return text,len(merged)
    def walk(obj):
        total=0
        if isinstance(obj,dict):
            for key,value in obj.items():
                if key in FIELDS and isinstance(value,str):obj[key],n=redact(value);total+=n
                else:total+=walk(value)
        elif isinstance(obj,list):
            for value in obj:total+=walk(value)
        return total
    for path in (HERE/'results').glob('*.json'):
        if path.name=='public-text-audit.json':continue
        obj=json.loads(path.read_text());n=walk(obj)
        if n:
            original_hash=hashlib.sha256(path.read_bytes()).hexdigest()
            if apply:
                backup=PRIVATE/'public-raw-before-redaction'/path.name;backup.parent.mkdir(exist_ok=True)
                if not backup.exists():shutil.copy2(path,backup)
                path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
            report.append({'file':path.name,'redacted_spans':n,'original_sha256':original_hash,
                           'public_sha256':hashlib.sha256(path.read_bytes()).hexdigest() if apply else None})
    output={'scope':'Free-text public model paraphrases only; raw receipts retained privately. No numerical/label/source-address repair.',
            'rule':'Five consecutive lyric words, or three inside a quote, excluding exact song-title fields.',
            'applied':apply,'files':report,'total_redactions':sum(r['redacted_spans'] for r in report)}
    if apply:(HERE/'results/public-text-audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');a=p.parse_args();main(a.apply)
