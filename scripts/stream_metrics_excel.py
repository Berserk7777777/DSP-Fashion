"""Populate the complete flat table into an Artifact Tool-authored XLSX layout.

Uses bounded-memory standard-library OpenXML streaming for the 35.9M-cell source,
retaining all observations and intentional sparse blanks, without a second full
spreadsheet object in RAM. The CSV remains the canonical lossless text source.
"""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
import zipfile

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def column(i):
    name = ''
    while i:
        i, rem = divmod(i - 1, 26)
        name = chr(65 + rem) + name
    return name


def sample(root):
    with (root/'candidate_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(itertools.islice(csv.reader(f),21))
    typed = [rows[0]]
    for row in rows[1:]:
        typed.append([None if not x else x if i in (0,7) else float(x) if i>=8 else int(x) for i,x in enumerate(row)])
    (root/'excel_sample.json').write_text(json.dumps(typed),encoding='utf-8')
    print('Sample prepared:',len(rows)-1,'rows',len(rows[0]),'columns')


def populate(root, output, allow_partial=False):
    expected = json.loads((root/'status.json').read_text())
    if not expected['complete'] and not allow_partial:
        raise ValueError('Incomplete experiment: explicitly allow partial export')
    width = expected['table_columns']
    if width not in (69, 113):
        raise ValueError('Unsupported metric table width: '+str(width))
    template=root/'excel_layout.xlsx'
    temp=output.with_suffix('.xlsx.tmp')
    with zipfile.ZipFile(template) as src:
        xml=src.read('xl/worksheets/sheet1.xml')
        tree=ET.fromstring(xml)
        sheet_data=tree.find(NS+'sheetData')
        header=ET.tostring(sheet_data[0],encoding='unicode')
        template_names=[''.join(cell.itertext()) for cell in sheet_data[0]]
        if 'xl/sharedStrings.xml' in src.namelist():
            strings=ET.fromstring(src.read('xl/sharedStrings.xml'))
            template_names=[(''.join(strings[int(cell.find(NS+'v').text)].itertext())
                if cell.attrib.get('t')=='s' else ''.join(cell.itertext())) for cell in sheet_data[0]]
        # Retain the original namespace; ElementTree's temporary prefixes are valid.
        styles={re.sub(r'\d+$','',c.attrib['r']):c.attrib.get('s','0') for c in sheet_data[1]}
        before,after=re.split(rb'<(?:[A-Za-z_][\w.-]*:)?sheetData\b[^>]*>',xml,maxsplit=1)
        _,after=re.split(rb'</(?:[A-Za-z_][\w.-]*:)?sheetData>',after,maxsplit=1)
        endcell=column(expected['table_columns'])+str(expected['table_rows']+1)
        before=re.sub(rb'<dimension\b[^>]*/>',('<dimension ref="A1:'+endcell+'"/>').encode(),before)
        # Include an ordinary Excel filter without creating a giant Table object.
        if not re.search(rb'<(?:[A-Za-z_][\w.-]*:)?autoFilter\b',after):
            after=('<autoFilter xmlns="'+NS[1:-1]+'" ref="A1:'+endcell+'"/>').encode()+after
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as dest:
            for info in src.infolist():
                if info.filename!='xl/worksheets/sheet1.xml': dest.writestr(copy.copy(info),src.read(info.filename))
            with dest.open('xl/worksheets/sheet1.xml','w',force_zip64=True) as out:
                out.write(before+('<sheetData xmlns="'+NS[1:-1]+'">').encode()+header.encode())
                with (root/'candidate_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                    reader=csv.reader(f)
                    names=next(reader)
                    assert len(names)==width
                    if names!=template_names:
                        raise ValueError('CSV and workbook template headers differ')
                    counts={}
                    sample_rows={}
                    count=0
                    for r,row in enumerate(reader,2):
                        if len(row)!=width: raise ValueError('CSV column count mismatch at row %d'%r)
                        cells=[]
                        for c,value in enumerate(row,1):
                            if not value: continue
                            col=column(c)
                            address=col+str(r)
                            if c in (1,8):
                                cells.append('<c r="%s" t="inlineStr"><is><t>%s</t></is></c>'%(address,escape(value)))
                            else:
                                # Numeric text comes directly from the verified CSV; no float roundtrip.
                                if not re.fullmatch(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',value):
                                    raise ValueError('Unexpected numeric value at '+address)
                                cells.append('<c r="%s" s="%s"><v>%s</v></c>'%(address,styles.get(col,'0'),value))
                        out.write(('<row r="%s">%s</row>'%(r,''.join(cells))).encode())
                        count+=1
                        counts[row[0]]=counts.get(row[0],0)+1
                        if count in (1,expected['table_rows']//2,expected['table_rows']): sample_rows[str(r)]=row
                        if count%50000==0: print('Excel rows written',count,flush=True)
                    assert count==expected['table_rows']
                out.write(b'</sheetData>'+after)
    os.replace(temp,output)
    # Stream-read the saved XML. Verify every row count, typed structure and
    # representative source observations at the start/middle/end.
    seen=0
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        with z.open('xl/worksheets/sheet1.xml') as f:
            for _,element in ET.iterparse(f,events=('end',)):
                if element.tag!=NS+'row': continue
                seen+=1
                key=element.attrib['r']
                if key in sample_rows:
                    actual=['']*width
                    for cell in element:
                        letters=re.sub(r'\d+$','',cell.attrib['r'])
                        idx=0
                        for char in letters: idx=idx*26+ord(char)-64
                        value=cell.find(NS+'v')
                        actual[idx-1]=value.text if value is not None else ''.join(cell.itertext())
                    assert actual==sample_rows[key],('Saved Excel row mismatch',key)
                element.clear()
    assert seen==expected['table_rows']+1
    digest=hashlib.sha256()
    with (root/'candidate_metrics.csv').open('rb') as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b''):
            digest.update(chunk)
    report=dict(complete=expected['complete'],table_rows=count,table_columns=width,method_counts=counts,
                saved_xlsx_rows_including_header=seen,representative_rows_verified=list(sample_rows),
                csv_sha256=digest.hexdigest(),
                workbook_bytes=output.stat().st_size)
    (root/'excel_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--sample-only',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    if args.sample_only: sample(args.root)
    else: populate(args.root,args.output,args.allow_partial)
