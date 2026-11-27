"""Build the editable course report source into a verified Chinese PDF and HTML."""
import html
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs' / 'report_content.json'
OUT = ROOT / 'output' / 'pdf'


def pathmmu_table_rows(published):
    labels = ('PubMed', 'EduContent', 'Atlas', 'PathCLS', 'Overall')
    summaries = {}
    for split in ('test_tiny', 'test'):
        path = ROOT / 'output' / 'pathmmu' / split / 'summary.json'
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding='utf-8'))
        scores = summary['scores']
        if all(scores[label]['accuracy_pct'] is not None for label in labels):
            summaries[split] = scores

    def score(split, label, field):
        if split not in summaries:
            return '待测'
        return f'{summaries[split][label][field]:.2f}'

    local_rows = []
    for title, field in [('直接问答（本机）', 'direct_accuracy_pct'), ('PathCoT（本机）', 'accuracy_pct')]:
        local_rows.append([title] + [f"{score('test_tiny', label, field)} / {score('test', label, field)}"
                                   for label in labels])
    return published + local_rows



def register_report_fonts():
    pdfmetrics.registerFont(TTFont('Song', 'C:/Windows/Fonts/simsun.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Hei', 'C:/Windows/Fonts/simhei.ttf'))


def architecture_diagram():
    d = Drawing(475, 190)
    def box(x, y, w, h, text, sub=None):
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=colors.HexColor('#f2f7fc'), strokeColor=colors.HexColor('#c2d8eb')))
        d.add(String(x+w/2, y+h/2+(3 if sub else -3), text, fontName='Hei', fontSize=10, textAnchor='middle', fillColor=colors.HexColor('#375978')))
        if sub:
            d.add(String(x+w/2,y+10,sub,fontName='Song',fontSize=8,textAnchor='middle',fillColor=colors.HexColor('#718b9f')))
    def arrow(x1,y1,x2,y2):
        d.add(Line(x1,y1,x2,y2,strokeColor=colors.HexColor('#7696ad')))
        d.add(Polygon([x2,y2,x2-5,y2+3,x2-5,y2-3],fillColor=colors.HexColor('#7696ad'),strokeColor=None))
    box(0,140,115,40,'病理图像 + 问题','图像 I / 文本 q')
    box(145,140,155,40,'图文预处理','原图或区域 / 文本分词')
    box(330,140,145,40,'共享的 LLaVA-1.5','同一权重用于各阶段')
    arrow(115,160,145,160);arrow(300,160,330,160)
    box(0,77,140,39,'视觉编码器','576 × 1024 视觉特征')
    box(165,77,140,39,'多模态投影层','MLP / 576 × 4096')
    box(330,77,145,39,'语言模型','Vicuna-7B 自回归解码')
    arrow(140,96,165,96);arrow(305,96,330,96)
    for i,(title,sub) in enumerate([('图像描述','Caption'),('任务规划','Decision'),('专家证据','Experts'),('答案聚合','Summary'),('答案复核','Checker')]):
        box(i*98,8,83,42,title,sub)
        if i<4:arrow(i*98+83,29,i*98+98,29)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    register_report_fonts()
    data = json.loads(SOURCE.read_text(encoding='utf-8-sig'))
    styles = {
        'body': ParagraphStyle('body', fontName='Song', fontSize=10, leading=16.5,
            firstLineIndent=20, spaceAfter=7, wordWrap='CJK', alignment=TA_JUSTIFY, allowWidows=False),
        'title': ParagraphStyle('title', fontName='Hei', fontSize=18, leading=27,
            alignment=TA_CENTER, spaceAfter=13, wordWrap='CJK', keepWithNext=True),
        'h1': ParagraphStyle('h1', fontName='Hei', fontSize=14, leading=22, spaceBefore=8, spaceAfter=10, wordWrap='CJK', keepWithNext=True),
        'h2': ParagraphStyle('h2', fontName='Hei', fontSize=11.5, leading=19, spaceBefore=7, spaceAfter=7, wordWrap='CJK', keepWithNext=True),
        'caption': ParagraphStyle('caption', fontName='Song', fontSize=9, leading=15,
            alignment=TA_CENTER, spaceBefore=6, spaceAfter=11, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='Song', fontSize=8.7, leading=13, wordWrap='CJK'),
        'metric': ParagraphStyle('metric', fontName='Song', fontSize=8.1, leading=12, wordWrap='CJK', alignment=TA_CENTER),
        'ref': ParagraphStyle('ref', fontName='Song', fontSize=9, leading=14, spaceAfter=4, wordWrap='CJK'),
        'note': ParagraphStyle('note', fontName='Song', fontSize=9, leading=16, textColor=colors.HexColor('#607184'),
            spaceAfter=9, wordWrap='CJK'),
        'code': ParagraphStyle('code', fontName='Song', fontSize=9, leading=16, wordWrap='CJK',
            backColor=colors.HexColor('#f2f5f8'), borderPadding=9, spaceAfter=12),
    }
    def paragraph(text, style='body'):
        escaped = html.escape(str(text)).replace('\n', '<br/>')
        return Paragraph(escaped, styles[style])

    story, html_parts = [], []
    for section in data['pages']:
        html_parts.append('<section>')
        for index, item in enumerate(section):
            kind = item['type']
            next_kind = section[index + 1]['type'] if index + 1 < len(section) else None
            if kind in {'body','title','h1','h2','caption','note','code','ref'}:
                line = paragraph(item['text'], kind)
                if item.get('keep_with_next') or kind == 'caption' and next_kind == 'table':
                    line.keepWithNext = True
                if kind == 'code' and index >= 2 and section[index - 1].get('keep_with_next') and section[index - 2]['type'] == 'h2':
                    story[-2:] = [KeepTogether([*story[-2:], line])]
                elif not (kind == 'caption' and index and section[index - 1]['type'] == 'architecture'):
                    story.append(KeepTogether([line]) if kind == 'code' else line)
                tag = {'title':'h1','h1':'h2','h2':'h3','code':'pre'}.get(kind, 'p')
                html_parts.append(f'<{tag} class="{kind}">{html.escape(item["text"])}</{tag}>')
            elif kind == 'table':
                raw_rows = item['rows']
                if item.get('pathmmu_rows'):
                    raw_rows = pathmmu_table_rows(raw_rows)
                rows = [[paragraph(cell, 'metric' if item.get('compact') and col else 'cell')
                         for col, cell in enumerate(row)] for row in raw_rows]
                padding = 4 if item.get('compact') else 6
                widths = [475*w/sum(item['widths']) for w in item['widths']]
                table = Table(rows, colWidths=widths, repeatRows=1, hAlign='CENTER')
                table.setStyle(TableStyle([
                    ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                    ('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding),
                    ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eef3f8')),
                    ('LINEABOVE',(0,0),(-1,0),.8,colors.HexColor('#6c8196')),
                    ('LINEBELOW',(0,0),(-1,0),.4,colors.HexColor('#aab9c7')),
                    ('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#8395a7')),
                ]))
                if item.get('pathmmu_rows'):
                    table.setStyle(TableStyle([('BACKGROUND', (0, -2), (-1, -1), colors.HexColor('#eaf4f8'))]))
                story.extend([table,Spacer(1,8)])
                html_parts.append('<table>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(c)).replace(chr(10), "<br>")}</td>' for c in row)+'</tr>' for row in raw_rows)+'</table>')
            elif kind == 'image':
                path = ROOT / item['path']
                image = Image(str(path))
                scale = min(475/image.imageWidth,item.get('max_height',400)/image.imageHeight)
                image.drawWidth,image.drawHeight=image.imageWidth*scale,image.imageHeight*scale
                image.keepWithNext = next_kind == 'caption'
                story.append(image)
                html_parts.append(f'<img src="../../{html.escape(item["path"])}">')
            elif kind == 'samples':
                inventory = json.loads((ROOT/'docs/data_inventory.json').read_text(encoding='utf-8'))
                images=[]
                for row in inventory:
                    image=Image(str(ROOT/row['image']))
                    scale=min(146/image.imageWidth,135/image.imageHeight)
                    image.drawWidth,image.drawHeight=image.imageWidth*scale,image.imageHeight*scale
                    images.append(image)
                    html_parts.append(f'<img class="sample" src="../../{html.escape(row["image"])}">')
                gallery = Table([images, [paragraph(row['id'],'caption') for row in inventory]],colWidths=[158]*3)
                gallery.keepWithNext = next_kind == 'caption'
                story.append(gallery)
            elif kind == 'architecture':
                diagram = architecture_diagram()
                if next_kind == 'caption':
                    diagram = KeepTogether([diagram, paragraph(section[index + 1]['text'], 'caption')])
                story.append(diagram)
                html_parts.append('<pre>图像与问题 → 图文预处理 → LLaVA（CLIP → 投影层 → Vicuna）\nPathCoT：描述 → 规划 → 专家证据 → 聚合 → 复核</pre>')
        html_parts.append('</section>')

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#dbe3ec'))
        canvas.line(60, A4[1]-42, A4[0]-60, A4[1]-42)
        canvas.setFont('Song',8)
        canvas.setFillColor(colors.HexColor('#7c8da0'))
        canvas.drawString(60,A4[1]-33,'大模型原理与技术 · 2026 · 02-Multimodal')
        canvas.drawString(60,32,'PathCoT 课程报告 / 2026-11-25')
        canvas.drawRightString(A4[0]-60,32,str(doc.page))
        canvas.restoreState()
    output=OUT/'PathCoT-02-Multimodal-课程报告.pdf'
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=60,rightMargin=60,topMargin=61,bottomMargin=55,
        title=data['title'],author='',subject='2026 多模态课程项目阶段报告')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    style='body{font-family:SimSun,"Microsoft YaHei",serif;max-width:850px;margin:auto;color:#26384a;line-height:1.9}h1{text-align:center;font-size:25px}h2{font-size:21px}h3{font-size:17px}p{text-indent:2em}p.note,p.caption{text-indent:0;color:#718293;font-size:13px}.caption{text-align:center}section{padding:0 30px} .ref{font-size:13px;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td{padding:12px;border-bottom:1px solid #dce5ec}tr:first-child{background:#eef3f8}img{display:block;max-width:100%;max-height:620px;margin:20px auto}.sample{display:inline-block;width:30%;vertical-align:middle;margin:1%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f8;padding:15px;font:14px/1.8 monospace}@media print{section{padding:0}h2,h3{break-after:avoid}img,tr{break-inside:avoid}thead{display:table-header-group}}'
    (OUT/'PathCoT-课程报告-可编辑预览.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(data['title'])+'</title><style>'+style+'</style>'+''.join(html_parts)+'</html>',encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
