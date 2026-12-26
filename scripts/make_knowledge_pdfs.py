from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]

def pdf_escape(value):
    return value.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

def make_pdf(source, destination):
    blocks = source.read_text(encoding='utf-8').strip().split('\n\n')
    title = blocks[0]
    sections = blocks[1:]
    pages = []
    for page_num, start in enumerate(range(0, len(sections), 2), 1):
        ops = ['0.15 0.25 0.40 rg', '48 745 516 3 re f']
        def line(value, x, y, size, font='F1'):
            ops.append(f'BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({pdf_escape(value)}) Tj ET')
        line('DEVMENTOR AI / SOFTWARE ENGINEERING NOTES', 48, 762, 9, 'F2')
        line(title, 48, 712, 24, 'F2')
        ops.append('0.12 0.14 0.17 rg')
        y = 673
        for section in sections[start:start+2]:
            heading, body = section.split('\n', 1)
            line(heading, 48, y, 13, 'F2'); y -= 23
            for text in textwrap.wrap(body, width=86):
                line(text, 48, y, 10.5); y -= 16
            y -= 24
        line(f'Original educational reference notes  |  Page {page_num}', 48, 42, 9)
        pages.append('\n'.join(ops).encode('ascii'))
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'', b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>', b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>']
    refs = []
    for stream in pages:
        page_id = len(objects)+1; content_id = page_id+1; refs.append(f'{page_id} 0 R')
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>'.encode())
        objects.append(f'<< /Length {len(stream)} >>\nstream\n'.encode()+stream+b'\nendstream')
    objects[1] = f'<< /Type /Pages /Count {len(refs)} /Kids [{" ".join(refs)}] >>'.encode()
    content = bytearray(b'%PDF-1.4\n'); offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(content)); content.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
    xref = len(content); content.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for offset in offsets[1:]: content.extend(f'{offset:010d} 00000 n \n'.encode())
    content.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode())
    destination.write_bytes(content)

if __name__ == '__main__':
    destination = ROOT / 'data' / 'pdfs'; destination.mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / 'data' / 'notes').glob('*.txt')):
        target = destination / (source.stem + '.pdf'); make_pdf(source, target); print(target.name)
