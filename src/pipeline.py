import os
import httpx
import base64
import numpy as np
from io import BytesIO
from pathlib import Path
from tqdm.auto import tqdm
from dotenv import load_dotenv
from urllib.parse import urlparse
from IPython.display import HTML, display
from docling.datamodel.base_models import InputFormat
from sklearn.metrics.pairwise import cosine_similarity
from langchain_huggingface import HuggingFaceEmbeddings
from docling_core.types.doc.document import DoclingDocument
from typing import Union, Dict, Optional, Literal, Any, List
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling.document_converter import DocumentConverter, FormatOption, PdfFormatOption

from .config import settings

load_dotenv()

FilePath = Union[str, Path]
ChunkingMode = Literal['hybrid', 'hierarchical']
transformer = HuggingFaceEmbeddings(model=settings.MODEL)

pipeline_options = PdfPipelineOptions()

pipeline_options.do_ocr = False
pipeline_options.images_scale = 2.0
pipeline_options.do_table_structure = True
pipeline_options.generate_picture_images =True

class Pipeline:

    def ingest(self, source: FilePath):
        if not self._is_url(source) and not os.path.exists(source) :
            raise FileNotFoundError(f"File {source!r} was not found. Check spelling or ensure it exists")
            
        return self._convert(source, format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)})
    
    def _convert(self, path: FilePath,*, format_options: Optional[Dict[InputFormat, FormatOption]]=None):
        converter = DocumentConverter(format_options=format_options)
        result = converter.convert(path)
        return result.document

    def chunk(self, document: DoclingDocument, *, mode: ChunkingMode = 'hybrid'):
        chunks:List[Dict[str, Any]] = []

        if mode == 'hybrid':
            chunker = HybridChunker()
        elif mode == 'hierarchical':
            chunker = HierarchicalChunker()
        else:
            raise ValueError(f"Unknown chunking mode: {mode!r}. Use 'hybrid' or 'hierarchical'")

        for chunk in chunker.chunk(document):
            chunks.append({"text": chunk.text, "meta": chunk.meta.export_json_dict()})
        
        return chunks

    def _collect_meta(self, document: DoclingDocument)->Dict:
        raw = document.export_to_dict()

        pages = raw.get('pages', {})
        num_pages = len(pages) if isinstance(pages, Dict) else 0

        return {
            "title": raw.get('name') or 'Untitled document',
            'pages': num_pages
        }

    @staticmethod
    def _is_url(source: FilePath)->bool:
        return urlparse(str(source)).scheme in ('http', 'https')
    
    def generate_embeddings(self, texts: List[str])->List[List[float]]:
        return transformer.embed_documents(texts=texts)
    
    def ask_chunks(self, question: str, chunks: List[Dict[str, Any]], top_k = 3)->str:
        query_embeddings = transformer.embed_query(question)
        document_embeddings = self.generate_embeddings([chunk['text'] for chunk in chunks])
        scores = cosine_similarity([query_embeddings], document_embeddings)[0] # type: ignore
        
        order = np.argsort(scores)[::-1][:top_k]
        result = [{'chunk': chunks[i], 'score': float(scores[i])} for i in order]


        def page_range(meta: Dict[str, Any])->str:
            ps = sorted({
                prov.get('page_no')
                for item in meta.get('doc_items', [])
                for prov in (item.get('prov') or [])
                if prov.get('page_no') is not None       
            })

            if not ps: return '—'
            return str(ps[0]) if len(ps) == 1 else f'{ps[0]}-{ps[-1]}'
        
        md = [f"**{question}**", ""]
        for rank, hit in enumerate(result, 1):
            chunk, score = hit['chunk'], hit['score']
            meta = chunk.get('meta', {})
            heading = ' , '.join(meta.get('headings') or [] or '_Untitled section_')
            filename = (meta.get('origin') or {}).get('filename', 'unkown source')
            md +=[
                '---',
                f"### {rank}. {heading}",
                f"**{score *100:.1f}%** match",
                "",
                chunk['text'].strip(),
                "",
                f"*{filename}* · **page {page_range(meta)}**",
                ""
            ]
        return '\n'.join(md)

    def save(self, chunks: List[Dict[str, Any]], *, batch_size: int = 16, timeout: float = 30.0, max_retries: int = 3, show_progress: bool = True, endpoint: Optional[str] = None)->Dict[str, Any]:
        if not chunks:
            print("No chunks to save.")
            return {'saved': 0, 'failed': 0, 'batches': 0}
        
        endpoint = endpoint or settings.UPLOAD_ENDPOINT
        if not endpoint: raise ValueError(
            "No save endpoint configured. Pass endpoint=... explicitly "
            "or set UPLOAD_ENDPOINT in the .env"
        )

        total = len(chunks)
        saved = 0
        failed = 0
        batches_sent = 0
        with httpx.Client(timeout=timeout) as client:
            with tqdm(total=total, desc="Saving chunks", unit='chunk', disable=not show_progress) as pbar:
                for start in range(0, total, batch_size):
                    end = min(start + batch_size, total)
                    batch_chunks = chunks[start:end]

                    payload = {
                        'chunks': [
                            {
                                'text': c['text'],
                                'meta': c.get('meta', {})
                            } for  c in batch_chunks
                        ]
                    }
                    last_error = None
                    for attempt in range(1, max_retries+1):
                        try:
                            response = client.post(endpoint, json=payload)
                            response.raise_for_status()
                            last_error = None
                            break
                        except (httpx.HTTPError, httpx.TimeoutException) as e:
                            last_error = e
                            pbar.set_postfix(status=f'retry {attempt}/{max_retries}')

                    if last_error is None:
                        saved +=len(batch_chunks)
                        batches_sent +=1
                        pbar.set_postfix(status='ok', refresh=True)
                    else:
                        failed +=len(batch_chunks)
                        pbar.set_postfix(status='failed', refresh=True)
                        print(f'Failed to save batch {start}-{end} after {max_retries} attempts: {last_error}') 
                    pbar.update(len(batch_chunks))

        print(f"Saved {saved}/{total} chunks in {batches_sent} batch(es)" + (f" {failed} failed." if failed else ''))
        return {'saved': saved, 'failed': failed, 'batches': batches_sent}
    
    def render_images(self, document: DoclingDocument, width:int=260):
        images = self.collect_images(document=document)
        if not images:
            display(HTML("<em>No Images Found.</em>"))
            return
        
        cards = []
        for i, image in enumerate(images):
            b64 = base64.b64encode(image['data']).decode()
            caption = (image.get('caption') or '').strip() or f"Figure {i + 1}"
            page = image.get('page')
            badge = (
                f'<span style="background:#eef; color: #33a; border-radius:4px;'
                f'padding:1 6px; font-size:11px; margin-left:6px;"> Page {page}</span>'
                if page is not None else ''
            )

            cards.append(
                f'<figure style="margin:0;width:{width}px;">'
                f'<img src="data:image/png;base64,{b64}" '
                f'style"width: 100%; border:1px solid #ddd; border-radius:6px" />'
                f'<figcaption style="font:13px/1.4 sans-serif;color:#444;margin-top:6px">'
                f'{caption}{badge}</figcaption>'
                f'</figure>'
            )

        display(HTML(
            f'<div style="display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start">'
            f'{"".join(cards)}</div>'
        ))

    def collect_images(self, document: DoclingDocument)->List[Dict[str, Any]]:
        images:List[Dict[str, Any]] = []

        for pic in document.pictures:
            image_data = None

            if pic.image and pic.image.pil_image:
                buff = BytesIO()
                pic.image.pil_image.save(buff, format='PNG')
                image_data = buff.getvalue()
            
            page_no = None
            if pic.prov:
                page_no = pic.prov[0].page_no
            
            caption = pic.caption_text(document)
           
            if image_data:
                images.append({
                    "data": image_data,
                    "page": page_no,
                    "caption": caption,
                })

        return images