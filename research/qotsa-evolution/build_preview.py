"""Build isolated, unpublished article and methods readers; never serve repo root."""
from pathlib import Path
import html,json,re,shutil,unicodedata
from urllib.parse import urljoin
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUTPUT=ROOT/'.research-cache/qotsa-evolution/preview'
PUBLIC_RESULTS=(
    'album-bridges.json','album-close-readings.es.json','album-transition-audit.json',
    'execution-summary.json','readings-analysis.json','metadata-blinding-audit.json',
    'subtopic-analysis.json','subtopic-readings.json','subtopic-reading-lock.json',
    'subtopic-close-readings.es.json','subtopic-method-audit.es.json',
    'subtopic-readings-initial.json','subtopic-readings-structural-repair-1.json',
    'source-interpretation-corrections.es.json','credits-audit.json',
)


def render_markdown(text):
    first,body=text.split('\n',1)
    title=first.removeprefix('# ')
    soup=BeautifulSoup(MarkdownIt('commonmark',{'html':False}).enable('table').render(body),'html.parser')
    toc=[]
    for heading in soup.find_all('h2'):
        slug=re.sub(r'[^a-z0-9]+','-',unicodedata.normalize('NFKD',heading.get_text()).encode('ascii','ignore').decode().lower()).strip('-')
        heading['id']=slug
        toc.append('<li><a href="#'+slug+'">'+html.escape(heading.get_text())+'</a></li>')
    for img in list(soup.find_all('img')):
        paragraph=img.parent
        if paragraph.name!='p':continue
        following=paragraph.find_next_sibling()
        figure=soup.new_tag('figure');figure['class']='wide'
        anchor=soup.new_tag('a',href=img['src'])
        anchor['class']='figure-zoom'
        anchor['aria-label']='Ampliar: '+img.get('alt','gráfica')
        mobile=Path(img['src']).with_name(Path(img['src']).stem+'-mobile.svg')
        if (HERE/mobile).exists():
            picture=soup.new_tag('picture')
            source=soup.new_tag('source',srcset=str(mobile),media='(max-width: 700px)')
            picture.append(source);picture.append(img.extract());anchor.append(picture)
        else:anchor.append(img.extract())
        figure.append(anchor)
        caption=soup.new_tag('figcaption')
        if following and following.name=='p' and len(following.find_all('em',recursive=False))==1 and not following.get_text().strip().removeprefix(following.em.get_text().strip()).strip():
            for item in list(following.em.contents):caption.append(item.extract())
            following.decompose()
        button=soup.new_tag('button',type='button')
        button['class']='figure-open';button.string='Ampliar gráfica'
        caption.append(button);figure.append(caption)
        paragraph.replace_with(figure)
    # A fixed local lab is progressively embedded; the link remains a usable
    # fallback in Markdown readers and without JavaScript.
    for anchor in list(soup.find_all('a',href='research-renewal/narrative-explorer.html')):
        if not anchor.get_text().startswith('Explorar los seis casos'):continue
        paragraph=anchor.parent
        if paragraph.name!='p':continue
        figure=soup.new_tag('figure');figure['class']='wide interactive-lab'
        # A declarative shadow tree isolates the laboratory's styles without
        # a nested scrolling viewport or cross-frame sizing channel.
        host=soup.new_tag('section');host['id']='qotsa-narrative-lab'
        host['aria-label']='Laboratorio de contextos, afinidades y lecturas de QOTSA'
        template=soup.new_tag('template');template['shadowrootmode']='open'
        css=(HERE/'research-renewal/narrative-explorer.css').read_text().replace(':root',':host').replace('body{',':host{display:block;')
        style=soup.new_tag('style');style.string=css;template.append(style)
        lab=BeautifulSoup((HERE/'research-renewal/narrative-explorer.html').read_text(),'html.parser')
        lab_main=lab.find('main').extract()
        for link in lab_main.find_all('a',href=True):link['href']=urljoin('research-renewal/',link['href'])
        template.append(lab_main);host.append(template);figure.append(host)
        caption=soup.new_tag('figcaption');caption.append(anchor.extract());figure.append(caption)
        paragraph.replace_with(figure)
    return title,body,str(soup),toc


def page(title,content,toc,style,notebook,completed,methods=False):
    nav='<a href="index.html">Leer el artículo</a>' if methods else '<a href="https://carlosdanieljimenez.com/music-analysis/">Music + NLP</a>'
    if completed:
        nav+='<a href="explorer.html">Explorar canciones</a><a href="metodos.html">Métodos y comprobaciones</a>'
    nav+='<a href="'+notebook+'" download>Cuaderno ejecutado</a>'
    eyebrow='Métodos · fuentes y sensibilidades · lectura local' if methods else ('Estudio ejecutado · 88 letras · ocho álbumes · lectura local' if completed else 'Diseño inicial · lectura local')
    itinerary='<details><summary>Recorrido de esta lectura</summary><ol>'+''.join(toc)+'</ol></details>'
    viewer='<dialog id="figure-viewer" aria-labelledby="figure-title"><div class="figure-toolbar"><h2 id="figure-title">Explorar la gráfica</h2><button type="button" data-action="less" aria-label="Reducir">−</button><span class="zoom-indicator">100%</span><button type="button" data-action="more" aria-label="Aumentar">+</button><button type="button" data-action="fit">Ajustar</button><button type="button" data-action="detail">Detalle</button><button type="button" data-action="close" class="close-figure">Cerrar</button></div><div class="figure-stage"><img alt=""></div><p class="figure-help">Desliza para recorrer la figura. Puedes ampliar el texto o ajustar la vista completa.</p></dialog>'
    lab_script='<script src="research-renewal/narrative-explorer.js" defer></script>' if 'id="qotsa-narrative-lab"' in content else ''
    return '<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>'+html.escape(title)+'</title><style>'+style+'</style><main><nav>'+nav+'</nav><p class="eyebrow">'+eyebrow+'</p><article><h1>'+html.escape(title)+'</h1>'+itinerary+content+'</article></main>'+viewer+'<script src="reader.js" defer></script>'+lab_script+'</html>'


def build():
    completed=(HERE/'post.es.md').exists()
    source=(HERE/('post.es.md' if completed else 'brief.es.md')).read_text()
    title,body,rendered,toc=render_markdown(source)
    notebook='analisis-qotsa-es.ipynb' if completed else 'diseno-y-calibracion-es.ipynb'
    style=(HERE/'reader.css').read_text()+'\nimg{max-width:100%;height:auto}figure>a{display:block}h1{margin-top:28px}details a{font-size:15px}details ol{padding-left:20px}nav a{white-space:nowrap}'
    target=OUTPUT/'local/qotsa-evolution';target.mkdir(parents=True,exist_ok=True)
    (target/'index.html').write_text(page(title,rendered,toc,style,notebook,completed))
    shutil.copy2(HERE/'reader.js',target/'reader.js')
    for name in ('protocol.es.md','subtopic-rubric.json','semantic-controls.json','control-results.json','control-reader-results.json',notebook):
        shutil.copy2(HERE/name,target/name)
    for folder in ('figures','empirical_figures','story_figures','subtopic_figures'):
        if (HERE/folder).exists():shutil.copytree(HERE/folder,target/folder,dirs_exist_ok=True)
    renewal=HERE/'research-renewal'
    if renewal.exists():
        renewal_target=target/'research-renewal';renewal_target.mkdir(exist_ok=True)
        shutil.copytree(renewal/'figures',renewal_target/'figures',dirs_exist_ok=True)
        if (renewal/'specialist_figures').exists():
            shutil.copytree(renewal/'specialist_figures',renewal_target/'specialist_figures',dirs_exist_ok=True)
        for result in renewal.glob('*.json'):shutil.copy2(result,renewal_target/result.name)
        for name in ('narrative-explorer.html','narrative-explorer.css','narrative-explorer.js',
                     'nlp-specialist-review.es.md','narrative-nlp-wording-audit.es.md',
                     'ai-engineer-review.es.md','literary-specialist-review.es.md',
                     'independent-pass-1.es.md','independent-pass-2.es.md','independent-pass-3.es.md',
                     'new-pass-1-20261029.es.md','new-pass-2-20261029.es.md','new-pass-3-20261029.es.md',
                     'new-visual-audit-20261029.es.md'):
            if (renewal/name).exists():shutil.copy2(renewal/name,renewal_target/name)
    if completed:
        shutil.copy2(HERE/'explorer.html',target/'explorer.html')
        methods=HERE/'metodos.es.md'
        if methods.exists():
            mt,mb,mr,mc=render_markdown(methods.read_text())
            (target/'metodos.html').write_text(page(mt,mr,mc,style,notebook,completed,methods=True))
            shutil.copy2(methods,target/methods.name)
        (target/'results').mkdir(exist_ok=True)
        for name in PUBLIC_RESULTS:shutil.copy2(HERE/'results'/name,target/'results'/name)
    # Ignored local Hugo bundle; never changes public content/post.
    local=ROOT/'content/local/qotsa-evolution';local.mkdir(parents=True,exist_ok=True)
    (local/'index.md').write_text('---\ntitle: '+json.dumps(title,ensure_ascii=False)+'\ndraft: true\nlayout: qotsa-evolution\nurl: /local/qotsa-evolution/\n---\n\n'+body)
    template='<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>{{ .Title }} — lectura local</title><style>'+style+'</style><main><nav><a href="/music-analysis/">Music + NLP</a><a href="explorer.html">Explorador</a><a href="metodos.html">Métodos y comprobaciones</a><a href="'+notebook+'" download>Cuaderno ejecutado</a></nav><p class="eyebrow">Estudio ejecutado · lectura local</p><article><h1>{{ .Title }}</h1>{{ .Content }}</article></main></html>'
    (ROOT/'layouts/local').mkdir(parents=True,exist_ok=True)
    (ROOT/'layouts/local/qotsa-evolution.html').write_text(template)
    for child in target.iterdir():
        if child.name=='index.html':continue
        if child.is_dir():shutil.copytree(child,local/child.name,dirs_exist_ok=True)
        else:shutil.copy2(child,local/child.name)
    print('Local reader: http://127.0.0.1:1316/local/qotsa-evolution/')
    print('Serve only .research-cache/qotsa-evolution/preview; no public deployment.')


if __name__=='__main__':build()
