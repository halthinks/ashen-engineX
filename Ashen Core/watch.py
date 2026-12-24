# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added Python 3.10 hashlib fallback and generalized positive even PNG frame dimension support.
"""Make a local WebM from completed pictures using the locked Pillow build.

One opaque WebP key frame contains one raw VP8 picture. Store those pictures
directly in a seekable WebM. One cluster per picture keeps memory independent
of running time. No command shell, installed codec, server or network.
"""
import hashlib
from hashlib import sha256
from pathlib import Path
from html import escape
from urllib.parse import quote
import io
import json
import os
import struct
import tempfile
from PIL import Image


def number(value):
    return value.to_bytes(max(1, (value.bit_length()+7)//8), 'big')


def element(key, value):
    if isinstance(value, int):
        value = number(value)
    n = len(value)
    size = ((n+1).bit_length()+6)//7
    return number(key) + ((1 << (7*size)) | n).to_bytes(size, 'big') + value


def picture(files, size):
    canvas = Image.new('RGB', (size[0]*len(files), size[1]))
    for i, path in enumerate(files):
        with Image.open(path) as source:
            if source.format != 'PNG' or source.size[0] <= 0 or source.size[1] <= 0 or source.size[0] % 2 or source.size[1] % 2:
                raise ValueError("Check picture size and format")
            canvas.paste(source.convert('RGB').resize(size, Image.Resampling.LANCZOS), (i*size[0], 0))
    stream = io.BytesIO()
    canvas.save(stream, 'WEBP', lossless=False, quality=91, method=1)
    raw = stream.getvalue()
    if len(raw) < 20 or raw[8:16] != b'WEBPVP8 ':
        raise ValueError("Expected one VP8 key frame")
    chunk_len = int.from_bytes(raw[16:20], 'little')
    if chunk_len < 10 or 20 + chunk_len > len(raw):
        raise ValueError("Truncated VP8 key frame")
    data = raw[20:20 + chunk_len]
    if (data[0] & 1 or data[3:6] != b'\x9d\x01\x2a'
            or struct.unpack('<HH', data[6:10]) != canvas.size):
        raise ValueError("Expected one VP8 key frame")
    return data


def write_movie(stream, rows, fps, size):
    e = element
    header = (e(0x4286, 1)+e(0x42f7, 1)+e(0x42f2, 4)+e(0x42f3, 8)
              +e(0x4282, b'webm')+e(0x4287, 2)+e(0x4285, 2))
    stream.write(e(0x1a45dfa3, header)+number(0x18538067))
    length = stream.tell()
    stream.write(bytes(8))
    start = stream.tell()
    # Units of ten microseconds. Round each absolute time independently.
    stream.write(e(0x1549a966, e(0x2ad7b1, 10000)+e(0x4d80, b'Ashen')+e(0x5741, b'Ashen')
                   +e(0x4489, struct.pack('>d', len(rows)*100000/fps))))
    video = e(0xb0, len(rows[0])*size[0])+e(0xba, size[1])
    track = (e(0xd7, 1)+e(0x73c5, 1)+e(0x83, 1)+e(0x86, b'V_VP8')
             +e(0x23e383, round(1e9/fps))+e(0xe0, video))
    stream.write(e(0x1654ae6b, e(0xae, track)))
    cues = bytearray()
    for i, files in enumerate(rows):
        if i % fps == 0:
            print(f"Making a viewing copy · {i} of {len(rows)}", flush=True)
        tick = round(i*100000/fps)
        position = e(0xf7, 1)+e(0xf1, stream.tell()-start)
        cues.extend(e(0xbb, e(0xb3, tick)+e(0xb7, position)))
        block = b'\x81\x00\x00\x80'+picture(files, size)
        stream.write(e(0x1f43b675, e(0xe7, tick)+e(0xa3, block)))
    stream.write(e(0x1c53bb6b, cues))
    end = stream.tell()
    stream.seek(length)
    stream.write(((1 << 56) | (end-start)).to_bytes(8, 'big'))
    stream.seek(end)
    print(f"Viewing copy · {len(rows)} of {len(rows)}", flush=True)


def digest(p):
    with p.open('rb') as f:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(f, 'sha256').hexdigest()
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
        return h.hexdigest()


def movie(root, rows, fps, size=(960,540)):
    temp = None
    try:
        key = sha256(str(('vp8-91-v1', len(rows), fps, size)).encode())
        for row in rows:
            for p in row:
                key.update(bytes.fromhex(digest(p)))
        name = 'Film-' + key.hexdigest()[:24] + '-'
        for saved in root.glob(name+'*.webm'):
            if saved.resolve() == saved and saved.is_file() and saved.stat().st_nlink == 1 and saved.name == name+digest(saved)+'.webm':
                return saved.name
        with tempfile.NamedTemporaryFile(dir=root, suffix='.tmp', delete=False) as stream:
            temp = Path(stream.name)
            write_movie(stream, rows, fps, size)
        dest = root/(name+digest(temp)+'.webm')
        if dest.exists():
            raise FileExistsError("Keep the existing file separate")
        temp.rename(dest)
        return dest.name
    except Exception as error:
        print('Viewing copy unavailable.', type(error).__name__,
              'Keep your take. Choose Inspect original frames.', flush=True)
        return ''
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


STYLE = """<style>
*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#10191b;color:#f4eee0;font:16px/1.5 system-ui}
article,header,section,footer{width:min(95%,1480px);margin:auto}header{padding:22px 0 8px}
h1,h2{font:normal clamp(30px,3.4vw,56px)/1.08 Georgia;margin:.18em 0}h2{font-size:30px}p{margin:.6em 0}
a{color:#97ded3;text-underline-offset:4px}small,.eyebrow{color:#edbb84;letter-spacing:.14em;font-size:13px;font-weight:600}
button,select,summary{cursor:pointer}button,select{background:#213236;color:#f8f0e2;font:inherit;padding:9px 14px;border:1px solid #486066;border-radius:6px}
button:hover,select:hover{border-color:#e9b579}button:disabled{opacity:.55;cursor:default}button#play{font-weight:bold;background:#ffc388;color:#13242a;border-color:transparent}
:focus-visible{outline:3px solid #acf7e7;outline-offset:3px}
.bar,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0}.row{gap:14px}
section,footer{padding:25px 0;border-top:1px solid #385052;margin-top:20px}
.grid,.sides{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:12px}
.sides{grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:0}.sides>*{min-width:0}figure{margin:0}
figcaption{margin:6px 0 12px}img,video{display:block;width:100%}p,figcaption,h2,.row{overflow-wrap:anywhere}
.strip{display:grid;grid-template-columns:repeat(6,1fr);gap:4px}
#cinema{margin:auto;max-width:min(100%,94.4vw,184vh);overflow:hidden;background:#070f11}
#cinema.solo{max-width:min(100%,88vh)}#cinema.crop video{width:200%;max-width:none}#cinema.right video{margin-left:-100%}
#cinema.solo .sides{--n:1!important}
#rail{accent-color:#efb47b;flex:1;min-width:130px}output{font-variant-numeric:tabular-nums}
#status{color:#a5dcce}#inspect{border-color:#a5dcce}
[hidden]{display:none!important}details{margin:14px 0}summary{color:#ffcb93}
@media(max-width:640px){body{font-size:15px}button,select{padding:9px 10px}.bar{gap:6px}.strip{grid-template-columns:repeat(3,1fr)}}
</style>"""


def header(title, tag):
    return ('<!doctype html><html lang="en-GB"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'media-src \'self\' file:; img-src \'self\' file:; style-src \'unsafe-inline\'; '
            'script-src \'unsafe-inline\'"><title>Ashen · '+escape(title)+'</title>'+STYLE+
            '<body><header><div class="eyebrow">ASHEN &nbsp; / &nbsp; '+escape(tag)+
            '</div><h1>'+escape(title)+'</h1></header>')


def player(root, rows, keys, fps, labels, bridge=False):
    names = [[quote(f.relative_to(root).as_posix()) for f in pair] for pair in rows]
    paired = len(labels)==2
    still = len(rows)==1
    film = '' if still else movie(root, rows, fps, (640,360) if fps==6 else (960,540) if paired else (1920,1080) if bridge else (1280,720))
    sides = ''.join(f'<a class="full" href="{path}" target="_blank" rel="noopener">'
                    f'<img alt="{escape(label)}" src="{path}"></a>' for path,label in zip(names[0], labels))
    options = ('<select id="take" aria-label="View"><option value="both">Side by side</option>'+
               ''.join(f'<option value="{i}">{escape(s)}</option>' for i,s in enumerate(labels))+
               '</select>') if paired else '<select id="take" aria-label="View" hidden><option value="both">One take</option></select>'
    count = len(rows)
    summary = ' &nbsp; / &nbsp; '.join(map(escape, labels))
    if still:
        return f'<article><p>{summary} · F{keys[0]:03} · Select either picture for full size.</p><div class="sides" style="--n:{len(labels)}">{sides}</div></article>'
    film_link = (f'<a href="{film}">Open viewing copy</a> · Silent, compressed WebM. ' if film else '')
    note = 'Preparing your film…' if film else 'No viewing copy. Inspect the originals below.'
    arch = '<button id="arch">Arch · 143</button>' if 143 in keys else ''
    data = json.dumps(dict(files=names, frames=keys, fps=fps, film=film), separators=(',',':'))
    return f"""<article><p>{summary} &nbsp; · &nbsp; {count/fps:g} s · {count} frames · {fps} fps</p>
<div id="cinema" class="{'pair' if paired else 'solo'}">
<video muted playsinline preload="auto" hidden></video>
<div class="sides" style="--n:{len(labels)}">{sides}</div></div>
<div class="bar"><button id="play" disabled>Play my film</button>
<button id="inspect" aria-pressed="false">Inspect original frames</button>
{options}<select id="speed" aria-label="Playback speed"><option value="1">1×</option><option value=".25">¼ speed</option></select>
<button id="wait" hidden>Wait for every frame</button>
<button id="back" aria-label="Previous frame">−1</button><button id="next" aria-label="Next frame">+1</button>
{arch}<button id="rewind">Rewind</button></div>
<div class="row"><input id="rail" type="range" value="0" min="0" max="{count-1}" aria-label="Frame"><output>F{keys[0]:03}</output></div>
<p role="status" id="status">{note}</p>
<details><summary>Picture files and playback help</summary><p>{film_link}Select an original to open the full PNG. Wait mode checks every picture before advancing. It can take longer than the film. Use the arrow keys for single steps or space to play and pause. Rewind moves the playhead only. If playback fails, reopen the whole folder and inspect the originals.</p>
<div class="files">{' '.join('<p>F%03d · '%k+' · '.join(f'<a href="{v}">{escape(label)}</a>' for label,v in zip(labels,line))+'</p>' for k,line in zip(keys,names))}</div></details>
<noscript>Open the files above directly. Interactive controls need JavaScript.</noscript></article>
<script>const source={data};\n"""+CONTROLS+'</script>'


CONTROLS = """
(()=>{
const $=id=>document.getElementById(id), v=document.querySelector('video'), stage=$('cinema'),
 panels=stage.querySelector('.sides'), links=[...panels.querySelectorAll('a')],
 play=$('play'),inspect=$('inspect'),wait=$('wait'),rail=$('rail'),speed=$('speed'),
 label=document.querySelector('output'), status=$('status'), take=$('take'),
 {files,frames,fps,film}=source, last=files.length-1
let index=0, full=false, available=false, serial=0, running=false, timer, failed=false
const stamp=i=>'F'+String(frames[i]).padStart(3,'0')
const limit=i=>Math.max(0,Math.min(last,i))
function position(i){
 index=limit(i); rail.value=index
 label.textContent=stamp(index)+' · '+(frames[index]/(frames[last]>119?30:fps)).toFixed(2)+' s'
}
function view(){
 let both=take.value==='both'
 stage.classList.toggle('solo',!both||links.length===1)
 stage.classList.toggle('crop',!both)
 stage.classList.toggle('right',take.value==='1')
 links.forEach((a,j)=>a.hidden=!both&&j!==+take.value)
}
function stop(){
 serial++;running=false;clearTimeout(timer);v.pause()
 play.textContent='Play my film';wait.textContent='Wait for every frame'
}
function mode(originals){
 full=originals;panels.hidden=!full;v.hidden=full; wait.hidden=!full
 inspect.setAttribute('aria-pressed',String(full))
}
function info(){
 status.textContent=full?((failed?'Viewing copy unavailable. ':'')+'Original PNGs · Select a picture for full size. Wait mode may run slowly.'):
 'Viewing copy · Choose Inspect for lossless pictures. Rewind keeps your edit.'
}
async function show(i,id){
 const start=performance.now()
 const pics=files[i].map(path=>{const pic=new Image();pic.src=path;return pic})
 try{await Promise.all(pics.map(p=>p.decode()))}
 catch{if(serial===id){stop();mode(true);status.textContent=stamp(i)+' incomplete. Keep this take. Check both folders and retry under a new name.'}return}
 if(serial!==id)return
 links.forEach((a,j)=>{pics[j].alt=a.firstElementChild.alt;a.href=files[i][j];a.replaceChildren(pics[j])})
 mode(true);position(i);info()
 if(running){
  if(i===last){stop();return}
  timer=setTimeout(()=>requestAnimationFrame(()=>{if(serial===id)show(i+1,id)}),
     Math.max(0,1000/fps/Number(speed.value)-(performance.now()-start)))
 }
}
function jump(i){stop();show(limit(i),serial)}
function fallback(){
 if(failed)return
 failed=true;available=false;play.disabled=true;play.hidden=true
 jump(index)
}
function progress(){
 if(!v.paused&&!full){
  position(Math.floor(v.currentTime*fps+.0001))
  requestAnimationFrame(progress)
 }
}
play.onclick=async()=>{
 if(!v.paused){stop();return}
 if(!available)return
 const resume=!full && !v.ended && index<last && Math.abs(v.currentTime*fps-index)<1.1
 stop();const id=serial
 if(!resume)v.currentTime=index===last?0:index/fps
 mode(false);info();v.playbackRate=Number(speed.value)
 try{await v.play();if(serial===id){play.textContent='Pause';progress()}}
 catch{if(serial===id)fallback()}
}
v.onended=()=>{if(!full){position(last);stop()}}
v.onwaiting=()=>{if(!full)status.textContent='Loading the next pictures…'}
v.onplaying=()=>{if(!full)info()}
v.onerror=fallback
inspect.onclick=()=>jump(index)
wait.onclick=()=>{if(running){stop();return}stop();running=true;wait.textContent='Pause inspection';show(index===last?0:index,serial)}
$('back').onclick=()=>jump(+rail.value-1)
$('next').onclick=()=>jump(+rail.value+1)
$('rewind').onclick=()=>{if(full||!available)jump(0);else{
 stop();position(0);available=false;play.disabled=true
 status.textContent='Rewinding…'
 v.load();timeout()
}}
if($('arch'))$('arch').onclick=()=>jump(frames.indexOf(143))
speed.onchange=()=>{v.playbackRate=Number(speed.value)}
take.onchange=view
rail.oninput=()=>jump(+rail.value)
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches('select,input,summary,a'))return
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();jump(index+(e.key==='ArrowRight'?1:-1))}
 if(e.code==='Space'&&!e.target.matches('button')){e.preventDefault();(full?wait:play).click()}
})
let startup
function timeout(){
 clearTimeout(startup);startup=setTimeout(()=>{if(!available)fallback()},15000)
}
position(0);view()
if(film&&v.canPlayType('video/webm; codecs="vp8"')){
 v.oncanplaythrough=async()=>{
  await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
  if(v.readyState<3)return
  if(failed||available)return
  if(!isFinite(v.duration)||Math.abs(v.duration-files.length/fps)>.02)return fallback()
  available=true;play.disabled=false
  if(serial===0)mode(false)
  info()
 }
 v.src=film
 timeout()
}else fallback()
})()
"""
